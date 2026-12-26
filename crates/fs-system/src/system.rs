//! The system: components, connections, the state store and the step driver.

use core::any::Any;
use core::fmt;
use core::ops::Range;
use std::sync::Arc;

use fs_exec::solver::snapshot_v2::SnapshotV2Error;
use fs_exec::{Cx, ExecMode, KernelRunner, PoolConfig, TilePool};
use fs_ports::StableId;
use fs_ports::component::{
    CarriedStepAudit, Carrier, Class, Component, ContractViolation, EndOfStep, EntropyStepAudit,
    LoadLine, MassStepAudit, PortLayout, PortRole, PortSpec, PortTangent, Proposal, Receipt,
    STREAM_CARRIED, STREAM_ENTHALPY_RATE, STREAM_MASS_RATE, StageResidual, audit_carried_step,
    audit_entropy_step, audit_mass_step, audit_step,
};

use crate::accelerator::{
    AitkenConfig, BlockAcceleratorState, ControllerState, IqnIlsScratch, MAX_IQN_HISTORY,
};
use crate::diagnostics::{
    BlockPrecision, BlockSolveMode, BlockSolverPolicy, BlockStepDiagnostic, BudgetKind,
    PartialStepOutcome, ReceiptDiagnostic, StepBudgets, StepDiagnostic, StepVerdict,
};
use crate::erased::{
    Node, NodeSlot, OnLine, OwnerError, Plain, Stage, StateSlot, SyncNode, Tangent, TangentStage,
};
use crate::ledger::{
    Account, BoundaryAccount, ConnectionAccount, Ledger, NodeAccount, SinkAccount, Sum,
};
use crate::solve::Condensed;
use crate::wiring::{
    AdmissionError, Block, Connection, Driver, HeatSink, MapMember, NodeId, PortRef,
    RouteTemperature, blocks_in_dependency_order, tolerance_group,
};

mod analysis;
mod events;
mod line;
mod modes;
mod multirate;
mod parallel;
mod plan;
mod scalar;
mod snapshot;

pub use analysis::{
    AnalysisError, AnalysisKind, AnalysisOutcome, AnalysisRequest, BoundaryChannel,
    HarmonicResponse, LinearizeConfig, ModalAnalysis, ModalConfig, ModalMode, OutputChannel,
    PeriodicHbConfig, PeriodicHbSolution, PeriodicShootingConfig, PeriodicShootingSolution,
    RequiredTier, SensitivityConfig, StateMap, StateSpaceLinearization, StationaryConfig,
    StationarySolution, StepAdjointSensitivity, StepObjective, StepTangentSensitivity,
    TrajectoryAdjointResult, TrajectoryObservation, TrajectoryStepPartials,
};
pub use events::{
    AppliedReset, ComponentEvent, EventBracket, EventConfig, EventDirection, EventError,
    EventReport, EventSetConfig, EventSetError, EventSetReport, EventSetStatus, EventStatus,
    HybridStepError, HybridStepReport, HybridStepStatus, LocatedEvent,
};
pub use multirate::{
    CrossRateChannel, MAX_CROSS_RATE_ITERATIONS, MAX_MULTIRATE_SUBSTEPS, MultirateConfig,
    MultirateError, MultirateEventReport, MultiratePlan, MultirateStepReport, RateGroup,
    SlowInterpolation,
};
pub use parallel::{AccountStepReduction, WavePlan};
pub use plan::{
    AlgebraicLoopAudit, BlockClass, BlockCostEstimate, BlockPlan, CAUSALIZATION_AUDIT_SCHEMA,
    CausalDetermination, CausalMatchingEntry, CausalizationAudit, EXECUTION_PLAN_SCHEMA,
    ExecutionPlan, TearStrategy, TimeScaleGroup, TimeScaleTier,
};
pub use snapshot::SystemImage;

use line::{Line, LineTear};
use scalar::ScalarPlan;

/// A prescribed port input: `(t0, dt, values)` fills the value held over the
/// step that starts at `t0` and lasts `dt`.
pub type BoundaryFn = Box<dyn Fn(f64, f64, &mut [f64])>;

/// How many units of first-order rounding a block solve accepts in a
/// residual. The estimate is `eps * sum |d residual / d input| |input|` over
/// the block's own inputs; the factor covers the few operations between an
/// input and a residual and the inputs a block does not solve for.
const ROUNDING_UNITS: f64 = 16.0;

/// A differenced entry of a column is resolved when the change it is
/// the quotient of is at least this share of its output, `2^-32`, some
/// `2^20` units in the output's last place: the output's rounding then
/// leaves the entry within about 1e-6 of itself. Numerical policy.
const RESOLVED: f64 = 1_048_576.0 * f64::EPSILON;

/// What a longer step aims an unresolved entry's change at: `2^-26` of its
/// output, `sqrt(eps)`, some `2^26` units in its last place, `2^6` times
/// what resolves it. Numerical policy.
const AIMED: f64 = 67_108_864.0 * f64::EPSILON;

/// A longer step that changes an output by more than this share of it,
/// `2^-13`, `2^13` times what the step aimed at, has gone past where the
/// output answers the input in proportion: across a jump. The entry keeps
/// what it had.
const LOCAL: f64 = 8_192.0 * AIMED;

/// The longest step a differenced column is taken at, as a share
/// of the input's scale, or of one unit where that is less: `2^-10`.
const WIDEST: f64 = 1.0 / 1_024.0;

/// How far an entry taken at a longer step may lie from the same entry
/// differenced at that step on the other side of the iterate, as a share of
/// it, and be kept: `2^-10`. Further apart, the output does not answer in
/// proportion over the two steps (it has a kink there), and the entry is
/// left as the first step had it.
const AGREED: f64 = 1.0 / 1_024.0;

/// How many times a differenced column is differenced again at a longer
/// step, at most, besides the step on the other side.
const LONGER_STEPS: usize = 4;

/// Whether a differenced entry whose output `current` changed by `change`
/// (a magnitude) is resolved: by at least [`RESOLVED`] of the output, or
/// the output is zero.
fn resolved(change: f64, current: f64) -> bool {
    current == 0.0 || change >= RESOLVED * current.abs()
}

/// How many times longer a step has to be to aim an unresolved change at
/// [`AIMED`] of its output; a change that rounded to nothing is taken
/// `2^26` times longer.
fn aimed(change: f64, current: f64) -> f64 {
    if change > 0.0 {
        AIMED * current.abs() / change
    } else {
        1.0 / AIMED
    }
}

/// Where an entry of a differenced column stands while the column is
/// resolved (`System::resolve_column`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Entry {
    /// Resolved by the first step: the entry it was.
    First,
    /// Not resolved yet: the difference at the latest step.
    Open,
    /// Resolved at a longer step, kept if the other side agrees.
    Taken,
    /// Left unresolved.
    Left,
}

/// Absolute term sum of a power pairing, before cancellation. Ordinary
/// power ports retain their original component-wise arithmetic.
fn power_pairing_scale(spec: &PortSpec, input: &[f64], output: &[f64]) -> f64 {
    if let Some(metric) = spec.field_metric() {
        let (effort, flow) = if spec.role() == PortRole::EffortIn {
            (input, output)
        } else {
            (output, input)
        };
        let mut scale = 0.0;
        for (i, &e) in effort.iter().enumerate() {
            for (j, &f) in flow.iter().enumerate() {
                scale += e.abs() * (metric.entries()[i * metric.width() + j] * f).abs();
            }
        }
        scale
    } else {
        input.iter().zip(output).map(|(e, f)| (e * f).abs()).sum()
    }
}

/// Energy allowed by one input coefficient's solve error. Both roles use
/// the same metric because it is symmetric. Apply the small allowance
/// before the metric so an unrepresentable conjugate need not overflow a
/// finite energy allowance.
fn power_input_slack_j(
    spec: &PortSpec,
    output: &[f64],
    coefficient: usize,
    dt_s: f64,
    allowance: f64,
) -> f64 {
    if allowance == 0.0 {
        return 0.0;
    }
    let scale = dt_s * allowance;
    if let Some(metric) = spec.field_metric() {
        metric.entries()[coefficient * metric.width()..(coefficient + 1) * metric.width()]
            .iter()
            .zip(output)
            .map(|(m, value)| m * (scale * value))
            .sum::<f64>()
            .abs()
    } else {
        scale * output[coefficient].abs()
    }
}

/// Limits of the step driver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolveConfig {
    /// Interface residual allowed, relative to the larger of the two sides
    /// and to the largest unknown of the same kind in the block.
    ///
    /// The same tolerance is applied a second time to what the residuals
    /// do: carried once through the components that read them, by the
    /// slopes of the block's Jacobian formed in the same step, they may
    /// not move any wire's target by more than that wire's own tolerance.
    /// A temperature
    /// is thereby closed to what the heat it drives requires, not to a
    /// fraction of its absolute value. Only the part of a residual above
    /// its own rounding floor is carried.
    pub relative_tolerance: f64,
    /// Interface residual always allowed, in the unknown's own unit.
    pub absolute_tolerance: f64,
    /// Scalar bracket probes, Newton updates and backtracks allowed per
    /// block and trial.
    pub max_iterations: u32,
    /// Times one step may be shortened at a component's request.
    pub max_shortenings: u32,
    /// Interface energy a connection may fail to cancel, relative to the
    /// energy that crossed it.
    pub interface_energy_tolerance: f64,
}

impl Default for SolveConfig {
    fn default() -> Self {
        Self {
            relative_tolerance: 1.0e-12,
            absolute_tolerance: 0.0,
            max_iterations: 25,
            max_shortenings: 64,
            interface_energy_tolerance: 1.0e-9,
        }
    }
}

/// Where in a step a component refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// `limit_dt_s`.
    Negotiate,
    /// `propose`, or the tangent of its port map.
    Propose,
    /// Stored energy or mass measurement during the audit.
    Measure,
    /// `admit`.
    Admit,
}

/// Why a step was not taken. Nothing is published when a step fails.
#[derive(Debug)]
pub enum SystemError {
    /// A connection failed to cancel a carried stream coordinate.
    InterfaceCarried {
        /// Connection in declaration order.
        connection: usize,
        /// Zero-based carried coordinate.
        carried: usize,
        /// Uncancelled transported amount.
        defect: f64,
        /// Allowance in the coordinate's declared unit.
        tolerance: f64,
    },
    /// A component refused with its own error.
    Component {
        /// Component name.
        node: String,
        /// Where it refused.
        phase: Phase,
        /// The owner's error, unchanged.
        error: OwnerError,
    },
    /// A component's step broke the contract.
    Contract {
        /// Component name.
        node: String,
        /// The law it broke.
        violation: ContractViolation,
    },
    /// A component answered a negotiation outside the contract.
    Negotiation {
        /// Component name.
        node: String,
        /// Step offered to it [s].
        proposed_s: f64,
        /// Step it returned [s].
        returned_s: f64,
    },
    /// A block's interface equations did not converge.
    NotConverged {
        /// Components of the block.
        nodes: Vec<String>,
        /// Iterations spent.
        iterations: u32,
        /// As `node.port`: the input whose residual is furthest beyond its
        /// own tolerance; or, when every residual passes its own test, the
        /// open input that moves another wire's target the most.
        worst: String,
        /// Its residual.
        residual: f64,
    },
    /// A block's interface Jacobian is singular.
    Singular {
        /// Components of the block.
        nodes: Vec<String>,
    },
    /// A component inside a loop offers no tangent and is not smooth.
    Unsupported {
        /// Component name.
        node: String,
        /// What the driver would need.
        needs: &'static str,
    },
    /// The load line of a component could not be used.
    LoadLine {
        /// Component name.
        node: String,
        /// Why.
        reason: &'static str,
    },
    /// A temperature inside a loop has no positive starting value.
    GuessRequired {
        /// The input, as `node.port`.
        port: String,
    },
    /// A connection failed to cancel interface energy within tolerance.
    Interface {
        /// Connection index, in declaration order.
        connection: usize,
        /// Energy that failed to cancel [J].
        defect_j: f64,
        /// Tolerance applied [J].
        tolerance_j: f64,
    },
    /// A connection failed to cancel stream mass within its solve allowance.
    InterfaceMass {
        /// Connection index, in declaration order.
        connection: usize,
        /// Mass that failed to cancel [kg].
        defect_kg: f64,
        /// Tolerance applied [kg].
        tolerance_kg: f64,
    },
    /// The step would destroy entropy.
    SecondLaw {
        /// Entropy generated in the step [J/K].
        generated_j_per_k: f64,
    },
    /// The step was shortened more often than the configuration allows.
    StepUnderflow {
        /// Last step tried [s].
        dt_s: f64,
    },
    /// The requested step is not positive and finite.
    Step {
        /// The rejected step [s].
        dt_s: f64,
    },
    /// An explicit step budget (evaluations, work units, or wall time) ran out
    /// before convergence or publication. Nothing was published.
    BudgetExhausted(PartialStepOutcome),
    /// Cancellation was requested.
    Cancelled,
}

impl fmt::Display for SystemError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InterfaceCarried {
                connection,
                carried,
                defect,
                tolerance,
            } => write!(
                f,
                "connection {connection} left carried coordinate {carried} uncancelled by {defect} (tolerance {tolerance})"
            ),
            Self::Component { node, phase, error } => {
                write!(f, "component `{node}` refused in {phase:?}: {error:?}")
            }
            Self::Contract { node, violation } => write!(f, "component `{node}`: {violation}"),
            Self::Negotiation {
                node,
                proposed_s,
                returned_s,
            } => write!(
                f,
                "component `{node}` answered {returned_s} s to a proposed step of {proposed_s} s"
            ),
            Self::NotConverged {
                nodes,
                iterations,
                worst,
                residual,
            } => write!(
                f,
                "block {nodes:?} did not converge in {iterations} iterations; \
                 worst input `{worst}` has residual {residual}"
            ),
            Self::Singular { nodes } => {
                write!(f, "block {nodes:?} has a singular interface Jacobian")
            }
            Self::Unsupported { node, needs } => {
                write!(f, "component `{node}` is inside a loop and needs {needs}")
            }
            Self::LoadLine { node, reason } => {
                write!(
                    f,
                    "component `{node}` cannot be put on its load line: {reason}"
                )
            }
            Self::GuessRequired { port } => write!(
                f,
                "temperature input `{port}` is inside a loop and needs a positive starting value"
            ),
            Self::Interface {
                connection,
                defect_j,
                tolerance_j,
            } => write!(
                f,
                "connection {connection} left {defect_j} J uncancelled (tolerance {tolerance_j} J)"
            ),
            Self::InterfaceMass {
                connection,
                defect_kg,
                tolerance_kg,
            } => write!(
                f,
                "connection {connection} left {defect_kg} kg uncancelled (tolerance {tolerance_kg} kg)"
            ),
            Self::SecondLaw { generated_j_per_k } => {
                write!(
                    f,
                    "the step would generate {generated_j_per_k} J/K of entropy"
                )
            }
            Self::StepUnderflow { dt_s } => {
                write!(f, "the step was shortened too often (last {dt_s} s)")
            }
            Self::Step { dt_s } => write!(f, "step {dt_s} s is not positive and finite"),
            Self::BudgetExhausted(partial) => write!(
                f,
                "step {} budget exhausted on block {} ({}) after {} iterations ({} evals, {} work, worst residual {})",
                partial.budget,
                partial.block_index,
                partial.mode,
                partial.iterations,
                partial.spent_evaluations,
                partial.spent_work_units,
                partial.worst_residual
            ),
            Self::Cancelled => write!(f, "cancelled"),
        }
    }
}

impl std::error::Error for SystemError {}

/// Why an accepted-state checkpoint could not be captured or restored.
#[derive(Debug)]
pub enum CheckpointError {
    /// The checkpoint belongs to another sealed system, even if its graph
    /// has the same component names and types. Nothing was restored.
    ForeignSystem,
    /// An erased state slot does not match its owner's concrete state type.
    /// This is a kernel invariant violation, not a component refusal.
    State {
        /// Component name.
        node: String,
        /// The type-erasure error, recoverable with `downcast_ref`.
        source: OwnerError,
    },
    /// A durable snapshot, or the context it is sealed under, is of another
    /// problem than this system's ([`System::problem_id`]): another graph,
    /// or a member with another codec or other parameters. Nothing was
    /// sealed or resumed.
    ForeignProblem,
    /// A component declares no state codec, so the system cannot be written
    /// to or resumed from a durable snapshot. Nothing was sealed or resumed.
    NoCodec {
        /// Component name.
        node: String,
    },
    /// A component refused the words of its state in a durable snapshot.
    /// Nothing was resumed.
    Decode {
        /// Component name.
        node: String,
    },
    /// A durable snapshot of this problem does not have this system's
    /// shape: its member, wire or ledger counts or its members' codec
    /// identities differ. Nothing was resumed.
    Image,
    /// The snapshot envelope refused to seal. Nothing was sealed.
    Envelope(SnapshotV2Error),
}

impl fmt::Display for CheckpointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ForeignSystem => write!(f, "checkpoint belongs to another sealed system"),
            Self::State { node, source } => {
                write!(
                    f,
                    "component `{node}` cannot clone its accepted state: {source:?}"
                )
            }
            Self::ForeignProblem => write!(f, "snapshot is of another problem"),
            Self::NoCodec { node } => write!(f, "component `{node}` has no state codec"),
            Self::Decode { node } => {
                write!(f, "component `{node}` refused the words of its state")
            }
            Self::Image => write!(f, "snapshot does not have this system's shape"),
            Self::Envelope(error) => write!(f, "snapshot envelope refused: {error}"),
        }
    }
}

impl std::error::Error for CheckpointError {}

/// A reusable in-memory checkpoint of one sealed [`System`].
///
/// It retains accepted component states, interface values and warm starts,
/// last-step receipts and interface allowances, the compensated clock, step
/// count, complete ledger and solve configuration.
/// It can be inspected after its system is dropped, but can be restored only
/// into the same system that created it. It contains no candidate trial state.
///
/// This is not an encoded checkpoint for process restart or graph cloning.
/// Boundaries and components remain those of the sealed system. Any external
/// data captured by a [`BoundaryFn`] is outside this checkpoint; bitwise replay
/// requires the same boundary responses and pure component proposals.
pub struct Checkpoint {
    identity: Arc<()>,
    accepted: Vec<StateSlot>,
    inputs: Vec<f64>,
    outputs: Vec<f64>,
    allowance: Vec<f64>,
    receipts: Vec<Receipt>,
    last_account_reduction: Option<AccountStepReduction>,
    time: Sum,
    steps: u64,
    ledger: Ledger,
    config: SolveConfig,
    block_precisions: Vec<BlockPrecision>,
    controller: ControllerState,
}

impl fmt::Debug for Checkpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Checkpoint")
            .field("components", &self.accepted.len())
            .field("time_s", &self.time.value())
            .field("steps", &self.steps)
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl Checkpoint {
    /// Simulated time captured by the checkpoint [s].
    #[must_use]
    pub fn time_s(&self) -> f64 {
        self.time.value()
    }

    /// Accepted steps captured by the checkpoint.
    #[must_use]
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// The saved accepted state of `node`, if it has type `S`.
    /// Use the node identifier from the originating system.
    #[must_use]
    pub fn state<S: 'static>(&self, node: NodeId) -> Option<&S> {
        self.accepted.get(node.0)?.as_ref().downcast_ref::<S>()
    }

    /// The complete window ledger, including each sum's compensation.
    #[must_use]
    pub fn ledger(&self) -> &Ledger {
        &self.ledger
    }

    /// The solve configuration restored with this checkpoint.
    #[must_use]
    pub fn config(&self) -> SolveConfig {
        self.config
    }

    /// Adaptive step-size controller memory captured by this checkpoint [s].
    #[must_use]
    pub fn suggested_dt_s(&self) -> Option<f64> {
        self.controller.suggested_dt_s
    }

    /// Fixed-point dynamic relaxation weight stored for `block` in this checkpoint.
    #[must_use]
    pub fn block_relaxation_omega(&self, block: usize) -> Option<f64> {
        self.controller
            .blocks
            .get(block)
            .map(BlockAcceleratorState::relaxation_omega)
    }
}

/// What one accepted step did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepReport {
    /// Step taken [s].
    pub dt_s: f64,
    /// Time after the step [s].
    pub time_s: f64,
    /// Newton iterations summed over blocks.
    pub iterations: u32,
    /// Times the step was shortened before it was taken.
    pub shortenings: u32,
    /// Entries of differenced columns, a load line's or a block solve's,
    /// left unresolved against the rounding of their outputs, over the
    /// trials of the step (the contract, "Differenced columns"). The step is
    /// taken and its balance audited all the same: the count says that a
    /// line component's relation was solved, or an update made, on a matrix
    /// some of whose entries are a count of rounding units, the first step's
    /// difference, or nothing. An output that does not answer an input at
    /// all (a port of a two-port neighbour that the force at its other port
    /// does not move) is counted at every step, and its entry, nothing, is
    /// right. Above that, a caller that needs the line component's answer
    /// to more than the step's balance (whether a pair sticks or slips, and
    /// when) declares the neighbour's tangent
    /// ([`SystemBuilder::add_with_tangent`]), which the line is handed as
    /// declared.
    pub unresolved: u32,
}

/// Collects components and connections, then seals them into a [`System`].
#[derive(Default)]
pub struct SystemBuilder {
    names: Vec<String>,
    nodes: Vec<NodeSlot>,
    layouts: Vec<PortLayout>,
    accepted: Vec<StateSlot>,
    candidate: Vec<StateSlot>,
    used: Vec<Vec<bool>>,
    /// Ports that receive heat from a heat route; another route may add to
    /// them.
    route_receiver: Vec<Vec<bool>>,
    connections: Vec<Connection>,
    boundaries: Vec<(PortRef, BoundaryFn)>,
    boundary_events: Vec<Vec<f64>>,
    sinks: Vec<HeatSink>,
}

impl SystemBuilder {
    /// An empty description.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn insert(
        &mut self,
        name: &str,
        node: NodeSlot,
        accepted: StateSlot,
        candidate: StateSlot,
    ) -> Result<NodeId, AdmissionError> {
        if self.names.iter().any(|known| known == name) {
            return Err(AdmissionError::DuplicateNode {
                name: name.to_owned(),
            });
        }
        let layout = PortLayout::new(node.ports()).map_err(|violation| AdmissionError::Layout {
            node: name.to_owned(),
            violation,
        })?;
        self.used.push(vec![false; node.ports().len()]);
        self.route_receiver.push(vec![false; node.ports().len()]);
        self.names.push(name.to_owned());
        self.layouts.push(layout);
        self.nodes.push(node);
        self.accepted.push(accepted);
        self.candidate.push(candidate);
        Ok(NodeId(self.names.len() - 1))
    }

    #[allow(clippy::result_large_err)]
    fn insert_local(
        &mut self,
        name: &str,
        node: Box<dyn Node>,
        accepted: Box<dyn Any>,
        candidate: Box<dyn Any>,
    ) -> Result<NodeId, AdmissionError> {
        self.insert(
            name,
            NodeSlot::Local(node),
            StateSlot::Local(accepted),
            StateSlot::Local(candidate),
        )
    }

    #[allow(clippy::result_large_err)]
    fn insert_shared(
        &mut self,
        name: &str,
        node: Box<dyn SyncNode>,
        accepted: Box<dyn Any + Send + Sync>,
        candidate: Box<dyn Any + Send + Sync>,
    ) -> Result<NodeId, AdmissionError> {
        self.insert(
            name,
            NodeSlot::Shared(node),
            StateSlot::Shared(accepted),
            StateSlot::Shared(candidate),
        )
    }

    /// Add a component with its initial state.
    ///
    /// # Errors
    /// A repeated name or an invalid port list.
    pub fn add<C>(
        &mut self,
        name: &str,
        component: C,
        state: C::State,
    ) -> Result<NodeId, AdmissionError>
    where
        C: Component + 'static,
        C::State: 'static,
    {
        let candidate = Box::new(state.clone());
        self.insert_local(name, Box::new(Plain(component)), Box::new(state), candidate)
    }

    /// Add a component that offers the tangent of its port map.
    ///
    /// # Errors
    /// A repeated name or an invalid port list.
    pub fn add_with_tangent<C>(
        &mut self,
        name: &str,
        component: C,
        state: C::State,
    ) -> Result<NodeId, AdmissionError>
    where
        C: PortTangent + 'static,
        C::State: 'static,
    {
        let candidate = Box::new(state.clone());
        self.insert_local(
            name,
            Box::new(Tangent(component)),
            Box::new(state),
            candidate,
        )
    }

    /// Add a component whose relation at its power ports is not a function
    /// of the flow, to be stepped on the load line its neighbours present
    /// ([`LoadLine`]): dry friction, a contact.
    ///
    /// Inside a loop the solve finds each owner's line once per step with
    /// the other load-line owners' efforts held, then solves their coupled
    /// relations together. Redundant active constraints can leave the
    /// interface Jacobian singular and are refused rather than regularized.
    /// Where every flow is prescribed or comes from an earlier block, there
    /// is no line to find and the component is stepped by its mandatory
    /// tier.
    ///
    /// # Errors
    /// A repeated name, an invalid port list, or a line that is not over
    /// power ports that receive a flow, in increasing order.
    pub fn add_on_line<C>(
        &mut self,
        name: &str,
        component: C,
        state: C::State,
    ) -> Result<NodeId, AdmissionError>
    where
        C: LoadLine + 'static,
        C::State: 'static,
    {
        let ports = component.ports();
        let line = component.line_ports();
        let increasing = line.windows(2).all(|pair| pair[0] < pair[1]);
        let receive_flow = line.iter().all(|&port| {
            ports.get(port).is_some_and(|spec| {
                matches!(spec.carrier(), Carrier::Power(_)) && spec.role() == PortRole::FlowIn
            })
        });
        if line.is_empty() || !increasing || !receive_flow {
            return Err(AdmissionError::LinePorts {
                node: name.to_owned(),
            });
        }
        let candidate = Box::new(state.clone());
        self.insert_local(
            name,
            Box::new(OnLine(component)),
            Box::new(state),
            candidate,
        )
    }

    /// Add a component that offers the [`StageResidual`] monolithic tier.
    ///
    /// When every component in a looped block offers [`StageResidual`], the
    /// coupled-step driver solves the block monolithically through `fs-solver`'s
    /// fallible Newton--Krylov adapter.
    ///
    /// # Errors
    /// A repeated name or an invalid port list.
    #[allow(clippy::result_large_err)]
    pub fn add_with_stage_residual<C>(
        &mut self,
        name: &str,
        component: C,
        state: C::State,
    ) -> Result<NodeId, AdmissionError>
    where
        C: StageResidual + 'static,
        C::State: 'static,
    {
        let candidate = Box::new(state.clone());
        self.insert_local(name, Box::new(Stage(component)), Box::new(state), candidate)
    }

    /// Add a component offering both [`PortTangent`] and [`StageResidual`],
    /// enabling runtime selection between interface Newton, fixed-point, and
    /// monolithic Newton--Krylov solve modes on the same sealed graph.
    ///
    /// # Errors
    /// A repeated name or an invalid port list.
    #[allow(clippy::result_large_err)]
    pub fn add_with_tangent_and_stage_residual<C>(
        &mut self,
        name: &str,
        component: C,
        state: C::State,
    ) -> Result<NodeId, AdmissionError>
    where
        C: PortTangent + StageResidual + 'static,
        C::State: 'static,
    {
        let candidate = Box::new(state.clone());
        self.insert_local(
            name,
            Box::new(TangentStage(component)),
            Box::new(state),
            candidate,
        )
    }

    /// Add a thread-safe (`Send + Sync`) component eligible for parallel
    /// independent-wave execution on `fs-exec` worker pools.
    ///
    /// # Errors
    /// A repeated name or an invalid port list.
    #[allow(clippy::result_large_err)]
    pub fn add_parallel<C>(
        &mut self,
        name: &str,
        component: C,
        state: C::State,
    ) -> Result<NodeId, AdmissionError>
    where
        C: Component + Send + Sync + 'static,
        C::State: Send + Sync + 'static,
        C::Error: Send + Sync + 'static,
    {
        let candidate = Box::new(state.clone());
        self.insert_shared(name, Box::new(Plain(component)), Box::new(state), candidate)
    }

    /// Add a thread-safe (`Send + Sync`) component offering [`PortTangent`],
    /// eligible for parallel independent-wave execution (both acyclic and
    /// looped `InterfaceNewton` blocks) on `fs-exec` worker pools.
    ///
    /// # Errors
    /// A repeated name or an invalid port list.
    #[allow(clippy::result_large_err)]
    pub fn add_parallel_with_tangent<C>(
        &mut self,
        name: &str,
        component: C,
        state: C::State,
    ) -> Result<NodeId, AdmissionError>
    where
        C: PortTangent + Send + Sync + 'static,
        C::State: Send + Sync + 'static,
        C::Error: Send + Sync + 'static,
    {
        let candidate = Box::new(state.clone());
        self.insert_shared(
            name,
            Box::new(Tangent(component)),
            Box::new(state),
            candidate,
        )
    }

    /// Add a thread-safe (`Send + Sync`) component on a [`LoadLine`].
    ///
    /// # Errors
    /// A repeated name, an invalid port list, or invalid load-line ports.
    #[allow(clippy::result_large_err)]
    pub fn add_parallel_on_line<C>(
        &mut self,
        name: &str,
        component: C,
        state: C::State,
    ) -> Result<NodeId, AdmissionError>
    where
        C: LoadLine + Send + Sync + 'static,
        C::State: Send + Sync + 'static,
        C::Error: Send + Sync + 'static,
    {
        let ports = component.ports();
        let line = component.line_ports();
        let increasing = line.windows(2).all(|pair| pair[0] < pair[1]);
        let receive_flow = line.iter().all(|&port| {
            ports.get(port).is_some_and(|spec| {
                matches!(spec.carrier(), Carrier::Power(_)) && spec.role() == PortRole::FlowIn
            })
        });
        if line.is_empty() || !increasing || !receive_flow {
            return Err(AdmissionError::LinePorts {
                node: name.to_owned(),
            });
        }
        let candidate = Box::new(state.clone());
        self.insert_shared(
            name,
            Box::new(OnLine(component)),
            Box::new(state),
            candidate,
        )
    }

    /// Add a thread-safe (`Send + Sync`) component offering [`StageResidual`].
    ///
    /// # Errors
    /// A repeated name or an invalid port list.
    #[allow(clippy::result_large_err)]
    pub fn add_parallel_with_stage_residual<C>(
        &mut self,
        name: &str,
        component: C,
        state: C::State,
    ) -> Result<NodeId, AdmissionError>
    where
        C: StageResidual + Send + Sync + 'static,
        C::State: Send + Sync + 'static,
        C::Error: Send + Sync + 'static,
    {
        let candidate = Box::new(state.clone());
        self.insert_shared(name, Box::new(Stage(component)), Box::new(state), candidate)
    }

    /// Add a thread-safe (`Send + Sync`) component offering both
    /// [`PortTangent`] and [`StageResidual`].
    ///
    /// # Errors
    /// A repeated name or an invalid port list.
    #[allow(clippy::result_large_err)]
    pub fn add_parallel_with_tangent_and_stage_residual<C>(
        &mut self,
        name: &str,
        component: C,
        state: C::State,
    ) -> Result<NodeId, AdmissionError>
    where
        C: PortTangent + StageResidual + Send + Sync + 'static,
        C::State: Send + Sync + 'static,
        C::Error: Send + Sync + 'static,
    {
        let candidate = Box::new(state.clone());
        self.insert_shared(
            name,
            Box::new(TangentStage(component)),
            Box::new(state),
            candidate,
        )
    }

    /// The port of `node` with identifier `id`.
    ///
    /// # Errors
    /// [`AdmissionError::UnknownPort`].
    pub fn port(&self, node: NodeId, id: &str) -> Result<PortRef, AdmissionError> {
        self.nodes
            .get(node.0)
            .and_then(|entry| {
                entry
                    .ports()
                    .iter()
                    .position(|port| port.id().as_str() == id)
            })
            .map(|port| PortRef { node: node.0, port })
            .ok_or_else(|| AdmissionError::UnknownPort {
                node: self.names.get(node.0).cloned().unwrap_or_default(),
                port: id.to_owned(),
            })
    }

    fn spec(&self, port: PortRef) -> &PortSpec {
        &self.nodes[port.node].ports()[port.port]
    }

    fn label(&self, port: PortRef) -> String {
        format!(
            "{}.{}",
            self.names[port.node],
            self.spec(port).id().as_str()
        )
    }

    /// Refuse a port that is already connected or named twice in one call.
    ///
    /// Every connection method checks all of its ports with this before it
    /// changes anything, so a refused call leaves the builder as it was.
    fn check_free(&self, ports: &[PortRef]) -> Result<(), AdmissionError> {
        for (index, &port) in ports.iter().enumerate() {
            if self.used[port.node][port.port] || ports[..index].contains(&port) {
                return Err(AdmissionError::AlreadyConnected {
                    port: self.label(port),
                });
            }
        }
        Ok(())
    }

    fn take(&mut self, ports: &[PortRef]) {
        for &port in ports {
            self.used[port.node][port.port] = true;
        }
    }

    fn need_role(
        &self,
        port: PortRef,
        role: PortRole,
        needs: &'static str,
    ) -> Result<(), AdmissionError> {
        if self.spec(port).role() == role {
            Ok(())
        } else {
            Err(AdmissionError::Role {
                port: self.label(port),
                needs,
            })
        }
    }

    /// A heat route moves one heat rate at one temperature.
    fn need_scalar_heat(&self, port: PortRef) -> Result<(), AdmissionError> {
        let width = self.spec(port).width();
        if width == 1 {
            Ok(())
        } else {
            Err(AdmissionError::HeatRouteWidth {
                port: self.label(port),
                width,
            })
        }
    }

    fn need_match(&self, a: PortRef, b: PortRef) -> Result<(), AdmissionError> {
        let (left, right) = (self.spec(a), self.spec(b));
        if left.carrier() == right.carrier() && left.width() == right.width() {
            if left.carrier() == Carrier::Stream && left.stream_basis() != right.stream_basis() {
                return Err(AdmissionError::StreamBasis {
                    a: self.label(a),
                    b: self.label(b),
                });
            }
            if !left.dimensions_compatible(right) {
                return Err(AdmissionError::Dimensions {
                    a: self.label(a),
                    b: self.label(b),
                    detail: format!(
                        "effort {:?} vs {:?}, flow {:?} vs {:?}, metric {:?} vs {:?}, signal {:?} vs {:?}",
                        left.effort_dims(),
                        right.effort_dims(),
                        left.flow_dims(),
                        right.flow_dims(),
                        left.metric_dims(),
                        right.metric_dims(),
                        left.signal_dims(),
                        right.signal_dims(),
                    ),
                });
            }
            self.need_pairing_match(a, b)
        } else {
            Err(AdmissionError::Mismatch {
                a: self.label(a),
                b: self.label(b),
            })
        }
    }

    /// Direct copies and scalar ratios preserve power only in the same
    /// pairing. An explicit identity also matches an ordinary power port.
    fn need_pairing_match(&self, a: PortRef, b: PortRef) -> Result<(), AdmissionError> {
        let equal = match (self.spec(a).field_metric(), self.spec(b).field_metric()) {
            (None, None) => true,
            (Some(left), Some(right)) => left == right,
            (Some(metric), None) | (None, Some(metric)) => {
                metric.entries().iter().enumerate().all(|(index, &value)| {
                    value
                        == if index / metric.width() == index % metric.width() {
                            1.0
                        } else {
                            0.0
                        }
                })
            }
        };
        if equal {
            Ok(())
        } else {
            Err(AdmissionError::Mismatch {
                a: self.label(a),
                b: self.label(b),
            })
        }
    }

    /// Admit a junction. A plain junction joins ports that carry the same
    /// thing; a `geared` one joins power ports of any domain, each member
    /// through its own nonzero ratio.
    fn junction(
        &mut self,
        setter: PortRef,
        members: &[(PortRef, f64)],
        setter_role: PortRole,
        member_role: PortRole,
        geared: bool,
    ) -> Result<(), AdmissionError> {
        if members.is_empty() {
            return Err(AdmissionError::Empty);
        }
        if geared {
            self.need_power(setter, setter_role)?;
            for &(member, _) in members {
                self.need_power(member, member_role)?;
                if self.spec(setter).width() != self.spec(member).width() {
                    return Err(AdmissionError::Mismatch {
                        a: self.label(setter),
                        b: self.label(member),
                    });
                }
                if self.spec(setter).metric_dims() != self.spec(member).metric_dims() {
                    return Err(AdmissionError::Dimensions {
                        a: self.label(setter),
                        b: self.label(member),
                        detail: format!(
                            "geared junction requires matching metric dimensions ({:?} vs {:?})",
                            self.spec(setter).metric_dims(),
                            self.spec(member).metric_dims(),
                        ),
                    });
                }
                self.need_pairing_match(setter, member)?;
            }
            if let Some(&(_, ratio)) = members
                .iter()
                .find(|(_, ratio)| !ratio.is_finite() || *ratio == 0.0)
            {
                return Err(AdmissionError::TransformerRatio { ratio });
            }
        } else {
            let (setter_needs, member_needs) = if setter_role == PortRole::FlowIn {
                ("a port that receives flow", "a port that receives effort")
            } else {
                ("a port that receives effort", "a port that receives flow")
            };
            self.need_role(setter, setter_role, setter_needs)?;
            for &(member, _) in members {
                self.need_role(member, member_role, member_needs)?;
                self.need_match(setter, member)?;
            }
        }
        // Heat rate is power itself, so handing the same heat rate to several
        // members would multiply the energy. Heat ports share a temperature
        // (common effort) or go through a heat route.
        // A stream's rates are what crosses, in the same way: several
        // storages cannot each be handed the whole of one flow, and a
        // transport element has no use for the sum of their pressures. A
        // storage is the node that streams meet at (common effort).
        if setter_role == PortRole::EffortIn && members.len() > 1 {
            match self.spec(setter).carrier() {
                Carrier::Heat => {
                    return Err(AdmissionError::HeatCommonFlow {
                        port: self.label(setter),
                    });
                }
                Carrier::Stream => {
                    return Err(AdmissionError::StreamCommonFlow {
                        port: self.label(setter),
                    });
                }
                Carrier::Power(_) | Carrier::Signal => {}
            }
        }
        let mut all = Vec::with_capacity(members.len() + 1);
        all.push(setter);
        all.extend(members.iter().map(|(port, _)| *port));
        self.check_free(&all)?;
        self.take(&all);
        Ok(())
    }

    /// Join ports at a common effort: `setter` returns the effort and receives
    /// minus the sum of the members' flows.
    ///
    /// # Errors
    /// Wrong roles, mismatched ports, or a port already connected.
    pub fn common_effort(
        &mut self,
        setter: PortRef,
        members: &[PortRef],
    ) -> Result<(), AdmissionError> {
        let members: Vec<_> = members.iter().map(|&port| (port, 1.0)).collect();
        self.junction(
            setter,
            &members,
            PortRole::FlowIn,
            PortRole::EffortIn,
            false,
        )?;
        self.connections
            .push(Connection::CommonEffort { setter, members });
        Ok(())
    }

    /// Join ports at a common flow: `setter` returns the flow, every member
    /// receives minus that flow, and the setter receives the sum of the
    /// members' efforts.
    ///
    /// # Errors
    /// Wrong roles, mismatched ports, or a port already connected.
    pub fn common_flow(
        &mut self,
        setter: PortRef,
        members: &[PortRef],
    ) -> Result<(), AdmissionError> {
        let members: Vec<_> = members.iter().map(|&port| (port, 1.0)).collect();
        self.junction(
            setter,
            &members,
            PortRole::EffortIn,
            PortRole::FlowIn,
            false,
        )?;
        self.connections
            .push(Connection::CommonFlow { setter, members });
        Ok(())
    }

    /// Join power ports at a common flow, each member through its own ideal
    /// transformer.
    ///
    /// `setter` receives effort and returns the flow `f`. Member `i` receives
    /// flow `-ratio_i f` and returns an effort `e_i`; the setter receives
    /// `sum(ratio_i e_i)`. The power entering all owners cancels for any
    /// ratios. One member is [`Self::transformer`]; every ratio equal to one
    /// is [`Self::common_flow`] between power ports.
    ///
    /// The members may be in different power domains: each ratio supplies the
    /// conversion to the setter's in the ports' SI units, and its sign the
    /// orientation. A wall of area `A` between two gases, pushed by a force,
    /// is one junction: the wall's inertia sets the velocity, one gas has
    /// ratio `A`, the other `-A`, and the force has ratio one.
    ///
    /// # Errors
    /// Wrong roles, a heat or signal port, unequal widths, a zero or
    /// non-finite ratio, no member, or a port already connected. Refusal
    /// leaves the builder unchanged.
    pub fn common_flow_ratios(
        &mut self,
        setter: PortRef,
        members: &[(PortRef, f64)],
    ) -> Result<(), AdmissionError> {
        self.junction(setter, members, PortRole::EffortIn, PortRole::FlowIn, true)?;
        self.connections.push(Connection::CommonFlow {
            setter,
            members: members.to_vec(),
        });
        Ok(())
    }

    /// Join power ports at a common effort, each member through its own ideal
    /// transformer: the dual of [`Self::common_flow_ratios`].
    ///
    /// `setter` receives flow and returns the effort `e`. Member `i` receives
    /// effort `ratio_i e` and returns a flow `f_i`; the setter receives
    /// `-sum(ratio_i f_i)`. The power entering all owners cancels for any
    /// ratios.
    ///
    /// # Errors
    /// As for [`Self::common_flow_ratios`].
    pub fn common_effort_ratios(
        &mut self,
        setter: PortRef,
        members: &[(PortRef, f64)],
    ) -> Result<(), AdmissionError> {
        self.junction(setter, members, PortRole::FlowIn, PortRole::EffortIn, true)?;
        self.connections.push(Connection::CommonEffort {
            setter,
            members: members.to_vec(),
        });
        Ok(())
    }

    /// Join two ports of the same kind and opposite roles.
    ///
    /// # Errors
    /// Roles that are not one effort-receiving and one flow-receiving port,
    /// mismatched ports, or a port already connected.
    pub fn bond(&mut self, a: PortRef, b: PortRef) -> Result<(), AdmissionError> {
        if self.spec(a).role() == PortRole::FlowIn {
            self.common_effort(a, &[b])
        } else {
            self.common_effort(b, &[a])
        }
    }

    /// Require a power port with `role`, which is effort- or flow-receiving.
    fn need_power(&self, port: PortRef, role: PortRole) -> Result<(), AdmissionError> {
        let needs = if role == PortRole::EffortIn {
            "a power port that receives effort"
        } else {
            "a power port that receives flow"
        };
        if !matches!(self.spec(port).carrier(), Carrier::Power(_)) {
            return Err(AdmissionError::Role {
                port: self.label(port),
                needs,
            });
        }
        self.need_role(port, role, needs)
    }

    fn need_power_map_roles(&self, a: PortRef, b: PortRef) -> Result<(), AdmissionError> {
        self.need_power(a, PortRole::EffortIn)?;
        self.need_power(b, PortRole::FlowIn)
    }

    /// Connect power ports through an ideal transformer of signed `ratio`.
    ///
    /// `a` receives effort and returns flow; `b` receives flow and returns
    /// effort. The generated equations are `f_b = -ratio f_a` and
    /// `e_a = ratio e_b`, so the power entering the two owners cancels.
    /// The ratio acts on each coefficient when the ports have width > 1.
    ///
    /// Unlike a bond, this explicit transformation may join different power
    /// domains: a lever, gear, piston area or electrical turns ratio supplies
    /// the conversion in the ports' SI units. A negative ratio reverses the
    /// orientation. Heat-rate and signal ports are not power-conjugate pairs
    /// and are refused. Two integral-causality inertias cannot be joined by
    /// this connection: one side must receive flow.
    ///
    /// # Errors
    /// Wrong roles or carriers, unequal widths, a zero or non-finite ratio,
    /// or a port already connected. Refusal leaves the builder unchanged.
    pub fn transformer(
        &mut self,
        a: PortRef,
        b: PortRef,
        ratio: f64,
    ) -> Result<(), AdmissionError> {
        self.need_power_map_roles(a, b)?;
        if self.spec(a).width() != self.spec(b).width() {
            return Err(AdmissionError::Mismatch {
                a: self.label(a),
                b: self.label(b),
            });
        }
        if self.spec(a).metric_dims() != self.spec(b).metric_dims() {
            return Err(AdmissionError::Dimensions {
                a: self.label(a),
                b: self.label(b),
                detail: format!(
                    "scalar transformer requires matching metric dimensions ({:?} vs {:?})",
                    self.spec(a).metric_dims(),
                    self.spec(b).metric_dims(),
                ),
            });
        }
        self.need_pairing_match(a, b)?;
        if !ratio.is_finite() || ratio == 0.0 {
            return Err(AdmissionError::TransformerRatio { ratio });
        }
        self.check_free(&[a, b])?;
        self.take(&[a, b]);
        self.connections
            .push(Connection::Transformer { a, b, ratio });
        Ok(())
    }

    /// Connect power ports through an ideal transformer after checking the
    /// ratio's `fs-qty` SI dimensions (`e_a = ratio * e_b`, `f_b = -ratio * f_a`)
    /// at admission. Runtime steps execute with the plain `f64` ratio.
    ///
    /// # Errors
    /// [`AdmissionError::Dimensions`] if `ratio_dims` disagrees with the
    /// ports' effort, flow, or metric dimensions, plus the refusals of
    /// [`Self::transformer`].
    pub fn transformer_with_dims(
        &mut self,
        a: PortRef,
        b: PortRef,
        ratio: f64,
        ratio_dims: fs_qty::Dims,
    ) -> Result<(), AdmissionError> {
        self.need_power_map_roles(a, b)?;
        let expected = self.spec(a).transformer_ratio_dims(self.spec(b));
        if expected != Some(ratio_dims) {
            return Err(AdmissionError::Dimensions {
                a: self.label(a),
                b: self.label(b),
                detail: format!("transformer ratio dims {ratio_dims:?}, expected {expected:?}"),
            });
        }
        self.transformer(a, b, ratio)
    }

    /// Connect power ports of possibly different widths by an adjoint pair.
    ///
    /// `a` receives effort; `b` receives flow. `map` is the row-major matrix
    /// `P` with `b.width()` rows and `a.width()` columns. The kernel generates
    /// `f_b = -P f_a` and `e_a = M_a^-1 P^T M_b e_b`, so the declared
    /// power pairings cancel, including for rectangular or rank-deficient
    /// maps. Ordinary ports use the identity metric. The effort map is
    /// computed at admission using the metrics' cached Cholesky factors;
    /// a step performs no metric solve. Different power domains are allowed;
    /// coefficients must supply the conversion in the ports' SI units.
    /// This does not infer a trace metric or a conservative heat map.
    ///
    /// This is [`Self::power_map_members`] with one member.
    ///
    /// # Errors
    /// Wrong roles or carriers, a matrix of the wrong size, a non-finite
    /// coefficient, an unrepresentable metric adjoint, or a port already
    /// connected. Refusal changes nothing.
    pub fn power_map(
        &mut self,
        a: PortRef,
        b: PortRef,
        map: Vec<f64>,
    ) -> Result<(), AdmissionError> {
        self.power_map_members(vec![(a, map)], b)
    }

    /// Connect power ports by an adjoint pair after checking the flow-map
    /// matrix's `fs-qty` SI dimensions (`f_b = -P f_a`,
    /// `e_a = M_a^-1 P^T M_b e_b`) at admission. Runtime steps keep plain `f64`.
    ///
    /// # Errors
    /// [`AdmissionError::Dimensions`] if `map_dims` disagrees with the ports'
    /// effort, flow, and metric dimensions, plus the refusals of
    /// [`Self::power_map`].
    pub fn power_map_with_dims(
        &mut self,
        a: PortRef,
        b: PortRef,
        map: Vec<f64>,
        map_dims: fs_qty::Dims,
    ) -> Result<(), AdmissionError> {
        self.need_power_map_roles(a, b)?;
        let expected = self.spec(a).power_map_dims(self.spec(b));
        if expected != Some(map_dims) {
            return Err(AdmissionError::Dimensions {
                a: self.label(a),
                b: self.label(b),
                detail: format!("power-map entry dims {map_dims:?}, expected {expected:?}"),
            });
        }
        self.power_map(a, b, map)
    }

    /// Connect several effort-receiving power ports to one flow-receiving
    /// port by one adjoint pair.
    ///
    /// Member `k` is `(a_k, P_k)`, with `P_k` row-major of `b.width()` rows
    /// and `a_k.width()` columns. The kernel generates `f_b = -sum(P_k f_a_k)`
    /// and `e_a_k = M_a_k^-1 P_k^T M_b e_b`, so the declared power pairings
    /// cancel. It is the map `[P_1 ... P_n]` of the members' coefficients
    /// taken together: a rigid lever from the force and torque ports of two
    /// bodies onto one contact, for instance. With one member it is
    /// [`Self::power_map`]. [`Self::common_effort_ratios`] is its scalar
    /// case: a member with ratio `r` is `P = r I`.
    ///
    /// The map is constant from admission. A lever whose arms turn with its
    /// bodies keeps the ratios of the pose it was admitted at.
    ///
    /// # Errors
    /// No member ([`AdmissionError::Empty`]), and, member by member, what
    /// [`Self::power_map`] refuses; the index of a non-finite coefficient
    /// counts through the members' maps in order. A port named twice is
    /// already connected. Refusal changes nothing.
    pub fn power_map_members(
        &mut self,
        members: Vec<(PortRef, Vec<f64>)>,
        b: PortRef,
    ) -> Result<(), AdmissionError> {
        if members.is_empty() {
            return Err(AdmissionError::Empty);
        }
        let mut before = 0;
        for (a, map) in &members {
            self.need_power_map_roles(*a, b)?;
            let (rows, columns) = (self.spec(b).width(), self.spec(*a).width());
            if rows.checked_mul(columns) != Some(map.len()) {
                return Err(AdmissionError::MapShape {
                    rows,
                    columns,
                    entries: map.len(),
                });
            }
            if let Some((index, &value)) = map.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                return Err(AdmissionError::MapCoefficient {
                    index: before + index,
                    value,
                });
            }
            before += map.len();
        }
        let mut ports: Vec<PortRef> = members.iter().map(|(a, _)| *a).collect();
        ports.push(b);
        self.check_free(&ports)?;
        let mut mapped = Vec::with_capacity(members.len());
        for (a, map) in members {
            let effort_map = self.field_effort_map(a, b, &map)?;
            mapped.push(MapMember { a, map, effort_map });
        }
        self.take(&ports);
        self.connections
            .push(Connection::PowerMap { members: mapped, b });
        Ok(())
    }

    /// Construct the metric adjoint once; ordinary ports keep their exact
    /// existing transpose path and do not allocate another matrix.
    fn field_effort_map(
        &self,
        a: PortRef,
        b: PortRef,
        map: &[f64],
    ) -> Result<Option<Vec<f64>>, AdmissionError> {
        let (left, right) = (self.spec(a), self.spec(b));
        if left.field_metric().is_none() && right.field_metric().is_none() {
            return Ok(None);
        }
        let (columns, rows) = (left.width(), right.width());
        let mut result = vec![0.0; map.len()];
        let mut rhs = vec![0.0; columns];
        let mut solved = vec![0.0; columns];
        let refusal = |violation| AdmissionError::MapAdjoint {
            a: self.label(a),
            b: self.label(b),
            violation,
        };
        for j in 0..rows {
            for i in 0..columns {
                rhs[i] = if let Some(metric) = right.field_metric() {
                    (0..rows)
                        .map(|k| map[k * columns + i] * metric.entries()[k * rows + j])
                        .sum()
                } else {
                    map[j * columns + i]
                };
            }
            if rhs.iter().any(|value| !value.is_finite()) {
                return Err(refusal(ContractViolation::NonFinite {
                    quantity: "field effort adjoint",
                }));
            }
            if let Some(metric) = left.field_metric() {
                metric.solve(&rhs, &mut solved).map_err(&refusal)?;
            } else {
                solved.copy_from_slice(&rhs);
            }
            for i in 0..columns {
                result[i * rows + j] = solved[i];
            }
        }
        Ok(Some(result))
    }

    /// Deliver the heat leaving `source` to `sinks` by fraction. Fractions
    /// below one in total need `remainder`, a named sink outside the system.
    ///
    /// A receiver may be named by several routes: it receives the sum of
    /// their shares, and those routes are audited together. A source belongs
    /// to one route, and a receiver of a route takes no other connection.
    ///
    /// # Errors
    /// Wrong roles or carriers, bad fractions, a missing sink, a bad
    /// temperature, a port named twice, or a port already connected to
    /// anything but another route's delivery.
    pub fn heat_route(
        &mut self,
        source: PortRef,
        sinks: &[(PortRef, f64)],
        remainder: Option<HeatSink>,
        temperature: RouteTemperature,
    ) -> Result<(), AdmissionError> {
        let heat_source = "a heat port that receives temperature";
        let heat_sink = "a heat port that receives heat rate";
        if self.spec(source).carrier() != Carrier::Heat {
            return Err(AdmissionError::Role {
                port: self.label(source),
                needs: heat_source,
            });
        }
        self.need_role(source, PortRole::EffortIn, heat_source)?;
        self.need_scalar_heat(source)?;
        let mut sum = 0.0;
        for &(sink, fraction) in sinks {
            if self.spec(sink).carrier() != Carrier::Heat {
                return Err(AdmissionError::Role {
                    port: self.label(sink),
                    needs: heat_sink,
                });
            }
            self.need_role(sink, PortRole::FlowIn, heat_sink)?;
            self.need_scalar_heat(sink)?;
            if !(fraction > 0.0 && fraction <= 1.0) {
                return Err(AdmissionError::Fractions { sum: fraction });
            }
            sum += fraction;
        }
        let slack = 8.0 * f64::EPSILON * (sinks.len() as f64 + 1.0);
        if !(sum <= 1.0 + slack) {
            return Err(AdmissionError::Fractions { sum });
        }
        let unallocated = (1.0 - sum).max(0.0);
        if let RouteTemperature::Fixed(kelvin) = temperature
            && !(kelvin.is_finite() && kelvin > 0.0)
        {
            return Err(AdmissionError::Temperature { kelvin });
        }
        match &remainder {
            Some(sink) if !(sink.temperature_k.is_finite() && sink.temperature_k > 0.0) => {
                return Err(AdmissionError::Temperature {
                    kelvin: sink.temperature_k,
                });
            }
            None if unallocated > slack => {
                return Err(AdmissionError::SinkRequired { unallocated });
            }
            None if sinks.is_empty() => return Err(AdmissionError::Empty),
            _ => {}
        }
        // A sink named before is the same place: one ledger row, and so one
        // temperature.
        let known = remainder
            .as_ref()
            .and_then(|sink| self.sinks.iter().position(|known| known.name == sink.name));
        if let (Some(position), Some(sink)) = (known, &remainder)
            && self.sinks[position].temperature_k.to_bits() != sink.temperature_k.to_bits()
        {
            return Err(AdmissionError::SinkTemperature {
                name: sink.name.as_str().to_owned(),
                declared_k: self.sinks[position].temperature_k,
                repeated_k: sink.temperature_k,
            });
        }
        let mut all = Vec::with_capacity(sinks.len() + 1);
        all.push(source);
        all.extend(sinks.iter().map(|(sink, _)| *sink));
        for (index, &port) in all.iter().enumerate() {
            let shared = index > 0 && self.route_receiver[port.node][port.port];
            if (self.used[port.node][port.port] && !shared) || all[..index].contains(&port) {
                return Err(AdmissionError::AlreadyConnected {
                    port: self.label(port),
                });
            }
        }
        // Every check has passed: only now does the builder change.
        self.take(&all);
        for &(sink, _) in sinks {
            self.route_receiver[sink.node][sink.port] = true;
        }
        let remainder = remainder.map(|sink| {
            let temperature_k = sink.temperature_k;
            let position = known.unwrap_or_else(|| {
                self.sinks.push(sink);
                self.sinks.len() - 1
            });
            (position, unallocated, temperature_k)
        });
        self.connections.push(Connection::HeatRoute {
            source,
            sinks: sinks.to_vec(),
            remainder,
            temperature,
        });
        Ok(())
    }

    /// Copy a signal output to a signal input. One output may feed several
    /// inputs.
    ///
    /// # Errors
    /// Wrong roles, mismatched widths, or an input already driven.
    pub fn signal(&mut self, from: PortRef, to: PortRef) -> Result<(), AdmissionError> {
        self.need_role(from, PortRole::SignalOut, "a signal output")?;
        self.need_role(to, PortRole::SignalIn, "a signal input")?;
        self.need_match(from, to)?;
        self.check_free(&[to])?;
        self.take(&[to]);
        self.connections.push(Connection::Signal { from, to });
        Ok(())
    }

    /// Map a signal output to an input of possibly different width.
    ///
    /// `map` is row-major with `to.width()` rows and `from.width()`
    /// columns. Each input receives the corresponding row's weighted sum
    /// of the output. A row such as `[0, 1, 0]` selects a controller's
    /// second output for a scalar actuator; multiple connections may read
    /// the same output. Negative gains, zero rows and rank-deficient maps
    /// are allowed. The coefficients supply any conversion between the
    /// authored signal coordinates; no units are inferred.
    ///
    /// Signals carry no physical power. This connection adds no storage,
    /// delay or controller state, and is not a power-port transformer.
    /// Its fixed coefficients enter the execution plan, including loop
    /// tangents, and the system's durable problem identity.
    ///
    /// # Errors
    /// Wrong roles, a matrix with the wrong number of entries, a nonfinite
    /// coefficient, or an input already driven. Refusal leaves the builder
    /// unchanged.
    pub fn signal_map(
        &mut self,
        from: PortRef,
        to: PortRef,
        map: Vec<f64>,
    ) -> Result<(), AdmissionError> {
        self.need_role(from, PortRole::SignalOut, "a signal output")?;
        self.need_role(to, PortRole::SignalIn, "a signal input")?;
        let rows = self.spec(to).width();
        let columns = self.spec(from).width();
        if rows.checked_mul(columns) != Some(map.len()) {
            return Err(AdmissionError::MapShape {
                rows,
                columns,
                entries: map.len(),
            });
        }
        for (index, &value) in map.iter().enumerate() {
            if !value.is_finite() {
                return Err(AdmissionError::MapCoefficient { index, value });
            }
        }
        self.check_free(&[to])?;
        self.take(&[to]);
        self.connections
            .push(Connection::SignalMap { from, to, map });
        Ok(())
    }

    /// Prescribe the input side of `port` from outside the system.
    ///
    /// # Errors
    /// A port with no input side, or a port already connected.
    pub fn boundary(&mut self, port: PortRef, value: BoundaryFn) -> Result<(), AdmissionError> {
        self.scheduled_boundary(port, value, Vec::new())
    }

    /// Prescribe a port input and the absolute times [s] at which its law
    /// may change. The immutable schedule must be finite and strictly
    /// increasing; events at or before the accepted clock are skipped.
    ///
    /// The ordinary step negotiation ends at the next event, including
    /// during adaptive trials and checkpoint replay. The closure still
    /// supplies the value for the admitted interval. Smooth inputs need
    /// no events; scheduling a knot does not bound error between knots.
    ///
    /// # Errors
    /// A port with no input side, an already connected port, or an invalid
    /// schedule. A refusal claims no port and retains no part of the schedule.
    pub fn scheduled_boundary(
        &mut self,
        port: PortRef,
        value: BoundaryFn,
        event_times_s: Vec<f64>,
    ) -> Result<(), AdmissionError> {
        if self.spec(port).input_width() == 0 {
            return Err(AdmissionError::Role {
                port: self.label(port),
                needs: "a port with an input side",
            });
        }
        for (index, &time_s) in event_times_s.iter().enumerate() {
            if !time_s.is_finite() || (index > 0 && time_s <= event_times_s[index - 1]) {
                return Err(AdmissionError::BoundarySchedule {
                    port: self.label(port),
                    index,
                    time_s,
                });
            }
        }
        self.check_free(&[port])?;
        self.take(&[port]);
        self.boundaries.push((port, value));
        self.boundary_events.push(event_times_s);
        Ok(())
    }

    /// Check the description and build the system.
    ///
    /// # Errors
    /// [`AdmissionError::Unconnected`] for a port that exchanges power or
    /// needs an input and is connected to nothing.
    #[allow(clippy::too_many_lines)]
    pub fn seal(self) -> Result<System, AdmissionError> {
        let count = self.nodes.len();
        let mut input_start = Vec::with_capacity(count + 1);
        let mut output_start = Vec::with_capacity(count + 1);
        let mut port_start = Vec::with_capacity(count + 1);
        let (mut inputs, mut outputs, mut ports) = (0_usize, 0_usize, 0_usize);
        for (node, layout) in self.nodes.iter().zip(&self.layouts) {
            input_start.push(inputs);
            output_start.push(outputs);
            port_start.push(ports);
            inputs += layout.input_len();
            outputs += layout.output_len();
            ports += node.ports().len();
        }
        input_start.push(inputs);
        output_start.push(outputs);
        port_start.push(ports);

        for (node, used) in self.used.iter().enumerate() {
            for (port, &taken) in used.iter().enumerate() {
                let spec = &self.nodes[node].ports()[port];
                // The end inputs of a load line are wired below, by the
                // kernel.
                let wired_below = self.nodes[node]
                    .line_ends()
                    .iter()
                    .flatten()
                    .any(|&end| end == port);
                if !taken && !wired_below && spec.role() != PortRole::SignalOut {
                    return Err(AdmissionError::Unconnected {
                        port: self.label(PortRef { node, port }),
                    });
                }
            }
        }

        let input_of = |port: PortRef| -> Range<usize> {
            let range = self.layouts[port.node].input_range(port.port);
            input_start[port.node] + range.start..input_start[port.node] + range.end
        };
        let output_of = |port: PortRef| -> Range<usize> {
            let range = self.layouts[port.node].output_range(port.port);
            output_start[port.node] + range.start..output_start[port.node] + range.end
        };

        let mut drivers = vec![Driver::Unset; inputs];
        for connection in &self.connections {
            match connection {
                Connection::CommonEffort { setter, members }
                | Connection::CommonFlow { setter, members } => {
                    let common_effort = matches!(connection, Connection::CommonEffort { .. });
                    // Common effort: members copy the setter, the setter gets
                    // minus the members' sum. Common flow: members get minus
                    // the setter, the setter gets the members' sum. A member's
                    // ratio multiplies both of its directions, so the powers
                    // cancel; a ratio of one leaves the coefficients exact.
                    let (to_member, to_setter) = if common_effort {
                        (1.0, -1.0)
                    } else {
                        (-1.0, 1.0)
                    };
                    let setter_out = output_of(*setter);
                    for (offset, index) in input_of(*setter).enumerate() {
                        let terms = members
                            .iter()
                            .map(|(member, ratio)| {
                                (output_of(*member).start + offset, to_setter * ratio)
                            })
                            .collect();
                        drivers[index] = Driver::Linear(terms);
                    }
                    for (member, ratio) in members {
                        for (offset, index) in input_of(*member).enumerate() {
                            drivers[index] = Driver::Linear(vec![(
                                setter_out.start + offset,
                                to_member * ratio,
                            )]);
                        }
                    }
                }
                Connection::Transformer { a, b, ratio } => {
                    for (offset, index) in input_of(*a).enumerate() {
                        drivers[index] =
                            Driver::Linear(vec![(output_of(*b).start + offset, *ratio)]);
                    }
                    for (offset, index) in input_of(*b).enumerate() {
                        drivers[index] =
                            Driver::Linear(vec![(output_of(*a).start + offset, -*ratio)]);
                    }
                }
                Connection::PowerMap { members, b } => {
                    let rows = self.spec(*b).width();
                    for MapMember { a, map, effort_map } in members {
                        let columns = self.spec(*a).width();
                        for (column, index) in input_of(*a).enumerate() {
                            let terms = (0..rows)
                                .filter_map(|row| {
                                    let coefficient = effort_map
                                        .as_ref()
                                        .map_or(map[row * columns + column], |adjoint| {
                                            adjoint[column * rows + row]
                                        });
                                    (coefficient != 0.0)
                                        .then_some((output_of(*b).start + row, coefficient))
                                })
                                .collect();
                            drivers[index] = Driver::Linear(terms);
                        }
                    }
                    // The members' terms follow one another in member order;
                    // one member gives the plain map's terms, in its order.
                    for (row, index) in input_of(*b).enumerate() {
                        let terms = members
                            .iter()
                            .flat_map(|MapMember { a, map, .. }| {
                                let columns = self.spec(*a).width();
                                let start = output_of(*a).start;
                                (0..columns).filter_map(move |column| {
                                    let coefficient = map[row * columns + column];
                                    (coefficient != 0.0).then_some((start + column, -coefficient))
                                })
                            })
                            .collect();
                        drivers[index] = Driver::Linear(terms);
                    }
                }
                Connection::HeatRoute {
                    source,
                    sinks,
                    remainder,
                    temperature,
                } => {
                    let source_out = output_of(*source).start;
                    for (sink, fraction) in sinks {
                        let share = (source_out, -*fraction);
                        match &mut drivers[input_of(*sink).start] {
                            // Another route already delivers here.
                            Driver::Linear(shares) => shares.push(share),
                            slot => *slot = Driver::Linear(vec![share]),
                        }
                    }
                    drivers[input_of(*source).start] = match temperature {
                        RouteTemperature::Fixed(kelvin) => Driver::Fixed(*kelvin),
                        RouteTemperature::SinkEquivalent => {
                            let terms: Vec<(usize, f64)> = sinks
                                .iter()
                                .map(|(sink, fraction)| (output_of(*sink).start, *fraction))
                                .collect();
                            let (fixed, extra) = remainder
                                .map_or((0.0, 0.0), |(_, fraction, kelvin)| {
                                    (fraction / kelvin, fraction)
                                });
                            let total = sinks.iter().map(|(_, f)| *f).sum::<f64>() + extra;
                            Driver::EquivalentTemperature {
                                terms,
                                fixed,
                                total,
                            }
                        }
                    };
                }
                Connection::Signal { from, to } => {
                    let from_out = output_of(*from).start;
                    for (offset, index) in input_of(*to).enumerate() {
                        drivers[index] = Driver::Linear(vec![(from_out + offset, 1.0)]);
                    }
                }
                Connection::SignalMap { from, to, map } => {
                    let from_out = output_of(*from).start;
                    let columns = self.spec(*from).width();
                    for (row, index) in input_of(*to).enumerate() {
                        let terms = (0..columns)
                            .filter_map(|column| {
                                let coefficient = map[row * columns + column];
                                (coefficient != 0.0).then_some((from_out + column, coefficient))
                            })
                            .collect();
                        drivers[index] = Driver::Linear(terms);
                    }
                }
            }
        }
        for (boundary, (port, _)) in self.boundaries.iter().enumerate() {
            for (component, index) in input_of(*port).enumerate() {
                drivers[index] = Driver::Boundary {
                    boundary,
                    component,
                };
            }
        }

        // Which component owns each output and each input.
        let owner = |starts: &[usize], total: usize| -> Vec<usize> {
            let mut owners = Vec::with_capacity(total);
            for node in 0..count {
                owners.extend(core::iter::repeat_n(node, starts[node + 1] - starts[node]));
            }
            owners
        };
        let output_owner = owner(&output_start, outputs);
        let input_owner = owner(&input_start, inputs);

        // The end of a step at the ports of a load line. A port that names
        // an end input is driven there by the sum that drives its flow,
        // taken over what its neighbours return as the END of their flows:
        // the same outputs' companions, with the same signs and ratios. A
        // port that names none is joined only to neighbours whose flow ends
        // the step by the midpoint relation, unless its line reads only the
        // means of its flows: then it is joined to any.
        for node in 0..count {
            let Some(line_ports) = self.nodes[node].line_ports() else {
                continue;
            };
            let ends = self.nodes[node].line_ends();
            let mean_only = self.nodes[node].reads_mean_flows_only();
            for (position, &port) in line_ports.iter().enumerate() {
                let refuse = |reason: &'static str| AdmissionError::LineEnd {
                    port: self.label(PortRef { node, port }),
                    reason,
                };
                let flows = input_of(PortRef { node, port });
                let end_inputs = match ends.get(position).copied().flatten() {
                    Some(end_port) => {
                        let fits = self.nodes[node].ports().get(end_port).is_some_and(|spec| {
                            spec.carrier() == Carrier::Signal && spec.role() == PortRole::SignalIn
                        });
                        if !fits || self.used[node][end_port] {
                            return Err(refuse(
                                "its end input must be a signal input that nothing is connected \
                                 to: the kernel makes that wire",
                            ));
                        }
                        let range = input_of(PortRef {
                            node,
                            port: end_port,
                        });
                        if range.len() != flows.len() {
                            return Err(refuse("its end input has not the width of the port"));
                        }
                        Some(range)
                    }
                    None if mean_only => continue,
                    None => None,
                };
                for (offset, flow) in flows.enumerate() {
                    let Driver::Linear(terms) = &drivers[flow] else {
                        // A flow prescribed from outside ends its step as
                        // it is held, or by the span the component is told.
                        if end_inputs.is_some() {
                            return Err(refuse(
                                "its flow is prescribed, and a prescribed flow has no end to \
                                 tell: the port takes no end input",
                            ));
                        }
                        continue;
                    };
                    let terms = terms.clone();
                    let mut end_terms = Vec::with_capacity(terms.len());
                    let (mut told, mut midpoint) = (0_usize, 0_usize);
                    for (source, coefficient) in terms {
                        let from = output_owner[source];
                        let local = source - output_start[from];
                        let from_port = (0..self.nodes[from].ports().len())
                            .find(|&port| self.layouts[from].output_range(port).contains(&local))
                            .expect("every output belongs to a port of its component");
                        let within = local - self.layouts[from].output_range(from_port).start;
                        match self.nodes[from].end_of_step(from_port) {
                            EndOfStep::Midpoint => midpoint += 1,
                            EndOfStep::Untold => {
                                return Err(refuse(
                                    "a neighbour's flow does not end its step by the midpoint \
                                     relation, and it does not tell its end",
                                ));
                            }
                            EndOfStep::Told(companion) => {
                                let fits =
                                    self.nodes[from].ports().get(companion).is_some_and(|spec| {
                                        spec.carrier() == Carrier::Signal
                                            && spec.role() == PortRole::SignalOut
                                    });
                                let range = if fits {
                                    self.layouts[from].output_range(companion)
                                } else {
                                    0..0
                                };
                                if range.len() != self.layouts[from].output_range(from_port).len() {
                                    return Err(refuse(
                                        "a neighbour names, for the end of its flow, a port \
                                         that is not a signal output of the flow's width",
                                    ));
                                }
                                told += 1;
                                end_terms
                                    .push((output_start[from] + range.start + within, coefficient));
                            }
                        }
                    }
                    match (&end_inputs, told, midpoint) {
                        (None, 0, _) => {}
                        (None, _, _) => {
                            return Err(refuse(
                                "a neighbour tells the end of its flow, which does not end its \
                                 step by the midpoint relation, and the port takes no end input",
                            ));
                        }
                        (Some(_), 0, _) => {
                            return Err(refuse(
                                "it takes an end input, and no neighbour tells the end of its \
                                 flow: they end their steps by the midpoint relation",
                            ));
                        }
                        (Some(range), _, 0) => {
                            drivers[range.start + offset] = Driver::Linear(end_terms);
                        }
                        (Some(_), _, _) => {
                            return Err(refuse(
                                "some of its neighbours tell the end of their flow and others \
                                 do not",
                            ));
                        }
                    }
                }
            }
        }

        let mut successors: Vec<Vec<usize>> = vec![Vec::new(); count];
        let mut sources = Vec::new();
        for (index, driver) in drivers.iter().enumerate() {
            sources.clear();
            driver.sources(&mut sources);
            for &source in &sources {
                let (from, to) = (output_owner[source], input_owner[index]);
                if !successors[from].contains(&to) {
                    successors[from].push(to);
                }
            }
        }
        for list in &mut successors {
            list.sort_unstable();
        }
        let mut block_of = vec![0_usize; count];
        let node_blocks = blocks_in_dependency_order(&successors);
        for (block, nodes) in node_blocks.iter().enumerate() {
            for &node in nodes {
                block_of[node] = block;
            }
        }
        let mut blocks: Vec<Block> = node_blocks
            .into_iter()
            .map(|nodes| Block {
                nodes,
                unknowns: Vec::new(),
                known: Vec::new(),
            })
            .collect();
        for (index, driver) in drivers.iter().enumerate() {
            sources.clear();
            driver.sources(&mut sources);
            let block = block_of[input_owner[index]];
            if sources
                .iter()
                .any(|&source| block_of[output_owner[source]] == block)
            {
                blocks[block].unknowns.push(index);
            }
        }
        for block in &mut blocks {
            for &node in &block.nodes {
                for index in input_start[node]..input_start[node + 1] {
                    if !block.unknowns.contains(&index) {
                        block.known.push(index);
                    }
                }
            }
        }
        // A component on a load line whose flows are solved in a loop: the
        // drivers of those flows gain a term per effort of the component,
        // for the line's compliance, and the block keeps the line.
        let mut lines: Vec<Vec<Line>> = Vec::new();
        lines.resize_with(blocks.len(), Vec::new);
        let mut line_of = vec![(usize::MAX, usize::MAX); count];
        for node in 0..count {
            let Some(ports) = self.nodes[node].line_ports() else {
                continue;
            };
            let block = block_of[node];
            let mut places = Vec::new();
            for &port in ports {
                let flows = self.layouts[node].input_range(port);
                let efforts = self.layouts[node].output_range(port);
                for (flow, effort) in flows.zip(efforts) {
                    let input = input_start[node] + flow;
                    let unknown = blocks[block]
                        .unknowns
                        .iter()
                        .position(|&index| index == input)
                        .unwrap_or(usize::MAX);
                    places.push((input, output_start[node] + effort, unknown));
                }
            }
            if places.iter().all(|&(_, _, unknown)| unknown == usize::MAX) {
                continue;
            }
            let own = places.len();
            for &(input, _, unknown) in &places {
                if unknown == usize::MAX {
                    continue;
                }
                if let Driver::Linear(terms) = &mut drivers[input] {
                    let mut terms = core::mem::take(terms);
                    terms.extend(places.iter().map(|&(_, effort, _)| (effort, 0.0)));
                    drivers[input] = Driver::OnLine { terms, own };
                }
            }
            // The end inputs wired above are unknowns of the block like
            // the flows, and the line has a row for each.
            let mut ends = Vec::new();
            for (position, _) in ports.iter().enumerate() {
                let Some(end_port) = self.nodes[node]
                    .line_ends()
                    .get(position)
                    .copied()
                    .flatten()
                else {
                    continue;
                };
                for end in self.layouts[node].input_range(end_port) {
                    let input = input_start[node] + end;
                    let unknown = blocks[block]
                        .unknowns
                        .iter()
                        .position(|&index| index == input)
                        .unwrap_or(usize::MAX);
                    if unknown != usize::MAX
                        && let Driver::Linear(terms) = &mut drivers[input]
                    {
                        let mut terms = core::mem::take(terms);
                        terms.extend(places.iter().map(|&(_, effort, _)| (effort, 0.0)));
                        drivers[input] = Driver::OnLine { terms, own };
                    }
                    ends.push((input, unknown));
                }
            }
            line_of[node] = (block, lines[block].len());
            lines[block].push(Line::new(node, places, ends));
        }
        let mut block_work: Vec<Option<Box<BlockWork>>> = blocks
            .iter()
            .zip(&lines)
            .map(|(block, line)| {
                // A part without a declared tangent is differenced, and a
                // difference quotient is rounded at the point it is taken
                // at: its slopes are not the same numbers from one step to
                // the next, so factors made from them are not kept. (A
                // component on a load line has no declared tangent, so a
                // block with one keeps none either.)
                let affine = block.nodes.iter().all(|&node| {
                    self.nodes[node].class() == Class::ExactLinear && self.nodes[node].has_tangent()
                });
                let single_line_node = (line.len() == 1).then(|| line[0].node);
                let affine_line_nodes = single_line_node.is_some()
                    && block.nodes.iter().all(|&node| {
                        Some(node) == single_line_node
                            || (self.nodes[node].class() == Class::ExactLinear
                                && self.nodes[node].has_tangent())
                    });
                let mut work = BlockWork::plan(
                    block,
                    &drivers,
                    &input_owner,
                    &input_start,
                    &output_start,
                    &self.nodes,
                    &self.layouts,
                    affine,
                    single_line_node,
                    affine_line_nodes,
                );
                if line.is_empty() {
                    work.scalar = self.scalar_plan(block, &drivers, &input_owner, &output_owner);
                }
                if !line.is_empty() {
                    let declares = |node: usize| self.nodes[node].has_tangent();
                    work.found =
                        Found::plan(block, &input_owner, &input_start, &output_start, &declares);
                }
                Some(Box::new(work))
            })
            .collect();

        // Tolerance group and label of every input. Power and heat inputs of
        // one carrier and side are compared with the largest of their kind in
        // the block. Stream FlowIn rates (mass, enthalpy, and carried species)
        // are audited per connection against each connection's own flow scale,
        // so each Stream FlowIn wire gets its own singleton group (like
        // signals) and never stops early on a larger sibling branch's scale.
        let mut groups = Vec::new();
        let mut singleton_inputs = Vec::new();
        let mut input_group = vec![0_usize; inputs];
        let mut input_label = vec![String::new(); inputs];
        let mut input_is_temperature = vec![false; inputs];
        let mut input_is_energy_rate = vec![false; inputs];
        // For 3-D spatial power ports (`force`/`velocity`, `torque`/`omega`),
        // SO(3) frame rotation mixes all three components, so each component
        // carries `O(eps)` roundoff of the whole vector's norm rather than of
        // that single component alone (which vanishes at zero crossings).
        let mut input_vec_range: Vec<(usize, usize)> = (0..inputs).map(|i| (i, i + 1)).collect();
        for node in 0..count {
            for (port, spec) in self.nodes[node].ports().iter().enumerate() {
                let reference = PortRef { node, port };
                let range = input_of(reference);
                let is_spatial_vec3 = range.len() == 3
                    && matches!(
                        spec.carrier(),
                        Carrier::Power(
                            fs_ports::PortKind::MechanicalForceVelocity
                                | fs_ports::PortKind::RotationalTorqueAngularVelocity
                        )
                    );
                for (offset, index) in range.clone().enumerate() {
                    if spec.carrier() == Carrier::Signal
                        || (spec.carrier() == Carrier::Stream && spec.role() == PortRole::FlowIn)
                    {
                        singleton_inputs.push(index);
                    } else {
                        input_group[index] = tolerance_group(&mut groups, spec, offset);
                    }
                    input_label[index] = self.label(reference);
                    input_is_temperature[index] =
                        spec.carrier() == Carrier::Heat && spec.role() == PortRole::EffortIn;
                    input_is_energy_rate[index] = match (spec.carrier(), spec.role()) {
                        (Carrier::Heat, PortRole::FlowIn) => true,
                        (Carrier::Stream, PortRole::FlowIn) => offset == STREAM_ENTHALPY_RATE,
                        _ => false,
                    };
                    if is_spatial_vec3 {
                        input_vec_range[index] = (range.start, range.end);
                    }
                }
            }
        }
        let mut group_count = groups.len();
        for index in singleton_inputs {
            input_group[index] = group_count;
            group_count += 1;
        }
        // Every claimed port got a driver above; an input without one would
        // be read as NaN by the first step, so it is refused here instead.
        if let Some(index) = drivers
            .iter()
            .position(|driver| matches!(driver, Driver::Unset))
        {
            return Err(AdmissionError::Unconnected {
                port: input_label[index].clone(),
            });
        }

        let ledger = Ledger {
            nodes: self
                .names
                .iter()
                .enumerate()
                .map(|(index, name)| NodeAccount {
                    name: name.clone(),
                    carried: vec![
                        None;
                        self.nodes[index]
                            .ports()
                            .iter()
                            .map(PortSpec::carried_quantities)
                            .max()
                            .unwrap_or(0)
                    ],
                    has_streams: self.nodes[index]
                        .ports()
                        .iter()
                        .any(|port| port.carrier() == Carrier::Stream),
                    ..NodeAccount::default()
                })
                .collect(),
            connections: self
                .connections
                .iter()
                .map(|connection| {
                    let mut members = Vec::new();
                    connection.energy_members(&mut members);
                    let carried = members
                        .iter()
                        .map(|port| self.spec(*port).carried_quantities())
                        .max()
                        .unwrap_or(0);
                    ConnectionAccount {
                        carried_defect: vec![Account::default(); carried],
                        ..ConnectionAccount::default()
                    }
                })
                .collect(),
            boundaries: self
                .boundaries
                .iter()
                .map(|(port, _)| BoundaryAccount {
                    port: self.label(*port),
                    carried_in: vec![Account::default(); self.spec(*port).carried_quantities()],
                    ..BoundaryAccount::default()
                })
                .collect(),
            sinks: self
                .sinks
                .iter()
                .map(|sink| SinkAccount {
                    name: sink.name.as_str().to_owned(),
                    ..SinkAccount::default()
                })
                .collect(),
            ..Ledger::default()
        };
        let boundary_values: Vec<Vec<f64>> = self
            .boundaries
            .iter()
            .map(|(port, _)| vec![0.0; self.spec(*port).input_width()])
            .collect();
        let widest_output = self
            .layouts
            .iter()
            .map(PortLayout::output_len)
            .max()
            .unwrap_or(0);
        let widest_input = self
            .layouts
            .iter()
            .map(PortLayout::input_len)
            .max()
            .unwrap_or(0);
        // Heat routes that share a receiver are audited together: that
        // port's energy is the sum of what each of them delivered. The group
        // is kept under its first connection; the others keep an empty list.
        let mut audit_groups: Vec<Vec<usize>> = (0..self.connections.len())
            .map(|index| vec![index])
            .collect();
        let mut leader: Vec<usize> = (0..self.connections.len()).collect();
        for later in 0..self.connections.len() {
            let Connection::HeatRoute { sinks: mine, .. } = &self.connections[later] else {
                continue;
            };
            for earlier in 0..later {
                let Connection::HeatRoute { sinks: theirs, .. } = &self.connections[earlier] else {
                    continue;
                };
                let shares = mine
                    .iter()
                    .any(|(port, _)| theirs.iter().any(|(other, _)| other == port));
                let (keep, merge) = (
                    leader[earlier].min(leader[later]),
                    leader[earlier].max(leader[later]),
                );
                if shares && keep != merge {
                    let moved = core::mem::take(&mut audit_groups[merge]);
                    for &index in &moved {
                        leader[index] = keep;
                    }
                    audit_groups[keep].extend(moved);
                    audit_groups[keep].sort_unstable();
                }
            }
        }

        for ((block, line), work) in blocks.iter().zip(&lines).zip(&mut block_work) {
            if let Some(work) = work.as_deref_mut() {
                work.has_energy_rate_unknown = block
                    .unknowns
                    .iter()
                    .any(|&index| input_is_energy_rate[index]);
                work.can_backtrack = line.is_empty()
                    && work.scalar.is_none()
                    && block
                        .nodes
                        .iter()
                        .any(|&node| self.nodes[node].class() == Class::Smooth)
                    && block.nodes.iter().all(|&node| {
                        matches!(self.nodes[node].class(), Class::ExactLinear | Class::Smooth)
                    });
                work.can_picard_recover = !work.can_backtrack
                    && line.is_empty()
                    && work.scalar.is_none()
                    && block
                        .nodes
                        .iter()
                        .any(|&node| self.nodes[node].class() == Class::NonSmooth);
            }
        }
        let any_node_has_streams = ledger.nodes.iter().any(|n| n.has_streams);
        let any_carried = ledger
            .nodes
            .iter()
            .any(|n| !n.carried.is_empty())
            || ledger
                .connections
                .iter()
                .any(|c| !c.carried_defect.is_empty())
            || ledger
                .boundaries
                .iter()
                .any(|b| !b.carried_in.is_empty());
        let node_has_heat: Vec<bool> = self
            .nodes
            .iter()
            .map(|node| {
                node.ports()
                    .iter()
                    .any(|port| port.carrier() == Carrier::Heat)
            })
            .collect();
        let mut audit_group_members: Vec<Vec<AuditMember>> = Vec::with_capacity(audit_groups.len());
        let mut audit_group_has_heat_remainder: Vec<bool> = Vec::with_capacity(audit_groups.len());
        let mut audit_group_has_streams: Vec<bool> = Vec::with_capacity(audit_groups.len());
        let mut scratch_group_members = Vec::new();
        for group in &audit_groups {
            let mut ports_seen = Vec::new();
            let mut has_remainder = false;
            for &connection in group {
                self.connections[connection].energy_members(&mut scratch_group_members);
                for port in &scratch_group_members {
                    if !ports_seen.contains(port) {
                        ports_seen.push(*port);
                    }
                }
                if matches!(
                    &self.connections[connection],
                    Connection::HeatRoute {
                        remainder: Some(_),
                        ..
                    }
                ) {
                    has_remainder = true;
                }
            }
            let has_streams = ports_seen
                .iter()
                .any(|port| self.spec(*port).carrier() == Carrier::Stream);
            let members = ports_seen
                .into_iter()
                .map(|port| {
                    let spec = self.spec(port);
                    let in_r = self.layouts[port.node].input_range(port.port);
                    let out_r = self.layouts[port.node].output_range(port.port);
                    let is_scalar_power = matches!(spec.carrier(), Carrier::Power(_))
                        && spec.field_metric().is_none()
                        && spec.width() == 1
                        && in_r.len() == 1
                        && out_r.len() == 1;
                    AuditMember {
                        port,
                        global_port: port_start[port.node] + port.port,
                        input_start: input_start[port.node] + in_r.start,
                        output_start: output_start[port.node] + out_r.start,
                        is_scalar_power,
                    }
                })
                .collect();
            audit_group_members.push(members);
            audit_group_has_heat_remainder.push(has_remainder);
            audit_group_has_streams.push(has_streams);
        }
        let has_boundary_events = self.boundary_events.iter().any(|events| !events.is_empty());

        let port_carried = self
            .nodes
            .iter()
            .flat_map(|node| {
                node.ports()
                    .iter()
                    .map(|port| vec![0.0; port.carried_quantities()])
            })
            .collect();
        let carried_audits = ledger
            .nodes
            .iter()
            .map(|node| vec![None; node.carried.len()])
            .collect();
        let connection_carried = ledger
            .connections
            .iter()
            .map(|connection| vec![0.0; connection.carried_defect.len()])
            .collect();
        let init_omega = AitkenConfig::default().initial_relaxation;
        let controller_blocks: Vec<BlockAcceleratorState> = blocks
            .iter()
            .map(|block| {
                let hist = if block.looped() { MAX_IQN_HISTORY } else { 0 };
                BlockAcceleratorState::new(block.unknowns.len(), hist, init_omega)
            })
            .collect();
        let accepted_controller = ControllerState {
            suggested_dt_s: None,
            blocks: controller_blocks,
        };
        let candidate_controller = accepted_controller.clone();
        let block_count = blocks.len();
        let waves = parallel::compute_waves(&blocks, &drivers, &input_owner, &output_start, count);
        let max_wave_len = waves.iter().map(Vec::len).max().unwrap_or(0);
        let boundary_bias: Vec<Vec<f64>> = boundary_values
            .iter()
            .map(|vals| vec![0.0; vals.len()])
            .collect();
        Ok(System {
            identity: Arc::new(()),
            names: self.names,
            nodes: self.nodes,
            layouts: self.layouts,
            accepted: self.accepted,
            candidate: self.candidate,
            connections: self.connections,
            audit_groups,
            audit_group_members,
            audit_group_has_heat_remainder,
            audit_group_has_streams,
            node_has_heat,
            any_node_has_streams,
            any_carried,
            boundaries: self.boundaries,
            boundary_events: self.boundary_events,
            has_boundary_events,
            boundary_values,
            boundary_bias,
            drivers,
            blocks,
            waves,
            wave_par_blocks: Vec::with_capacity(max_wave_len),
            wave_seq_blocks: Vec::with_capacity(max_wave_len),
            block_work,
            lines,
            line_of,
            step_scratch: Some(Box::new(StepScratch::default())),
            input_start,
            output_start,
            port_start,
            input_owner,
            input_group,
            input_label,
            input_is_temperature,
            input_is_energy_rate,
            input_vec_range,
            group_count,
            inputs: vec![0.0; inputs],
            outputs: vec![0.0; outputs],
            accepted_inputs: vec![0.0; inputs],
            accepted_outputs: vec![0.0; outputs],
            input_allowance: vec![0.0; inputs],
            accepted_allowance: vec![0.0; inputs],
            receipts: vec![Receipt::lossless(0.0, 0.0); count],
            accepted_receipts: vec![Receipt::lossless(0.0, 0.0); count],
            accepted_energy_j: vec![0.0; count],
            candidate_energy_j: vec![0.0; count],
            accepted_energy_generation: u64::MAX,
            candidate_energy_valid: false,
            port_energy: vec![0.0; ports],
            port_entropy: vec![0.0; ports],
            port_mass: vec![0.0; ports],
            port_carried,
            carried_audits,
            connection_carried,
            scratch_outputs: vec![0.0; widest_output],
            scratch_direction: vec![0.0; widest_input],
            scratch_first: vec![0.0; widest_output],
            scratch_kept: vec![0.0; widest_output],
            scratch_entries: vec![Entry::First; widest_output],
            unresolved: 0,
            time: Sum::default(),
            steps: 0,
            ledger,
            config: SolveConfig::default(),
            accepted_controller,
            candidate_controller,
            controller_dirty: false,
            accepted_generation: 0,
            solver_policy: BlockSolverPolicy::default(),
            block_precisions: vec![BlockPrecision::F64; block_count],
            all_blocks_f64: true,
            budgets: StepBudgets::default(),
            step_tracker: StepTracker::with_capacity(block_count),
            exec_mode: ExecMode::Deterministic,
            parallel_workers: 1,
            parallel_pool: None,
            last_account_reduction: None,
            by_own_size: false,
        })
    }
}

enum Trial {
    Done { iterations: u32 },
    Shorten { dt_s: f64 },
}

/// Precomputed port metadata for connection-level energy/entropy/mass audits.
#[derive(Clone, Copy)]
struct AuditMember {
    port: PortRef,
    global_port: usize,
    input_start: usize,
    output_start: usize,
    is_scalar_power: bool,
}

/// Lists a step fills and empties, kept between steps.
#[derive(Default)]
struct StepScratch {
    defects: Vec<f64>,
    mass_audits: Vec<Option<MassStepAudit>>,
    entropy_audits: Vec<Option<EntropyStepAudit>>,
    account_leaves: Vec<AccountStepReduction>,
    connection_rows: Vec<(f64, f64, f64)>,
    sink_heat: Vec<f64>,
}

/// What a looped block keeps between steps: the workspaces of its solve,
/// which residual rows read which component's outputs, and, for a block
/// that is affine throughout, the factors of its interface Jacobian.
#[derive(Default)]
struct BlockWork {
    /// A single monotone feedback coordinate, with the remaining graph
    /// evaluated in dependency order before the ordinary convergence audit.
    scalar: Option<ScalarPlan>,
    residual: Vec<f64>,
    /// Valid inputs before a Newton update. A smooth block can retract a
    /// refused update along this same correction without changing the state
    /// from which any component proposes.
    update_start: Vec<f64>,
    /// First-order size of the rounding in each residual: how strongly its
    /// driver's sources depend on the block's inputs, times the size of
    /// those inputs. Known after a tangent assembly.
    rounding: Vec<f64>,
    allowance: Vec<f64>,
    group_scale: Vec<f64>,
    gradient: Vec<(usize, f64)>,
    /// The interface Jacobian and its factors: the unknowns that are
    /// copies substituted, the rest eliminated together.
    condensed: Condensed,
    /// Per unknown, the part of `readers` that reads its owner's outputs.
    column_readers: Vec<Range<usize>>,
    /// Packed reader indices into `readers` after filtering by
    /// `Component::output_input_mask`, indexed per column by
    /// `col_active_ranges`.
    col_active_readers: Vec<usize>,
    col_active_ranges: Vec<Range<usize>>,
    /// Parallel to `col_active_readers`: true when this `(row, col)` Jacobian
    /// entry has a constant value at fixed `dt_s` (`Driver::Linear` +
    /// `has_tangent` + `output_nonlinear_mask` bit cleared).
    entry_static_linear: Vec<bool>,
    /// `(row, position in the owner's outputs, slope)` for every term of a
    /// driver of the block, grouped by the component whose output it
    /// reads, in row order and then in the driver's order. The slope of a
    /// driver that is not linear is remade before every assembly.
    readers: Vec<(usize, usize, f64)>,
    /// Per active entry in `col_active_readers`, where `condensed` keeps its
    /// entry in the Jacobian.
    slots: Vec<usize>,
    /// Condensed factorization with a single load-line owner's columns left
    /// out, used for load-line compliance and Woodbury tearing.
    line_condensed: Condensed,
    line_slots: Vec<usize>,
    line_slot_start: Vec<usize>,
    line_tear: Option<LineTear>,
    /// Rows whose driver's slopes depend on the outputs it reads, each with
    /// its part of `varying_terms`: per term of the driver, the reader that
    /// carries its slope (`usize::MAX` for a term that reads no output of
    /// this block; a heat route's receivers are always in its source's).
    varying: Vec<(usize, Range<usize>)>,
    varying_terms: Vec<usize>,
    /// Every component is exactly linear and declares its tangent, and
    /// every driver is linear, so the Jacobian is taken to depend on the
    /// step length and on nothing else: the kept factors and slopes are
    /// then the numbers a fresh assembly would form, and using them does
    /// not let an earlier step decide a later one.
    affine: bool,
    /// True when at least one unknown in this block is an energy rate
    /// (`Carrier::Heat` flow-in or stream enthalpy-rate flow-in).
    has_energy_rate_unknown: bool,
    /// Precomputed smooth-backtracking eligibility (fixed at seal).
    can_backtrack: bool,
    /// Precomputed non-smooth Picard recovery eligibility (fixed at seal).
    can_picard_recover: bool,
    /// Of an affine block: the step its factors were made for (NaN if it
    /// has none).
    kept_dt_s: f64,
    /// Every neighbour of a single-load-line block is `ExactLinear` with a
    /// declared tangent and every varying driver is a load line, so the
    /// neighbour factors, compliance matrix, and Woodbury `Z` basis depend
    /// on `dt_s` alone.
    affine_line: bool,
    kept_line_dt_s: f64,
    /// True when `!affine && line_tear.is_none()` and port-level sparsity
    /// proves every dynamic (nonlinear or varying-driver) Jacobian entry lies
    /// strictly in the feedforward follower tail (`!reaches_kept[row]`), so the
    /// kept Schur-complement LU factors and all static-linear Jacobian entries
    /// depend on `dt_s` alone and are cached across iterations and steps.
    linear_core_cached: bool,
    /// Number of static-linear entries stored at the front of `slopes` when
    /// `linear_core_cached` holds valid factors for `kept_linear_dt_s`.
    linear_slopes_len: usize,
    /// Columns that own at least one dynamic active reader (evaluated on warm
    /// linear-core-cached iterations instead of all `m` columns).
    dynamic_cols: Vec<usize>,
    /// Per entry of `dynamic_cols`, slice into `dynamic_entries` holding
    /// `(reader_idx, condensed_slot)` for that column's dynamic entries only.
    dynamic_col_ranges: Vec<Range<usize>>,
    dynamic_entries: Vec<(usize, usize)>,
    /// Unique `condensed` slots that receive at least one dynamic entry, and
    /// their static-linear baseline sum captured once per `dt_s`.
    dynamic_slots: Vec<usize>,
    dynamic_slot_base: Vec<f64>,
    /// Pre-allocated scratch holding `(row, col, slot, through)` for dynamic
    /// entries during cold linear-core assembly so static-linear entries land
    /// first in `slopes` and `dynamic_slot_base` captures the pure linear sum.
    dynamic_scratch: Vec<(usize, usize, usize, f64)>,
    /// Per column of a mixed nonlinear block without `linear_core_cached`:
    /// non-empty slice into `linear_col_outputs` when the column belongs to an
    /// active `Class::ExactLinear` owner with a declared `PortTangent`, so its
    /// output derivatives are evaluated once per `dt_s` and reused bit-for-bit.
    linear_col_ranges: Vec<Range<usize>>,
    linear_col_outputs: Vec<f64>,
    kept_linear_dt_s: f64,
    /// The Jacobian's entries off the identity as `(row, column, value)`,
    /// in the order the most recent assembly formed them: how the target
    /// of wire `row` moves with input `column`. An affine block reuses
    /// them with its factors at an unchanged step length. The second
    /// convergence test reads them, and only once the step it is judging
    /// has assembled or adopted them: nothing else crosses a step.
    slopes: Vec<(usize, usize, f64)>,
    /// Per wire, for the second convergence test: the rounding floor of
    /// its residual at the current inputs, and what the residuals of the
    /// other wires make of its target when carried once through `slopes`.
    floor: Vec<f64>,
    carried: Vec<f64>,
    /// Per wire, the size its residual is relative to: that of its
    /// tolerance group, or its own in a block with a load line.
    scale: Vec<f64>,
    /// Per wire of a block with a load line that is not a flow on the
    /// line: the rounding of the largest wire of its kind in the block.
    /// Zero for every other wire.
    kind_rounding: Vec<f64>,
    /// What finding the block's load line evaluated, kept for the solve's
    /// first pass. Empty for a block without a load line.
    found: Found,
    /// Pre-allocated fixed-point iterate vectors (current `x`, image `G(x)`,
    /// next `x_next`) and IQN-ILS scratch so warm fixed-point steps allocate nothing.
    /// The interface Newton solver borrows the vectors for the frozen search
    /// scale, floor and correction while judging each trial for convergence.
    fp_current: Vec<f64>,
    fp_image: Vec<f64>,
    fp_next: Vec<f64>,
    iqn_scratch: IqnIlsScratch,
    /// Retained Newton--Krylov and stage buffers for allocation-free warm steps.
    monolithic: modes::MonolithicWork,
}

impl BlockWork {
    /// Drop any cached Jacobian/load-line factors so the next solve rebuilds
    /// them freshly from the accepted state.
    fn invalidate_caches(&mut self) {
        self.kept_dt_s = f64::NAN;
        self.kept_line_dt_s = f64::NAN;
        self.kept_linear_dt_s = f64::NAN;
        self.linear_slopes_len = 0;
        self.found.clear();
    }

    /// Bytes of pre-allocated static workspace held by this block.
    fn workspace_bytes(&self, group_count: usize) -> usize {
        use core::mem::size_of;
        let vec_f64 = (self.residual.len()
            + self.update_start.len()
            + self.rounding.len()
            + self.allowance.len()
            + group_count
            + self.floor.len()
            + self.carried.len()
            + self.scale.len()
            + self.kind_rounding.len()
            + self.fp_current.len()
            + self.fp_image.len()
            + self.fp_next.len()
            + self.dynamic_slot_base.len()
            + self.linear_col_outputs.len())
            * size_of::<f64>();
        let structural = (self.column_readers.len()
            + self.col_active_ranges.len()
            + self.dynamic_col_ranges.len()
            + self.linear_col_ranges.len())
            * size_of::<Range<usize>>()
            + self.entry_static_linear.len() * size_of::<bool>()
            + self.readers.len() * size_of::<(usize, usize, f64)>()
            + (self.col_active_readers.len()
                + self.slots.len()
                + self.line_slots.len()
                + self.line_slot_start.len()
                + self.varying_terms.len()
                + self.dynamic_cols.len()
                + self.dynamic_slots.len())
                * size_of::<usize>()
            + self.dynamic_entries.len() * size_of::<(usize, usize)>()
            + self.dynamic_scratch.capacity() * size_of::<(usize, usize, usize, f64)>()
            + self.varying.len() * size_of::<(usize, Range<usize>)>()
            + self.slots.len() * size_of::<(usize, usize, f64)>();
        let found = self.found.inputs.len() * size_of::<f64>()
            + self.found.columns.len() * size_of::<f64>();
        vec_f64
            + structural
            + found
            + self.condensed.workspace_bytes()
            + self.line_condensed.workspace_bytes()
            + self.line_tear.as_ref().map_or(0, LineTear::workspace_bytes)
    }
    /// Workspaces and reader lists of `block`. `affine` says whether every
    /// component of it is exactly linear and declares its tangent.
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn plan(
        block: &Block,
        drivers: &[Driver],
        input_owner: &[usize],
        input_start: &[usize],
        output_start: &[usize],
        nodes: &[NodeSlot],
        layouts: &[PortLayout],
        affine: bool,
        line_node: Option<usize>,
        affine_line_nodes: bool,
    ) -> Self {
        let m = block.unknowns.len();
        // Rows whose driver is not linear, and room for where its terms go.
        let mut varying = Vec::new();
        let mut varying_terms = Vec::new();
        let mut terms_of_row = vec![usize::MAX; m];
        let mut sources = Vec::new();
        for (row, &target) in block.unknowns.iter().enumerate() {
            if matches!(drivers[target], Driver::Linear(_)) {
                continue;
            }
            sources.clear();
            drivers[target].sources(&mut sources);
            terms_of_row[row] = varying_terms.len();
            varying_terms.resize(varying_terms.len() + sources.len(), usize::MAX);
            varying.push((row, terms_of_row[row]..varying_terms.len()));
        }
        let mut readers = Vec::new();
        let mut of_node = Vec::with_capacity(block.nodes.len());
        for &node in &block.nodes {
            let outputs = output_start[node]..output_start[node + 1];
            let start = readers.len();
            for (row, &target) in block.unknowns.iter().enumerate() {
                if let Driver::Linear(terms) = &drivers[target] {
                    for &(source, slope) in terms {
                        if outputs.contains(&source) {
                            readers.push((row, source - outputs.start, slope));
                        }
                    }
                } else {
                    sources.clear();
                    drivers[target].sources(&mut sources);
                    for (term, &source) in sources.iter().enumerate() {
                        if outputs.contains(&source) {
                            varying_terms[terms_of_row[row] + term] = readers.len();
                            readers.push((row, source - outputs.start, 0.0));
                        }
                    }
                }
            }
            of_node.push(start..readers.len());
        }
        let column_readers: Vec<Range<usize>> = block
            .unknowns
            .iter()
            .map(|&index| {
                let position = block
                    .nodes
                    .binary_search(&input_owner[index])
                    .expect("an unknown belongs to a component of its block");
                of_node[position].clone()
            })
            .collect();
        let block_is_affine = affine && varying.is_empty();
        // Filter each column's readers by `Component::output_input_mask` and
        // tag each active reader with whether its entry is constant at fixed
        // `dt_s` (`output_nonlinear_mask` bit cleared + `Driver::Linear` +
        // `has_tangent`).
        let mut col_active_readers = Vec::new();
        let mut col_active_ranges = Vec::with_capacity(m);
        let mut entry_static_linear = Vec::new();
        for (column, &index) in block.unknowns.iter().enumerate() {
            let node = input_owner[index];
            let local = index - input_start[node];
            let port_count = nodes[node].ports().len();
            let can_mask = port_count <= 64;
            let in_bit = if can_mask {
                let in_port = (0..port_count)
                    .find(|&p| layouts[node].input_range(p).contains(&local))
                    .expect("unknown slot belongs to an input port of its owner");
                1_u64 << in_port
            } else {
                0
            };
            let node_has_tangent = nodes[node].has_tangent();
            let node_exact_linear = nodes[node].class() == Class::ExactLinear;
            let start = col_active_readers.len();
            for r_idx in column_readers[column].clone() {
                let (row, offset, _) = readers[r_idx];
                let (active, is_linear) = if can_mask {
                    let out_port = (0..port_count)
                        .find(|&p| layouts[node].output_range(p).contains(&offset))
                        .expect("reader offset belongs to an output port of its owner");
                    let dep = (nodes[node].output_input_mask(out_port) & in_bit) != 0;
                    let nl = (nodes[node].output_nonlinear_mask(out_port) & in_bit) != 0;
                    (dep, dep && !nl)
                } else {
                    (true, node_exact_linear)
                };
                if active {
                    col_active_readers.push(r_idx);
                    let static_lin = !block_is_affine
                        && line_node.is_none()
                        && node_has_tangent
                        && is_linear
                        && matches!(drivers[block.unknowns[row]], Driver::Linear(_));
                    entry_static_linear.push(static_lin);
                }
            }
            col_active_ranges.push(start..col_active_readers.len());
        }
        // Column `j` of the Jacobian has an entry in every row that reads an
        // output port of `j`'s owner whose `output_input_mask` depends on `j`.
        let pattern: Vec<Vec<usize>> = col_active_ranges
            .iter()
            .map(|range| {
                let mut rows: Vec<usize> = col_active_readers[range.clone()]
                    .iter()
                    .map(|&r_idx| readers[r_idx].0)
                    .collect();
                rows.sort_unstable();
                rows.dedup();
                rows
            })
            .collect();
        let condensed = Condensed::plan(&pattern);
        let mut slots = Vec::with_capacity(col_active_readers.len());
        for (column, range) in col_active_ranges.iter().enumerate() {
            for &r_idx in &col_active_readers[range.clone()] {
                slots.push(condensed.slot(readers[r_idx].0, column));
            }
        }
        let entries = slots.len();
        let (line_condensed, line_slots, line_slot_start, line_tear) = if let Some(ln) = line_node {
            let line_pattern: Vec<Vec<usize>> = pattern
                .iter()
                .enumerate()
                .map(|(column, rows)| {
                    if input_owner[block.unknowns[column]] == ln {
                        Vec::new()
                    } else {
                        rows.clone()
                    }
                })
                .collect();
            let line_condensed = Condensed::plan(&line_pattern);
            let mut line_slots = Vec::new();
            let mut line_slot_start = Vec::with_capacity(m);
            for (column, range) in col_active_ranges.iter().enumerate() {
                line_slot_start.push(line_slots.len());
                if input_owner[block.unknowns[column]] != ln {
                    line_slots.extend(
                        col_active_readers[range.clone()]
                            .iter()
                            .map(|&r_idx| line_condensed.slot(readers[r_idx].0, column)),
                    );
                }
            }
            let ln_pos = block
                .nodes
                .binary_search(&ln)
                .expect("a block's load-line component belongs to its block");
            let ln_outputs = output_start[ln]..output_start[ln + 1];
            let mut active_outputs = Vec::new();
            for &target in &block.unknowns {
                match &drivers[target] {
                    Driver::OnLine { terms, own } => {
                        for &(source, _) in &terms[..terms.len() - own] {
                            if ln_outputs.contains(&source) {
                                active_outputs.push(source - ln_outputs.start);
                            }
                        }
                    }
                    other => {
                        sources.clear();
                        other.sources(&mut sources);
                        for &source in &sources {
                            if ln_outputs.contains(&source) {
                                active_outputs.push(source - ln_outputs.start);
                            }
                        }
                    }
                }
            }
            active_outputs.sort_unstable();
            active_outputs.dedup();
            let line_tear = LineTear::plan(
                m,
                ln,
                &block.unknowns,
                input_owner,
                active_outputs,
                of_node[ln_pos].clone(),
            )
            .filter(|tear| line_condensed.kept() + tear.width() < condensed.kept());
            (line_condensed, line_slots, line_slot_start, line_tear)
        } else {
            (Condensed::default(), Vec::new(), Vec::new(), None)
        };
        let affine_line = line_node.is_some()
            && affine_line_nodes
            && varying
                .iter()
                .all(|&(row, _)| matches!(drivers[block.unknowns[row]], Driver::OnLine { .. }));
        // Check if every dynamic (nonlinear or varying-driver) active entry
        // lands strictly in the feedforward follower tail (never reaching any
        // kept unknown), allowing kept Schur-complement LU factors and all
        // static-linear entries to be cached across iterations and steps.
        let reaches_kept = condensed.reaches_kept();
        let mut any_static_linear = false;
        let mut any_dynamic_reaches_kept = false;
        let mut dynamic_cols = Vec::new();
        let mut dynamic_col_ranges = Vec::new();
        let mut dynamic_entries = Vec::new();
        let mut dynamic_slots = Vec::new();
        if !block_is_affine && line_node.is_none() {
            for (column, range) in col_active_ranges.iter().enumerate() {
                let d_start = dynamic_entries.len();
                for e in range.clone() {
                    if entry_static_linear[e] {
                        any_static_linear = true;
                    } else {
                        let r_idx = col_active_readers[e];
                        let row = readers[r_idx].0;
                        if reaches_kept[row] {
                            any_dynamic_reaches_kept = true;
                        }
                        let slot = slots[e];
                        dynamic_entries.push((r_idx, slot));
                        dynamic_slots.push(slot);
                    }
                }
                if dynamic_entries.len() > d_start {
                    dynamic_cols.push(column);
                    dynamic_col_ranges.push(d_start..dynamic_entries.len());
                }
            }
        }
        let linear_core_cached = !block_is_affine
            && line_node.is_none()
            && any_static_linear
            && !any_dynamic_reaches_kept
            && condensed.kept() > 0;
        let (dynamic_cols, dynamic_col_ranges, dynamic_entries, dynamic_slots, dynamic_slot_base, dynamic_scratch) =
            if linear_core_cached {
                dynamic_slots.sort_unstable();
                dynamic_slots.dedup();
                let n_slots = dynamic_slots.len();
                let n_dyn = dynamic_entries.len();
                (
                    dynamic_cols,
                    dynamic_col_ranges,
                    dynamic_entries,
                    dynamic_slots,
                    vec![0.0; n_slots],
                    Vec::with_capacity(n_dyn),
                )
            } else {
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())
            };
        // Fallback per-column ExactLinear cache for nonlinear blocks where
        // dynamic entries DO couple back into kept unknowns (`!linear_core_cached`).
        let mut linear_col_ranges = Vec::with_capacity(m);
        let mut linear_total = 0_usize;
        for (column, &index) in block.unknowns.iter().enumerate() {
            let node = input_owner[index];
            let active = !col_active_ranges[column].is_empty();
            if active
                && !block_is_affine
                && !linear_core_cached
                && line_node.is_none()
                && nodes[node].class() == Class::ExactLinear
                && nodes[node].has_tangent()
            {
                let width = output_start[node + 1] - output_start[node];
                let start = linear_total;
                linear_total += width;
                linear_col_ranges.push(start..linear_total);
            } else {
                linear_col_ranges.push(0..0);
            }
        }
        Self {
            scalar: None,
            residual: vec![0.0; m],
            update_start: vec![0.0; m],
            rounding: vec![0.0; m],
            allowance: vec![0.0; m],
            group_scale: Vec::new(),
            gradient: Vec::new(),
            condensed,
            column_readers,
            col_active_readers,
            col_active_ranges,
            entry_static_linear,
            readers,
            slots,
            line_condensed,
            line_slots,
            line_slot_start,
            line_tear,
            affine: block_is_affine,
            has_energy_rate_unknown: false,
            can_backtrack: false,
            can_picard_recover: false,
            varying,
            varying_terms,
            kept_dt_s: f64::NAN,
            affine_line,
            kept_line_dt_s: f64::NAN,
            linear_core_cached,
            linear_slopes_len: 0,
            dynamic_cols,
            dynamic_col_ranges,
            dynamic_entries,
            dynamic_slots,
            dynamic_slot_base,
            dynamic_scratch,
            linear_col_ranges,
            linear_col_outputs: vec![0.0; linear_total],
            kept_linear_dt_s: f64::NAN,
            // One entry per active Jacobian entry: an assembly never grows it.
            slopes: Vec::with_capacity(entries),
            floor: vec![0.0; m],
            carried: vec![0.0; m],
            scale: vec![0.0; m],
            kind_rounding: vec![0.0; m],
            found: Found::default(),
            fp_current: vec![0.0; m],
            fp_image: vec![0.0; m],
            fp_next: vec![0.0; m],
            iqn_scratch: if m > 0 {
                IqnIlsScratch::new(m, MAX_IQN_HISTORY)
            } else {
                IqnIlsScratch::default()
            },
            monolithic: modes::MonolithicWork::default(),
        }
    }
}

/// What finding a block's load line evaluated and still holds at the solve's
/// first pass (`solve_lent`): per component of the block that declares its
/// tangent, the inputs finding the line proposed it at, and per unknown the
/// column that tangent gave. Sized at seal, never in a step.
#[derive(Default)]
struct Found {
    /// Per position in the block's components: whether it declares its
    /// tangent (only such a component is kept), and whether it was kept.
    declares: Vec<bool>,
    proposed: Vec<bool>,
    /// Where each position's inputs start in `inputs`.
    input_start: Vec<usize>,
    inputs: Vec<f64>,
    /// Per unknown: the position of its owner in the block's components,
    /// whether its column was kept, and where it starts in `columns`.
    owner_position: Vec<usize>,
    column: Vec<bool>,
    column_start: Vec<usize>,
    columns: Vec<f64>,
    /// Per position, in the first pass of a step: kept at bit for bit the
    /// inputs it holds now, so its proposal and its columns are those.
    repeated: Vec<bool>,
}

impl Found {
    /// Room for every component's inputs and every unknown's column (its
    /// owner's outputs) of `block`; `declares` says whether a component
    /// declares its tangent.
    fn plan(
        block: &Block,
        input_owner: &[usize],
        input_start: &[usize],
        output_start: &[usize],
        declares: &dyn Fn(usize) -> bool,
    ) -> Self {
        let (mut starts, mut inputs) = (Vec::new(), 0_usize);
        for &node in &block.nodes {
            starts.push(inputs);
            inputs += input_start[node + 1] - input_start[node];
        }
        let (mut owner_position, mut column_start, mut columns) = (Vec::new(), Vec::new(), 0_usize);
        for &index in &block.unknowns {
            let owner = input_owner[index];
            owner_position.push(
                block
                    .nodes
                    .binary_search(&owner)
                    .expect("an unknown belongs to a component of its block"),
            );
            column_start.push(columns);
            columns += output_start[owner + 1] - output_start[owner];
        }
        let (components, unknowns) = (block.nodes.len(), block.unknowns.len());
        Self {
            declares: block.nodes.iter().map(|&node| declares(node)).collect(),
            proposed: vec![false; components],
            input_start: starts,
            inputs: vec![0.0; inputs],
            owner_position,
            column: vec![false; unknowns],
            column_start,
            columns: vec![0.0; columns],
            repeated: vec![false; components],
        }
    }

    /// Forget what an earlier finding of the line kept.
    fn clear(&mut self) {
        self.proposed.fill(false);
        self.column.fill(false);
    }

    /// Forget kept proposals while preserving cached `ExactLinear` neighbour
    /// tangent columns at an unchanged step length.
    fn clear_proposed(&mut self) {
        self.proposed.fill(false);
    }

    /// Keep `inputs`, at which the component at `position` was just
    /// proposed, if it declares its tangent.
    fn keep_inputs(&mut self, position: usize, inputs: &[f64]) {
        if self.declares[position] {
            let start = self.input_start[position];
            self.inputs[start..start + inputs.len()].copy_from_slice(inputs);
            self.proposed[position] = true;
        }
    }

    /// Keep `values`, the column of unknown `column` its owner's tangent
    /// gave, if the owner declares its tangent (a differenced column is not
    /// kept: differencing writes the owner's candidate).
    fn keep_column(&mut self, column: usize, values: &[f64]) {
        if self.declares[self.owner_position[column]] {
            let start = self.column_start[column];
            self.columns[start..start + values.len()].copy_from_slice(values);
            self.column[column] = true;
        }
    }

    /// Whether the component at `position` was kept at bit for bit `inputs`;
    /// recorded in `repeated` for the first assembly.
    fn repeats(&mut self, position: usize, inputs: &[f64]) -> bool {
        let start = self.input_start[position];
        self.repeated[position] = self.proposed[position]
            && inputs
                .iter()
                .zip(&self.inputs[start..start + inputs.len()])
                .all(|(now, then)| now.to_bits() == then.to_bits());
        self.repeated[position]
    }

    /// The kept column of unknown `column`, `width` long, if its owner
    /// repeats in this first pass.
    fn column_of(&self, column: usize, width: usize) -> Option<&[f64]> {
        if self.repeated[self.owner_position[column]] && self.column[column] {
            let start = self.column_start[column];
            Some(&self.columns[start..start + width])
        } else {
            None
        }
    }

    /// The kept column of unknown `column`, `width` long, for an `ExactLinear`
    /// neighbour whose declared tangent depends on `dt_s` alone.
    fn column_kept(&self, column: usize, width: usize) -> Option<&[f64]> {
        if self.column[column] {
            let start = self.column_start[column];
            Some(&self.columns[start..start + width])
        } else {
            None
        }
    }
}

/// Zero-allocation per-step evaluation, work, wall-clock, and block-diagnostic
/// tracker owned by [`System`].
#[derive(Default)]
struct StepTracker {
    evaluations: u64,
    work_units: u64,
    wall_start: Option<std::time::Instant>,
    diag_enabled: bool,
    blocks: Vec<BlockStepDiagnostic>,
    block_timing_enabled: bool,
    block_timings_ns: Vec<u64>,
}

impl StepTracker {
    fn with_capacity(block_count: usize) -> Self {
        Self {
            evaluations: 0,
            work_units: 0,
            wall_start: None,
            diag_enabled: false,
            blocks: Vec::with_capacity(block_count),
            block_timing_enabled: false,
            block_timings_ns: Vec::new(),
        }
    }

    fn reset(&mut self, budgets: StepBudgets) {
        self.evaluations = 0;
        self.work_units = 0;
        self.wall_start = budgets.max_wall_ns.map(|_| std::time::Instant::now());
        if self.diag_enabled {
            self.blocks.clear();
        }
    }

    fn elapsed_wall_ns(&self) -> u64 {
        self.wall_start.map_or(0, |start| {
            u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
        })
    }
}

/// Components joined by connections, stepped as one.
///
/// The system owns every state in two generations, accepted and candidate. A
/// step fills the candidates, audits and admits them, and only then publishes
/// all of them by swapping; a failed step leaves every accepted state, the
/// clock and the ledger untouched.
pub struct System {
    /// Allocation identity survives moves and cannot be reused while a
    /// checkpoint exists. Equal graph descriptions still get distinct tokens.
    identity: Arc<()>,
    names: Vec<String>,
    nodes: Vec<NodeSlot>,
    layouts: Vec<PortLayout>,
    accepted: Vec<StateSlot>,
    candidate: Vec<StateSlot>,
    connections: Vec<Connection>,
    /// Per connection, the connections audited in its row (itself, plus the
    /// heat routes that share a receiver with it); empty if an earlier
    /// connection's row holds it.
    audit_groups: Vec<Vec<usize>>,
    /// Deduplicated energy-audit member ports for each audit group, fixed at seal.
    audit_group_members: Vec<Vec<AuditMember>>,
    /// Whether an audit group contains any heat route with a sink remainder.
    audit_group_has_heat_remainder: Vec<bool>,
    /// Whether an audit group contains any stream port (mass-carrying).
    audit_group_has_streams: Vec<bool>,
    /// Whether a component declares at least one `Carrier::Heat` port.
    node_has_heat: Vec<bool>,
    /// Whether any component in the system owns stream ports.
    any_node_has_streams: bool,
    /// Whether any node, connection, or boundary tracks carried quantities.
    any_carried: bool,
    boundaries: Vec<(PortRef, BoundaryFn)>,
    boundary_events: Vec<Vec<f64>>,
    has_boundary_events: bool,
    boundary_values: Vec<Vec<f64>>,
    boundary_bias: Vec<Vec<f64>>,
    drivers: Vec<Driver>,
    blocks: Vec<Block>,
    /// Static topological waves of independent blocks computed at seal.
    waves: Vec<Vec<usize>>,
    /// Reusable per-wave partition scratch for parallel-eligible blocks.
    wave_par_blocks: Vec<usize>,
    /// Reusable per-wave partition scratch for sequential-only blocks.
    wave_seq_blocks: Vec<usize>,
    /// Per block, what its solve keeps between steps (boxed so borrowing a
    /// block's workspace out of `self` moves one pointer rather than copying
    /// the entire scratch struct).
    block_work: Vec<Option<Box<BlockWork>>>,
    /// Per block, its components on load lines whose flows are solved
    /// there; and per component, its block and position in that list
    /// (`usize::MAX` in both positions for none).
    lines: Vec<Vec<Line>>,
    line_of: Vec<(usize, usize)>,
    step_scratch: Option<Box<StepScratch>>,
    input_start: Vec<usize>,
    output_start: Vec<usize>,
    port_start: Vec<usize>,
    input_owner: Vec<usize>,
    input_group: Vec<usize>,
    input_label: Vec<String>,
    input_is_temperature: Vec<bool>,
    /// Inputs that are a heat rate or a stream's enthalpy rate into a
    /// storage: energy per second, made by other components from products
    /// of their efforts and flows.
    input_is_energy_rate: Vec<bool>,
    input_vec_range: Vec<(usize, usize)>,
    group_count: usize,
    inputs: Vec<f64>,
    outputs: Vec<f64>,
    accepted_inputs: Vec<f64>,
    accepted_outputs: Vec<f64>,
    /// Per scalar input, the part of the residual the block solve accepted
    /// for it in the current trial that no relative tolerance covers: its
    /// rounding estimate and the configured absolute tolerance, and in a
    /// block with a load line the rounding of the largest wire of its kind
    /// in the block or, for a flow on the line, of the difference it is.
    /// Zero for an input copied from its driver.
    input_allowance: Vec<f64>,
    /// `input_allowance` of the last accepted step; zero after a restore.
    accepted_allowance: Vec<f64>,
    receipts: Vec<Receipt>,
    /// Receipts of the last accepted step, in declared component order.
    accepted_receipts: Vec<Receipt>,
    /// Cached `stored_energy_j` of `self.accepted[node]` when
    /// `accepted_energy_generation == accepted_generation`.
    accepted_energy_j: Vec<f64>,
    /// `stored_energy_j` of `self.candidate[node]` captured by the last
    /// sequential audit for `O(1)` promotion on publish.
    candidate_energy_j: Vec<f64>,
    accepted_energy_generation: u64,
    candidate_energy_valid: bool,
    port_energy: Vec<f64>,
    port_entropy: Vec<f64>,
    port_mass: Vec<f64>,
    /// Carried-account workspaces are allocated at seal, never per step.
    port_carried: Vec<Vec<f64>>,
    carried_audits: Vec<Vec<Option<CarriedStepAudit>>>,
    connection_carried: Vec<Vec<f64>>,
    scratch_outputs: Vec<f64>,
    scratch_direction: Vec<f64>,
    /// A differenced column as the first step left it, as its entries are
    /// resolved, and where each stands.
    scratch_first: Vec<f64>,
    scratch_kept: Vec<f64>,
    scratch_entries: Vec<Entry>,
    /// Entries of differenced columns left unresolved in this step.
    unresolved: u32,
    time: Sum,
    steps: u64,
    ledger: Ledger,
    config: SolveConfig,
    /// Accepted numerical controller and fixed-point accelerator state (two-generation).
    accepted_controller: ControllerState,
    /// Trial candidate numerical controller and accelerator state.
    candidate_controller: ControllerState,
    /// True once a fixed-point block mutates `candidate_controller` so the next
    /// trial/step syncs `candidate_controller` from `accepted_controller`.
    controller_dirty: bool,
    /// Monotonic accepted-state generation counter (advanced on publish, restore, resume).
    accepted_generation: u64,
    /// Active solve-mode selection policy.
    solver_policy: BlockSolverPolicy,
    /// Declared arithmetic precision per strongly connected block.
    block_precisions: Vec<BlockPrecision>,
    /// True when every block runs in `BlockPrecision::F64`.
    all_blocks_f64: bool,
    /// Explicit step resource budgets (evaluations, work units, wall time).
    budgets: StepBudgets,
    /// Pre-allocated per-step evaluation/work/diagnostic tracker.
    step_tracker: StepTracker,
    /// Active execution mode (`Deterministic` or `Fast`), recorded explicitly in
    /// [`ExecutionPlan`].
    exec_mode: ExecMode,
    /// Worker count used by [`Self::step`] for parallel independent waves (`1` = sequential).
    parallel_workers: usize,
    /// Lazily constructed `fs-exec` pool used by [`Self::step`] when
    /// `parallel_workers > 1`.
    parallel_pool: Option<TilePool>,
    /// Fixed-shape double-double account reduction of the last published step.
    last_account_reduction: Option<AccountStepReduction>,
    /// Set while a step that an interface's energy check refused is solved
    /// again ([`Self::step_with_optional_runner`]): every wire is then judged
    /// by its own size, as in a block with a load line.
    by_own_size: bool,
}

impl System {
    /// Capture the accepted state for later inspection or rewind.
    ///
    /// Capture also works after a refused or cancelled step: trial candidates
    /// and scratch values are excluded. The system itself is unchanged.
    ///
    /// # Errors
    /// A component state has the wrong erased type (a kernel invariant breach).
    pub fn checkpoint(&self) -> Result<Checkpoint, CheckpointError> {
        Ok(Checkpoint {
            identity: Arc::clone(&self.identity),
            accepted: self.clone_states(&self.accepted)?,
            inputs: self.accepted_inputs.clone(),
            outputs: self.accepted_outputs.clone(),
            allowance: self.accepted_allowance.clone(),
            receipts: self.accepted_receipts.clone(),
            last_account_reduction: self.last_account_reduction,
            time: self.time,
            steps: self.steps,
            ledger: self.ledger.clone(),
            config: self.config,
            block_precisions: self.block_precisions.clone(),
            controller: self.accepted_controller.clone(),
        })
    }

    /// Restore an accepted-state checkpoint without consuming it.
    ///
    /// Every saved state is cloned before anything is published, so a refusal
    /// leaves the system untouched. Candidate slots remain disposable scratch;
    /// the next proposal overwrites them under the Component contract.
    /// The graph, boundary closures and external execution context are retained.
    ///
    /// # Errors
    /// A checkpoint from another sealed system, or an erased state type mismatch.
    pub fn restore(&mut self, checkpoint: &Checkpoint) -> Result<(), CheckpointError> {
        if !Arc::ptr_eq(&self.identity, &checkpoint.identity) {
            return Err(CheckpointError::ForeignSystem);
        }
        let accepted = self.clone_states(&checkpoint.accepted)?;
        let inputs = checkpoint.inputs.clone();
        let outputs = checkpoint.outputs.clone();
        let allowance = checkpoint.allowance.clone();
        let receipts = checkpoint.receipts.clone();
        let ledger = checkpoint.ledger.clone();
        let block_precisions = checkpoint.block_precisions.clone();
        let controller = checkpoint.controller.clone();

        self.accepted = accepted;
        self.accepted_inputs = inputs;
        self.accepted_outputs = outputs;
        self.accepted_allowance = allowance;
        self.accepted_receipts = receipts;
        self.last_account_reduction = checkpoint.last_account_reduction;
        self.inputs.copy_from_slice(&self.accepted_inputs);
        self.outputs.copy_from_slice(&self.accepted_outputs);
        self.time = checkpoint.time;
        self.steps = checkpoint.steps;
        self.ledger = ledger;
        self.config = checkpoint.config;
        self.block_precisions = block_precisions;
        self.all_blocks_f64 = self
            .block_precisions
            .iter()
            .all(|&p| p == BlockPrecision::F64);
        self.accepted_controller = controller;
        self.candidate_controller
            .copy_from(&self.accepted_controller);
        self.controller_dirty = false;
        self.accepted_generation = self.accepted_generation.wrapping_add(1);
        self.invalidate_caches();
        Ok(())
    }

    fn clone_states(&self, states: &[StateSlot]) -> Result<Vec<StateSlot>, CheckpointError> {
        self.nodes
            .iter()
            .zip(states)
            .enumerate()
            .map(|(index, (node, state))| {
                node.clone_state_slot(state)
                    .map_err(|source| CheckpointError::State {
                        node: self.names[index].clone(),
                        source,
                    })
            })
            .collect()
    }

    /// Replace the driver's limits.
    pub fn set_config(&mut self, config: SolveConfig) {
        self.config = config;
    }

    /// Configure the block solve-mode selection policy.
    pub fn set_solver_policy(&mut self, policy: BlockSolverPolicy) {
        self.solver_policy = policy;
    }

    /// Active block solve-mode selection policy.
    #[must_use]
    pub fn solver_policy(&self) -> BlockSolverPolicy {
        self.solver_policy
    }

    /// Set the declared arithmetic precision for strongly connected `block`.
    ///
    /// Invalidates cached Jacobian/load-line factors when the precision
    /// changes. Returns `false` if `block` is out of range.
    pub fn set_block_precision(&mut self, block: usize, precision: BlockPrecision) -> bool {
        let Some(slot) = self.block_precisions.get_mut(block) else {
            return false;
        };
        if *slot != precision {
            *slot = precision;
            self.all_blocks_f64 = self
                .block_precisions
                .iter()
                .all(|&p| p == BlockPrecision::F64);
            self.invalidate_caches();
        }
        true
    }

    /// Set the declared arithmetic precision for every block in the system.
    ///
    /// Invalidates cached Jacobian/load-line factors if any block changed.
    pub fn set_all_block_precisions(&mut self, precision: BlockPrecision) {
        let mut changed = false;
        for slot in &mut self.block_precisions {
            if *slot != precision {
                *slot = precision;
                changed = true;
            }
        }
        if changed {
            self.invalidate_caches();
        }
    }

    /// Declared arithmetic precision for strongly connected `block`.
    #[must_use]
    pub fn block_precision(&self, block: usize) -> Option<BlockPrecision> {
        self.block_precisions.get(block).copied()
    }

    /// Declared arithmetic precision for all blocks in execution order.
    #[must_use]
    pub fn block_precisions(&self) -> &[BlockPrecision] {
        &self.block_precisions
    }

    /// Configure explicit step resource budgets (evaluations, work units, wall time).
    pub fn set_budgets(&mut self, budgets: StepBudgets) {
        self.budgets = budgets;
    }

    /// Active step resource budgets.
    #[must_use]
    pub fn budgets(&self) -> StepBudgets {
        self.budgets
    }

    /// Active execution mode (`Deterministic` or `Fast`), recorded explicitly in
    /// [`ExecutionPlan`].
    #[must_use]
    pub fn exec_mode(&self) -> ExecMode {
        self.exec_mode
    }

    /// Set the execution mode (`Deterministic` or `Fast`).
    ///
    /// Recorded explicitly in [`ExecutionPlan`], its canonical JSON,
    /// `explain()`, and [`ExecutionPlan::plan_hash`], and propagated to the
    /// `fs-exec` worker pool used by [`Self::step`].
    pub fn set_exec_mode(&mut self, mode: ExecMode) {
        if self.exec_mode != mode {
            self.exec_mode = mode;
            self.parallel_pool = None;
        }
    }

    /// Worker count configured for [`Self::step`] (`1` = sequential).
    #[must_use]
    pub fn parallel_workers(&self) -> usize {
        self.parallel_workers
    }

    /// Configure the worker count for parallel independent-wave execution in
    /// [`Self::step`]. Values `< 1` are clamped to `1`.
    ///
    /// In [`ExecMode::Deterministic`], changing the worker count does not alter
    /// [`ExecutionPlan::plan_hash`] or any published result bit. For repeated
    /// stepping without per-step thread creation overhead, supply a reusable
    /// `fs_exec::ParkedTilePool` via [`Self::step_with_runner`].
    pub fn set_parallel_workers(&mut self, workers: usize) {
        let clamped = workers.max(1);
        if self.parallel_workers != clamped {
            self.parallel_workers = clamped;
            self.parallel_pool = None;
        }
    }

    /// Fixed-shape double-double account reduction of the last published step.
    #[must_use]
    pub fn last_account_reduction(&self) -> Option<AccountStepReduction> {
        self.last_account_reduction
    }

    /// Adaptive step-size controller memory retained in the accepted generation [s].
    #[must_use]
    pub fn suggested_dt_s(&self) -> Option<f64> {
        self.accepted_controller.suggested_dt_s
    }

    pub(crate) fn set_accepted_suggested_dt_s(&mut self, dt_s: Option<f64>) {
        self.accepted_controller.suggested_dt_s = dt_s;
        self.candidate_controller.suggested_dt_s = dt_s;
    }

    /// Accepted dynamic Aitken relaxation weight for `block`.
    #[must_use]
    pub fn block_relaxation_omega(&self, block: usize) -> Option<f64> {
        self.accepted_controller
            .blocks
            .get(block)
            .map(BlockAcceleratorState::relaxation_omega)
    }

    /// Accepted IQN-ILS secant history depth for `block`.
    #[must_use]
    pub fn block_accelerator_history_len(&self, block: usize) -> Option<usize> {
        self.accepted_controller
            .blocks
            .get(block)
            .map(BlockAcceleratorState::history_len)
    }

    /// Monotonic accepted-state generation counter (increments on publish,
    /// `restore`, and `resume`). Use with [`crate::StateCacheKey`] to bind
    /// caches strictly to the accepted generation.
    #[must_use]
    pub fn accepted_generation(&self) -> u64 {
        self.accepted_generation
    }

    /// Receipts of the last accepted step, in declared component order.
    #[must_use]
    pub fn last_receipts(&self) -> &[Receipt] {
        &self.accepted_receipts
    }

    /// Solve mode currently selected for each block in execution order.
    #[must_use]
    pub fn block_modes(&self) -> Vec<BlockSolveMode> {
        (0..self.blocks.len())
            .map(|b| self.select_block_mode(b))
            .collect()
    }

    /// Invalidate all internal Jacobian and load-line factor caches so the next
    /// solve recomputes them freshly from the accepted state.
    pub fn invalidate_caches(&mut self) {
        for work in self.block_work.iter_mut().flatten() {
            work.invalidate_caches();
        }
    }

    pub(super) fn check_budgets_at(
        &self,
        evaluations: u64,
        work_units: u64,
        block_index: usize,
        mode: BlockSolveMode,
        iterations: u32,
        worst_residual: f64,
    ) -> Result<(), SystemError> {
        let elapsed_wall_ns = self.step_tracker.elapsed_wall_ns();
        if let Some(max_evals) = self.budgets.max_evaluations
            && evaluations > max_evals
        {
            return Err(SystemError::BudgetExhausted(PartialStepOutcome {
                budget: BudgetKind::Evaluations,
                spent_evaluations: evaluations,
                spent_work_units: work_units,
                elapsed_wall_ns,
                block_index,
                mode,
                iterations,
                worst_residual,
            }));
        }
        if let Some(max_work) = self.budgets.max_work_units
            && work_units > max_work
        {
            return Err(SystemError::BudgetExhausted(PartialStepOutcome {
                budget: BudgetKind::Work,
                spent_evaluations: evaluations,
                spent_work_units: work_units,
                elapsed_wall_ns,
                block_index,
                mode,
                iterations,
                worst_residual,
            }));
        }
        if let Some(max_wall) = self.budgets.max_wall_ns
            && elapsed_wall_ns > max_wall
        {
            return Err(SystemError::BudgetExhausted(PartialStepOutcome {
                budget: BudgetKind::WallTime,
                spent_evaluations: evaluations,
                spent_work_units: work_units,
                elapsed_wall_ns,
                block_index,
                mode,
                iterations,
                worst_residual,
            }));
        }
        Ok(())
    }

    pub(super) fn charge_eval(
        &mut self,
        weight: u64,
        block_index: usize,
        mode: BlockSolveMode,
        iterations: u32,
        worst_residual: f64,
    ) -> Result<(), SystemError> {
        self.step_tracker.evaluations = self.step_tracker.evaluations.saturating_add(1);
        self.step_tracker.work_units = self.step_tracker.work_units.saturating_add(weight.max(1));
        self.check_budgets_at(
            self.step_tracker.evaluations,
            self.step_tracker.work_units,
            block_index,
            mode,
            iterations,
            worst_residual,
        )
    }

    pub(super) fn record_block_diag(&mut self, diag: BlockStepDiagnostic) {
        if self.step_tracker.blocks.len() < self.step_tracker.blocks.capacity() {
            self.step_tracker.blocks.push(diag);
        }
    }

    /// Enable or disable opt-in per-block wall-clock accumulation for
    /// performance attribution (bead `frankensim-rc-1109-root-3gc12.15.4`).
    ///
    /// Disabled by default so normal steps perform zero `Instant::now()` calls
    /// and zero extra allocation. Enabling allocates one `u64` slot per block
    /// once and never enters deterministic receipts or `StepDiagnostic` JSONL.
    pub fn set_block_timing_enabled(&mut self, enabled: bool) {
        self.step_tracker.block_timing_enabled = enabled;
        if enabled && self.step_tracker.block_timings_ns.len() != self.blocks.len() {
            self.step_tracker.block_timings_ns.clear();
            self.step_tracker
                .block_timings_ns
                .resize(self.blocks.len(), 0);
        }
    }

    /// Zero accumulated per-block wall-clock nanoseconds without reallocating.
    pub fn reset_block_timings(&mut self) {
        self.step_tracker.block_timings_ns.fill(0);
    }

    /// Accumulated wall-clock nanoseconds per execution block since the last
    /// [`Self::reset_block_timings`] call (empty when timing was never enabled).
    #[must_use]
    pub fn block_timings_ns(&self) -> &[u64] {
        &self.step_tracker.block_timings_ns
    }

    /// Advance by at most `dt_max_s`, returning a complete per-step diagnostic
    /// record (with deterministic JSONL rendering) on both acceptance and refusal.
    ///
    /// # Errors
    /// Returns `(SystemError, StepDiagnostic)` on refusal, budget exhaustion,
    /// or cancellation; accepted state remains bitwise untouched.
    #[allow(clippy::result_large_err)]
    pub fn step_diagnosed(
        &mut self,
        dt_max_s: f64,
        cx: &Cx<'_>,
    ) -> Result<(StepReport, StepDiagnostic), (SystemError, StepDiagnostic)> {
        self.step_tracker.diag_enabled = true;
        let outcome = self.step(dt_max_s, cx);
        self.step_tracker.diag_enabled = false;
        self.finalize_step_diagnosed(dt_max_s, outcome)
    }

    /// Like [`Self::step_diagnosed`], executing parallel-eligible waves and
    /// component audits on `runner` (such as an `fs_exec::ParkedTilePool`).
    ///
    /// # Errors
    /// Returns `(SystemError, StepDiagnostic)` on refusal, budget exhaustion,
    /// or cancellation; accepted state remains bitwise untouched.
    #[allow(clippy::result_large_err)]
    pub fn step_diagnosed_with_runner<R: KernelRunner>(
        &mut self,
        dt_max_s: f64,
        cx: &Cx<'_>,
        runner: &R,
    ) -> Result<(StepReport, StepDiagnostic), (SystemError, StepDiagnostic)> {
        self.step_tracker.diag_enabled = true;
        let outcome = self.step_with_runner(dt_max_s, cx, runner);
        self.step_tracker.diag_enabled = false;
        self.finalize_step_diagnosed(dt_max_s, outcome)
    }

    #[allow(clippy::result_large_err)]
    fn finalize_step_diagnosed(
        &self,
        dt_max_s: f64,
        outcome: Result<StepReport, SystemError>,
    ) -> Result<(StepReport, StepDiagnostic), (SystemError, StepDiagnostic)> {
        match outcome {
            Ok(report) => {
                let diag = self.build_step_diagnostic(
                    report.dt_s,
                    report.iterations,
                    report.shortenings,
                    StepVerdict::Accepted,
                    true,
                );
                Ok((report, diag))
            }
            Err(err) => {
                let (verdict, fallback_mode, extra_iters) = match &err {
                    SystemError::Cancelled => (StepVerdict::Cancelled, None, 0),
                    SystemError::BudgetExhausted(partial) => (
                        StepVerdict::BudgetExhausted {
                            budget: partial.budget,
                        },
                        Some(partial.mode.as_str()),
                        partial.iterations,
                    ),
                    other => (
                        StepVerdict::Refused {
                            reason: other.to_string(),
                        },
                        None,
                        0,
                    ),
                };
                let iters: u32 = self
                    .step_tracker
                    .blocks
                    .iter()
                    .map(|b| b.iterations)
                    .sum::<u32>()
                    .saturating_add(extra_iters);
                let mut diag = self.build_step_diagnostic(dt_max_s, iters, 0, verdict, false);
                if diag.blocks.is_empty()
                    && let Some(m) = fallback_mode
                {
                    diag.mode = m;
                }
                Err((err, diag))
            }
        }
    }

    fn build_step_diagnostic(
        &self,
        dt_s: f64,
        iterations: u32,
        shortenings: u32,
        verdict: StepVerdict,
        accepted: bool,
    ) -> StepDiagnostic {
        let blocks = self.step_tracker.blocks.clone();
        let mode = match blocks.as_slice() {
            [] => "none",
            [single] => single.mode.as_str(),
            many => {
                let first = many[0].mode;
                if many.iter().all(|b| b.mode == first) {
                    first.as_str()
                } else {
                    "mixed"
                }
            }
        };
        let residual_l2 = blocks
            .iter()
            .map(|b| b.residual_l2 * b.residual_l2)
            .sum::<f64>()
            .sqrt();
        let residual_linf = blocks
            .iter()
            .fold(0.0_f64, |acc, b| acc.max(b.residual_linf));
        let receipts_src = if accepted {
            &self.accepted_receipts
        } else {
            &self.receipts
        };
        let receipts = self
            .names
            .iter()
            .zip(receipts_src)
            .map(|(name, &receipt)| ReceiptDiagnostic::from_receipt(name.clone(), receipt))
            .collect();
        StepDiagnostic {
            step: self.steps,
            time_s: self.time.value(),
            dt_s,
            mode,
            iterations,
            shortenings,
            evaluations: self.step_tracker.evaluations,
            work_units: self.step_tracker.work_units,
            residual_l2,
            residual_linf,
            blocks,
            receipts,
            verdict,
        }
    }

    /// Simulated time [s].
    #[must_use]
    pub fn time_s(&self) -> f64 {
        self.time.value()
    }

    /// Accepted steps so far.
    #[must_use]
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// The window ledger.
    #[must_use]
    pub fn ledger(&self) -> &Ledger {
        &self.ledger
    }

    /// Number of blocks in the plan, and how many of them are loops.
    #[must_use]
    pub fn plan_shape(&self) -> (usize, usize) {
        let loops = self.blocks.iter().filter(|block| block.looped()).count();
        (self.blocks.len(), loops)
    }

    /// Per loop of the plan, in its order: how many inputs it solves for,
    /// and how many of those are solved together. The others are copies and
    /// follow from them by substitution.
    #[must_use]
    pub fn plan_loops(&self) -> Vec<(usize, usize)> {
        self.blocks
            .iter()
            .zip(&self.block_work)
            .filter(|(block, _)| block.looped())
            .map(|(block, work)| {
                let work = work.as_deref().expect("block work present");
                let kept = match &work.line_tear {
                    Some(tear) => work.line_condensed.kept() + tear.width(),
                    None => work.condensed.kept(),
                };
                (block.unknowns.len(), kept)
            })
            .collect()
    }

    /// The accepted state of `node`, if it has type `S`.
    #[must_use]
    pub fn state<S: 'static>(&self, node: NodeId) -> Option<&S> {
        self.accepted.get(node.0)?.as_ref().downcast_ref::<S>()
    }

    /// The port of `node` with identifier `id`.
    #[must_use]
    pub fn port(&self, node: NodeId, id: &str) -> Option<PortRef> {
        let position = self
            .nodes
            .get(node.0)?
            .ports()
            .iter()
            .position(|port| port.id().as_str() == id)?;
        Some(PortRef {
            node: node.0,
            port: position,
        })
    }

    /// Port specification of `port`, when `port` belongs to this system.
    #[must_use]
    pub fn port_spec(&self, port: PortRef) -> Option<&PortSpec> {
        self.nodes.get(port.node)?.ports().get(port.port)
    }

    /// Declared SI dimensions of `node`'s dynamic scalar state coordinate, if any.
    #[must_use]
    pub fn node_state_dimensions(&self, node: NodeId) -> Option<fs_qty::Dims> {
        self.nodes.get(node.0)?.state_dimensions()
    }

    fn input_range(&self, port: PortRef) -> Range<usize> {
        let range = self.layouts[port.node].input_range(port.port);
        self.input_start[port.node] + range.start..self.input_start[port.node] + range.end
    }

    fn output_range(&self, port: PortRef) -> Range<usize> {
        let range = self.layouts[port.node].output_range(port.port);
        self.output_start[port.node] + range.start..self.output_start[port.node] + range.end
    }

    /// What `port` received during the last accepted step.
    #[must_use]
    pub fn last_input(&self, port: PortRef) -> &[f64] {
        &self.accepted_inputs[self.input_range(port)]
    }

    /// What `port` returned during the last accepted step.
    #[must_use]
    pub fn last_output(&self, port: PortRef) -> &[f64] {
        &self.accepted_outputs[self.output_range(port)]
    }

    /// What the solve of the last accepted step told the interface audit
    /// it had left in each input of `port`, in the input's unit: its
    /// rounding estimate and the configured absolute tolerance; in a block
    /// with a load line, and in a step solved again, also the rounding of
    /// the largest wire of its kind in the block, or for a flow on the line
    /// the rounding of the difference it is. Never the solve's relative
    /// tolerance. Zero for an
    /// input that no block solved for. [`Self::restore`] retains the values
    /// belonging to the checkpoint's last accepted step.
    #[must_use]
    pub fn last_allowance(&self, port: PortRef) -> &[f64] {
        &self.accepted_allowance[self.input_range(port)]
    }

    /// Starting value for the input side of `port` in the next step's
    /// interface solve. Temperatures inside a loop need one before the first
    /// step. Returns `false`, and changes nothing, if `values` does not have
    /// the port's input width.
    pub fn guess(&mut self, port: PortRef, values: &[f64]) -> bool {
        let range = self.input_range(port);
        let fits = values.len() == range.len();
        if fits {
            self.accepted_inputs[range].copy_from_slice(values);
        }
        fits
    }

    fn node_inputs(&self, node: usize) -> Range<usize> {
        self.input_start[node]..self.input_start[node + 1]
    }

    fn node_outputs(&self, node: usize) -> Range<usize> {
        self.output_start[node]..self.output_start[node + 1]
    }

    fn names_of(&self, nodes: &[usize]) -> Vec<String> {
        nodes.iter().map(|&node| self.names[node].clone()).collect()
    }

    /// A component's refusal during a trial. Once cancellation has been
    /// requested every refusal is reported as [`SystemError::Cancelled`], so
    /// callers see one cancellation outcome whichever component noticed first.
    fn refused(&self, node: usize, error: OwnerError, cx: &Cx<'_>) -> SystemError {
        if cx.is_cancel_requested() {
            SystemError::Cancelled
        } else {
            SystemError::Component {
                node: self.names[node].clone(),
                phase: Phase::Propose,
                error,
            }
        }
    }

    /// Admit a component's request for a shorter step, or name the component
    /// that asked for a step that is not shorter.
    fn shorter(&self, node: usize, dt_s: f64, shorter: f64) -> Result<Option<f64>, SystemError> {
        if shorter > 0.0 && shorter < dt_s {
            Ok(Some(shorter))
        } else {
            Err(SystemError::Contract {
                node: self.names[node].clone(),
                violation: ContractViolation::Step { dt_s: shorter },
            })
        }
    }

    /// Whether `node` can be probed via [`StageResidual::residual`] during a
    /// looped block's intermediate iterations and committed once via
    /// [`StageResidual::accept`] on convergence: non-line, declared tangent
    /// (so never differenced), and zero internal stage unknowns (`z = []`).
    fn is_condensed_zero_unknown(&self, node: usize) -> bool {
        self.line_of[node].0 == usize::MAX
            && self.nodes[node].has_tangent()
            && self.nodes[node].has_stage_residual()
            && self.nodes[node].stage_unknowns() == 0
    }

    /// Evaluate `node`'s port outputs during a looped block solve. Components
    /// satisfying [`Self::is_condensed_zero_unknown`] run their lightweight
    /// zero-unknown [`StageResidual::residual`] during iterations and defer
    /// accepted state/receipt construction to
    /// [`Self::accept_condensed_zero_unknown`] once the block converges.
    pub(super) fn probe_in_block(
        &mut self,
        node: usize,
        dt_s: f64,
        cx: &Cx<'_>,
    ) -> Result<Option<f64>, SystemError> {
        if !self.is_condensed_zero_unknown(node) {
            return self.propose(node, dt_s, cx);
        }
        let (inputs, outputs) = (self.node_inputs(node), self.node_outputs(node));
        self.nodes[node]
            .stage_residual(
                self.accepted[node].as_ref(),
                dt_s,
                &self.inputs[inputs],
                &[],
                &mut [],
                &mut self.outputs[outputs],
                cx,
            )
            .map(|()| None)
            .map_err(|error| self.refused(node, error, cx))
    }

    /// Commit accepted states and receipts once at convergence for every node
    /// probed via [`Self::probe_in_block`].
    pub(super) fn accept_condensed_zero_unknown(
        &mut self,
        nodes: &[usize],
        dt_s: f64,
        cx: &Cx<'_>,
    ) -> Result<(), SystemError> {
        for &node in nodes {
            if !self.is_condensed_zero_unknown(node) {
                continue;
            }
            let inputs = self.node_inputs(node);
            let receipt = self.nodes[node]
                .stage_accept(
                    self.accepted[node].as_ref(),
                    dt_s,
                    &self.inputs[inputs],
                    &[],
                    self.candidate[node].as_mut(),
                    cx,
                )
                .map_err(|error| self.refused(node, error, cx))?;
            self.receipts[node] = receipt;
        }
        Ok(())
    }

    /// Propose `node` at the current inputs. `Ok(Some(dt))` asks to shorten.
    fn propose(&mut self, node: usize, dt_s: f64, cx: &Cx<'_>) -> Result<Option<f64>, SystemError> {
        let (inputs, outputs) = (self.node_inputs(node), self.node_outputs(node));
        // A component on a load line is stepped there: its flow inputs
        // hold the released flows of this step's line.
        let (block, position) = self.line_of[node];
        let line = self.lines.get(block).and_then(|lines| lines.get(position));
        let proposal = if let Some(line) = line {
            self.nodes[node].propose_on_line(
                self.accepted[node].as_ref(),
                dt_s,
                &self.inputs[inputs],
                &line.compliance,
                self.candidate[node].as_mut(),
                &mut self.outputs[outputs],
                cx,
            )
        } else {
            self.nodes[node].propose(
                self.accepted[node].as_ref(),
                dt_s,
                &self.inputs[inputs],
                self.candidate[node].as_mut(),
                &mut self.outputs[outputs],
                cx,
            )
        };
        match proposal {
            Ok(Proposal::Step(receipt)) => {
                self.receipts[node] = receipt;
                Ok(None)
            }
            Ok(Proposal::Shorten { dt_s: shorter }) => self.shorter(node, dt_s, shorter),
            Err(error) => Err(self.refused(node, error, cx)),
        }
    }

    /// Column `local` of the port-map tangent of `node`, into
    /// `scratch_outputs`. `Ok(Some(dt))` asks to shorten. A differenced
    /// column is resolved against the rounding of its outputs
    /// (`resolve_column`), a load line's and a block solve's alike: the
    /// line component's relation is solved on the one, and an update is
    /// made with the other. An update made with an entry the rounding took
    /// moves the block by a fixed-point iteration in that entry's place,
    /// which need not contract: two capacities near rest behind a
    /// conductance, differenced, were refused at the iteration limit
    /// (`tests/elements.rs`, the capacity near rest), as were three cells of
    /// a timeline near rest with entries of 0 to 2 units.
    fn tangent_column(
        &mut self,
        node: usize,
        local: usize,
        dt_s: f64,
        group_scale: &[f64],
        bracketed: bool,
        cx: &Cx<'_>,
    ) -> Result<Option<f64>, SystemError> {
        let (inputs, outputs) = (self.node_inputs(node), self.node_outputs(node));
        let width = outputs.len();
        if self.nodes[node].has_tangent() {
            let direction = &mut self.scratch_direction[..inputs.len()];
            direction.fill(0.0);
            direction[local] = 1.0;
            let tangent = self.nodes[node].jvp(
                self.accepted[node].as_ref(),
                dt_s,
                &self.inputs[inputs.clone()],
                &self.scratch_direction[..inputs.len()],
                &mut self.scratch_outputs[..width],
                cx,
            );
            return match tangent {
                Ok(()) => Ok(None),
                Err(error) => Err(self.refused(node, error, cx)),
            };
        }
        // A component added on a load line is a function of what it is
        // given, whatever its class, and is differenced as one: of the
        // released flows where the block solves for its line, and of its
        // other inputs where the line's flows are all given from outside
        // the block (a slider between prescribed velocities whose heat
        // warms a body).
        if self.nodes[node].line_ports().is_none()
            && !matches!(self.nodes[node].class(), Class::ExactLinear | Class::Smooth)
            && !(bracketed && self.nodes[node].class() == Class::Monotone1d)
        {
            return Err(SystemError::Unsupported {
                node: self.names[node].clone(),
                needs: "a port tangent or the non-smooth solve tier",
            });
        }
        // Forward difference of the port map. The candidate slot is free to
        // overwrite: a component without a declared tangent is proposed
        // again, at the accepted inputs, before its block can be accepted.
        // The step is `sqrt(eps)` of the input's scale; where that moves an
        // output by less than its rounding, the column is differenced again
        // at a longer step (`resolve_column`).
        //
        // A perturbed proposal that asks for a shorter step or refuses is
        // not the step's: the component took the step at the iterate
        // itself, and the kernel's move can cross an event or leave a
        // material law's support. Try the other side before rejecting a
        // valid step. If neither side steps, preserve the first owner's
        // error, or shorten to the smaller request when both ask to shorten.
        // Cancellation is never a recoverable probe refusal.
        let index = inputs.start + local;
        let base = self.inputs[index];
        let scale = base.abs().max(group_scale[self.input_group[index]]);
        let step = f64::EPSILON.sqrt() * if scale > 0.0 { scale } else { 1.0 };
        let mut asked: Option<f64> = None;
        let mut first_refusal: Option<OwnerError> = None;
        // A bracketed monotone law can have support much narrower than the
        // usual difference step. Its accepted iterate is in that support;
        // shrink refused probes toward it instead of refusing the whole
        // step. Other classes retain the original two-probe policy.
        let narrow_support = bracketed && self.nodes[node].class() == Class::Monotone1d;
        let mut probe_step = step;
        for _ in 0..if narrow_support { 64 } else { 1 } {
            let mut representable = false;
            for side in [probe_step, -probe_step] {
                let next = base + side;
                let displacement = if narrow_support { next - base } else { side };
                if narrow_support {
                    cx.checkpoint().map_err(|_| SystemError::Cancelled)?;
                    if !next.is_finite() || displacement == 0.0 {
                        continue;
                    }
                    representable = true;
                }
                self.inputs[index] = next;
                let proposal = self.propose_perturbed(node, dt_s, cx);
                self.inputs[index] = base;
                match proposal {
                    Err(error) => {
                        if cx.is_cancel_requested() {
                            return Err(SystemError::Cancelled);
                        }
                        if first_refusal.is_none() {
                            first_refusal = Some(error);
                        }
                    }
                    Ok(Proposal::Shorten { dt_s: shorter }) => {
                        let shorter = self.shorter(node, dt_s, shorter)?;
                        asked = match (asked, shorter) {
                            (Some(first), Some(second)) => Some(first.min(second)),
                            (first, second) => first.or(second),
                        };
                    }
                    Ok(Proposal::Step(_)) => {
                        for (column, current) in self.scratch_outputs[..width]
                            .iter_mut()
                            .zip(&self.outputs[outputs])
                        {
                            // Near the support's edge the requested move
                            // can round to a different representable step.
                            *column = (*column - current) / displacement;
                        }
                        // No step longer than `2^-10` of the input's scale,
                        // or of one unit where that is less.
                        let widest = scale.max(1.0) * WIDEST;
                        self.resolve_column(node, index, displacement, widest, dt_s, cx)?;
                        return Ok(None);
                    }
                }
            }
            if !narrow_support || !representable {
                break;
            }
            probe_step *= 0.5;
        }
        match first_refusal {
            Some(error) => Err(self.refused(node, error, cx)),
            None if narrow_support && asked.is_none() => Err(SystemError::Unsupported {
                node: self.names[node].clone(),
                needs: "a representable in-domain perturbation or a port tangent",
            }),
            None => Ok(asked),
        }
    }

    /// Propose `node` at the current inputs into `scratch_outputs`, on its
    /// load line if it is on one: a proposal at an input the kernel has
    /// moved, whose outputs difference a column of its port map.
    fn propose_perturbed(
        &mut self,
        node: usize,
        dt_s: f64,
        cx: &Cx<'_>,
    ) -> Result<Proposal, OwnerError> {
        let (inputs, width) = (self.node_inputs(node), self.node_outputs(node).len());
        let (block, position) = self.line_of[node];
        let line = self.lines.get(block).and_then(|lines| lines.get(position));
        if let Some(line) = line {
            self.nodes[node].propose_on_line(
                self.accepted[node].as_ref(),
                dt_s,
                &self.inputs[inputs],
                &line.compliance,
                self.candidate[node].as_mut(),
                &mut self.scratch_outputs[..width],
                cx,
            )
        } else {
            self.nodes[node].propose(
                self.accepted[node].as_ref(),
                dt_s,
                &self.inputs[inputs],
                self.candidate[node].as_mut(),
                &mut self.scratch_outputs[..width],
                cx,
            )
        }
    }

    /// Allocation-free probe variant of [`Self::propose_perturbed`] for
    /// [`Self::steps_at`], which discards refusal payloads.
    fn propose_perturbed_probe(
        &mut self,
        node: usize,
        dt_s: f64,
        cx: &Cx<'_>,
    ) -> crate::erased::ProbeStep {
        let (inputs, width) = (self.node_inputs(node), self.node_outputs(node).len());
        let (block, position) = self.line_of[node];
        let line = self.lines.get(block).and_then(|lines| lines.get(position));
        if let Some(line) = line {
            self.nodes[node].propose_on_line_probe(
                self.accepted[node].as_ref(),
                dt_s,
                &self.inputs[inputs],
                &line.compliance,
                self.candidate[node].as_mut(),
                &mut self.scratch_outputs[..width],
                cx,
            )
        } else {
            self.nodes[node].propose_probe(
                self.accepted[node].as_ref(),
                dt_s,
                &self.inputs[inputs],
                self.candidate[node].as_mut(),
                &mut self.scratch_outputs[..width],
                cx,
            )
        }
    }

    /// Propose `node` with input `index` moved by `moved`, into
    /// `scratch_outputs`, and put the input back: whether the component
    /// takes the step there. One that asks to shorten or refuses there does
    /// not (the move is the kernel's own), unless the step is cancelled.
    fn steps_at(
        &mut self,
        node: usize,
        index: usize,
        moved: f64,
        dt_s: f64,
        cx: &Cx<'_>,
    ) -> Result<bool, SystemError> {
        let base = self.inputs[index];
        self.inputs[index] = base + moved;
        let outcome = self.propose_perturbed_probe(node, dt_s, cx);
        self.inputs[index] = base;
        match outcome {
            crate::erased::ProbeStep::Step => Ok(true),
            crate::erased::ProbeStep::Refused if cx.is_cancel_requested() => {
                Err(SystemError::Cancelled)
            }
            crate::erased::ProbeStep::Shorten | crate::erased::ProbeStep::Refused => Ok(false),
        }
    }

    /// Resolve the column of `node` that `scratch_outputs` holds,
    /// differenced at `side` of input `index`, against the rounding of its
    /// outputs, the input moved no further than `widest`; the entries left
    /// unresolved are counted in the step's report.
    ///
    /// A step of `sqrt(eps)` of an input's scale can move an output by less
    /// than the output's rounding: the input is small where the output is
    /// not (a mass that moves with little force on it; a spring at rest
    /// that holds a load). The entry is then a count of rounding units, or
    /// zero: beside a 2 kg mass at 1 m/s under 1e-6 N a load line was
    /// handed no mobility at all. An entry is resolved when its change is
    /// at least [`RESOLVED`] of its output, or its output is zero. While one
    /// is not, the column is differenced again on the same side, at the step
    /// that aims the least resolved change at [`AIMED`] of its output (the
    /// change of a linear answer is in proportion to the step), at most
    /// [`LONGER_STEPS`] times. Each entry keeps the difference that first
    /// resolved it, so a column the first step resolves is the column it
    /// was, and an entry of a curved answer is not taken at a step longer
    /// than its own needs.
    ///
    /// An entry resolved at a longer step is differenced at the longest of
    /// them on the other side of the iterate, and kept if the two agree
    /// within [`AGREED`] of it: an output with a kink inside the longer step
    /// on either side gives two that do not, and the entry is left as the
    /// first step had it, never the secant across the kink. So is one that
    /// the component does not take on the other side (it asks to shorten
    /// there, or refuses). A longer step that changes an output by more than
    /// [`LOCAL`] of it has jumped, and the entry keeps what it had. An entry
    /// still unresolved at `widest`, or when the component does not take a
    /// longer step, keeps its latest difference. Each entry left unresolved
    /// is counted: an output that does not answer the input at all among
    /// them, its entry nothing.
    fn resolve_column(
        &mut self,
        node: usize,
        index: usize,
        side: f64,
        widest: f64,
        dt_s: f64,
        cx: &Cx<'_>,
    ) -> Result<(), SystemError> {
        let outputs = self.node_outputs(node);
        let width = outputs.len();
        let mut longer = 1.0_f64;
        for ((entry, &column), &current) in self.scratch_entries[..width]
            .iter_mut()
            .zip(&self.scratch_outputs[..width])
            .zip(&self.outputs[outputs.clone()])
        {
            let change = (column * side).abs();
            *entry = if resolved(change, current) {
                Entry::First
            } else {
                longer = longer.max(aimed(change, current));
                Entry::Open
            };
        }
        if !self.scratch_entries[..width].contains(&Entry::Open) {
            return Ok(());
        }
        self.scratch_first[..width].copy_from_slice(&self.scratch_outputs[..width]);
        self.scratch_kept[..width].copy_from_slice(&self.scratch_outputs[..width]);
        let mut step = side.abs();
        let mut moved = 0.0_f64;
        for _ in 0..LONGER_STEPS {
            if step >= widest || !self.scratch_entries[..width].contains(&Entry::Open) {
                break;
            }
            step = (step * longer).min(widest);
            if !self.steps_at(node, index, step.copysign(side), dt_s, cx)? {
                break;
            }
            moved = step.copysign(side);
            longer = 1.0;
            for (((kept, entry), &there), &current) in self.scratch_kept[..width]
                .iter_mut()
                .zip(&mut self.scratch_entries[..width])
                .zip(&self.scratch_outputs[..width])
                .zip(&self.outputs[outputs.clone()])
            {
                if *entry != Entry::Open {
                    continue;
                }
                let change = there - current;
                if change.abs() > LOCAL * current.abs() {
                    *entry = Entry::Left;
                    continue;
                }
                *kept = change / moved;
                if resolved(change.abs(), current) {
                    *entry = Entry::Taken;
                } else {
                    longer = longer.max(aimed(change.abs(), current));
                }
            }
        }
        if self.scratch_entries[..width].contains(&Entry::Taken) {
            let stepped = self.steps_at(node, index, -moved, dt_s, cx)?;
            for ((((kept, entry), &first), &there), &current) in self.scratch_kept[..width]
                .iter_mut()
                .zip(&mut self.scratch_entries[..width])
                .zip(&self.scratch_first[..width])
                .zip(&self.scratch_outputs[..width])
                .zip(&self.outputs[outputs.clone()])
            {
                if *entry == Entry::Taken
                    && !(stepped
                        && ((there - current) / -moved - *kept).abs() <= AGREED * kept.abs())
                {
                    *kept = first;
                    *entry = Entry::Left;
                }
            }
        }
        let left = self.scratch_entries[..width]
            .iter()
            .filter(|&&entry| matches!(entry, Entry::Open | Entry::Left))
            .count();
        self.unresolved = self
            .unresolved
            .saturating_add(u32::try_from(left).unwrap_or(u32::MAX));
        self.scratch_outputs[..width].copy_from_slice(&self.scratch_kept[..width]);
        Ok(())
    }

    /// The largest power [W] crossing a power port of `nodes` at the current
    /// inputs and outputs: the absolute term sum of its power pairing.
    fn block_power_scale(&self, nodes: &[usize]) -> f64 {
        let mut largest = 0.0_f64;
        for &node in nodes {
            let (inputs, outputs) = (self.node_inputs(node), self.node_outputs(node));
            for (port, spec) in self.nodes[node].ports().iter().enumerate() {
                if !matches!(spec.carrier(), Carrier::Power(_)) {
                    continue;
                }
                let received = self.layouts[node].input_range(port);
                let returned = self.layouts[node].output_range(port);
                let power = power_pairing_scale(
                    spec,
                    &self.inputs[inputs.start + received.start..inputs.start + received.end],
                    &self.outputs[outputs.start + returned.start..outputs.start + returned.end],
                );
                largest = largest.max(power);
            }
        }
        largest
    }

    /// The second convergence test of a block: the residuals carried once
    /// through `slopes`. `None` when no wire's target moves by more than
    /// its own tolerance,
    /// `sum_j |t_ij| max(0, |r_j| - f_j) <= rel S_i + f_i` for every wire
    /// `i`; otherwise the open input (a column) that contributes most,
    /// over all its entries, to the wire that is furthest beyond it.
    ///
    /// `f` is a wire's rounding floor at the current inputs: the absolute
    /// tolerance plus `ROUNDING_UNITS` of `eps` times the larger of the
    /// wire's own value and the terms its driver sums, plus the size of
    /// the inputs its target depends on through the slopes (for an energy
    /// rate also the block's largest power), plus `kind_rounding`, which
    /// is zero outside a block with a load line. `S` is `scale`. `floor`
    /// and `carried` are scratch of the block's size.
    /// Quantize a wire value to `prec`, preserving positivity of temperatures.
    #[inline]
    pub(super) fn quantize_block_input(
        &self,
        prec: BlockPrecision,
        index: usize,
        value: f64,
    ) -> f64 {
        if prec == BlockPrecision::F64 {
            return value;
        }
        let q = prec.quantize_wire(value);
        if self.input_is_temperature[index] && !(q > 0.0) {
            value
        } else {
            q
        }
    }

    #[inline]
    fn input_rounding_scale(&self, index: usize) -> f64 {
        let (start, end) = self.input_vec_range[index];
        let mut max_abs = self.inputs[index].abs();
        for &v in &self.inputs[start..end] {
            max_abs = max_abs.max(v.abs());
        }
        max_abs
    }

    #[allow(clippy::too_many_arguments)]
    fn carried_beyond(
        &self,
        unknowns: &[usize],
        residual: &[f64],
        slopes: &[(usize, usize, f64)],
        scale: &[f64],
        kind_rounding: &[f64],
        power_scale: f64,
        eps: f64,
        rel_tol: f64,
        floor_precomputed: bool,
        floor: &mut [f64],
        carried: &mut [f64],
    ) -> Option<usize> {
        if !floor_precomputed {
            floor.fill(0.0);
            for &(row, column, through) in slopes {
                floor[row] += through.abs() * self.input_rounding_scale(unknowns[column]);
            }
        }
        let mut any_above = false;
        for (row, &index) in unknowns.iter().enumerate() {
            let own = self.inputs[index]
                .abs()
                .max(self.drivers[index].magnitude(&self.outputs, &self.boundary_values));
            let f = self.config.absolute_tolerance
                + ROUNDING_UNITS * eps * (floor[row] + own)
                + if self.input_is_energy_rate[index] {
                    ROUNDING_UNITS * eps * power_scale
                } else {
                    0.0
                }
                + kind_rounding[row];
            floor[row] = f;
            if !(residual[row].abs() <= f) {
                any_above = true;
            }
        }
        if !any_above {
            return None;
        }
        carried.fill(0.0);
        for &(row, column, through) in slopes {
            let above = residual[column].abs() - floor[column];
            if above > 0.0 {
                carried[row] += through.abs() * above;
            }
        }
        // The wire whose target is moved furthest beyond its tolerance. A
        // value that is not a number fails the comparison and is taken.
        let mut moved = None;
        let mut furthest = 0.0_f64;
        for row in 0..unknowns.len() {
            let allowed = rel_tol * scale[row] + floor[row];
            let excess = carried[row] - allowed;
            if !(excess <= 0.0) && !(excess <= furthest) {
                moved = Some(row);
                furthest = excess;
            }
        }
        let moved = moved?;
        // The open input that does most of it, all its entries on the
        // moved wire together; the moved wire itself if nothing can be
        // ranked. `carried` is free again and is now per input.
        carried.fill(0.0);
        for &(row, column, through) in slopes {
            if row == moved {
                carried[column] += through.abs() * (residual[column].abs() - floor[column]);
            }
        }
        let mut open = moved;
        let mut largest = 0.0_f64;
        for (column, &part) in carried.iter().enumerate() {
            if part > largest {
                largest = part;
                open = column;
            }
        }
        Some(open)
    }

    /// The refusal of a block that did not converge, naming input `row` of
    /// its unknowns.
    fn not_converged(
        &self,
        nodes: &[usize],
        unknowns: &[usize],
        residual: &[f64],
        iterations: u32,
        row: usize,
    ) -> SystemError {
        SystemError::NotConverged {
            nodes: self.names_of(nodes),
            iterations,
            worst: self.input_label[unknowns[row]].clone(),
            residual: residual[row],
        }
    }

    /// Size of a trial's residual, using scales and rounding floors frozen
    /// at the preceding valid iterate. A trial cannot hide growth by making
    /// its own outputs large. This is only a search merit: the ordinary
    /// residual and conservation checks still decide acceptance.
    fn update_merit(&self, unknowns: &[usize], scale: &[f64], floor: &[f64]) -> f64 {
        let mut merit = 0.0_f64;
        for (row, &index) in unknowns.iter().enumerate() {
            let target = self.drivers[index].value(&self.outputs, &self.boundary_values);
            let residual = self.inputs[index] - target;
            if !residual.is_finite() {
                return f64::INFINITY;
            }
            // A zero row with a zero Newton correction has no scale yet.
            // Curvature can open it on this update; it participates in the
            // next iterate's merit and in every ordinary residual check.
            if scale[row] > 0.0 {
                let size = (residual.abs() - floor[row]).max(0.0) / scale[row];
                if !size.is_finite() {
                    return f64::INFINITY;
                }
                merit = merit.max(size);
            }
        }
        merit
    }

    /// Halve a refused or growing update toward the valid iterate it came
    /// from. Each retry consumes the same block budget as a Newton update;
    /// stop before rounding turns the retry into no update at all.
    fn backtrack_update(
        &mut self,
        unknowns: &[usize],
        start: &[f64],
        correction: &[f64],
        fraction: &mut f64,
        iterations: &mut u32,
    ) -> bool {
        if *iterations >= self.config.max_iterations {
            return false;
        }
        *fraction *= 0.5;
        if start
            .iter()
            .zip(correction)
            .all(|(&from, &step)| from + *fraction * step == from)
        {
            return false;
        }
        for ((&index, &from), &step) in unknowns.iter().zip(start).zip(correction) {
            self.inputs[index] = from + *fraction * step;
        }
        *iterations += 1;
        true
    }

    /// Solve one looped block using the mode selected from its component tiers
    /// and the configured [`BlockSolverPolicy`].
    fn solve_block(
        &mut self,
        block: usize,
        dt_s: f64,
        cx: &Cx<'_>,
    ) -> Result<Result<u32, f64>, SystemError> {
        let mode = self.select_block_mode(block);
        // The block's lists and boxed workspace are lent to the solve and
        // handed back (one pointer move, zero copies or allocations).
        let unknowns = core::mem::take(&mut self.blocks[block].unknowns);
        let nodes = core::mem::take(&mut self.blocks[block].nodes);
        let mut work = self.block_work[block].take().expect("block work present");
        let result = match mode {
            BlockSolveMode::FixedPointAitken | BlockSolveMode::FixedPointIqnIls => {
                self.solve_fixed_point_block(block, &unknowns, &nodes, &mut work, dt_s, mode, cx)
            }
            BlockSolveMode::MonolithicNewtonKrylov => {
                self.solve_monolithic_block(block, &unknowns, &nodes, &mut work, dt_s, cx)
            }
            BlockSolveMode::InterfaceNewton
            | BlockSolveMode::LoadLineNewton
            | BlockSolveMode::OrderedSweep => {
                self.solve_lent(block, &unknowns, &nodes, &mut work, dt_s, cx)
            }
        };
        self.blocks[block].unknowns = unknowns;
        self.blocks[block].nodes = nodes;
        self.block_work[block] = Some(work);
        if !self.lines[block].is_empty()
            && matches!(result, Ok(Ok(_)))
            && matches!(
                mode,
                BlockSolveMode::LoadLineNewton | BlockSolveMode::InterfaceNewton
            )
        {
            // The flow inputs of a load line held released flows during
            // the solve; what is published is what crossed.
            self.line_flows(block);
        }
        result
    }

    /// [`Self::solve_block`] on a block's own lists and workspace.
    #[allow(clippy::too_many_lines)]
    fn solve_lent(
        &mut self,
        block: usize,
        unknowns: &[usize],
        nodes: &[usize],
        work: &mut BlockWork,
        dt_s: f64,
        cx: &Cx<'_>,
    ) -> Result<Result<u32, f64>, SystemError> {
        for &index in unknowns {
            let start = self.accepted_inputs[index];
            if self.input_is_temperature[index] && !(start.is_finite() && start > 0.0) {
                return Err(SystemError::GuessRequired {
                    port: self.input_label[index].clone(),
                });
            }
            self.inputs[index] = start;
        }
        work.group_scale.resize(self.group_count, 0.0);
        work.rounding.fill(0.0);
        work.allowance.fill(0.0);
        // A block with a component on a load line: the line of this step,
        // found from the starting values, before anything is judged.
        if !self.lines[block].is_empty()
            && let Some(shorter) = self.find_line(block, unknowns, nodes, work, dt_s, cx)?
        {
            return Ok(Err(shorter));
        }
        let mut iterations = if let Some(plan) = &work.scalar {
            match self.scalar_seed(plan, unknowns, nodes, dt_s, cx)? {
                Ok(spent) => spent,
                Err(shorter) => return Ok(Err(shorter)),
            }
        } else {
            0
        };
        let can_backtrack = work.can_backtrack;
        let can_picard_recover = work.can_picard_recover;
        let BlockWork {
            scalar,
            residual,
            update_start,
            rounding,
            allowance,
            group_scale,
            gradient,
            condensed,
            col_active_readers,
            col_active_ranges,
            entry_static_linear,
            readers,
            slots,
            line_condensed,
            line_slots,
            line_slot_start,
            line_tear,
            varying,
            varying_terms,
            affine,
            has_energy_rate_unknown,
            kept_dt_s,
            affine_line,
            kept_line_dt_s,
            linear_core_cached,
            linear_slopes_len,
            dynamic_cols,
            dynamic_col_ranges,
            dynamic_entries,
            dynamic_slots,
            dynamic_slot_base,
            dynamic_scratch,
            linear_col_ranges,
            linear_col_outputs,
            kept_linear_dt_s,
            slopes,
            floor,
            carried,
            scale,
            kind_rounding,
            found,
            fp_current: search_scale,
            fp_image: search_floor,
            fp_next: correction,
            ..
        } = work;
        let affine = *affine;
        let has_energy_rate_unknown = *has_energy_rate_unknown;
        let affine_line = *affine_line;
        let linear_core_cached = *linear_core_cached;
        let single_line_node = (self.lines[block].len() == 1).then(|| self.lines[block][0].node);
        let mode = if self.lines[block].is_empty() {
            BlockSolveMode::InterfaceNewton
        } else {
            BlockSolveMode::LoadLineNewton
        };
        let eval_start = self.step_tracker.evaluations;
        // Until the first update: the inputs of every component other than
        // the line component are those finding the line proposed it at,
        // unless shown otherwise below (`Found::repeats`).
        let mut first_pass = true;
        // Whether this step has already used the factors an affine block
        // kept from an earlier one.
        let mut kept_used = false;
        // Whether any node in `nodes` was evaluated through `stage_residual`
        // and still needs a final `stage_accept` on convergence.
        let mut condensed_pending = false;
        // Whether this step has assembled the block's Jacobian yet, so that
        // `slopes` are this step's own.
        let mut assembled = false;
        // Zero until the block has a valid iterate and a Newton correction.
        let mut update_fraction = 0.0;
        let mut preceding_merit = 0.0;
        // Watchdog state (Chamberlain-Powell-Lemarechal-Pedersen): allows up to
        // two relaxed full Newton steps across quadratic zero-crossings (e.g.
        // damper heat near zero slip) or C^0 kinks (e.g. donor-rule stream
        // reversal) while keeping the pre-watchdog ray frozen for rollback.
        const MAX_WATCHDOG_STEPS: u8 = 2;
        let mut watchdog_steps = 0_u8;
        let mut watchdog_prev_merit = 0.0_f64;
        // Keep the first owner refusal for the whole correction's search,
        // including successful trials that still need a shorter update.
        let mut first_refusal = None;
        // A trial starts from the values the last step ended with. For the
        // component on a load line those are the flows of the last step, not
        // the released flows of this one, and whatever it answers there is
        // answered from the wrong flows: a slider that enters a step with a
        // slip its ports were not told of would see a stop inside every
        // step, and the shorter step it asks for would start from the same
        // values and ask again, without end. So before it is first asked in
        // a trial, its inputs (the line's flows and ends, and any other,
        // such as a span) take one update with its efforts held, which is
        // exact where the other components are affine; every other unknown
        // keeps its start.
        if single_line_node.is_some() {
            self.release(block, unknowns, residual, line_condensed)?;
        } else if !self.lines[block].is_empty() {
            self.release(block, unknowns, residual, condensed)?;
        }
        loop {
            loop {
                cx.checkpoint().map_err(|_| SystemError::Cancelled)?;
                let mut refused = None;
                // On a warm affine block after the first cached Newton update,
                // `x_1` is the exact converged linear iterate: calling `propose`
                // directly writes candidate state, outputs, and receipt in one
                // pass instead of running both `stage_residual` and `stage_accept`
                // at the same iterate.
                let use_direct_propose = affine && kept_used;
                if use_direct_propose {
                    condensed_pending = false;
                }
                for (position, &node) in nodes.iter().enumerate() {
                    // In the first pass, a component that finding the line
                    // probed via `probe_in_block`, at bit for bit the inputs it
                    // holds now, is not probed again: its accepted state and the
                    // step are the same (states change only when a step is
                    // published), and a proposal is pure (fs-ports: equal
                    // arguments give bitwise-equal results), so its outputs are
                    // already this step's. A zero-unknown `StageResidual` owner
                    // still has its candidate state and receipt deferred until
                    // `accept_condensed_zero_unknown` on convergence, so keep
                    // `condensed_pending` set even when skipped here. Only a
                    // component that declares its tangent: differencing a
                    // component overwrites its candidate. The line component's
                    // inputs were moved by `release`; it was not proposed there.
                    if first_pass
                        && !found.proposed.is_empty()
                        && found.repeats(position, &self.inputs[self.node_inputs(node)])
                    {
                        if self.is_condensed_zero_unknown(node) {
                            condensed_pending = true;
                        }
                        continue;
                    }
                    if self.has_active_budgets() || self.step_tracker.diag_enabled {
                        let worst_prev = if iterations == 0 {
                            f64::NAN
                        } else {
                            residual.iter().fold(0.0_f64, |acc, &r| acc.max(r.abs()))
                        };
                        self.charge_eval(
                            self.node_inputs(node).len().max(1) as u64,
                            block,
                            mode,
                            iterations,
                            worst_prev,
                        )?;
                    }
                    let step_res = if use_direct_propose {
                        self.propose(node, dt_s, cx)
                    } else {
                        if self.is_condensed_zero_unknown(node) {
                            condensed_pending = true;
                        }
                        self.probe_in_block(node, dt_s, cx)
                    };
                    match step_res {
                        Ok(Some(shorter)) => return Ok(Err(shorter)),
                        Ok(None) => {}
                        Err(error) => {
                            refused = Some(error);
                            break;
                        }
                    }
                }
                if let Some(error) = refused {
                    let is_propose = matches!(
                        error,
                        SystemError::Component {
                            phase: Phase::Propose,
                            ..
                        }
                    );
                    if can_picard_recover
                        && update_fraction > 0.5
                        && is_propose
                        && iterations < self.config.max_iterations
                    {
                        first_refusal = Some(error);
                        for (row, &index) in unknowns.iter().enumerate() {
                            self.inputs[index] = update_start[row];
                        }
                        update_fraction = 0.5;
                        iterations += 1;
                        continue;
                    }
                    if !can_backtrack || update_fraction == 0.0 || !is_propose {
                        return Err(if can_picard_recover && is_propose {
                            first_refusal.unwrap_or(error)
                        } else {
                            error
                        });
                    }
                    // An owner's first typed refusal stays authoritative if
                    // this ray exhausts its budget, even if a later proposal
                    // succeeds but fails the residual-decrease test.
                    let first = first_refusal.take().unwrap_or(error);
                    if watchdog_steps > 0 {
                        watchdog_steps = 0;
                        assembled = false;
                        rounding.fill(0.0);
                    }
                    if !self.backtrack_update(
                        unknowns,
                        update_start,
                        correction,
                        &mut update_fraction,
                        &mut iterations,
                    ) {
                        return Err(first);
                    }
                    first_refusal = Some(first);
                } else {
                    break;
                }
            }
            // Convergence is authoritative. Near a fixed point, rounding can
            // increase a frozen search merit while both ordinary residual
            // tests are satisfied. Judge those tests before retracting the
            // trial; the frozen metric and correction live in separate scratch.
            let trial_merit = if !can_backtrack || update_fraction == 0.0 {
                0.0
            } else {
                self.update_merit(unknowns, search_scale, search_floor)
            };
            let decreases = !can_backtrack
                || update_fraction == 0.0
                || trial_merit <= (1.0 - 1.0e-4 * update_fraction) * preceding_merit;
            // The scale of an unknown is the size of the terms its driver
            // sums, not of their total: a force balance near rest is a small
            // difference of large efforts, and its residual cannot be driven
            // below the roundoff of those efforts.
            //
            // A flow on a load line is the exception. Its input holds the
            // released flow and its driver sums what the line component's
            // own efforts take away, so by those sizes a slider that holds
            // a mass at rest would be judged against the flow it would
            // have if it let go. Its size is what crosses and what the
            // other components give.
            //
            // A block without a line is measured by the same rule when its
            // step is solved again (`by_own_size`); no wire of it crosses a
            // line.
            group_scale.fill(0.0);
            let by_own_size = self.by_own_size || !self.lines[block].is_empty();
            for (row, &index) in unknowns.iter().enumerate() {
                let driver = &self.drivers[index];
                let (target, own, terms) = if by_own_size {
                    let target = driver.value(&self.outputs, &self.boundary_values);
                    let (own, terms) = match self.crossing(block, row) {
                        Some((flow, _)) => (
                            flow.abs(),
                            driver.magnitude_of_others(&self.outputs, &self.boundary_values),
                        ),
                        None => (
                            self.inputs[index].abs(),
                            driver.magnitude(&self.outputs, &self.boundary_values),
                        ),
                    };
                    (target, own, terms)
                } else {
                    let (target, terms) =
                        driver.value_and_magnitude(&self.outputs, &self.boundary_values);
                    (target, self.inputs[index].abs(), terms)
                };
                residual[row] = self.inputs[index] - target;
                if can_picard_recover {
                    update_start[row] = target;
                }
                let group = self.input_group[index];
                group_scale[group] = group_scale[group].max(own).max(terms);
                // The wire's own size: what a block with a load line
                // judges it by (below).
                scale[row] = own.max(terms);
            }
            // A residual cannot be driven below the rounding of the values
            // it is computed from. When a component's output is a small
            // difference of large inputs (a heat rate between two bodies near
            // one temperature, a spring force between two ends that move
            // together), that rounding is set by the inputs, not by the
            // output, and no tolerance relative to the output covers it.
            //
            // That estimate is first order. A heat rate that a component
            // forms as a product of an effort and a flow (a damper's force
            // times its rate) is rounded at second order when both factors
            // are themselves rounding: a body held at rest by forces that
            // cancel moves at the rounding of those forces, and its damper
            // then reports the square of that. No first-order estimate sees
            // it, and the heat has no size of its own to be relative to. The
            // largest power crossing a power port of the block bounds it (it
            // has the same rounding-sized flow against an effort that is not
            // rounding), so an energy rate is also allowed rounding in units
            // of that power.
            let prec = self.block_precisions[block];
            let eps = prec.epsilon();
            let rel_tol = self.config.relative_tolerance.max(ROUNDING_UNITS * eps);
            let power_scale = if has_energy_rate_unknown {
                self.block_power_scale(nodes)
            } else {
                0.0
            };
            if assembled {
                // Input-propagated output rounding at `x_1 = x_0 + dx` must
                // cover both the iterate `x_0` that formed the update (whose
                // subtraction leaves O(eps * |J x_0|) cancellation residue
                // when a wire returns to zero) and the current iterate `x_1`
                // (when a wire moved away from zero).
                floor.fill(0.0);
                for &(row, column, through) in slopes.iter() {
                    floor[row] += through.abs() * self.input_rounding_scale(unknowns[column]);
                }
                for (r, &cur) in rounding.iter_mut().zip(floor.iter()) {
                    *r = r.max(cur);
                }
            }
            let mut worst = (0_usize, 0.0_f64);
            let mut converged = true;
            for (row, &index) in unknowns.iter().enumerate() {
                // The interface audit is told only this part: it keeps its
                // own relative tolerance, so a loose solver tolerance is
                // still caught there.
                allowance[row] =
                    self.config.absolute_tolerance + ROUNDING_UNITS * eps * rounding[row];
                if self.input_is_energy_rate[index] {
                    allowance[row] += ROUNDING_UNITS * eps * power_scale;
                }
                if prec != BlockPrecision::F64 {
                    allowance[row] += ROUNDING_UNITS * eps * scale[row];
                }
                kind_rounding[row] = 0.0;
                let mut taken_at = allowance[row];
                if by_own_size {
                    if let Some((_, rounding)) = self.crossing(block, row) {
                        allowance[row] += rounding;
                        taken_at = 0.5 * allowance[row];
                    } else {
                        kind_rounding[row] =
                            ROUNDING_UNITS * eps * group_scale[self.input_group[index]];
                        allowance[row] += kind_rounding[row];
                        taken_at = allowance[row];
                    }
                } else {
                    scale[row] = group_scale[self.input_group[index]];
                }
                let allowed = rel_tol * scale[row] + taken_at;
                let excess = residual[row].abs() - allowed;
                if !(excess <= 0.0) {
                    converged = false;
                    if !(excess <= worst.1) {
                        worst = (row, excess);
                    }
                }
            }
            // A residual that passes its own test can still be large for
            // what reads it. An effort is a gauge quantity: a temperature
            // open by 1e-12 of 300 K is 3e-10 K, and a conductance that
            // reads it returns a heat rate that is wrong by that much times
            // its conductance, while the heat wire agrees with what the
            // conductance returned and passes too. So the residuals are
            // also carried once through the components that read them, by
            // the slopes of the block's Jacobian (`carried_beyond`), and
            // may not move any wire's target by more than that wire's own
            // tolerance.
            //
            // Only the part of a residual above its own rounding floor is
            // carried. A force balance near rest sits at the rounding of
            // forces that cancel, which is far above the rounding of its
            // small net value and which nothing can lower; carried whole,
            // it would keep a body's velocity wire from ever closing. The
            // floor of a wire is therefore the rounding of three things:
            // the terms its driver sums, its own value, and the inputs its
            // target depends on through the slopes. (The first test has
            // the first two through its scale; the allowance it adds has
            // only the third.)
            //
            // What this bounds for each wire is its residual and the
            // first-order image of the residuals under one more pass
            // through the block. It does not bound the whole first-order
            // error `(I - T)^-1 r` of a loop whose gain exceeds one.
            //
            // The slopes are always this step's own. What a block keeps
            // from an earlier step may not decide a step: a checkpoint does
            // not carry it and a discarded trial does not roll it back, so
            // a verdict that read it would differ between a run and its
            // replay. At a step's first check there are none yet, and they
            // are formed below at the iterate being judged; at a later
            // check they are those of the assembly that produced the
            // update, one iterate earlier.
            let mut judged_below = false;
            if converged {
                if residual.iter().all(|value| *value == 0.0) {
                    // An exact fixed point needs no slopes.
                } else if assembled {
                    if let Some(open) = self.carried_beyond(
                        unknowns,
                        residual,
                        slopes,
                        scale,
                        kind_rounding,
                        power_scale,
                        eps,
                        rel_tol,
                        true,
                        floor,
                        carried,
                    ) {
                        converged = false;
                        worst.0 = open;
                    }
                } else {
                    converged = false;
                    judged_below = true;
                }
            }
            if converged {
                if condensed_pending {
                    self.accept_condensed_zero_unknown(nodes, dt_s, cx)?;
                }
                for (row, &index) in unknowns.iter().enumerate() {
                    self.input_allowance[index] = allowance[row];
                }
                if self.step_tracker.diag_enabled {
                    let l2 = residual.iter().map(|r| r * r).sum::<f64>().sqrt();
                    let linf = residual.iter().fold(0.0_f64, |acc, &r| acc.max(r.abs()));
                    self.record_block_diag(BlockStepDiagnostic {
                        block,
                        mode,
                        iterations,
                        evaluations: self.step_tracker.evaluations - eval_start,
                        residual_l2: l2,
                        residual_linf: linf,
                    });
                }
                return Ok(Ok(iterations));
            }
            if decreases {
                watchdog_steps = 0;
            } else if judged_below {
                // First residual test already passed, and `assembled` was
                // cleared (e.g. after a watchdog rollback). Assemble this
                // iterate's slopes below to judge `carried_beyond` before
                // retracting the trial (convergence is authoritative).
            } else {
                // Bounded Chamberlain-Powell watchdog: allow at most two
                // non-explosive full Newton steps so quadratic dissipation near
                // zero slip or C^0 donor-rule stream reversals can cross the
                // kink and recover rapid descent without trapping in Zeno
                // backtracking, while strictly rejecting explosive overshoots
                // and rolling back cleanly to the pre-watchdog ray on failure.
                const WATCHDOG_MERIT_CAP: f64 = 100.0;
                let explosive = trial_merit > WATCHDOG_MERIT_CAP * preceding_merit.max(1.0);
                let watchdog_progress =
                    watchdog_steps == 0 || trial_merit <= 0.5 * watchdog_prev_merit;
                let allow_watchdog = update_fraction == 1.0
                    && trial_merit.is_finite()
                    && !explosive
                    && watchdog_steps < MAX_WATCHDOG_STEPS
                    && watchdog_progress
                    && iterations + 1 < self.config.max_iterations;
                if allow_watchdog {
                    watchdog_steps += 1;
                    watchdog_prev_merit = trial_merit;
                } else {
                    if watchdog_steps > 0 {
                        watchdog_steps = 0;
                        assembled = false;
                        rounding.fill(0.0);
                    }
                    if self.backtrack_update(
                        unknowns,
                        update_start,
                        correction,
                        &mut update_fraction,
                        &mut iterations,
                    ) {
                        continue;
                    }
                    if let Some(error) = first_refusal {
                        return Err(error);
                    }
                    return Err(self.not_converged(nodes, unknowns, residual, iterations, worst.0));
                }
            }
            if iterations >= self.config.max_iterations && !judged_below {
                let l2 = residual.iter().map(|r| r * r).sum::<f64>().sqrt();
                let linf = residual.iter().fold(0.0_f64, |acc, &r| acc.max(r.abs()));
                self.record_block_diag(BlockStepDiagnostic {
                    block,
                    mode,
                    iterations,
                    evaluations: self.step_tracker.evaluations - eval_start,
                    residual_l2: l2,
                    residual_linf: linf,
                });
                return Err(self.not_converged(nodes, unknowns, residual, iterations, worst.0));
            }

            // J = I - (d driver / d outputs) (d outputs / d inputs).
            rounding.fill(0.0);
            if affine && !kept_used && kept_dt_s.to_bits() == dt_s.to_bits() {
                // Every part of the block is affine in its inputs, so the
                // Jacobian is the one factored at this step length before.
                // Only the rounding estimate depends on the inputs. If a
                // part's slopes moved with its state after all, the update
                // does not converge and the next iteration derives them.
                kept_used = true;
                for &(row, column, through) in slopes.iter() {
                    rounding[row] += through.abs() * self.input_rounding_scale(unknowns[column]);
                }
            } else {
                *kept_dt_s = f64::NAN;
                let keep_neighbors = affine_line && kept_line_dt_s.to_bits() == dt_s.to_bits();
                // The slopes of the drivers that are not linear, at the
                // outputs of this iterate.
                for (row, terms) in varying.iter() {
                    self.drivers[unknowns[*row]].gradient(&self.outputs, gradient);
                    for (&reader, &(_, slope)) in
                        varying_terms[terms.clone()].iter().zip(gradient.iter())
                    {
                        if reader != usize::MAX {
                            readers[reader].2 = slope;
                        }
                    }
                }
                if let Some(tear) = line_tear.as_mut() {
                    slopes.clear();
                    if !keep_neighbors {
                        *kept_line_dt_s = f64::NAN;
                        line_condensed.clear();
                    }
                    let mut line_col_pos = 0_usize;
                    for (column, &index) in unknowns.iter().enumerate() {
                        let node = self.input_owner[index];
                        let is_line_col = Some(node) == single_line_node;
                        let active_range = col_active_ranges[column].clone();
                        if !is_line_col && active_range.is_empty() {
                            continue;
                        }
                        let local = index - self.input_start[node];
                        let width = self.node_outputs(node).len();
                        if !is_line_col
                            && keep_neighbors
                            && let Some(kept) = found.column_kept(column, width)
                        {
                            self.scratch_outputs[..kept.len()].copy_from_slice(kept);
                        } else if first_pass
                            && !found.proposed.is_empty()
                            && let Some(kept) = found.column_of(column, width)
                        {
                            self.scratch_outputs[..kept.len()].copy_from_slice(kept);
                        } else if self.given_on_line(block, index) {
                            self.scratch_outputs[..width].fill(0.0);
                        } else if let Some(shorter) = self.tangent_column(
                            node,
                            local,
                            dt_s,
                            group_scale,
                            scalar.is_some(),
                            cx,
                        )? {
                            return Ok(Err(shorter));
                        }
                        let active_ids = &col_active_readers[active_range];
                        if is_line_col {
                            tear.set_column(line_col_pos, &self.scratch_outputs[..width]);
                            line_col_pos += 1;
                            for &r_idx in active_ids {
                                let (row, offset, slope) = readers[r_idx];
                                let through = slope * self.scratch_outputs[offset];
                                rounding[row] += through.abs() * self.input_rounding_scale(index);
                                slopes.push((row, column, through));
                            }
                        } else if keep_neighbors {
                            for &r_idx in active_ids {
                                let (row, offset, slope) = readers[r_idx];
                                let through = slope * self.scratch_outputs[offset];
                                rounding[row] += through.abs() * self.input_rounding_scale(index);
                                slopes.push((row, column, through));
                            }
                        } else {
                            for (&r_idx, &slot) in
                                active_ids.iter().zip(&line_slots[line_slot_start[column]..])
                            {
                                let (row, offset, slope) = readers[r_idx];
                                let through = slope * self.scratch_outputs[offset];
                                line_condensed.subtract(slot, through);
                                rounding[row] += through.abs() * self.input_rounding_scale(index);
                                slopes.push((row, column, through));
                            }
                        }
                    }
                    if !keep_neighbors
                        && (!line_condensed.factor() || !tear.compute_z(line_condensed, readers))
                    {
                        return Err(SystemError::Singular {
                            nodes: self.names_of(nodes),
                        });
                    }
                    if !tear.factor_w() {
                        return Err(SystemError::Singular {
                            nodes: self.names_of(nodes),
                        });
                    }
                } else if linear_core_cached && kept_linear_dt_s.to_bits() == dt_s.to_bits() {
                    // Warm linear-core-cached path: every dynamic entry lives
                    // strictly in the feedforward follower tail, so the kept
                    // Schur-complement LU factors and all static-linear entries
                    // in `condensed` and `slopes[0..linear_slopes_len]` stay
                    // exact for this `dt_s`. Refresh only the dynamic follower
                    // slots and tail slopes, and skip `condensed.factor()`.
                    slopes.truncate(*linear_slopes_len);
                    for (&slot, &base) in dynamic_slots.iter().zip(dynamic_slot_base.iter()) {
                        condensed.set_slot(slot, base);
                    }
                    for &(row, col, through) in slopes.iter() {
                        rounding[row] += through.abs() * self.input_rounding_scale(unknowns[col]);
                    }
                    for (d_idx, &column) in dynamic_cols.iter().enumerate() {
                        let index = unknowns[column];
                        let node = self.input_owner[index];
                        let local = index - self.input_start[node];
                        if let Some(shorter) = self.tangent_column(
                            node,
                            local,
                            dt_s,
                            group_scale,
                            scalar.is_some(),
                            cx,
                        )? {
                            return Ok(Err(shorter));
                        }
                        for &(r_idx, slot) in &dynamic_entries[dynamic_col_ranges[d_idx].clone()] {
                            let (row, offset, slope) = readers[r_idx];
                            let through = slope * self.scratch_outputs[offset];
                            condensed.subtract(slot, through);
                            rounding[row] += through.abs() * self.input_rounding_scale(index);
                            slopes.push((row, column, through));
                        }
                    }
                } else if linear_core_cached {
                    // Cold linear-core assembly for a new `dt_s`: assemble all
                    // static-linear entries first into `condensed` and the
                    // prefix of `slopes`, capture `dynamic_slot_base`, then
                    // apply the dynamic follower entries and factor `S` once.
                    *kept_linear_dt_s = f64::NAN;
                    *linear_slopes_len = 0;
                    slopes.clear();
                    dynamic_scratch.clear();
                    condensed.clear();
                    for (column, &index) in unknowns.iter().enumerate() {
                        let active_range = col_active_ranges[column].clone();
                        if active_range.is_empty() {
                            continue;
                        }
                        let node = self.input_owner[index];
                        let local = index - self.input_start[node];
                        if let Some(shorter) = self.tangent_column(
                            node,
                            local,
                            dt_s,
                            group_scale,
                            scalar.is_some(),
                            cx,
                        )? {
                            return Ok(Err(shorter));
                        }
                        for e in active_range {
                            let r_idx = col_active_readers[e];
                            let (row, offset, slope) = readers[r_idx];
                            let through = slope * self.scratch_outputs[offset];
                            let slot = slots[e];
                            if entry_static_linear[e] {
                                condensed.subtract(slot, through);
                                slopes.push((row, column, through));
                            } else {
                                dynamic_scratch.push((row, column, slot, through));
                            }
                        }
                    }
                    let n_lin = slopes.len();
                    for (&slot, base) in dynamic_slots.iter().zip(dynamic_slot_base.iter_mut()) {
                        *base = condensed.slot_value(slot);
                    }
                    for &(row, column, slot, through) in dynamic_scratch.iter() {
                        condensed.subtract(slot, through);
                        slopes.push((row, column, through));
                    }
                    for &(row, col, through) in slopes.iter() {
                        rounding[row] += through.abs() * self.input_rounding_scale(unknowns[col]);
                    }
                    if !condensed.factor() {
                        if watchdog_steps > 0 {
                            watchdog_steps = 0;
                            assembled = false;
                            rounding.fill(0.0);
                            if self.backtrack_update(
                                unknowns,
                                update_start,
                                correction,
                                &mut update_fraction,
                                &mut iterations,
                            ) {
                                continue;
                            }
                        }
                        return Err(SystemError::Singular {
                            nodes: self.names_of(nodes),
                        });
                    }
                    *linear_slopes_len = n_lin;
                    *kept_linear_dt_s = dt_s;
                } else {
                    slopes.clear();
                    condensed.clear();
                    let reuse_linear =
                        !linear_col_outputs.is_empty() && kept_linear_dt_s.to_bits() == dt_s.to_bits();
                    if !reuse_linear {
                        *kept_linear_dt_s = f64::NAN;
                    }
                    for (column, &index) in unknowns.iter().enumerate() {
                        let active_range = col_active_ranges[column].clone();
                        if active_range.is_empty() {
                            continue;
                        }
                        let lin_range = linear_col_ranges[column].clone();
                        if reuse_linear && !lin_range.is_empty() {
                            let cached = &linear_col_outputs[lin_range];
                            for e in active_range {
                                let (row, offset, slope) = readers[col_active_readers[e]];
                                let through = slope * cached[offset];
                                condensed.subtract(slots[e], through);
                                rounding[row] += through.abs() * self.input_rounding_scale(index);
                                slopes.push((row, column, through));
                            }
                            continue;
                        }
                        let node = self.input_owner[index];
                        let is_line_col = Some(node) == single_line_node;
                        let local = index - self.input_start[node];
                        let width = self.node_outputs(node).len();
                        // The first assembly takes a repeated component's
                        // column from finding the line, at the same inputs.
                        if !is_line_col
                            && keep_neighbors
                            && let Some(kept) = found.column_kept(column, width)
                        {
                            self.scratch_outputs[..kept.len()].copy_from_slice(kept);
                        } else if first_pass
                            && !found.proposed.is_empty()
                            && let Some(kept) = found.column_of(column, width)
                        {
                            self.scratch_outputs[..kept.len()].copy_from_slice(kept);
                        } else if self.given_on_line(block, index) {
                            // A flow of the line that no effort of its component
                            // moves: its column is held at zero, and nothing is
                            // asked at a perturbation of it (`given_on_line`).
                            self.scratch_outputs[..width].fill(0.0);
                        } else if let Some(shorter) = self.tangent_column(
                            node,
                            local,
                            dt_s,
                            group_scale,
                            scalar.is_some(),
                            cx,
                        )? {
                            return Ok(Err(shorter));
                        }
                        if !lin_range.is_empty() {
                            linear_col_outputs[lin_range]
                                .copy_from_slice(&self.scratch_outputs[..width]);
                        }
                        // Every row that reads this component's active outputs.
                        for e in active_range {
                            let (row, offset, slope) = readers[col_active_readers[e]];
                            let through = slope * self.scratch_outputs[offset];
                            condensed.subtract(slots[e], through);
                            rounding[row] += through.abs() * self.input_rounding_scale(index);
                            slopes.push((row, column, through));
                        }
                    }
                    if !reuse_linear && !linear_col_outputs.is_empty() {
                        *kept_linear_dt_s = dt_s;
                    }
                    if !condensed.factor() {
                        if watchdog_steps > 0 {
                            watchdog_steps = 0;
                            assembled = false;
                            rounding.fill(0.0);
                            if self.backtrack_update(
                                unknowns,
                                update_start,
                                correction,
                                &mut update_fraction,
                                &mut iterations,
                            ) {
                                continue;
                            }
                        }
                        return Err(SystemError::Singular {
                            nodes: self.names_of(nodes),
                        });
                    }
                }
                if affine {
                    *kept_dt_s = dt_s;
                }
            }
            assembled = true;
            if judged_below {
                // The step's first check, judged with the slopes just
                // formed at its own iterate.
                let Some(open) = self.carried_beyond(
                    unknowns,
                    residual,
                    slopes,
                    scale,
                    kind_rounding,
                    power_scale,
                    eps,
                    rel_tol,
                    false,
                    floor,
                    carried,
                ) else {
                    // Taken with no update. Differencing a component wrote
                    // a perturbed proposal to its candidate slot, so each
                    // component without a declared tangent is proposed
                    // once more at the accepted inputs. (A declared
                    // tangent writes to scratch only, and kept factors
                    // call no component.)
                    for &node in nodes {
                        if self.nodes[node].has_tangent() {
                            continue;
                        }
                        if let Some(shorter) = self.propose(node, dt_s, cx)? {
                            return Ok(Err(shorter));
                        }
                    }
                    if condensed_pending {
                        self.accept_condensed_zero_unknown(nodes, dt_s, cx)?;
                    }
                    // The audit is told the rounding of this iterate, which
                    // the assembly above has just estimated. The allowance
                    // the first test used was formed before it and has
                    // none; told that, the audit of a junction whose flow
                    // has gone to zero (a body come to the temperature of
                    // what it touches) would allow a rounding-sized
                    // difference of large terms nothing at all.
                    for (row, &index) in unknowns.iter().enumerate() {
                        let mut told =
                            self.config.absolute_tolerance + ROUNDING_UNITS * eps * rounding[row];
                        if self.input_is_energy_rate[index] {
                            told += ROUNDING_UNITS * eps * power_scale;
                        }
                        if prec != BlockPrecision::F64 {
                            told += ROUNDING_UNITS * eps * scale[row];
                        }
                        if by_own_size && let Some((_, rounding)) = self.crossing(block, row) {
                            told += rounding;
                        }
                        told += kind_rounding[row];
                        self.input_allowance[index] = told;
                    }
                    if self.step_tracker.diag_enabled {
                        let l2 = residual.iter().map(|r| r * r).sum::<f64>().sqrt();
                        let linf = residual.iter().fold(0.0_f64, |acc, &r| acc.max(r.abs()));
                        self.record_block_diag(BlockStepDiagnostic {
                            block,
                            mode,
                            iterations,
                            evaluations: self.step_tracker.evaluations - eval_start,
                            residual_l2: l2,
                            residual_linf: linf,
                        });
                    }
                    return Ok(Ok(iterations));
                };
                if !decreases {
                    if self.backtrack_update(
                        unknowns,
                        update_start,
                        correction,
                        &mut update_fraction,
                        &mut iterations,
                    ) {
                        continue;
                    }
                    if let Some(error) = first_refusal {
                        return Err(error);
                    }
                    return Err(self.not_converged(nodes, unknowns, residual, iterations, open));
                }
                if iterations >= self.config.max_iterations {
                    let l2 = residual.iter().map(|r| r * r).sum::<f64>().sqrt();
                    let linf = residual.iter().fold(0.0_f64, |acc, &r| acc.max(r.abs()));
                    self.record_block_diag(BlockStepDiagnostic {
                        block,
                        mode,
                        iterations,
                        evaluations: self.step_tracker.evaluations - eval_start,
                        residual_l2: l2,
                        residual_linf: linf,
                    });
                    return Err(self.not_converged(nodes, unknowns, residual, iterations, open));
                }
            }
            iterations += 1;
            first_pass = false;
            for value in residual.iter_mut() {
                *value = -*value;
            }
            let solved = match line_tear.as_mut() {
                Some(tear) => tear.solve(line_condensed, readers, residual),
                None => condensed.solve(residual),
            };
            if !solved {
                if watchdog_steps > 0 {
                    watchdog_steps = 0;
                    assembled = false;
                    rounding.fill(0.0);
                    if self.backtrack_update(
                        unknowns,
                        update_start,
                        correction,
                        &mut update_fraction,
                        &mut iterations,
                    ) {
                        continue;
                    }
                }
                return Err(SystemError::Singular {
                    nodes: self.names_of(nodes),
                });
            }
            if can_backtrack && watchdog_steps == 0 {
                // These scratch arrays are free after the residual/carried
                // checks. Freeze a unit-aware metric before changing inputs.
                // A wire with zero preceding scale (identically 0 = 0 before
                // the update) has no scale yet — even if forward differencing
                // produces a tiny O(sqrt(eps)) truncation correction — so
                // curvature can open it on this update and it joins the merit
                // on the next iterate. Likewise, if a wire's preceding scale is
                // pure floating-point dust (e.g. `sin(PI) * 1 ULP ~ 1e-31` at
                // dead center) whose entire effect on every downstream reader
                // is below `ROUNDING_UNITS * eps * scale[reader]`, use the
                // reader-implied Jacobian scale `min_r(scale[r] / |J_{r,col}|)`
                // so curvature opening the wire is measured in the reader's
                // physical units rather than divided by 1e-31. Energy-rate
                // wires also respect the block's power scale so quadratic
                // dissipation near zero slip does not divide by a vanishing
                // wire scale.
                for (row, &index) in unknowns.iter().enumerate() {
                    let mut wire_scale = if scale[row] > 0.0 {
                        scale[row].max(residual[row].abs())
                    } else {
                        0.0
                    };
                    if wire_scale > 0.0 {
                        let mut reader_implied = f64::INFINITY;
                        for &(r_row, col, through) in slopes.iter() {
                            if col == row && through != 0.0 && scale[r_row] > 0.0 {
                                let implied = scale[r_row] / through.abs();
                                if implied.is_finite() {
                                    reader_implied = reader_implied.min(implied);
                                }
                            }
                        }
                        if reader_implied.is_finite()
                            && wire_scale <= ROUNDING_UNITS * eps * reader_implied
                        {
                            wire_scale = reader_implied;
                        }
                    }
                    if self.input_is_energy_rate[index] {
                        wire_scale = wire_scale.max(power_scale);
                    }
                    search_scale[row] = wire_scale;
                    search_floor[row] = self.config.absolute_tolerance
                        + ROUNDING_UNITS * eps * search_scale[row]
                        + ROUNDING_UNITS * eps * rounding[row];
                    if self.input_is_energy_rate[index] {
                        search_floor[row] += ROUNDING_UNITS * eps * power_scale;
                    }
                    update_start[row] = self.inputs[index];
                }
                preceding_merit = self.update_merit(unknowns, search_scale, search_floor);
                correction.copy_from_slice(residual);
            }
            for (row, &index) in unknowns.iter().enumerate() {
                self.inputs[index] =
                    self.quantize_block_input(prec, index, self.inputs[index] + residual[row]);
            }
            update_fraction = 1.0;
            first_refusal = None;
        }
    }

    /// Execute one block sequentially, returning `Ok(Ok(iterations))`,
    /// `Ok(Err(shorter_dt_s))`, or `Err`.
    fn run_block_sequential(
        &mut self,
        block: usize,
        dt_s: f64,
        cx: &Cx<'_>,
    ) -> Result<Result<u32, f64>, SystemError> {
        cx.checkpoint().map_err(|_| SystemError::Cancelled)?;
        let block_start = self
            .step_tracker
            .block_timing_enabled
            .then(std::time::Instant::now);
        // Inputs that come from earlier blocks, boundaries and constants.
        let block_prec = self.block_precisions[block];
        for position in 0..self.blocks[block].known.len() {
            let index = self.blocks[block].known[position];
            let raw = self.drivers[index].value(&self.outputs, &self.boundary_values);
            self.inputs[index] = self.quantize_block_input(block_prec, index, raw);
        }
        let outcome = if self.blocks[block].looped() {
            self.solve_block(block, dt_s, cx)
        } else {
            let eval_start = self.step_tracker.evaluations;
            let mut shortened = None;
            let mut err_out = None;
            for position in 0..self.blocks[block].nodes.len() {
                let node = self.blocks[block].nodes[position];
                if let Err(err) = self.charge_eval(
                    self.node_inputs(node).len().max(1) as u64,
                    block,
                    BlockSolveMode::OrderedSweep,
                    0,
                    0.0,
                ) {
                    err_out = Some(err);
                    break;
                }
                match self.propose(node, dt_s, cx) {
                    Ok(Some(shorter)) => {
                        shortened = Some(shorter);
                        break;
                    }
                    Ok(None) => {}
                    Err(err) => {
                        err_out = Some(err);
                        break;
                    }
                }
            }
            if let Some(err) = err_out {
                Err(err)
            } else if let Some(shorter) = shortened {
                Ok(Err(shorter))
            } else {
                if self.step_tracker.diag_enabled {
                    self.record_block_diag(BlockStepDiagnostic {
                        block,
                        mode: BlockSolveMode::OrderedSweep,
                        iterations: 0,
                        evaluations: self.step_tracker.evaluations - eval_start,
                        residual_l2: 0.0,
                        residual_linf: 0.0,
                    });
                }
                Ok(Ok(0))
            }
        };
        if let Some(start) = block_start {
            let elapsed = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
            if let Some(slot) = self.step_tracker.block_timings_ns.get_mut(block) {
                *slot = slot.saturating_add(elapsed);
            }
        }
        outcome
    }

    /// Fill every candidate for a step of `dt_s`, executing independent
    /// parallel-eligible blocks in each topological wave on `runner` when
    /// available and multi-worker.
    fn trial_with_optional_runner<R: KernelRunner>(
        &mut self,
        dt_s: f64,
        cx: &Cx<'_>,
        runner: Option<&R>,
    ) -> Result<Trial, SystemError> {
        self.input_allowance.fill(0.0);
        if self.step_tracker.diag_enabled {
            self.step_tracker.blocks.clear();
        }
        let t0 = self.time.value();
        for (((_, value), slot), bias) in self
            .boundaries
            .iter()
            .zip(&mut self.boundary_values)
            .zip(&self.boundary_bias)
        {
            value(t0, dt_s, slot);
            for (v, &offset) in slot.iter_mut().zip(bias) {
                if offset != 0.0 {
                    *v += offset;
                }
            }
        }
        let mut iterations = 0_u32;
        let use_parallel_waves =
            !self.has_active_budgets() && runner.is_some_and(|r| r.workers() > 1);
        if self.has_active_budgets() {
            for block in 0..self.blocks.len() {
                match self.run_block_sequential(block, dt_s, cx)? {
                    Ok(spent) => iterations = iterations.saturating_add(spent),
                    Err(shorter) => return Ok(Trial::Shorten { dt_s: shorter }),
                }
            }
            return Ok(Trial::Done { iterations });
        }

        for wave_idx in 0..self.waves.len() {
            cx.checkpoint().map_err(|_| SystemError::Cancelled)?;
            if use_parallel_waves && let Some(pool) = runner {
                let mut par_blocks = core::mem::take(&mut self.wave_par_blocks);
                let mut seq_blocks = core::mem::take(&mut self.wave_seq_blocks);
                par_blocks.clear();
                seq_blocks.clear();
                for pos in 0..self.waves[wave_idx].len() {
                    let b = self.waves[wave_idx][pos];
                    if self.block_is_parallel_eligible(b) {
                        par_blocks.push(b);
                    } else {
                        seq_blocks.push(b);
                    }
                }
                let ran_parallel = par_blocks.len() >= 2;
                let wave_outcome: Result<Option<Trial>, SystemError> = if ran_parallel {
                    (|| {
                        match self.run_parallel_wave_blocks(&par_blocks, dt_s, cx, pool)? {
                            parallel::ParallelWaveResult::Done { iterations: spent } => {
                                iterations = iterations.saturating_add(spent);
                                for &b in &seq_blocks {
                                    match self.run_block_sequential(b, dt_s, cx)? {
                                        Ok(spent) => iterations = iterations.saturating_add(spent),
                                        Err(shorter) => {
                                            return Ok(Some(Trial::Shorten { dt_s: shorter }));
                                        }
                                    }
                                }
                                Ok(None)
                            }
                            parallel::ParallelWaveResult::Shorten {
                                block: fail_block,
                                dt_s: shorter,
                            } => {
                                for &b in seq_blocks.iter().filter(|&&b| b < fail_block) {
                                    match self.run_block_sequential(b, dt_s, cx)? {
                                        Ok(_) => {}
                                        Err(earlier) => {
                                            return Ok(Some(Trial::Shorten { dt_s: earlier }));
                                        }
                                    }
                                }
                                Ok(Some(Trial::Shorten { dt_s: shorter }))
                            }
                            parallel::ParallelWaveResult::Error {
                                block: fail_block,
                                error,
                            } => {
                                for &b in seq_blocks.iter().filter(|&&b| b < fail_block) {
                                    match self.run_block_sequential(b, dt_s, cx)? {
                                        Ok(_) => {}
                                        Err(earlier) => {
                                            return Ok(Some(Trial::Shorten { dt_s: earlier }));
                                        }
                                    }
                                }
                                Err(error)
                            }
                        }
                    })()
                } else {
                    Ok(None)
                };
                par_blocks.clear();
                seq_blocks.clear();
                self.wave_par_blocks = par_blocks;
                self.wave_seq_blocks = seq_blocks;
                if let Some(trial) = wave_outcome? {
                    return Ok(trial);
                }
                if ran_parallel {
                    continue;
                }
            }
            for pos in 0..self.waves[wave_idx].len() {
                let block = self.waves[wave_idx][pos];
                match self.run_block_sequential(block, dt_s, cx)? {
                    Ok(spent) => iterations = iterations.saturating_add(spent),
                    Err(shorter) => return Ok(Trial::Shorten { dt_s: shorter }),
                }
            }
        }
        if self.step_tracker.diag_enabled && self.step_tracker.blocks.len() > 1 {
            self.step_tracker.blocks.sort_unstable_by_key(|d| d.block);
        }
        Ok(Trial::Done { iterations })
    }

    /// The entropy audit of `node`'s candidate. Every owner is asked; one
    /// that does not declare its entropy answers None at both ends and is
    /// not audited.
    fn audit_entropy(
        &self,
        node: usize,
        dt_s: f64,
    ) -> Result<Option<EntropyStepAudit>, SystemError> {
        let measure = |state: &dyn Any| {
            self.nodes[node]
                .stored_entropy_j_per_k(state)
                .map_err(|error| SystemError::Component {
                    node: self.names[node].clone(),
                    phase: Phase::Measure,
                    error,
                })
        };
        let old = measure(self.accepted[node].as_ref())?;
        let new = measure(self.candidate[node].as_ref())?;
        if old.is_none() && new.is_none() && !self.node_has_heat[node] {
            return Ok(None);
        }
        audit_entropy_step(
            self.nodes[node].ports(),
            &self.layouts[node],
            dt_s,
            &self.inputs[self.node_inputs(node)],
            &self.outputs[self.node_outputs(node)],
            self.receipts[node].entropy_generated_j_per_k,
            old,
            new,
        )
        .map_err(|violation| SystemError::Contract {
            node: self.names[node].clone(),
            violation,
        })
    }

    /// Audit every candidate and fill the per-port energies, returning the
    /// fixed-shape double-double [`AccountStepReduction`] folded in ascending
    /// component order via `fs_exec::reduce::pairwise_fold`.
    // `node` indexes six parallel per-component tables, not only `defects`.
    #[allow(
        clippy::needless_range_loop,
        clippy::too_many_arguments,
        clippy::too_many_lines
    )]
    fn audit_with_optional_runner<R: KernelRunner>(
        &mut self,
        dt_s: f64,
        defects: &mut [f64],
        mass_audits: &mut [Option<MassStepAudit>],
        entropy_audits: &mut [Option<EntropyStepAudit>],
        account_leaves: &mut Vec<AccountStepReduction>,
        cx: &Cx<'_>,
        runner: Option<&R>,
    ) -> Result<AccountStepReduction, SystemError> {
        if let Some(pool) = runner
            && pool.workers() > 1
            && self.nodes.len() >= 2
            && self.all_nodes_parallel_shared()
        {
            self.candidate_energy_valid = false;
            return self.audit_parallel(dt_s, defects, mass_audits, entropy_audits, cx, pool);
        }
        account_leaves.clear();
        let energy_cached = self.accepted_energy_generation == self.accepted_generation;
        for node in 0..self.nodes.len() {
            let stored_old = if energy_cached {
                self.accepted_energy_j[node]
            } else {
                self.nodes[node]
                    .stored_energy_j(self.accepted[node].as_ref())
                    .map_err(|error| SystemError::Component {
                        node: self.names[node].clone(),
                        phase: Phase::Measure,
                        error,
                    })?
            };
            let (stored_new, ent_old, ent_new) = self.nodes[node]
                .audit_measures(
                    self.accepted[node].as_ref(),
                    self.candidate[node].as_ref(),
                )
                .map_err(|error| SystemError::Component {
                    node: self.names[node].clone(),
                    phase: Phase::Measure,
                    error,
                })?;
            self.candidate_energy_j[node] = stored_new;
            let (inputs, outputs) = (self.node_inputs(node), self.node_outputs(node));
            let ports = self.nodes[node].ports();
            let audit = audit_step(
                ports,
                &self.layouts[node],
                dt_s,
                &self.inputs[inputs.clone()],
                &self.outputs[outputs.clone()],
                &self.receipts[node],
                stored_old,
                stored_new,
            )
            .map_err(|violation| SystemError::Contract {
                node: self.names[node].clone(),
                violation,
            })?;
            defects[node] = audit.balance_defect_j;
            let has_streams = self.ledger.nodes[node].has_streams;
            if ports.len() == 1 && !has_streams {
                let global = self.port_start[node];
                self.port_energy[global] = audit.port_energy_in_j;
                self.port_entropy[global] = audit.port_entropy_in_j_per_k;
                self.port_mass[global] = 0.0;
            } else {
                for (port, spec) in ports.iter().enumerate() {
                    let input = &self.inputs[inputs.start..inputs.end]
                        [self.layouts[node].input_range(port)];
                    let output = &self.outputs[outputs.start..outputs.end]
                        [self.layouts[node].output_range(port)];
                    let global = self.port_start[node] + port;
                    self.port_energy[global] = spec.energy_in_j(dt_s, input, output);
                    self.port_entropy[global] = spec.entropy_in_j_per_k(dt_s, input, output);
                    if has_streams {
                        self.port_mass[global] = spec.mass_in_kg(dt_s, input, output);
                        for (carried, value) in self.port_carried[global].iter_mut().enumerate() {
                            *value = spec.carried_quantity_in(dt_s, input, output, carried);
                        }
                    } else {
                        self.port_mass[global] = 0.0;
                    }
                }
            }
            if has_streams {
                let measure_mass = |state: &dyn Any| {
                    self.nodes[node]
                        .stored_mass_kg(state)
                        .map_err(|error| SystemError::Component {
                            node: self.names[node].clone(),
                            phase: Phase::Measure,
                            error,
                        })
                };
                let old_mass = measure_mass(self.accepted[node].as_ref())?;
                let new_mass = measure_mass(self.candidate[node].as_ref())?;
                mass_audits[node] = audit_mass_step(
                    ports,
                    &self.layouts[node],
                    dt_s,
                    &self.inputs[inputs.clone()],
                    &self.outputs[outputs.clone()],
                    old_mass,
                    new_mass,
                )
                .map_err(|violation| SystemError::Contract {
                    node: self.names[node].clone(),
                    violation,
                })?;
            }
            entropy_audits[node] =
                if ent_old.is_none() && ent_new.is_none() && !self.node_has_heat[node] {
                    None
                } else {
                    audit_entropy_step(
                        ports,
                        &self.layouts[node],
                        dt_s,
                        &self.inputs[inputs.clone()],
                        &self.outputs[outputs.clone()],
                        self.receipts[node].entropy_generated_j_per_k,
                        ent_old,
                        ent_new,
                    )
                    .map_err(|violation| SystemError::Contract {
                        node: self.names[node].clone(),
                        violation,
                    })?
                };
            for carried in 0..self.carried_audits[node].len() {
                let measure = |state: &dyn Any| {
                    self.nodes[node]
                        .stored_carried_quantity(state, carried)
                        .map_err(|error| SystemError::Component {
                            node: self.names[node].clone(),
                            phase: Phase::Measure,
                            error,
                        })
                };
                let old = measure(self.accepted[node].as_ref())?;
                let new = measure(self.candidate[node].as_ref())?;
                self.carried_audits[node][carried] = audit_carried_step(
                    ports,
                    &self.layouts[node],
                    dt_s,
                    &self.inputs[inputs.clone()],
                    &self.outputs[outputs.clone()],
                    carried,
                    old,
                    new,
                )
                .map_err(|violation| SystemError::Contract {
                    node: self.names[node].clone(),
                    violation,
                })?;
            }
            account_leaves.push(AccountStepReduction::single_node(
                audit.port_energy_in_j,
                &self.receipts[node],
                audit.balance_defect_j,
            ));
        }
        self.candidate_energy_valid = true;
        Ok(parallel::reduce_accounts_fixed_shape(account_leaves))
    }

    /// Take one step of at most `dt_max_s` toward the absolute time `end_s`.
    ///
    /// The remaining interval retains the compensated clock's low bits.
    /// If taking the full cap would leave only clock roundoff before the
    /// endpoint, take at most half the remaining interval instead. The
    /// ordinary driver still owns component limits, scheduled events,
    /// shortening, audits and publication. Call again while `time_s() < end_s`.
    ///
    /// # Errors
    /// [`SystemError::Step`] if the cap is not finite and positive, or if
    /// the endpoint is not finite and strictly later than the current time.
    /// Any ordinary [`Self::step`] refusal leaves the system unchanged.
    pub fn step_toward(
        &mut self,
        end_s: f64,
        dt_max_s: f64,
        cx: &Cx<'_>,
    ) -> Result<StepReport, SystemError> {
        let dt_s = self.step_cap_toward(end_s, dt_max_s)?;
        self.step(dt_s, cx)
    }

    /// Validate and cap an interval using the accepted clock's low bits.
    pub(crate) fn step_cap_toward(&self, end_s: f64, dt_max_s: f64) -> Result<f64, SystemError> {
        if !(dt_max_s.is_finite() && dt_max_s > 0.0) {
            return Err(SystemError::Step { dt_s: dt_max_s });
        }
        let remaining_s = self.time.interval_to(end_s);
        if !(end_s.is_finite()
            && end_s > self.time.value()
            && remaining_s.is_finite()
            && remaining_s > 0.0)
        {
            return Err(SystemError::Step { dt_s: remaining_s });
        }
        Ok(self
            .time
            .limit_before_event(dt_max_s, remaining_s)
            .min(remaining_s))
    }

    /// Advance by at most `dt_max_s`.
    ///
    /// The step respects every component's `limit_dt_s` and `next_event_s`
    /// and every scheduled boundary event, shortened further if a component
    /// asks during the trial. All candidates are audited and admitted before
    /// any is published. When [`Self::parallel_workers`] is greater than `1`,
    /// independent parallel-eligible blocks in each wave and component audits
    /// run on an `fs-exec` [`TilePool`] configured with [`Self::exec_mode`].
    ///
    /// # Errors
    /// Any [`SystemError`]; the system is unchanged when a step fails.
    pub fn step(&mut self, dt_max_s: f64, cx: &Cx<'_>) -> Result<StepReport, SystemError> {
        if self.parallel_workers <= 1 {
            return self.step_with_optional_runner::<TilePool>(dt_max_s, cx, None);
        }
        if self.parallel_pool.is_none() {
            let mut cfg = PoolConfig::for_host(self.parallel_workers, 0xF5_5157_E152);
            cfg.mode = self.exec_mode;
            self.parallel_pool = Some(TilePool::new(cfg));
        }
        let pool = self.parallel_pool.take();
        let outcome = self.step_with_optional_runner(dt_max_s, cx, pool.as_ref());
        self.parallel_pool = pool;
        outcome
    }

    /// Advance by at most `dt_max_s`, executing independent parallel-eligible
    /// waves and component audits on an explicit `fs-exec` [`KernelRunner`]
    /// (such as a reusable `fs_exec::ParkedTilePool` to avoid per-step thread
    /// creation overhead).
    ///
    /// # Errors
    /// Any [`SystemError`]; the system is unchanged when a step fails.
    pub fn step_with_runner<R: KernelRunner>(
        &mut self,
        dt_max_s: f64,
        cx: &Cx<'_>,
        runner: &R,
    ) -> Result<StepReport, SystemError> {
        self.step_with_optional_runner(dt_max_s, cx, Some(runner))
    }

    /// One step, solved once more if an interface's energy check refuses it.
    ///
    /// In a block without a load line a wire is solved to a fraction of the
    /// largest wire of its kind in the block. The energy check measures what
    /// was left against the energy that crosses that one interface. Where
    /// that energy passes through zero beside a large wire (the housing of a
    /// running motor swinging or settling on its mount), the check refuses
    /// what the solve took. The step is then solved again from the same
    /// start, every wire judged by its own size and the check told the
    /// rounding of the largest wire of its kind, as in a block with a load
    /// line. A step that passes its check is never solved twice.
    ///
    /// Only a solve at the default relative tolerance or a tighter one is
    /// repeated: what a loosened solve leaves is still refused. The second
    /// solve is serial, so that it is the same for any number of workers.
    /// If it fails too, the first refusal is returned.
    fn step_with_optional_runner<R: KernelRunner>(
        &mut self,
        dt_max_s: f64,
        cx: &Cx<'_>,
        runner: Option<&R>,
    ) -> Result<StepReport, SystemError> {
        let first = self.step_once(dt_max_s, cx, runner);
        if !matches!(first, Err(SystemError::Interface { .. }))
            || self.config.relative_tolerance > SolveConfig::default().relative_tolerance
        {
            return first;
        }
        self.by_own_size = true;
        let second = self.step_once::<R>(dt_max_s, cx, None);
        self.by_own_size = false;
        match second {
            Ok(_) | Err(SystemError::Cancelled) => second,
            Err(_) => first,
        }
    }

    #[allow(clippy::too_many_lines)]
    fn step_once<R: KernelRunner>(
        &mut self,
        dt_max_s: f64,
        cx: &Cx<'_>,
        runner: Option<&R>,
    ) -> Result<StepReport, SystemError> {
        if !(dt_max_s.is_finite() && dt_max_s > 0.0) {
            return Err(SystemError::Step { dt_s: dt_max_s });
        }
        cx.checkpoint().map_err(|_| SystemError::Cancelled)?;
        let mut cap_s = dt_max_s;
        let mut earliest_event_s = f64::INFINITY;
        for node in 0..self.nodes.len() {
            let (limited, next_event) = self.nodes[node]
                .negotiate_step(self.accepted[node].as_ref(), cap_s)
                .map_err(|error| SystemError::Component {
                    node: self.names[node].clone(),
                    phase: Phase::Negotiate,
                    error,
                })?;
            // The limit and the event are checked one at a time: `min` would
            // silently drop a NaN from either. Keep the cap separate from
            // scheduled events so one component's exact event does not trigger
            // another component's anti-sliver cap halving on an adjacent jump.
            let proposed_s = cap_s;
            let refuse = |returned_s: f64| SystemError::Negotiation {
                node: self.names[node].clone(),
                proposed_s,
                returned_s,
            };
            if !(limited > 0.0 && limited <= cap_s) {
                return Err(refuse(limited));
            }
            cap_s = limited;
            if let Some(event) = next_event {
                if !(event > 0.0) {
                    return Err(refuse(event));
                }
                earliest_event_s = earliest_event_s.min(event);
            }
        }

        // Schedules are immutable: lookup from the accepted clock needs no
        // cursor to advance, restore or serialize. Reuse the source-clock
        // policy so a strict cap cannot strand a rounding-sized remainder.
        let next_boundary = if self.has_boundary_events {
            self.boundary_events
                .iter()
                .enumerate()
                .filter_map(|(boundary, events)| {
                    let next = events.partition_point(|&event| event <= self.time.value());
                    events.get(next).map(|&time_s| (boundary, time_s))
                })
                .min_by(|a, b| a.1.total_cmp(&b.1))
        } else {
            None
        };
        if let Some((boundary, time_s)) = next_boundary {
            let event_s = self.time.interval_to(time_s);
            if !(event_s > 0.0) {
                return Err(SystemError::Negotiation {
                    node: self.ledger.boundaries[boundary].port.clone(),
                    proposed_s: cap_s,
                    returned_s: event_s,
                });
            }
            cap_s = self.time.limit_before_event(cap_s, event_s);
            earliest_event_s = earliest_event_s.min(event_s);
        }
        let mut dt_s = cap_s.min(earliest_event_s);

        self.unresolved = 0;
        // A step solved again keeps counting: both solves share its budget.
        if !self.by_own_size {
            self.step_tracker.reset(self.budgets);
        }
        let mut shortenings = 0_u32;
        let iterations = loop {
            if self.controller_dirty {
                self.candidate_controller
                    .copy_from(&self.accepted_controller);
                self.controller_dirty = false;
            }
            match self.trial_with_optional_runner(dt_s, cx, runner)? {
                Trial::Done { iterations } => break iterations,
                // `shorter` was checked against `dt_s` where it was asked for.
                Trial::Shorten { dt_s: shorter } => {
                    shortenings += 1;
                    if shortenings > self.config.max_shortenings {
                        return Err(SystemError::StepUnderflow { dt_s: shorter });
                    }
                    dt_s = shorter;
                }
            }
        };

        // The step's boxed scratch is lent out and returned on publish (one
        // pointer move, zero copies or allocations). A refused step drops it
        // and the next step allocates fresh scratch.
        let mut scratch = self
            .step_scratch
            .take()
            .unwrap_or_else(|| Box::new(StepScratch::default()));
        let node_count = self.nodes.len();
        if scratch.defects.len() == node_count {
            scratch.defects.fill(0.0);
        } else {
            scratch.defects.clear();
            scratch.defects.resize(node_count, 0.0);
        }
        if self.any_node_has_streams {
            if scratch.mass_audits.len() == node_count {
                scratch.mass_audits.fill(None);
            } else {
                scratch.mass_audits.clear();
                scratch.mass_audits.resize(node_count, None);
            }
        } else if scratch.mass_audits.len() != node_count {
            scratch.mass_audits.resize(node_count, None);
        }
        if scratch.entropy_audits.len() == node_count {
            scratch.entropy_audits.fill(None);
        } else {
            scratch.entropy_audits.clear();
            scratch.entropy_audits.resize(node_count, None);
        }
        let account_reduction = self.audit_with_optional_runner(
            dt_s,
            &mut scratch.defects,
            &mut scratch.mass_audits,
            &mut scratch.entropy_audits,
            &mut scratch.account_leaves,
            cx,
            runner,
        )?;

        // Connection and boundary rows of this step.
        scratch.connection_rows.clear();
        let sink_count = self.ledger.sinks.len();
        if scratch.sink_heat.len() == sink_count {
            scratch.sink_heat.fill(0.0);
        } else {
            scratch.sink_heat.clear();
            scratch.sink_heat.resize(sink_count, 0.0);
        }
        let (mut generated, mut entropy_scale) = (0.0_f64, 0.0_f64);
        let mut entropy_slack = 0.0_f64;
        for receipt in &self.receipts {
            generated += receipt.entropy_generated_j_per_k;
            entropy_scale += receipt.entropy_generated_j_per_k;
        }
        let any_non_f64_block = !self.all_blocks_f64;
        for (index, group) in self.audit_groups.iter().enumerate() {
            // A heat route that shares a receiver with an earlier one is
            // audited in that one's row.
            if group.is_empty() {
                scratch.connection_rows.push((0.0, 0.0, 0.0));
                self.connection_carried[index].fill(0.0);
                continue;
            }
            let members = &self.audit_group_members[index];
            let has_streams = self.audit_group_has_streams[index];
            let mass_scale = if has_streams {
                members
                    .iter()
                    .map(|member| self.port_mass[member.global_port].abs())
                    .fold(0.0_f64, f64::max)
            } else {
                0.0
            };
            let (mut energy, mut magnitude, mut entropy) = (0.0_f64, 0.0_f64, 0.0_f64);
            let mut mass = Sum::default();
            let mut mass_magnitude = 0.0_f64;
            let mut solve_slack_j = 0.0_f64;
            let mut mass_slack_kg = 0.0_f64;
            for member in members {
                let global = member.global_port;
                let pe = self.port_energy[global];
                energy += pe;
                if member.is_scalar_power {
                    magnitude += pe.abs();
                    let allow = self.input_allowance[member.input_start];
                    if allow != 0.0 {
                        solve_slack_j += (dt_s * allow) * self.outputs[member.output_start].abs();
                    }
                    continue;
                }
                let port = member.port;
                if mass_scale > 0.0 {
                    let scaled_mass = self.port_mass[global] / mass_scale;
                    mass.add(scaled_mass);
                    mass_magnitude += scaled_mass.abs();
                }
                let spec = &self.nodes[port.node].ports()[port.port];
                let inputs = self.input_range(port);
                let outputs = self.output_range(port);
                magnitude += if spec.field_metric().is_some() {
                    dt_s * power_pairing_scale(
                        spec,
                        &self.inputs[inputs.clone()],
                        &self.outputs[outputs.clone()],
                    )
                } else if spec.carrier() == Carrier::Heat && spec.width() > 1 {
                    // A trace's loads may cancel in their sum, so its
                    // rounding scales with the sum of their sizes.
                    let loads = if spec.role() == PortRole::EffortIn {
                        &self.outputs[outputs.clone()]
                    } else {
                        &self.inputs[inputs.clone()]
                    };
                    dt_s * loads.iter().map(|load| load.abs()).sum::<f64>()
                } else {
                    pe.abs()
                };
                entropy += self.port_entropy[global];
                entropy_scale += self.port_entropy[global].abs();
                // What rounding and the configured absolute tolerance let the
                // block solve leave in each input, as energy: a power port's
                // input pairs with its output, a heat receiver's input is the
                // heat rate itself, and of the rates a storage receives from a
                // stream the enthalpy rate is the energy.
                for (offset, input_idx) in inputs.enumerate() {
                    if spec.carrier() == Carrier::Stream
                        && spec.role() == PortRole::FlowIn
                        && offset == STREAM_MASS_RATE
                    {
                        mass_slack_kg += dt_s * self.input_allowance[input_idx];
                    }
                    let slack_j = match (spec.carrier(), spec.role()) {
                        (Carrier::Heat, PortRole::FlowIn) => dt_s * self.input_allowance[input_idx],
                        (Carrier::Stream, PortRole::FlowIn) if offset == STREAM_ENTHALPY_RATE => {
                            dt_s * self.input_allowance[input_idx]
                        }
                        (Carrier::Power(_), _) => power_input_slack_j(
                            spec,
                            &self.outputs[outputs.clone()],
                            offset,
                            dt_s,
                            self.input_allowance[input_idx],
                        ),
                        _ => 0.0,
                    };
                    solve_slack_j += slack_j;
                    // The same heat, left uncancelled at the temperature
                    // its receiver returned, is entropy the solve was
                    // allowed to leave unaccounted.
                    if spec.carrier() == Carrier::Heat && spec.role() == PortRole::FlowIn {
                        entropy_slack += slack_j / self.outputs[outputs.start + offset];
                    }
                }
            }
            if self.audit_group_has_heat_remainder[index] {
                for &connection in group {
                    if let Connection::HeatRoute {
                        source,
                        remainder: Some((sink, fraction, kelvin)),
                        ..
                    } = &self.connections[connection]
                    {
                        let emitted =
                            -self.port_energy[self.port_start[source.node] + source.port];
                        let heat = fraction * emitted;
                        scratch.sink_heat[*sink] += heat;
                        energy += heat;
                        magnitude += heat.abs();
                        entropy += heat / kelvin;
                        entropy_scale += (heat / kelvin).abs();
                    }
                }
            }
            let iface_rel = if any_non_f64_block {
                let max_eps = members
                    .iter()
                    .filter_map(|member| {
                        self.blocks
                            .iter()
                            .position(|b| b.nodes.contains(&member.port.node))
                            .map(|bi| self.block_precisions[bi].epsilon())
                    })
                    .fold(f64::EPSILON, f64::max);
                self.config
                    .interface_energy_tolerance
                    .max(ROUNDING_UNITS * max_eps)
            } else {
                self.config.interface_energy_tolerance
            };
            let tolerance_j = iface_rel * magnitude + solve_slack_j + f64::MIN_POSITIVE;
            if !(energy.is_finite() && tolerance_j.is_finite() && energy.abs() <= tolerance_j) {
                return Err(SystemError::Interface {
                    connection: index,
                    defect_j: energy,
                    tolerance_j,
                });
            }
            generated += entropy;
            let mass_defect_kg = if has_streams {
                let defect = mass.value() * mass_scale;
                let mass_tolerance_kg = ((128.0 * f64::EPSILON + self.config.relative_tolerance)
                    * mass_magnitude)
                    * mass_scale
                    + mass_slack_kg;
                if !(defect.is_finite()
                    && mass_tolerance_kg.is_finite()
                    && defect.abs() <= mass_tolerance_kg)
                {
                    return Err(SystemError::InterfaceMass {
                        connection: index,
                        defect_kg: defect,
                        tolerance_kg: mass_tolerance_kg,
                    });
                }
                defect
            } else {
                0.0
            };
            scratch
                .connection_rows
                .push((energy, entropy, mass_defect_kg));
            for carried in 0..self.connection_carried[index].len() {
                let amount = |member: &AuditMember| {
                    self.port_carried[member.global_port]
                        .get(carried)
                        .copied()
                        .unwrap_or(0.0)
                };
                let scale = members
                    .iter()
                    .map(|member| amount(member).abs())
                    .fold(0.0_f64, f64::max);
                let mut sum = Sum::default();
                let mut magnitude = 0.0;
                let mut slack = 0.0;
                for member in members {
                    if scale > 0.0 {
                        let value = amount(member) / scale;
                        sum.add(value);
                        magnitude += value.abs();
                    }
                    let port = member.port;
                    let spec = &self.nodes[port.node].ports()[port.port];
                    if spec.role() == PortRole::FlowIn && carried < spec.carried_quantities() {
                        slack += dt_s
                            * self.input_allowance
                                [self.input_range(port).start + STREAM_CARRIED + carried];
                    }
                }
                let defect = sum.value() * scale;
                let tolerance =
                    (128.0 * f64::EPSILON + self.config.relative_tolerance) * magnitude * scale
                        + slack;
                if !(defect.is_finite() && tolerance.is_finite() && defect.abs() <= tolerance) {
                    return Err(SystemError::InterfaceCarried {
                        connection: index,
                        carried,
                        defect,
                        tolerance,
                    });
                }
                self.connection_carried[index][carried] = defect;
            }
        }
        if !(generated >= -1.0e-9 * entropy_scale - entropy_slack) {
            return Err(SystemError::SecondLaw {
                generated_j_per_k: generated,
            });
        }

        for node in 0..self.nodes.len() {
            self.nodes[node]
                .admit(
                    self.accepted[node].as_ref(),
                    self.candidate[node].as_ref(),
                    &self.receipts[node],
                )
                .map_err(|error| SystemError::Component {
                    node: self.names[node].clone(),
                    phase: Phase::Admit,
                    error,
                })?;
        }
        cx.checkpoint().map_err(|_| SystemError::Cancelled)?;

        // Publish: every state and controller generation at once, then clock and ledger.
        for (accepted, candidate) in self.accepted.iter_mut().zip(&mut self.candidate) {
            core::mem::swap(accepted, candidate);
        }
        if self.controller_dirty {
            core::mem::swap(
                &mut self.accepted_controller,
                &mut self.candidate_controller,
            );
        }
        self.accepted_inputs.copy_from_slice(&self.inputs);
        self.accepted_outputs.copy_from_slice(&self.outputs);
        self.accepted_allowance
            .copy_from_slice(&self.input_allowance);
        self.accepted_receipts.copy_from_slice(&self.receipts);
        self.last_account_reduction = Some(account_reduction);
        self.accepted_generation = self.accepted_generation.wrapping_add(1);
        if self.candidate_energy_valid {
            core::mem::swap(&mut self.accepted_energy_j, &mut self.candidate_energy_j);
            self.accepted_energy_generation = self.accepted_generation;
            self.candidate_energy_valid = false;
        }
        self.time.add(dt_s);
        self.steps += 1;
        self.ledger.steps += 1;
        self.ledger.duration_s.add(dt_s);
        for (node, account) in self.ledger.nodes.iter_mut().enumerate() {
            let receipt = &self.receipts[node];
            let ports = self.port_start[node]..self.port_start[node + 1];
            let port_energy_sum: f64 = if ports.len() == 1 {
                self.port_energy[ports.start]
            } else {
                self.port_energy[ports].iter().sum()
            };
            if port_energy_sum != 0.0 {
                account.port_energy_in_j.add(port_energy_sum);
            }
            if receipt.stored_change_j != 0.0 {
                account.stored_change_j.add(receipt.stored_change_j);
            }
            if receipt.dissipated_j != 0.0 {
                account.dissipated_j.add(receipt.dissipated_j);
            }
            if receipt.numerical_loss_j != 0.0 {
                account.numerical_loss_j.add(receipt.numerical_loss_j);
            }
            if receipt.entropy_generated_j_per_k != 0.0 {
                account
                    .entropy_generated_j_per_k
                    .add(receipt.entropy_generated_j_per_k);
            }
            let defect = scratch.defects[node];
            if defect != 0.0 {
                account.balance_defect_j.add(defect);
                account.absolute_defect_j.add(defect.abs());
            }
            if self.any_node_has_streams
                && let Some(audit) = &scratch.mass_audits[node]
            {
                let mass = account.mass.get_or_insert_with(Default::default);
                mass.port_mass_in_kg.add(audit.port_mass_in_kg);
                mass.stored_change_kg.add(audit.stored_change_kg);
                mass.balance_defect_kg.add(audit.balance_defect_kg);
                mass.absolute_defect_kg.add(audit.balance_defect_kg.abs());
                mass.audited_steps += 1;
            }
            if let Some(audit) = &scratch.entropy_audits[node] {
                let entropy = account.entropy.get_or_insert_with(Default::default);
                entropy
                    .port_entropy_in_j_per_k
                    .add(audit.port_entropy_in_j_per_k);
                entropy
                    .entropy_generated_j_per_k
                    .add(audit.entropy_generated_j_per_k);
                entropy
                    .stored_change_j_per_k
                    .add(audit.stored_change_j_per_k);
                entropy
                    .balance_defect_j_per_k
                    .add(audit.balance_defect_j_per_k);
                entropy
                    .absolute_defect_j_per_k
                    .add(audit.balance_defect_j_per_k.abs());
                entropy.audited_steps += 1;
            }
            if self.any_carried {
                for (account, audit) in account.carried.iter_mut().zip(&self.carried_audits[node]) {
                    if let Some(audit) = audit {
                        let account = account.get_or_insert_with(Default::default);
                        account.port_in.add(audit.port_in);
                        account.stored_change.add(audit.stored_change);
                        account.balance_defect.add(audit.balance_defect);
                        account.absolute_defect.add(audit.balance_defect.abs());
                        account.audited_steps += 1;
                    }
                }
            }
        }
        for (account, &(energy, entropy, mass)) in self
            .ledger
            .connections
            .iter_mut()
            .zip(&scratch.connection_rows)
        {
            if energy != 0.0 {
                account.energy_defect_j.add(energy);
                account.absolute_energy_defect_j.add(energy.abs());
            }
            if entropy != 0.0 {
                account.entropy_generated_j_per_k.add(entropy);
            }
            if mass != 0.0 {
                account.mass_defect_kg.add(mass);
                account.absolute_mass_defect_kg.add(mass.abs());
            }
        }
        if self.any_carried {
            for (account, row) in self
                .ledger
                .connections
                .iter_mut()
                .zip(&self.connection_carried)
            {
                for (total, &value) in account.carried_defect.iter_mut().zip(row) {
                    if value != 0.0 {
                        total.add(value);
                    }
                }
            }
        }
        for (account, &heat) in self.ledger.sinks.iter_mut().zip(&scratch.sink_heat) {
            if heat != 0.0 {
                account.heat_j.add(heat);
            }
        }
        self.step_scratch = Some(scratch);
        for (account, (port, _)) in self.ledger.boundaries.iter_mut().zip(&self.boundaries) {
            let global = self.port_start[port.node] + port.port;
            let pe = self.port_energy[global];
            if pe != 0.0 {
                account.energy_in_j.add(pe);
            }
            let ps = self.port_entropy[global];
            if ps != 0.0 {
                account.entropy_in_j_per_k.add(ps);
            }
            let pm = self.port_mass[global];
            if pm != 0.0 {
                account.mass_in_kg.add(pm);
            }
            if self.any_carried {
                for (total, &value) in account
                    .carried_in
                    .iter_mut()
                    .zip(&self.port_carried[global])
                {
                    if value != 0.0 {
                        total.add(value);
                    }
                }
            }
        }
        Ok(StepReport {
            dt_s,
            time_s: self.time.value(),
            iterations,
            shortenings,
            unresolved: self.unresolved,
        })
    }
}

/// Convenience: a [`HeatSink`] from a name and a temperature.
///
/// # Errors
/// An invalid name.
pub fn heat_sink(name: &str, temperature_k: f64) -> Result<HeatSink, fs_ports::CoupleError> {
    Ok(HeatSink {
        name: StableId::new(name)?,
        temperature_k,
    })
}

/// Thermal effusivity `e = sqrt(k * rho * c_p)` [J / (m²·K·s^(1/2))] from
/// conductivity `k` [W/(m·K)], density `rho` [kg/m³], and specific heat `c_p`
/// [J/(kg·K)].
///
/// # Errors
/// [`AdmissionError::Fractions`] if any property is non-finite or non-positive
/// or the product overflows.
pub fn thermal_effusivity(
    k_w_m_k: f64,
    rho_kg_m3: f64,
    cp_j_kg_k: f64,
) -> Result<f64, AdmissionError> {
    for &val in &[k_w_m_k, rho_kg_m3, cp_j_kg_k] {
        if !(val.is_finite() && val > 0.0) {
            return Err(AdmissionError::Fractions { sum: val });
        }
    }
    let e = (k_w_m_k * rho_kg_m3 * cp_j_kg_k).sqrt();
    if !(e.is_finite() && e > 0.0) {
        return Err(AdmissionError::Fractions { sum: e });
    }
    Ok(e)
}

/// Contact-interface heat partition fractions `(f_a, f_b)` from the two bodies'
/// thermal effusivities `(e_a, e_b)`: `f_a = e_a / (e_a + e_b)`, `f_b = 1 - f_a`
/// (the exact semi-infinite-contact Carslaw–Jaeger partition law), summing to 1
/// for direct use with [`SystemBuilder::heat_route`].
///
/// # Errors
/// [`AdmissionError::Fractions`] if either effusivity is non-finite or
/// non-positive, or if the ratio is so extreme that a share rounds to 0 or 1
/// (one body would take no heat at all).
pub fn effusivity_partition(e_a: f64, e_b: f64) -> Result<(f64, f64), AdmissionError> {
    if !(e_a.is_finite() && e_a > 0.0) {
        return Err(AdmissionError::Fractions { sum: e_a });
    }
    if !(e_b.is_finite() && e_b > 0.0) {
        return Err(AdmissionError::Fractions { sum: e_b });
    }
    let sum = e_a + e_b;
    if !(sum.is_finite() && sum > 0.0) {
        return Err(AdmissionError::Fractions { sum });
    }
    let f_a = e_a / sum;
    let f_b = 1.0 - f_a;
    if !(f_a > 0.0 && f_b > 0.0 && f_a < 1.0 && f_b < 1.0) {
        return Err(AdmissionError::Fractions { sum: f_a.min(f_b) });
    }
    Ok((f_a, f_b))
}
