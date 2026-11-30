//! Steady heat transport on a solved passive airflow graph.
//!
//! Incoming streams mix by heat-capacity flow at each zero-volume junction.
//! Every outgoing branch receives that mixture, then applies the existing
//! exponential `AirPath` law. A uniform-density gravitational flow descends
//! pressure plus specific-potential head, so its directed graph is acyclic
//! even when static pressure rises along a downward stream. A frozen Boussinesq
//! circulation can contain a directed cycle. `new_circulating` admits a bounded,
//! closed, wall-anchored network and solves its node temperatures simultaneously.
//! Without return links a deterministic topological pass needs no thermal
//! matrix solve. Optional imposed return links close a bounded supply system.
//!
//! Density, specific heat, hydraulics and heat-transfer coefficients are frozen.
//! This is a nominal dry-air network model, not CFD, solved return hydraulics,
//! buoyancy feedback, an uncertainty enclosure, or experimental validation.
//! The node sensible-enthalpy balance follows EnergyPlus Engineering Reference,
//! "AirflowNetwork Model / Node Temperature Calculations"; no EnergyPlus code
//! or runtime dependency is used.

use std::collections::BTreeSet;
use std::fmt;
use std::ops::Range;

use fs_exec::Cx;
use fs_qty::{Density, Temperature, VolumetricFlowRate};

use crate::AirflowError;
use crate::conjugate::{AirMarch, AirPath, AirSegment};
use crate::graph::GraphSolution;

/// Original Cp(T), enthalpy-conserving junctions and shared-solid coupling on
/// the same admitted directed hydraulic graph.
pub mod caloric;
pub mod recirculation;
pub mod sensitivity;
/// Conservative fluid storage on the native enthalpy timeline.
#[cfg(feature = "transient-transport")]
pub mod transient;
use recirculation::{Feedback, RecirculationReport};
mod circulation;
pub use circulation::MAX_CIRCULATION_NODES;

/// One explicit thermal model for each hydraulic branch, in graph order.
#[derive(Debug, Clone, PartialEq)]
pub enum BranchThermalModel {
    /// No heat exchange, including an explicitly unheated leakage bypass.
    Adiabatic,
    /// Segments ordered from the hydraulic edge's declared `from` to `to`.
    /// Construction reverses this order when the solved flow is negative.
    Exchange(Vec<AirSegment>),
}

/// Frozen coherent-SI dry-air properties; no temperature dependence is inferred.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransportAir {
    /// Constant density in kg/m^3.
    pub density: Density,
    /// Constant specific heat in J/(kg K).
    pub specific_heat_j_kg_k: f64,
}

/// Temperature of external air supplied at a pressure-reservoir node.
/// This prescribes the entering stream, not the mixture with incoming branches.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransportInlet {
    /// Index in the hydraulic solution's pressure array.
    pub node: usize,
    /// Absolute temperature in kelvin.
    pub temperature: Temperature,
}

/// Explicit hydraulic-admission and whole-network sensible-heat tolerances.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransportConfig {
    /// Positive absolute free-node conservation floor in m^3/s.
    pub absolute_flow_tolerance: VolumetricFlowRate,
    /// Relative free-node tolerance, in [0, 1), applied to the larger throughflow.
    pub relative_flow_tolerance: f64,
    /// Positive absolute floor on external enthalpy gain minus wall heat, W.
    pub absolute_heat_tolerance_w: f64,
    /// Relative heat tolerance in [0, 1), applied to the larger gross heat rate.
    pub relative_heat_tolerance: f64,
}

/// A transported branch in actual flow direction. Zero-flow adiabatic branches
/// have no temperature or march: stagnant air is not silently assigned a value.
#[derive(Debug, Clone, PartialEq)]
pub struct BranchTransport {
    /// Temperature entering the branch in actual flow direction, K.
    pub inlet_temperature_k: Option<f64>,
    /// Temperature leaving the branch in actual flow direction, K.
    pub outlet_temperature_k: Option<f64>,
    /// Heated segments in actual flow order; absent for adiabatic branches.
    pub march: Option<AirMarch>,
}

/// A full nominal transport pass, not an uncertainty or passivity certificate.
#[derive(Debug, Clone, PartialEq)]
pub struct TransportMarch {
    /// Perfectly mixed node temperatures; stagnant nodes are `None`.
    pub node_temperatures_k: Vec<Option<f64>>,
    /// Branches in the original hydraulic graph's order.
    pub branches: Vec<BranchTransport>,
    /// Effective Robin references in [`TransportNetwork::regions`] order.
    pub reference_temperatures_k: Vec<f64>,
    /// Heat transferred from all walls into the air, W.
    pub wall_heat_rate_w: f64,
    /// External outlet sensible enthalpy minus external inlet enthalpy, W.
    pub external_heat_gain_w: f64,
    /// `external_heat_gain_w - wall_heat_rate_w`, W. Gated without correction.
    pub heat_imbalance_w: f64,
    /// Contribution predicted from admitted free-node hydraulic residuals, W.
    /// Disclosed for diagnosis, NEVER subtracted to pass the heat-balance gate.
    pub hydraulic_energy_defect_w: f64,
    /// Common reference for sensible enthalpy, K; not a boundary condition.
    pub enthalpy_reference_k: f64,
    /// Fresh/return mixtures and the independent outer balance, when requested.
    pub recirculation: Option<RecirculationReport>,
    /// Finite exhaust/fresh-supply recuperators and their separate outer ledger.
    pub heat_recovery: Option<caloric::CaloricHeatRecoveryReport>,
}

/// Input, transport, thermal-balance and cancellation failures.
#[derive(Debug)]
pub enum TransportError {
    /// Invalid shape, quantity, or tolerance.
    InvalidInput(&'static str),
    /// Invalid or ambiguous node boundary.
    Node { node: usize, reason: &'static str },
    /// Invalid branch or an unsupported zero-flow heat exchanger.
    Branch { branch: usize, reason: &'static str },
    /// A hydraulic node required to conserve flow is not adequately balanced.
    FlowImbalance {
        node: usize,
        residual_m3_s: f64,
        tolerance_m3_s: f64,
    },
    /// A global heat budget was not met; no march is returned.
    HeatImbalance {
        residual_w: f64,
        tolerance_w: f64,
        hydraulic_defect_w: f64,
    },
    /// Sum of absolute recomputed node heat residuals in a native circulation.
    CirculationResidual { residual_w: f64, tolerance_w: f64 },
    /// The bounded source-caloric return solve did not close its mixer budgets.
    CaloricRecirculationNotConverged {
        iterations: usize,
        max_mixing_residual_k: f64,
        mixing_heat_residual_w: f64,
    },
    /// The closed source-caloric solve exhausted its correction/mixer budgets.
    CaloricCirculationNotConverged {
        iterations: usize,
        temperature_correction_bound_k: f64,
        mixing_heat_residual_w: f64,
    },
    /// The finite exhaust-to-fresh thermal feedback did not close.
    CaloricHeatRecoveryNotConverged {
        iterations: usize,
        temperature_correction_bound_k: f64,
        supply_heat_residual_w: f64,
    },
    /// Original finite-stream exchanger admission or numerical refusal.
    Exchanger(crate::conjugate::caloric::exchanger::ExchangerError),
    /// A bounded work checkpoint refused more work.
    Interrupted,
    /// Existing channel or conjugate solver refusal, preserved without promotion.
    Airflow(AirflowError),
}

impl fmt::Display for TransportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "airflow heat transport: {self:?}")
    }
}
impl std::error::Error for TransportError {}
impl From<AirflowError> for TransportError {
    fn from(error: AirflowError) -> Self {
        Self::Airflow(error)
    }
}

/// Thermal transport bound to one immutable nominal hydraulic solution.
///
/// Volume and capacity balances are recomputed from branch flows rather than
/// trusted from the solution's public summary fields. Every external source
/// needs a temperature; every branch needs an explicit model. Regions have one
/// owner across the whole network. After admission, row order is branch-major,
/// then stream-wise in SOLVED flow direction, not declared edge direction.
#[derive(Debug)]
pub struct TransportNetwork<'a> {
    flow: &'a GraphSolution,
    air: TransportAir,
    models: Vec<BranchThermalModel>,
    offsets: Vec<usize>,
    outgoing: Vec<Vec<usize>>,
    downstream: Vec<usize>,
    order: Vec<usize>,
    mass_flows: Vec<f64>,
    capacities: Vec<f64>,
    external_capacity: Vec<f64>,
    capacity_residual: Vec<f64>,
    inlet_temperatures: Vec<Option<f64>>,
    reference_k: f64,
    config: TransportConfig,
    feedback: Option<Feedback>,
    circulation: Option<circulation::Circulation>,
}

impl<'a> TransportNetwork<'a> {
    /// Admit frozen flows, explicit branch laws, source temperatures and budgets.
    /// Heat exchange on a zero-flow branch refuses rather than inventing a
    /// stagnant-air convection model. Sink-only and interior inlet declarations
    /// also refuse. Independent anchored components and adiabatic dead legs work.
    pub fn new(
        cx: &Cx<'_>,
        flow: &'a GraphSolution,
        air: TransportAir,
        models: Vec<BranchThermalModel>,
        inlets: &[TransportInlet],
        config: TransportConfig,
    ) -> Result<Self, TransportError> {
        Self::new_inner(cx, flow, air, models, inlets, config, None)
    }

    /// Admit a CLOSED native hydraulic circulation with finite wall exchange.
    /// All pressure boundaries are explicitly pressure datums, not external
    /// fluid supplies. Incoming/outgoing flow is checked at EVERY node, including
    /// those datums. Each flowing component must reach a resolved wall-heat
    /// anchor; an adiabatic closed loop has no unique steady temperature.
    ///
    /// The positive reference supplies only numerical coordinates and the
    /// initial solid-iteration guess. It adds no reservoir or physical heat.
    /// The original branch laws, reference density/Cp, heat budgets and
    /// cancellation apply. At most MAX_CIRCULATION_NODES nodes are admitted.
    /// Hydraulics and coefficients stay frozen; this does not close nonlinear
    /// buoyancy feedback, fluid storage or hydraulic dissipation as heat.
    pub fn new_circulating(
        cx: &Cx<'_>,
        flow: &'a GraphSolution,
        air: TransportAir,
        models: Vec<BranchThermalModel>,
        reference_temperature: Temperature,
        config: TransportConfig,
    ) -> Result<Self, TransportError> {
        Self::new_inner(
            cx,
            flow,
            air,
            models,
            &[],
            config,
            Some(reference_temperature.value()),
        )
    }

    fn new_inner(
        cx: &Cx<'_>,
        flow: &'a GraphSolution,
        air: TransportAir,
        mut models: Vec<BranchThermalModel>,
        inlets: &[TransportInlet],
        config: TransportConfig,
        circulation_reference: Option<f64>,
    ) -> Result<Self, TransportError> {
        poll(cx)?;
        if let Some(reference) = circulation_reference {
            positive(reference, "circulation reference temperature")?;
            if flow.pressures.len() > MAX_CIRCULATION_NODES {
                return Err(TransportError::InvalidInput(
                    "native circulation node cap exceeded",
                ));
            }
        }
        positive(air.density.value(), "air density")?;
        positive(air.specific_heat_j_kg_k, "air specific heat")?;
        if flow.gravity.as_ref().is_some_and(|gravity| {
            let reference = gravity.reference_transport();
            reference.density_kg_m3() != air.density.value()
                || reference.specific_heat_j_kg_k() != air.specific_heat_j_kg_k
        }) {
            return Err(TransportError::InvalidInput(
                "gravity and thermal transport must use the same reference density and heat capacity",
            ));
        }
        positive(
            config.absolute_flow_tolerance.value(),
            "absolute flow tolerance",
        )?;
        positive(config.absolute_heat_tolerance_w, "absolute heat tolerance")?;
        for relative in [
            config.relative_flow_tolerance,
            config.relative_heat_tolerance,
        ] {
            if !(0.0..1.0).contains(&relative) {
                return Err(TransportError::InvalidInput(
                    "relative tolerances must be in [0, 1)",
                ));
            }
        }
        let n = flow.pressures.len();
        if n == 0 || models.len() != flow.branches.len() {
            return Err(TransportError::InvalidInput(
                "one thermal model per branch and at least one node are required",
            ));
        }
        let mut fixed = vec![false; n];
        for boundary in &flow.boundaries {
            poll(cx)?;
            if boundary.node >= n
                || !boundary.pressure.value().is_finite()
                || fixed[boundary.node]
                || boundary.pressure != flow.pressures[boundary.node]
            {
                return Err(TransportError::Node {
                    node: boundary.node,
                    reason: "invalid or duplicate hydraulic boundary",
                });
            }
            fixed[boundary.node] = true;
        }
        for pressure in &flow.pressures {
            finite(pressure.value(), "nodal pressure")?;
        }
        let mut outgoing = vec![Vec::new(); n];
        let mut downstream = Vec::with_capacity(models.len());
        let mut indegree = vec![0_usize; n];
        let mut volume_in = vec![0.0; n];
        let mut volume_out = vec![0.0; n];
        let mut capacity_in = vec![0.0; n];
        let mut capacity_out = vec![0.0; n];
        let mut mass_flows = Vec::with_capacity(models.len());
        let mut capacities = Vec::with_capacity(models.len());
        let mut offsets = vec![0_usize];
        let mut names = BTreeSet::new();
        for (index, (branch, model)) in flow.branches.iter().zip(&mut models).enumerate() {
            poll(cx)?;
            let bad = |reason| TransportError::Branch {
                branch: index,
                reason,
            };
            if branch.from >= n || branch.to >= n || branch.from == branch.to {
                return Err(bad("invalid endpoints"));
            }
            let q = finite(branch.flow.value(), "branch volume flow")?;
            let (up, down) = if q < 0.0 {
                (branch.to, branch.from)
            } else {
                (branch.from, branch.to)
            };
            let drive = finite(
                branch.dissipative_pressure_drop.value(),
                "dissipative pressure drive",
            )?;
            let head = flow.gravity.as_ref().map_or(Ok(0.0), |gravity| {
                gravity
                    .pressure_heads_pa()
                    .get(index)
                    .copied()
                    .ok_or_else(|| bad("gravity binding does not cover this branch"))
            })?;
            let from_pressure = flow.pressures[branch.from].value();
            let to_pressure = flow.pressures[branch.to].value();
            let reconstructed = finite(
                (from_pressure - to_pressure) + head,
                "pressure and gravity drive",
            )?;
            let scale = from_pressure
                .abs()
                .max(to_pressure.abs())
                .max(head.abs())
                .max(drive.abs());
            // A reduced hydrostatic solve can retain a tiny drive that rounds
            // in published static pressures. Permit only that reconstruction
            // roundoff, not a different public pressure field or head binding.
            if branch.gravity_pressure_head.value() != head
                || (reconstructed - drive).abs() > (64.0 * f64::EPSILON) * scale
            {
                return Err(bad("hydraulic pressure field and gravity binding disagree"));
            }
            if q != 0.0 && (drive == 0.0 || drive.is_sign_positive() != q.is_sign_positive()) {
                return Err(bad(
                    "nonzero passive flow must follow the total pressure and gravity drive",
                ));
            }
            let mass = finite(q.abs() * air.density.value(), "branch mass flow")?;
            let capacity = finite(mass * air.specific_heat_j_kg_k, "branch capacity rate")?;
            if q != 0.0 && (mass <= 0.0 || capacity <= 0.0) {
                return Err(bad("nonzero mass or capacity flow underflowed"));
            }
            mass_flows.push(mass);
            capacities.push(capacity);
            downstream.push(down);
            if q != 0.0 {
                outgoing[up].push(index);
                indegree[down] += 1;
                volume_out[up] = finite(volume_out[up] + q.abs(), "outgoing volume flow")?;
                volume_in[down] = finite(volume_in[down] + q.abs(), "incoming volume flow")?;
                capacity_out[up] = finite(capacity_out[up] + capacity, "outgoing capacity flow")?;
                capacity_in[down] = finite(capacity_in[down] + capacity, "incoming capacity flow")?;
            }
            let count = match model {
                BranchThermalModel::Adiabatic => 0,
                BranchThermalModel::Exchange(segments) => {
                    if segments.is_empty() || q == 0.0 {
                        return Err(bad("a heat exchanger requires segments and nonzero flow"));
                    }
                    if q < 0.0 {
                        segments.reverse();
                    }
                    for segment in segments.iter() {
                        poll(cx)?;
                        if !names.insert(segment.region().to_string()) {
                            return Err(bad("a solid region has more than one thermal owner"));
                        }
                    }
                    segments.len()
                }
            };
            let end = offsets
                .last()
                .copied()
                .unwrap_or(0)
                .checked_add(count)
                .ok_or(TransportError::InvalidInput("thermal row count overflow"))?;
            offsets.push(end);
        }
        let mut external_capacity = vec![0.0; n];
        let mut capacity_residual = vec![0.0; n];
        for node in 0..n {
            poll(cx)?;
            let residual = finite(volume_out[node] - volume_in[node], "node volume residual")?;
            let capacity_difference = finite(
                capacity_out[node] - capacity_in[node],
                "node capacity residual",
            )?;
            if fixed[node] && circulation_reference.is_none() {
                external_capacity[node] = capacity_difference;
            } else {
                let tolerance = finite(
                    config.absolute_flow_tolerance.value()
                        + config.relative_flow_tolerance * volume_in[node].max(volume_out[node]),
                    "flow threshold",
                )?;
                if residual.abs() > tolerance {
                    return Err(TransportError::FlowImbalance {
                        node,
                        residual_m3_s: residual,
                        tolerance_m3_s: tolerance,
                    });
                }
                capacity_residual[node] = capacity_difference;
            }
        }
        let mut inlet_temperatures = vec![None; n];
        for inlet in inlets {
            poll(cx)?;
            let node = inlet.node;
            if node >= n || external_capacity[node] <= 0.0 || inlet_temperatures[node].is_some() {
                return Err(TransportError::Node {
                    node,
                    reason: "temperature declarations require a unique external supply",
                });
            }
            inlet_temperatures[node] =
                Some(positive(inlet.temperature.value(), "inlet temperature")?);
        }
        for node in 0..n {
            if external_capacity[node] > 0.0 && inlet_temperatures[node].is_none() {
                return Err(TransportError::Node {
                    node,
                    reason: "external supply has no inlet temperature",
                });
            }
        }
        let mut ready: BTreeSet<usize> = indegree
            .iter()
            .enumerate()
            .filter_map(|(node, &degree)| (degree == 0).then_some(node))
            .collect();
        let mut order = Vec::with_capacity(n);
        while let Some(node) = ready.pop_first() {
            poll(cx)?;
            order.push(node);
            for &branch in &outgoing[node] {
                poll(cx)?;
                let next = downstream[branch];
                indegree[next] -= 1;
                if indegree[next] == 0 {
                    ready.insert(next);
                }
            }
        }
        if order.len() != n {
            if circulation_reference.is_none() {
                return Err(TransportError::InvalidInput(
                    "directed recirculation is not a passive transport DAG; use new_circulating for a closed wall-anchored loop",
                ));
            }
            // Simultaneous equations, not a purported topological ordering.
            order = (0..n).collect();
        }
        let reference_k = inlet_temperatures
            .iter()
            .flatten()
            .next()
            .copied()
            .unwrap_or(circulation_reference.unwrap_or(0.0));
        let mut network = Self {
            flow,
            air,
            models,
            offsets,
            outgoing,
            downstream,
            order,
            mass_flows,
            capacities,
            external_capacity,
            capacity_residual,
            inlet_temperatures,
            reference_k,
            config,
            feedback: None,
            circulation: None,
        };
        // Admit the very same channel arithmetic before any caller solid work.
        for branch in 0..network.models.len() {
            poll(cx)?;
            if matches!(network.models[branch], BranchThermalModel::Exchange(_)) {
                network.path(branch, reference_k)?;
            }
        }
        if circulation_reference.is_some() {
            network.circulation = Some(circulation::Circulation::new(&network, cx)?);
        }
        Ok(network)
    }

    /// The immutable hydraulic solution supplying this network's branch flows.
    #[must_use]
    pub const fn hydraulics(&self) -> &GraphSolution {
        self.flow
    }

    /// Solid regions in branch-major, actual stream-wise order. This is the
    /// ordering for wall inputs, reference outputs, and the coupled callback.
    #[must_use]
    pub fn regions(&self) -> Vec<&str> {
        self.models
            .iter()
            .flat_map(|model| match model {
                BranchThermalModel::Adiabatic => &[],
                BranchThermalModel::Exchange(segments) => segments.as_slice(),
            })
            .map(AirSegment::region)
            .collect()
    }

    /// Seed all solid references with zero-heat transport of the declared inlets.
    /// Downstream branches already see any upstream mixing, not an invented
    /// uniform ambient. This is an initial guess, not a solved temperature field.
    /// A closed circulation instead uses its explicitly supplied reference as
    /// this guess; there is no unique zero-heat closed-loop temperature.
    pub fn initial_references(&self, cx: &Cx<'_>) -> Result<Vec<f64>, TransportError> {
        poll(cx)?;
        if self.circulation.is_some() {
            return Ok(vec![
                self.reference_k;
                self.offsets.last().copied().unwrap_or(0)
            ]);
        }
        Ok(self.march_inner(cx, None)?.reference_temperatures_k)
    }

    /// Transport prescribed positive wall temperatures, in [`Self::regions`]
    /// order. Returns nothing on interruption or a violated global heat budget.
    pub fn march(&self, cx: &Cx<'_>, walls_k: &[f64]) -> Result<TransportMarch, TransportError> {
        if walls_k.len() != self.offsets.last().copied().unwrap_or(0) {
            return Err(TransportError::InvalidInput(
                "one wall temperature per thermal region is required",
            ));
        }
        for &wall in walls_k {
            poll(cx)?;
            positive(wall, "wall temperature")?;
        }
        self.march_inner(cx, Some(walls_k))
    }

    pub(super) fn row_range(&self, branch: usize) -> Range<usize> {
        self.offsets[branch]..self.offsets[branch + 1]
    }

    pub(super) fn path(&self, branch: usize, inlet: f64) -> Result<AirPath, TransportError> {
        let BranchThermalModel::Exchange(segments) = &self.models[branch] else {
            return Err(TransportError::InvalidInput(
                "an adiabatic branch has no air path",
            ));
        };
        Ok(AirPath::new(
            inlet,
            self.mass_flows[branch],
            self.air.specific_heat_j_kg_k,
            segments.clone(),
        )?)
    }

    fn march_inner(
        &self,
        cx: &Cx<'_>,
        walls: Option<&[f64]>,
    ) -> Result<TransportMarch, TransportError> {
        if let Some(circulation) = &self.circulation {
            return circulation.march(
                self,
                cx,
                walls.ok_or(TransportError::InvalidInput(
                    "closed circulation needs its actual wall temperatures",
                ))?,
            );
        }
        match &self.feedback {
            Some(feedback) => feedback.march(self, cx, walls),
            None => self.march_once(cx, walls, &self.inlet_temperatures),
        }
    }

    fn march_once(
        &self,
        cx: &Cx<'_>,
        walls: Option<&[f64]>,
        inlets: &[Option<f64>],
    ) -> Result<TransportMarch, TransportError> {
        self.march_once_with_nodes(cx, walls, inlets, None)
    }

    fn march_once_with_nodes(
        &self,
        cx: &Cx<'_>,
        walls: Option<&[f64]>,
        inlets: &[Option<f64>],
        solved_nodes: Option<&[f64]>,
    ) -> Result<TransportMarch, TransportError> {
        self.march_once_with_source(cx, walls, inlets, solved_nodes, None, None)
    }

    // Topology, branch orientation, region ownership and the watt ledger have
    // one owner. A source path changes the transported coordinate to sensible
    // enthalpy and supplies its own original channel law and inverse.
    fn march_once_with_source(
        &self,
        cx: &Cx<'_>,
        walls: Option<&[f64]>,
        inlets: &[Option<f64>],
        solved_nodes: Option<&[f64]>,
        source: Option<caloric::CaloricContext<'_>>,
        mut caloric_capture: Option<caloric::CaloricCapture<'_>>,
    ) -> Result<TransportMarch, TransportError> {
        poll(cx)?;
        if source.is_some()
            && (self.feedback.is_some() || self.circulation.is_some() != solved_nodes.is_some())
        {
            return Err(TransportError::InvalidInput(
                "source-caloric transport requires a native DAG or solved closed circulation",
            ));
        }
        let reference_k = source
            .and_then(|source| source.reference_k)
            .unwrap_or_else(|| {
                inlets
                    .iter()
                    .flatten()
                    .next()
                    .copied()
                    .unwrap_or(self.reference_k)
            });
        let n = self.order.len();
        let source_circulation = source.is_some() && solved_nodes.is_some();
        let circulation_trial = source_circulation
            && caloric_capture
                .as_ref()
                .is_some_and(|capture| capture.circulation_residuals_w.is_some());
        if caloric_capture.as_ref().is_some_and(|capture| {
            capture.node_enthalpies.len() != n
                || capture.branch_enthalpy_gains.len() != self.models.len()
                || capture
                    .circulation_residuals_w
                    .as_ref()
                    .is_some_and(|values| values.len() != n || !source_circulation)
        }) || solved_nodes.is_some_and(|values| values.len() != n)
            || source
                .and_then(|source| source.inlet_enthalpies)
                .is_some_and(|values| values.len() != n)
        {
            return Err(TransportError::InvalidInput(
                "source enthalpy coordinate shape",
            ));
        }
        // Keep closed-loop mixer watts in relative form. Subtracting rounded
        // outlet enthalpies would erase a weak wall anchor at a large h.
        let mut circulation_residuals =
            source_circulation.then(|| vec![fs_math::dd::Dd::from_f64(0.0); n]);
        let mut mixers = vec![Mixer::default(); n];
        for (node, &temperature) in inlets.iter().enumerate() {
            poll(cx)?;
            if let Some(temperature) = temperature {
                if let Some(source) = source {
                    mixers[node].add_coordinate(
                        source.external_mass[node],
                        source.inlet_enthalpy(node, reference_k, temperature)?,
                    )?;
                } else {
                    mixers[node].add(self.external_capacity[node], temperature)?;
                }
            }
        }
        let mut result = TransportMarch {
            node_temperatures_k: vec![None; n],
            branches: vec![
                BranchTransport {
                    inlet_temperature_k: None,
                    outlet_temperature_k: None,
                    march: None
                };
                self.models.len()
            ],
            reference_temperatures_k: vec![0.0; self.offsets.last().copied().unwrap_or(0)],
            wall_heat_rate_w: 0.0,
            external_heat_gain_w: 0.0,
            heat_imbalance_w: 0.0,
            hydraulic_energy_defect_w: 0.0,
            enthalpy_reference_k: reference_k,
            recirculation: None,
            heat_recovery: None,
        };
        let mut gross_wall = 0.0;
        let mut gross_external = 0.0;
        for &node in &self.order {
            poll(cx)?;
            let coordinate = if let Some(values) = solved_nodes {
                let circulation = self.circulation.as_ref().expect("native circulation solve");
                (circulation.incoming_capacities[node] > 0.0).then_some(values[node])
            } else {
                mixers[node].temperature
            };
            let Some(coordinate) = coordinate else {
                if !self.outgoing[node].is_empty() {
                    return Err(TransportError::Node {
                        node,
                        reason: "active node has no thermally supplied incoming flow",
                    });
                }
                continue;
            };
            let temperature = match source {
                Some(source) => source.temperature(reference_k, coordinate)?,
                None => coordinate,
            };
            if let Some(capture) = &mut caloric_capture {
                capture.node_enthalpies[node] = Some(coordinate);
            }
            result.node_temperatures_k[node] = Some(temperature);
            let entering_temperature = inlets[node].unwrap_or(temperature);
            let (external_heat, hydraulic_defect) = if let Some(source) = source {
                let external = source.external_mass[node];
                let specific_h = if external > 0.0 {
                    source.inlet_enthalpy(node, reference_k, entering_temperature)?
                } else {
                    coordinate
                };
                (
                    finite(-external * specific_h, "external source enthalpy")?,
                    finite(
                        source.mass_residual[node] * coordinate,
                        "hydraulic source energy defect",
                    )?,
                )
            } else {
                let external = self.external_capacity[node];
                (
                    finite(
                        -external
                            * (if external > 0.0 {
                                entering_temperature
                            } else {
                                temperature
                            } - reference_k),
                        "external sensible enthalpy",
                    )?,
                    self.capacity_residual[node] * (temperature - reference_k),
                )
            };
            result.external_heat_gain_w = finite(
                result.external_heat_gain_w + external_heat,
                "external heat gain",
            )?;
            gross_external = finite(
                gross_external + external_heat.abs(),
                "gross external enthalpy",
            )?;
            result.hydraulic_energy_defect_w = finite(
                result.hydraulic_energy_defect_w + hydraulic_defect,
                "hydraulic energy defect",
            )?;
            for &branch in &self.outgoing[node] {
                poll(cx)?;
                let mut outlet = temperature;
                let mut outlet_coordinate = coordinate;
                let mut source_heat_w = 0.0;
                let mut air_march = None;
                if let BranchThermalModel::Exchange(_) = &self.models[branch] {
                    let range = self.row_range(branch);
                    if let Some(walls) = walls {
                        let marched = match source {
                            Some(source) => {
                                let path = source.path(self, branch, temperature)?;
                                if let Some(capture) = &mut caloric_capture {
                                    let (marched, gain) =
                                        path.march_with_enthalpy_gain(&walls[range.clone()])?;
                                    capture.branch_enthalpy_gains[branch] = gain;
                                    marched
                                } else {
                                    path.march(&walls[range.clone()])?
                                }
                            }
                            None => self
                                .path(branch, temperature)?
                                .march(&walls[range.clone()])?,
                        };
                        result.reference_temperatures_k[range]
                            .copy_from_slice(&marched.reference_temperatures_k());
                        outlet = marched.outlet_temperature_k;
                        if source.is_some() {
                            source_heat_w = marched.total_heat_rate_w;
                            // Keep the original relative heat through junctions;
                            // re-integrating rounded absolute endpoints would
                            // erase weak but representable branch heat.
                            outlet_coordinate = finite(
                                coordinate + marched.total_heat_rate_w / self.mass_flows[branch],
                                "advected source enthalpy",
                            )?;
                        }
                        result.wall_heat_rate_w = finite(
                            result.wall_heat_rate_w + marched.total_heat_rate_w,
                            "total wall heat",
                        )?;
                        for segment in &marched.segments {
                            poll(cx)?;
                            gross_wall =
                                finite(gross_wall + segment.heat_rate_w.abs(), "gross wall heat")?;
                        }
                        air_march = Some(marched);
                    } else {
                        result.reference_temperatures_k[range].fill(temperature);
                    }
                }
                positive(outlet, "branch outlet temperature")?;
                if let Some(residuals) = &mut circulation_residuals {
                    use fs_math::dd::Dd;
                    let down = self.downstream[branch];
                    let values = solved_nodes.expect("source circulation coordinates");
                    let contribution = Dd::from_f64(self.mass_flows[branch])
                        * (Dd::from_f64(coordinate) - Dd::from_f64(values[down]))
                        + Dd::from_f64(source_heat_w);
                    let next = residuals[down] + contribution;
                    finite(next.hi, "source circulation mixer sum")?;
                    finite(next.lo, "source circulation mixer tail")?;
                    residuals[down] = next;
                }
                if source.is_some() {
                    mixers[self.downstream[branch]]
                        .add_coordinate(self.mass_flows[branch], outlet_coordinate)?;
                } else {
                    mixers[self.downstream[branch]].add(self.capacities[branch], outlet)?;
                }
                result.branches[branch] = BranchTransport {
                    inlet_temperature_k: Some(temperature),
                    outlet_temperature_k: Some(outlet),
                    march: air_march,
                };
            }
        }
        result.heat_imbalance_w = finite(
            result.external_heat_gain_w - result.wall_heat_rate_w,
            "global heat imbalance",
        )?;
        let threshold = finite(
            self.config.absolute_heat_tolerance_w
                + self.config.relative_heat_tolerance * gross_wall.max(gross_external),
            "global heat threshold",
        )?;
        if let Some(values) = solved_nodes {
            let mut residual = 0.0;
            for (node, mixer) in mixers.iter().enumerate() {
                poll(cx)?;
                let watts = if let Some(exact) = &circulation_residuals {
                    finite(exact[node].to_f64(), "source circulation mixer watts")?
                } else {
                    mixer.temperature.map_or(0.0, |recomputed| {
                        mixer.capacity * (values[node] - recomputed)
                    })
                };
                residual = finite(residual + watts.abs(), "circulation mixing power residual")?;
                if let Some(capture) = &mut caloric_capture {
                    if let Some(output) = &mut capture.circulation_residuals_w {
                        output[node] = watts;
                    }
                }
            }
            if !circulation_trial && residual > threshold {
                return Err(TransportError::CirculationResidual {
                    residual_w: residual,
                    tolerance_w: threshold,
                });
            }
        }
        if !circulation_trial && result.heat_imbalance_w.abs() > threshold {
            return Err(TransportError::HeatImbalance {
                residual_w: result.heat_imbalance_w,
                tolerance_w: threshold,
                hydraulic_defect_w: result.hydraulic_energy_defect_w,
            });
        }
        poll(cx)?;
        Ok(result)
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct Mixer {
    capacity: f64,
    temperature: Option<f64>,
}

impl Mixer {
    fn add(&mut self, capacity: f64, temperature: f64) -> Result<(), TransportError> {
        positive(temperature, "mixed stream temperature")?;
        self.add_coordinate(capacity, temperature)?;
        positive(
            self.temperature.expect("added stream"),
            "mixed node temperature",
        )?;
        Ok(())
    }

    // The source-caloric path mixes signed relative enthalpy with MASS flow.
    // The frozen-Cp path retains its original positive temperature coordinate.
    fn add_coordinate(&mut self, capacity: f64, coordinate: f64) -> Result<(), TransportError> {
        positive(capacity, "mixing flow weight")?;
        finite(coordinate, "mixed stream coordinate")?;
        let total = positive(self.capacity + capacity, "total mixing capacity")?;
        // Incremental convex averaging avoids overflowing capacity * absolute K.
        self.temperature = Some(finite(
            match self.temperature {
                Some(previous) => previous + (coordinate - previous) * (capacity / total),
                None => coordinate,
            },
            "mixed node coordinate",
        )?);
        self.capacity = total;
        Ok(())
    }
}

fn poll(cx: &Cx<'_>) -> Result<(), TransportError> {
    cx.checkpoint().map_err(|_| TransportError::Interrupted)
}
fn finite(value: f64, name: &'static str) -> Result<f64, TransportError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(TransportError::InvalidInput(name))
    }
}
fn positive(value: f64, name: &'static str) -> Result<f64, TransportError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(TransportError::InvalidInput(name))
    }
}

#[cfg(test)]
mod tests;
