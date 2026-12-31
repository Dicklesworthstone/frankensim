//! Assembly binding for the kernel's transactional step-doubling driver.
//!
//! The authored relative tolerance is dimensionless. Every admitted dynamic
//! coordinate participates independently, so converting its units does not
//! change the norm. Unknown owner state refuses instead of disappearing from
//! the error estimate. This is a local estimate, not a trajectory certificate.

use fs_evidence::uncertainty::{ComplianceVerdict, EngineeringUncertaintyKind as Uk};
use fs_exec::Cx;
use fs_gas::component::ClosedGasParcel;
use fs_scenario::assembly::draft::{ProbeDecl, ProbeKind, StepPolicy, TimePlan};
use fs_system::elements::{ControllerState, GasContents, Motion, SignalClock, SourceAccount};
use fs_system::{
    AdaptiveConfig, AdaptiveError, AdaptiveReport, Checkpoint, LoweredSystem, NodeId, System,
};

use super::certified_enclosure::EnclosureAuthority;
use super::{MAX_TRANSIENT_STEPS, SolveRefusal, outside_card, staged_refusal};

pub(super) fn sample_tolerance(time_s: f64, sample_s: f64, period_s: f64) -> f64 {
    32.0 * f64::EPSILON * time_s.abs().max(sample_s.abs()).max(period_s)
}

fn refusal(what: impl Into<String>) -> SolveRefusal {
    staged_refusal(
        "cli-assembly-adaptive-state",
        "run",
        what,
        "use fixed stepping for this owner or provide its complete adaptive state coordinates",
    )
}

pub(super) struct AdaptiveRun {
    metric: StateMetric,
    config: AdaptiveConfig,
    maximum_step_s: f64,
    next_step_s: f64,
    origin_s: f64,
    outputs: Vec<(f64, u64)>,
    refinement: Vec<f64>,
    next_refinement: usize,
}

impl AdaptiveRun {
    pub(super) fn bind(
        lowered: &LoweredSystem,
        plan: &TimePlan,
        probes: &[ProbeDecl],
        refinement: Option<(f64, &[f64])>,
    ) -> Result<Option<Self>, SolveRefusal> {
        let StepPolicy::Adaptive {
            dt_initial,
            dt_min,
            dt_max,
            relative_tol,
            order,
        } = plan.step_policy
        else {
            return Ok(None);
        };
        if let Some(probe) = probes
            .iter()
            .find(|p| matches!(p.kind, ProbeKind::Microphone { .. }))
        {
            return Err(staged_refusal(
                "cli-assembly-adaptive-probe",
                "run",
                format!(
                    "microphone '{}' requires a uniform physical step",
                    probe.name
                ),
                "use a uniform fixed time plan for microphone decimation",
            ));
        }
        if !(1..=32).contains(&order)
            || !(relative_tol.is_finite() && relative_tol > 0.0 && relative_tol < 1.0)
        {
            return Err(refusal(
                "adaptive order must be 1..=32 and relative tolerance in (0, 1)",
            ));
        }
        let maximum_step_s = refinement.map_or(dt_max.value, |(cap, _)| dt_max.value.min(cap));
        if !(maximum_step_s.is_finite() && maximum_step_s > 0.0) {
            return Err(refusal(
                "adaptive maximum comparison interval is not positive and finite",
            ));
        }
        let mut periods = vec![1.0 / plan.default_sample_rate.value];
        for probe in probes {
            if matches!(
                probe.kind,
                ProbeKind::Thermocouple { .. } | ProbeKind::FieldQuantity { .. }
            ) {
                periods.push(1.0 / probe.sample_rate.value);
            }
        }
        if periods.iter().any(|p| !p.is_finite() || *p <= 0.0) {
            return Err(refusal(
                "an adaptive output period is not positive and finite",
            ));
        }
        periods.sort_by(f64::total_cmp);
        periods.dedup();
        // Every accepted comparison keeps two kernel steps. These lower
        // bounds reject plainly impossible horizons before taking a step;
        // the runner's actual accepted-step count remains authoritative.
        let intervals = (plan.horizon.value / maximum_step_s).max(plan.horizon.value / periods[0]);
        if intervals.ceil() > (MAX_TRANSIENT_STEPS / 2 + 1) as f64 {
            return Err(staged_refusal(
                "cli-assembly-step-limit",
                "run",
                "the adaptive step cap or output rate already exceeds the accepted-step limit",
                "increase the maximum step, lower the output rate, or reduce the horizon",
            ));
        }
        let grid = match refinement {
            Some((_, times)) => bisected_grid(times)?,
            None => Vec::new(),
        };
        let origin_s = lowered.system.time_s();
        if let Some((_, times)) = refinement
            && (times.first().copied() != Some(origin_s)
                || times.last().copied() != Some(origin_s + plan.horizon.value))
        {
            return Err(refusal(
                "the refinement trace does not span this run's exact horizon",
            ));
        }
        Ok(Some(Self {
            metric: StateMetric::bind(lowered, relative_tol)?,
            config: AdaptiveConfig {
                order: u32::from(order),
                min_step_s: dt_min.value.min(maximum_step_s),
                ..AdaptiveConfig::default()
            },
            maximum_step_s,
            next_step_s: dt_initial.value.min(maximum_step_s),
            origin_s,
            outputs: periods.into_iter().map(|p| (p, 1)).collect(),
            refinement: grid,
            next_refinement: 0,
        }))
    }

    pub(super) fn advance(
        &mut self,
        system: &mut System,
        horizon_s: f64,
        cx: &Cx<'_>,
    ) -> Result<AdaptiveReport, SolveRefusal> {
        let mut target_s = horizon_s;
        for &(period, index) in &self.outputs {
            let output_s = self.origin_s + index as f64 * period;
            target_s = target_s.min(output_s);
        }
        if let Some(&required_s) = self.refinement.get(self.next_refinement) {
            // A mandatory refinement midpoint must never be skipped by a
            // nearby output tick. Coalesce only the output tick, keeping the
            // exact midpoint (or original endpoint) of the nominal grid.
            if required_s <= target_s
                || (required_s - target_s).abs() <= sample_tolerance(required_s, target_s, 0.0)
            {
                target_s = required_s;
            }
        }
        if !(target_s.is_finite() && target_s > system.time_s() && target_s <= horizon_s) {
            return Err(staged_refusal(
                "cli-assembly-time-progress",
                "run",
                "the next adaptive output/refinement boundary cannot advance the clock",
                "lower the output rate or rescale simulation time",
            ));
        }
        let report = system
            .step_adaptive_toward(
                target_s,
                self.next_step_s.min(self.maximum_step_s),
                self.config,
                |initial, coarse, refined| self.metric.value(initial, coarse, refined),
                cx,
            )
            .map_err(|error| {
                if cx.cancel_gate().is_requested() {
                    SolveRefusal::plain(
                        "cli-solve-cancelled",
                        "cancelled during adaptive stepping",
                        "resume",
                    )
                } else {
                    let outside = match &error {
                        AdaptiveError::Step(step) => {
                            outside_card("cli-assembly-adaptive-step", step)
                        }
                        _ => None,
                    };
                    outside.unwrap_or_else(|| {
                        staged_refusal(
                            "cli-assembly-adaptive-step",
                            "run",
                            format!("adaptive kernel step failed: {error}"),
                            "check the state scales, declared method order, and minimum step",
                        )
                    })
                }
            })?;
        self.next_step_s = report
            .suggested_dt_s
            .clamp(self.config.min_step_s, self.maximum_step_s);
        for (period, index) in &mut self.outputs {
            let output_s = self.origin_s + *index as f64 * *period;
            if output_s <= report.time_s
                || (output_s - report.time_s).abs()
                    <= sample_tolerance(report.time_s, output_s, *period)
            {
                *index += 1;
            }
        }
        while self
            .refinement
            .get(self.next_refinement)
            .is_some_and(|t| *t <= report.time_s)
        {
            self.next_refinement += 1;
        }
        Ok(report)
    }
}

/// Refining only dt_initial is ineffective once adaptivity has reduced the
/// step. Require both the midpoint and endpoint of every retained interval.
fn bisected_grid(times_s: &[f64]) -> Result<Vec<f64>, SolveRefusal> {
    if times_s.len() < 2 || times_s.len() - 1 > MAX_TRANSIENT_STEPS / 4 {
        return Err(refusal(
            "the adaptive refinement trace is empty or exceeds the step budget",
        ));
    }
    let mut out = Vec::with_capacity(2 * (times_s.len() - 1));
    for pair in times_s.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let midpoint = a + 0.5 * (b - a);
        if !(a.is_finite() && b.is_finite() && a < midpoint && midpoint < b) {
            return Err(refusal(
                "an adaptive trace interval has no representable interior midpoint",
            ));
        }
        out.extend([midpoint, b]);
    }
    Ok(out)
}

enum Coordinates {
    Scalar(NodeId),
    Motion(NodeId),
    Vector(NodeId),
    Gas(NodeId),
    Contents(NodeId),
    Source(NodeId),
    Controller(NodeId),
}

struct StateMetric {
    entries: Vec<Coordinates>,
    relative_tol: f64,
}

impl StateMetric {
    fn bind(lowered: &LoweredSystem, relative_tol: f64) -> Result<Self, SolveRefusal> {
        let mut entries = Vec::new();
        for (name, &node) in &lowered.node_map {
            let system = &lowered.system;
            let entry = if system.state::<f64>(node).is_some() {
                Coordinates::Scalar(node)
            } else if system.state::<Motion>(node).is_some() {
                Coordinates::Motion(node)
            } else if system.state::<Vec<f64>>(node).is_some() {
                Coordinates::Vector(node)
            } else if system.state::<ClosedGasParcel>(node).is_some() {
                Coordinates::Gas(node)
            } else if system.state::<GasContents>(node).is_some() {
                Coordinates::Contents(node)
            } else if system.state::<SourceAccount>(node).is_some() {
                Coordinates::Source(node)
            } else if system.state::<ControllerState>(node).is_some() {
                Coordinates::Controller(node)
            } else if system.state::<()>(node).is_some()
                || system.state::<SignalClock>(node).is_some()
            {
                continue;
            } else {
                return Err(refusal(format!(
                    "component '{name}' has no complete assembly adaptive state metric"
                )));
            };
            entries.push(entry);
        }
        if entries.is_empty() {
            return Err(refusal(
                "the assembly has no dynamic coordinate for adaptive error control",
            ));
        }
        Ok(Self {
            entries,
            relative_tol,
        })
    }

    fn value(&self, initial: &Checkpoint, coarse: &Checkpoint, refined: &Checkpoint) -> f64 {
        self.compare([initial, coarse, refined]).unwrap_or(f64::NAN)
    }

    fn compare(&self, points: [&Checkpoint; 3]) -> Option<f64> {
        let mut norm = RelativeNorm::new(self.relative_tol);
        for entry in &self.entries {
            match *entry {
                Coordinates::Scalar(n) => {
                    let [a, b, c] = states::<f64>(points, n)?;
                    norm.include(*a, *b, *c);
                }
                Coordinates::Motion(n) => {
                    let [a, b, c] = states::<Motion>(points, n)?;
                    norm.include(a.position_m, b.position_m, c.position_m);
                    norm.include(a.velocity_m_s, b.velocity_m_s, c.velocity_m_s);
                }
                Coordinates::Vector(n) => {
                    let [a, b, c] = states::<Vec<f64>>(points, n)?;
                    norm.vector(a, b, c)?;
                }
                Coordinates::Gas(n) => {
                    let [a, b, c] = states::<ClosedGasParcel>(points, n)?;
                    norm.include(a.volume_m3(), b.volume_m3(), c.volume_m3());
                    norm.include(
                        a.state().state().temperature,
                        b.state().state().temperature,
                        c.state().state().temperature,
                    );
                    norm.include(a.mass_kg(), b.mass_kg(), c.mass_kg());
                    let [am, bm, cm] = [a, b, c].map(|p| p.model().thermodynamics());
                    if am.components().len() != bm.components().len()
                        || am.components().len() != cm.components().len()
                        || am
                            .components()
                            .iter()
                            .zip(bm.components())
                            .any(|(x, y)| x.species() != y.species())
                        || am
                            .components()
                            .iter()
                            .zip(cm.components())
                            .any(|(x, y)| x.species() != y.species())
                    {
                        return None;
                    }
                    norm.vector(
                        am.mole_composition().fractions(),
                        bm.mole_composition().fractions(),
                        cm.mole_composition().fractions(),
                    )?;
                }
                Coordinates::Contents(n) => {
                    let [a, b, c] = states::<GasContents>(points, n)?;
                    norm.include(a.mass_kg, b.mass_kg, c.mass_kg);
                    norm.include(a.energy_j, b.energy_j, c.energy_j);
                    norm.include(a.volume_m3, b.volume_m3, c.volume_m3);
                    norm.vector(&a.carried_kg, &b.carried_kg, &c.carried_kg)?;
                }
                Coordinates::Source(n) => {
                    let [a, b, c] = states::<SourceAccount>(points, n)?;
                    // Old accumulated work must not mask error in this interval.
                    norm.include(
                        0.0,
                        b.energy_in_j - a.energy_in_j,
                        c.energy_in_j - a.energy_in_j,
                    );
                }
                Coordinates::Controller(n) => {
                    let [a, b, c] = states::<ControllerState>(points, n)?;
                    if b.samples() != c.samples() {
                        return None;
                    }
                    norm.vector(a.coordinates(), b.coordinates(), c.coordinates())?;
                    norm.vector(a.held_output(), b.held_output(), c.held_output())?;
                }
            }
        }
        Some(norm.value())
    }
}

fn states<'a, T: 'static>(points: [&'a Checkpoint; 3], node: NodeId) -> Option<[&'a T; 3]> {
    Some([
        points[0].state::<T>(node)?,
        points[1].state::<T>(node)?,
        points[2].state::<T>(node)?,
    ])
}

struct RelativeNorm {
    maximum: f64,
    count: usize,
    tolerance: f64,
}

impl RelativeNorm {
    fn new(tolerance: f64) -> Self {
        Self {
            maximum: 0.0,
            count: 0,
            tolerance,
        }
    }

    fn include(&mut self, initial: f64, coarse: f64, refined: f64) {
        self.count += 1;
        if !self.maximum.is_finite() {
            return;
        }
        if !(initial.is_finite() && coarse.is_finite() && refined.is_finite()) {
            self.maximum = f64::NAN;
            return;
        }
        let scale = initial.abs().max(coarse.abs()).max(refined.abs());
        let difference = (coarse - refined).abs();
        let relative = if scale == 0.0 {
            0.0
        } else if difference.is_finite() {
            difference / scale
        } else {
            // Avoid overflow when finite coordinates have opposite signs.
            (coarse / scale - refined / scale).abs()
        };
        let error = relative / self.tolerance;
        self.maximum = if error.is_finite() {
            self.maximum.max(error)
        } else {
            f64::NAN
        };
    }

    fn vector(&mut self, a: &[f64], b: &[f64], c: &[f64]) -> Option<()> {
        if a.len() != b.len() || a.len() != c.len() {
            return None;
        }
        for ((&x, &y), &z) in a.iter().zip(b).zip(c) {
            self.include(x, y, z);
        }
        Some(())
    }

    fn value(self) -> f64 {
        if self.count == 0 {
            f64::NAN
        } else {
            self.maximum
        }
    }
}

/// Candidate adaptive refinement actions driven by the 8-term
/// `EngineeringUncertaintyBudget` (`FlippingUnknown`) in medium-timescale
/// per-solve refinement (Artifact G4, bead `frankensim-rc-1109-root-3gc12.28.6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RefinementAction {
    /// Halve the integration step `dt` (targets `Discretization`).
    HalveDt,
    /// Tighten Newton / monolithic solver tolerance (targets `SolverAlgebraic`).
    TightenNewton,
    /// Promote block arithmetic to double-double / EFT (targets `Roundoff`).
    PromoteDdEft,
    /// Step up the fidelity ladder to the next rung (targets `ModelForm`).
    RaiseRung,
    /// Subdivide Krawczyk / Interval-Newton parameter boxes (targets `Parameters`).
    BisectKrawczyk,
    /// Halt refinement and issue an `IrreducibleUnknownCertificate`.
    EmitIrreducibleCertificate,
}

impl RefinementAction {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::HalveDt => "halve_dt",
            Self::TightenNewton => "tighten_newton",
            Self::PromoteDdEft => "promote_dd_eft",
            Self::RaiseRung => "raise_rung",
            Self::BisectKrawczyk => "bisect_krawczyk",
            Self::EmitIrreducibleCertificate => "emit_irreducible_certificate",
        }
    }

    pub(crate) const fn target_term(self) -> Option<Uk> {
        match self {
            Self::HalveDt => Some(Uk::Discretization),
            Self::TightenNewton => Some(Uk::SolverAlgebraic),
            Self::PromoteDdEft => Some(Uk::Roundoff),
            Self::RaiseRung => Some(Uk::ModelForm),
            Self::BisectKrawczyk => Some(Uk::Parameters),
            Self::EmitIrreducibleCertificate => None,
        }
    }
}

/// Tri-state verdict tracked inside `budget_refine()`, directly convertible
/// from `fs_evidence::uncertainty::ComplianceVerdict`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum RefinementVerdict {
    Compliant {
        margin: f64,
    },
    NonCompliant {
        shortfall: f64,
    },
    Indeterminate {
        flipping_unknowns: Vec<Uk>,
        deficit: f64,
    },
}

impl RefinementVerdict {
    pub(crate) fn from_compliance(verdict: &ComplianceVerdict, deficit: f64) -> Self {
        match verdict {
            ComplianceVerdict::Compliant { margin, .. } => Self::Compliant { margin: *margin },
            ComplianceVerdict::NonCompliant { shortfall, .. } => Self::NonCompliant {
                shortfall: *shortfall,
            },
            ComplianceVerdict::Indeterminate {
                flipping_unknowns, ..
            } => Self::Indeterminate {
                flipping_unknowns: flipping_unknowns.iter().map(|f| f.kind()).collect(),
                deficit: deficit.max(0.0),
            },
        }
    }

    pub(crate) fn is_indeterminate(&self) -> bool {
        matches!(self, Self::Indeterminate { .. })
    }
}

/// Decision-theoretic loss weights balancing compute wall cost against
/// leaving a requirement `Indeterminate` (Artifact G4).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RefinementLossMatrix {
    /// Loss incurred if the verdict remains `Indeterminate`.
    pub(crate) indeterminate_loss: f64,
    /// Loss incurred per second of additional refinement compute.
    pub(crate) compute_cost_per_s: f64,
    /// Administrative cost of halting with an irreducible certificate
    /// (strictly below `indeterminate_loss` so halting dominates futile work).
    pub(crate) certificate_cost: f64,
}

impl Default for RefinementLossMatrix {
    fn default() -> Self {
        Self {
            indeterminate_loss: 100.0,
            compute_cost_per_s: 2.0,
            certificate_cost: 95.0,
        }
    }
}

/// Estimated cost and fractional uncertainty reduction for one candidate action.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ActionCostModel {
    pub(crate) action: RefinementAction,
    /// Expected fraction of the targeted term's width eliminated (`0.0..=1.0`).
    pub(crate) expected_reduction_fraction: f64,
    /// Estimated wall-clock seconds for one refinement step.
    pub(crate) estimated_wall_s: f64,
    /// Whether this refinement lever is structurally available for the assembly.
    pub(crate) available: bool,
}

/// Snapshot of an evaluated requirement's 8-term budget entering one step of
/// `budget_refine()`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct BudgetRefinementState {
    /// Signed nominal margin `limit - nominal` (AtMost) or `nominal - limit` (AtLeast).
    pub(crate) nominal_margin: f64,
    /// Per-term measured upper half-width (`None` denotes `NO-DATA`, `Some(0.0)`
    /// denotes negligible/zero). Ordered identically to `Uk::ALL`.
    pub(crate) term_widths: [Option<f64>; 8],
    /// Current compliance verdict (`Compliant`, `NonCompliant`, or `Indeterminate`).
    pub(crate) verdict: RefinementVerdict,
    /// Authority level of the current enclosure.
    pub(crate) authority: EnclosureAuthority,
}

impl BudgetRefinementState {
    /// Derive a consistent `RefinementVerdict` directly from `nominal_margin`
    /// and `term_widths`.
    pub(crate) fn from_terms(
        nominal_margin: f64,
        term_widths: [Option<f64>; 8],
        authority: EnclosureAuthority,
    ) -> Self {
        let mut unmeasured = Vec::new();
        let mut total_width = 0.0f64;
        for (idx, w) in term_widths.iter().enumerate() {
            match *w {
                Some(v) if v.is_finite() && v >= 0.0 => total_width += v,
                _ => unmeasured.push(Uk::ALL[idx]),
            }
        }
        let verdict = if !unmeasured.is_empty() || !nominal_margin.is_finite() {
            RefinementVerdict::Indeterminate {
                flipping_unknowns: unmeasured,
                deficit: (total_width - nominal_margin.abs()).max(0.0),
            }
        } else if nominal_margin > total_width {
            RefinementVerdict::Compliant {
                margin: nominal_margin - total_width,
            }
        } else if -nominal_margin > total_width {
            RefinementVerdict::NonCompliant {
                shortfall: -nominal_margin - total_width,
            }
        } else {
            RefinementVerdict::Indeterminate {
                flipping_unknowns: Vec::new(),
                deficit: (total_width - nominal_margin.abs()).max(0.0),
            }
        };
        Self {
            nominal_margin,
            term_widths,
            verdict,
            authority,
        }
    }

    pub(crate) fn total_measured_width(&self) -> f64 {
        self.term_widths
            .iter()
            .flatten()
            .filter(|v| v.is_finite() && **v >= 0.0)
            .sum()
    }

    pub(crate) fn unmeasured_terms(&self) -> Vec<Uk> {
        Uk::ALL
            .into_iter()
            .enumerate()
            .filter_map(|(i, k)| self.term_widths[i].is_none().then_some(k))
            .collect()
    }
}

/// Witness proving that no available numerical refinement action can flip an
/// `Indeterminate` verdict because irreducible physical or unstated unknowns
/// already exceed the nominal margin.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct IrreducibleUnknownCertificate {
    /// Physical/unstated terms that block determinate certification.
    pub(crate) blocking_terms: Vec<Uk>,
    /// Sum of irreducible physical term widths (when all terms are measured).
    pub(crate) irreducible_width: f64,
    /// `|nominal_margin|` that the irreducible uncertainty already spans.
    pub(crate) abs_nominal_margin: f64,
    /// Human-readable diagnostic explanation.
    pub(crate) reason: String,
}

/// One executed step in [`BudgetRefinementTrace`].
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct BudgetRefinementStep {
    pub(crate) iteration: usize,
    pub(crate) action: RefinementAction,
    pub(crate) expected_loss: f64,
    pub(crate) deficit_before: f64,
    pub(crate) deficit_after: f64,
    pub(crate) wall_s: f64,
}

/// Complete audit trace of a bounded `budget_refine()` loop.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct BudgetRefinementTrace {
    pub(crate) steps: Vec<BudgetRefinementStep>,
    pub(crate) final_state: BudgetRefinementState,
    pub(crate) irreducible_certificate: Option<IrreducibleUnknownCertificate>,
    pub(crate) total_wall_s: f64,
    pub(crate) budget_exhausted_fallback: bool,
}

/// Bounded configuration for `budget_refine()` enforcing medium-timescale
/// separation from sub-30ns SOS barriers and commit-level e-processes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct BudgetRefineConfig {
    pub(crate) max_iterations: usize,
    pub(crate) wall_budget_s: f64,
    pub(crate) loss_matrix: RefinementLossMatrix,
}

impl Default for BudgetRefineConfig {
    fn default() -> Self {
        Self {
            max_iterations: 8,
            wall_budget_s: 30.0,
            loss_matrix: RefinementLossMatrix::default(),
        }
    }
}

fn is_physical_unimprovable_term(k: Uk, can_raise_rung: bool, can_bisect_krawczyk: bool) -> bool {
    match k {
        Uk::Geometry | Uk::BoundaryConditions | Uk::Measurement => true,
        Uk::Parameters => !can_bisect_krawczyk,
        Uk::ModelForm => !can_raise_rung,
        Uk::Roundoff | Uk::SolverAlgebraic | Uk::Discretization => false,
        _ => true,
    }
}

/// Select `a* = argmin_a E[L(a, s)]` over available refinement actions given
/// the current 8-term `BudgetRefinementState` and action cost models.
pub(crate) fn select_min_expected_loss_action(
    state: &BudgetRefinementState,
    costs: &[ActionCostModel],
    loss: RefinementLossMatrix,
) -> (RefinementAction, f64, Option<IrreducibleUnknownCertificate>) {
    let can_raise_rung = costs
        .iter()
        .any(|c| c.action == RefinementAction::RaiseRung && c.available);
    let can_bisect_krawczyk = costs
        .iter()
        .any(|c| c.action == RefinementAction::BisectKrawczyk && c.available);

    let abs_margin = state.nominal_margin.abs();
    let unmeasured = state.unmeasured_terms();

    let blocking_unmeasured: Vec<Uk> = unmeasured
        .iter()
        .copied()
        .filter(|&k| is_physical_unimprovable_term(k, can_raise_rung, can_bisect_krawczyk))
        .collect();
    if !blocking_unmeasured.is_empty() {
        let cert = IrreducibleUnknownCertificate {
            blocking_terms: blocking_unmeasured.clone(),
            irreducible_width: f64::INFINITY,
            abs_nominal_margin: abs_margin,
            reason: format!(
                "unstated physical uncertainty terms ({}) cannot be eliminated by numerical refinement",
                blocking_unmeasured
                    .iter()
                    .map(|k| k.name())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        };
        return (
            RefinementAction::EmitIrreducibleCertificate,
            loss.certificate_cost,
            Some(cert),
        );
    }

    let mut irreducible_width = 0.0f64;
    let mut irreducible_terms = Vec::new();
    for (idx, &k) in Uk::ALL.iter().enumerate() {
        if is_physical_unimprovable_term(k, can_raise_rung, can_bisect_krawczyk)
            && let Some(w) = state.term_widths[idx]
            && w > 0.0
        {
            irreducible_width += w;
            irreducible_terms.push(k);
        }
    }
    if unmeasured.is_empty() && irreducible_width >= abs_margin {
        let cert = IrreducibleUnknownCertificate {
            blocking_terms: irreducible_terms,
            irreducible_width,
            abs_nominal_margin: abs_margin,
            reason: format!(
                "irreducible physical uncertainty width ({irreducible_width:.4e}) >= |nominal_margin| ({abs_margin:.4e}); numerical refinement cannot flip verdict"
            ),
        };
        return (
            RefinementAction::EmitIrreducibleCertificate,
            loss.certificate_cost,
            Some(cert),
        );
    }

    let total_width = state.total_measured_width();
    let deficit = (total_width - abs_margin).max(1.0e-15);
    let mut best_action = RefinementAction::EmitIrreducibleCertificate;
    let mut best_loss = loss.certificate_cost;

    for model in costs {
        if !model.available
            || model.action == RefinementAction::EmitIrreducibleCertificate
            || !(model.estimated_wall_s.is_finite() && model.estimated_wall_s >= 0.0)
            || !(model.expected_reduction_fraction.is_finite()
                && model.expected_reduction_fraction > 0.0)
        {
            continue;
        }
        let Some(target) = model.action.target_term() else {
            continue;
        };
        let idx = Uk::ALL.iter().position(|&k| k == target).unwrap();
        let p_resolve = match state.term_widths[idx] {
            None => 1.0 / (unmeasured.len().max(1) as f64),
            Some(w) if w > 0.0 => {
                let expected_gain = w * model.expected_reduction_fraction.clamp(0.0, 1.0);
                (expected_gain / deficit).clamp(0.0, 1.0)
            }
            Some(_) => 0.0,
        };
        if p_resolve <= 0.0 {
            continue;
        }
        let expected_loss = loss.compute_cost_per_s * model.estimated_wall_s
            + (1.0 - p_resolve) * loss.indeterminate_loss;
        if expected_loss < best_loss {
            best_loss = expected_loss;
            best_action = model.action;
        }
    }

    let cert = if best_action == RefinementAction::EmitIrreducibleCertificate {
        Some(IrreducibleUnknownCertificate {
            blocking_terms: Uk::ALL
                .into_iter()
                .enumerate()
                .filter_map(|(i, k)| state.term_widths[i].is_some_and(|w| w > 0.0).then_some(k))
                .collect(),
            irreducible_width: total_width,
            abs_nominal_margin: abs_margin,
            reason: "no refinement action offers expected loss below halting threshold".into(),
        })
    } else {
        None
    };

    (best_action, best_loss, cert)
}

/// Run the bounded Expected-Loss `FlippingUnknown` adaptive budget refinement
/// loop (`budget_refine()`).
pub(crate) fn budget_refine<F>(
    initial: BudgetRefinementState,
    costs: &[ActionCostModel],
    config: BudgetRefineConfig,
    mut apply_action: F,
) -> BudgetRefinementTrace
where
    F: FnMut(RefinementAction, &BudgetRefinementState) -> (BudgetRefinementState, f64),
{
    let mut state = initial;
    let mut steps = Vec::new();
    let mut total_wall_s = 0.0f64;

    if !state.verdict.is_indeterminate() {
        return BudgetRefinementTrace {
            steps,
            final_state: state,
            irreducible_certificate: None,
            total_wall_s,
            budget_exhausted_fallback: false,
        };
    }

    for iter in 0..config.max_iterations {
        if total_wall_s >= config.wall_budget_s {
            state.authority = EnclosureAuthority::Estimate;
            return BudgetRefinementTrace {
                steps,
                final_state: state,
                irreducible_certificate: None,
                total_wall_s,
                budget_exhausted_fallback: true,
            };
        }

        let (action, expected_loss, cert) =
            select_min_expected_loss_action(&state, costs, config.loss_matrix);
        if action == RefinementAction::EmitIrreducibleCertificate {
            return BudgetRefinementTrace {
                steps,
                final_state: state,
                irreducible_certificate: cert,
                total_wall_s,
                budget_exhausted_fallback: false,
            };
        }

        let deficit_before = (state.total_measured_width() - state.nominal_margin.abs()).max(0.0);
        let (next_state, wall_s) = apply_action(action, &state);
        let step_wall = wall_s.max(0.0);
        total_wall_s += step_wall;
        let deficit_after =
            (next_state.total_measured_width() - next_state.nominal_margin.abs()).max(0.0);
        steps.push(BudgetRefinementStep {
            iteration: iter + 1,
            action,
            expected_loss,
            deficit_before,
            deficit_after,
            wall_s: step_wall,
        });
        state = next_state;

        if !state.verdict.is_indeterminate() {
            return BudgetRefinementTrace {
                steps,
                final_state: state,
                irreducible_certificate: None,
                total_wall_s,
                budget_exhausted_fallback: false,
            };
        }
    }

    state.authority = EnclosureAuthority::Estimate;
    BudgetRefinementTrace {
        steps,
        final_state: state,
        irreducible_certificate: None,
        total_wall_s,
        budget_exhausted_fallback: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_relative_metric_is_unit_invariant_and_never_hides_invalid_coordinates() {
        let measure = |values: [f64; 3]| {
            let mut norm = RelativeNorm::new(0.01);
            norm.include(values[0], values[1], values[2]);
            norm.value()
        };
        assert_eq!(measure([0.0; 3]), 0.0);
        assert!((measure([0.0, 9.9, 10.0]) - 1.0).abs() < 1.0e-12);
        assert!((measure([0.0, 9900.0, 10000.0]) - 1.0).abs() < 1.0e-12);
        assert_eq!(measure([0.0, f64::MAX, -f64::MAX]), 200.0);
        assert!(RelativeNorm::new(0.01).value().is_nan());
        let mut norm = RelativeNorm::new(0.01);
        norm.include(f64::NAN, 0.0, 0.0);
        norm.include(1.0, 1.0, 1.0);
        assert!(norm.value().is_nan());
    }

    #[test]
    fn comparison_refines_the_actual_grid_including_already_short_intervals() {
        assert_eq!(
            bisected_grid(&[0.0, 0.125, 0.375, 0.40625]).unwrap(),
            [0.0625, 0.125, 0.25, 0.375, 0.390625, 0.40625],
        );
        assert!(bisected_grid(&[1.0, 1.0_f64.next_up()]).is_err());
        assert!(bisected_grid(&[0.0, f64::NAN]).is_err());
        assert!(bisected_grid(&[0.0, 0.0]).is_err());
    }

    fn standard_costs() -> Vec<ActionCostModel> {
        vec![
            ActionCostModel {
                action: RefinementAction::HalveDt,
                expected_reduction_fraction: 0.75,
                estimated_wall_s: 0.8,
                available: true,
            },
            ActionCostModel {
                action: RefinementAction::TightenNewton,
                expected_reduction_fraction: 0.9,
                estimated_wall_s: 0.5,
                available: true,
            },
            ActionCostModel {
                action: RefinementAction::PromoteDdEft,
                expected_reduction_fraction: 0.99,
                estimated_wall_s: 1.2,
                available: true,
            },
            ActionCostModel {
                action: RefinementAction::RaiseRung,
                expected_reduction_fraction: 0.8,
                estimated_wall_s: 3.0,
                available: false,
            },
            ActionCostModel {
                action: RefinementAction::BisectKrawczyk,
                expected_reduction_fraction: 0.5,
                estimated_wall_s: 0.4,
                available: false,
            },
        ]
    }

    #[test]
    fn expected_loss_budget_refine_prioritizes_dominant_solver_error_over_blind_halving() {
        let initial = BudgetRefinementState::from_terms(
            1.0,
            [
                Some(0.01),
                Some(1.60),
                Some(0.20),
                Some(0.05),
                Some(0.05),
                Some(0.05),
                Some(0.02),
                Some(0.02),
            ],
            EnclosureAuthority::Enclosure,
        );
        assert!(initial.verdict.is_indeterminate());

        let trace = budget_refine(
            initial,
            &standard_costs(),
            BudgetRefineConfig::default(),
            |action, st| {
                let mut w = st.term_widths;
                match action {
                    RefinementAction::TightenNewton => {
                        w[1] = w[1].map(|v| v * 0.1);
                    }
                    RefinementAction::HalveDt => {
                        w[2] = w[2].map(|v| v * 0.25);
                    }
                    _ => {}
                }
                (
                    BudgetRefinementState::from_terms(
                        st.nominal_margin,
                        w,
                        EnclosureAuthority::Enclosure,
                    ),
                    0.5,
                )
            },
        );

        assert_eq!(trace.steps.len(), 1, "trace: {trace:?}");
        assert_eq!(trace.steps[0].action, RefinementAction::TightenNewton);
        assert!(
            matches!(trace.final_state.verdict, RefinementVerdict::Compliant { margin } if margin > 0.4),
            "expected Compliant, got {:?}",
            trace.final_state.verdict
        );
        assert!(!trace.budget_exhausted_fallback);
        assert!(trace.irreducible_certificate.is_none());
    }

    #[test]
    fn budget_refine_emits_irreducible_certificate_without_wasting_numerical_steps() {
        let initial = BudgetRefinementState::from_terms(
            1.0,
            [
                Some(0.01),
                Some(0.05),
                Some(0.40),
                Some(0.80),
                Some(0.70),
                Some(0.05),
                Some(0.0),
                Some(0.0),
            ],
            EnclosureAuthority::Enclosure,
        );
        let mut called = 0usize;
        let trace = budget_refine(
            initial,
            &standard_costs(),
            BudgetRefineConfig::default(),
            |_, st| {
                called += 1;
                (st.clone(), 1.0)
            },
        );
        assert_eq!(
            called, 0,
            "must not waste compute on futile numerical refinement"
        );
        assert!(trace.steps.is_empty());
        let cert = trace
            .irreducible_certificate
            .expect("must emit IrreducibleUnknownCertificate");
        assert!(cert.irreducible_width >= 1.5);
        assert!(cert.blocking_terms.contains(&Uk::Geometry));
        assert!(cert.blocking_terms.contains(&Uk::Parameters));
    }

    #[test]
    fn budget_refine_handles_noncompliant_certification_and_wall_budget_fallback() {
        let violating = BudgetRefinementState::from_terms(
            -1.0,
            [
                Some(0.01),
                Some(0.02),
                Some(1.40),
                Some(0.05),
                Some(0.05),
                Some(0.02),
                Some(0.0),
                Some(0.0),
            ],
            EnclosureAuthority::Enclosure,
        );
        let trace_nc = budget_refine(
            violating,
            &standard_costs(),
            BudgetRefineConfig::default(),
            |action, st| {
                let mut w = st.term_widths;
                if action == RefinementAction::HalveDt {
                    w[2] = w[2].map(|v| v * 0.25);
                }
                (
                    BudgetRefinementState::from_terms(
                        st.nominal_margin,
                        w,
                        EnclosureAuthority::Enclosure,
                    ),
                    0.8,
                )
            },
        );
        assert_eq!(trace_nc.steps[0].action, RefinementAction::HalveDt);
        assert!(matches!(
            trace_nc.final_state.verdict,
            RefinementVerdict::NonCompliant { shortfall } if shortfall > 0.4
        ));

        let stub = BudgetRefinementState::from_terms(
            1.0,
            [
                Some(0.01),
                Some(0.02),
                Some(5.0),
                Some(0.05),
                Some(0.05),
                Some(0.02),
                Some(0.0),
                Some(0.0),
            ],
            EnclosureAuthority::Enclosure,
        );
        let trace_fb = budget_refine(
            stub,
            &standard_costs(),
            BudgetRefineConfig {
                max_iterations: 2,
                wall_budget_s: 10.0,
                loss_matrix: RefinementLossMatrix::default(),
            },
            |_, st| (st.clone(), 0.5),
        );
        assert!(trace_fb.budget_exhausted_fallback);
        assert_eq!(trace_fb.final_state.authority, EnclosureAuthority::Estimate);
        assert_eq!(trace_fb.steps.len(), 2);
    }
}
