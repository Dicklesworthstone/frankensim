//! Assembly binding for the kernel's transactional step-doubling driver.
//!
//! The authored relative tolerance is dimensionless. Every admitted dynamic
//! coordinate participates independently, so converting its units does not
//! change the norm. Unknown owner state refuses instead of disappearing from
//! the error estimate. This is a local estimate, not a trajectory certificate.

use fs_exec::Cx;
use fs_gas::component::ClosedGasParcel;
use fs_scenario::assembly::draft::{ProbeDecl, ProbeKind, StepPolicy, TimePlan};
use fs_system::elements::{ControllerState, GasContents, Motion, SignalClock, SourceAccount};
use fs_system::{AdaptiveConfig, AdaptiveReport, Checkpoint, LoweredSystem, NodeId, System};

use super::{MAX_TRANSIENT_STEPS, SolveRefusal, staged_refusal};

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
                    staged_refusal(
                        "cli-assembly-adaptive-step",
                        "run",
                        format!("adaptive kernel step failed: {error}"),
                        "check the state scales, declared method order, and minimum step",
                    )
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
}
