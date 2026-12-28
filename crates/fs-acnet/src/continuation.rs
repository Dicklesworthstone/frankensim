//! Continuation of the nonlinear steady state along a load family, and nose
//! detection (B-W1-ACNET-04B). Plan §6.3.1: existence is decided by
//! continuation, not by non-convergence.
//!
//! **The family.** Every ZIP load's law is scaled by the load factor `l`
//! (its `s_ref_va` times `l`, with its shares, `v_ref_v` and `v_min_v`
//! unchanged), from `l = 0`, the stated network without its ZIP loads (no
//! load), to `l = 1`, the stated network. Every other element is held as
//! stated, current sources included: a fixed phasor can inject as well as
//! draw, so none is scaled, and [`LoadFamily`] names what moved and what
//! was held.
//!
//! **The trace.** With the unknown group voltages `x` and the iteration
//! matrix of [`crate::solve_nonlinear`] (each ZIP load stamped as `y_ref`),
//! the family's members are the zeros of
//!
//! ```text
//! F(x, l) = Y x - rhs - b(x, l),   b: y_ref V - l I(V) per load,
//! ```
//!
//! in real form. The trace is pseudo-arclength continuation in the
//! dimensionless variables `(x / v_scale, l)`, where `v_scale` is the
//! largest node-group voltage magnitude at no load (1 V when every one is
//! 0). Each step predicts along the unit tangent and corrects by Newton on
//! the bordered system `[J_x v_scale, dF/dl; r t^T]`, with the analytic
//! Jacobian of the load's own law and `dF/dl = sum sign I(V)`. `r` is the
//! largest absolute entry of `J_x v_scale` at no load, so the arclength row
//! scales as the network's rows do under per-unit scaling (O3), and the
//! pivot order does not change. A corrector
//! accepts an iterate where the update (volts) and the power mismatch
//! (volt-amperes) meet the [`NonlinearControls`] tolerances, as Newton does.
//! A corrector that fails halves the step; growth doubles it, up to
//! `max_step`. The tangent is the bordered system's solution with the
//! previous tangent as its last row, so its orientation carries over.
//!
//! **Outcomes.**
//! - The no-load member is solved first, by Newton with the load factor
//!   held at 0 (a linear solve).
//! - While the tangent's load-factor component stays positive, the trace is
//!   on the upper-voltage branch of the family. When an accepted step
//!   passes `l = 1`, Newton with the load factor held at 1 lands on the
//!   stated network between the two points, and the result is
//!   `equilibrium_found` with [`BranchId::UpperVoltageContinuation`].
//! - When the tangent's load-factor component turns nonpositive, a fold
//!   lies between the last two points. The nose is bracketed by bisection
//!   along the step and located when the vertex of the parabola through
//!   the bracket's three equally spaced points exceeds their largest load
//!   factor by at most `nose_load_factor_tol` (relative). The reported nose
//!   is that computed point: [`FoldIndicated`], an `Ok` outcome that claims
//!   neither a dynamic collapse nor that no other admissible state serves
//!   the load.
//! - A trace that fails without a fold is the refusal
//!   [`AcNetError::NonConvergence`] with stage
//!   [`NonlinearStage::Continuation`]: `StepBelowMinimum` when the step
//!   falls below `min_step` (or the bracket cannot reach the tolerance),
//!   `IterationCap` when `max_steps` steps were tried.
//!
//! Every accepted point below the stated level, the landed point and the
//! nose are checked against each ZIP load's `v_min_v`. The first that puts
//! a load with a constant-current or constant-power share below it is the
//! refusal [`AcNetError::ConstantPowerBelowMinimumVoltage`]: the family
//! left the declared law's domain.
//!
//! Limits, stated: two folds within one step are not resolved (`max_step`
//! bounds the step); a requested level within the nose tolerance of the
//! nose may be reported as a fold; a node group that only ZIP loads
//! connect has no no-load state and is refused.

use fs_exec::Cx;
use fs_la::factor::lu;
use fs_math::c64::C64;

use crate::nonlinear::{
    BranchId, DynamicStability, Load, MODEL, NONLINEAR_PREDICATES, NonConvergenceCause,
    NonlinearControls, NonlinearReport, NonlinearStage, Settled, below_floor, check_controls,
    dense_jacobian, ends, injection_by, jacobian_scaled, load_voltage, loads, max_abs,
    newton_step_scaled, power_mismatch, settled,
};
use crate::solve::{FactoredNetwork, ModelLabels, factor_nonlinear};
use crate::{
    AcNetError, ElementKind, GaugeIsland, IslandLink, NetworkReport, NetworkSpec, assemble,
};

/// Largest `max_steps` a request may set.
pub const MAX_CONTINUATION_STEPS: usize = 10_000;
/// Bisections of a nose bracket before the trace stops.
const MAX_BISECTIONS: usize = 60;

const ESTIMATOR: &str = "fs-acnet/pseudo-arclength-continuation-real-dense-lu-v1";
/// The predicates of a reached steady state.
const REACHED_PREDICATES: [&str; 8] = [
    NONLINEAR_PREDICATES[0],
    NONLINEAR_PREDICATES[1],
    NONLINEAR_PREDICATES[2],
    NONLINEAR_PREDICATES[3],
    NONLINEAR_PREDICATES[4],
    NONLINEAR_PREDICATES[5],
    NONLINEAR_PREDICATES[6],
    "continuation.load_factor_rising_from_no_load",
];
/// The predicates of the family member at a nose.
const NOSE_PREDICATES: [&str; 8] = [
    NONLINEAR_PREDICATES[0],
    NONLINEAR_PREDICATES[1],
    NONLINEAR_PREDICATES[2],
    NONLINEAR_PREDICATES[3],
    NONLINEAR_PREDICATES[4],
    NONLINEAR_PREDICATES[5],
    NONLINEAR_PREDICATES[6],
    "continuation.family_member_at_nose_load_factor",
];
const REACHED_LABELS: ModelLabels = ModelLabels {
    model: MODEL,
    estimator: ESTIMATOR,
    predicates: &REACHED_PREDICATES,
};
const NOSE_LABELS: ModelLabels = ModelLabels {
    model: MODEL,
    estimator: ESTIMATOR,
    predicates: &NOSE_PREDICATES,
};

/// Controls of the trace. Every field is required; there are no defaults.
/// Steps are arclengths in `(x / v_scale, l)` (module docs).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContinuationControls {
    /// The first step; finite, positive, within `min_step..=max_step`.
    pub initial_step: f64,
    /// The smallest step tried before the trace stops; finite and positive.
    pub min_step: f64,
    /// The largest step; finite and positive.
    pub max_step: f64,
    /// Steps tried, accepted and rejected, `1..=MAX_CONTINUATION_STEPS`.
    pub max_steps: usize,
    /// Relative tolerance of the nose load factor; finite, in `(0, 1)`.
    pub nose_load_factor_tol: f64,
}

/// What the family scales and what it holds, by element id (sorted).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadFamily {
    /// ZIP loads whose `s_ref_va` is scaled by the load factor.
    pub scaled_zip_loads: Vec<String>,
    /// Current sources held at their stated phasor: a fixed phasor can
    /// inject as well as draw, so none is scaled.
    pub held_current_sources: Vec<String>,
}

impl LoadFamily {
    /// The family's label, naming only what moved and what was held:
    /// `loads_scaled_from_no_load{zip}` (`{}` without ZIP loads), followed
    /// by `;held{current_source}` when the network has a current source.
    #[must_use]
    pub fn label(&self) -> String {
        let scaled = if self.scaled_zip_loads.is_empty() {
            ""
        } else {
            "zip"
        };
        let mut label = format!("loads_scaled_from_no_load{{{scaled}}}");
        if !self.held_current_sources.is_empty() {
            label.push_str(";held{current_source}");
        }
        label
    }
}

/// The work of one trace.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TraceStats {
    /// Arclength steps accepted.
    pub accepted_steps: usize,
    /// Steps rejected (a corrector failure, or a landing that failed).
    pub rejected_steps: usize,
    /// Corrector iterations (each one Jacobian factorization) over every
    /// corrector run: the no-load solve, the steps, the bisections and the
    /// landing.
    pub corrector_iterations: usize,
    /// Bisections of the nose bracket.
    pub bisections: usize,
    /// The arclength metric's voltage scale, in volts (module docs).
    pub v_scale_v: f64,
}

/// The stated network reached by the trace.
#[derive(Debug, Clone, PartialEq)]
pub struct ContinuationReport {
    /// Its steady state at load factor 1: stage
    /// [`NonlinearStage::Continuation`], `newton_iterations` the landing's
    /// corrector iterations, no fixed-point iterations, and the labels
    /// `equilibrium_found`, [`BranchId::UpperVoltageContinuation`] and
    /// [`DynamicStability::NotAssessed`].
    pub steady_state: NonlinearReport,
    /// The traced family.
    pub family: LoadFamily,
    /// The trace's work.
    pub trace: TraceStats,
}

/// `fold_indicated`: the trace found the nose of the family before the
/// stated level. It claims neither a dynamic collapse nor that no other
/// admissible operating state serves the load (plan §6.3.1, R06), and the
/// stated network has no steady state reported.
#[derive(Debug, Clone, PartialEq)]
pub struct FoldIndicated {
    /// The load factor of the reported nose point, below 1.
    pub nose_load_factor: f64,
    /// `|V|` of `critical_node` there, in volts.
    pub nose_voltage_v: f64,
    /// The unknown node group with the largest component of the tangent's
    /// voltage part at the nose (the null vector of the Jacobian there).
    pub critical_node: String,
    /// The family member's network at the nose: every node's phasor, with
    /// each ZIP load drawing `nose_load_factor` times its law. It is not
    /// the stated network.
    pub network: NetworkReport,
    /// The corrector's update at the nose point, in volts.
    pub achieved_voltage_update_v: f64,
    /// `max |V| |KCL residual|` at the nose point, in volt-amperes.
    pub achieved_power_mismatch_va: f64,
    /// [`DynamicStability::NotAssessed`]: a static study.
    pub dynamic_stability: DynamicStability,
    /// The traced family.
    pub family: LoadFamily,
    /// The trace's work.
    pub trace: TraceStats,
}

/// What a trace found.
#[derive(Debug, Clone, PartialEq)]
pub enum ContinuationOutcome {
    /// The stated network, on the upper-voltage branch of the family.
    Reached(ContinuationReport),
    /// A fold of the family before the stated level.
    Fold(FoldIndicated),
}

/// Trace the load family of `spec` from no load to the stated level and
/// report the steady state reached, or the fold found first (module docs).
/// The corrector uses `controls`' tolerances and `newton_max_iterations`;
/// its fixed-point fields are checked and otherwise unused.
///
/// # Errors
/// - [`AcNetError::BadNonlinearControls`] for invalid `controls` or
///   `continuation` (each continuation reason names the field);
/// - any [`AcNetError`] of the assembly and factorization of
///   [`crate::solve_nonlinear`];
/// - [`AcNetError::Unsupported`] when a node group that only ZIP loads
///   connect has no no-load state, or for a current-limited source (the
///   family scales ZIP loads alone);
/// - [`AcNetError::ConstantPowerBelowMinimumVoltage`] at the first checked
///   point (module docs) that puts a load below its `v_min_v`;
/// - [`AcNetError::NonConvergence`] with stage
///   [`NonlinearStage::Continuation`] for a trace that fails without a fold
///   (`newton_iterations` counts every corrector iteration);
/// - [`AcNetError::Cancelled`], polled at every step, every corrector
///   iteration and every bisection.
pub fn trace_load_family(
    spec: &NetworkSpec,
    controls: &NonlinearControls,
    continuation: &ContinuationControls,
    cx: &Cx<'_>,
) -> Result<ContinuationOutcome, AcNetError> {
    check_controls(controls)?;
    check_continuation(continuation)?;
    if let Some(e) = spec
        .elements
        .iter()
        .find(|e| matches!(e.kind, ElementKind::CurrentLimitedSource { .. }))
    {
        return Err(AcNetError::Unsupported {
            element: Some(e.id.clone()),
            what: "a current-limited source in a traced load family (the family scales ZIP loads alone)",
        });
    }
    let net = factor_nonlinear(spec, cx)?;
    dense_jacobian(&net)?;
    let loads = loads(spec, &net)?;
    no_load_structure(spec)?;
    let mut trace = Trace {
        k: Ctx {
            net: &net,
            loads: &loads,
            controls,
            v_scale: 1.0,
            row_scale: 1.0,
        },
        stats: TraceStats {
            accepted_steps: 0,
            rejected_steps: 0,
            corrector_iterations: 0,
            bisections: 0,
            v_scale_v: 1.0,
        },
        last: Last {
            cause: NonConvergenceCause::SingularJacobian,
            worst: None,
            mismatch: 0.0,
        },
        family: family(spec),
    };
    let here = trace.no_load(cx)?;
    trace.run(here, continuation, cx)
}

fn check_continuation(c: &ContinuationControls) -> Result<(), AcNetError> {
    let bad = |reason| Err(AcNetError::BadNonlinearControls { reason });
    let positive = |v: f64| v.is_finite() && v > 0.0;
    if !(positive(c.initial_step) && positive(c.min_step) && positive(c.max_step)) {
        return bad("continuation initial_step, min_step and max_step must be finite and positive");
    }
    if !(c.min_step <= c.initial_step && c.initial_step <= c.max_step) {
        return bad("continuation steps must satisfy min_step <= initial_step <= max_step");
    }
    if !(1..=MAX_CONTINUATION_STEPS).contains(&c.max_steps) {
        return bad("continuation max_steps must be in 1..=MAX_CONTINUATION_STEPS");
    }
    if !(c.nose_load_factor_tol.is_finite()
        && c.nose_load_factor_tol > 0.0
        && c.nose_load_factor_tol < 1.0)
    {
        return bad("continuation nose_load_factor_tol must be finite and in (0, 1)");
    }
    Ok(())
}

/// Refuse a network whose no-load member (without its ZIP loads) leaves a
/// node unconnected, or leaves an isolated island that a ZIP load joins to
/// a node outside it: the ZIP load carries no current at load factor 0, so
/// that island's voltage there is not the one the loaded network fixes,
/// and its state at load factor 0 does not exist. An island isolated with
/// or without the ZIP loads is gauge-fixed at every load factor alike.
fn no_load_structure(spec: &NetworkSpec) -> Result<(), AcNetError> {
    let mut no_load = spec.clone();
    no_load
        .elements
        .retain(|e| !matches!(e.kind, ElementKind::ZipLoad { .. }));
    let refusal = Err(AcNetError::Unsupported {
        element: None,
        what: "continuation from no load across a node group that only ZIP loads connect (it has no state at load factor 0)",
    });
    match assemble(&no_load) {
        Err(AcNetError::FloatingNode { .. }) => refusal,
        Ok(asm) => {
            let joined = |island: &GaugeIsland| {
                spec.elements.iter().any(|e| match &e.kind {
                    ElementKind::ZipLoad { a, b, .. } => {
                        island.nodes.contains(a) != island.nodes.contains(b)
                    }
                    _ => false,
                })
            };
            if asm
                .gauge_islands()
                .iter()
                .any(|i| i.link == IslandLink::Isolated && joined(i))
            {
                refusal
            } else {
                Ok(())
            }
        }
        Err(_) => Ok(()),
    }
}

fn family(spec: &NetworkSpec) -> LoadFamily {
    let mut scaled_zip_loads = Vec::new();
    let mut held_current_sources = Vec::new();
    for e in &spec.elements {
        match e.kind {
            ElementKind::ZipLoad { .. } => scaled_zip_loads.push(e.id.clone()),
            ElementKind::CurrentSource { .. } => held_current_sources.push(e.id.clone()),
            _ => {}
        }
    }
    scaled_zip_loads.sort();
    held_current_sources.sort();
    LoadFamily {
        scaled_zip_loads,
        held_current_sources,
    }
}

/// A member of the family: the unknown group voltages and the load factor.
#[derive(Debug, Clone)]
struct Point {
    x: Vec<C64>,
    lambda: f64,
}

/// A point a corrector accepted, with its tangent and acceptance values.
#[derive(Debug, Clone)]
struct Traced {
    point: Point,
    /// The unit tangent in `(x / v_scale, l)`.
    tangent: Vec<f64>,
    update: f64,
    mismatch: f64,
}

/// A point a corrector accepted.
struct Corrected {
    point: Point,
    iterations: usize,
    update: f64,
    mismatch: f64,
}

/// The arclength constraint `t . (y - base) = ds` in `(x / v_scale, l)`.
#[derive(Clone, Copy)]
struct Arc<'a> {
    base: &'a Point,
    tangent: &'a [f64],
    ds: f64,
}

/// The network, its loads, the controls and the metric.
struct Ctx<'c, 's> {
    net: &'c FactoredNetwork,
    loads: &'c [Load<'s>],
    controls: &'c NonlinearControls,
    v_scale: f64,
    /// The arclength row's weight: the largest absolute entry of
    /// `J_x v_scale` at no load (1 when every entry is 0).
    row_scale: f64,
}

/// The last corrector failure: its cause, and the worst unknown and power
/// mismatch at its last evaluated iterate.
struct Last {
    cause: NonConvergenceCause,
    worst: Option<usize>,
    mismatch: f64,
}

struct Trace<'c, 's> {
    k: Ctx<'c, 's>,
    stats: TraceStats,
    last: Last,
    family: LoadFamily,
}

/// Where a nose bracket ended.
enum Located {
    /// The nose, below the stated level.
    Nose(Traced),
    /// A rising point at or past the stated level: land between it and the
    /// bracket's base.
    Passed(Traced),
}

impl Trace<'_, '_> {
    /// The no-load member, with its tangent; sets the metric's scale.
    fn no_load(&mut self, cx: &Cx<'_>) -> Result<Traced, AcNetError> {
        let mut x = self.k.net.assembled().rhs().to_vec();
        self.k.net.solve_in_place(&mut x, cx)?;
        let start = Point { x, lambda: 0.0 };
        let Some(at) = self.correct(start, None, cx)? else {
            return Err(self.refusal(self.last.cause));
        };
        self.check_floor(&at.point)?;
        let vg = self.k.net.group_voltages(&at.point.x);
        let largest = vg.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        self.k.v_scale = if largest > 0.0 { largest } else { 1.0 };
        self.stats.v_scale_v = self.k.v_scale;
        let Some(j) = jacobian_scaled(self.k.net, self.k.loads, &at.point.x, 0.0) else {
            self.last.cause = NonConvergenceCause::SingularJacobian;
            return Err(self.refusal(self.last.cause));
        };
        let entry = j.iter().fold(0.0_f64, |m, v| m.max(v.abs())) * self.k.v_scale;
        self.k.row_scale = if entry > 0.0 && entry.is_finite() {
            entry
        } else {
            1.0
        };
        let mut along = vec![0.0; 2 * at.point.x.len() + 1];
        if let Some(l) = along.last_mut() {
            *l = 1.0;
        }
        let Some(tangent) = self.tangent(&at.point, &along) else {
            self.last.cause = NonConvergenceCause::SingularJacobian;
            return Err(self.refusal(self.last.cause));
        };
        Ok(Traced {
            point: at.point,
            tangent,
            update: at.update,
            mismatch: at.mismatch,
        })
    }

    /// Step from `here` until the stated level or a fold.
    fn run(
        &mut self,
        mut here: Traced,
        c: &ContinuationControls,
        cx: &Cx<'_>,
    ) -> Result<ContinuationOutcome, AcNetError> {
        let mut ds = c.initial_step;
        loop {
            if self.stats.accepted_steps + self.stats.rejected_steps >= c.max_steps {
                return Err(self.refusal(NonConvergenceCause::IterationCap));
            }
            cx.checkpoint().map_err(|_| AcNetError::Cancelled)?;
            let Some(next) = self.step(&here, ds, None, cx)? else {
                self.stats.rejected_steps += 1;
                ds *= 0.5;
                if ds < c.min_step {
                    return Err(self.refusal(NonConvergenceCause::StepBelowMinimum));
                }
                continue;
            };
            if next.tangent[next.tangent.len() - 1] <= 0.0 {
                return match self.locate(&here, next, ds, c, cx)? {
                    Located::Nose(nose) => self.fold(&nose, cx),
                    Located::Passed(rising) => match self.land(&here, &rising, cx)? {
                        Some(done) => self.reached(&done, cx),
                        None => Err(self.refusal(NonConvergenceCause::StepBelowMinimum)),
                    },
                };
            }
            if next.point.lambda >= 1.0 {
                if let Some(done) = self.land(&here, &next, cx)? {
                    return self.reached(&done, cx);
                }
                self.stats.rejected_steps += 1;
                ds *= 0.5;
                if ds < c.min_step {
                    return Err(self.refusal(NonConvergenceCause::StepBelowMinimum));
                }
                continue;
            }
            self.check_floor(&next.point)?;
            self.stats.accepted_steps += 1;
            here = next;
            ds = (2.0 * ds).min(c.max_step);
        }
    }

    /// The point at arclength `ds` from `here` along its tangent, corrected
    /// from `start` (the predictor when `None`), with its tangent oriented
    /// by `here`'s; `None` when the corrector or the tangent fails.
    fn step(
        &mut self,
        here: &Traced,
        ds: f64,
        start: Option<Point>,
        cx: &Cx<'_>,
    ) -> Result<Option<Traced>, AcNetError> {
        let start = start.unwrap_or_else(|| self.predict(here, ds));
        let arc = Arc {
            base: &here.point,
            tangent: &here.tangent,
            ds,
        };
        let Some(at) = self.correct(start, Some(arc), cx)? else {
            return Ok(None);
        };
        let Some(tangent) = self.tangent(&at.point, &here.tangent) else {
            self.last.cause = NonConvergenceCause::SingularJacobian;
            return Ok(None);
        };
        Ok(Some(Traced {
            point: at.point,
            tangent,
            update: at.update,
            mismatch: at.mismatch,
        }))
    }

    fn predict(&self, here: &Traced, ds: f64) -> Point {
        let t = &here.tangent;
        let scale = ds * self.k.v_scale;
        let x = here
            .point
            .x
            .iter()
            .enumerate()
            .map(|(u, &v)| v + C64::new(t[2 * u], t[2 * u + 1]).scale(scale))
            .collect();
        Point {
            x,
            lambda: here.point.lambda + ds * t[t.len() - 1],
        }
    }

    /// Bisect the step from `here` (rising) to `beyond` (past a fold) at
    /// arclength `ds` until the nose meets the tolerance (module docs).
    fn locate(
        &mut self,
        here: &Traced,
        beyond: Traced,
        ds: f64,
        c: &ContinuationControls,
        cx: &Cx<'_>,
    ) -> Result<Located, AcNetError> {
        let mut lo = (0.0, here.clone());
        let mut hi = (ds, beyond);
        for _ in 0..MAX_BISECTIONS {
            cx.checkpoint().map_err(|_| AcNetError::Cancelled)?;
            self.stats.bisections += 1;
            let delta = 0.5 * (lo.0 + hi.0);
            let start = Point {
                x: lo
                    .1
                    .point
                    .x
                    .iter()
                    .zip(&hi.1.point.x)
                    .map(|(&a, &b)| (a + b).scale(0.5))
                    .collect(),
                lambda: 0.5 * (lo.1.point.lambda + hi.1.point.lambda),
            };
            let Some(mid) = self.step(here, delta, Some(start), cx)? else {
                return Err(self.refusal(self.last.cause));
            };
            let rising = mid.tangent[mid.tangent.len() - 1] > 0.0;
            if rising && mid.point.lambda >= 1.0 {
                return Ok(Located::Passed(mid));
            }
            let (a, b, d) = (lo.1.point.lambda, mid.point.lambda, hi.1.point.lambda);
            let curvature = a + d - 2.0 * b;
            if curvature < 0.0 {
                let vertex = b - (d - a) * (d - a) / (8.0 * curvature);
                // The largest of the three, the middle one first on ties.
                let (best, which) = [(a, 0), (d, 2)]
                    .into_iter()
                    .fold((b, 1), |m, (v, i)| if v > m.0 { (v, i) } else { m });
                if vertex - best <= c.nose_load_factor_tol * vertex {
                    if best >= 1.0 {
                        return Err(self.refusal(NonConvergenceCause::StepBelowMinimum));
                    }
                    return Ok(Located::Nose(match which {
                        0 => lo.1,
                        1 => mid,
                        _ => hi.1,
                    }));
                }
            }
            if rising {
                lo = (delta, mid);
            } else {
                hi = (delta, mid);
            }
        }
        Err(self.refusal(NonConvergenceCause::StepBelowMinimum))
    }

    /// Newton with the load factor held at 1, from the point between
    /// `here` (below 1) and `rising` (at or past 1, rising) where the chord
    /// crosses 1; `None` when it fails, or when its tangent (oriented by
    /// `here`'s) does not rise there.
    fn land(
        &mut self,
        here: &Traced,
        rising: &Traced,
        cx: &Cx<'_>,
    ) -> Result<Option<Corrected>, AcNetError> {
        let (a, b) = (here.point.lambda, rising.point.lambda);
        let theta = if b > a { (1.0 - a) / (b - a) } else { 1.0 };
        let x = here
            .point
            .x
            .iter()
            .zip(&rising.point.x)
            .map(|(&p, &q)| p + (q - p).scale(theta))
            .collect();
        let Some(done) = self.correct(Point { x, lambda: 1.0 }, None, cx)? else {
            return Ok(None);
        };
        let rises = self
            .tangent(&done.point, &here.tangent)
            .is_some_and(|t| t[t.len() - 1] > 0.0);
        Ok(rises.then_some(done))
    }

    /// Newton on `F = 0` from `p`: with the load factor held, or on the
    /// bordered system of `arc`. `None` when it fails (the cause is in
    /// `self.last`).
    fn correct(
        &mut self,
        mut p: Point,
        arc: Option<Arc<'_>>,
        cx: &Cx<'_>,
    ) -> Result<Option<Corrected>, AcNetError> {
        let k = &self.k;
        for iterations in 1..=k.controls.newton_max_iterations {
            cx.checkpoint().map_err(|_| AcNetError::Cancelled)?;
            self.stats.corrector_iterations += 1;
            let Ok(f) = residual(k, &p) else {
                self.last.cause = NonConvergenceCause::SingularJacobian;
                return Ok(None);
            };
            let (mismatch, worst) = power_mismatch(&p.x, &f);
            self.last.worst = worst;
            self.last.mismatch = mismatch;
            let step = match arc {
                None => newton_step_scaled(k.net, k.loads, &p.x, &f, p.lambda).map(|dx| (dx, 0.0)),
                Some(arc) => arc_step(k, &p, &f, arc),
            };
            let Some((dx, dlambda)) = step else {
                self.last.cause = NonConvergenceCause::SingularJacobian;
                return Ok(None);
            };
            let update = max_abs(&dx);
            match settled(k.net, k.loads, &p.x, update, mismatch, k.controls) {
                Settled::NotYet => {}
                Settled::Unresolved(u, rounding_va) => {
                    self.last.cause = NonConvergenceCause::UnresolvedBalance;
                    self.last.worst = Some(u);
                    self.last.mismatch = rounding_va;
                    return Ok(None);
                }
                Settled::Here => {
                    return Ok(Some(Corrected {
                        point: p,
                        iterations,
                        update,
                        mismatch,
                    }));
                }
            }
            for (v, d) in p.x.iter_mut().zip(&dx) {
                *v = *v + *d;
            }
            p.lambda += dlambda;
        }
        self.last.cause = NonConvergenceCause::IterationCap;
        Ok(None)
    }

    /// The unit tangent at `p`, oriented so that its product with `orient`
    /// is positive; `None` when the bordered system has no pivot or the
    /// tangent is not finite.
    fn tangent(&self, p: &Point, orient: &[f64]) -> Option<Vec<f64>> {
        let factor = bordered(&self.k, p, orient)?;
        let mut t = vec![0.0; orient.len()];
        if let Some(l) = t.last_mut() {
            *l = 1.0;
        }
        factor.solve(&mut t);
        let norm = t.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !(norm.is_finite() && norm > 0.0) {
            return None;
        }
        Some(t.iter().map(|v| v / norm).collect())
    }

    fn check_floor(&self, p: &Point) -> Result<(), AcNetError> {
        below_floor(self.k.loads, self.k.net, &p.x).map_or(Ok(()), Err)
    }

    fn refusal(&self, cause: NonConvergenceCause) -> AcNetError {
        AcNetError::NonConvergence {
            stage: NonlinearStage::Continuation,
            cause,
            fixed_point_iterations: 0,
            newton_iterations: self.stats.corrector_iterations,
            worst_node: self
                .last
                .worst
                .map(|u| self.k.net.assembled().unknown_name(u).to_string())
                .unwrap_or_default(),
            mismatch: self.last.mismatch,
        }
    }

    /// Each ZIP load's current at `p`: its law times the load factor.
    fn load_currents(&self, p: &Point) -> Vec<(usize, C64)> {
        let vg = self.k.net.group_voltages(&p.x);
        self.k
            .loads
            .iter()
            .map(|load| {
                // At load factor 1 the scale is exact: the law's current.
                let i = load.law.current(load_voltage(load, &vg));
                (load.site.element, i.scale(p.lambda))
            })
            .collect()
    }

    fn reached(&self, done: &Corrected, cx: &Cx<'_>) -> Result<ContinuationOutcome, AcNetError> {
        self.check_floor(&done.point)?;
        let replaced = self.load_currents(&done.point);
        let network = self
            .k
            .net
            .report_at(&done.point.x, &replaced, &REACHED_LABELS, cx)?;
        Ok(ContinuationOutcome::Reached(ContinuationReport {
            steady_state: NonlinearReport {
                network,
                stage: NonlinearStage::Continuation,
                fixed_point_iterations: 0,
                newton_iterations: done.iterations,
                restarted_from_linear_solve: false,
                controls: *self.k.controls,
                achieved_voltage_update_v: done.update,
                achieved_power_mismatch_va: done.mismatch,
                branch_id: BranchId::UpperVoltageContinuation,
                dynamic_stability: DynamicStability::NotAssessed,
            },
            family: self.family.clone(),
            trace: self.stats,
        }))
    }

    fn fold(&self, nose: &Traced, cx: &Cx<'_>) -> Result<ContinuationOutcome, AcNetError> {
        self.check_floor(&nose.point)?;
        let replaced = self.load_currents(&nose.point);
        let network = self
            .k
            .net
            .report_at(&nose.point.x, &replaced, &NOSE_LABELS, cx)?;
        let t = &nose.tangent;
        let mut critical: Option<(usize, f64)> = None;
        for u in 0..nose.point.x.len() {
            let m = C64::new(t[2 * u], t[2 * u + 1]).abs();
            if critical.is_none_or(|(_, best)| m > best) {
                critical = Some((u, m));
            }
        }
        let (critical_node, nose_voltage_v) = critical.map_or((String::new(), 0.0), |(u, _)| {
            (
                self.k.net.assembled().unknown_name(u).to_string(),
                nose.point.x[u].abs(),
            )
        });
        Ok(ContinuationOutcome::Fold(FoldIndicated {
            nose_load_factor: nose.point.lambda,
            nose_voltage_v,
            critical_node,
            network,
            achieved_voltage_update_v: nose.update,
            achieved_power_mismatch_va: nose.mismatch,
            dynamic_stability: DynamicStability::NotAssessed,
            family: self.family.clone(),
            trace: self.stats,
        }))
    }
}

/// `F(x, l)` (module docs); `Err(k)` when load `k`'s law is undefined
/// there (at 0 V with a constant-current or constant-power share). At
/// `l` 0 the law is not evaluated, and at `l` 1 this is the law's KCL
/// residual of [`crate::solve_nonlinear`] bit for bit.
fn residual(k: &Ctx<'_, '_>, p: &Point) -> Result<Vec<C64>, usize> {
    let lambda = p.lambda;
    let b = injection_by(k.net, k.loads, &p.x, |law, v| {
        if lambda == 0.0 {
            Some(C64::ZERO)
        } else {
            law.exact_current(v).map(|i| i.scale(lambda))
        }
    })?;
    Ok(k.net.kcl_residual(&p.x, &b))
}

/// `dF/dl = sum sign I(V)` over the unknown groups; `None` where a law is
/// undefined.
fn load_draw(k: &Ctx<'_, '_>, x: &[C64]) -> Option<Vec<C64>> {
    let vg = k.net.group_voltages(x);
    let mut draw = vec![C64::ZERO; x.len()];
    for load in k.loads {
        let i = load.law.exact_current(load_voltage(load, &vg))?;
        for (u, sign) in ends(k.net, load) {
            if let Some(u) = u {
                draw[u] = draw[u] + i.scale(sign);
            }
        }
    }
    Some(draw)
}

/// The LU factor of the bordered matrix `[J_x v_scale, dF/dl; r row]` at
/// `p`, in real form (`2n + 1`), with `r` the context's `row_scale`; `None`
/// where a law is undefined or the matrix has no pivot.
fn bordered(k: &Ctx<'_, '_>, p: &Point, row: &[f64]) -> Option<fs_la::factor::Lu> {
    let m = 2 * p.x.len();
    let order = m + 1;
    let j = jacobian_scaled(k.net, k.loads, &p.x, p.lambda)?;
    let draw = load_draw(k, &p.x)?;
    let mut a = vec![0.0; order * order];
    for r in 0..m {
        for c in 0..m {
            a[r * order + c] = j[r * m + c] * k.v_scale;
        }
    }
    for (u, d) in draw.iter().enumerate() {
        a[2 * u * order + m] = d.re;
        a[(2 * u + 1) * order + m] = d.im;
    }
    for (slot, &t) in a[m * order..].iter_mut().zip(row) {
        *slot = t * k.row_scale;
    }
    lu(&a, order).ok()
}

/// The bordered Newton step at `p` for `arc`: `(dx in volts, dl)`; `None`
/// when the system has no pivot or the step is not finite.
fn arc_step(k: &Ctx<'_, '_>, p: &Point, f: &[C64], arc: Arc<'_>) -> Option<(Vec<C64>, f64)> {
    let m = 2 * p.x.len();
    let factor = bordered(k, p, arc.tangent)?;
    let mut rhs: Vec<f64> = f.iter().flat_map(|r| [-r.re, -r.im]).collect();
    rhs.push((arc.ds - offset(k, arc, p)) * k.row_scale);
    factor.solve(&mut rhs);
    let dx: Vec<C64> = (0..p.x.len())
        .map(|u| C64::new(rhs[2 * u], rhs[2 * u + 1]).scale(k.v_scale))
        .collect();
    let dlambda = rhs[m];
    (dlambda.is_finite() && dx.iter().all(|z| z.re.is_finite() && z.im.is_finite()))
        .then_some((dx, dlambda))
}

/// `t . (y - base)` in `(x / v_scale, l)`.
fn offset(k: &Ctx<'_, '_>, arc: Arc<'_>, p: &Point) -> f64 {
    let t = arc.tangent;
    let mut s = t[t.len() - 1] * (p.lambda - arc.base.lambda);
    for (u, (&a, &b)) in p.x.iter().zip(&arc.base.x).enumerate() {
        let d = a - b;
        s += t[2 * u] * (d.re / k.v_scale) + t[2 * u + 1] * (d.im / k.v_scale);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Element, PhasorConvention};
    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_exec::{Budget, CancelGate, ExecMode, StreamKey};

    fn el(id: &str, kind: ElementKind) -> Element {
        Element {
            id: id.into(),
            kind,
        }
    }

    /// A source behind a line, two buses, ZIP loads line to neutral and
    /// line to line.
    fn two_bus() -> NetworkSpec {
        NetworkSpec {
            frequency_hz: 60.0,
            convention: PhasorConvention::ACNET,
            reference: "gnd".into(),
            nodes: ["gnd", "s", "b1", "b2"].map(String::from).to_vec(),
            elements: vec![
                el(
                    "vs",
                    ElementKind::IdealSource {
                        pos: "s".into(),
                        neg: "gnd".into(),
                        emf: C64::new(120.0, 0.0),
                    },
                ),
                el(
                    "l1",
                    ElementKind::Impedance {
                        a: "s".into(),
                        b: "b1".into(),
                        z: C64::new(0.3, 0.1),
                    },
                ),
                el(
                    "l2",
                    ElementKind::Impedance {
                        a: "b1".into(),
                        b: "b2".into(),
                        z: C64::new(0.2, 0.15),
                    },
                ),
                el(
                    "z1",
                    ElementKind::ZipLoad {
                        a: "b1".into(),
                        b: "gnd".into(),
                        v_ref_v: 120.0,
                        s_ref_va: C64::new(2000.0, 900.0),
                        zip_p: [0.2, 0.3, 0.5],
                        zip_q: [0.1, 0.4, 0.5],
                        v_min_v: 40.0,
                    },
                ),
                el(
                    "z2",
                    ElementKind::ZipLoad {
                        a: "b1".into(),
                        b: "b2".into(),
                        v_ref_v: 120.0,
                        s_ref_va: C64::new(400.0, 100.0),
                        zip_p: [0.5, 0.0, 0.5],
                        zip_q: [0.0, 0.0, 1.0],
                        v_min_v: 40.0,
                    },
                ),
            ],
        }
    }

    #[test]
    fn load_factor_column_matches_central_differences() {
        // A source behind a line, two buses, ZIP loads line to neutral and
        // line to line: dF/dl against (F(l + h) - F(l - h)) / 2h, and the
        // scaled Jacobian against central differences in x at l = 0.7.
        let spec = two_bus();
        let gate = CancelGate::new();
        ArenaPool::new(ArenaConfig::default()).scope(|arena| {
            let cx = Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 7,
                    kernel_id: 4106,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            );
            let net = factor_nonlinear(&spec, &cx).expect("factor");
            let loads = loads(&spec, &net).expect("loads");
            let controls = NonlinearControls {
                voltage_tol_v: 1e-9,
                power_tol_va: 1e-6,
                fixed_point_max_iterations: 0,
                anderson_depth: 0,
                newton_max_iterations: 10,
            };
            let k = Ctx {
                net: &net,
                loads: &loads,
                controls: &controls,
                v_scale: 120.0,
                row_scale: 1.0,
            };
            let x = vec![C64::new(111.0, -7.0), C64::new(104.0, -12.0)];
            let at = |lambda: f64, x: &[C64]| {
                residual(
                    &k,
                    &Point {
                        x: x.to_vec(),
                        lambda,
                    },
                )
                .expect("defined")
            };
            let h = 1e-6;
            let draw = load_draw(&k, &x).expect("defined");
            let (fp, fm) = (at(0.7 + h, &x), at(0.7 - h, &x));
            for u in 0..x.len() {
                let fd = (fp[u] - fm[u]).scale(0.5 / h);
                assert!(
                    (fd - draw[u]).abs() <= 1e-6 * (1.0 + draw[u].abs()),
                    "dF/dl[{u}] {:?} vs {fd:?}",
                    draw[u]
                );
            }
            let m = 2 * x.len();
            let j = jacobian_scaled(&net, &loads, &x, 0.7).expect("defined");
            for col in 0..m {
                let d = if col % 2 == 0 {
                    C64::new(h, 0.0)
                } else {
                    C64::new(0.0, h)
                };
                let (mut plus, mut minus) = (x.clone(), x.clone());
                plus[col / 2] = plus[col / 2] + d;
                minus[col / 2] = minus[col / 2] - d;
                let (fp, fm) = (at(0.7, &plus), at(0.7, &minus));
                for row in 0..m {
                    let diff = (fp[row / 2] - fm[row / 2]).scale(0.5 / h);
                    let fd = if row % 2 == 0 { diff.re } else { diff.im };
                    let an = j[row * m + col];
                    assert!(
                        (fd - an).abs() <= 1e-6 * (1.0 + an.abs()),
                        "J[{row}][{col}] {an} vs {fd}"
                    );
                }
            }
            // At l = 1 the residual is solve_nonlinear's law residual bit for bit.
            let exact =
                crate::nonlinear::injection_by(&net, &loads, &x, crate::zip::ZipLaw::exact_current)
                    .expect("defined");
            assert_eq!(at(1.0, &x), net.kcl_residual(&x, &exact));
        });
    }

    #[test]
    fn family_label_names_only_what_moved() {
        let f = |zip: &[&str], held: &[&str]| {
            LoadFamily {
                scaled_zip_loads: zip.iter().map(|s| (*s).to_string()).collect(),
                held_current_sources: held.iter().map(|s| (*s).to_string()).collect(),
            }
            .label()
        };
        assert_eq!(f(&["a"], &[]), "loads_scaled_from_no_load{zip}");
        assert_eq!(
            f(&["a"], &["i"]),
            "loads_scaled_from_no_load{zip};held{current_source}"
        );
        assert_eq!(f(&[], &[]), "loads_scaled_from_no_load{}");
    }
}
