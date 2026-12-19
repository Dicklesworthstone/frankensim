//! Real 3-D implicit-domain SIMP study through the canonical CLI/ledger surface.
//! The background adapts; the declared implicit boundary remains fixed.
use super::*;
use std::cell::Cell;
use std::ops::ControlFlow;

use fs_cutfem::elastic3::adaptive::AdaptiveElasticity3;
use fs_cutfem::elastic3::adaptive::enrichment::precondition::{
    AdaptivePreconditionError3, AdaptiveSolveSpace3,
};
use fs_cutfem::elastic3::surface::ReferenceLoad3;
use fs_cutfem::elastic3::{ElasticityError3, ElasticityOptions3};
use fs_cutfem::octree3::{Octree3, OctreeError3};
use fs_cutfem::quad3::{QuadratureControl3, QuadratureError3, QuadratureOptions3, QuadratureWork3};
use fs_cutfem::{CutSdf3, HeightAxis, HexCell};
use fs_ivl::Interval;
use fs_material::IsotropicElastic;
use fs_solver::op::two_level::{TwoLevelBudget, TwoLevelError};
use fs_topopt::sdf3::CutDensityStudy3;
use fs_topopt::sdf3::adaptive_continuation::{
    AdaptiveContinuationError3, AdaptiveContinuationOptions3, AdaptiveContinuationReport3,
    controlled_adaptive_sdf3_continuation_with_coarse_levels_observed,
};
use fs_topopt::sdf3_goal::{
    GoalPreconditioner3, GoalReferenceLoad3, GoalRefinementError3, GoalRefinementOptions3,
};
use fs_topopt::{
    ContinuationTermination, EvaluationStop, MultiLoadOcOptions, SimpParams, SolveBudget,
    SolveControl, SolveWork,
};

#[path = "sdf3/checkpoint.rs"]
mod checkpoint;
use checkpoint::Spent;

#[path = "sdf3/loading.rs"]
mod loading;

#[path = "sdf3/geometry.rs"]
mod geometry;
use geometry::{FixedFace, PhysicalDomain};
#[path = "sdf3/regions.rs"]
mod regions;
#[path = "sdf3/solver.rs"]
mod solver;

#[path = "sdf3/output.rs"]
mod output;
#[path = "sdf3/spec.rs"]
mod spec;
use spec::Spec;
#[path = "sdf3/affine_load_space.rs"]
mod affine_load_space;
#[path = "sdf3/load_space.rs"]
mod load_space;
#[path = "sdf3/stress.rs"]
mod stress;

const SCOPE: &str = "Estimated 3-D linear-elastic SIMP compliance on a fixed raw implicit domain. The octree background is refined by numerical two-grid goal residuals; raw densities are transferred, physical-volume feasibility restored, and compliance/volume directional derivatives checked before every stage. Declared whole-cell solid/void density constraints survive projection and refinement; void retains the declared ersatz stiffness and is not a geometric hole. These are discrete numerical comparisons, not continuum error enclosures, moving-boundary optimization, mesh-independent optima, manufacturing guarantees or physical validation. Compliance descent applies within each stage. Memory admission is an envelope, not measured RSS. Cancellation and wall time are checked at cooperative quadrature/solver boundaries; individual kernels and ledger I/O are indivisible. Every completed stage is durably retained before more physics. Resume verifies the retained stage prefix by replay under the same executable; replay spends the original wall, Krylov and geometry allowances. This is not direct optimizer-state restoration. Failed replay or a process crash preserves previous checkpoints but cannot durably charge later uncheckpointed work. The final ledger write is outside its own recorded wall measurement.";

struct Domain {
    height: f64,
    curvature: f64,
}
impl CutSdf3 for Domain {
    fn value(&self, p: [f64; 3]) -> f64 {
        p[2] - self.height - self.curvature * p[0] * (1.0 - p[0])
    }
    fn enclose(&self, lo: [f64; 3], hi: [f64; 3]) -> Interval {
        let x = Interval::new(lo[0], hi[0]);
        Interval::new(lo[2], hi[2])
            - Interval::new(self.height, self.height)
            - Interval::new(self.curvature, self.curvature) * x * (Interval::new(1.0, 1.0) - x)
    }
    fn derivative_enclose(&self, lo: [f64; 3], hi: [f64; 3], axis: HeightAxis) -> Interval {
        match axis {
            HeightAxis::X => {
                Interval::new(-self.curvature, -self.curvature)
                    * (Interval::new(1.0, 1.0)
                        - Interval::new(2.0, 2.0) * Interval::new(lo[0], hi[0]))
            }
            HeightAxis::Y => Interval::new(0.0, 0.0),
            HeightAxis::Z => Interval::new(1.0, 1.0),
        }
    }
}

struct Computation {
    study: CutDensityStudy3<AdaptiveSolveSpace3>,
    report: AdaptiveContinuationReport3,
    tree: Octree3,
    spent: Spent,
    completed_stages: usize,
    requested_stages: usize,
    status: &'static str,
    // The text of the physics refusal behind a final `Breakdown`, when the solve control recorded one for that stage.
    cause: Option<String>,
}

/// A borrowed accepted state avoids copying the operator just to persist it.
struct View<'a> {
    study: &'a CutDensityStudy3<AdaptiveSolveSpace3>,
    report: &'a AdaptiveContinuationReport3,
    tree: &'a Octree3,
    spent: Spent,
    completed_stages: usize,
    requested_stages: usize,
    status: &'static str,
    cause: Option<&'a str>,
}
impl Computation {
    fn view(&self) -> View<'_> {
        View {
            study: &self.study,
            report: &self.report,
            tree: &self.tree,
            spent: self.spent,
            completed_stages: self.completed_stages,
            requested_stages: self.requested_stages,
            status: self.status,
            cause: self.cause.as_deref(),
        }
    }
}

fn geometry_budget(error: &GoalRefinementError3) -> bool {
    matches!(
        error,
        GoalRefinementError3::Physics(ElasticityError3::Quadrature(
            QuadratureError3::BoxBudget | QuadratureError3::PointBudget
        ))
    )
}

fn refinement_budget(error: &AdaptiveContinuationError3) -> bool {
    match error {
        AdaptiveContinuationError3::Background(
            OctreeError3::LeafBudget | OctreeError3::LevelBudget,
        ) => true,
        AdaptiveContinuationError3::Goal(error) => {
            geometry_budget(error) || solver::setup_budget(error)
        }
        _ => false,
    }
}

fn wall_budget_exhausted(
    prior_wall_s: f64,
    elapsed: std::time::Duration,
    wall_limit_s: f64,
) -> bool {
    let remaining_s = wall_limit_s - prior_wall_s;
    if remaining_s.is_nan()
        || remaining_s <= 0.0
        || std::time::Duration::try_from_secs_f64(remaining_s).is_ok_and(|d| d.is_zero())
    {
        return true;
    }
    prior_wall_s + elapsed.as_secs_f64() >= wall_limit_s
}

#[cfg(test)]
fn compute(spec: &Spec, gate: &CancelGate) -> Result<Computation> {
    compute_observed(
        spec,
        gate,
        Spent::default(),
        spec.schedule.len(),
        |_| Ok(()),
    )
}

fn compute_observed(
    spec: &Spec,
    gate: &CancelGate,
    prior: Spent,
    requested_stages: usize,
    mut accepted: impl FnMut(&View<'_>) -> Result<()>,
) -> Result<Computation> {
    if requested_stages == 0 || requested_stages > spec.schedule.len() {
        return Err(fail("cli-study-sdf3-stage-budget", "invalid stage prefix"));
    }
    prior.validate(spec)?;
    let start = Instant::now();
    let wall_exhausted = || wall_budget_exhausted(prior.wall_s, start.elapsed(), spec.wall_s);
    let poll = || {
        if gate.is_requested() || wall_exhausted() {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    };
    if poll().is_break() {
        return Err(Failure {
            code: if gate.is_requested() {
                "cli-study-sdf3-cancelled"
            } else {
                "cli-study-sdf3-wall-budget"
            },
            message: "study stopped before geometry work".into(),
            exit: if gate.is_requested() {
                exit::CANCELLED
            } else {
                exit::BUDGET
            },
        });
    }
    let mut tree = Octree3::uniform(spec.level as u8, spec.max_level as u8, spec.leaves)
        .map_err(|e| fail("cli-study-sdf3-background", e.to_string()))?;
    let legacy_domain = Domain {
        height: spec.height,
        curvature: spec.curvature,
    };
    let physical_domain = PhysicalDomain {
        bounds: spec.bounds,
        height: spec.height,
        curvature: spec.curvature,
    };
    let domain: &dyn CutSdf3 = if spec.physical {
        &physical_domain
    } else {
        &legacy_domain
    };
    let bounds = HexCell::try_new(spec.bounds.0, spec.bounds.1)
        .map_err(|e| fail("cli-study-sdf3-domain", e.to_string()))?;
    let material = loading::material(spec)?;
    let geometry = Cell::new(QuadratureWork3::default());
    let mut build_raw = |tree: &Octree3,
                         checkpoint: &mut dyn FnMut() -> ControlFlow<()>|
     -> std::result::Result<AdaptiveElasticity3, GoalRefinementError3> {
        let limits = QuadratureOptions3 {
            max_boxes: spec.boxes - prior.geometry.boxes - geometry.get().boxes,
            max_points: spec.points - prior.geometry.points - geometry.get().points,
            ..Default::default()
        };
        let mut gate = |_| {
            if poll().is_break() {
                ControlFlow::Break(())
            } else {
                checkpoint()
            }
        };
        let mut quadrature =
            QuadratureControl3::new(limits, &mut gate).map_err(ElasticityError3::from)?;
        let result =
            loading::build_operator(spec, bounds, tree, domain, &material, &mut quadrature);
        let spent = quadrature.work();
        let old = geometry.get();
        let add = |a: usize, b: usize| {
            a.checked_add(b).ok_or(GoalRefinementError3::Invalid(
                "geometry work counter overflow",
            ))
        };
        geometry.set(QuadratureWork3 {
            boxes: add(old.boxes, spent.boxes)?,
            points: add(old.points, spent.points)?,
            field_evaluations: add(old.field_evaluations, spent.field_evaluations)?,
        });
        result.map_err(GoalRefinementError3::from)
    };
    let setup_failure = |e: GoalRefinementError3| {
        let (code, exit) = if gate.is_requested() {
            ("cli-study-sdf3-cancelled", exit::CANCELLED)
        } else if geometry_budget(&e) || solver::setup_budget(&e) {
            ("cli-study-sdf3-geometry", exit::BUDGET)
        } else if wall_exhausted() {
            ("cli-study-sdf3-wall-budget", exit::BUDGET)
        } else {
            ("cli-study-sdf3-geometry", exit::REFUSED)
        };
        Failure {
            code,
            exit,
            message: format!(
                "initial 3-D geometry/solver preparation could not complete: {e}; no displacement or optimized design is available"
            ),
        }
    };
    let corrections =
        solver::correction_spaces(spec, &mut build_raw, &mut || poll()).map_err(&setup_failure)?;
    let correction_refs: Vec<_> = corrections.iter().collect();
    let mut build = |tree: &Octree3, checkpoint: &mut dyn FnMut() -> ControlFlow<()>| {
        let operator = build_raw(tree, checkpoint)?;
        spec.solver.wrap(operator, &correction_refs, || {
            if poll().is_break() {
                ControlFlow::Break(())
            } else {
                checkpoint()
            }
        })
    };
    let operator = build(&tree, &mut || ControlFlow::Continue(())).map_err(setup_failure)?;
    let study = regions::bind(
        CutDensityStudy3::new(operator, spec.radius, spec.schedule[0]),
        spec,
    )?;
    let mut study = loading::bind_material_acceleration(study, spec, gate, || poll())?;
    let raw = vec![spec.density; study.cells()];
    let mut checkpoint = |_| poll();
    let mut control = SolveControl::new(
        SolveBudget {
            total_iterations: spec.linear - prior.linear.linear_iterations,
            per_solve_iterations: spec.per_solve,
        },
        &mut checkpoint,
    );
    let mut completed_stages = 0;
    let report = loading::with_laws(spec, |loads| {
        controlled_adaptive_sdf3_continuation_with_coarse_levels_observed(
            &mut study,
            &mut tree,
            &correction_refs,
            loads,
            &raw,
            &spec.schedule[..requested_stages],
            AdaptiveContinuationOptions3 {
                optimization: MultiLoadOcOptions {
                    volume_fraction: spec.volume,
                    move_limit: spec.move_limit,
                    max_iterations: spec.updates,
                    ..Default::default()
                },
                enrichment: GoalRefinementOptions3 {
                    max_load_cases: 4,
                    preconditioner: spec.solver.enrichment(),
                    ..Default::default()
                },
                marking_fraction: spec.marking,
                max_marks: spec.max_marks,
                ..Default::default()
            },
            &mut control,
            &mut build,
            |study, tree, report| {
                completed_stages = report.continuation.stages.len();
                let status = if completed_stages == spec.schedule.len() {
                    "completed"
                } else if completed_stages == requested_stages {
                    "budget-exhausted"
                } else {
                    "checkpointed"
                };
                accepted(&View {
                    study,
                    tree,
                    report,
                    spent: prior.add(
                        report.continuation.work,
                        geometry.get(),
                        start.elapsed().as_secs_f64(),
                    )?,
                    completed_stages,
                    requested_stages,
                    status,
                    cause: None,
                })
            },
        )
    })?;
    let result = &report.continuation;
    let cause = match &result.evaluation_stop {
        Some(EvaluationStop::Breakdown { stage }) => control
            .refusal()
            .filter(|(recorded, _)| recorded == stage)
            .map(|(_, text)| text.to_owned()),
        _ => None,
    };
    let status = if result.termination == ContinuationTermination::ScheduleComplete {
        if completed_stages == spec.schedule.len() {
            "completed"
        } else {
            "budget-exhausted"
        }
    } else if gate.is_requested() {
        "cancelled"
    } else if wall_exhausted()
        || matches!(
            result.evaluation_stop,
            Some(EvaluationStop::LinearBudget { .. } | EvaluationStop::TotalBudget { .. })
        )
        || report
            .refinement_error
            .as_ref()
            .is_some_and(refinement_budget)
    {
        "budget-exhausted"
    } else {
        "numerical-failure"
    };
    Ok(Computation {
        spent: prior.add(
            report.continuation.work,
            geometry.get(),
            start.elapsed().as_secs_f64(),
        )?,
        study,
        report,
        tree,
        completed_stages,
        requested_stages,
        status,
        cause,
    })
}

/// Parsed SDF, material, load and optimizer data; no source path is retained.
pub(super) struct PreparedStudy(Spec);

impl PreparedStudy {
    pub(super) fn parse(source: &str) -> Result<Self> {
        spec::parse(source).map(Self)
    }

    pub(super) fn source(&self) -> &str {
        &self.0.canonical
    }

    pub(super) fn seed(&self) -> u64 {
        self.0.seed
    }

    pub(super) fn budget_limits(&self) -> (f64, u64) {
        (self.0.wall_s, self.0.memory as u64)
    }

    pub(super) fn run(
        &self,
        ledger_path: &Path,
        cap: Option<usize>,
        gate: &CancelGate,
    ) -> Result<Outcome> {
        let spec = &self.0;
        let ledger = Ledger::open(
            ledger_path
                .to_str()
                .ok_or_else(|| fail("cli-study-sdf3-ledger", "ledger path is not UTF-8"))?,
        )?;
        if spec.stress.is_some() {
            return stress::drive(spec, &ledger, cap, gate);
        }
        if spec.load_space.is_some() {
            return load_space::drive(spec, &ledger, cap, gate);
        }
        if spec.affine_load_space.is_some() {
            return affine_load_space::drive(spec, &ledger, cap, gate);
        }
        checkpoint::drive(spec, &ledger, cap, gate, None, checkpoint::announce)
    }
}

pub(super) fn study(
    source: &str,
    ledger_path: &Path,
    override_text: Option<&str>,
    gate: &CancelGate,
) -> Result<Outcome> {
    let cap = budget(override_text)?;
    PreparedStudy::parse(source)?.run(ledger_path, cap, gate)
}

pub(super) fn resume(
    ledger: &Ledger,
    old: &Loaded,
    override_text: Option<&str>,
    gate: &CancelGate,
) -> Result<Outcome> {
    if old.value.str_field("driver") == Some(AFFINE_LOAD_SPACE3_DRIVER) {
        return affine_load_space::resume(ledger, old, budget(override_text)?, gate);
    }
    if old.value.str_field("driver") == Some(LOAD_SPACE3_DRIVER) {
        return load_space::resume(ledger, old, budget(override_text)?, gate);
    }
    if old.value.str_field("driver") == Some(STRESS3_DRIVER) {
        return stress::resume(ledger, old, budget(override_text)?, gate);
    }
    let cap = budget(override_text)?;
    let source = linked(ledger, &old.value, "source", "study-source")?;
    let source = std::str::from_utf8(&source)
        .map_err(|error| fail("cli-study-sdf3-receipt", error.to_string()))?;
    let spec = spec::parse(source)?;
    checkpoint::drive(&spec, ledger, cap, gate, Some(old), checkpoint::announce)
}

#[cfg(test)]
#[path = "sdf3/tests.rs"]
mod tests;
