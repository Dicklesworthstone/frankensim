//! THE P2 MARQUEE STUDY RUNNER (plan §16.1, bead mye.1; [F] —
//! behind the `marquee` feature until its golden ledger joins nightly
//! CI): design optimization on a RAW SDF with NO MESH IN THE LOOP.
//! Geometry (an exact parametric SDF) → physics (CutFEM Poisson,
//! Nitsche Dirichlet holes) → gradient (the self-adjoint compliance
//! shape derivative `dJ = −∮_Γ (∂u/∂n)² V·n`, evaluated on the CutFEM
//! field — compliance is its own adjoint) → optimizer (projected
//! gradient with an area-feasibility projection) → certificate (the
//! COMPOSED per-iteration error ledger: exact geometry ⊗ DWR
//! discretization estimate ⊗ recomputed Euclidean algebraic residual,
//! colored by the
//! weakest input) → replayable ledger events. The LEVEL-SET VARIANT
//! the bead names: the design IS the zero set.
//!
//! The study: a heated plate (f = 1) with k cooling holes held at
//! temperature 0; minimize thermal compliance `J = ∫ f·u` over hole
//! radii at a fixed material-area budget — the canonical heat-sink
//! layout problem, meshed never.
use fs_cutfem::sdf::CutSdf;
use fs_cutfem::{FemParams, Quadtree, ScalarSample};
use fs_dwr::estimate_compliance_controlled;
use fs_evidence::{Color, ColorRank, IntervalOp, compose};
use fs_ledger::hash_bytes;

/// The fixed projection iteration count and its admissible scale bracket.
/// With a ratio of at most 2^20, 80 bisections leave less than 2^-60 of
/// unresolved scale width before the radius-to-area conversion.
const PROJECTION_BISECTION_STEPS: usize = 80;
const MAX_RADIUS_RATIO: f64 = 1_048_576.0;
/// Largest permitted material-area residual after radius projection.
pub const AREA_PROJECTION_TOLERANCE: f64 = 1e-12;

/// Declared affine heat source on the normalized unit plate:
/// `f(x,y) = constant + x_slope*x + y_slope*y`.
/// The same source weights compliance and enters the state/adjoint solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalSource {
    /// Spatially uniform part.
    pub constant: f64,
    /// Source change across the unit x extent.
    pub x_slope: f64,
    /// Source change across the unit y extent.
    pub y_slope: f64,
}

impl ThermalSource {
    /// The original normalized unit-source problem.
    pub const UNIT: Self = Self {
        constant: 1.0,
        x_slope: 0.0,
        y_slope: 0.0,
    };

    fn value(self, x: f64, y: f64) -> f64 {
        self.constant + self.x_slope * x + self.y_slope * y
    }

    fn validate(self) -> Result<(), fs_cutfem::CutFemError> {
        let corners = [
            self.value(0.0, 0.0),
            self.value(1.0, 0.0),
            self.value(0.0, 1.0),
            self.value(1.0, 1.0),
        ];
        if [self.constant, self.x_slope, self.y_slope]
            .iter()
            .any(|v| !v.is_finite())
            || corners.iter().any(|v| !v.is_finite() || *v < 0.0)
            || corners.iter().all(|v| *v == 0.0)
        {
            return Err(fs_cutfem::CutFemError::InvalidFemInput { what: "affine thermal source must be finite, nonnegative on the unit plate and not identically zero".into() });
        }
        Ok(())
    }
}

/// The design: a unit plate minus k circular cooling holes
/// (φ < 0 inside the material). EXACT geometry: circles.
#[derive(Debug, Clone, PartialEq)]
pub struct PlateWithHoles {
    /// Hole centers.
    pub centers: Vec<[f64; 2]>,
    /// Hole radii (the design variables).
    pub radii: Vec<f64>,
}

impl PlateWithHoles {
    /// Material area = 1 − Σ hole areas (holes assumed disjoint and
    /// interior — enforced by the optimizer's box projection).
    #[must_use]
    pub fn area(&self) -> f64 {
        1.0 - self
            .radii
            .iter()
            .map(|r| std::f64::consts::PI * r * r)
            .sum::<f64>()
    }

    /// Compute the unprojected compliance of this design on a uniform quadtree.
    ///
    /// Evaluates the true PDE compliance functional J(u_h) = ∫ f·u over the
    /// design domain without applying area or radius projections.
    pub fn compliance(&self, level: u32) -> Result<f64, fs_cutfem::CutFemError> {
        let (j, _, _, _, _) = solve_and_grade(self, level)?;
        Ok(j)
    }
}

fn validate_study_input(
    design: &PlateWithHoles,
    config: &StudyConfig,
) -> Result<(), fs_cutfem::CutFemError> {
    macro_rules! require {
        ($condition:expr, $message:literal) => {
            if !$condition {
                return Err(fs_cutfem::CutFemError::InvalidFemInput {
                    what: $message.to_string(),
                });
            }
        };
    }
    require!(
        !design.radii.is_empty(),
        "marquee study needs at least one hole"
    );
    require!(
        design.centers.len() == design.radii.len(),
        "hole centers and radii must have matching lengths"
    );
    require!(
        design
            .centers
            .iter()
            .flatten()
            .all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0),
        "hole centers must be finite coordinates in the unit plate"
    );
    require!(
        design.radii.iter().all(|r| r.is_finite() && *r > 0.0),
        "hole radii must be positive and finite"
    );
    require!(
        config.step_size.is_finite() && config.step_size >= 0.0,
        "step size must be finite and nonnegative"
    );
    require!(
        config.area_target.is_finite() && config.area_target > 0.0 && config.area_target < 1.0,
        "area target must be finite and inside (0, 1)"
    );
    require!(
        config.r_min.is_finite()
            && config.r_max.is_finite()
            && config.r_min > 0.0
            && config.r_min <= config.r_max,
        "radius bounds must be finite and satisfy 0 < r_min <= r_max"
    );
    let ratio = config.r_max / config.r_min;
    require!(
        ratio.is_finite() && ratio <= MAX_RADIUS_RATIO,
        "radius ratio exceeds the deterministic projection envelope"
    );
    require!(
        hole_geometry_is_valid(design),
        "holes must be strictly interior and pairwise disjoint"
    );
    #[allow(clippy::cast_precision_loss)]
    let count = design.radii.len() as f64;
    let target_hole = (1.0 - config.area_target) / std::f64::consts::PI;
    require!(
        target_hole >= count * config.r_min * config.r_min
            && target_hole <= count * config.r_max * config.r_max,
        "area target is infeasible for the number of holes and radius bounds"
    );
    require!(
        config.level > 0 && config.level <= 12,
        "mesh level must lie in 1..=12"
    );
    Ok(())
}

/// Require the disk layout assumed by the summed-disc area and CutSdf model.
fn hole_geometry_is_valid(design: &PlateWithHoles) -> bool {
    if design.centers.len() != design.radii.len() {
        return false;
    }
    if !design
        .centers
        .iter()
        .zip(&design.radii)
        .all(|(center, radius)| {
            center[0] - radius > 0.0
                && center[0] + radius < 1.0
                && center[1] - radius > 0.0
                && center[1] + radius < 1.0
        })
    {
        return false;
    }
    for left in 0..design.radii.len() {
        for right in (left + 1)..design.radii.len() {
            let dx = design.centers[left][0] - design.centers[right][0];
            let dy = design.centers[left][1] - design.centers[right][1];
            let minimum_separation = design.radii[left] + design.radii[right];
            if dx.mul_add(dx, dy * dy) <= minimum_separation * minimum_separation {
                return false;
            }
        }
    }
    true
}

/// Refuse a projected layout whose fixed-ratio projection is not a valid disk
/// configuration. This study deliberately does not claim to search the
/// center-aware feasible set; callers must supply a target that remains valid
/// under its documented projection.
fn ensure_projected_hole_geometry(design: &PlateWithHoles) -> Result<(), fs_cutfem::CutFemError> {
    if hole_geometry_is_valid(design) {
        Ok(())
    } else {
        Err(fs_cutfem::CutFemError::InvalidFemInput {
            what: "area projection produced a non-interior or overlapping hole layout; \
                   center-aware feasible allocation is unsupported"
                .to_string(),
        })
    }
}

/// Project candidate radii onto their box and the declared hole-area equality.
///
/// A single clamp-then-rescale can leave the sum outside the target when a
/// bound activates. Scaling followed by clamping is monotone, so fixed-count
/// bisection finds the deterministic feasible multiplier without changing the
/// background grid or remeshing the design.
fn project_radii_to_area(radii: &mut [f64], config: &StudyConfig) {
    let target_hole = (1.0 - config.area_target) / std::f64::consts::PI;
    let max_scale = config.r_max / config.r_min;
    for radius in radii.iter_mut() {
        *radius = radius.clamp(config.r_min, config.r_max);
    }
    let mut lo = 0.0;
    let mut hi = max_scale;

    for _ in 0..PROJECTION_BISECTION_STEPS {
        let scale = 0.5 * (lo + hi);
        let hole_area = radii
            .iter()
            .map(|radius| (scale * radius).clamp(config.r_min, config.r_max).powi(2))
            .sum::<f64>();
        if hole_area < target_hole {
            lo = scale;
        } else {
            hi = scale;
        }
    }

    for radius in radii.iter_mut() {
        *radius = (hi * *radius).clamp(config.r_min, config.r_max);
    }
    let projected_material_area =
        1.0 - std::f64::consts::PI * radii.iter().map(|radius| radius * radius).sum::<f64>();
    assert!(
        (projected_material_area - config.area_target).abs() <= AREA_PROJECTION_TOLERANCE,
        "radius projection residual exceeds {AREA_PROJECTION_TOLERANCE}"
    );
}

impl CutSdf for PlateWithHoles {
    fn value(&self, p: [f64; 2]) -> f64 {
        // Inside the material: negative. φ = max_i (r_i − |p − c_i|).
        self.centers
            .iter()
            .zip(&self.radii)
            .map(|(c, r)| r - ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2)).sqrt())
            .fold(f64::NEG_INFINITY, f64::max)
    }

    fn gradient(&self, p: [f64; 2]) -> [f64; 2] {
        // Gradient of the active hole's term: −(p − c)/|p − c|.
        let Some((c, _)) = self
            .centers
            .iter()
            .zip(&self.radii)
            .max_by(|(ca, ra), (cb, rb)| {
                let da = *ra - ((p[0] - ca[0]).powi(2) + (p[1] - ca[1]).powi(2)).sqrt();
                let db = *rb - ((p[0] - cb[0]).powi(2) + (p[1] - cb[1]).powi(2)).sqrt();
                da.total_cmp(&db)
            })
        else {
            return [0.0, 0.0];
        };
        let d = ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2))
            .sqrt()
            .max(1e-12);
        [-(p[0] - c[0]) / d, -(p[1] - c[1]) / d]
    }

    fn enclose(&self, lo: [f64; 2], hi: [f64; 2]) -> fs_ivl::Interval {
        // Exact per-hole enclosure: r − [dist_min, dist_max] to the box,
        // hulled over holes (max of intervals).
        let mut out = [f64::NEG_INFINITY, f64::NEG_INFINITY];
        for (c, r) in self.centers.iter().zip(&self.radii) {
            // Distance from c to the box: min and max over the box.
            let mut dmin2 = 0.0f64;
            let mut dmax2 = 0.0f64;
            for k in 0..2 {
                let below = (lo[k] - c[k]).max(0.0);
                let above = (c[k] - hi[k]).max(0.0);
                let gap = below.max(above);
                dmin2 += gap * gap;
                let far = (c[k] - lo[k]).abs().max((hi[k] - c[k]).abs());
                dmax2 += far * far;
            }
            let (vlo, vhi) = (r - dmax2.sqrt(), r - dmin2.sqrt());
            out[0] = out[0].max(vlo);
            out[1] = out[1].max(vhi);
        }
        // max over holes preserves containment for the max-combination.
        fs_ivl::Interval::new(out[0], out[1])
    }
}

/// One iteration's forensic record.
#[derive(Debug, Clone, PartialEq)]
pub struct IterRecord {
    /// Iteration index.
    pub iter: usize,
    /// The compliance J(u_h) at `radii`, before the accepted step.
    pub compliance: f64,
    /// Material area.
    pub area: f64,
    /// Material volume in the unit-thickness 2-D study (equal to `area`).
    pub volume: f64,
    /// The design radii evaluated for `compliance`, before the accepted step.
    pub radii: Vec<f64>,
    /// Candidate radii retained after the Armijo decision.
    pub accepted_radii: Vec<f64>,
    /// Objective evaluated at `accepted_radii` (or `compliance` on exhaustion).
    pub accepted_compliance: f64,
    /// Geometry contribution of the solve at `accepted_radii`.
    pub accepted_cert_geometry: f64,
    /// DWR contribution of the solve at `accepted_radii`.
    pub accepted_cert_dwr: f64,
    /// Algebraic-residual contribution of the solve at `accepted_radii`.
    pub accepted_cert_algebraic: f64,
    /// Composed certificate color of the solve at `accepted_radii`.
    pub accepted_color: Color,
    /// Solver iterations of the solve at `accepted_radii`.
    pub accepted_solver_iters: usize,
    /// Cut-cell rules of the solve at `accepted_radii`.
    pub accepted_cut_cell_count: usize,
    /// Shape gradient dJ/dr per hole (the self-adjoint boundary form).
    pub gradient: Vec<f64>,
    /// Euclidean norm of `gradient`.
    pub gradient_norm: f64,
    /// The COMPOSED certificate components.
    pub cert_geometry: f64,
    /// |DWR estimate| (discretization).
    pub cert_dwr: f64,
    /// The per-iteration DWR estimate retained for JSONL rows.
    pub dwr_estimate: f64,
    /// Estimated goal-error contribution derived from a recomputed Euclidean
    /// algebraic residual (not CG's recursive residual estimate).
    pub cert_algebraic: f64,
    /// The composed color (weakest input).
    pub color: Color,
    /// Solver iterations (flat-cadence evidence: no remeshing spikes).
    pub solver_iters: usize,
    /// Certified cut-cell quadrature rules retained by the state solve.
    pub cut_cell_count: usize,
    /// Accepted Armijo step after the current objective evaluation.
    pub accepted_step: f64,
    /// Number of deterministic half-step retries before acceptance.
    pub backtracks: usize,
}

impl IterRecord {
    /// Serialize one deterministic JSONL object, including its terminating
    /// newline, for the per-iteration study ledger stream.
    #[must_use]
    pub fn jsonl_row(&self) -> String {
        format!(
            concat!(
                "{{\"iter\":{},\"compliance\":{:.17e},\"volume\":{:.17e},",
                "\"gradient_norm\":{:.17e},\"dwr_estimate\":{:.17e},",
                "\"cut_cell_count\":{},\"accepted_step\":{:.17e},",
                "\"backtracks\":{},\"accepted_compliance\":{:.17e},",
                "\"accepted_cert_geometry\":{:.17e},\"accepted_dwr_estimate\":{:.17e},",
                "\"accepted_cert_algebraic\":{:.17e},\"accepted_solver_iters\":{},",
                "\"accepted_cut_cell_count\":{},\"color_rank\":{},\"color_payload\":{},",
                "\"accepted_color_rank\":{},\"accepted_color_payload\":{}}}\n"
            ),
            self.iter,
            self.compliance,
            self.volume,
            self.gradient_norm,
            self.dwr_estimate,
            self.cut_cell_count,
            self.accepted_step,
            self.backtracks,
            self.accepted_compliance,
            self.accepted_cert_geometry,
            self.accepted_cert_dwr,
            self.accepted_cert_algebraic,
            self.accepted_solver_iters,
            self.accepted_cut_cell_count,
            color_rank_tag(self.color.rank()),
            self.color.payload_json(),
            color_rank_tag(self.accepted_color.rank()),
            self.accepted_color.payload_json(),
        )
    }
}

/// The study configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct StudyConfig {
    /// Background-grid refinement level (quadtree).
    pub level: u32,
    /// Optimization steps.
    pub steps: usize,
    /// Gradient step size on radii.
    pub step_size: f64,
    /// The material-area budget (equality target).
    pub area_target: f64,
    /// Radius box bounds.
    pub r_min: f64,
    /// Radius upper bound.
    pub r_max: f64,
}

/// The study outcome: the trace and the replay hash.
#[derive(Debug, Clone)]
pub struct StudyReport {
    /// Per-iteration records.
    pub iterations: Vec<IterRecord>,
    /// The final design.
    pub design: PlateWithHoles,
    /// The G5 trace hash over every record (replay equality).
    pub trace_hash: String,
}

fn fem_params(level: u32) -> FemParams {
    FemParams {
        nitsche_beta: 10.0,
        ghost_gamma: 0.1,
        quad_depth: 3,
        agg: None,
        strong_outer: true,
        solver_tol: 1e-10,
        solver_max_iters: 1500,
    }
    .with_level_hint(level)
}

/// Helper trait shim: FemParams may not expose a level hint — identity.
trait LevelHint {
    fn with_level_hint(self, level: u32) -> Self;
}

impl LevelHint for FemParams {
    fn with_level_hint(self, _level: u32) -> Self {
        self
    }
}

/// Solve the state problem on the CURRENT design; return
/// (compliance, per-hole shape gradients, certificate parts, iters).
#[allow(clippy::type_complexity)]
pub fn solve_and_grade(
    design: &PlateWithHoles,
    level: u32,
) -> Result<(f64, Vec<f64>, [f64; 3], usize, usize), fs_cutfem::CutFemError> {
    solve_and_grade_with_source(design, level, ThermalSource::UNIT)
}

/// Solve and grade the declared affine-source scalar problem.
pub fn solve_and_grade_with_source(
    design: &PlateWithHoles,
    level: u32,
    source: ThermalSource,
) -> Result<(f64, Vec<f64>, [f64; 3], usize, usize), fs_cutfem::CutFemError> {
    solve_and_grade_controlled(design, level, source, None, &mut || true)
        .map(|grade| grade.expect("uninterrupted solve cannot stop"))
}

type SolveGrade = (f64, Vec<f64>, [f64; 3], usize, usize);

/// Samples of the normalized temperature on the accepted plate.
/// The centers are ((i + 0.5) / side, (j + 0.5) / side), with y increasing
/// upwards. This is a point sample of the coarse Q1 solution, not a cell mean.
#[derive(Debug, Clone, PartialEq)]
pub struct TemperatureMap {
    /// Number of sample columns and rows, at most 32.
    pub side: u32,
    /// Row-major from the lower left. A hole or its rim has no material value.
    pub samples: Vec<Option<f64>>,
}

struct FieldCapture<'a> {
    // Only an accepted trial may replace the current design's samples.
    max_compliance: f64,
    output: &'a mut Option<TemperatureMap>,
}

/// None means the caller stopped work; no partial numerical result escapes.
fn solve_and_grade_controlled(
    design: &PlateWithHoles,
    level: u32,
    source: ThermalSource,
    capture: Option<FieldCapture<'_>>,
    keep_going: &mut impl FnMut() -> bool,
) -> Result<Option<SolveGrade>, fs_cutfem::CutFemError> {
    source.validate()?;
    if !keep_going() {
        return Ok(None);
    }
    let grid = Quadtree::uniform(level);
    let params = fem_params(level);
    let f = |x: f64, y: f64| source.value(x, y);
    let Some(solved) = estimate_compliance_controlled(&grid, design, params, &f, keep_going)?
    else {
        return Ok(None);
    };
    let space = solved.space;
    let dwr = solved.estimate;
    let j = dwr.j_primal;
    // Self-adjoint shape gradient: dJ/dr_k = −∮_{Γ_k} (∂u/∂n)² dΓ.
    // For compliance J(u) = ∫ f·u over Ω with homogeneous Dirichlet data
    // on the hole boundaries Γ_k, enlarging a hole removes material from Ω
    // where u > 0, so the boundary moves opposite to the outward domain
    // normal n_Ω. Thus the radius derivative is negative (mq-004).
    // Midpoint quadrature.
    let mut grads = Vec::with_capacity(design.radii.len());
    let samples = 64usize;
    for (c, r) in design.centers.iter().zip(&design.radii) {
        if !keep_going() {
            return Ok(None);
        }
        let mut acc = 0.0f64;
        for k in 0..samples {
            #[allow(clippy::cast_precision_loss)]
            let th = std::f64::consts::TAU * (k as f64 + 0.5) / samples as f64;
            let px = c[0] + r * th.cos();
            let py = c[1] + r * th.sin();
            // ∂u/∂n via a one-sided probe into the material along the
            // outward-from-hole (into-material) normal.
            // det-ok: base 2, exact (4xnt)
            let h = 2.0f64.powi(-(i32::try_from(level).unwrap_or(6)) - 2);
            let q = [px + h * th.cos(), py + h * th.sin()];
            // Canonical fail-closed sampling (ay40): missing or
            // non-finite active evidence refuses instead of reading as
            // a plausible zero. A probe that leaves the solid past the
            // cooled hole boundary lands in a certified-Outside leaf,
            // where the homogeneous Dirichlet exterior value u = 0 is
            // the explicit physical meaning, not a fallback. The rim
            // clamp keeps legal probes inside the half-open background
            // box; validated hole layouts keep probes interior anyway.
            let q = [q[0].clamp(1e-9, 1.0 - 1e-9), q[1].clamp(1e-9, 1.0 - 1e-9)];
            let u_q = match space.sample_scalar(&dwr.nodal, q)? {
                ScalarSample::Active(v) => v,
                ScalarSample::CertifiedOutside => 0.0,
            };
            let dudn = u_q / h; // u = 0 on the hole boundary
            acc += dudn * dudn;
        }
        #[allow(clippy::cast_precision_loss)]
        let circ = std::f64::consts::TAU * r / samples as f64;
        grads.push(-(acc * circ));
    }
    let euclidean_rel_residual =
        solved
            .euclidean_rel_residual
            .ok_or_else(|| fs_cutfem::CutFemError::InvalidFemInput {
                what: "marquee certificate requires a recomputed Euclidean solver residual"
                    .to_string(),
            })?;
    let cert = [0.0, dwr.eta_abs, euclidean_rel_residual * j.abs().max(1.0)];
    if !j.is_finite() || grads.iter().chain(cert.iter()).any(|v| !v.is_finite()) {
        return Err(fs_cutfem::CutFemError::InvalidFemInput {
            what: "thermal solve produced non-finite objective, gradient or error estimate".into(),
        });
    }
    if let Some(capture) = capture.filter(|request| j <= request.max_compliance) {
        let side = 1_u32 << level.min(5);
        let center = |i: u32| (f64::from(i) + 0.5) / f64::from(side);
        let mut samples = Vec::with_capacity((side * side) as usize);
        for row in 0..side {
            if !keep_going() {
                return Ok(None);
            }
            for col in 0..side {
                let p = [center(col), center(row)];
                // A cut leaf also contains the extension into the hole.
                // Test the actual SDF before reading the material field.
                if design.value(p) >= 0.0 {
                    samples.push(None);
                    continue;
                }
                match space.sample_scalar(&dwr.nodal, p)? {
                    ScalarSample::Active(v) if v.is_finite() => samples.push(Some(v)),
                    _ => {
                        return Err(fs_cutfem::CutFemError::InvalidFemInput {
                            what: format!("no finite temperature for material point {p:?}"),
                        });
                    }
                }
            }
        }
        *capture.output = Some(TemperatureMap { side, samples });
    }
    Ok(Some((
        j,
        grads,
        cert,
        solved.solver_iters,
        space.cut_rules().len(),
    )))
}

/// Sufficient decrease parameter (c1) in the Armijo line search condition.
pub const ARMIJO_SUFFICIENT_DECREASE: f64 = 1e-4;
/// Maximum number of deterministic half-step retries in Armijo line search.
pub const MAX_ARMIJO_BACKTRACKS: usize = 8;

/// Return an accepted box-and-area-feasible design, or retain the current one
/// after the bounded Armijo budget is exhausted.
pub fn armijo_next_design(
    design: &PlateWithHoles,
    config: &StudyConfig,
    current_objective: f64,
    gradient: &[f64],
    current_cert: [f64; 3],
    current_solver_iters: usize,
    current_cut_cell_count: usize,
) -> Result<(PlateWithHoles, f64, f64, usize, [f64; 3], usize, usize), fs_cutfem::CutFemError> {
    armijo_with_source(
        design,
        config,
        current_objective,
        gradient,
        current_cert,
        current_solver_iters,
        current_cut_cell_count,
        ThermalSource::UNIT,
        None,
        &mut || true,
    )
    .map(|accepted| {
        let a = accepted.expect("uninterrupted line search cannot stop");
        let (j, _, cert, iters, count) = a.grade;
        (a.design, j, a.step, a.backtracks, cert, iters, count)
    })
}

struct AcceptedDesign {
    design: PlateWithHoles,
    grade: SolveGrade,
    step: f64,
    backtracks: usize,
}

fn armijo_with_source(
    design: &PlateWithHoles,
    config: &StudyConfig,
    current_objective: f64,
    gradient: &[f64],
    current_cert: [f64; 3],
    current_solver_iters: usize,
    current_cut_cell_count: usize,
    source: ThermalSource,
    mut field: Option<&mut Option<TemperatureMap>>,
    keep_going: &mut impl FnMut() -> bool,
) -> Result<Option<AcceptedDesign>, fs_cutfem::CutFemError> {
    let unchanged = |backtracks| AcceptedDesign {
        design: design.clone(),
        grade: (
            current_objective,
            gradient.to_vec(),
            current_cert,
            current_solver_iters,
            current_cut_cell_count,
        ),
        step: 0.0,
        backtracks,
    };
    if config.step_size == 0.0 {
        return Ok(Some(unchanged(0)));
    }

    for backtracks in 0..=MAX_ARMIJO_BACKTRACKS {
        if !keep_going() {
            return Ok(None);
        }
        #[allow(clippy::cast_precision_loss)]
        // det-ok: a power of one half is exact at every optimization level.
        let step = config.step_size * 0.5_f64.powi(backtracks as i32);
        let mut candidate = design.clone();
        for (radius, derivative) in candidate.radii.iter_mut().zip(gradient) {
            *radius = (*radius - step * derivative).clamp(config.r_min, config.r_max);
        }
        project_radii_to_area(&mut candidate.radii, config);
        if !hole_geometry_is_valid(&candidate) {
            continue;
        }

        let directional_derivative = gradient
            .iter()
            .zip(&candidate.radii)
            .zip(&design.radii)
            .map(|((derivative, candidate_radius), current_radius)| {
                derivative * (candidate_radius - current_radius)
            })
            .sum::<f64>();
        if directional_derivative >= 0.0 {
            continue;
        }

        let limit = current_objective + ARMIJO_SUFFICIENT_DECREASE * directional_derivative;
        let capture = field.as_deref_mut().map(|output| FieldCapture {
            max_compliance: limit,
            output,
        });
        let Some(grade) =
            solve_and_grade_controlled(&candidate, config.level, source, capture, keep_going)?
        else {
            return Ok(None);
        };
        if grade.0 <= limit {
            return Ok(Some(AcceptedDesign {
                design: candidate,
                grade,
                step,
                backtracks,
            }));
        }
    }

    Ok(Some(unchanged(MAX_ARMIJO_BACKTRACKS)))
}

fn certificate_color(cert: [f64; 3]) -> Color {
    // COMPOSED certificate color: exact geometry (verified) ⊗ DWR
    // (estimated) ⊗ algebraic residual (estimated) — weakest wins.
    compose(
        &compose(
            // declared-color-ok: exact-arithmetic identity leaf inside a compose() whose weakest-input rule keeps the result estimated (6pf9)
            &Color::Verified { lo: 0.0, hi: 0.0 },
            &Color::Estimated {
                estimator: "dwr(compliance)".to_string(),
                dispersion: cert[1],
            },
            IntervalOp::Add,
        ),
        &Color::Estimated {
            estimator: "recomputed-euclidean-cg-residual".to_string(),
            dispersion: cert[2],
        },
        IntervalOp::Add,
    )
}

/// Run the marquee study: projected gradient on hole radii at a fixed
/// area budget, with the composed certificate recorded per iteration.
/// Deterministic; the trace hash is the replay-equality witness.
///
/// # Errors
/// CutFEM build/solve teaching errors.
pub fn run_study(
    design: PlateWithHoles,
    config: &StudyConfig,
) -> Result<StudyReport, fs_cutfem::CutFemError> {
    let mut runner = StudyRunner::new(design, config.clone())?;
    while runner.advance()? {}
    Ok(runner.report())
}

/// Outcome of one controlled optimizer transition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StudyAdvance {
    /// One complete transition was accepted and recorded.
    Advanced,
    /// The declared iteration count had already been reached.
    Complete,
    /// The caller stopped work; the accepted design and trace are unchanged.
    Interrupted,
}

/// Incremental thermal radius optimizer. An unsuccessful step leaves the
/// accepted design and trace unchanged. Callers can meter, persist, or stop
/// between steps; a step includes at most nine bounded line-search solves.
#[derive(Debug, Clone)]
pub struct StudyRunner {
    design: PlateWithHoles,
    // Committed with design. Source and discretization are fixed for this runner.
    accepted_grade: Option<SolveGrade>,
    capture_temperature: bool,
    temperature: Option<TemperatureMap>,
    config: StudyConfig,
    iterations: Vec<IterRecord>,
    source: ThermalSource,
}

impl StudyRunner {
    /// Admit the geometry and project it onto the requested area before any solve.
    pub fn new(
        design: PlateWithHoles,
        config: StudyConfig,
    ) -> Result<Self, fs_cutfem::CutFemError> {
        Self::new_with_source(design, config, ThermalSource::UNIT)
    }

    /// Admit a study with an explicit spatial heat load. Every line-search
    /// trial uses this same load; it is also bound into the replay identity.
    pub fn new_with_source(
        mut design: PlateWithHoles,
        config: StudyConfig,
        source: ThermalSource,
    ) -> Result<Self, fs_cutfem::CutFemError> {
        source.validate()?;
        validate_study_input(&design, &config)?;
        project_radii_to_area(&mut design.radii, &config);
        ensure_projected_hole_geometry(&design)?;
        Ok(Self {
            design,
            accepted_grade: None,
            capture_temperature: false,
            temperature: None,
            config,
            iterations: Vec::new(),
            source,
        })
    }

    /// Sample accepted fields during the existing solves. No mesh is retained.
    ///
    /// # Errors
    /// Enabling capture after a transition would require an extra state solve.
    pub fn enable_temperature_map(&mut self) -> Result<(), fs_cutfem::CutFemError> {
        if !self.iterations.is_empty() {
            return Err(fs_cutfem::CutFemError::InvalidFemInput {
                what: "enable temperature sampling before the first transition".into(),
            });
        }
        self.capture_temperature = true;
        Ok(())
    }

    /// Last committed field, absent before the first transition or if disabled.
    #[must_use]
    pub fn temperature_map(&self) -> Option<&TemperatureMap> {
        self.temperature.as_ref()
    }

    /// The currently accepted geometry, including initial area projection.
    pub fn design(&self) -> &PlateWithHoles {
        &self.design
    }

    /// Accepted transition records, in execution order.
    pub fn iterations(&self) -> &[IterRecord] {
        &self.iterations
    }

    /// Advance once, or return false once the declared iteration count is reached.
    pub fn advance(&mut self) -> Result<bool, fs_cutfem::CutFemError> {
        self.advance_controlled(|| true)
            .map(|outcome| outcome == StudyAdvance::Advanced)
    }

    /// Advance transactionally while the caller permits more work.
    ///
    /// The callback is checked before assembly, between state-solve/goal/DWR
    /// phases, for each hole's gradient, between Armijo trials, and immediately
    /// before committing the transition. False returns `Interrupted` without
    /// changing either the accepted geometry or any trace record. The same
    /// runner can be retried when resources become available again.
    ///
    /// Individual assembly, linear solves and DWR estimation remain synchronous:
    /// this is phase-boundary cancellation, not an intra-kernel latency claim.
    pub fn advance_controlled(
        &mut self,
        mut keep_going: impl FnMut() -> bool,
    ) -> Result<StudyAdvance, fs_cutfem::CutFemError> {
        let iter = self.iterations.len();
        if iter == self.config.steps {
            return Ok(StudyAdvance::Complete);
        }
        let design = &self.design;
        let config = &self.config;
        let mut pending = None;
        let (j, grads, cert, iters, cut_cell_count) = if let Some(grade) = &self.accepted_grade {
            if !keep_going() {
                return Ok(StudyAdvance::Interrupted);
            }
            grade.clone()
        } else {
            let capture = self.capture_temperature.then_some(FieldCapture {
                max_compliance: f64::INFINITY,
                output: &mut pending,
            });
            let Some(grade) = solve_and_grade_controlled(
                design,
                config.level,
                self.source,
                capture,
                &mut keep_going,
            )?
            else {
                return Ok(StudyAdvance::Interrupted);
            };
            grade
        };
        let Some(AcceptedDesign {
            design: next_design,
            grade,
            step: accepted_step,
            backtracks,
        }) = armijo_with_source(
            design,
            config,
            j,
            &grads,
            cert,
            iters,
            cut_cell_count,
            self.source,
            self.capture_temperature.then_some(&mut pending),
            &mut keep_going,
        )?
        else {
            return Ok(StudyAdvance::Interrupted);
        };
        if !keep_going() {
            return Ok(StudyAdvance::Interrupted);
        }
        let (accepted_compliance, _, accepted_cert, accepted_solver_iters, accepted_cut_cell_count) =
            grade;
        let color = certificate_color(cert);
        let accepted_color = certificate_color(accepted_cert);
        let gradient_norm = grads
            .iter()
            .map(|gradient| gradient * gradient)
            .sum::<f64>()
            .sqrt();
        self.iterations.push(IterRecord {
            iter,
            compliance: j,
            area: design.area(),
            volume: design.area(),
            radii: design.radii.clone(),
            accepted_radii: next_design.radii.clone(),
            accepted_compliance,
            accepted_cert_geometry: accepted_cert[0],
            accepted_cert_dwr: accepted_cert[1],
            accepted_cert_algebraic: accepted_cert[2],
            accepted_color,
            accepted_solver_iters,
            accepted_cut_cell_count,
            gradient: grads,
            gradient_norm,
            cert_geometry: cert[0],
            cert_dwr: cert[1],
            dwr_estimate: cert[1],
            cert_algebraic: cert[2],
            color,
            solver_iters: iters,
            cut_cell_count,
            accepted_step,
            backtracks,
        });
        self.design = next_design;
        self.accepted_grade = Some(grade);
        if pending.is_some() {
            self.temperature = pending;
        }
        Ok(StudyAdvance::Advanced)
    }

    /// Snapshot the exact accepted trace. No solve or area re-projection occurs.
    pub fn report(&self) -> StudyReport {
        let mut trace_hash = canonical_trace_hash(&self.iterations, &self.design, &self.config);
        if self.source != ThermalSource::UNIT {
            let mut bytes = b"fs-marquee-affine-source-trace-v1\0".to_vec();
            bytes.extend_from_slice(trace_hash.as_bytes());
            append_f64(&mut bytes, self.source.constant);
            append_f64(&mut bytes, self.source.x_slope);
            append_f64(&mut bytes, self.source.y_slope);
            trace_hash = hash_bytes(&bytes).to_hex();
        }
        StudyReport {
            trace_hash,
            iterations: self.iterations.clone(),
            design: self.design.clone(),
        }
    }
}

fn append_usize(bytes: &mut Vec<u8>, value: usize) {
    bytes.extend_from_slice(
        &u64::try_from(value)
            .expect("a Rust allocation length fits u64")
            .to_le_bytes(),
    );
}

fn append_f64(bytes: &mut Vec<u8>, value: f64) {
    bytes.extend_from_slice(&value.to_bits().to_le_bytes());
}

fn append_f64_slice(bytes: &mut Vec<u8>, values: &[f64]) {
    append_usize(bytes, values.len());
    for value in values {
        append_f64(bytes, *value);
    }
}

fn color_rank_tag(rank: ColorRank) -> u8 {
    match rank {
        ColorRank::Estimated => 0,
        ColorRank::Validated => 1,
        ColorRank::Verified => 2,
    }
}

/// Canonical replay identity for every recorded solve/acceptance transition
/// and the final retained geometry. Floats are committed by IEEE bits, and
/// colors use their versioned canonical payload bytes.
fn canonical_trace_hash(
    iterations: &[IterRecord],
    design: &PlateWithHoles,
    config: &StudyConfig,
) -> String {
    let mut bytes = b"fs-marquee-study-trace-v3\0".to_vec();
    bytes.extend_from_slice(&config.level.to_le_bytes());
    append_usize(&mut bytes, config.steps);
    append_f64(&mut bytes, config.step_size);
    append_f64(&mut bytes, config.area_target);
    append_f64(&mut bytes, config.r_min);
    append_f64(&mut bytes, config.r_max);
    append_usize(&mut bytes, iterations.len());
    for record in iterations {
        append_usize(&mut bytes, record.iter);
        append_f64(&mut bytes, record.compliance);
        append_f64(&mut bytes, record.area);
        append_f64(&mut bytes, record.volume);
        append_f64_slice(&mut bytes, &record.radii);
        append_f64_slice(&mut bytes, &record.accepted_radii);
        append_f64(&mut bytes, record.accepted_compliance);
        append_f64(&mut bytes, record.accepted_cert_geometry);
        append_f64(&mut bytes, record.accepted_cert_dwr);
        append_f64(&mut bytes, record.accepted_cert_algebraic);
        bytes.push(color_rank_tag(record.accepted_color.rank()));
        let accepted_color = record.accepted_color.canonical_bytes();
        append_usize(&mut bytes, accepted_color.len());
        bytes.extend_from_slice(&accepted_color);
        append_usize(&mut bytes, record.accepted_solver_iters);
        append_usize(&mut bytes, record.accepted_cut_cell_count);
        append_f64_slice(&mut bytes, &record.gradient);
        append_f64(&mut bytes, record.gradient_norm);
        append_f64(&mut bytes, record.cert_geometry);
        append_f64(&mut bytes, record.cert_dwr);
        append_f64(&mut bytes, record.dwr_estimate);
        append_f64(&mut bytes, record.cert_algebraic);
        bytes.push(color_rank_tag(record.color.rank()));
        let color = record.color.canonical_bytes();
        append_usize(&mut bytes, color.len());
        bytes.extend_from_slice(&color);
        append_usize(&mut bytes, record.solver_iters);
        append_usize(&mut bytes, record.cut_cell_count);
        append_f64(&mut bytes, record.accepted_step);
        append_usize(&mut bytes, record.backtracks);
    }
    append_usize(&mut bytes, design.centers.len());
    for center in &design.centers {
        append_f64(&mut bytes, center[0]);
        append_f64(&mut bytes, center[1]);
    }
    append_f64_slice(&mut bytes, &design.radii);
    hash_bytes(&bytes).to_hex()
}

#[cfg(test)]
mod controlled_tests {
    use super::*;

    fn runner(steps: usize) -> StudyRunner {
        let design = PlateWithHoles {
            centers: vec![[0.3, 0.5], [0.7, 0.5]],
            radii: vec![0.12, 0.18],
        };
        let config = StudyConfig {
            level: 4,
            steps,
            step_size: 1.0,
            area_target: design.area(),
            r_min: 0.08,
            r_max: 0.20,
        };
        StudyRunner::new(design, config).expect("admitted smoke fixture")
    }

    #[test]
    fn g5_reusing_accepted_grades_matches_fresh_affine_solves() {
        let initial = runner(3);
        let source = ThermalSource {
            constant: 1.0,
            x_slope: 0.4,
            y_slope: -0.1,
        };
        let mut study =
            StudyRunner::new_with_source(initial.design, initial.config, source).unwrap();
        let mut fresh = study.clone();
        let mut polls = 0;
        let mut fresh_polls = 0;
        for _ in 0..3 {
            fresh.accepted_grade = None;
            for (runner, counter) in [(&mut study, &mut polls), (&mut fresh, &mut fresh_polls)] {
                let outcome = runner
                    .advance_controlled(|| {
                        *counter += 1;
                        true
                    })
                    .unwrap();
                assert_eq!(outcome, StudyAdvance::Advanced);
            }
            assert_eq!(study.design(), fresh.design());
            assert_eq!(study.iterations(), fresh.iterations());
            assert_eq!(study.report().trace_hash, fresh.report().trace_hash);
        }
        assert!(study.iterations()[0].accepted_step > 0.0);
        assert!(polls < fresh_polls);
    }

    #[test]
    fn g3_temperature_map_matches_an_independent_accepted_design_solve() {
        let mut study = runner(2);
        let mut plain = study.clone();
        study.enable_temperature_map().unwrap();
        assert!(study.temperature_map().is_none());
        assert!(study.advance().unwrap());
        assert!(plain.advance().unwrap());
        assert!(plain.temperature_map().is_none());
        assert_eq!(study.report().trace_hash, plain.report().trace_hash);
        assert!(study.iterations()[0].accepted_step > 0.0);
        assert!(plain.enable_temperature_map().is_err());

        let grid = Quadtree::uniform(4);
        let space = fs_cutfem::Space::build(&grid, study.design(), fem_params(4)).unwrap();
        let sol = space.solve(&|_, _| 1.0, &|_, _| 0.0).unwrap();
        let field = study.temperature_map().unwrap();
        assert_eq!((field.side, field.samples.len()), (16, 256));
        assert!(field.samples.iter().any(Option::is_none));
        assert!(field.samples.iter().flatten().any(|&v| v > 0.0));
        for (k, sample) in field.samples.iter().enumerate() {
            let x = (k % 16) as f64 / 16.0 + 1.0 / 32.0;
            let y = (k / 16) as f64 / 16.0 + 1.0 / 32.0;
            if study.design().value([x, y]) >= 0.0 {
                assert_eq!(*sample, None);
            } else {
                assert_eq!(
                    space.sample_scalar(&sol.nodal, [x, y]).unwrap(),
                    ScalarSample::Active(sample.unwrap())
                );
            }
        }
    }

    #[test]
    fn g5_stationary_design_keeps_its_field_across_steps() {
        let mut study = runner(2);
        study.config.step_size = 0.0;
        study.enable_temperature_map().unwrap();
        assert!(study.advance().unwrap());
        let first = study.temperature_map().unwrap().clone();
        assert!(study.advance().unwrap());
        assert_eq!(study.temperature_map(), Some(&first));
    }

    #[test]
    fn interruption_before_work_preserves_the_initial_checkpoint() {
        let mut study = runner(1);
        let before = study.report();
        assert_eq!(
            study.advance_controlled(|| false).unwrap(),
            StudyAdvance::Interrupted
        );
        let after = study.report();
        assert_eq!(after.design, before.design);
        assert_eq!(after.iterations, before.iterations);
        assert_eq!(after.trace_hash, before.trace_hash);
    }

    #[test]
    fn interruption_after_state_solve_can_resume_bit_exactly() {
        let mut study = runner(1);
        let before = study.report();
        let mut polls = 0;
        assert_eq!(
            study.advance_controlled(|| {
                polls += 1;
                polls < 3
            }).unwrap(),
            StudyAdvance::Interrupted
        );
        assert_eq!(polls, 3, "stop after the state solve, before DWR work");
        assert_eq!(study.report().trace_hash, before.trace_hash);
        assert_eq!(study.design(), &before.design);
        assert!(study.iterations().is_empty());
        assert!(study.advance().unwrap());
        let mut uninterrupted = runner(1);
        assert!(uninterrupted.advance().unwrap());
        assert_eq!(study.report().trace_hash, uninterrupted.report().trace_hash);
        assert_eq!(study.iterations(), uninterrupted.iterations());
        assert_eq!(study.design(), uninterrupted.design());
    }

    #[test]
    fn interruption_at_commit_preserves_an_accepted_prefix() {
        let mut study = runner(2);
        study.enable_temperature_map().unwrap();
        assert!(study.advance().unwrap());
        let before = study.report();
        let before_field = study.temperature_map().unwrap().clone();
        let mut reference = study.clone();
        let mut poll_count = 0;
        assert_eq!(
            reference.advance_controlled(|| {
                poll_count += 1;
                true
            }).unwrap(),
            StudyAdvance::Advanced
        );
        let mut polls = 0;
        assert_eq!(
            study.advance_controlled(|| {
                polls += 1;
                polls < poll_count
            }).unwrap(),
            StudyAdvance::Interrupted
        );
        assert_eq!(study.report().trace_hash, before.trace_hash);
        assert_eq!(study.iterations(), before.iterations.as_slice());
        assert_eq!(study.design(), &before.design);
        assert_eq!(study.temperature_map(), Some(&before_field));
        assert!(study.advance().unwrap());
        assert_eq!(study.report().trace_hash, reference.report().trace_hash);
        assert_eq!(study.temperature_map(), reference.temperature_map());
    }

    #[test]
    fn completed_study_does_not_request_more_work() {
        let mut study = runner(0);
        assert_eq!(
            study.advance_controlled(|| panic!("completed study must not poll")).unwrap(),
            StudyAdvance::Complete
        );
        assert!(!study.advance().unwrap());
    }
}
