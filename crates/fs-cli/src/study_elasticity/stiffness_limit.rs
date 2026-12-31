//! How good the finished design is.
//!
//! Two things are stated. One is a limit that no layout of the same area can
//! beat. It travels in the study's evidence package as a claim that carries its
//! own proof, so the package checker recomputes it without this program.
//!
//! The other is the compliance of the design itself. The study's own grid makes
//! thin members look too stiff, and so does every finer one, only less. The same
//! shape is therefore solved on two finer grids, and what the finest still
//! misses is read off the trend. That is an estimate with a margin, not a bound.
//!
//! Beside it stands the geometry term: proved bounds on the area of the shape
//! itself, and how far at most the area the solver integrated lies from it.
//!
//! The width of the narrowest member is measured on the finished shape too. It
//! says whether the part can be made, and whether the grid resolves it at all.

use super::*;
use fs_checker::ComplianceLimit;
use fs_package::Claim;
use fs_topols::evaluated::{SOLVER_TOL, evaluate_compliance_design_controlled};
use std::ops::ControlFlow;

/// Finest lattice the package checker accepts for the limit's displacement.
const FINEST_LIMIT_LEVEL: u32 = fs_checker::MAX_COMPLIANCE_LIMIT_CELLS.ilog2();
/// Grids the design is solved on after its own, each twice as fine.
const FINER_GRIDS: u32 = 2;
/// Solver iterations between two looks at the clock.
const POLL_ITERATIONS: usize = 64;
/// Linear elements gain at most a factor of four from a grid twice as fine.
const BEST_GRID_RATIO: f64 = 0.25;
/// Largest ratio of two steps that is continued. At 4/5 the steps still to come
/// add up to four times the last one; beyond that nearly all of the estimate
/// would be steps that no grid has shown.
const WORST_GRID_RATIO: f64 = 0.8;
/// Finest pieces per side (as a power of two) of the enclosure of the shape's
/// own material area: 65,536, pieces of 1/65,536 of the design box's side.
const GEOMETRY_LEVEL: u32 = 16;
/// Relative rounding of the solver's area sum: a gap below it between the
/// integrated area and an exactly known shape area (a full plate) counts as none.
const AREA_ROUNDING: f64 = 1e-12;
/// A member's width is measured to a tenth of a cell of the study's grid.
const WIDTH_RESOLUTION_CELLS: f64 = 0.1;

/// What a finished single-load study says about its design.
pub(super) struct Quality {
    limit: std::result::Result<Limit, String>,
    design: Design,
    geometry: Geometry,
    member: Option<Member>,
}

/// The shape the study's grid integrates against the shape itself.
struct Geometry {
    /// Material area the solver integrated on the study's own grid.
    integrated: f64,
    /// Proved lower and upper bounds on the area of the shape itself.
    enclosed: (f64, f64),
}

impl Geometry {
    fn of(phi: &GridSdf, integrated: f64) -> Self {
        let halvings = GEOMETRY_LEVEL.saturating_sub(phi.n().ilog2());
        Geometry {
            integrated,
            enclosed: phi.material_area_enclosure(halvings),
        }
    }

    /// At most this far is the integrated area from the area of the shape.
    fn error(&self) -> f64 {
        let (lo, hi) = self.enclosed;
        let error = (self.integrated - lo).max(hi - self.integrated);
        if error <= AREA_ROUNDING * hi.max(self.integrated) {
            0.0
        } else {
            error
        }
    }

    fn sentence(&self) -> String {
        let (lo, hi) = self.enclosed;
        format!(
            "The solver integrated {} m² of material; the shape itself has between {} and {} m², so the integrated area is off by at most {} m².",
            near(self.integrated),
            low(lo),
            up(hi),
            high(self.error())
        )
    }
}

/// The narrowest member of the design, in metres.
struct Member {
    width: f64,
    at: [f64; 2],
    /// Side of a cell of the study's grid.
    cell: f64,
    /// The smallest width the study allows, if it states one.
    stated: Option<f64>,
}

struct Limit {
    claim: Claim,
    /// No layout of `area` has a compliance below this.
    lower: f64,
    area: f64,
}

struct Design {
    /// Cells per side and the compliance found there, coarsest first.
    grids: Vec<(usize, f64)>,
    /// Why a finer grid gave no value, if one did not.
    stopped: Option<String>,
}

/// Assess a finished single-load design within `seconds`; `None` for any other
/// study. `design` is its compliance and area on the study's own grid.
pub(super) fn assess(
    spec: &ElasticitySpec,
    phi: &GridSdf,
    status: &str,
    design: Option<(f64, f64)>,
    seconds: f64,
) -> Option<Quality> {
    let one_load = spec
        .projected
        .as_ref()
        .is_none_or(|controls| controls.one_load());
    let finished = matches!(
        status,
        "completed" | "constraint-unmet" | "no-feasible-descent" | "mesh-unresolved"
    );
    let (compliance, area) = design.filter(|_| one_load && finished)?;
    let started = Instant::now();
    let geometry = Geometry::of(phi, area);
    let limit = limit(spec, phi, area);
    let design = refine(
        spec,
        phi,
        compliance,
        seconds - started.elapsed().as_secs_f64(),
    );
    let member = Member::measure(spec, phi);
    Some(Quality {
        limit,
        design,
        geometry,
        member,
    })
}

impl Member {
    /// Measured from outline points on the study's lattice and on one twice as
    /// fine. `None` for a shape without a member, such as the full plate.
    fn measure(spec: &ElasticitySpec, phi: &GridSdf) -> Option<Self> {
        let (width, at) = [1, 2]
            .into_iter()
            .filter_map(|refine| fs_topols::narrowest_member(phi, refine))
            .min_by(|a, b| a.0.total_cmp(&b.0))?;
        Some(Self {
            width,
            at,
            cell: phi.h(),
            stated: spec.min_member_width_m,
        })
    }

    fn cells(&self) -> f64 {
        self.width / self.cell
    }

    fn meets_the_stated_width(&self) -> Option<bool> {
        self.stated
            .map(|stated| self.width >= stated - WIDTH_RESOLUTION_CELLS * self.cell)
    }
}

fn own_settings(spec: &ElasticitySpec, phi: &GridSdf) -> OptimizeSettings {
    OptimizeSettings {
        level: phi.n().ilog2(),
        member_width: None,
        ..settings(spec, 0)
    }
}

fn limit(spec: &ElasticitySpec, phi: &GridSdf, area: f64) -> std::result::Result<Limit, String> {
    let own = own_settings(spec, phi);
    // Quadrature may put a full plate a rounding error above the whole square.
    let area = area.min(1.0);
    let field = fs_topols::limit_field(
        fixture(spec),
        OptimizeSettings {
            level: own.level.min(FINEST_LIMIT_LEVEL),
            ..own
        },
        area,
    )
    .map_err(|error| format!("{error:?}"))?;
    let (e, nu) = (spec.youngs_pa, spec.poisson);
    let claim = ComplianceLimit {
        lame_lambda: e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)),
        lame_mu: e / (2.0 * (1.0 + nu)),
        traction: spec.load_traction_pa,
        band: spec.load_band,
        area,
        threshold: field.threshold,
        displacement: &field.displacement,
    }
    .claim("compliance-lower-limit")?;
    let (lower, _) = claim
        .declared_verified_interval_unverified()
        .expect("a limit claim carries an interval");
    Ok(Limit { claim, lower, area })
}

/// Solve the unchanged shape on finer grids until `seconds` have passed.
fn refine(spec: &ElasticitySpec, phi: &GridSdf, compliance: f64, seconds: f64) -> Design {
    let own = own_settings(spec, phi);
    let started = Instant::now();
    let mut design = Design {
        grids: vec![(phi.n(), compliance)],
        stopped: None,
    };
    for finer in 1..=FINER_GRIDS {
        // Bilinear in each cell, so every finer lattice holds the same shape.
        let cells = phi.n() << finer;
        let shape = GridSdf::from_fn(cells, &|x, y| phi.value_at([x, y]));
        let solved = evaluate_compliance_design_controlled(
            &shape,
            fixture(spec),
            OptimizeSettings {
                level: own.level + finer,
                ..own
            },
            POLL_ITERATIONS,
            |_| {
                if started.elapsed().as_secs_f64() < seconds {
                    ControlFlow::Continue(())
                } else {
                    ControlFlow::Break(())
                }
            },
        );
        match solved {
            Ok(ControlFlow::Continue(state)) => design.grids.push((cells, state.compliance)),
            Ok(ControlFlow::Break(())) => {
                design.stopped = Some(format!(
                    "The study's wall time ran out on the grid of {cells} cells per side."
                ));
                break;
            }
            Err(error) => {
                design.stopped = Some(format!(
                    "The grid of {cells} cells per side was refused: {error:?}."
                ));
                break;
            }
        }
    }
    design
}

/// The compliance on ever finer grids, and how far off that may be. With `r`
/// the ratio of the last two steps, the steps still to come add up to
/// `r / (1 - r)` times the last one; the margin is that whole amount, so its
/// near end is the value of the finest grid. `None` without three grids whose
/// steps go in one direction and shrink to [`WORST_GRID_RATIO`] or less.
fn extrapolated(grids: &[(usize, f64)]) -> Option<(f64, f64)> {
    let &[.., (_, coarse), (_, middle), (_, fine)] = grids else {
        return None;
    };
    let last = fine - middle;
    let ratio = last / (middle - coarse);
    if !(ratio > 0.0 && ratio <= WORST_GRID_RATIO) {
        return None;
    }
    let ratio = ratio.max(BEST_GRID_RATIO);
    let rest = last * ratio / (1.0 - ratio);
    Some((fine + rest, rest.abs()))
}

/// `value` with `digits` significant digits, rounded by `round`.
fn significant(value: f64, digits: i32, round: fn(f64) -> f64) -> f64 {
    if value == 0.0 || !value.is_finite() {
        return value;
    }
    #[allow(clippy::cast_possible_truncation)]
    let places = digits - 1 - value.abs().log10().floor() as i32;
    let scale = fs_math::det::powi(10.0, places.abs());
    if places >= 0 {
        round(value * scale) / scale
    } else {
        round(value / scale) * scale
    }
}

/// A limit rounded down, a compliance to the nearest digit and a margin rounded
/// up, so that none of them flatters the design.
fn low(value: f64) -> f64 {
    significant(value, 5, f64::floor)
}
fn near(value: f64) -> f64 {
    significant(value, 5, f64::round)
}
fn high(value: f64) -> f64 {
    significant(value, 2, f64::ceil)
}
fn up(value: f64) -> f64 {
    significant(value, 5, f64::ceil)
}

fn listed(items: impl Iterator<Item = String>) -> String {
    let items: Vec<String> = items.collect();
    match items.split_last() {
        Some((last, [])) => last.clone(),
        Some((last, rest)) => format!("{} and {last}", rest.join(", ")),
        None => String::new(),
    }
}

impl Design {
    fn cells(&self) -> String {
        listed(self.grids.iter().map(|(cells, _)| cells.to_string()))
    }

    fn values(&self) -> String {
        listed(self.grids.iter().map(|(_, value)| near(*value).to_string()))
    }

    fn claim(&self, geometry: &Geometry) -> Option<Claim> {
        let (value, margin) = extrapolated(&self.grids)?;
        Some(Claim::estimated(
            "design-compliance",
            format!(
                "The compliance of this design is about {} J per metre of thickness, give or take {} J for the finite grids (discretization, cut cells and quadrature together). Read off the trend of {} J on grids of {} cells per side, each solved to a relative residual of at most {SOLVER_TOL:e}. {} Not covered: rounding, the material data, the load and the two-dimensional model.",
                near(value),
                high(margin),
                self.values(),
                self.cells(),
                geometry.sentence(),
            ),
            "three-grid-trend",
            margin,
        ))
    }
}

impl Quality {
    /// The claims this assessment adds to the study's evidence package.
    pub(super) fn claims(&self) -> impl Iterator<Item = Claim> {
        let limit = self.limit.as_ref().ok().map(|limit| limit.claim.clone());
        limit.into_iter().chain(self.design.claim(&self.geometry))
    }

    /// How far above the limit the design is, in percent, from and to.
    fn above_limit(&self) -> Option<(f64, f64)> {
        let lower = self.limit.as_ref().ok()?.lower;
        let (value, margin) = extrapolated(&self.design.grids)?;
        let above = |compliance: f64| 100.0 * (compliance / lower - 1.0);
        Some((above(value - margin), above(value + margin)))
    }
}

/// The assessment as further members of a JSON object; empty without one.
pub(super) fn json(quality: Option<&Quality>) -> String {
    let Some(quality) = quality else {
        return String::new();
    };
    let limit = match &quality.limit {
        Ok(limit) => format!(
            "\"lower_limit_j\":{:.17e},\"material_area_m2\":{:.17e},\"checked_by\":{}",
            limit.lower,
            limit.area,
            quoted(fs_checker::COMPLIANCE_LIMIT_FAMILY)
        ),
        Err(reason) => format!("\"refused\":{}", quoted(reason)),
    };
    let grids = quality
        .design
        .grids
        .iter()
        .map(|(cells, value)| {
            format!("{{\"cells_per_side\":{cells},\"compliance_j\":{value:.17e}}}")
        })
        .collect::<Vec<_>>()
        .join(",");
    let (estimate, margin) = extrapolated(&quality.design.grids).map_or_else(
        || ("null".to_string(), "\"NO-DATA\"".to_string()),
        |(value, margin)| (format!("{value:.17e}"), format!("{margin:.17e}")),
    );
    let above = quality.above_limit().map_or_else(
        || "null".to_string(),
        |(from, to)| format!("{{\"from\":{from:.6e},\"to\":{to:.6e}}}"),
    );
    let geometry = &quality.geometry;
    let geometry = format!(
        "{{\"integrated_material_area_m2\":{:.17e},\"material_area_from_m2\":{:.17e},\"material_area_to_m2\":{:.17e},\"material_area_error_at_most_m2\":{:.17e},\"pieces_per_side\":{}}}",
        geometry.integrated,
        geometry.enclosed.0,
        geometry.enclosed.1,
        geometry.error(),
        1_u64 << GEOMETRY_LEVEL
    );
    let member = quality.member.as_ref().map_or_else(
        || "null".to_string(),
        |member| {
            format!(
                "{{\"width_m\":{:.6e},\"at_m\":[{:.6e},{:.6e}],\"cells\":{:.3e},\"resolution_m\":{:.6e},\"stated_minimum_m\":{},\"meets_stated_minimum\":{}}}",
                member.width,
                member.at[0],
                member.at[1],
                member.cells(),
                WIDTH_RESOLUTION_CELLS * member.cell,
                member
                    .stated
                    .map_or("null".to_string(), |stated| format!("{stated:.17e}")),
                member
                    .meets_the_stated_width()
                    .map_or("null".to_string(), |met| met.to_string()),
            )
        },
    );
    format!(
        ",\"narrowest_member\":{member},\"compliance_limit\":{{{limit}}},\"design_compliance\":{{\"estimate_j\":{estimate},\"error_terms\":{{\"discretization_cut_cells_and_quadrature_j\":{margin},\"geometry\":{geometry},\"quadrature\":\"in discretization_cut_cells_and_quadrature_j\",\"solver_relative_residual_at_most\":{SOLVER_TOL:e},\"rounding\":\"NO-DATA\",\"material_data\":\"NO-DATA\",\"load\":\"NO-DATA\",\"two_dimensional_model\":\"NO-DATA\"}},\"grids\":[{grids}],\"stopped\":{},\"above_limit_percent\":{above}}}",
        quality
            .design
            .stopped
            .as_deref()
            .map_or("null".to_string(), quoted)
    )
}

pub(super) fn html(quality: Option<&Quality>) -> String {
    let Some(quality) = quality else {
        return String::new();
    };
    let design = &quality.design;
    let (values, cells) = (design.values(), design.cells());
    let mut out = String::from("<h2>How good is this design?</h2>");
    let _ = match extrapolated(&design.grids) {
        Some((value, margin)) => write!(
            out,
            "<p>Its compliance is about {} J, give or take {} J. This is an estimate: grids of {cells} cells per side gave {values} J, and the rest is read off that trend.</p>",
            near(value),
            high(margin)
        ),
        None => write!(
            out,
            "<p>How far its compliance is from the exact value is not known. Solved with {cells} cells per side it is {values} J, and a coarse grid usually makes a design look too stiff. {}</p>",
            design
                .stopped
                .as_deref()
                .unwrap_or("These values follow no trend that could be continued.")
        ),
    };
    let _ = match &quality.limit {
        Ok(limit) => write!(
            out,
            "<p>No layout of {:.4} m² of this material can carry this load with a compliance below {} J. ",
            limit.area,
            low(limit.lower)
        ),
        Err(_) => write!(
            out,
            "<p>How much stiffer a layout of this area could be is not known: the limit was refused. The retained JSON gives the reason."
        ),
    };
    if let Some((from, to)) = quality.above_limit() {
        let _ = write!(
            out,
            "This design is {:.1} to {:.1} % above that limit. ",
            (from * 10.0).floor() / 10.0,
            (to * 10.0).ceil() / 10.0
        );
    }
    if quality.limit.is_ok() {
        out.push_str("The limit is proved for the exact two-dimensional problem, and the evidence package carries the proof.");
    }
    let _ = write!(
        out,
        "</p><p>The margin covers the grid: discretization, cut cells and quadrature together. Quadrature is not separated from the rest because each finer grid also cuts its cells finer. Every solve ended with a relative residual of at most {SOLVER_TOL:e}. There is no data on rounding, the material data, the load or the two-dimensional model.</p><p>Geometry: {} The shape's bounds count pieces of 1/{} of the design box's side that are certainly material, and add those its boundary crosses.</p>",
        quality.geometry.sentence(),
        1_u64 << GEOMETRY_LEVEL
    );
    if let Some(member) = &quality.member {
        let verdict = match (member.stated, member.meets_the_stated_width()) {
            (Some(stated), Some(true)) => {
                format!(" The study asks for at least {stated} m, and the design keeps to it.")
            }
            (Some(stated), _) => format!(
                " The study asks for at least {stated} m: the design does NOT keep to it."
            ),
            _ if member.cells() < 2.0 => " That is too thin for this grid to show how it carries load. State <code>:min-member-width-m</code> under <code>constraints</code> to keep members wider.".to_string(),
            _ => String::new(),
        };
        let _ = write!(
            out,
            "<p>Its narrowest member is {} m wide ({:.1} cells of the study's grid), near ({:.2}, {:.2}) m.{verdict}</p>",
            significant(member.width, 3, f64::round),
            member.cells(),
            member.at[0],
            member.at[1],
        );
    }
    out
}

/// The assessment in a study receipt as `key=value` lines; empty without one.
pub(super) fn text(receipt: &str) -> String {
    let Ok(value) = JsonValue::parse(receipt) else {
        return String::new();
    };
    let read = |path: &[&str]| value.path(path).and_then(JsonValue::as_f64);
    let mut out = String::new();
    if let Some(limit) = read(&["compliance_limit", "lower_limit_j"]) {
        let _ = writeln!(out, "compliance_limit_j={}", low(limit));
    }
    if let (Some(value), Some(margin)) = (
        read(&["design_compliance", "estimate_j"]),
        read(&[
            "design_compliance",
            "error_terms",
            "discretization_cut_cells_and_quadrature_j",
        ]),
    ) {
        let _ = writeln!(
            out,
            "design_compliance_j={}\ndesign_compliance_margin_j={}",
            near(value),
            high(margin)
        );
    }
    if let (Some(width), Some(cells)) = (
        read(&["narrowest_member", "width_m"]),
        read(&["narrowest_member", "cells"]),
    ) {
        let _ = writeln!(
            out,
            "narrowest_member_m={}\nnarrowest_member_cells={cells:.1}",
            significant(width, 3, f64::round)
        );
    }
    if let Some(stated) = read(&["narrowest_member", "stated_minimum_m"]) {
        let _ = writeln!(out, "min_member_width_m={stated}");
    }
    let above = |end| read(&["design_compliance", "above_limit_percent", end]);
    if let (Some(from), Some(to)) = (above("from"), above("to")) {
        let _ = writeln!(
            out,
            "above_limit_percent={:.1}..{:.1}",
            (from * 10.0).floor() / 10.0,
            (to * 10.0).ceil() / 10.0
        );
    }
    out
}

/// The assessment in a study report for a reader: the design's compliance off the finer grids, and how far it is from the
/// lower limit. Each is `None` where the report has no such number.
pub(crate) fn words(report: &JsonValue) -> [Option<String>; 2] {
    let read = |path: &[&str]| report.path(path).and_then(JsonValue::as_f64);
    let design = |key| read(&["design_compliance", key]);
    let margin = read(&[
        "design_compliance",
        "error_terms",
        "discretization_cut_cells_and_quadrature_j",
    ]);
    let compliance = design("estimate_j").zip(margin).map(|(value, margin)| {
        format!(
            "compliance about {} J, give or take {} J, by the trend of finer grids",
            near(value),
            high(margin)
        )
    });
    let above = |end| read(&["design_compliance", "above_limit_percent", end]);
    let limit = read(&["compliance_limit", "lower_limit_j"]).map(|limit| {
        let proved = format!(
            "no shape with this much material can get below {} J under this load, proved for the flat problem",
            low(limit)
        );
        match above("from").zip(above("to")) {
            Some((from, to)) => format!(
                "{proved}; this one is {:.0} to {:.0} % above that",
                from.floor(),
                to.ceil()
            ),
            None => proved,
        }
    });
    [compliance, limit]
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/marquee/bracket-2d.fsim"
    ));

    fn study(level: u32, steps: usize) -> ElasticitySpec {
        let mut spec = parse(FIXTURE).unwrap();
        spec.base.physics.as_mut().unwrap().mesh_level = level;
        spec.steps = steps;
        spec
    }

    fn solve(spec: &ElasticitySpec, phi: &GridSdf) -> (f64, f64) {
        let own = own_settings(spec, phi);
        let state = fs_topols::evaluate_compliance_design(phi, fixture(spec), own).unwrap();
        (state.compliance, state.volume)
    }

    fn bar(cells: usize, half: f64) -> GridSdf {
        GridSdf::from_fn(cells, &move |_, y: f64| (y - 0.5).abs() - half)
    }

    #[test]
    fn the_limit_for_its_own_area_is_below_every_design() {
        let spec = study(4, 6);
        let mut designs = vec![(
            "solid plate".to_string(),
            GridSdf::from_fn(16, &|_, _| -1.0),
        )];
        for half in [0.15, 0.22, 0.3, 0.4] {
            designs.push((format!("bar of half height {half}"), bar(16, half)));
        }
        for steps in 0..=spec.steps {
            let mut phi = initial_phi(&spec);
            optimize_compliance(&mut phi, fixture(&spec), settings(&spec, steps)).unwrap();
            designs.push((format!("study after {steps} steps"), phi));
        }
        let mut nearest = f64::INFINITY;
        for (name, phi) in designs {
            // A coarse grid makes a design look too stiff, so its own is the
            // strictest comparison.
            let (compliance, area) = solve(&spec, &phi);
            let lower = limit(&spec, &phi, area).unwrap().lower;
            println!(
                "{{\"design\":{name:?},\"compliance\":{compliance},\"area\":{area},\"limit\":{lower}}}"
            );
            assert!(
                lower > 0.0 && lower <= compliance,
                "{name}: limit {lower} above {compliance}"
            );
            nearest = nearest.min(compliance / lower);
        }
        // The solid plate is the stiffest layout of its area, so there the
        // limit has to be nearly reached.
        assert!(nearest < 1.07, "the limit is loose everywhere: {nearest}");
    }

    /// Proved ends for the exact compliance of six shapes, from a separate
    /// program: a displacement gives the lower one, a stress field in
    /// equilibrium the upper one. The grid values are this program's.
    #[test]
    fn the_margin_reaches_the_proved_range_of_the_exact_compliance() {
        for (name, grids, proved) in [
            (
                "solid plate, 16",
                [6.111_438, 6.165_608, 6.183_828],
                [6.1924, 6.1930],
            ),
            (
                "solid plate, 32",
                [6.165_608, 6.183_828, 6.189_838],
                [6.1924, 6.1930],
            ),
            (
                "starting plate, 16",
                [6.943_396, 7.461_041, 7.826_915],
                [7.9604, 8.1790],
            ),
            (
                "starting plate, 32",
                [7.529_653, 7.914_048, 8.042_909],
                [8.0577, 8.2768],
            ),
            (
                "square frame, 16",
                [17.018_321, 21.385_672, 23.032_944],
                [23.4478, 24.5384],
            ),
            (
                "finished bracket, 32",
                [11.954, 12.386, 12.669],
                [12.8339, 13.1848],
            ),
        ] {
            let (value, margin) =
                extrapolated(&[(1, grids[0]), (2, grids[1]), (4, grids[2])]).unwrap();
            assert!(
                value - margin <= proved[0] && proved[0] <= value + margin,
                "{name}: {value} give or take {margin} against {proved:?}"
            );
        }
        assert!(
            extrapolated(&[(1, 3.0), (2, 4.0)]).is_none(),
            "two grids show no trend"
        );
        assert!(
            extrapolated(&[(1, 3.0), (2, 4.0), (4, 3.5)]).is_none(),
            "back and forth"
        );
        assert!(
            extrapolated(&[(1, 3.0), (2, 4.0), (4, 5.5)]).is_none(),
            "growing steps"
        );
        // The bracket with members four cells wide: continued, it came to 33.8 J.
        assert!(
            extrapolated(&[(32, 12.261), (64, 12.431), (128, 12.600)]).is_none(),
            "steps that hardly shrink"
        );
        assert!(
            extrapolated(&[(1, 3.0), (2, 3.0), (4, 3.0)]).is_none(),
            "no steps"
        );
    }

    #[test]
    fn the_next_finer_grid_lands_inside_the_margin() {
        let spec = study(2, 1);
        for (name, phi) in [
            ("solid plate", GridSdf::from_fn(4, &|_, _| -1.0)),
            ("slim bar", bar(4, 0.22)),
            ("bar", bar(4, 0.3)),
        ] {
            let design = refine(&spec, &phi, solve(&spec, &phi).0, f64::INFINITY);
            assert_eq!(design.stopped, None, "{name}");
            let (value, margin) = extrapolated(&design.grids).unwrap();
            let next = GridSdf::from_fn(32, &|x, y| phi.value_at([x, y]));
            let (next, _) = solve(&spec, &next);
            assert!(
                (next - value).abs() <= margin,
                "{name}: {next} outside {value} give or take {margin}"
            );
        }
    }

    #[test]
    fn the_integrated_area_is_held_against_the_shape_itself() {
        let spec = study(4, 1);
        for (name, phi, exact) in [
            ("solid plate", GridSdf::from_fn(16, &|_, _| -1.0), Some(1.0)),
            ("bar", bar(16, 0.3), Some(0.6)),
            ("starting plate", initial_phi(&spec), None),
        ] {
            let (_, integrated) = solve(&spec, &phi);
            let geometry = Geometry::of(&phi, integrated);
            let (lo, hi) = geometry.enclosed;
            let error = geometry.error();
            println!(
                "{{\"shape\":{name:?},\"integrated\":{integrated},\"from\":{lo},\"to\":{hi},\"error\":{error}}}"
            );
            assert!(lo <= hi && hi - lo < 1e-3, "{name}: [{lo}, {hi}]");
            assert!(error < 1e-3, "{name}: {error}");
            if let Some(exact) = exact {
                // A straight boundary is integrated exactly, and the bound
                // then reaches no further than the shape's own range.
                assert!(lo <= exact && exact <= hi, "{name}");
                assert!(
                    (integrated - exact).abs() <= AREA_ROUNDING,
                    "{name}: {integrated}"
                );
                assert!(error <= hi - lo, "{name}: {error}");
            }
            let json = json(Some(&Quality {
                limit: Err("not asked".into()),
                design: Design {
                    grids: vec![(16, 1.0)],
                    stopped: None,
                },
                geometry,
                member: None,
            }));
            assert!(
                json.contains(&format!("\"material_area_error_at_most_m2\":{error:.17e}")),
                "{json}"
            );
        }
    }

    #[test]
    fn missing_answers_are_named_and_never_filled_in() {
        let spec = study(3, 1);
        let phi = initial_phi(&spec);
        for status in ["running", "cancelled", "budget-exhausted"] {
            assert!(assess(&spec, &phi, status, Some((1.0, 0.5)), 60.0).is_none());
        }
        assert!(assess(&spec, &phi, "completed", None, 60.0).is_none());

        let refused = assess(&spec, &phi, "completed", Some((1.0, 0.0)), 0.0);
        let refused = refused.as_ref();
        assert!(json(refused).contains("material area in (0, 1]"));
        assert!(
            json(refused).contains("\"discretization_cut_cells_and_quadrature_j\":\"NO-DATA\"")
        );
        assert!(json(refused).contains("wall time ran out on the grid of 16 cells"));
        assert!(
            html(refused).contains("the limit was refused")
                && html(refused).contains("wall time ran out")
        );
        assert_eq!(refused.unwrap().claims().count(), 0);
        let printed = text(&format!("{{\"a\":1{}}}", json(refused)));
        assert!(
            printed
                .lines()
                .all(|line| line.starts_with("narrowest_member_")),
            "{printed}"
        );
    }

    #[test]
    fn the_narrowest_member_is_measured_and_held_against_the_stated_width() {
        // A strip 0.2 m wide with a neck of 0.08 m.
        let neck = GridSdf::from_fn(32, &|x: f64, y: f64| {
            (y - 0.5).abs() - if (x - 0.5).abs() < 0.15 { 0.04 } else { 0.1 }
        });
        let mut spec = study(5, 1);
        let free = Member::measure(&spec, &neck).unwrap();
        assert!((free.width - 0.08).abs() < 0.1 / 32.0, "{}", free.width);
        assert!((free.at[0] - 0.5).abs() < 0.2);
        assert_eq!(free.meets_the_stated_width(), None);
        for (stated, met) in [(0.0625, true), (0.08, true), (0.125, false)] {
            spec.min_member_width_m = Some(stated);
            let member = Member::measure(&spec, &neck).unwrap();
            assert_eq!(member.meets_the_stated_width(), Some(met), "{stated}");
        }
        let quality = assess(&spec, &neck, "completed", Some((1.0, 0.2)), 0.0);
        let quality = quality.as_ref();
        assert!(html(quality).contains("does NOT keep to it"));
        let receipt = format!("{{\"a\":1{}}}", json(quality));
        assert!(receipt.contains("\"meets_stated_minimum\":false"));
        assert!(text(&receipt).contains("narrowest_member_m=0.08"));
        assert!(text(&receipt).contains("min_member_width_m=0.125"));
        assert!(
            Member::measure(&spec, &GridSdf::from_fn(8, &|_, _| -1.0)).is_none(),
            "the full plate has no member"
        );
    }

    #[test]
    fn printed_numbers_keep_their_digits_and_never_flatter() {
        assert_eq!(low(10.485_19).to_string(), "10.485");
        assert_eq!(low(4.234_19e-4).to_string(), "0.00042341");
        assert_eq!(low(1_234_567.0).to_string(), "1234500");
        assert_eq!(near(13.206_4).to_string(), "13.206");
        assert_eq!(high(0.531).to_string(), "0.54");
        assert_eq!(high(0.0).to_string(), "0");
    }
}
