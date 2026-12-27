//! Rounding of the hottest temperature where a film coefficient follows the wall.
//!
//! The adjoint of the final operator with its coefficient held still is not
//! the derivative of such a solve, so it bounds nothing here. The complete
//! pullback of the same field is: natural convection, with or without gray
//! radiation to surroundings of a fixed temperature. Where a fan's air stream
//! takes part as well, those pullbacks refuse and the term stays unmeasured.

use super::{
    ConductionProblem, Cx, ProjectSpec, RungSolved, ScalarField, SolveRefusal, ThermalBc, bad,
    finite, lower, natural_feedback, radiative_feedback, zeros,
};
use fs_conduction::roundoff::{NodalRoundoffBound, feedback_roundoff_bound, rounding_unit};
use fs_project::ThermalBoundaryCondition;

/// Rounded operations behind one coefficient besides the wall's mean: film
/// temperature, density, Rayleigh and Nusselt numbers with their roots and
/// powers, the radiative factor and the combined reference. Rounded up.
const LAW_OPERATIONS: usize = 256;

/// Bound the rounding error of `temperature[vertex]` of the published field.
pub(in crate::solve) fn bound(
    cx: &Cx<'_>,
    spec: &ProjectSpec,
    solved: &RungSolved,
    vertex: usize,
) -> Result<NodalRoundoffBound, SolveRefusal> {
    let data = solved
        .adjoint_data
        .as_ref()
        .ok_or_else(|| bad("final operator was not retained"))?;
    let mut goal = zeros(solved.mesh.vertex_count())?;
    *goal
        .get_mut(vertex)
        .ok_or_else(|| bad("the hottest vertex is not in the mesh"))? = 1.0;
    let pullback = if data.radiating_boundary.is_some() {
        radiative_feedback::pullback(cx, spec, solved, &goal)?.gradient
    } else {
        natural_feedback::pullback(cx, spec, solved, &goal)?.0
    };
    let problem = ConductionProblem {
        mesh: &solved.mesh,
        boundary: data.radiating_boundary.as_ref().unwrap_or(&data.boundary),
        material: &data.fallback,
        element_materials: Some(&data.materials),
        source: &data.source,
    };
    feedback_roundoff_bound(
        cx,
        problem,
        data.interfaces.as_ref(),
        &solved.solution.temperature,
        &pullback,
        coefficient_error(cx, spec, solved)?,
    )
    .map_err(lower)
}

/// The largest relative rounding error of a coefficient computed from the field.
///
/// The wall's mean `T` is a ratio of two sums of positive terms, at most six
/// operations per face. Natural convection takes less than the third root of
/// `|T - T_a| / T_film³`, and the difference loses the digits that `T` and
/// `T_a` share: `T / |T - T_a|` of the mean's error. The radiative factor
/// takes the third power of `T`. Both are covered by `3 + T / |T - T_a|`.
fn coefficient_error(
    cx: &Cx<'_>,
    spec: &ProjectSpec,
    solved: &RungSolved,
) -> Result<f64, SolveRefusal> {
    let data = solved
        .adjoint_data
        .as_ref()
        .ok_or_else(|| bad("final operator was not retained"))?;
    let setup = spec
        .cooling
        .as_ref()
        .and_then(|c| c.conduction.as_ref())
        .ok_or_else(|| bad("missing conduction setup"))?;
    let mut worst = 0.0_f64;
    for (region, name) in data.boundary.region_names().iter().enumerate() {
        let natural = setup.boundaries.iter().any(|row| {
            &row.target == name
                && matches!(
                    row.condition,
                    ThermalBoundaryCondition::NaturalConvection { .. }
                )
        });
        if !natural && !data.radiation_patches.iter().any(|p| p.region() == name) {
            continue;
        }
        let (mean, faces) = natural_feedback::wall_mean(cx, solved, &data.boundary, region)?;
        let lost = if natural {
            let ThermalBc::Robin {
                t_ref: ScalarField::Uniform(ambient),
                ..
            } = &data.boundary.conditions()[region]
            else {
                return Err(bad("natural convection needs its actual uniform Robin row"));
            };
            finite(mean.abs() / (mean - ambient).abs())?
        } else {
            0.0
        };
        let unit = rounding_unit(6 * faces + LAW_OPERATIONS).map_err(lower)?;
        worst = worst.max(finite(unit * (3.0 + lost))?);
    }
    Ok(worst)
}
