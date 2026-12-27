//! The hottest point of a solved part, between two guaranteed temperatures.
//! The verifier proves the limit from the physical operator's own dual fields;
//! this module supplies them and settles where the material data are valid.
use super::material_range::constant_extension;
use super::*;
use crate::{ConductivityModel, ElementMaterials, MaterialId, MaterialTable, TemperatureSpan};
pub use fs_verify::tet::{PeakBlocker, PeakBudget, PeakCertificate, PeakError, PeakHub, PeakLimit};
use std::collections::BTreeMap;

/// Work allowed to the dual solves and to the search over the heated surface.
#[derive(Debug, Clone, Copy)]
pub struct PeakConfig {
    pub dual: LinearConfig,
    pub residual_limits: GoalResidualLimits,
    pub peak: PeakBudget,
}

/// A guaranteed range for the hottest point of the whole assembly.
#[derive(Debug)]
pub struct PeakTemperature {
    /// `lower` and `upper` enclose the highest temperature of the continuum
    /// solution; `coldest` and `upper` enclose every temperature in it.
    pub limit: PeakLimit,
    /// Intersection of the temperature domains of all used material models.
    pub material_temperature_span: TemperatureSpan,
}

fn refuse(error: ConductionBoundError) -> PeakError<ConductionBoundError> {
    match error {
        ConductionBoundError::Verification(error) => PeakError::Verification(error),
        error => PeakError::Dual(error),
    }
}

/// Enclose the hottest temperature of the continuum problem, given any field
/// with its prescribed temperatures. Nothing is assumed of the field: a rough
/// one widens the range.
///
/// Constant conductivities may come from data with a finite temperature range.
/// The proof then uses their constant extension, and is accepted only if the
/// whole proven temperature range lies inside those data: there the extension
/// and the original law are the same, so its solution is the original one's.
///
/// # Errors
/// `Blocked` names what a heated face touches when no averaging ball fits
/// there. Heat generated inside the body, imposed cooling, conductivity that
/// varies with temperature, a proven range that leaves the material data, and
/// exhausted budgets or cancellation refuse without a partial result.
pub fn bound_peak_temperature(
    cx: &Cx<'_>,
    problem: ConductionProblem<'_>,
    surfaces: &[InterfaceSurface],
    temperature: &[f64],
    config: PeakConfig,
) -> std::result::Result<PeakTemperature, PeakError<ConductionBoundError>> {
    let n = problem.mesh.vertex_count();
    if temperature.len() != n {
        return Err(TetError::Invalid("candidate temperature length").into());
    }
    if problem.mesh.element_count() > config.peak.flux.max_cells {
        return Err(TetError::Budget.into());
    }
    let (extension, span) = extend(cx, problem).map_err(refuse)?;
    let material = extension.model_for(0).map_err(|e| refuse(e.into()))?;
    let extended = ConductionProblem {
        material,
        element_materials: Some(&extension),
        ..problem
    };
    let (admitted, interfaces) =
        contact::admit_contacts(cx, extended, surfaces, config.peak.flux).map_err(refuse)?;
    let dual =
        |weights: &[f64]| cell_goal_dual(cx, extended, &interfaces, temperature, weights, &config);
    let limit = admitted.problem(problem.mesh.positions()).peak_limit(
        temperature,
        config.peak,
        dual,
        || cx.checkpoint().is_ok(),
    )?;
    if let TemperatureSpan::Sampled { low, high } = span {
        if limit.coldest < low || limit.upper > high {
            return Err(TetError::Unsupported(
                "the proven temperature range leaves the material data",
            )
            .into());
        }
    }
    Ok(PeakTemperature {
        limit,
        material_temperature_span: span,
    })
}

fn extend(
    cx: &Cx<'_>,
    problem: ConductionProblem<'_>,
) -> Result<(ElementMaterials, TemperatureSpan)> {
    if let Some(assigned) = problem.element_materials {
        assigned.validate_for(problem.mesh)?;
    }
    let mut models = BTreeMap::<MaterialId, ConductivityModel>::new();
    let mut labels = Vec::with_capacity(problem.mesh.element_count());
    let mut span = TemperatureSpan::Unbounded;
    for e in 0..problem.mesh.element_count() {
        poll(cx)?;
        let (id, model) = match problem.element_materials {
            Some(assigned) => (assigned.of_element()[e], assigned.model_for(e)?),
            None => (MaterialId(0), problem.material),
        };
        if let std::collections::btree_map::Entry::Vacant(entry) = models.entry(id) {
            entry.insert(constant_extension(model)?);
            span = span.intersect(model.temperature_span());
        }
        labels.push(id);
    }
    Ok((
        ElementMaterials::new(MaterialTable::new(models)?, labels)?,
        span,
    ))
}

/// The physical operator's response to one constant source per element, with
/// every prescribed temperature and reference set to zero.
fn cell_goal_dual(
    cx: &Cx<'_>,
    problem: ConductionProblem<'_>,
    interfaces: &ThermalInterfaces,
    temperature: &[f64],
    weights: &[f64],
    config: &PeakConfig,
) -> Result<Vec<f64>> {
    poll(cx)?;
    let mut load = vec![0.0; problem.mesh.vertex_count()];
    for (e, &weight) in weights.iter().enumerate().filter(|(_, w)| **w != 0.0) {
        let share = weight * problem.mesh.element_volume(e) / 4.0;
        for &vertex in &problem.mesh.complex().tets[e] {
            load[vertex as usize] += share;
        }
    }
    let analyzer = LinearGoalAnalyzer::new(
        cx,
        problem,
        Some(interfaces),
        config.dual,
        temperature,
        &load,
        LinearGoalAnalysisConfig {
            residual_limits: config.residual_limits,
            max_stability_iterations: 0,
        },
    )?;
    let mut dual = vec![0.0; load.len()];
    for (&vertex, &value) in analyzer.dofs().free().iter().zip(analyzer.free_dual()) {
        dual[vertex] = value;
    }
    Ok(dual)
}
