//! Pointwise radiation uses the native enthalpy Newton solve and endpoint audit.
//! No frozen-radiation iteration or separate caloric history is introduced.
use super::*;
use fs_conduction::interface::temperature::enthalpy::ContactEnthalpyStep;
use fs_conduction::radiation::GrayDiffuseEnclosure;
use fs_conduction::transient::enthalpy::EnthalpyEndpointEvaluation;
use fs_conduction::{
    MaterialPointwiseAmbientRadiation, MaterialPointwiseEnclosureRadiation,
    PointwiseAmbientRadiation, PointwiseEnclosureRadiation, PointwiseEnclosureTolerance,
};

enum Owner<'a> {
    Ambient(PointwiseAmbientRadiation<'a>),
    MaterialAmbient(MaterialPointwiseAmbientRadiation<'a>),
    Enclosure(PointwiseEnclosureRadiation<'a>),
    MaterialEnclosure(MaterialPointwiseEnclosureRadiation<'a>),
}

impl<'a> Owner<'a> {
    fn new(
        cx: &Cx<'_>,
        problem: ConductionProblem<'a>,
        engine: &'a HeterogeneousEnthalpyBackwardEuler<'_, '_>,
        lowering: &'a radiation::LoweredRadiation,
        enclosure: Option<&'a GrayDiffuseEnclosure>,
    ) -> Result<Self, SolveRefusal> {
        let ambient_k = lowering.open_ambient_temperature_k();
        if !lowering.is_pointwise()
            || lowering.is_enclosure() != (enclosure.is_some() || ambient_k.is_some())
            || (enclosure.is_some() && ambient_k.is_some())
        {
            return Err(bad(
                "pointwise radiation lost its exact declared spatial model",
            ));
        }
        if let Some(owner) = lowering
            .bind_material_ambient(cx, problem, engine)
            .map_err(lower)?
        {
            return Ok(Self::MaterialAmbient(owner));
        }
        if let Some(ambient_k) = ambient_k {
            let model = lowering
                .bind_open_enclosure(cx, problem)
                .map_err(lower)?
                .ok_or_else(|| bad("open pointwise radiation lost its black environment"))?;
            return PointwiseEnclosureRadiation::new_open(
                cx,
                problem.mesh,
                problem.boundary,
                &model,
                ambient_k,
                PointwiseEnclosureTolerance {
                    absolute_heat_w: lowering.config.balance_tolerance_w,
                    relative_heat: lowering.config.balance_relative_tolerance,
                },
            )
            .map(Self::Enclosure)
            .map_err(lower);
        }
        match enclosure {
            Some(model) => PointwiseEnclosureRadiation::new(
                cx,
                problem.mesh,
                problem.boundary,
                model,
                PointwiseEnclosureTolerance {
                    absolute_heat_w: lowering.config.balance_tolerance_w,
                    relative_heat: lowering.config.balance_relative_tolerance,
                },
            )
            .map(Self::Enclosure)
            .map_err(lower),
            None => PointwiseAmbientRadiation::new(
                cx,
                problem.mesh,
                problem.boundary,
                &lowering.patches,
            )
            .map(Self::Ambient)
            .map_err(lower),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate(
        &self,
        cx: &Cx<'_>,
        engine: &HeterogeneousEnthalpyBackwardEuler<'_, '_>,
        problem: ConductionProblem<'_>,
        interfaces: Option<&ThermalInterfaces>,
        old: &[f64],
        candidate: &[f64],
        dt_s: f64,
        config: EnthalpyStepConfig,
    ) -> Result<EnthalpyEndpointEvaluation, SolveRefusal> {
        match self {
            Self::Ambient(owner) => engine.evaluate_endpoint_with_pointwise_ambient_radiation(
                cx, problem, interfaces, old, candidate, dt_s, config, owner,
            ),
            Self::MaterialAmbient(owner) => engine
                .evaluate_endpoint_with_material_ambient_radiation(
                    cx, problem, interfaces, old, candidate, dt_s, config, owner,
                ),
            Self::Enclosure(owner) => engine.evaluate_endpoint_with_pointwise_enclosure_radiation(
                cx, problem, interfaces, old, candidate, dt_s, config, owner,
            ),
            Self::MaterialEnclosure(owner) => engine
                .evaluate_endpoint_with_material_enclosure_radiation(
                    cx, problem, interfaces, old, candidate, dt_s, config, owner,
                ),
        }
        .map_err(failed)
    }

    #[allow(clippy::too_many_arguments)]
    fn advance(
        &self,
        cx: &Cx<'_>,
        engine: &HeterogeneousEnthalpyBackwardEuler<'_, '_>,
        problem: ConductionProblem<'_>,
        interfaces: Option<&ThermalInterfaces>,
        old: &[f64],
        dt_s: f64,
        config: EnthalpyStepConfig,
    ) -> Result<EnthalpyStepSolution, SolveRefusal> {
        match self {
            Self::Ambient(owner) => engine.advance_with_pointwise_ambient_radiation(
                cx, problem, interfaces, old, dt_s, config, owner,
            ),
            Self::MaterialAmbient(owner) => engine.advance_with_material_ambient_radiation(
                cx, problem, interfaces, old, dt_s, config, owner,
            ),
            Self::Enclosure(owner) => engine.advance_with_pointwise_enclosure_radiation(
                cx, problem, interfaces, old, dt_s, config, owner,
            ),
            Self::MaterialEnclosure(owner) => engine.advance_with_material_enclosure_radiation(
                cx, problem, interfaces, old, dt_s, config, owner,
            ),
        }
        .map_err(failed)
    }

    #[allow(clippy::too_many_arguments)]
    fn advance_contact(
        &self,
        cx: &Cx<'_>,
        engine: &HeterogeneousEnthalpyBackwardEuler<'_, '_>,
        problem: ConductionProblem<'_>,
        contacts: &TemperatureContacts<'_, '_>,
        old: &[f64],
        dt_s: f64,
        config: contact::enthalpy::Config,
    ) -> Result<ContactEnthalpyStep, SolveRefusal> {
        match (self, config.coupled_newton) {
            (Self::Ambient(owner), true) => contacts
                .advance_enthalpy_newton_with_pointwise_ambient_radiation(
                    cx,
                    engine,
                    problem,
                    old,
                    dt_s,
                    config.native,
                    owner,
                ),
            (Self::MaterialAmbient(owner), true) => contacts
                .advance_enthalpy_newton_with_material_ambient_radiation(
                    cx,
                    engine,
                    problem,
                    old,
                    dt_s,
                    config.native,
                    owner,
                ),
            (Self::Enclosure(owner), true) => contacts
                .advance_enthalpy_newton_with_pointwise_enclosure_radiation(
                    cx,
                    engine,
                    problem,
                    old,
                    dt_s,
                    config.native,
                    owner,
                ),
            (Self::MaterialEnclosure(owner), true) => contacts
                .advance_enthalpy_newton_with_material_enclosure_radiation(
                    cx,
                    engine,
                    problem,
                    old,
                    dt_s,
                    config.native,
                    owner,
                ),
            (Self::Ambient(owner), false) => contacts
                .advance_enthalpy_with_pointwise_ambient_radiation(
                    cx,
                    engine,
                    problem,
                    old,
                    dt_s,
                    config.native.step,
                    config.coupling(),
                    owner,
                ),
            (Self::MaterialAmbient(owner), false) => contacts
                .advance_enthalpy_with_material_ambient_radiation(
                    cx,
                    engine,
                    problem,
                    old,
                    dt_s,
                    config.native.step,
                    config.coupling(),
                    owner,
                ),
            (Self::Enclosure(owner), false) => contacts
                .advance_enthalpy_with_pointwise_enclosure_radiation(
                    cx,
                    engine,
                    problem,
                    old,
                    dt_s,
                    config.native.step,
                    config.coupling(),
                    owner,
                ),
            (Self::MaterialEnclosure(owner), false) => contacts
                .advance_enthalpy_with_material_enclosure_radiation(
                    cx,
                    engine,
                    problem,
                    old,
                    dt_s,
                    config.native.step,
                    config.coupling(),
                    owner,
                ),
        }
        .map_err(failed)
    }
}

/// Keep the enclosure geometry alive while its material owner refreshes the
/// reflected exchange. No self-referential owner or cloned caloric chart is
/// needed, and the response reuses this binding for its complete physical solve.
fn with_owner<R>(
    cx: &Cx<'_>,
    problem: ConductionProblem<'_>,
    engine: &HeterogeneousEnthalpyBackwardEuler<'_, '_>,
    lowering: &radiation::LoweredRadiation,
    enclosure: Option<&GrayDiffuseEnclosure>,
    response: impl FnOnce(&Owner<'_>) -> Result<R, SolveRefusal>,
) -> Result<R, SolveRefusal> {
    let owner = Owner::new(cx, problem, engine, lowering, enclosure)?;
    if lowering.is_material_enclosure() {
        let Owner::Enclosure(base) = &owner else {
            return Err(bad(
                "material enclosure lost its original reflected geometry owner",
            ));
        };
        let material = lowering
            .bind_material_enclosure(cx, problem, engine, base)
            .map_err(lower)?
            .ok_or_else(|| bad("material enclosure lost its original source bindings"))?;
        response(&Owner::MaterialEnclosure(material))
    } else {
        response(&owner)
    }
}

#[allow(clippy::too_many_arguments)]
pub(in crate::solve::transient) fn advance_contact(
    cx: &Cx<'_>,
    engine: &HeterogeneousEnthalpyBackwardEuler<'_, '_>,
    problem: ConductionProblem<'_>,
    contacts: &TemperatureContacts<'_, '_>,
    old: &[f64],
    dt_s: f64,
    config: contact::enthalpy::Config,
    lowering: &radiation::LoweredRadiation,
    enclosure: Option<&GrayDiffuseEnclosure>,
) -> Result<ContactEnthalpyStep, SolveRefusal> {
    with_owner(cx, problem, engine, lowering, enclosure, |owner| {
        owner.advance_contact(cx, engine, problem, contacts, old, dt_s, config)
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn advance(
    cx: &Cx<'_>,
    engine: &HeterogeneousEnthalpyBackwardEuler<'_, '_>,
    problem: ConductionProblem<'_>,
    interfaces: Option<&ThermalInterfaces>,
    old: &[f64],
    dt_s: f64,
    config: EnthalpyStepConfig,
    lowering: &radiation::LoweredRadiation,
    enclosure: Option<&GrayDiffuseEnclosure>,
    deadline: Option<(Instant, f64)>,
) -> Result<radiative::Step, SolveRefusal> {
    poll(cx, deadline)?;
    // Reuse prepared geometry and source bindings for the complete Newton solve
    // and both physical audits. Material enclosure factors refresh at each
    // actual state. An outer convection trial binds its own physical boundary;
    // every attempt retains this exact old enthalpy.
    with_owner(cx, problem, engine, lowering, enclosure, |owner| {
        let initial = engine
            .prescribed_endpoint_initial_guess(cx, problem.boundary, old)
            .map_err(|error| match error {
                HeterogeneousEnthalpyError::Enthalpy(inner) => failed(inner),
                other => bad(format!("pointwise initial bath state refused: {other}")),
            })?;
        let initial =
            owner.evaluate(cx, engine, problem, interfaces, old, &initial, dt_s, config)?;
        let threshold = finite(config.newton.absolute_tolerance.max(
            config.newton.relative_tolerance * initial.residual_norm_j.max(f64::MIN_POSITIVE),
        ))?;
        let endpoint = owner.advance(cx, engine, problem, interfaces, old, dt_s, config)?;
        let physical = owner.evaluate(
            cx,
            engine,
            problem,
            interfaces,
            old,
            &endpoint.specific_enthalpy_j_kg,
            dt_s,
            config,
        )?;
        if physical.residual_norm_j > threshold
            || physical.energy_residual_j.abs() > config.energy_tolerance_j
        {
            return Err(bad(
                "pointwise radiation failed its original physical residual or energy allowance",
            ));
        }
        let krylov_iterations = endpoint
            .newton
            .history
            .iter()
            .try_fold(0usize, |count, row| {
                count
                    .checked_add(row.linear_iterations)
                    .ok_or_else(|| bad("pointwise Newton Krylov work count overflows"))
            })?;
        let evidence = receipt(&endpoint, &physical, lowering, threshold)?;
        let net_input_w = finite(
            physical.source_w + physical.dirichlet_in_w
                - physical.neumann_out_w
                - physical.convective_out_w
                - physical.radiation_out_w,
        )?;
        poll(cx, deadline)?;
        Ok(radiative::Step {
            updates: endpoint.newton.iterations,
            endpoint,
            ambient: None,
            enclosure: None,
            evidence,
            solid_solves: 1,
            krylov_iterations,
            net_input_w,
            residual_norm_j: physical.residual_norm_j,
            residual_tolerance_j: threshold,
            energy_residual_j: physical.energy_residual_j,
            neumann_out_w: physical.neumann_out_w,
            dirichlet_in_w: physical.dirichlet_in_w,
        })
    })
}

/// Both constant and source-backed contacts retain the same pointwise spatial
/// model and independently checked energy decomposition in their time rows.
pub(in crate::solve::transient) fn receipt(
    endpoint: &EnthalpyStepSolution,
    physical: &EnthalpyEndpointEvaluation,
    lowering: &radiation::LoweredRadiation,
    threshold: f64,
) -> Result<String, SolveRefusal> {
    let krylov_iterations = endpoint
        .newton
        .history
        .iter()
        .try_fold(0usize, |count, row| {
            count
                .checked_add(row.linear_iterations)
                .ok_or_else(|| bad("pointwise Newton Krylov work count overflows"))
        })?;
    receipt_with_work(
        endpoint,
        physical,
        lowering,
        threshold,
        1,
        endpoint.newton.iterations,
        krylov_iterations,
    )
}

/// The endpoint owns one retained Newton history; contact and convection may
/// have discarded many other radiation-bearing solves before accepting it.
#[allow(clippy::too_many_arguments)]
pub(in crate::solve::transient) fn receipt_with_work(
    endpoint: &EnthalpyStepSolution,
    physical: &EnthalpyEndpointEvaluation,
    lowering: &radiation::LoweredRadiation,
    threshold: f64,
    solid_solves: usize,
    nonlinear_updates: usize,
    krylov_iterations: usize,
) -> Result<String, SolveRefusal> {
    let exchange = radiation::pointwise_receipt(
        endpoint.pointwise_radiation.as_ref(),
        endpoint.pointwise_enclosure_radiation.as_ref(),
        lowering,
        physical.convective_out_w,
    )?;
    Ok(format!(
        "{{\"model\":\"pointwise-p1\",\"solid_solves\":{solid_solves},\"solid_iterations\":{nonlinear_updates},\"krylov_iterations\":{krylov_iterations},\"physical_residual_j\":{},\"physical_residual_threshold_j\":{},\"physical_energy_residual_j\":{},\"physical_dirichlet_in_w\":{},\"convective_out_w\":{},\"prescribed_neumann_out_w\":{},\"nonlinear_radiative_out_w\":{},\"exchange\":{exchange}}}",
        number(physical.residual_norm_j)?,
        number(threshold)?,
        number(physical.energy_residual_j)?,
        number(physical.dirichlet_in_w)?,
        number(physical.convective_out_w)?,
        number(physical.neumann_out_w)?,
        number(physical.radiation_out_w)?,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(in crate::solve::transient) fn evaluate(
    cx: &Cx<'_>,
    engine: &HeterogeneousEnthalpyBackwardEuler<'_, '_>,
    problem: ConductionProblem<'_>,
    interfaces: Option<&ThermalInterfaces>,
    old: &[f64],
    candidate: &[f64],
    dt_s: f64,
    config: EnthalpyStepConfig,
    lowering: &radiation::LoweredRadiation,
    enclosure: Option<&GrayDiffuseEnclosure>,
) -> Result<EnthalpyEndpointEvaluation, SolveRefusal> {
    with_owner(cx, problem, engine, lowering, enclosure, |owner| {
        owner.evaluate(
            cx, engine, problem, interfaces, old, candidate, dt_s, config,
        )
    })
}
