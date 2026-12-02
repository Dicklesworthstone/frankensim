//! Owner lowering for a card-backed anchor / Swiss-lever [`Escapement`]
//! (`MechanicalContact` with family [`ANCHOR_ESCAPEMENT_FAMILY`]).
//!
//! Geometry (`:impulse-start`, `:impulse-end`, `:pallet-lift-angle`,
//! `:gear-ratio`, optional `:unlock-start`/`:unlock-end`, optional
//! `:draw-angle`) comes from the interface declaration, and the pallet-tooth
//! Coulomb friction coefficient `mu` comes from the bound
//! `InterfaceSystemCard` at the declared `:query-at` state with full
//! provenance.
//!
//! Side `:b` must resolve to a rotational `EffortIn` port (for example a
//! balance wheel on a `revolute` joint); side `:a` is either ground (exposing
//! the interface's `"escape"` port for a mainspring/train torque source) or a
//! rotational `FlowIn` drive port. Pallet friction heat routes through
//! [`crate::lowering::route_dissipated_heat`] to any thermal body on the joined
//! parts or to the named ambient sink.

use fs_ports::PortKind;
use fs_ports::component::{Carrier, PortRole};
use fs_qty::{Dims, QtyAny};
use fs_scenario::assembly::ParameterKey;
use fs_scenario::assembly::draft::{
    DraftGeometrySource, DraftInterfaceKind, JointKind, PhysicsDomain,
};

use crate::elements::{Escapement, EscapementParams, EscapementState};
use crate::lowering::{
    InterfaceKindTag, InterfaceLoweringContext, InterfaceLoweringKey, LoweredInterfaceOutput,
    LoweringError, LoweringGraph, LoweringRegistry, ProvenanceRecorder, ResolvedInterfaceCard,
    owning_part_decl, route_dissipated_heat,
};

/// Interface card family lowered to a kernel [`Escapement`].
pub const ANCHOR_ESCAPEMENT_FAMILY: &str = "anchor-escapement";

const TEMPERATURE_DIMS: Dims = Dims([0, 0, 0, 1, 0, 0]);
const PRESSURE_DIMS: Dims = Dims([-1, 1, -2, 0, 0, 0]);

const GEOMETRY_STATE_KEYS: &[&str] = &[
    "unlock_start",
    "unlock_end",
    "impulse_start",
    "impulse_end",
    "pallet_lift_angle",
    "draw_angle",
    "gear_ratio",
];

/// Register the `anchor-escapement` interface lowering.
pub(crate) fn register(registry: &mut LoweringRegistry) -> Result<(), LoweringError> {
    let key = InterfaceLoweringKey::new(
        InterfaceKindTag::MechanicalContact,
        ANCHOR_ESCAPEMENT_FAMILY,
    );
    registry.register_interface_verified(
        key,
        &["fs_system::elements::escapement::Escapement"],
        lower_anchor_escapement,
    )
}

#[allow(clippy::too_many_lines)]
fn lower_anchor_escapement(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredInterfaceOutput, LoweringError> {
    let scope = format!("interface:{}", ctx.interface.name);
    let inv = |detail: String| LoweringError::Invalid {
        item: scope.clone(),
        detail,
    };

    let ResolvedInterfaceCard::System(entry) = ctx.card else {
        return Err(inv(
            "anchor-escapement requires an InterfaceSystemCard".to_owned()
        ));
    };
    let DraftInterfaceKind::MechanicalContact {
        law_card,
        third_body,
        state,
    } = &ctx.interface.kind
    else {
        return Err(inv(
            "anchor-escapement requires a mechanical-contact interface".to_owned(),
        ));
    };
    if third_body.is_some() {
        return Err(inv(
            "anchor-escapement reads pallet friction from its interface card and refuses a third-body film"
                .to_owned(),
        ));
    }
    for unsupported in [
        "heat_partition_a",
        "heat_partition_effusivity",
        "initial_slip",
        "reference_normal_force",
    ] {
        if state.iter().any(|(k, _)| k.name == unsupported) {
            return Err(inv(format!(
                "anchor-escapement does not support :{}",
                unsupported.replace('_', "-")
            )));
        }
    }

    let find_dimless = |name: &str| -> Result<Option<f64>, LoweringError> {
        let Some((_, q)) = state.iter().find(|(k, _)| k.name == name) else {
            return Ok(None);
        };
        if q.dims != Dims::NONE || !q.value.is_finite() {
            return Err(inv(format!(
                "anchor-escapement state `{name}` must be finite and dimensionless/angle"
            )));
        }
        Ok(Some(q.value))
    };
    let req_dimless = |name: &str| -> Result<f64, LoweringError> {
        find_dimless(name)?.ok_or_else(|| {
            inv(format!(
                "anchor-escapement requires :{name_flag}",
                name_flag = name.replace('_', "-")
            ))
        })
    };

    let impulse_start_rad = req_dimless("impulse_start")?;
    let impulse_end_rad = req_dimless("impulse_end")?;
    let pallet_lift_angle_rad = req_dimless("pallet_lift_angle")?;
    let gear_ratio = req_dimless("gear_ratio")?;
    let draw_angle_rad = find_dimless("draw_angle")?.unwrap_or(0.0);
    let (unlock_start_rad, unlock_end_rad) = match (
        find_dimless("unlock_start")?,
        find_dimless("unlock_end")?,
    ) {
        (Some(u0), Some(u1)) => (u0, u1),
        (None, None) => (impulse_start_rad, impulse_start_rad),
        _ => {
            return Err(inv(
                "anchor-escapement requires both :unlock-start and :unlock-end when either is declared"
                    .to_owned(),
            ));
        }
    };

    let input = ctx.draft.input();
    let cat = &input.catalog;
    let root = input.root;
    let (fa, fb) = (ctx.interface.feature_a, ctx.interface.feature_b);

    let mut rec = ProvenanceRecorder::default();
    for (name, val, field) in [
        ("unlock_start_rad", unlock_start_rad, "state.unlock_start"),
        ("unlock_end_rad", unlock_end_rad, "state.unlock_end"),
        (
            "impulse_start_rad",
            impulse_start_rad,
            "state.impulse_start",
        ),
        ("impulse_end_rad", impulse_end_rad, "state.impulse_end"),
        (
            "pallet_lift_angle_rad",
            pallet_lift_angle_rad,
            "state.pallet_lift_angle",
        ),
        ("draw_angle_rad", draw_angle_rad, "state.draw_angle"),
        ("gear_ratio", gear_ratio, "state.gear_ratio"),
    ] {
        rec.record_declared_field(name, val, Dims::NONE, &scope, field);
    }

    let friction_coeff = query_pallet_friction(ctx, entry, state, &scope, &mut rec)?;
    let params = EscapementParams {
        unlock_start_rad,
        unlock_end_rad,
        impulse_start_rad,
        impulse_end_rad,
        pallet_lift_angle_rad,
        draw_angle_rad,
        gear_ratio,
        friction_coeff,
    };
    let escapement = Escapement::new(params)
        .map_err(|source| LoweringError::Element {
            item: scope.clone(),
            source,
        })?
        .with_card_hash(*law_card.as_bytes());
    rec.record_declared_field(
        "impulse_efficiency",
        escapement.impulse_efficiency(),
        Dims::NONE,
        &scope,
        "(1 - mu tan(alpha)) / (1 + mu / tan(alpha))",
    );

    // Side `:b` is the oscillating balance wheel (rotational EffortIn).
    let b_port = graph
        .resolve_entity_port(cat, fb, "rotation")
        .ok_or_else(|| LoweringError::MissingPort {
            item: scope.clone(),
            entity: fb,
            port: "rotation".to_owned(),
        })?;
    if graph.port_meta(b_port)
        != Some((
            Carrier::Power(PortKind::RotationalTorqueAngularVelocity),
            PortRole::EffortIn,
        ))
    {
        return Err(inv(
            "anchor-escapement side b must resolve to a rotational EffortIn port (e.g. a balance on a revolute joint)"
                .to_owned(),
        ));
    }

    let (init_turn_rad, init_spin_rad_s) = balance_initial_kinematics(input, fb, &scope)?;
    let init_state = EscapementState::for_initial_motion(-init_turn_rad, -init_spin_rad_s, &params);

    let node_name = format!("interface.{}", ctx.interface.name);
    let node = graph.add_with_tangent(
        &node_name,
        Some(ctx.interface.entity),
        escapement,
        init_state,
    )?;
    let esc_escape = graph.port(node, "escape")?;
    let esc_balance = graph.port(node, "balance")?;
    let esc_heat = graph.port(node, "heat")?;

    // Side `:a` is either ground (drive torque supplied by a source on port `escape`)
    // or a rotational `FlowIn` drive port (such as a wound mainspring).
    if graph.is_ground_feature(cat, fa, root) {
        graph.expose_port(ctx.interface.entity, "escape", esc_escape);
    } else if let Some(a_port) = graph
        .resolve_entity_port(cat, fa, "rotation")
        .or_else(|| graph.resolve_entity_port(cat, fa, "mechanics"))
    {
        if graph.port_meta(a_port)
            != Some((
                Carrier::Power(PortKind::RotationalTorqueAngularVelocity),
                PortRole::FlowIn,
            ))
        {
            return Err(inv(
                "anchor-escapement side a must be ground (with a torque source on port `escape`) or a rotational FlowIn drive port"
                    .to_owned(),
            ));
        }
        graph.attach_common_flow(esc_escape, a_port, 1.0);
    } else {
        return Err(inv(
            "anchor-escapement side a must be ground (with a torque source on port `escape`) or a rotational FlowIn drive port"
                .to_owned(),
        ));
    }

    graph.attach_common_flow(b_port, esc_balance, 1.0);
    route_dissipated_heat(
        graph,
        cat,
        root,
        esc_heat,
        fb,
        Some(fa),
        ctx.ambient_temperature_k(),
        &scope,
        &mut rec,
    )?;

    let (property_receipts, parameter_sources) = rec.finish();
    Ok(LoweredInterfaceOutput {
        created_nodes: vec![node_name],
        property_receipts,
        parameter_sources,
    })
}

fn query_pallet_friction(
    ctx: &InterfaceLoweringContext<'_>,
    entry: &crate::lowering::InterfaceCardEntry,
    state: &[(ParameterKey, QtyAny)],
    scope: &str,
    rec: &mut ProvenanceRecorder,
) -> Result<f64, LoweringError> {
    let inv = |detail: String| LoweringError::Invalid {
        item: scope.to_owned(),
        detail,
    };
    let claims = entry.card.claims();
    let prop_name = [
        "kinetic-friction-coefficient",
        "kinetic_friction_coefficient",
        "friction-coefficient",
        "friction_coefficient",
    ]
    .into_iter()
    .find(|p| !claims.claims_for(p).is_empty())
    .unwrap_or("kinetic-friction-coefficient");

    let mut q_state: Vec<(ParameterKey, QtyAny)> = state
        .iter()
        .filter(|(k, _)| !GEOMETRY_STATE_KEYS.contains(&k.name.as_str()))
        .cloned()
        .collect();

    let input = ctx.draft.input();
    let part_temp = |feat| {
        owning_part_decl(input, feat)
            .filter(|p| p.physics.contains(&PhysicsDomain::Thermal))
            .and_then(|p| p.initial.as_ref().and_then(|i| i.temperature))
            .map(|t| t.value)
    };
    let t_init = part_temp(ctx.interface.feature_b)
        .or_else(|| part_temp(ctx.interface.feature_a))
        .unwrap_or_else(|| ctx.ambient_temperature_k());
    let p_amb = ctx.ambient_pressure_pa();

    let has_ax = |ax: &str| {
        claims
            .claims_for(prop_name)
            .iter()
            .any(|(_, c)| c.validity.bound(ax).is_some())
    };
    for (ax, dims, val) in [
        ("T", TEMPERATURE_DIMS, t_init),
        ("temperature", TEMPERATURE_DIMS, t_init),
        ("ambient_pressure", PRESSURE_DIMS, p_amb),
    ] {
        if !q_state.iter().any(|(k, _)| k.name == ax) && has_ax(ax) {
            q_state.push((ParameterKey::new(ax, dims), QtyAny::new(val, dims)));
        }
    }

    let mut env = ctx.query_env();
    env.ambient_temp_k = t_init;
    let (mu, _) = rec.query_interface_property(
        scope,
        entry,
        &q_state,
        prop_name,
        "pallet-friction-coefficient.held",
        env,
    )?;
    if mu.dims != Dims::NONE || !mu.value.is_finite() || mu.value < 0.0 {
        return Err(inv(format!(
            "anchor-escapement requires dimensionless non-negative `{prop_name}` (got {} with dims {:?})",
            mu.value, mu.dims.0
        )));
    }
    Ok(mu.value)
}

fn balance_initial_kinematics(
    input: &fs_scenario::assembly::draft::DraftAssemblyInput,
    feature_b: fs_scenario::entity::EntityId,
    scope: &str,
) -> Result<(f64, f64), LoweringError> {
    let Some(part) = owning_part_decl(input, feature_b) else {
        return Ok((0.0, 0.0));
    };
    let Some(init) = part.initial.as_ref() else {
        return Ok((0.0, 0.0));
    };
    let Some(joint) = input
        .joints
        .iter()
        .find(|j| j.child == part.entity && j.kind == JointKind::Revolute)
    else {
        if matches!(part.geometry, DraftGeometrySource::Gear(_)) {
            return Ok((0.0, init.angular_velocity[2].value));
        }
        return Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail: format!(
                "anchor-escapement balance part `{}` has no revolute joint defining its turn axis",
                part.name
            ),
        });
    };
    let norm = joint.axis.iter().map(|a| a * a).sum::<f64>().sqrt();
    if !(norm.is_finite() && norm > 0.0) {
        return Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail: format!("revolute joint `{}` has zero axis", joint.name),
        });
    }
    let n = joint.axis.map(|a| a / norm);
    let along = |v: [f64; 3]| v.iter().zip(n).map(|(v, n)| v * n).sum::<f64>();
    let q = init.orientation;
    let turn = 2.0 * along([q[1], q[2], q[3]]).atan2(q[0]);
    let spin = along(init.angular_velocity.map(|w| w.value));
    Ok((turn, spin))
}
