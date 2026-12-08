//! External plugin registration for `fs-kitchen` Components into
//! [`fs_system::lowering::LoweringRegistry`] (bead `frankensim-rc-1109-root-3gc12.10.6`).
//!
//! Demonstrates and enforces domain-neutrality of `fs-system`: kitchen-domain
//! Components live outside the kernel crate and register their oracle rows and
//! interface constructors through the public [`LoweringRegistry`] plugin API.

use fs_scenario::assembly::draft::DraftInterfaceKind;
use fs_system::RouteTemperature;
use fs_system::lowering::{
    ComponentOracleRow, InterfaceKindTag, InterfaceLoweringContext, InterfaceLoweringKey,
    LoweredInterfaceOutput, LoweringError, LoweringGraph, LoweringRegistry, OracleKind,
    ProvenanceRecorder, ResolvedInterfaceCard,
};

use crate::dynamic::ModulatedConductance;

/// Canonical Rust component path for [`ModulatedConductance`].
pub const MODULATED_CONDUCTANCE_COMPONENT: &str = "fs_kitchen::dynamic::ModulatedConductance";

/// Interface card family lowered onto [`ModulatedConductance`].
pub const KITCHEN_MODULATED_CONDUCTANCE_FAMILY: &str = "kitchen-modulated-conductance";

/// Register validated oracle rows for `fs-kitchen` lowering components in `registry`.
///
/// # Errors
/// Returns [`LoweringError::MissingOracleRow`] if oracle metadata validation fails.
pub fn register_kitchen_oracles(registry: &mut LoweringRegistry) -> Result<(), LoweringError> {
    registry.register_oracle_row(ComponentOracleRow {
        component: MODULATED_CONDUCTANCE_COMPONENT.to_owned(),
        oracle_kind: OracleKind::ClosedForm,
        counts_as_validation: true,
        expected_order: 2.0,
        observed_order: 2.0,
        tolerance: 0.2,
        test_path: "crates/fs-kitchen/tests/kitchen_elements.rs::modulated_conductance_passes_conformance_zero_u_jacobian_and_coupled_system".to_owned(),
    })
}

/// Register `fs-kitchen` domain lowering plugins into an existing [`LoweringRegistry`].
///
/// Currently registers:
/// - `InterfaceKindTag::ThermalContact` with family `"kitchen-modulated-conductance"`
///   lowering onto [`ModulatedConductance`], exposing its `"u"` control signal port
///   on the interface entity so declarative controllers/sources bind cleanly.
///
/// # Errors
/// Returns [`LoweringError`] if oracle validation or slot registration fails.
pub fn register_kitchen_components(registry: &mut LoweringRegistry) -> Result<(), LoweringError> {
    register_kitchen_oracles(registry)?;
    registry.register_interface_verified(
        InterfaceLoweringKey::new(
            InterfaceKindTag::ThermalContact,
            KITCHEN_MODULATED_CONDUCTANCE_FAMILY,
        ),
        &[MODULATED_CONDUCTANCE_COMPONENT],
        lower_modulated_conductance_interface,
    )
}

fn lower_modulated_conductance_interface(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredInterfaceOutput, LoweringError> {
    let scope = format!("interface:{}", ctx.interface.name);
    let ResolvedInterfaceCard::System(entry) = ctx.card else {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "kitchen-modulated-conductance requires an InterfaceSystemCard".to_owned(),
        });
    };
    let state = match &ctx.interface.kind {
        DraftInterfaceKind::ThermalContact { state, .. } => state.as_slice(),
        _ => &[],
    };
    let mut recorder = ProvenanceRecorder::default();
    let (sample, _) = recorder.query_interface_property(
        &scope,
        entry,
        state,
        "thermal_conductance",
        "max_thermal_conductance_w_k",
        ctx.query_env(),
    )?;
    let g_max = sample.value;
    let comp = ModulatedConductance::new(g_max).map_err(|err| LoweringError::Invalid {
        item: scope.clone(),
        detail: format!("ModulatedConductance rejected g_max={g_max}: {err}"),
    })?;

    let node_name = format!("kitchen_mod_cond:{}", ctx.interface.name);
    let node = graph.add_with_tangent(&node_name, Some(ctx.interface.entity), comp, ())?;
    let pa = graph.port(node, "a")?;
    let pb = graph.port(node, "b")?;
    let pu = graph.port(node, "u")?;

    let cat = &ctx.draft.input().catalog;
    let resolve = |feat| {
        if let Some(p) = graph.resolve_entity_port(cat, feat, "thermal") {
            Ok((p, false))
        } else if let Some(p) = graph.resolve_entity_port(cat, feat, "heat") {
            Ok((p, true))
        } else {
            Err(LoweringError::MissingPort {
                item: scope.clone(),
                entity: feat,
                port: "thermal".to_owned(),
            })
        }
    };
    let (ta, ra) = resolve(ctx.interface.feature_a)?;
    let (tb, rb) = resolve(ctx.interface.feature_b)?;
    for ((target, routed), port) in [((ta, ra), pa), ((tb, rb), pb)] {
        if routed {
            graph.add_heat_route(port, vec![(target, 1.0)], None, RouteTemperature::SinkEquivalent);
        } else {
            graph.attach_common_effort(target, port, 1.0);
        }
    }

    graph.expose_port(ctx.interface.entity, "u", pu);
    graph.set_initial_guess(pa, vec![ctx.ambient_temperature_k()]);
    graph.set_initial_guess(pb, vec![ctx.ambient_temperature_k()]);

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredInterfaceOutput {
        created_nodes: vec![node_name],
        property_receipts,
        parameter_sources,
    })
}
