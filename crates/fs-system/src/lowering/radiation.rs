//! Equal-area, full-view diffuse-gray exchange from an interface card.
//!
//! The two scalar emissivities are selected at the declared query point and
//! held; the existing component evaluates the fourth-power heat law at the
//! live surface temperatures. This adds no enclosure or view-factor solver.

use fs_matdb::PropertyValue;
use fs_qty::Dims;
use fs_scenario::assembly::draft::DraftInterfaceKind;

use super::{
    AREA_DIMS, InterfaceLoweringContext, LoweredInterfaceOutput, LoweringError, LoweringGraph,
    ProvenanceRecorder, ResolvedInterfaceCard, wire_thermal_ends,
};
use crate::elements::ConductanceMatrix;

pub(super) fn lower(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredInterfaceOutput, LoweringError> {
    let scope = format!("interface:{}", ctx.interface.name);
    let invalid = |detail: &str| LoweringError::Invalid {
        item: scope.clone(),
        detail: detail.to_owned(),
    };
    let ResolvedInterfaceCard::System(entry) = ctx.card else {
        return Err(invalid("thermal-radiation requires an InterfaceSystemCard"));
    };
    let DraftInterfaceKind::ThermalContact {
        state, third_body, ..
    } = &ctx.interface.kind
    else {
        return Err(invalid(
            "thermal-radiation requires a thermal-contact interface",
        ));
    };
    if third_body.is_some() || entry.card.context().third_body.is_some() {
        return Err(invalid(
            "thermal-radiation has no third-body or participating-medium model",
        ));
    }
    let area = state.iter().find(|(key, _)| key.name == "area");
    let Some((_, area)) =
        area.filter(|(_, q)| q.dims == AREA_DIMS && q.value.is_finite() && q.value > 0.0)
    else {
        return Err(invalid("thermal-radiation requires positive :area [m^2]"));
    };
    let mut recorder = ProvenanceRecorder::default();
    recorder.record_declared_field("area", area.value, AREA_DIMS, &scope, "state.area");
    let mut emissivities = [0.0; 2];
    for (index, property) in ["emissivity_a", "emissivity_b"].into_iter().enumerate() {
        let (sample, receipt) = recorder.query_interface_property(
            &scope,
            entry,
            state,
            property,
            &format!("{property}.held"),
            ctx.query_env(),
        )?;
        let claims = entry.card.claims_for(property);
        let selected = claims.iter().find(|(id, _)| *id == receipt.selected);
        if !selected.is_some_and(|(_, claim)| matches!(claim.value, PropertyValue::Scalar { .. })) {
            return Err(invalid(
                "thermal-radiation requires scalar emissivities; temperature-dependent laws are not supported",
            ));
        }
        if sample.dims != Dims::NONE {
            return Err(invalid(&format!("{property} must be dimensionless")));
        }
        emissivities[index] = sample.value;
    }
    let law = ConductanceMatrix::gray_radiation(area.value, emissivities).map_err(|source| {
        LoweringError::Element {
            item: scope.clone(),
            source,
        }
    })?;
    let name = format!("interface.{}", ctx.interface.name);
    let node = graph.add_with_tangent_and_residual(&name, Some(ctx.interface.entity), law, ())?;
    let ports = [graph.port(node, "a")?, graph.port(node, "b")?];
    wire_thermal_ends(ctx, graph, &mut recorder, ports, &scope)?;
    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredInterfaceOutput {
        created_nodes: vec![name],
        property_receipts,
        parameter_sources,
    })
}
