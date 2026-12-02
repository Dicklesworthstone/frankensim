//! A latch lowered onto a mechanical [`IdealSwitch`]: it holds side `a`'s root slide still while
//! its `closed` command is 0 and frees it while the command is 1 (the cut). A `(source ...)` on
//! the interface's port `closed` gives the command; with none, the port is left unconnected.

use fs_ports::PortKind;
use fs_qty::Dims;
use fs_scenario::assembly::draft::{DraftInterfaceKind, JointKind};

use crate::elements::IdealSwitch;
use crate::lowering::{
    InterfaceKindTag, InterfaceLoweringContext, InterfaceLoweringKey, LATCH_FAMILY,
    LoweredInterfaceOutput, LoweringError, LoweringGraph, LoweringRegistry, ProvenanceRecorder,
    owning_part_decl,
};

/// Register the latch's constructor.
pub(crate) fn register(registry: &mut LoweringRegistry) -> Result<(), LoweringError> {
    let key = InterfaceLoweringKey::new(InterfaceKindTag::Latch, LATCH_FAMILY);
    registry.register_interface_verified(
        key,
        &["fs_system::elements::electrical::IdealSwitch"],
        lower_latch,
    )
}

/// Side `a`, the child of a root prismatic joint, held to the ground part `b` by a mechanical
/// `IdealSwitch` on its slide's flow, whose `closed` the interface exposes; the receipt records
/// the slide's axis (`slide_axis[i]`). Refused by name: side `b` not ground, side `a` on no root
/// slide.
fn lower_latch(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredInterfaceOutput, LoweringError> {
    let scope = format!("interface:{}", ctx.interface.name);
    let inp = ctx.draft.input();
    let no = |why: &str| LoweringError::Invalid {
        item: scope.clone(),
        detail: why.to_owned(),
    };
    if ctx.interface.kind != DraftInterfaceKind::Latch {
        return Err(no("expected a latch"));
    }
    let pa = owning_part_decl(inp, ctx.interface.feature_a);
    let pa = pa.ok_or_else(|| no("side a has no part"))?;
    let joint = inp.joints.iter().find(|j| j.child == pa.entity);
    let slide = joint.filter(|j| j.kind == JointKind::Prismatic && j.parent == inp.root);
    let slide = slide.ok_or_else(|| no("side a is not on a root slide"))?;
    if !graph.is_ground_feature(&inp.catalog, ctx.interface.feature_b, inp.root) {
        return Err(no("side b is not ground"));
    }
    let setter = graph.resolve_entity_port(&inp.catalog, pa.entity, "mechanics");
    let setter = setter.ok_or_else(|| LoweringError::MissingPort {
        item: scope.clone(),
        entity: pa.entity,
        port: "mechanics".to_owned(),
    })?;
    let switch = IdealSwitch::in_domain(PortKind::MechanicalForceVelocity);
    let switch = switch.map_err(|source| LoweringError::Element {
        item: scope.clone(),
        source,
    })?;
    let name = format!("interface.{}", ctx.interface.name);
    let node = graph.add_on_line(&name, Some(ctx.interface.entity), switch, ())?;
    let (held, closed) = (graph.port(node, "p")?, graph.port(node, "closed")?);
    graph.attach_common_flow(setter, held, 1.0);
    graph.expose_port(ctx.interface.entity, "closed", closed);
    // The latch has no parameter of its own; its receipt names the slide it holds.
    let mut rec = ProvenanceRecorder::default();
    let joint = format!("joint:{}", slide.name);
    for (i, x) in slide.axis.into_iter().enumerate() {
        rec.record_declared_field(format!("slide_axis[{i}]"), x, Dims::NONE, &joint, "axis");
    }
    let (property_receipts, parameter_sources) = rec.finish();
    Ok(LoweredInterfaceOutput {
        created_nodes: vec![name],
        property_receipts,
        parameter_sources,
    })
}
