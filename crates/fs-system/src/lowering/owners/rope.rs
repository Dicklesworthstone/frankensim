//! A rope lowered onto `fs-dcontact::component::ContactInterface`: a lossless one-sided linear
//! spring `K = E f d^2 / L`, `E` the card's `rope_modulus` on the metallic area `f d^2` (`f` its
//! `metallic_area_factor`), on a `PoseGap` from its tie on side `a` to a face at side `b`'s end.

use fs_dcontact::Obstacle;
use fs_dcontact::component::{ContactInterface, ContactSolve, ContactState};
use fs_qty::{Dims, QtyAny};
use fs_scenario::assembly::ParameterKey;
use fs_scenario::assembly::draft::{
    DraftAssemblyInput, DraftInterfaceKind, DraftPartDecl, JointKind,
};

use super::contact::{Pin, axis_of, pin, place, wire_pose};
use crate::elements::{Pose, PoseGap};
use crate::lowering::{
    FORCE_DIMS, InterfaceKindTag, InterfaceLoweringContext, InterfaceLoweringKey, LENGTH_DIMS,
    LoweredInterfaceOutput, LoweringError, LoweringGraph, LoweringRegistry, PRESSURE_DIMS,
    ProvenanceRecorder, ROPE_FAMILY, STIFFNESS_DIMS, owning_part_decl,
};

/// Register the rope's constructor.
pub(crate) fn register(registry: &mut LoweringRegistry) -> Result<(), LoweringError> {
    let key = InterfaceLoweringKey::new(InterfaceKindTag::Rope, ROPE_FAMILY);
    registry.register_interface_verified(
        key,
        &[
            "fs_dcontact::component::ContactInterface",
            "fs_system::elements::pose_gap::PoseGap",
        ],
        lower_rope,
    )
}

/// Side `a`'s tie, for a rope along the world axis `e_m`: carried by its pin (side `a` the child
/// of a revolute joint), or by its own root slide along the rope, whose coordinate is the pose's
/// `s`, the turn held at zero, in the plane of `e_(m+2)` and `e_m`.
fn tie(inp: &DraftAssemblyInput, pa: &DraftPartDecl, m: usize) -> Result<Pin, &'static str> {
    let neither = "side a is on neither a pin nor a slide";
    let joint = inp.joints.iter().find(|j| j.child == pa.entity);
    let joint = joint.ok_or(neither)?;
    if joint.kind == JointKind::Revolute {
        let pin = pin(inp, joint, pa)?;
        if pin.k == m {
            return Err("the rope runs along the pin's axis");
        }
        return Ok(pin);
    }
    if joint.kind != JointKind::Prismatic {
        return Err(neither);
    }
    let root_slide = joint.parent == inp.root;
    let along = axis_of(joint.axis).filter(|&(k, _)| root_slide && k == m);
    let (_, sa) = along.ok_or("side a's slide is not a root slide along the rope")?;
    let start = Pose {
        s_m: place(pa)[0],
        theta_rad: 0.0,
    };
    let (turns, slides) = (None, Some(pa.entity));
    let mut pin = Pin {
        k: (m + 1) % 3,
        sk: 1.0,
        p0: [0.0; 2],
        u: [0.0; 2],
        start,
        turns,
        slides,
    };
    pin.u = pin.plane(std::array::from_fn(|i| if i == m { sa } else { 0.0 }));
    Ok(pin)
}

/// Side `b`'s end along the rope's direction `n = sm e_m` [m], and the ratio its slide's rate
/// joins the contact at: a ground part's place, or a root slide along the rope (axis `sb e_m`)
/// at its coordinate times `sb sm`, the ratio.
fn far_end(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &LoweringGraph,
    pb: &DraftPartDecl,
    (m, sm): (usize, f64),
) -> Result<(f64, Option<f64>), &'static str> {
    let inp = ctx.draft.input();
    if graph.is_ground_feature(&inp.catalog, ctx.interface.feature_b, inp.root) {
        return Ok((sm * place(pb)[m], None));
    }
    let joint = inp.joints.iter().find(|j| j.child == pb.entity);
    let slide = joint.filter(|j| j.kind == JointKind::Prismatic && j.parent == inp.root);
    let along = slide.and_then(|j| axis_of(j.axis)).filter(|&(k, _)| k == m);
    let (_, sb) = along.ok_or("side b is neither ground nor a root slide along the rope")?;
    Ok((place(pb)[0] * sb * sm, Some(sb * sm)))
}

/// Record a rope's diameter `d`, length `l`, stiffness `k`, breaking force, far end and start
/// gap, its pin's start pose, pivot and slide axis, and its face `a`, normal `n` and tie `t`.
fn record(
    rec: &mut ProvenanceRecorder,
    scope: &str,
    [d, l, k, fmax, far, g0]: [f64; 6],
    pin: &Pin,
    [a, n, t]: [[f64; 2]; 3],
) {
    let stiffness = "rope_modulus * metallic_area_factor * diameter^2 / length";
    let ceiling = "maximum_force / rope_stiffness";
    let (x0, turn) = (pin.start.s_m, pin.start.theta_rad);
    for (name, x, dims, why) in [
        ("diameter", d, LENGTH_DIMS, "state.diameter"),
        ("length", l, LENGTH_DIMS, "state.length"),
        ("rope_stiffness", k, STIFFNESS_DIMS, stiffness),
        ("maximum_force", fmax, FORCE_DIMS, "the breaking force"),
        ("maximum_penetration", fmax / k, LENGTH_DIMS, ceiling),
        ("far_end", far, LENGTH_DIMS, "side b's place along n"),
        ("start_s", x0, LENGTH_DIMS, "the slide's coordinate"),
        ("start_turn", turn, Dims::NONE, "side a's orientation"),
        ("start_gap", g0, LENGTH_DIMS, "minus the start stretch"),
    ] {
        rec.record_declared_field(name, x, dims, scope, why);
    }
    for (name, v, dims, why) in [
        ("face_point", a, LENGTH_DIMS, "far_end - length along n"),
        ("face_normal", n, Dims::NONE, "state.normal"),
        ("tip_offset", t, LENGTH_DIMS, "state.point, at turn 0"),
        ("pivot_at_s0", pin.p0, LENGTH_DIMS, "the pivot less x0 u"),
        ("slide_axis", pin.u, Dims::NONE, "the slide's axis"),
    ] {
        for (i, x) in v.into_iter().enumerate() {
            rec.record_declared_field(format!("{name}[{i}]"), x, dims, scope, why);
        }
    }
}

/// The tie is `:point` in side `a`'s frame, and the rope runs along `:normal`, a world axis from
/// the tie toward side `b`, pulling only along it. Its far end is side `b`'s place along it, and
/// the face lies `:length` before the far end, so the gap is the length less the tie's distance to
/// the far end along the rope: minus the stretch (a far end behind the tie leaves it slack). The
/// far end's own motion joins the contact's `b`. A step whose pull passes the breaking
/// `:maximum-force`, or whose stretch passes it over `K`, is refused: the rope does not break.
fn lower_rope(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredInterfaceOutput, LoweringError> {
    let scope = format!("interface:{}", ctx.interface.name);
    let inp = ctx.draft.input();
    let no = |why: &str| LoweringError::Invalid {
        item: scope.clone(),
        detail: why.to_owned(),
    };
    let DraftInterfaceKind::Rope { rope, state } = &ctx.interface.kind else {
        return Err(no("expected a rope"));
    };
    let get = |n: &str| {
        state
            .iter()
            .find(|(k, _)| k.name == n)
            .map_or(f64::NAN, |(_, q)| q.value)
    };
    let part = |f| owning_part_decl(inp, f).ok_or_else(|| no("a side has no part"));
    let pa = part(ctx.interface.feature_a)?;
    let pb = part(ctx.interface.feature_b)?;
    let mut rec = ProvenanceRecorder::default();
    let [d, l, fmax] = ["diameter", "length", "maximum_force"].map(get);
    // The card is read at the rope's own diameter too, so that its validity box holds it.
    let mut at = rope.clone();
    let key = ParameterKey::new("rope_diameter", LENGTH_DIMS);
    at.query_point.push((key, QtyAny::new(d, LENGTH_DIMS)));
    let mut card = |p: &str, dims: Dims| {
        let env = ctx.query_env();
        let label = format!("rope.{p}");
        let (s, _) = rec.query_material_property(&scope, ctx.cards, &at, p, &label, env)?;
        let fine = s.dims == dims && s.value.is_finite() && s.value > 0.0;
        fine.then_some(s.value)
            .ok_or_else(|| no(&format!("{label} is not positive")))
    };
    let e = card("rope_modulus", PRESSURE_DIMS)?;
    let f = card("metallic_area_factor", Dims::NONE)?;
    let k = e * f * d * d / l;
    let vec3 = |n: &str| ["x", "y", "z"].map(|a| get(&format!("{n}_{a}")));
    let (m, sm) = axis_of(vec3("normal")).ok_or_else(|| no(":normal is not a world axis"))?;
    let pin = tie(inp, pa, m).map_err(no)?;
    let (far, ratio) = far_end(ctx, graph, pb, (m, sm)).map_err(no)?;
    let n3: [f64; 3] = std::array::from_fn(|i| if i == m { sm } else { 0.0 });
    let a = pin.plane(n3.map(|c| c * (far - l)));
    let (n, t) = (pin.plane(n3), pin.plane(vec3("point")));
    let gap = PoseGap::new(pin.p0, pin.u, t, a, n).map_err(|source| LoweringError::Element {
        item: scope.clone(),
        source,
    })?;
    let g0 = gap.gap_m(&pin.start);
    record(&mut rec, &scope, [d, l, k, fmax, far, g0], &pin, [a, n, t]);
    let prov = format!("rope:{}:K={k:.6e}", ctx.interface.name);
    let law = Obstacle::new(vec![-1.0], 1, 1, vec![0.0], vec![1.0], k, 1.0, prov);
    let solve = ContactSolve {
        max_iterations: 64,
        maximum_force_n: fmax,
        maximum_penetration_m: fmax / k,
        force_absolute_tolerance_n: 1.0e-12,
        force_relative_tolerance: 1.0e-12,
    };
    let rope = law
        .and_then(|law| ContactInterface::new(law, solve))
        .and_then(ContactInterface::publishing_reaction)
        .map_err(|err| no(&err.to_string()))?;
    let name = format!("interface.{}", ctx.interface.name);
    let entity = Some(ctx.interface.entity);
    let node = graph.add_on_line(&name, entity, rope, ContactState::at(-g0))?;
    let b = graph.port(node, "b")?;
    match ratio {
        None => graph.bind_zero_boundary(b),
        Some(r) => {
            let setter = graph.resolve_entity_port(&inp.catalog, pb.entity, "mechanics");
            let missing = || LoweringError::MissingPort {
                item: scope.clone(),
                entity: pb.entity,
                port: "mechanics".to_owned(),
            };
            graph.attach_common_flow(setter.ok_or_else(missing)?, b, r);
        }
    }
    let pose = wire_pose(graph, ctx, (gap, &pin), node, &scope)?;
    let reaction = graph.port(node, "reaction_n")?;
    graph.expose_port(ctx.interface.entity, "reaction_n", reaction);
    let (property_receipts, parameter_sources) = rec.finish();
    Ok(LoweredInterfaceOutput {
        created_nodes: vec![name, pose],
        property_receipts,
        parameter_sources,
    })
}
