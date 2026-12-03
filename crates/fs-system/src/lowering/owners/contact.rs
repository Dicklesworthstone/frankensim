//! Normal Hertzian contact lowered onto `fs-dcontact::component::ContactInterface`.

use fs_dcontact::component::{ContactInterface, ContactSolve, ContactState};
use fs_dcontact::{Obstacle, hunt_crossley_loss_from_restitution};
use fs_qty::{Dims, QtyAny};
use fs_scenario::assembly::ParameterKey;
use fs_scenario::assembly::draft::{
    DraftAssemblyInput, DraftGeometrySource, DraftInterfaceKind, DraftPartDecl, JointDecl,
    JointKind, PrimitiveShape,
};
use fs_scenario::entity::EntityId;

use crate::NodeId;
use crate::elements::{Pose, PoseGap};
use crate::lowering::{
    FORCE_DIMS, HERTZ_CONTACT_FAMILY, InterfaceKindTag, InterfaceLoweringContext,
    InterfaceLoweringKey, LENGTH_DIMS, LoweredInterfaceOutput, LoweringError, LoweringGraph,
    LoweringRegistry, PRESSURE_DIMS, ProvenanceRecorder, VELOCITY_DIMS, attach_mech_endpoint,
    geometry_generator_label, owning_part_decl, resolve_geometry_fingerprint,
    route_dissipated_heat,
};

/// Register the card-less `HertzContact` interface constructor.
pub(crate) fn register(registry: &mut LoweringRegistry) -> Result<(), LoweringError> {
    let key = InterfaceLoweringKey::new(InterfaceKindTag::HertzContact, HERTZ_CONTACT_FAMILY);
    registry.register_interface_verified(
        key,
        &[
            "fs_dcontact::component::ContactInterface",
            "fs_system::elements::pose_gap::PoseGap",
        ],
        lower_hertz_contact,
    )
}

fn inv(scope: &str, detail: impl Into<String>) -> LoweringError {
    LoweringError::Invalid {
        item: scope.to_owned(),
        detail: detail.into(),
    }
}

fn inv_radius(geom: &DraftGeometrySource, scope: &str) -> Result<f64, LoweringError> {
    match geom {
        DraftGeometrySource::Primitive(PrimitiveShape::Sphere { radius })
            if radius.value.is_finite() && radius.value > 0.0 =>
        {
            Ok(1.0 / radius.value)
        }
        DraftGeometrySource::Primitive(PrimitiveShape::Box { .. })
        | DraftGeometrySource::TensionedDisk(_) => Ok(0.0),
        _ => Err(inv(
            scope,
            "HertzContact requires Sphere, Box, or TensionedDisk",
        )),
    }
}

fn check_strike_station(
    state: &[(ParameterKey, QtyAny)],
    parts: (&DraftPartDecl, &DraftPartDecl),
    rec: &mut ProvenanceRecorder,
    scope: &str,
) -> Result<(), LoweringError> {
    let get = |n| {
        state
            .iter()
            .find(|(k, _)| k.name == n)
            .map(|(_, q)| q.value)
    };
    let dec = get("station_x").zip(get("station_y"));
    let rad = |g: &DraftGeometrySource| match g {
        DraftGeometrySource::TensionedDisk(d) => (Some(d.radius.value), None),
        DraftGeometrySource::Primitive(PrimitiveShape::Sphere { radius }) => {
            (None, Some(radius.value))
        }
        _ => (None, None),
    };
    let ((da, sa), (db, sb)) = (rad(&parts.0.geometry), rad(&parts.1.geometry));
    let Some((r_disk, r_stick)) = da.zip(sb).or_else(|| db.zip(sa)) else {
        return dec.map_or(Ok(()), |_| {
            Err(inv(scope, "station_x/station_y requires TensionedDisk"))
        });
    };
    let (x, y, sx, sy) = dec.map_or(
        (0.0, 0.0, "not declared: 0", "not declared: 0"),
        |(x, y)| (x, y, "state.station_x", "state.station_y"),
    );
    let r_s = x.hypot(y);
    if !r_s.is_finite() || r_s + r_stick > r_disk {
        return Err(inv(
            scope,
            format!("strike station overhangs rim: {r_s:.6}+{r_stick:.6}>{r_disk:.6}"),
        ));
    }
    rec.record_declared_field("station_x", x, LENGTH_DIMS, scope, sx);
    rec.record_declared_field("station_y", y, LENGTH_DIMS, scope, sy);
    Ok(())
}

/// A contact whose side `a` turns on a revolute joint: the gap from its tip to a face of side
/// `b`'s box, the start pose, the tip's radius, and the parts the pose follows.
struct Turning {
    gap: PoseGap,
    pin: Pin,
    radius_m: f64,
}

/// A part's declared start position [m], zero if it declares none.
pub(super) fn place(p: &DraftPartDecl) -> [f64; 3] {
    p.initial
        .as_ref()
        .map_or([0.0; 3], |i| i.position.map(|q| q.value))
}

/// The world axis a vector lies on and its sign; `None` off the axes.
pub(super) fn axis_of(v: [f64; 3]) -> Option<(usize, f64)> {
    let mut on = (0..3).filter(|&i| v[i] != 0.0);
    let (k, more) = (on.next()?, on.next());
    more.is_none().then(|| (k, v[k].signum()))
}

/// The plane normal to the world axis `sk e_k`, in the right-handed basis `e1 = e_(k+1)`,
/// `e2 = n x e1` (indices mod 3), and a pose in it from `start`: a point carried from the pivot
/// `p0` at `s = 0`, `s` along `u`, turned `theta`. `theta` follows the part `turns`, `s` the
/// part `slides`, each a zero boundary when absent.
pub(super) struct Pin {
    pub(super) k: usize,
    pub(super) sk: f64,
    pub(super) p0: [f64; 2],
    pub(super) u: [f64; 2],
    pub(super) start: Pose,
    pub(super) turns: Option<EntityId>,
    pub(super) slides: Option<EntityId>,
}

impl Pin {
    /// A world vector's components in the plane.
    pub(super) fn plane(&self, v: [f64; 3]) -> [f64; 2] {
        [v[(self.k + 1) % 3], self.sk * v[(self.k + 2) % 3]]
    }
}

/// The pin of `pa`, the child of the revolute `joint`: its axis a world axis, its parent the
/// ground or a slide in its plane, whose coordinate is the pose's `s`.
pub(super) fn pin(
    inp: &DraftAssemblyInput,
    joint: &JointDecl,
    pa: &DraftPartDecl,
) -> Result<Pin, &'static str> {
    let (k, sk) = axis_of(joint.axis).ok_or("the joint's axis is not a world axis")?;
    let start = Pose {
        s_m: 0.0,
        theta_rad: 0.0,
    };
    let (turns, slides) = (Some(pa.entity), None);
    let mut pin = Pin {
        k,
        sk,
        p0: [0.0; 2],
        u: [1.0, 0.0],
        start,
        turns,
        slides,
    };
    if joint.parent != inp.root {
        let slide = inp.joints.iter().find(|j| j.child == joint.parent);
        let in_plane = |j: &&JointDecl| j.kind == JointKind::Prismatic && j.axis[k] == 0.0;
        let j = slide.filter(in_plane);
        let j = j.ok_or("the parent is neither ground nor an in-plane slide")?;
        let length = j.axis.iter().map(|a| a * a).sum::<f64>().sqrt();
        let body = inp.parts.iter().find(|p| p.entity == joint.parent);
        pin.start.s_m = body.map_or(0.0, |p| place(p)[0]);
        pin.u = pin.plane(j.axis.map(|c| c / length));
        pin.slides = Some(joint.parent);
    }
    let q = pa
        .initial
        .as_ref()
        .map_or([1.0, 0.0, 0.0, 0.0], |i| i.orientation);
    pin.start.theta_rad = 2.0 * (sk * q[1 + k]).atan2(q[0]);
    let (p, x0) = (pin.plane(place(pa)), pin.start.s_m);
    pin.p0 = [p[0] - x0 * pin.u[0], p[1] - x0 * pin.u[1]];
    Ok(pin)
}

/// The turning side of a Hertz contact, if side `a` is the child of a revolute joint, whose
/// axis must be `+-e_k`. The gap lies in the plane normal to it, in the right-handed basis
/// `e1 = e_(k+1)`, `e2 = n x e1` (indices mod 3), from `:point` (the tip in side `a`'s frame
/// at turn 0) to the face of side `b`'s box whose outward normal is `:normal`. The pose is the
/// parent's prismatic coordinate (none on the ground) and the child's turn.
fn turning(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &LoweringGraph,
    (pa, pb): (&DraftPartDecl, &DraftPartDecl),
    rec: &mut ProvenanceRecorder,
    scope: &str,
) -> Result<Option<Turning>, LoweringError> {
    let inp = ctx.draft.input();
    let DraftInterfaceKind::HertzContact { state } = &ctx.interface.kind else {
        return Ok(None);
    };
    let get = |n: &str| Some(state.iter().find(|(k, _)| k.name == n)?.1.value);
    let no = |why: &str| Err(inv(scope, why));
    let mut pins = inp.joints.iter().filter(|j| j.kind == JointKind::Revolute);
    let (joint, radius_m) = match (pins.find(|j| j.child == pa.entity), get("tip_radius")) {
        (None, None) => return Ok(None),
        (Some(j), Some(r)) => (j, r),
        _ => return no("side a turns iff the contact declares :tip-radius"),
    };
    if get("gap").is_some() {
        return no("the pose sets the gap: :gap refuses");
    }
    if !graph.is_ground_feature(&inp.catalog, ctx.interface.feature_b, inp.root) {
        return no("side b moves; the tip strikes a face of a ground part");
    }
    let DraftGeometrySource::Primitive(PrimitiveShape::Box { lx, ly, lz }) = &pb.geometry else {
        return no("side b is not a box, whose face the tip strikes");
    };
    let turned = |q: &[f64; 4]| q[1..].iter().any(|c| *c != 0.0);
    if pb.initial.as_ref().is_some_and(|i| turned(&i.orientation)) {
        return no("side b's box is turned; its faces must lie on the axes");
    }
    let pin = pin(inp, joint, pa).map_err(|why| inv(scope, why))?;
    let k = pin.k;
    let vec3 = |n: &str| ["x", "y", "z"].map(|a| get(&format!("{n}_{a}")).unwrap_or(0.0));
    let Some((m, sm)) = axis_of(vec3("normal")).filter(|&(m, _)| m != k) else {
        return no(":normal is not an in-plane axis of side b's box");
    };
    let (size, point) = ([lx.value, ly.value, lz.value], vec3("point"));
    let (pivot, mut face) = (place(pa), place(pb));
    if (pivot[k] + point[k] - face[k]).abs() > size[k] / 2.0 {
        return no("the tip passes beside side b's box along the axis");
    }
    face[m] += sm * size[m] / 2.0;
    let normal: [f64; 3] = std::array::from_fn(|i| if i == m { sm } else { 0.0 });
    let (span, depth, p0, u, start) = (size[3 - k - m], size[m], pin.p0, pin.u, pin.start);
    let (a, n, d) = (pin.plane(face), pin.plane(normal), pin.plane(point));
    let gap = PoseGap::new(p0, u, d, a, n)
        .and_then(|g| g.bounded([-span / 2.0, span / 2.0], depth))
        .map_err(|source| LoweringError::Element {
            item: scope.to_owned(),
            source,
        })?;
    let g0 = gap.gap_m(&start);
    // A pressed start is declared: `:initial-closure` is the pose's closure to 1e-6 of it.
    match get("initial_closure") {
        Some(c) if !((c + g0).abs() <= 1.0e-6 * g0.abs()) => {
            let why = format!(":initial-closure {c:e} m is not the pose's {:e} m", -g0);
            return no(&why);
        }
        Some(c) => {
            let why = "state.initial_closure, checked against the pose's";
            rec.record_declared_field("declared_closure", c, LENGTH_DIMS, scope, why);
        }
        None if !(g0 > 0.0) => {
            let why = format!("the tip overlaps side b's face: gap {g0:e} m, undeclared");
            return no(&why);
        }
        None => {}
    }
    record_face(rec, scope, pb, m, [a, n, d, p0, u], [sm, span, depth]);
    let (x0, turn) = (start.s_m, start.theta_rad);
    for (name, x, dims, why) in [
        ("start_s", x0, LENGTH_DIMS, "the parent's coordinate"),
        ("start_turn", turn, Dims::NONE, "side a's orientation"),
        ("start_gap", g0, LENGTH_DIMS, "the gap at the start pose"),
    ] {
        rec.record_declared_field(name, x, dims, scope, why);
    }
    Ok(Some(Turning { gap, pin, radius_m }))
}

/// Record a turning contact's face from side `b`'s box (centre `a`, normal axis `m` of sign
/// `sm`, span and depth) and its declared normal `n`, tip `d`, pivot `p0` and slide axis `u`.
fn record_face(
    rec: &mut ProvenanceRecorder,
    scope: &str,
    pb: &DraftPartDecl,
    m: usize,
    [a, n, d, p0, u]: [[f64; 2]; 5],
    [sm, span, depth]: [f64; 3],
) {
    let (sign, axis) = (if sm > 0.0 { "+" } else { "-" }, ["x", "y", "z"][m]);
    let face_of = format!("part `{}`, face {sign}{axis} of its box", pb.name);
    let fp = resolve_geometry_fingerprint(&pb.geometry);
    let generator = geometry_generator_label(&pb.geometry);
    for (name, value, why) in [
        ("face_point[0]", a[0], "centre"),
        ("face_point[1]", a[1], "centre"),
        ("face_span", span, "size along the face"),
        ("face_depth", depth, "size along the normal"),
    ] {
        let why = format!("{face_of}: its {why}");
        rec.record_geometry_derived(name, value, LENGTH_DIMS, fp, &generator, why);
    }
    for (name, v, dims, why) in [
        ("face_normal", n, Dims::NONE, "state.normal"),
        ("tip_offset", d, LENGTH_DIMS, "state.point, at turn 0"),
        ("pivot_at_s0", p0, LENGTH_DIMS, "side a's place less x0 u"),
        ("slide_axis", u, Dims::NONE, "the parent's slide axis"),
    ] {
        for (i, x) in v.into_iter().enumerate() {
            rec.record_declared_field(format!("{name}[{i}]"), x, dims, scope, why);
        }
    }
}

/// Join a contact's pose gap: its `gap` to the contact's `a`, its `theta` to the turning part's
/// rotation and its `s` to the sliding part's mechanics (zero boundaries when absent). A
/// junction hands a member minus its ratio times the body's rate, so ratio `-1` gives the pose
/// the bodies' own rates: `s` is the slide's coordinate and `theta` the turn.
pub(super) fn wire_pose(
    graph: &mut LoweringGraph,
    ctx: &InterfaceLoweringContext<'_>,
    (gap, pin): (PoseGap, &Pin),
    contact: NodeId,
    scope: &str,
) -> Result<String, LoweringError> {
    let catalog = &ctx.draft.input().catalog;
    let name = format!("interface.{}.pose", ctx.interface.name);
    let node = graph.add_with_tangent(&name, Some(ctx.interface.entity), gap, pin.start)?;
    let (a, gap) = (graph.port(contact, "a")?, graph.port(node, "gap")?);
    graph.builder_mut().bond(a, gap)?;
    let (turn, slide) = (graph.port(node, "theta")?, graph.port(node, "s")?);
    for (port, body, kind) in [
        (turn, pin.turns, "rotation"),
        (slide, pin.slides, "mechanics"),
    ] {
        let Some(body) = body else {
            graph.bind_zero_boundary(port);
            continue;
        };
        let missing = || LoweringError::MissingPort {
            item: scope.to_owned(),
            entity: body,
            port: kind.to_owned(),
        };
        let setter = graph.resolve_entity_port(catalog, body, kind);
        graph.attach_common_flow(setter.ok_or_else(missing)?, port, -1.0);
    }
    Ok(name)
}

fn elastic_pair(
    ctx: &InterfaceLoweringContext<'_>,
    parts: (&DraftPartDecl, &DraftPartDecl),
    rec: &mut ProvenanceRecorder,
    scope: &str,
) -> Result<f64, LoweringError> {
    let env = ctx.query_env();
    let mut one = |part: &DraftPartDecl, side: &str| {
        let mr = part
            .materials
            .first()
            .ok_or_else(|| inv(scope, format!("{side} has no material")))?;
        let mut q = |p: &str| {
            rec.query_material_property(scope, ctx.cards, mr, p, &format!("{side}.{p}"), env)
                .map(|(s, _)| s)
        };
        let (e, nu) = (q("young_modulus")?, q("poisson_ratio")?);
        if e.dims != PRESSURE_DIMS || !(e.value.is_finite() && e.value > 0.0) {
            return Err(inv(scope, format!("{side}.young_modulus invalid [Pa]")));
        }
        if nu.dims != Dims::NONE || !(nu.value.is_finite() && nu.value > -1.0 && nu.value < 0.5) {
            return Err(inv(scope, format!("{side}.poisson_ratio out of (-1,0.5)")));
        }
        Ok((e.value, nu.value))
    };
    let ((ea, nua), (eb, nub)) = (one(parts.0, "side_a")?, one(parts.1, "side_b")?);
    Ok(1.0 / ((1.0 - nua * nua) / ea + (1.0 - nub * nub) / eb))
}

fn build_hertz(
    ctx: &InterfaceLoweringContext<'_>,
    (e_star, r_star): (f64, f64),
    start: Option<f64>,
    rec: &mut ProvenanceRecorder,
    scope: &str,
) -> Result<(ContactInterface, f64, f64), LoweringError> {
    let DraftInterfaceKind::HertzContact { state } = &ctx.interface.kind else {
        return Err(inv(scope, "expected HertzContact interface"));
    };
    let get = |n| {
        state
            .iter()
            .find(|(k, _)| k.name == n)
            .map(|(_, q)| q.value)
    };
    let max_f = get("maximum_force").ok_or_else(|| inv(scope, "missing maximum_force"))?;
    let max_p =
        get("maximum_penetration").ok_or_else(|| inv(scope, "missing maximum_penetration"))?;
    let (gap, gap_src) = match get("gap") {
        Some(v) => (v, "state.gap"),
        None => (0.0, "not declared: 0"),
    };
    // The reaction's absolute tolerance, 1e-12 N unless declared: a stiff law's force can step by
    // more than that between neighbouring closures (O3b's strut at dt / 2).
    let tol = get("force_tolerance");
    if let Some(t) = tol {
        let src = "state.force_tolerance";
        rec.record_declared_field("force_tolerance", t, FORCE_DIMS, scope, src);
    }
    let (init_x, init_src) = match (start, get("initial_closure")) {
        (Some(c), _) => (c, "-start_gap: the pose's"),
        (None, Some(v)) => (v, "state.initial_closure"),
        (None, None) => (0.0, "not declared: 0"),
    };
    let k_h = (4.0 / 3.0) * e_star * r_star.sqrt();
    let ef = "1/((1-nu_a^2)/E_a+(1-nu_b^2)/E_b)";
    for (k, v, d, f) in [
        ("effective_modulus", e_star, PRESSURE_DIMS, ef),
        ("hertz_exponent", 1.5, Dims::NONE, "Hertz spherical law"),
        ("maximum_force", max_f, FORCE_DIMS, "state.maximum_force"),
        (
            "maximum_penetration",
            max_p,
            LENGTH_DIMS,
            "state.maximum_penetration",
        ),
        ("gap", gap, LENGTH_DIMS, gap_src),
        ("initial_closure", init_x, LENGTH_DIMS, init_src),
    ] {
        rec.record_declared_field(k, v, d, scope, f);
    }
    let chi = match (get("restitution"), get("approach_speed")) {
        (Some(e), Some(v0)) => {
            rec.record_declared_field("restitution", e, Dims::NONE, scope, "state.restitution");
            rec.record_declared_field(
                "approach_speed",
                v0,
                VELOCITY_DIMS,
                scope,
                "state.approach_speed",
            );
            hunt_crossley_loss_from_restitution(e, v0).map_err(|err| inv(scope, err.to_string()))?
        }
        (None, None) => 0.0,
        _ => return Err(inv(scope, "restitution and approach_speed pair required")),
    };
    let nm = &ctx.interface.name;
    let prov = format!("hertz-contact:{nm}:E*={e_star:.6e},R*={r_star:.6e}");
    let mut law = Obstacle::new(vec![-1.0], 1, 1, vec![gap], vec![1.0], k_h, 1.5, prov)
        .map_err(|err| inv(scope, err.to_string()))?;
    if chi > 0.0 {
        law = law
            .with_internal_loss(chi)
            .map_err(|e| inv(scope, e.to_string()))?;
    }
    let solve = ContactSolve {
        max_iterations: 64,
        maximum_force_n: max_f,
        maximum_penetration_m: max_p,
        force_absolute_tolerance_n: tol.unwrap_or(1.0e-12),
        force_relative_tolerance: 1.0e-12,
    };
    let iface = ContactInterface::new(law, solve)
        .and_then(ContactInterface::publishing_reaction)
        .map_err(|err| inv(scope, err.to_string()))?;
    Ok((iface, init_x, chi))
}

fn lower_hertz_contact(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredInterfaceOutput, LoweringError> {
    let scope = format!("interface:{}", ctx.interface.name);
    let inp = ctx.draft.input();
    let (fa, fb) = (ctx.interface.feature_a, ctx.interface.feature_b);
    let part = |f, s| owning_part_decl(inp, f).ok_or_else(|| inv(&scope, s));
    let (pa, pb) = (
        part(fa, "feature_a has no part")?,
        part(fb, "feature_b has no part")?,
    );
    let mut rec = ProvenanceRecorder::default();
    let e_star = elastic_pair(ctx, (pa, pb), &mut rec, &scope)?;
    let tip = turning(ctx, graph, (pa, pb), &mut rec, &scope)?;
    let (ir_a, ir_b) = (
        inv_radius(&pa.geometry, &scope)?,
        inv_radius(&pb.geometry, &scope)?,
    );
    let ir_star = ir_a + ir_b;
    if tip.is_none() && !(ir_star.is_finite() && ir_star > 0.0) {
        return Err(inv(&scope, "HertzContact refuses flat-on-flat geometry"));
    }
    let DraftInterfaceKind::HertzContact { state } = &ctx.interface.kind else {
        return Err(inv(&scope, "expected HertzContact interface"));
    };
    check_strike_station(state, (pa, pb), &mut rec, &scope)?;
    let r_star = tip.as_ref().map_or(1.0 / ir_star, |t| t.radius_m);
    let curved = if ir_a > 0.0 { pa } else { pb };
    if tip.is_some() {
        let why = "state.tip_radius, declared: not from the parts' shapes";
        rec.record_declared_field("effective_radius", r_star, LENGTH_DIMS, &scope, why);
    } else {
        rec.record_geometry_derived(
            "effective_radius",
            r_star,
            LENGTH_DIMS,
            resolve_geometry_fingerprint(&curved.geometry),
            geometry_generator_label(&curved.geometry),
            "1/(1/Ra+1/Rb)",
        );
    }
    let start = tip.as_ref().map(|t| -t.gap.gap_m(&t.pin.start));
    let (contact, init_x, chi) = build_hertz(ctx, (e_star, r_star), start, &mut rec, &scope)?;
    let name = format!("interface.{}", ctx.interface.name);
    let st = ContactState::at(init_x);
    let node = graph.add_on_line(&name, Some(ctx.interface.entity), contact, st)?;
    // A turning side `a` joins the contact through its pose gap instead (`wire_pose`).
    let skip = usize::from(tip.is_some());
    for (feat, pname) in [(fa, "a"), (fb, "b")].into_iter().skip(skip) {
        let p = graph.port(node, pname)?;
        attach_mech_endpoint(graph, &inp.catalog, feat, inp.root, p, &scope)?;
    }
    let wire = |t: Turning| wire_pose(graph, ctx, (t.gap, &t.pin), node, &scope);
    let pose = tip.map(wire).transpose()?;
    let rn = graph.port(node, "reaction_n")?;
    graph.expose_port(ctx.interface.entity, "reaction_n", rn);
    if chi > 0.0 {
        let (h, t) = (graph.port(node, "heat")?, ctx.ambient_temperature_k());
        route_dissipated_heat(
            graph,
            &inp.catalog,
            inp.root,
            h,
            fa,
            Some(fb),
            t,
            &scope,
            &mut rec,
        )?;
    }
    let (property_receipts, parameter_sources) = rec.finish();
    Ok(LoweredInterfaceOutput {
        created_nodes: [Some(name), pose].into_iter().flatten().collect(),
        property_receipts,
        parameter_sources,
    })
}
