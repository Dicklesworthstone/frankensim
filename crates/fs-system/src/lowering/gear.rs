//! Kinematic joints (prismatic, revolute, fixed, 1-DOF), gravity weight,
//! revolute inertia helpers, and involute gear-mesh lowering constructors.

#![deny(unsafe_code)]

use super::*;

/// The unit axis and scope of the revolute joint whose child the part is, if
/// one is. A child of a second joint is refused by name: a lumped body has one
/// coordinate.
pub(super) fn revolute_axis(
    ctx: &PartLoweringContext<'_>,
    scope: &str,
) -> Result<Option<([f64; 3], String)>, LoweringError> {
    let all = &ctx.draft.input().joints;
    let mut joints = all.iter().filter(|j| j.child == ctx.part.entity);
    let Some(first) = joints.clone().find(|j| j.kind == JointKind::Revolute) else {
        return Ok(None);
    };
    if let Some(other) = joints.find(|j| j.name != first.name) {
        let detail = format!(
            "the child of revolute joint `{}` is also the child of {} joint `{}`: a lumped \
             body has one coordinate",
            first.name,
            JointLoweringKey(other.kind).as_str(),
            other.name,
        );
        return Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail,
        });
    }
    let length = first.axis.iter().map(|a| a * a).sum::<f64>().sqrt();
    let n = first.axis.map(|a| a / length);
    Ok(Some((n, format!("joint:{}", first.name))))
}


/// The rotational `Mass` `rho n^T J n` of a revolute child of density and volume
/// `[rho, vol]` about the unit axis `n` of its joint `joint`: a primitive
/// solid (`Box`, `Cylinder`, or `Sphere`) whose principal inertia tensor `J`
/// about its centroidal pivot is closed-form along its body axes.
pub(super) fn revolute_mass(
    ctx: &PartLoweringContext<'_>,
    [rho, vol]: [f64; 2],
    n: [f64; 3],
    scale: Option<f64>,
    joint: &str,
    scope: &str,
    recorder: &mut ProvenanceRecorder,
) -> Result<Mass, LoweringError> {
    let (j, j_formula, j_scaled_formula) = match &ctx.part.geometry {
        DraftGeometrySource::Primitive(PrimitiveShape::Box { lx, ly, lz }) => {
            let [x, y, z] = [lx.value, ly.value, lz.value].map(|l| l * l);
            (
                [y + z, x + z, x + y].map(|s| vol * s / 12.0),
                "I = density * n^T J n, J = V diag(ly^2 + lz^2, lx^2 + lz^2, lx^2 + ly^2) / 12",
                "I = lambda^2 * density * n^T J n, J = V diag(ly^2 + lz^2, lx^2 + lz^2, lx^2 + ly^2) / 12",
            )
        }
        DraftGeometrySource::Primitive(PrimitiveShape::Cylinder { radius, height }) => {
            let r2 = radius.value * radius.value;
            let h2 = height.value * height.value;
            let j_trans = vol * (3.0 * r2 + h2) / 12.0;
            let j_axial = 0.5 * vol * r2;
            (
                [j_trans, j_trans, j_axial],
                "I = density * n^T J n, J = V diag((3 r^2 + h^2)/12, (3 r^2 + h^2)/12, r^2/2)",
                "I = lambda^2 * density * n^T J n, J = V diag((3 r^2 + h^2)/12, (3 r^2 + h^2)/12, r^2/2)",
            )
        }
        DraftGeometrySource::Primitive(PrimitiveShape::Sphere { radius }) => {
            let j_iso = 0.4 * vol * radius.value * radius.value;
            (
                [j_iso, j_iso, j_iso],
                "I = density * (2/5) V r^2",
                "I = lambda^2 * density * (2/5) V r^2",
            )
        }
        _ => {
            return Err(LoweringError::Invalid {
                item: scope.to_owned(),
                detail: "a revolute child needs a box, cylinder, or sphere whose inertia about \
                         its centroid, its pivot, is closed-form"
                    .to_owned(),
            });
        }
    };
    for (i, n_i) in n.iter().enumerate() {
        let (name, field) = (format!("axis_unit[{i}]"), format!("axis[{i}]"));
        recorder.record_declared_field(name, *n_i, Dims::NONE, joint, field);
    }
    let base_inertia = rho * j.iter().zip(n).map(|(j, n)| j * n * n).sum::<f64>();
    let (inertia, inertia_formula) = match scale {
        Some(lambda) => (base_inertia * lambda * lambda, j_scaled_formula),
        None => (base_inertia, j_formula),
    };
    recorder.record_geometry_derived(
        "moment_of_inertia",
        inertia,
        INERTIA_DIMS,
        ctx.geometry_fingerprint,
        geometry_generator_label(&ctx.part.geometry),
        inertia_formula,
    );
    Mass::in_domain(PortKind::RotationalTorqueAngularVelocity, inertia).map_err(|source| {
        LoweringError::Element {
            item: scope.to_owned(),
            source,
        }
    })
}

/// Refuses a revolute joint whose parent turns: it is lowered only on a parent
/// that translates, which does not turn, or on the ground.
fn refuse_turning_parent(
    ctx: &JointLoweringContext<'_>,
    graph: &LoweringGraph,
    scope: &str,
) -> Result<(), LoweringError> {
    if graph.entity_port(ctx.joint.parent, "rotation").is_none() {
        return Ok(());
    }
    Err(LoweringError::Invalid {
        item: scope.to_owned(),
        detail: "its parent turns; a revolute joint is lowered only on a parent that \
                 translates or on the ground"
            .to_owned(),
    })
}

/// The start of a revolute child about its unit axis `n`: its orientation must
/// be a turn about `n`, `2 atan2(v . n, w)`, and its angular velocity must lie
/// along `n`. Its position is the pivot's place, not a coordinate, and it may
/// not translate.
/// The turn about the unit axis `n` of the start orientation `q` (`[w, x, y, z]`).
fn start_turn(q: [f64; 4], n: [f64; 3]) -> f64 {
    let v = [q[1], q[2], q[3]];
    let half = v.iter().zip(n).map(|(v, n)| v * n).sum::<f64>();
    2.0 * half.atan2(q[0])
}

pub(super) fn revolute_initial_motion(
    init: &fs_scenario::assembly::draft::DraftInitialState,
    scope: &str,
    n: [f64; 3],
    rec: &mut ProvenanceRecorder,
) -> Result<Motion, LoweringError> {
    let refuse = |field: &str, val: String| LoweringError::Invalid {
        item: scope.to_owned(),
        detail: format!(
            "a revolute child turns about its joint's axis only; it refuses {field} = {val}"
        ),
    };
    let along = |v: [f64; 3]| v.iter().zip(n).map(|(v, n)| v * n).sum::<f64>();
    let off = |v: [f64; 3], a: f64| v.iter().zip(n).any(|(v, n)| (v - a * n).abs() > 1.0e-12);
    let q = init.orientation;
    let half = along([q[1], q[2], q[3]]);
    if off([q[1], q[2], q[3]], half) {
        return Err(refuse("initial.orientation", format!("{q:?}")));
    }
    let omega = init.angular_velocity.map(|w| w.value);
    let spin = along(omega);
    if off(omega, spin) {
        return Err(refuse("initial.angular_velocity", format!("{omega:?}")));
    }
    if init.linear_velocity.iter().any(|v| v.value != 0.0) {
        let v = init.linear_velocity.map(|v| v.value);
        return Err(refuse("initial.linear_velocity", format!("{v:?}")));
    }
    let turn = start_turn(q, n);
    let (name, field) = ("initial_turn_rad", "initial.orientation");
    rec.record_declared_field(name, turn, Dims::NONE, scope, field);
    let (name, field) = ("initial_angular_velocity_rad_s", "initial.angular_velocity");
    rec.record_declared_field(name, spin, FREQUENCY_DIMS, scope, field);
    Ok(Motion {
        position_m: turn,
        velocity_m_s: spin,
    })
}


pub(super) fn gear_mass(
    ctx: &PartLoweringContext<'_>,
    rho: f64,
    scale: Option<f64>,
    scope: &str,
    gen_label: &str,
    recorder: &mut ProvenanceRecorder,
) -> Result<Mass, LoweringError> {
    let (i_over_rho, formula) =
        geometry_polar_inertia_over_rho(&ctx.part.geometry).ok_or_else(|| {
            LoweringError::Invalid {
                item: scope.to_owned(),
                detail: "cannot compute rotational inertia for gear geometry".to_owned(),
            }
        })?;
    let base = rho * i_over_rho;
    let (inertia, inertia_formula) = scale.map_or_else(
        || (base, formula.to_owned()),
        |lambda| (base * lambda * lambda, format!("({formula}) * lambda^2")),
    );
    recorder.record_geometry_derived(
        "moment_of_inertia",
        inertia,
        INERTIA_DIMS,
        ctx.geometry_fingerprint,
        gen_label,
        inertia_formula,
    );
    Mass::in_domain(PortKind::RotationalTorqueAngularVelocity, inertia).map_err(|source| {
        LoweringError::Element {
            item: scope.to_owned(),
            source,
        }
    })
}


pub(super) fn lower_prismatic_joint(
    ctx: &JointLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredJointOutput, LoweringError> {
    lower_1dof_joint(
        ctx,
        graph,
        PortKind::MechanicalForceVelocity,
        "mechanics",
        STIFFNESS_DIMS,
        DAMPING_DIMS,
    )
}

pub(super) fn lower_revolute_joint(
    ctx: &JointLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredJointOutput, LoweringError> {
    lower_1dof_joint(
        ctx,
        graph,
        PortKind::RotationalTorqueAngularVelocity,
        "rotation",
        TORSIONAL_STIFFNESS_DIMS,
        TORSIONAL_DAMPING_DIMS,
    )
}

pub(super) fn lower_fixed_joint(
    ctx: &JointLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredJointOutput, LoweringError> {
    let scope = format!("joint:{}", ctx.joint.name);
    let stiffness = ctx.joint.stiffness.ok_or_else(|| LoweringError::Invalid {
        item: scope.clone(),
        detail:
            "lumped fixed joint requires explicit finite stiffness to realize as a compliant tie"
                .to_owned(),
    })?;
    if stiffness.value <= 0.0 {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "lumped fixed joint requires positive stiffness to realize as a compliant tie"
                .to_owned(),
        });
    }
    lower_1dof_joint(
        ctx,
        graph,
        PortKind::MechanicalForceVelocity,
        "mechanics",
        STIFFNESS_DIMS,
        DAMPING_DIMS,
    )
}

/// The extension a joint's spring starts at: zero, unloaded at the child's start, unless the
/// joint declares a `rest`, where it is the rest less the child's start turn (the extension
/// falls as the child turns on). The draft admits a rest on a revolute joint with a positive
/// stiffness only.
fn spring_start(ctx: &JointLoweringContext<'_>, scope: &str, rec: &mut ProvenanceRecorder) -> f64 {
    let Some(rest) = ctx.joint.rest else {
        return 0.0;
    };
    rec.record_declared_field("rest", rest.value, Dims::NONE, scope, "rest");
    let parts = &ctx.draft.input().parts;
    let child = parts.iter().find(|p| p.entity == ctx.joint.child);
    let length = ctx.joint.axis.iter().map(|a| a * a).sum::<f64>().sqrt();
    let n = ctx.joint.axis.map(|a| a / length);
    let start = child.and_then(|p| p.initial.as_ref());
    rest.value - start.map_or(0.0, |init| start_turn(init.orientation, n))
}

fn lower_1dof_joint(
    ctx: &JointLoweringContext<'_>,
    graph: &mut LoweringGraph,
    domain: PortKind,
    preferred_port: &str,
    stiffness_dims: Dims,
    damping_dims: Dims,
) -> Result<LoweredJointOutput, LoweringError> {
    let scope = format!("joint:{}", ctx.joint.name);
    if ctx.joint.limits.is_some() {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "joint travel limits require a contact/stop law; the lumped joint does not implement them"
                .to_owned(),
        });
    }
    if ctx.joint.armature.is_some() || ctx.joint.frictionloss.is_some() {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "joint `:armature` and `:frictionloss` require lowering through `owners.mbd.articulated-tree`"
                .to_owned(),
        });
    }
    for (field, value, expected) in [
        ("stiffness", ctx.joint.stiffness, stiffness_dims),
        ("damping", ctx.joint.damping, damping_dims),
    ] {
        if let Some(value) = value
            && value.dims != expected
        {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!(
                    "{field} dimensions {:?} do not match {} joint dimensions {:?}",
                    value.dims.0,
                    JointLoweringKey(ctx.joint.kind).as_str(),
                    expected.0,
                ),
            });
        }
    }
    if ctx.joint.kind == JointKind::Prismatic {
        let unit = |joint: &JointDecl| {
            let length = joint.axis.iter().map(|a| a * a).sum::<f64>().sqrt();
            joint.axis.map(|a| a / length)
        };
        let axis = unit(ctx.joint);
        for other in
            ctx.draft.input().joints.iter().filter(|joint| {
                joint.child == ctx.joint.child && joint.kind == JointKind::Prismatic
            })
        {
            if other.frame != ctx.joint.frame
                || axis
                    .iter()
                    .zip(unit(other))
                    .any(|(a, b)| (a - b).abs() > 8.0 * f64::EPSILON)
            {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: format!(
                        "another prismatic joint `{}` of this child has a different oriented axis or frame; a lumped body moves along one axis",
                        other.name,
                    ),
                });
            }
        }
    }
    let mut recorder = ProvenanceRecorder::default();
    let mut created_nodes = Vec::new();
    let root = ctx.draft.input().root;

    let child_port = graph
        .entity_port(ctx.joint.child, preferred_port)
        .or_else(|| graph.entity_port(ctx.joint.child, "mechanics"))
        .ok_or_else(|| LoweringError::MissingPort {
            item: scope.clone(),
            entity: ctx.joint.child,
            port: preferred_port.to_owned(),
        })?;
    let mut parent_port = if ctx.joint.parent == root {
        None
    } else {
        Some(
            graph
                .entity_port(ctx.joint.parent, preferred_port)
                .or_else(|| graph.entity_port(ctx.joint.parent, "mechanics"))
                .ok_or_else(|| LoweringError::MissingPort {
                    item: scope.clone(),
                    entity: ctx.joint.parent,
                    port: preferred_port.to_owned(),
                })?,
        )
    };
    if ctx.joint.kind == JointKind::Revolute {
        // A parent that translates does not turn: the far end is the ground.
        refuse_turning_parent(ctx, graph, &scope)?;
        parent_port = None;
    }

    if let Some(k) = ctx.joint.stiffness
        && k.value > 0.0
    {
        recorder.record_declared_field("stiffness", k.value, stiffness_dims, &scope, "stiffness");
        let spring =
            Spring::in_domain(domain, k.value, 0.0).map_err(|source| LoweringError::Element {
                item: scope.clone(),
                source,
            })?;
        let suffix = if ctx.joint.kind == JointKind::Fixed {
            "tie"
        } else {
            "spring"
        };
        let name = format!("joint.{}.{suffix}", ctx.joint.name);
        let stretch = spring_start(ctx, &scope, &mut recorder);
        let node = graph.add_with_tangent_and_residual(&name, None, spring, stretch)?;
        let a = graph.port(node, "a")?;
        let b = graph.port(node, "b")?;
        graph.attach_common_flow(child_port, a, 1.0);
        match parent_port {
            Some(p) => graph.attach_common_flow(p, b, 1.0),
            None => graph.bind_zero_boundary(b),
        }
        created_nodes.push(name);
    }

    if let Some(c) = ctx.joint.damping
        && c.value > 0.0
    {
        recorder.record_declared_field("damping", c.value, damping_dims, &scope, "damping");
        let damper =
            Damper::in_domain(domain, c.value).map_err(|source| LoweringError::Element {
                item: scope.clone(),
                source,
            })?;
        let name = format!("joint.{}.damper", ctx.joint.name);
        let node = graph.add_with_tangent_and_residual(&name, None, damper, ())?;
        let a = graph.port(node, "a")?;
        let b = graph.port(node, "b")?;
        let heat = graph.port(node, "heat")?;
        graph.attach_common_flow(child_port, a, 1.0);
        match parent_port {
            Some(p) => graph.attach_common_flow(p, b, 1.0),
            None => graph.bind_zero_boundary(b),
        }
        route_dissipated_heat(
            graph,
            &ctx.draft.input().catalog,
            root,
            heat,
            ctx.joint.child,
            (ctx.joint.parent != root).then_some(ctx.joint.parent),
            ctx.draft.input().environment.base.ambient_temperature.value,
            &scope,
            &mut recorder,
        )?;
        created_nodes.push(name);
    }

    mount_spring(ctx, graph, child_port, parent_port, &scope, &mut recorder)?;

    if ctx.joint.kind == JointKind::Prismatic
        && let Some(name) = lower_weight(ctx, graph, child_port, &scope, &mut recorder)?
    {
        created_nodes.push(name);
    }

    if created_nodes.is_empty() && ctx.joint.spring.is_none() {
        // The free coordinate still needs a terminated effort input when no
        // source or interface drives it. A zero-effort member is additive, so
        // later declared sources join the same hub without being overwritten.
        let value = Waveform::constant(0.0).map_err(|source| LoweringError::Element {
            item: scope.clone(),
            source,
        })?;
        let name = format!("joint.{}.free", ctx.joint.name);
        let node = graph.add_with_tangent_and_residual(
            &name,
            None,
            Force::in_domain(domain, value),
            SourceAccount::default(),
        )?;
        let port = graph.port(node, "p")?;
        graph.attach_common_flow(child_port, port, 1.0);
        recorder.record_declared_field(
            "free_effort",
            0.0,
            domain.canonical_effort_dimensions(),
            &scope,
            "unconstrained coordinate: no spring, damping or weight",
        );
        created_nodes.push(name);
    }

    let (_, parameter_sources) = recorder.finish();
    Ok(LoweredJointOutput {
        created_nodes,
        parameter_sources,
    })
}

/// Binds the spring part a joint mounts, if any: its end `a` to the child's port and its
/// end `b` to the parent's, or to the ground. The part's own lowering made the spring.
fn mount_spring(
    ctx: &JointLoweringContext<'_>,
    graph: &mut LoweringGraph,
    child_port: PortRef,
    parent_port: Option<PortRef>,
    scope: &str,
    recorder: &mut ProvenanceRecorder,
) -> Result<(), LoweringError> {
    let Some(spring) = ctx.joint.spring else {
        return Ok(());
    };
    recorder.record_declared_field("mounted_spring", 1.0, Dims::NONE, scope, "spring");
    let end = |p: &str| {
        graph
            .entity_port(spring, p)
            .ok_or_else(|| LoweringError::MissingPort {
                item: scope.to_owned(),
                entity: spring,
                port: p.to_owned(),
            })
    };
    let (sa, sb) = (end("a")?, end("b")?);
    graph.attach_common_flow(child_port, sa, 1.0);
    match parent_port {
        Some(p) => graph.attach_common_flow(p, sb, 1.0),
        None => graph.bind_zero_boundary(sb),
    }
    Ok(())
}

/// The weight of a prismatic joint's child: the constant force `m (g . n)` on
/// its port, `m` its recorded mass, `g` the environment's gravity and `n` the
/// joint's unit axis. `None` when `g . n = 0`, or when an earlier prismatic
/// joint gave the child the same `g . n`: a child is weighed once.
pub(super) fn lower_weight(
    ctx: &JointLoweringContext<'_>,
    graph: &mut LoweringGraph,
    child_port: PortRef,
    scope: &str,
    recorder: &mut ProvenanceRecorder,
) -> Result<Option<String>, LoweringError> {
    let gravity = &ctx.draft.input().environment.base.gravity;
    let length = ctx.joint.axis.iter().map(|a| a * a).sum::<f64>().sqrt();
    let unit = ctx.joint.axis.map(|a| a / length);
    let along: f64 = gravity.iter().zip(unit).map(|(g, n)| g.value * n).sum();
    let refuse = |detail: String| LoweringError::Invalid {
        item: scope.to_owned(),
        detail,
    };
    if let Some(&earlier) = graph.weighed.get(&ctx.joint.child) {
        // Two scalings of one axis may round their unit vectors apart.
        if (earlier - along).abs() <= 4.0 * f64::EPSILON * earlier.abs().max(along.abs()) {
            return Ok(None);
        }
        return Err(refuse(format!(
            "another prismatic joint of this child has g . n = {earlier} m/s^2 and this one \
             {along} m/s^2: a lumped body moves along one axis; give its joints one axis"
        )));
    }
    graph.weighed.insert(ctx.joint.child, along);
    if along == 0.0 {
        return Ok(None);
    }
    let Some((mass_kg, fingerprint, generator)) = graph.masses.get(&ctx.joint.child).cloned()
    else {
        return Err(refuse(format!(
            "gravity has {along} m/s^2 along this joint's axis, but the child's constructor \
             recorded no translational mass to weigh; turn the axis normal to gravity or \
             lower the child as a translational lumped rigid body"
        )));
    };
    for (axis, (g, n)) in gravity.iter().zip(unit).enumerate() {
        let g_name = format!("gravity[{axis}]");
        recorder.record_declared_field(&g_name, g.value, g.dims, "environment", &g_name);
        let n_name = format!("axis_unit[{axis}]");
        recorder.record_declared_field(n_name, n, Dims::NONE, scope, format!("axis[{axis}]"));
    }
    let weight_n = mass_kg * along;
    let mass_formula = "mass = density * volume";
    let formula = "weight = mass * dot(gravity, axis_unit), axis_unit = axis / |axis|";
    let record = |r: &mut ProvenanceRecorder, name: &str, value, dims, formula: &str| {
        r.record_geometry_derived(name, value, dims, fingerprint, &generator, formula);
    };
    record(recorder, "mass", mass_kg, MASS_DIMS, mass_formula);
    record(recorder, "weight", weight_n, FORCE_DIMS, formula);
    let force = Waveform::constant(weight_n).map_err(|source| LoweringError::Element {
        item: scope.to_owned(),
        source,
    })?;
    let name = format!("joint.{}.weight", ctx.joint.name);
    let account = SourceAccount::default();
    let node = graph.add_with_tangent_and_residual(&name, None, Force::new(force), account)?;
    let p = graph.port(node, "p")?;
    graph.attach_common_flow(child_port, p, 1.0);
    Ok(Some(name))
}

#[cfg(feature = "mbd-slices")]
fn initial_mesh_heat_guess_k(ctx: &GearMeshLoweringContext<'_>, graph: &LoweringGraph) -> f64 {
    let input = ctx.draft.input();
    let ambient = input.environment.base.ambient_temperature.value;
    let part_temp = |entity: EntityId| -> Option<f64> {
        graph.resolve_entity_port(&input.catalog, entity, "thermal")?;
        let t = input
            .parts
            .iter()
            .find(|p| p.entity == entity)
            .and_then(|p| p.initial.as_ref())
            .and_then(|init| init.temperature)
            .map_or(ambient, |q| q.value);
        (t.is_finite() && t > 0.0).then_some(t)
    };
    match (part_temp(ctx.mesh.driver), part_temp(ctx.mesh.driven)) {
        (Some(ta), Some(tb)) => 0.5 * (ta + tb),
        (Some(t), None) | (None, Some(t)) => t,
        (None, None) => ambient,
    }
}

/// An external involute mesh between two gear rotors, parameterized by the
/// card's `mesh_stiffness` [N m/rad] (required) and optional `mesh_damping`
/// [N m s/rad], both referred to the driver's shaft, plus optional
/// circumferential `backlash` [m] on the external operating pitch circle
/// `r_w1 = center_distance * z_driver / (z_driver + z_driven)`.
///
/// - When `backlash` is omitted or zero and `mesh_damping` is absent or zero,
///   lowers to a lossless torsional [`Spring`] (driver at `1.0`, driven at
///   `1 / ratio = -z_driven / z_driver`), keeping the undamped linear path
///   bit-identical across default and `mbd-slices` builds.
/// - When `backlash > 0` (requires feature `mbd-slices`), lowers to
///   `fs_mbd::component::mechanisms::BacklashMesh` centered at zero twist with
///   symmetric `half_gap_rad = backlash / (2 * r_w1)`, symmetric flank
///   stiffness `mesh_stiffness`, compression-only flank damping `mesh_damping`
///   (zero tooth attraction on unloading), relative-angle state
///   `twist_rad = -(theta_driver + (z_driven / z_driver) * theta_driven)`
///   (matching [`Spring`]'s inward-flow sign at gain `1.0`), and heat routed via
///   [`route_dissipated_heat`].
/// - When `backlash == 0` and `mesh_damping > 0` (requires feature
///   `mbd-slices`), lowers to `fs_mbd::component::mechanisms::CompliantGearMesh`
///   with viscous damping `mesh_damping` and heat routed via
///   [`route_dissipated_heat`].
/// - Without feature `mbd-slices`, positive `backlash` or `mesh_damping` is
///   refused explicitly rather than silently dropped.
pub(super) fn lower_involute_gear_mesh(
    ctx: &GearMeshLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredGearMeshOutput, LoweringError> {
    let scope = format!("gear_mesh:{}", ctx.mesh.name);
    let mut recorder = ProvenanceRecorder::default();
    let mut warnings = Vec::new();

    // 1. Validate involute meshing geometry using each gear's own module,
    //    pressure angle, tooth count, profile shift, face width, and the
    //    declared centre distance via `fs_machine::gears::analyze_involute_pair`.
    let lookup_gear = |entity: EntityId,
                       role: &str|
     -> Result<(&DraftPartDecl, &fs_scenario::assembly::draft::GearGenerator), LoweringError> {
        let part = ctx
            .draft
            .input()
            .parts
            .iter()
            .find(|p| p.entity == entity)
            .ok_or_else(|| LoweringError::Invalid {
                item: scope.clone(),
                detail: format!("{role} entity `{}` not found in assembly parts", entity.token()),
            })?;
        match &part.geometry {
            DraftGeometrySource::Gear(g) => Ok((part, g)),
            _ => Err(LoweringError::Invalid {
                item: scope.clone(),
                detail: format!(
                    "{role} part `{}` must declare involute gear geometry",
                    part.name
                ),
            }),
        }
    };
    let (driver_part, driver_gear) = lookup_gear(ctx.mesh.driver, "driver")?;
    let (driven_part, driven_gear) = lookup_gear(ctx.mesh.driven, "driven")?;
    let driver_name = driver_part.name.as_str();
    let driven_name = driven_part.name.as_str();
    if ctx.mesh.teeth_driver != driver_gear.teeth || ctx.mesh.teeth_driven != driven_gear.teeth {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!(
                "gear-mesh tooth counts ({}/{}) disagree with part geometries (`{driver_name}`={}, `{driven_name}`={})",
                ctx.mesh.teeth_driver,
                ctx.mesh.teeth_driven,
                driver_gear.teeth,
                driven_gear.teeth
            ),
        });
    }

    let make_gear_spec = |name: &str, g: &fs_scenario::assembly::draft::GearGenerator| {
        fs_machine::gears::InvoluteGearSpec {
            id: name.to_owned(),
            frame: fs_machine::MachineFrameSpec::default(),
            teeth: g.teeth as usize,
            module_m: g.module.value,
            pressure_angle_rad: g.pressure_angle.value,
            profile_shift: g.profile_shift,
            addendum_coeff: 1.0,
            dedendum_coeff: 1.25,
            face_width_m: g.face_width.value,
            is_internal: false,
        }
    };
    let pair_spec = fs_machine::gears::InvolutePairSpec {
        pinion: make_gear_spec(driver_name, driver_gear),
        wheel: make_gear_spec(driven_name, driven_gear),
        center_distance_override_m: Some(ctx.mesh.center_distance.value),
        center_distance_tol_m: 0.0,
        tooth_thinning_m: 0.0,
    };
    let geom = fs_machine::gears::analyze_involute_pair(&pair_spec).map_err(|err| {
        let a_std = 0.5
            * driver_gear.module.value
            * f64::from(driver_gear.teeth + driven_gear.teeth);
        let detail = match err {
            fs_machine::MachineError::UndercutOrInterference { kind, margin } => match kind {
                "base_pitch_mismatch" => format!(
                    "gears `{driver_name}` and `{driven_name}` cannot mesh ({kind}): \
                     driver(z={}, m={:.6}m, alpha={:.3}deg, p_b={:.6}m) vs \
                     driven(z={}, m={:.6}m, alpha={:.3}deg, p_b={:.6}m), diff={:.6e}m",
                    driver_gear.teeth,
                    driver_gear.module.value,
                    driver_gear.pressure_angle.value.to_degrees(),
                    pair_spec.pinion.base_pitch_m(),
                    driven_gear.teeth,
                    driven_gear.module.value,
                    driven_gear.pressure_angle.value.to_degrees(),
                    pair_spec.wheel.base_pitch_m(),
                    -margin
                ),
                "the teeth do not reach each other" => format!(
                    "gears `{driver_name}` (z={}) and `{driven_name}` (z={}) cannot mesh: \
                     the teeth do not reach each other at center_distance={:.6}m \
                     (margin={margin:.6}m <= 0; standard center distance={a_std:.6}m)",
                    driver_gear.teeth,
                    driven_gear.teeth,
                    ctx.mesh.center_distance.value
                ),
                other => format!(
                    "gears `{driver_name}` (z={}, m={:.6}m, alpha={:.3}deg) and \
                     `{driven_name}` (z={}, m={:.6}m, alpha={:.3}deg) cannot mesh at \
                     center_distance={:.6}m ({other}, margin={margin:.6})",
                    driver_gear.teeth,
                    driver_gear.module.value,
                    driver_gear.pressure_angle.value.to_degrees(),
                    driven_gear.teeth,
                    driven_gear.module.value,
                    driven_gear.pressure_angle.value.to_degrees(),
                    ctx.mesh.center_distance.value
                ),
            },
            other => format!(
                "gears `{driver_name}` and `{driven_name}` failed involute geometry validation: {other}"
            ),
        };
        LoweringError::Invalid {
            item: scope.clone(),
            detail,
        }
    })?;

    // Check gear-mesh's own stated pressure angle against the reference/working angles.
    let mesh_alpha = ctx.mesh.pressure_angle.value;
    let alpha_ref = driver_gear.pressure_angle.value;
    let alpha_work = geom.working_pressure_angle_rad;
    if (mesh_alpha - alpha_ref).abs() > 1.0e-5 && (mesh_alpha - alpha_work).abs() > 1.0e-4 {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!(
                "gear-mesh pressure_angle ({:.3}deg) matches neither the gear reference angle \
                 ({:.3}deg) nor the working pressure angle ({:.3}deg) at center_distance={:.6}m",
                mesh_alpha.to_degrees(),
                alpha_ref.to_degrees(),
                alpha_work.to_degrees(),
                ctx.mesh.center_distance.value
            ),
        });
    }

    let mut geometry_checks_passed: Vec<String> = geom
        .checks_passed()
        .into_iter()
        .map(str::to_owned)
        .collect();
    if geom.pinion_undercut_margin < -1.0e-9 {
        warnings.push(format!(
            "undercut warning on driver `{driver_name}`: z={} < z_min={:.3} \
             (profile_shift={:.3}, margin={:.3} teeth)",
            driver_gear.teeth,
            pair_spec.pinion.undercut_tooth_limit(),
            driver_gear.profile_shift,
            geom.pinion_undercut_margin
        ));
    }
    if geom.wheel_undercut_margin < -1.0e-9 {
        warnings.push(format!(
            "undercut warning on driven `{driven_name}`: z={} < z_min={:.3} \
             (profile_shift={:.3}, margin={:.3} teeth)",
            driven_gear.teeth,
            pair_spec.wheel.undercut_tooth_limit(),
            driven_gear.profile_shift,
            geom.wheel_undercut_margin
        ));
    }

    let ambient_temp_k = ctx.draft.input().environment.base.ambient_temperature.value;
    let ambient_pressure_pa = ctx.draft.input().environment.base.ambient_pressure.value;
    let query_env = || MatDbQueryEnv {
        ambient_temp_k,
        ambient_pressure_pa,
        policy: ctx.selection_policy,
    };

    let z_driver = f64::from(ctx.mesh.teeth_driver);
    let z_driven = f64::from(ctx.mesh.teeth_driven);
    let ratio = -(z_driver / z_driven);
    recorder.record_declared_field("teeth_driver", z_driver, Dims::NONE, &scope, "teeth_driver");
    recorder.record_declared_field("teeth_driven", z_driven, Dims::NONE, &scope, "teeth_driven");
    recorder.record_declared_field(
        "center_distance",
        ctx.mesh.center_distance.value,
        LENGTH_DIMS,
        &scope,
        "center_distance",
    );
    let backlash_m = match ctx.mesh.backlash {
        None => 0.0,
        Some(b) => {
            if b.dims != LENGTH_DIMS || !b.value.is_finite() || b.value < 0.0 {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: format!(
                        "backlash must be a finite non-negative circumferential length [m]; got {} \
                         with dims {:?}",
                        b.value, b.dims.0
                    ),
                });
            }
            recorder.record_declared_field("backlash", b.value, LENGTH_DIMS, &scope, "backlash");
            b.value
        }
    };

    let driver_port = graph
        .entity_port(ctx.mesh.driver, "rotation")
        .or_else(|| graph.entity_port(ctx.mesh.driver, "mechanics"))
        .ok_or_else(|| LoweringError::MissingPort {
            item: scope.clone(),
            entity: ctx.mesh.driver,
            port: "rotation".to_owned(),
        })?;
    let driven_port = graph
        .entity_port(ctx.mesh.driven, "rotation")
        .or_else(|| graph.entity_port(ctx.mesh.driven, "mechanics"))
        .ok_or_else(|| LoweringError::MissingPort {
            item: scope.clone(),
            entity: ctx.mesh.driven,
            port: "rotation".to_owned(),
        })?;

    // 2. Resolve stiffness either from a sourced interface card (`Some(card)`)
    //    or directly from the tooth geometry + part elastic materials (`None`).
    let mut tooth_cycles: Option<(Vec<f64>, Vec<f64>)> = None;
    let (card_geometry_status, k_mesh_val, c_mesh) = if let Some(card_entry) = ctx.card {
        let card_scalar = |prop: &str, expected_dims: Dims| -> Result<Option<f64>, LoweringError> {
            let claims = card_entry.card.claims().claims_for(prop);
            if claims.is_empty() {
                return Ok(None);
            }
            let (_, claim) = claims[0];
            match &claim.value {
                fs_matdb::PropertyValue::Scalar { value, dims } => {
                    if *dims != expected_dims || !value.is_finite() {
                        return Err(LoweringError::Invalid {
                            item: scope.clone(),
                            detail: format!(
                                "stiffness card field `{prop}` has invalid value {value} or dims {:?} \
                                 (expected {:?})",
                                dims, expected_dims
                            ),
                        });
                    }
                    Ok(Some(*value))
                }
                _ => Err(LoweringError::Invalid {
                    item: scope.clone(),
                    detail: format!("stiffness card field `{prop}` must be a scalar"),
                }),
            }
        };
        let card_z1 = card_scalar("gear_teeth_driver", Dims::NONE)?;
        let card_z2 = card_scalar("gear_teeth_driven", Dims::NONE)?;
        let card_m = card_scalar("gear_module", LENGTH_DIMS)?;
        let card_alpha = card_scalar("gear_pressure_angle", Dims::NONE)?;
        let card_b = card_scalar("gear_face_width", LENGTH_DIMS)?;
        let declared_count = [card_z1, card_z2, card_m, card_alpha, card_b]
            .iter()
            .filter(|v| v.is_some())
            .count();
        let status = if declared_count == 0 {
            let s = "not checked against these gears".to_owned();
            warnings.push(format!(
                "stiffness card omits gear geometry fields (teeth, module, pressure angle, face width): {s}"
            ));
            s
        } else {
            if let Some(cz1) = card_z1
                && (cz1 - f64::from(driver_gear.teeth)).abs() > 1.0e-9
            {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: format!(
                        "stiffness card is for gear_teeth_driver={cz1}, but driver `{driver_name}` has {} teeth",
                        driver_gear.teeth
                    ),
                });
            }
            if let Some(cz2) = card_z2
                && (cz2 - f64::from(driven_gear.teeth)).abs() > 1.0e-9
            {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: format!(
                        "stiffness card is for gear_teeth_driven={cz2}, but driven `{driven_name}` has {} teeth",
                        driven_gear.teeth
                    ),
                });
            }
            if let Some(cm) = card_m
                && ((cm - driver_gear.module.value).abs() > 1.0e-9 * cm.max(1.0e-6)
                    || (cm - driven_gear.module.value).abs() > 1.0e-9 * cm.max(1.0e-6))
            {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: format!(
                        "stiffness card is for gear_module={cm:.6}m, but gears have driver={:.6}m, driven={:.6}m",
                        driver_gear.module.value, driven_gear.module.value
                    ),
                });
            }
            if let Some(ca) = card_alpha
                && ((ca - driver_gear.pressure_angle.value).abs() > 1.0e-5
                    || (ca - driven_gear.pressure_angle.value).abs() > 1.0e-5)
            {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: format!(
                        "stiffness card is for gear_pressure_angle={:.3}deg, but gears have driver={:.3}deg, driven={:.3}deg",
                        ca.to_degrees(),
                        driver_gear.pressure_angle.value.to_degrees(),
                        driven_gear.pressure_angle.value.to_degrees()
                    ),
                });
            }
            if let Some(cb) = card_b
                && ((cb - driver_gear.face_width.value).abs() > 1.0e-9 * cb.max(1.0e-6)
                    || (cb - driven_gear.face_width.value).abs() > 1.0e-9 * cb.max(1.0e-6))
            {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: format!(
                        "stiffness card is for gear_face_width={cb:.6}m, but gears have driver={:.6}m, driven={:.6}m",
                        driver_gear.face_width.value, driven_gear.face_width.value
                    ),
                });
            }
            let mut missing = Vec::new();
            if card_z1.is_none() {
                missing.push("gear_teeth_driver");
            }
            if card_z2.is_none() {
                missing.push("gear_teeth_driven");
            }
            if card_m.is_none() {
                missing.push("gear_module");
            }
            if card_alpha.is_none() {
                missing.push("gear_pressure_angle");
            }
            if card_b.is_none() {
                missing.push("gear_face_width");
            }
            if missing.is_empty() {
                "checked against declared gear geometry".to_owned()
            } else {
                let s = format!(
                    "partially checked against declared gear geometry; missing {}",
                    missing.join(", ")
                );
                warnings.push(format!("stiffness card: {s}"));
                s
            }
        };

        let (k_mesh, _) = recorder.query_interface_property(
            &scope,
            card_entry,
            &[],
            "mesh_stiffness",
            "mesh_stiffness",
            query_env(),
        )?;
        if k_mesh.dims != TORSIONAL_STIFFNESS_DIMS {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!(
                    "mesh_stiffness must be torsional, referred to the driver's shaft [N m/rad]; \
                     the card states dims {:?}",
                    k_mesh.dims
                ),
            });
        }

        let c_mesh = if card_entry.card.claims().claims_for("mesh_damping").is_empty() {
            0.0
        } else {
            let (c_sample, _) = recorder.query_interface_property(
                &scope,
                card_entry,
                &[],
                "mesh_damping",
                "mesh_damping",
                query_env(),
            )?;
            if c_sample.dims != TORSIONAL_DAMPING_DIMS {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: format!(
                        "mesh_damping must be torsional, referred to the driver's shaft [N m s/rad]; \
                         the card states dims {:?}",
                        c_sample.dims
                    ),
                });
            }
            if !c_sample.value.is_finite() || c_sample.value < 0.0 {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: format!(
                        "mesh_damping must be finite and non-negative [N m s/rad]; got {}",
                        c_sample.value
                    ),
                });
            }
            c_sample.value
        };
        (status, k_mesh.value, c_mesh)
    } else {
        // Compute periodic mesh stiffness and flank relief directly from tooth geometry
        // (2-D plane-strain Q4 FE + involute outline) and the gears' own material cards!
        let driver_mat = driver_part.materials.first().ok_or_else(|| LoweringError::Invalid {
            item: scope.clone(),
            detail: format!(
                "tooth stiffness model requires driver `{driver_name}` to declare a material card"
            ),
        })?;
        let driven_mat = driven_part.materials.first().ok_or_else(|| LoweringError::Invalid {
            item: scope.clone(),
            detail: format!(
                "tooth stiffness model requires driven `{driven_name}` to declare a material card"
            ),
        })?;
        let mut query_elastic = |mat_ref: &MaterialRef, prefix: &str| -> Result<(f64, f64), LoweringError> {
            let (e_sample, _) = recorder
                .query_material_property(
                    &scope,
                    ctx.cards,
                    mat_ref,
                    "young_modulus",
                    &format!("{prefix}_young_modulus"),
                    query_env(),
                )
                .or_else(|_| {
                    recorder.query_material_property(
                        &scope,
                        ctx.cards,
                        mat_ref,
                        "youngs_modulus",
                        &format!("{prefix}_young_modulus"),
                        query_env(),
                    )
                })?;
            let (nu_sample, _) = recorder.query_material_property(
                &scope,
                ctx.cards,
                mat_ref,
                "poisson_ratio",
                &format!("{prefix}_poisson_ratio"),
                query_env(),
            )?;
            if e_sample.dims != PRESSURE_DIMS || !(e_sample.value.is_finite() && e_sample.value > 0.0) {
                return Err(LoweringError::Invalid {
                    item: scope.clone(),
                    detail: format!(
                        "{prefix} young_modulus must be positive finite stress [Pa]; got {} {:?}",
                        e_sample.value, e_sample.dims
                    ),
                });
            }
            if nu_sample.dims != Dims::NONE
                || !(nu_sample.value.is_finite() && nu_sample.value > 0.0 && nu_sample.value < 0.49)
            {
                return Err(LoweringError::Invalid {
                    item: scope.clone(),
                    detail: format!(
                        "{prefix} poisson_ratio must be dimensionless in (0, 0.49); got {}",
                        nu_sample.value
                    ),
                });
            }
            Ok((e_sample.value, nu_sample.value))
        };
        let (e1, nu1) = query_elastic(driver_mat, "driver")?;
        let (e2, nu2) = query_elastic(driven_mat, "driven")?;
        // Equivalent harmonic pair modulus for contact & tooth bulk compliance:
        let e_eff = 2.0 / (1.0 / e1 + 1.0 / e2);
        let nu_eff = 0.5 * (nu1 + nu2);
        let mat_elastic = fs_machine::gears::GearMaterialElastic {
            youngs_modulus_pa: e_eff,
            poisson_ratio: nu_eff,
        };

        let make_flank_mod = |g: &fs_scenario::assembly::draft::GearGenerator| {
            fs_machine::gears::FlankProfileModification {
                tip_relief_m: g.tip_relief.map_or(0.0, |q| q.value),
                tip_relief_start_frac: g.tip_relief_start.unwrap_or(0.60),
                tip_relief_exponent: 1.0,
                profile_crowning_m: g.profile_crowning.map_or(0.0, |q| q.value),
                bumps: Vec::new(),
                measured_profile: Vec::new(),
            }
        };
        let pinion_mod = make_flank_mod(driver_gear);
        let wheel_mod = make_flank_mod(driven_gear);

        let flank_cert = fs_machine::gears::certify_flank_curve_contact(
            &pair_spec,
            &pinion_mod,
            &wheel_mod,
            1.0e-3,
            32,
            &mut || false,
        )
        .map_err(|err| LoweringError::Invalid {
            item: scope.clone(),
            detail: format!("flank curve contact analysis failed: {err}"),
        })?;
        geometry_checks_passed.push(flank_cert.certificate_status.to_owned());
        if !flank_cert.ratio_within_tolerance {
            warnings.push(format!(
                "flank modification introduces unloaded ratio variation (max_certified_ratio_error={:.5})",
                flank_cert.max_certified_ratio_error
            ));
        }

        let tooth_stiff = fs_machine::gears::evaluate_tooth_outline_and_fe_stiffness(
            &pair_spec,
            mat_elastic,
            driver_gear.bore_radius.value,
            driven_gear.bore_radius.value,
            64,
            &mut || false,
        )
        .map_err(|err| LoweringError::Invalid {
            item: scope.clone(),
            detail: format!("2-D FE tooth stiffness solve failed: {err}"),
        })?;

        let rb1 = pair_spec.pinion.base_radius_m();
        let eps = tooth_stiff.transverse_contact_ratio;
        let n_cyc = tooth_stiff.fe_2d_cycle_stiffness_n_per_m.len();
        let mut kt_cycle = Vec::with_capacity(n_cyc);
        let mut et_cycle = Vec::with_capacity(n_cyc);
        for j in 0..n_cyc {
            let phi = ((j as f64) + 0.5) / (n_cyc as f64);
            let mut k_sum = 0.0_f64;
            let mut ke_sum = 0.0_f64;
            let mut pair_idx = 0usize;
            while (phi + pair_idx as f64) < eps {
                let u = (phi + pair_idx as f64) / eps;
                let kp = tooth_stiff.sample_single_pair_stiffness(u, true);
                let (e1_m, _, _) = pinion_mod.eval_and_derivs(u);
                let (e2_m, _, _) = wheel_mod.eval_and_derivs(1.0 - u);
                k_sum += kp;
                ke_sum += kp * (e1_m + e2_m);
                pair_idx += 1;
            }
            let kt = k_sum * rb1 * rb1;
            let e_rad = if k_sum > 0.0 {
                (ke_sum / k_sum) / rb1
            } else {
                0.0
            };
            kt_cycle.push(kt);
            et_cycle.push(e_rad);
        }

        let mean_kt = tooth_stiff.mean_fe_2d_stiffness_n_per_m * rb1 * rb1;
        let driver_fp = resolve_geometry_fingerprint(&driver_part.geometry);
        let driver_gen = geometry_generator_label(&driver_part.geometry);
        recorder.record_geometry_derived(
            "mesh_stiffness",
            mean_kt,
            TORSIONAL_STIFFNESS_DIMS,
            driver_fp,
            &driver_gen,
            "2-D plane-strain Q4 FE tooth + Hertzian line contact * r_b1^2",
        );
        recorder.record_geometry_derived(
            "transverse_contact_ratio",
            eps,
            Dims::NONE,
            driver_fp,
            &driver_gen,
            "involute path of contact / base pitch",
        );
        recorder.record_geometry_derived(
            "tooth_fe_vs_analytic_mean_rel_error",
            tooth_stiff.mean_relative_error_vs_fe_2d,
            Dims::NONE,
            driver_fp,
            &driver_gen,
            "mean |k_outline - k_fe2d| / k_fe2d across one mesh cycle",
        );
        recorder.record_geometry_derived(
            "flank_cert_max_ratio_error",
            flank_cert.max_certified_ratio_error,
            Dims::NONE,
            driver_fp,
            &driver_gen,
            "interval Krawczyk upper bound on |i(theta) - z2/z1|",
        );
        recorder.record_geometry_derived(
            "flank_cert_max_contact_bound_m",
            flank_cert.max_contact_position_bound_m,
            LENGTH_DIMS,
            driver_fp,
            &driver_gen,
            "interval Krawczyk contact position half-width [m]",
        );
        if pinion_mod.tip_relief_m > 0.0 {
            recorder.record_declared_field(
                "driver_tip_relief",
                pinion_mod.tip_relief_m,
                LENGTH_DIMS,
                driver_name,
                "tip_relief",
            );
        }
        if wheel_mod.tip_relief_m > 0.0 {
            recorder.record_declared_field(
                "driven_tip_relief",
                wheel_mod.tip_relief_m,
                LENGTH_DIMS,
                driven_name,
                "tip_relief",
            );
        }

        let status = format!(
            "computed from tooth geometry (2-D FE + involute outline; mean_fe_vs_analytic_err={:.3}, c_gamma={:.2} N/(mm*um))",
            tooth_stiff.mean_relative_error_vs_fe_2d,
            tooth_stiff.mean_fe_2d_stiffness_per_width_n_per_m2 * 1.0e-9
        );
        tooth_cycles = Some((kt_cycle, et_cycle));
        (status, mean_kt, 0.0)
    };

    let name = if backlash_m > 0.0 {
        let center_distance = ctx.mesh.center_distance.value;
        let r_w1 = center_distance * (z_driver / (z_driver + z_driven));
        let half_gap_rad = backlash_m / (2.0 * r_w1);
        if !(r_w1.is_finite() && r_w1 > 0.0 && half_gap_rad.is_finite() && half_gap_rad > 0.0) {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!(
                    "cannot convert circumferential backlash {backlash_m} m at center_distance \
                     {center_distance} m into a positive finite angular half-gap [rad]"
                ),
            });
        }
        recorder.record_declared_field(
            "driver_operating_pitch_radius",
            r_w1,
            LENGTH_DIMS,
            &scope,
            "center_distance * teeth_driver / (teeth_driver + teeth_driven)",
        );
        recorder.record_declared_field(
            "backlash_half_gap_rad",
            half_gap_rad,
            Dims::NONE,
            &scope,
            "backlash / (2 * driver_operating_pitch_radius)",
        );

        #[cfg(feature = "mbd-slices")]
        {
            use fs_mbd::component::mechanisms::{
                BacklashFlankSpec, BacklashMesh, BacklashMeshState,
            };

            let mbd_ratio = -(z_driven / z_driver);
            let flank = BacklashFlankSpec {
                stiffness_nm_per_rad: k_mesh_val,
                compression_damping_nms_per_rad: c_mesh,
            };
            let mesh =
                BacklashMesh::new(mbd_ratio, 0.0, half_gap_rad, flank, flank).map_err(|err| {
                    LoweringError::Invalid {
                        item: scope.clone(),
                        detail: err.to_string(),
                    }
                })?;
            let name = format!("gear_mesh.{}.backlash", ctx.mesh.name);
            let node =
                graph.add_with_tangent(&name, None, mesh, BacklashMeshState { twist_rad: 0.0 })?;
            let shaft_a = graph.port(node, "shaft_a")?;
            let shaft_b = graph.port(node, "shaft_b")?;
            let heat = graph.port(node, "heat")?;
            graph.attach_common_flow(driver_port, shaft_a, 1.0);
            graph.attach_common_flow(driven_port, shaft_b, 1.0);
            graph.set_initial_guess(heat, vec![initial_mesh_heat_guess_k(ctx, graph)]);
            route_dissipated_heat(
                graph,
                &ctx.draft.input().catalog,
                ctx.draft.input().root,
                heat,
                ctx.mesh.driver,
                Some(ctx.mesh.driven),
                ambient_temp_k,
                &scope,
                &mut recorder,
            )?;
            name
        }
        #[cfg(not(feature = "mbd-slices"))]
        {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: "gear-mesh backlash requires feature `mbd-slices` \
                         (`fs_mbd::component::mechanisms::BacklashMesh`); build with \
                         `mbd-slices` or `slices`, or omit/zero `:backlash`"
                    .to_owned(),
            });
        }
    } else if let Some((kt_cycle, et_cycle)) = tooth_cycles {
        #[cfg(feature = "mbd-slices")]
        {
            use fs_mbd::component::mechanisms::{ToothGearMesh, ToothGearMeshState};

            let mbd_ratio = -(z_driven / z_driver);
            let mesh = ToothGearMesh::from_cycle_samples(
                mbd_ratio, z_driver, c_mesh, &kt_cycle, &et_cycle,
            )
            .map_err(|err| LoweringError::Invalid {
                item: scope.clone(),
                detail: err.to_string(),
            })?;
            let name = format!("gear_mesh.{}.tooth", ctx.mesh.name);
            let node = graph.add_with_tangent(&name, None, mesh, ToothGearMeshState::default())?;
            let shaft_a = graph.port(node, "shaft_a")?;
            let shaft_b = graph.port(node, "shaft_b")?;
            let heat = graph.port(node, "heat")?;
            graph.attach_common_flow(driver_port, shaft_a, 1.0);
            graph.attach_common_flow(driven_port, shaft_b, 1.0);
            graph.set_initial_guess(heat, vec![initial_mesh_heat_guess_k(ctx, graph)]);
            route_dissipated_heat(
                graph,
                &ctx.draft.input().catalog,
                ctx.draft.input().root,
                heat,
                ctx.mesh.driver,
                Some(ctx.mesh.driven),
                ambient_temp_k,
                &scope,
                &mut recorder,
            )?;
            name
        }
        #[cfg(not(feature = "mbd-slices"))]
        {
            let _ = (kt_cycle, et_cycle);
            warnings.push(
                "tooth-derived periodic mesh stiffness lowered to mean-stiffness Spring \
                 (enable feature `mbd-slices` for ToothGearMesh periodic stiffness & tip-relief excitation)"
                    .to_owned(),
            );
            let spring =
                Spring::in_domain(PortKind::RotationalTorqueAngularVelocity, k_mesh_val, 0.0)
                    .map_err(|source| LoweringError::Element {
                        item: scope.clone(),
                        source,
                    })?;
            let name = format!("gear_mesh.{}.tooth", ctx.mesh.name);
            let node = graph.add_with_tangent_and_residual(&name, None, spring, 0.0)?;
            let a = graph.port(node, "a")?;
            let b = graph.port(node, "b")?;
            graph.attach_common_flow(driver_port, a, 1.0);
            graph.attach_common_flow(driven_port, b, 1.0 / ratio);
            name
        }
    } else if c_mesh > 0.0 {
        #[cfg(feature = "mbd-slices")]
        {
            use fs_mbd::component::mechanisms::{CompliantGearMesh, GearMeshState};

            let mbd_ratio = -(z_driven / z_driver);
            let mesh = CompliantGearMesh::new(mbd_ratio, k_mesh_val, c_mesh).map_err(|err| {
                LoweringError::Invalid {
                    item: scope.clone(),
                    detail: err.to_string(),
                }
            })?;
            let name = format!("gear_mesh.{}.compliance", ctx.mesh.name);
            let node =
                graph.add_with_tangent(&name, None, mesh, GearMeshState { twist_rad: 0.0 })?;
            let shaft_a = graph.port(node, "shaft_a")?;
            let shaft_b = graph.port(node, "shaft_b")?;
            let heat = graph.port(node, "heat")?;
            graph.attach_common_flow(driver_port, shaft_a, 1.0);
            graph.attach_common_flow(driven_port, shaft_b, 1.0);
            graph.set_initial_guess(heat, vec![initial_mesh_heat_guess_k(ctx, graph)]);
            route_dissipated_heat(
                graph,
                &ctx.draft.input().catalog,
                ctx.draft.input().root,
                heat,
                ctx.mesh.driver,
                Some(ctx.mesh.driven),
                ambient_temp_k,
                &scope,
                &mut recorder,
            )?;
            name
        }
        #[cfg(not(feature = "mbd-slices"))]
        {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: "gear-mesh `mesh_damping` requires feature `mbd-slices` \
                         (`fs_mbd::component::mechanisms::CompliantGearMesh`); build with \
                         `mbd-slices` or `slices`, or remove/zero `mesh_damping`"
                    .to_owned(),
            });
        }
    } else {
        // Lossless, zero-backlash gear mesh, power cancelling across the teeth:
        // the driven gear's speed is referred to the driver's shaft by 1 / ratio.
        let spring =
            Spring::in_domain(PortKind::RotationalTorqueAngularVelocity, k_mesh_val, 0.0)
                .map_err(|source| LoweringError::Element {
                    item: scope.clone(),
                    source,
                })?;
        let name = format!("gear_mesh.{}.compliance", ctx.mesh.name);
        let node = graph.add_with_tangent_and_residual(&name, None, spring, 0.0)?;
        let a = graph.port(node, "a")?;
        let b = graph.port(node, "b")?;
        graph.attach_common_flow(driver_port, a, 1.0);
        graph.attach_common_flow(driven_port, b, 1.0 / ratio);
        name
    };

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredGearMeshOutput {
        ratio,
        geometry_checks_passed,
        card_geometry_status,
        warnings,
        created_nodes: vec![name],
        property_receipts,
        parameter_sources,
    })
}
