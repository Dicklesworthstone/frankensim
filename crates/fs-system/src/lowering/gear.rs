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

/// An involute mesh between two gear rotors: a torsional spring with the
/// card's `mesh_stiffness` [N m/rad], referred to the driver's shaft. The
/// driver joins it at one and the driven gear at `1 / ratio = -z_driven /
/// z_driver`, so with a stiff mesh the driven gear turns at `ratio =
/// -z_driver / z_driven` of the driver's speed (the receipt's ratio) and
/// takes `z_driven / z_driver` of its torque.
pub(super) fn lower_involute_gear_mesh(
    ctx: &GearMeshLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredGearMeshOutput, LoweringError> {
    let scope = format!("gear_mesh:{}", ctx.mesh.name);
    let mut recorder = ProvenanceRecorder::default();
    let ratio = -(f64::from(ctx.mesh.teeth_driver) / f64::from(ctx.mesh.teeth_driven));
    recorder.record_declared_field(
        "teeth_driver",
        f64::from(ctx.mesh.teeth_driver),
        Dims::NONE,
        &scope,
        "teeth_driver",
    );
    recorder.record_declared_field(
        "teeth_driven",
        f64::from(ctx.mesh.teeth_driven),
        Dims::NONE,
        &scope,
        "teeth_driven",
    );
    recorder.record_declared_field(
        "center_distance",
        ctx.mesh.center_distance.value,
        LENGTH_DIMS,
        &scope,
        "center_distance",
    );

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

    let (k_mesh, _) = recorder.query_interface_property(
        &scope,
        ctx.card,
        &[],
        "mesh_stiffness",
        "mesh_stiffness",
        MatDbQueryEnv {
            ambient_temp_k: ctx.draft.input().environment.base.ambient_temperature.value,
            ambient_pressure_pa: ctx.draft.input().environment.base.ambient_pressure.value,
            policy: ctx.selection_policy,
        },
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

    // Compliant gear mesh, power cancelling across the teeth: the driven
    // gear's speed is referred to the driver's shaft by 1 / ratio.
    let spring = Spring::in_domain(PortKind::RotationalTorqueAngularVelocity, k_mesh.value, 0.0)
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

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredGearMeshOutput {
        ratio,
        created_nodes: vec![name],
        property_receipts,
        parameter_sources,
    })
}
