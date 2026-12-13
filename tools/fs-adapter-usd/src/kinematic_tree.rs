//! DFS-order 2-pass `BuildKinematicTree` + 3-tier attribute precedence (`UsdPhysics` →
//! `Newton` → `MjcPhysics`), mirroring MuJoCo `plugin/usd_decoder/kinematic_tree.cc` &
//! `usd_decoder.cc` (`S2`).

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use crate::math::{Mat4, quat_from_axis_angle, quat_mul, vec3_norm, vec3_scale};
use crate::usda::{UsdAdapterError, UsdPrim, UsdStage, UsdValue};

/// Precedence tiers observed while translating a USD stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SchemaTier {
    UsdPhysics,
    Newton,
    MjcPhysics,
}

impl SchemaTier {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UsdPhysics => "UsdPhysics",
            Self::Newton => "Newton",
            Self::MjcPhysics => "MjcPhysics",
        }
    }
}

/// Resolved 3-tier global simulation options.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedSceneOptions {
    pub timestep_s: f64,
    pub gravity_world: [f64; 3],
    pub integrator: String,
    pub solver: String,
    pub iterations: Option<i64>,
    pub cone: Option<String>,
    pub impratio: Option<f64>,
}

impl Default for DecodedSceneOptions {
    fn default() -> Self {
        Self {
            timestep_s: 0.002,
            gravity_world: [0.0, 0.0, -9.81],
            integrator: "implicitfast".to_owned(),
            solver: "Newton".to_owned(),
            iterations: None,
            cone: None,
            impratio: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum DecodedGeomShape {
    Sphere { radius: f64 },
    Box { half_extents: [f64; 3] },
    Capsule { radius: f64, half_length: f64 },
    Cylinder { radius: f64, half_length: f64 },
    Plane,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecodedGeom {
    pub name: String,
    pub prim_path: String,
    pub is_collider: bool,
    pub shape: DecodedGeomShape,
    pub local_pos: [f64; 3],
    pub local_quat: [f64; 4],
    pub condim: Option<i64>,
    pub priority: Option<i64>,
    pub margin: Option<f64>,
    pub gap: Option<f64>,
    pub friction: Option<[f64; 3]>,
    pub solref: Option<[f64; 2]>,
    pub solimp: Option<[f64; 5]>,
    pub rgba: Option<[f64; 4]>,
    pub mass: Option<f64>,
    pub density: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecodedSite {
    pub name: String,
    pub prim_path: String,
    pub local_pos: [f64; 3],
    pub local_quat: [f64; 4],
    pub size: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecodedCamera {
    pub name: String,
    pub prim_path: String,
    pub local_pos: [f64; 3],
    pub local_quat: [f64; 4],
    pub fovy_deg: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodedJointKind {
    Hinge,
    Slide,
    Ball,
    Free,
    Fixed,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecodedJoint {
    pub name: String,
    pub prim_path: String,
    pub kind: DecodedJointKind,
    pub axis: [f64; 3],
    pub pos_in_child: [f64; 3],
    pub limited: bool,
    pub range: Option<[f64; 2]>,
    pub armature: Option<f64>,
    pub damping: Option<f64>,
    pub stiffness: Option<f64>,
    pub frictionloss: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecodedBodyNode {
    pub id: usize,
    pub name: String,
    pub body_path: String,
    pub parent_id: Option<usize>,
    pub world_pos: [f64; 3],
    pub world_quat: [f64; 4],
    pub world_scale: [f64; 3],
    pub local_pos: [f64; 3],
    pub local_quat: [f64; 4],
    /// Set when `physics:kinematicEnabled = true` on the USD rigid body (emits `mocap="true"`).
    pub is_mocap: bool,
    pub mass: Option<f64>,
    pub com: Option<[f64; 3]>,
    pub diag_inertia: Option<[f64; 3]>,
    pub joints: Vec<DecodedJoint>,
    pub geoms: Vec<DecodedGeom>,
    pub sites: Vec<DecodedSite>,
    pub cameras: Vec<DecodedCamera>,
    pub children: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecodedActuator {
    pub name: String,
    pub target_joint: String,
    pub gear: f64,
    pub ctrl_range: Option<[f64; 2]>,
    pub force_range: Option<[f64; 2]>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecodedEquality {
    pub name: String,
    pub kind: &'static str,
    pub body1: String,
    pub body2: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecodedKinematicModel {
    pub model_name: String,
    pub options: DecodedSceneOptions,
    /// Node `0` is always the worldbody; `1..` are articulated/rigid bodies in deterministic DFS order.
    pub bodies: Vec<DecodedBodyNode>,
    pub actuators: Vec<DecodedActuator>,
    pub equalities: Vec<DecodedEquality>,
    pub tiers_used: BTreeSet<SchemaTier>,
    pub warnings: Vec<String>,
}

struct RawNode {
    body_path: String,
    prim_idx: usize,
    colliders: Vec<usize>,
    visuals: Vec<usize>,
    sites: Vec<usize>,
    cameras: Vec<usize>,
}

fn sanitize_mjcf_name(path: &str) -> String {
    let trimmed = path.trim_start_matches('/');
    if trimmed.is_empty() {
        return "world".to_owned();
    }
    trimmed
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect()
}

fn is_joint_prim(prim: &UsdPrim) -> bool {
    matches!(
        prim.type_name.as_str(),
        "PhysicsJoint"
            | "PhysicsRevoluteJoint"
            | "PhysicsPrismaticJoint"
            | "PhysicsFixedJoint"
            | "PhysicsSphericalJoint"
            | "PhysicsDistanceJoint"
            | "UsdPhysicsJoint"
            | "UsdPhysicsRevoluteJoint"
            | "UsdPhysicsPrismaticJoint"
            | "UsdPhysicsFixedJoint"
            | "UsdPhysicsSphericalJoint"
    )
}

fn is_gprim(prim: &UsdPrim) -> bool {
    matches!(
        prim.type_name.as_str(),
        "Sphere" | "Cube" | "Capsule" | "Cylinder" | "Plane" | "Mesh" | "Cone"
    )
}

fn resolve_f64_tier(
    prim: &UsdPrim,
    mjc_key: &str,
    newton_key: Option<&str>,
    usd_key: Option<&str>,
    tiers: &mut BTreeSet<SchemaTier>,
) -> Option<f64> {
    if let Some(v) = prim.attr(mjc_key).and_then(UsdValue::as_f64) {
        tiers.insert(SchemaTier::MjcPhysics);
        return Some(v);
    }
    if let Some(nk) = newton_key
        && let Some(v) = prim.attr(nk).and_then(UsdValue::as_f64)
    {
        tiers.insert(SchemaTier::Newton);
        return Some(v);
    }
    if let Some(uk) = usd_key
        && let Some(v) = prim.attr(uk).and_then(UsdValue::as_f64)
    {
        tiers.insert(SchemaTier::UsdPhysics);
        return Some(v);
    }
    None
}

/// Build a canonical [`DecodedKinematicModel`] from a parsed [`UsdStage`] using MuJoCo's
/// 2-pass DFS extraction + 3-tier (`UsdPhysics` → `Newton` → `MjcPhysics`) precedence.
pub fn build_kinematic_model(stage: &UsdStage) -> Result<DecodedKinematicModel, UsdAdapterError> {
    let mut tiers = BTreeSet::new();
    let mut warnings = Vec::new();
    let mut raw_nodes = vec![RawNode {
        body_path: String::new(),
        prim_idx: 0,
        colliders: Vec::new(),
        visuals: Vec::new(),
        sites: Vec::new(),
        cameras: Vec::new(),
    }];
    let mut joint_prims: Vec<usize> = Vec::new();
    let mut actuator_prims: Vec<usize> = Vec::new();
    let mut scene_prim: Option<usize> = None;

    // PASS 1: Single DFS pass collecting bodies, joints, colliders, visuals, sites, cameras.
    fn dfs_extract(
        stage: &UsdStage,
        prim_idx: usize,
        owner_stack: &mut Vec<usize>,
        raw_nodes: &mut Vec<RawNode>,
        joint_prims: &mut Vec<usize>,
        actuator_prims: &mut Vec<usize>,
        scene_prim: &mut Option<usize>,
    ) {
        let prim = &stage.prims[prim_idx];
        let has_rb_api = prim.has_api("PhysicsRigidBodyAPI")
            || prim.has_api("UsdPhysicsRigidBodyAPI")
            || prim.has_api("PhysicsArticulationRootAPI")
            || prim.has_api("UsdPhysicsArticulationRootAPI");
        let rb_enabled = prim
            .attr("physics:rigidBodyEnabled")
            .and_then(UsdValue::as_bool)
            .unwrap_or(true);
        let is_body = prim_idx != 0 && has_rb_api && rb_enabled;
        let (_, resets) = prim.local_xform();
        let pushed = is_body || resets;
        let current_owner = if is_body {
            let nid = raw_nodes.len();
            raw_nodes.push(RawNode {
                body_path: prim.path.clone(),
                prim_idx,
                colliders: Vec::new(),
                visuals: Vec::new(),
                sites: Vec::new(),
                cameras: Vec::new(),
            });
            nid
        } else if resets {
            0
        } else {
            *owner_stack.last().unwrap_or(&0)
        };
        if pushed {
            owner_stack.push(current_owner);
        }

        if matches!(prim.type_name.as_str(), "PhysicsScene" | "UsdPhysicsScene")
            && scene_prim.is_none()
        {
            *scene_prim = Some(prim_idx);
        }

        let mut prune = false;
        if prim.has_api("NewtonSiteAPI") || prim.has_api("MjcPhysicsSiteAPI") {
            raw_nodes[current_owner].sites.push(prim_idx);
            prune = true;
        } else if is_gprim(prim) {
            let has_col = prim.has_api("PhysicsCollisionAPI")
                || prim.has_api("UsdPhysicsCollisionAPI")
                || prim.has_api("NewtonCollisionAPI");
            let col_enabled = prim
                .attr("physics:collisionEnabled")
                .and_then(UsdValue::as_bool)
                .unwrap_or(true);
            if has_col && col_enabled {
                raw_nodes[current_owner].colliders.push(prim_idx);
            } else {
                raw_nodes[current_owner].visuals.push(prim_idx);
            }
        }
        if matches!(prim.type_name.as_str(), "Camera" | "UsdGeomCamera") {
            raw_nodes[current_owner].cameras.push(prim_idx);
        }
        if is_joint_prim(prim) {
            joint_prims.push(prim_idx);
            prune = true;
        }
        if matches!(prim.type_name.as_str(), "MjcPhysicsActuator" | "MjcActuator") {
            actuator_prims.push(prim_idx);
            prune = true;
        }

        if !prune {
            for &child in &prim.children {
                dfs_extract(
                    stage,
                    child,
                    owner_stack,
                    raw_nodes,
                    joint_prims,
                    actuator_prims,
                    scene_prim,
                );
            }
        }
        if pushed {
            owner_stack.pop();
        }
    }

    let mut owner_stack = vec![0usize];
    dfs_extract(
        stage,
        0,
        &mut owner_stack,
        &mut raw_nodes,
        &mut joint_prims,
        &mut actuator_prims,
        &mut scene_prim,
    );

    // Decode 3-tier scene options.
    let mut options = DecodedSceneOptions::default();
    if let Some(sidx) = scene_prim {
        let sp = &stage.prims[sidx];
        tiers.insert(SchemaTier::UsdPhysics);
        if let Some(dt) = sp.attr("mjc:option:timestep").and_then(UsdValue::as_f64)
            && dt > 0.0
        {
            tiers.insert(SchemaTier::MjcPhysics);
            options.timestep_s = dt;
        } else if let Some(hz) = sp.attr("newton:timeStepsPerSecond").and_then(UsdValue::as_f64)
            && hz > 0.0
        {
            tiers.insert(SchemaTier::Newton);
            options.timestep_s = 1.0 / hz;
        }
        let grav_enabled = sp
            .attr("mjc:flag:gravity")
            .and_then(UsdValue::as_bool)
            .map(|b| {
                tiers.insert(SchemaTier::MjcPhysics);
                b
            })
            .or_else(|| {
                sp.attr("newton:gravityEnabled")
                    .and_then(UsdValue::as_bool)
                    .map(|b| {
                        tiers.insert(SchemaTier::Newton);
                        b
                    })
            })
            .unwrap_or(true);
        if !grav_enabled {
            options.gravity_world = [0.0, 0.0, 0.0];
        } else {
            let dir = sp
                .attr("physics:gravityDirection")
                .and_then(UsdValue::as_vec3)
                .unwrap_or([0.0, 0.0, -1.0]);
            let mag = sp
                .attr("physics:gravityMagnitude")
                .and_then(UsdValue::as_f64)
                .unwrap_or(9.81);
            let n = vec3_norm(dir);
            if n > 1.0e-12 {
                options.gravity_world = vec3_scale(dir, mag / n);
            }
        }
        if let Some(it) = sp.attr("mjc:option:integrator").and_then(UsdValue::as_str) {
            tiers.insert(SchemaTier::MjcPhysics);
            options.integrator = it.to_owned();
        }
        if let Some(sv) = sp.attr("mjc:option:solver").and_then(UsdValue::as_str) {
            tiers.insert(SchemaTier::MjcPhysics);
            options.solver = match sv.to_ascii_lowercase().as_str() {
                "pgs" => "PGS".to_owned(),
                "cg" => "CG".to_owned(),
                "newton" => "Newton".to_owned(),
                _ => sv.to_owned(),
            };
        }
        if let Some(iters) = sp.attr("mjc:option:iterations").and_then(UsdValue::as_i64) {
            tiers.insert(SchemaTier::MjcPhysics);
            options.iterations = Some(iters);
        } else if let Some(iters) = sp
            .attr("newton:maxSolverIterations")
            .and_then(UsdValue::as_i64)
        {
            tiers.insert(SchemaTier::Newton);
            options.iterations = Some(iters);
        }
        if let Some(cone) = sp.attr("mjc:option:cone").and_then(UsdValue::as_str) {
            tiers.insert(SchemaTier::MjcPhysics);
            options.cone = Some(cone.to_owned());
        }
        if let Some(imp) = sp.attr("mjc:option:impratio").and_then(UsdValue::as_f64) {
            tiers.insert(SchemaTier::MjcPhysics);
            options.impratio = Some(imp);
        }
    }

    // PASS 2: Build kinematic tree from joints + USD hierarchy fallback.
    let mut body_index: BTreeMap<String, usize> = BTreeMap::new();
    for (idx, node) in raw_nodes.iter().enumerate() {
        body_index.insert(node.body_path.clone(), idx);
    }
    let default_prim = stage.default_prim.clone().unwrap_or_default();

    let mut parent_of: Vec<Option<usize>> = vec![None; raw_nodes.len()];
    let mut joints_of: Vec<Vec<usize>> = vec![Vec::new(); raw_nodes.len()];
    let mut equalities: Vec<DecodedEquality> = Vec::new();

    for &jidx in &joint_prims {
        let jp = &stage.prims[jidx];
        let joint_enabled = jp
            .attr("physics:jointEnabled")
            .and_then(UsdValue::as_bool)
            .unwrap_or(true);
        if !joint_enabled {
            tiers.insert(SchemaTier::UsdPhysics);
            continue;
        }
        let b1_rels = jp.rel_targets("physics:body1");
        if b1_rels.len() != 1 {
            warnings.push(format!("joint {} missing unique physics:body1; skipped", jp.path));
            continue;
        }
        let to_path = if b1_rels[0] == default_prim {
            String::new()
        } else {
            b1_rels[0].clone()
        };
        let b0_rels = jp.rel_targets("physics:body0");
        if b0_rels.len() > 1 {
            warnings.push(format!("joint {} has multiple physics:body0; skipped", jp.path));
            continue;
        }
        let from_path = if b0_rels.is_empty() || b0_rels[0] == default_prim {
            String::new()
        } else {
            b0_rels[0].clone()
        };
        let excluded = jp
            .attr("physics:excludeFromArticulation")
            .and_then(UsdValue::as_bool)
            .unwrap_or(false);
        let Some(&from_id) = body_index.get(&from_path) else {
            continue;
        };
        let Some(&to_id) = body_index.get(&to_path) else {
            continue;
        };
        if from_id == to_id {
            return Err(UsdAdapterError::KinematicTree {
                detail: format!("self-referencing joint cycle at {}", jp.path),
            });
        }
        if excluded {
            equalities.push(DecodedEquality {
                name: sanitize_mjcf_name(&jp.path),
                kind: if jp.type_name.contains("Fixed") {
                    "weld"
                } else {
                    "connect"
                },
                body1: sanitize_mjcf_name(&raw_nodes[from_id].body_path),
                body2: sanitize_mjcf_name(&raw_nodes[to_id].body_path),
            });
            continue;
        }
        if to_id == 0 {
            warnings.push(format!("joint {} targets worldbody as body1; skipped", jp.path));
            continue;
        }
        if let Some(prev_parent) = parent_of[to_id]
            && prev_parent != from_id
        {
            // Closed loop / secondary parent → convert secondary joint to equality constraint.
            equalities.push(DecodedEquality {
                name: sanitize_mjcf_name(&jp.path),
                kind: if jp.type_name.contains("Fixed") {
                    "weld"
                } else {
                    "connect"
                },
                body1: sanitize_mjcf_name(&raw_nodes[from_id].body_path),
                body2: sanitize_mjcf_name(&raw_nodes[to_id].body_path),
            });
            continue;
        }
        parent_of[to_id] = Some(from_id);
        joints_of[to_id].push(jidx);
    }

    // Any body with no explicit joint parent attaches to its nearest USD body ancestor (or world).
    for id in 1..raw_nodes.len() {
        if parent_of[id].is_none() {
            let mut anc = stage.prims[raw_nodes[id].prim_idx].parent;
            let mut found = 0usize;
            while let Some(ap) = anc {
                if let Some(&aid) = body_index.get(&stage.prims[ap].path)
                    && aid != id
                {
                    found = aid;
                    break;
                }
                anc = stage.prims[ap].parent;
            }
            parent_of[id] = Some(found);
        }
    }

    // Cycle check across parent pointers.
    for start in 1..raw_nodes.len() {
        let mut cur = parent_of[start];
        let mut steps = 0usize;
        while let Some(p) = cur {
            if p == start {
                return Err(UsdAdapterError::KinematicTree {
                    detail: format!(
                        "kinematic cycle detected involving body {}",
                        raw_nodes[start].body_path
                    ),
                });
            }
            steps += 1;
            if steps > raw_nodes.len() {
                return Err(UsdAdapterError::KinematicTree {
                    detail: "kinematic parent graph contains a cycle".to_owned(),
                });
            }
            cur = parent_of[p];
        }
    }

    // Populate rigid transforms, factored scales, geoms, sites, cameras, joints.
    let mut bodies = Vec::with_capacity(raw_nodes.len());
    let mut body_rigid_world: Vec<Mat4> = Vec::with_capacity(raw_nodes.len());
    let mut joint_name_by_path: BTreeMap<String, String> = BTreeMap::new();

    for (id, node) in raw_nodes.iter().enumerate() {
        let world_m = if id == 0 {
            Mat4::IDENTITY
        } else {
            stage.local_to_world(node.prim_idx)
        };
        let (world_scale, world_quat, _) = world_m.factor_scale_and_quat();
        let world_pos = world_m.translation();
        // Rigid world frame (shear-free, unit scale!) — non-uniform scale is baked into geom extents.
        let rigid_w = Mat4::from_quat_translation(world_quat, world_pos);
        body_rigid_world.push(rigid_w);

        let prim = &stage.prims[node.prim_idx];
        let mass = prim.attr("physics:mass").and_then(UsdValue::as_f64);
        let com = prim.attr("physics:centerOfMass").and_then(UsdValue::as_vec3);
        let diag_inertia = prim
            .attr("physics:diagonalInertia")
            .and_then(UsdValue::as_vec3);
        let is_mocap = prim
            .attr("physics:kinematicEnabled")
            .and_then(UsdValue::as_bool)
            .unwrap_or(false);
        if is_mocap || mass.is_some() || com.is_some() || diag_inertia.is_some() {
            tiers.insert(SchemaTier::UsdPhysics);
        }

        bodies.push(DecodedBodyNode {
            id,
            name: sanitize_mjcf_name(&node.body_path),
            body_path: node.body_path.clone(),
            parent_id: parent_of[id],
            world_pos,
            world_quat,
            world_scale,
            local_pos: world_pos,
            local_quat: world_quat,
            is_mocap,
            mass,
            com,
            diag_inertia,
            joints: Vec::new(),
            geoms: Vec::new(),
            sites: Vec::new(),
            cameras: Vec::new(),
            children: Vec::new(),
        });
    }

    for id in 1..raw_nodes.len() {
        let pid = parent_of[id].unwrap_or(0);
        bodies[pid].children.push(id);
        let (p_inv, _) = body_rigid_world[pid]
            .inverse_affine()
            .unwrap_or((Mat4::IDENTITY, 1.0));
        let rel = body_rigid_world[id].mul(p_inv);
        let (_, rel_q, _) = rel.factor_scale_and_quat();
        bodies[id].local_pos = rel.translation();
        bodies[id].local_quat = rel_q;

        // Decode joints connecting `pid` -> `id`.
        for &jidx in &joints_of[id] {
            let jp = &stage.prims[jidx];
            tiers.insert(SchemaTier::UsdPhysics);
            let kind = match jp.type_name.as_str() {
                "PhysicsRevoluteJoint" | "UsdPhysicsRevoluteJoint" => DecodedJointKind::Hinge,
                "PhysicsPrismaticJoint" | "UsdPhysicsPrismaticJoint" => DecodedJointKind::Slide,
                "PhysicsSphericalJoint" | "UsdPhysicsSphericalJoint" => DecodedJointKind::Ball,
                "PhysicsFixedJoint" | "UsdPhysicsFixedJoint" => DecodedJointKind::Fixed,
                _ => DecodedJointKind::Free,
            };
            let axis = match jp.attr("physics:axis").and_then(UsdValue::as_str).unwrap_or("X") {
                "Y" | "y" => [0.0, 1.0, 0.0],
                "Z" | "z" => [0.0, 0.0, 1.0],
                _ => [1.0, 0.0, 0.0],
            };
            let pos_in_child = jp
                .attr("physics:localPos1")
                .and_then(UsdValue::as_vec3)
                .unwrap_or([0.0, 0.0, 0.0]);
            let lo = jp.attr("physics:lowerLimit").and_then(UsdValue::as_f64);
            let hi = jp.attr("physics:upperLimit").and_then(UsdValue::as_f64);
            let (limited, range) = match (lo, hi) {
                (Some(a), Some(b)) if a.is_finite() && b.is_finite() && a < b => {
                    let conv = if kind == DecodedJointKind::Hinge {
                        [a.to_radians(), b.to_radians()]
                    } else {
                        [a, b]
                    };
                    (true, Some(conv))
                }
                _ => (false, None),
            };
            let armature = resolve_f64_tier(jp, "mjc:armature", Some("newton:armature"), None, &mut tiers);
            let damping = resolve_f64_tier(jp, "mjc:damping", Some("newton:damping"), None, &mut tiers);
            let stiffness = resolve_f64_tier(jp, "mjc:stiffness", None, None, &mut tiers);
            let frictionloss =
                resolve_f64_tier(jp, "mjc:frictionloss", Some("newton:friction"), None, &mut tiers);

            let jname = sanitize_mjcf_name(&jp.path);
            joint_name_by_path.insert(jp.path.clone(), jname.clone());
            if kind != DecodedJointKind::Fixed {
                bodies[id].joints.push(DecodedJoint {
                    name: jname,
                    prim_path: jp.path.clone(),
                    kind,
                    axis,
                    pos_in_child,
                    limited,
                    range,
                    armature,
                    damping,
                    stiffness,
                    frictionloss,
                });
            }
        }
        // In OpenUSD Physics, a dynamic root rigid body (`pid == 0`, not kinematic/mocap)
        // with no explicit PhysicsJoint connecting it to world is a 6-DOF free-floating body.
        if pid == 0 && joints_of[id].is_empty() && !bodies[id].is_mocap {
            let free_name = format!("{}_free", bodies[id].name);
            bodies[id].joints.push(DecodedJoint {
                name: free_name,
                prim_path: raw_nodes[id].body_path.clone(),
                kind: DecodedJointKind::Free,
                axis: [0.0, 0.0, 1.0],
                pos_in_child: [0.0, 0.0, 0.0],
                limited: false,
                range: None,
                armature: None,
                damping: None,
                stiffness: None,
                frictionloss: None,
            });
        }
    }

    // Decode geoms, sites, cameras for every node (including worldbody `0`).
    for (id, node) in raw_nodes.iter().enumerate() {
        let (b_inv, _) = body_rigid_world[id]
            .inverse_affine()
            .unwrap_or((Mat4::IDENTITY, 1.0));
        for (&gidx, is_col) in node
            .colliders
            .iter()
            .map(|i| (i, true))
            .chain(node.visuals.iter().map(|i| (i, false)))
        {
            let gp = &stage.prims[gidx];
            let gm_w = stage.local_to_world(gidx);
            let (gscale, gquat_w, _) = gm_w.factor_scale_and_quat();
            let gm_rigid_w = Mat4::from_quat_translation(gquat_w, gm_w.translation());
            let gm_local = gm_rigid_w.mul(b_inv);
            let (_, mut local_quat, _) = gm_local.factor_scale_and_quat();
            let local_pos = gm_local.translation();
            let sx = gscale[0].abs().max(1.0e-6);
            let sy = gscale[1].abs().max(1.0e-6);
            let sz = gscale[2].abs().max(1.0e-6);

            let (shape, axis_rot) = match gp.type_name.as_str() {
                "Sphere" => {
                    let r = gp.attr("radius").and_then(UsdValue::as_f64).unwrap_or(1.0);
                    (
                        DecodedGeomShape::Sphere {
                            radius: r * sx.max(sy).max(sz),
                        },
                        None,
                    )
                }
                "Cube" => {
                    let s = gp.attr("size").and_then(UsdValue::as_f64).unwrap_or(2.0) * 0.5;
                    (
                        DecodedGeomShape::Box {
                            half_extents: [s * sx, s * sy, s * sz],
                        },
                        None,
                    )
                }
                "Capsule" => {
                    let r = gp.attr("radius").and_then(UsdValue::as_f64).unwrap_or(0.5);
                    let h = gp.attr("height").and_then(UsdValue::as_f64).unwrap_or(1.0) * 0.5;
                    match gp.attr("axis").and_then(UsdValue::as_str).unwrap_or("Z") {
                        "X" | "x" => (
                            DecodedGeomShape::Capsule {
                                radius: r * sy.max(sz),
                                half_length: h * sx,
                            },
                            Some(quat_from_axis_angle(
                                [0.0, 1.0, 0.0],
                                core::f64::consts::FRAC_PI_2,
                            )),
                        ),
                        "Y" | "y" => (
                            DecodedGeomShape::Capsule {
                                radius: r * sx.max(sz),
                                half_length: h * sy,
                            },
                            Some(quat_from_axis_angle(
                                [1.0, 0.0, 0.0],
                                -core::f64::consts::FRAC_PI_2,
                            )),
                        ),
                        _ => (
                            DecodedGeomShape::Capsule {
                                radius: r * sx.max(sy),
                                half_length: h * sz,
                            },
                            None,
                        ),
                    }
                }
                "Cylinder" => {
                    let r = gp.attr("radius").and_then(UsdValue::as_f64).unwrap_or(0.5);
                    let h = gp.attr("height").and_then(UsdValue::as_f64).unwrap_or(1.0) * 0.5;
                    match gp.attr("axis").and_then(UsdValue::as_str).unwrap_or("Z") {
                        "X" | "x" => (
                            DecodedGeomShape::Cylinder {
                                radius: r * sy.max(sz),
                                half_length: h * sx,
                            },
                            Some(quat_from_axis_angle(
                                [0.0, 1.0, 0.0],
                                core::f64::consts::FRAC_PI_2,
                            )),
                        ),
                        "Y" | "y" => (
                            DecodedGeomShape::Cylinder {
                                radius: r * sx.max(sz),
                                half_length: h * sy,
                            },
                            Some(quat_from_axis_angle(
                                [1.0, 0.0, 0.0],
                                -core::f64::consts::FRAC_PI_2,
                            )),
                        ),
                        _ => (
                            DecodedGeomShape::Cylinder {
                                radius: r * sx.max(sy),
                                half_length: h * sz,
                            },
                            None,
                        ),
                    }
                }
                "Plane" => (DecodedGeomShape::Plane, None),
                _ => {
                    let r = gp.attr("radius").and_then(UsdValue::as_f64).unwrap_or(0.05);
                    (DecodedGeomShape::Sphere { radius: r * sx }, None)
                }
            };
            if let Some(q_ax) = axis_rot {
                local_quat = quat_mul(local_quat, q_ax);
            }

            let condim = gp.attr("mjc:condim").and_then(UsdValue::as_i64).map(|v| {
                tiers.insert(SchemaTier::MjcPhysics);
                v
            });
            let priority = gp.attr("mjc:priority").and_then(UsdValue::as_i64).map(|v| {
                tiers.insert(SchemaTier::MjcPhysics);
                v
            });
            let margin = resolve_f64_tier(gp, "mjc:margin", Some("newton:contactMargin"), None, &mut tiers);
            let gap = resolve_f64_tier(gp, "mjc:gap", Some("newton:contactGap"), None, &mut tiers);

            let slide_f = gp
                .attr("physics:dynamicFriction")
                .and_then(UsdValue::as_f64)
                .or_else(|| gp.attr("physics:staticFriction").and_then(UsdValue::as_f64));
            let spin_f = resolve_f64_tier(
                gp,
                "mjc:torsionalfriction",
                Some("newton:torsionalFriction"),
                None,
                &mut tiers,
            );
            let roll_f = resolve_f64_tier(
                gp,
                "mjc:rollingfriction",
                Some("newton:rollingFriction"),
                None,
                &mut tiers,
            );
            let friction = if slide_f.is_some() || spin_f.is_some() || roll_f.is_some() {
                if slide_f.is_some() {
                    tiers.insert(SchemaTier::UsdPhysics);
                }
                Some([
                    slide_f.unwrap_or(1.0),
                    spin_f.unwrap_or(0.005),
                    roll_f.unwrap_or(0.0001),
                ])
            } else {
                None
            };
            let solref = gp
                .attr("mjc:solref")
                .and_then(UsdValue::as_float_array)
                .filter(|a| a.len() >= 2)
                .map(|a| {
                    tiers.insert(SchemaTier::MjcPhysics);
                    [a[0], a[1]]
                });
            let solimp = gp
                .attr("mjc:solimp")
                .and_then(UsdValue::as_float_array)
                .filter(|a| a.len() >= 5)
                .map(|a| {
                    tiers.insert(SchemaTier::MjcPhysics);
                    [a[0], a[1], a[2], a[3], a[4]]
                });
            let rgba = gp.attr("mjc:rgba").and_then(UsdValue::as_vec4);
            let mass = gp.attr("physics:mass").and_then(UsdValue::as_f64);
            let density = gp.attr("physics:density").and_then(UsdValue::as_f64);

            bodies[id].geoms.push(DecodedGeom {
                name: sanitize_mjcf_name(&gp.path),
                prim_path: gp.path.clone(),
                is_collider: is_col,
                shape,
                local_pos,
                local_quat,
                condim,
                priority,
                margin,
                gap,
                friction,
                solref,
                solimp,
                rgba,
                mass,
                density,
            });
        }

        for &sidx in &node.sites {
            let sp = &stage.prims[sidx];
            if sp.has_api("MjcPhysicsSiteAPI") {
                tiers.insert(SchemaTier::MjcPhysics);
            } else if sp.has_api("NewtonSiteAPI") {
                tiers.insert(SchemaTier::Newton);
            }
            let sm_w = stage.local_to_world(sidx);
            let (_, sq_w, _) = sm_w.factor_scale_and_quat();
            let sm_local = Mat4::from_quat_translation(sq_w, sm_w.translation()).mul(b_inv);
            let (_, lq, _) = sm_local.factor_scale_and_quat();
            bodies[id].sites.push(DecodedSite {
                name: sanitize_mjcf_name(&sp.path),
                prim_path: sp.path.clone(),
                local_pos: sm_local.translation(),
                local_quat: lq,
                size: sp.attr("radius").and_then(UsdValue::as_f64).unwrap_or(0.01),
            });
        }

        for &cidx in &node.cameras {
            let cp = &stage.prims[cidx];
            let cm_w = stage.local_to_world(cidx);
            let (_, cq_w, _) = cm_w.factor_scale_and_quat();
            let cm_local = Mat4::from_quat_translation(cq_w, cm_w.translation()).mul(b_inv);
            let (_, lq, _) = cm_local.factor_scale_and_quat();
            let focal = cp.attr("focalLength").and_then(UsdValue::as_f64).unwrap_or(24.0);
            let v_ap = cp
                .attr("verticalAperture")
                .and_then(UsdValue::as_f64)
                .unwrap_or(20.0);
            let fovy_deg = (2.0 * fs_math::det::atan(0.5 * v_ap / focal.max(1.0e-6))).to_degrees();
            bodies[id].cameras.push(DecodedCamera {
                name: sanitize_mjcf_name(&cp.path),
                prim_path: cp.path.clone(),
                local_pos: cm_local.translation(),
                local_quat: lq,
                fovy_deg,
            });
        }
    }

    // Decode MjcPhysicsActuators.
    let mut actuators = Vec::new();
    for &aidx in &actuator_prims {
        let ap = &stage.prims[aidx];
        tiers.insert(SchemaTier::MjcPhysics);
        let Some(target_path) = ap.rel_targets("mjc:target").first() else {
            continue;
        };
        let Some(joint_name) = joint_name_by_path.get(target_path) else {
            continue;
        };
        let gear = ap
            .attr("mjc:gear")
            .and_then(UsdValue::as_float_array)
            .and_then(|a| a.first().copied())
            .unwrap_or(1.0);
        let cr_min = ap.attr("mjc:ctrlRange:min").and_then(UsdValue::as_f64);
        let cr_max = ap.attr("mjc:ctrlRange:max").and_then(UsdValue::as_f64);
        let ctrl_range = match (cr_min, cr_max) {
            (Some(lo), Some(hi)) if lo < hi => Some([lo, hi]),
            _ => None,
        };
        let fr_min = ap.attr("mjc:forceRange:min").and_then(UsdValue::as_f64);
        let fr_max = ap.attr("mjc:forceRange:max").and_then(UsdValue::as_f64);
        let force_range = match (fr_min, fr_max) {
            (Some(lo), Some(hi)) if lo < hi => Some([lo, hi]),
            _ => None,
        };
        actuators.push(DecodedActuator {
            name: sanitize_mjcf_name(&ap.path),
            target_joint: joint_name.clone(),
            gear,
            ctrl_range,
            force_range,
        });
    }

    let model_name = stage
        .default_prim
        .as_deref()
        .map(sanitize_mjcf_name)
        .unwrap_or_else(|| "usd_model".to_owned());

    Ok(DecodedKinematicModel {
        model_name,
        options,
        bodies,
        actuators,
        equalities,
        tiers_used: tiers,
        warnings,
    })
}
