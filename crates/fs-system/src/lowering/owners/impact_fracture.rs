//! Cross-owner dynamic impact fracture composition: couples the pure solid
//! crater-splitting kernel (`fs-solid::brittle::impact_split`) with native
//! multibody rigid-assembly release (`fs-mbd::assembly::{RigidAssembly, ejection}`)
//! cleanly inside `fs-system`, keeping `fs-solid` and `fs-mbd` strictly
//! decoupled per Operating Rule 1.
//!
//! Feature gate: `fracture-slices` (`slices` + `solid-slices` + `fs-ga` +
//! `fs-geom` + `fs-query` + `fs-rep-mesh`).

#![deny(unsafe_code)]
#![warn(missing_docs)]

use core::fmt;
use std::collections::BTreeMap;

use fs_exec::Cx;
use fs_ga::Mat3;
use fs_geom::Point3;
use fs_mbd::assembly::ejection::{
    RelativeSeparationControls, RelativeSeparationError, RelativeSeparationResult,
    RelativeSeparationTwist,
};
use fs_mbd::assembly::{AssemblyBalance, AssemblyControls, AssemblyError, AssemblyPart, RigidAssembly};
use fs_mbd::{DynamicsError, MassProperties, Pose, RigidBodyState, UnitQuaternion, Vec3};
use fs_query::MeshMoments;
use fs_rep_mesh::voronoi_cut::TaggedMesh;
use fs_solid::brittle::impact_split::{
    ChildCollider, ChildRole, DeclineReason, IMPACT_CONSERVATION_REL_TOL, ImpactAdmissibilityReport,
    ImpactContactSample, ImpactMaterialCard, ImpactSplitConfig, ImpactSplitError,
    ImpactSplitOutcome, ImpactSplitReceipt, ImpactTargetSolid, ParentKinematics,
    split_solid_on_impact,
};

/// One world-frame contact impulse delivered to a rigid breakable solid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldImpactContact {
    /// Target rigid body identifier.
    pub target_body_id: u64,
    /// Striker rigid body identifier.
    pub striker_body_id: u64,
    /// Contact location in world coordinates `[m]`.
    pub hit_point_world_m: Vec3,
    /// Inward normal pointing into the target solid in world coordinates `[1]`.
    pub inward_normal_world: Vec3,
    /// Nonnegative normal contact impulse magnitude `J` `[N s]`.
    pub normal_impulse_ns: f64,
    /// Nonnegative pre-impact normal approach speed `v_approach` `[m/s]`.
    pub approach_speed_m_s: f64,
    /// Effective coefficient of restitution `e_eff` in `[0, 1]`.
    pub effective_restitution: f64,
    /// Striker characteristic contact width `w_striker` `[m]`.
    pub striker_width_m: f64,
    /// Explicit solver substep or Hertzian contact duration `dt_contact` `[s]`.
    pub contact_duration_s: f64,
    /// Optional exact pre-minus-post kinetic energy change `[J]`.
    pub exact_inelastic_work_j: Option<f64>,
}

/// An intact or fractured breakable rigid body in world coordinates.
///
/// The body's `mesh` is always centered in its own COM-relative body frame
/// (so `mesh` centroid == `[0, 0, 0]`, matching `state.pose()`), making every
/// spawned child shard or concave remainder directly eligible for secondary
/// multi-generation impact fracture.
#[derive(Clone, Debug, PartialEq)]
pub struct ImpactFractureBody {
    /// Canonical body identifier.
    pub body_id: u64,
    /// Multi-generation lineage depth (`0` for original intact solid).
    pub generation: u32,
    /// Optional immediate parent body identifier (`None` for generation 0).
    pub parent_body_id: Option<u64>,
    /// Closed outward-oriented manifold surface mesh in COM-centered body coordinates,
    /// preserving original exterior `source_face` provenance across generations.
    pub mesh: TaggedMesh,
    /// Exact cancellation-free geometric moments in COM-centered body coordinates.
    pub moments: MeshMoments,
    /// Card-backed brittle impact material specification.
    pub material: ImpactMaterialCard,
    /// Native `fs-mbd` full inertia tensor & mass properties about the body COM.
    pub mass_properties: MassProperties,
    /// Native `fs-mbd` rigid-body state (world pose, linear & body angular momentum).
    pub state: RigidBodyState,
    /// Role-appropriate collider (populated for spawned shards & concave remainders).
    pub collider: Option<ChildCollider>,
}

impl ImpactFractureBody {
    /// Construct a generation-0 intact breakable rigid body from an arbitrary
    /// reference mesh, automatically centering the body-local mesh at its exact
    /// [`MeshMoments`] center of mass and assembling its full `fs-mbd`
    /// [`MassProperties`] tensor.
    ///
    /// # Errors
    /// Returns [`ImpactFractureError`] on invalid material card, degenerate mesh,
    /// or invalid rigid-body state/inertia.
    pub fn new_intact(
        body_id: u64,
        reference_mesh: &TaggedMesh,
        material: ImpactMaterialCard,
        world_origin_offset_m: Vec3,
        orientation: UnitQuaternion,
        linear_velocity_world_m_s: Vec3,
        angular_velocity_body_rad_s: Vec3,
    ) -> Result<Self, ImpactFractureError> {
        material.validate()?;
        let pts: Vec<[f64; 3]> = reference_mesh
            .positions
            .iter()
            .map(|p| [p.x, p.y, p.z])
            .collect();
        let ref_moments = MeshMoments::from_indexed(&pts, &reference_mesh.triangles)
            .map_err(ImpactSplitError::Moments)?;
        let com_ref = ref_moments.com;
        let centered_mesh = shift_tagged_mesh(reference_mesh, [-com_ref[0], -com_ref[1], -com_ref[2]]);
        let centered_pts: Vec<[f64; 3]> = centered_mesh
            .positions
            .iter()
            .map(|p| [p.x, p.y, p.z])
            .collect();
        let moments = MeshMoments::from_indexed(&centered_pts, &centered_mesh.triangles)
            .map_err(ImpactSplitError::Moments)?;
        let mass = material.density_kg_m3 * moments.volume;
        let inertia = moments.inertia_for_mass(mass);
        let mass_properties = MassProperties::from_inertia_tensor(
            mass,
            Vec3::ZERO,
            mat3_from_rows(inertia),
        )?;

        let com_world = world_origin_offset_m.add(orientation.rotate_body_to_world(Vec3::new(
            com_ref[0], com_ref[1], com_ref[2],
        )));
        let pose = Pose::new(com_world, orientation)?;
        let p_world = linear_velocity_world_m_s.scale(mass);
        let l_body = mass_properties
            .inertia_tensor_body()
            .apply(fs_ga::Vec3::new(
                angular_velocity_body_rad_s.x,
                angular_velocity_body_rad_s.y,
                angular_velocity_body_rad_s.z,
            ));
        let state = RigidBodyState::new(pose, p_world, Vec3::new(l_body.x, l_body.y, l_body.z))?;

        Ok(Self {
            body_id,
            generation: 0,
            parent_body_id: None,
            mesh: centered_mesh,
            moments,
            material,
            mass_properties,
            state,
            collider: None,
        })
    }
}

/// One newly spawned rigid child produced by [`execute_impact_fracture_event`].
#[derive(Clone, Debug, PartialEq)]
pub struct ImpactFractureSpawn {
    /// Complete rigid-body and COM-centered mesh state ready for further simulation or re-impact.
    pub body: ImpactFractureBody,
    /// Whether this child is an excavated convex shard or an open concave remainder.
    pub role: ChildRole,
}

/// Coupled evidence receipt combining `fs-solid`'s crater-split thermodynamic
/// ledger with `fs-mbd`'s native `RigidAssembly` momentum & energy audit.
#[derive(Clone, Debug, PartialEq)]
pub struct ImpactFractureEventReceipt {
    /// Solid-kernel crater excavation, volume, and First-Law receipt.
    pub solid_receipt: ImpactSplitReceipt,
    /// Native `fs-mbd` release momentum & energy balance reconstructed from returned rigid states.
    pub mbd_balance: AssemblyBalance,
    /// Native `fs-mbd` joint separation work supplied by internal impulses `[J]`.
    pub mbd_supplied_work_j: f64,
    /// Worst relative-velocity realization residual across children `[m/s]`.
    pub max_relative_velocity_residual_m_s: f64,
    /// Worst relative-angular-velocity realization residual across children `[rad/s]`.
    pub max_relative_angular_velocity_residual_rad_s: f64,
    /// Cross-owner First-Law residual `|W_inelastic + deficit - (W_surf + W_crush + mbd_supplied_work_j + Q_thermal)| / max(1, W_inelastic)`.
    pub coupled_first_law_rel_error: f64,
}

/// Outcome of executing a coupled `fs-solid` + `fs-mbd` dynamic impact fracture event.
#[derive(Clone, Debug, PartialEq)]
pub enum ImpactFractureOutcome {
    /// Impact declined cleanly; parent body remains intact in the simulation world.
    Intact {
        /// Typed decline reason.
        reason: DeclineReason,
        /// Admissibility report when evaluated.
        admissibility: Option<ImpactAdmissibilityReport>,
    },
    /// Parent fractured into native `fs-mbd` rigid shards + open concave remainders.
    Fractured {
        /// Newly spawned child bodies in canonical order.
        spawns: Vec<ImpactFractureSpawn>,
        /// Retained Voronoi seed positions in parent body coordinates `[m]`.
        retained_seeds_body_m: Vec<[f64; 3]>,
        /// Full coupled `fs-solid` + `fs-mbd` conservation receipt.
        receipt: ImpactFractureEventReceipt,
        /// Raw `fs-mbd` relative-twist release result.
        mbd_release: RelativeSeparationResult,
    },
}

/// Structured fail-closed error for coupled dynamic impact fracture in `fs-system`.
#[derive(Clone, Debug, PartialEq)]
pub enum ImpactFractureError {
    /// Solid-kernel fracture refusal.
    Solid(ImpactSplitError),
    /// Native `fs-mbd` dynamics refusal.
    Dynamics(DynamicsError),
    /// Native `fs-mbd` rigid-assembly refusal.
    Assembly(AssemblyError),
    /// Native `fs-mbd` relative-twist separation refusal.
    Separation(RelativeSeparationError),
    /// Cross-owner energy consistency check failed.
    CoupledEnergyMismatch {
        /// Observed relative discrepancy.
        rel_error: f64,
        /// Declared tolerance.
        tolerance: f64,
    },
}

impl fmt::Display for ImpactFractureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Solid(e) => write!(f, "impact fracture solid kernel error: {e}"),
            Self::Dynamics(e) => write!(f, "impact fracture rigid dynamics error: {e:?}"),
            Self::Assembly(e) => write!(f, "impact fracture rigid assembly error: {e}"),
            Self::Separation(e) => write!(f, "impact fracture MBD separation error: {e}"),
            Self::CoupledEnergyMismatch {
                rel_error,
                tolerance,
            } => write!(
                f,
                "coupled solid/MBD First-Law mismatch: rel_error={rel_error:.3e} > tol={tolerance:.3e}"
            ),
        }
    }
}

impl std::error::Error for ImpactFractureError {}

impl From<ImpactSplitError> for ImpactFractureError {
    fn from(e: ImpactSplitError) -> Self {
        Self::Solid(e)
    }
}

impl From<DynamicsError> for ImpactFractureError {
    fn from(e: DynamicsError) -> Self {
        Self::Dynamics(e)
    }
}

impl From<AssemblyError> for ImpactFractureError {
    fn from(e: AssemblyError) -> Self {
        Self::Assembly(e)
    }
}

impl From<RelativeSeparationError> for ImpactFractureError {
    fn from(e: RelativeSeparationError) -> Self {
        Self::Separation(e)
    }
}

/// Execute one coupled on-the-fly dynamic impact fracture event on `parent`,
/// combining `fs-solid::brittle::impact_split` crater excavation with
/// `fs-mbd::assembly::RigidAssembly::release_relative_twists`.
///
/// # Errors
/// Returns [`ImpactFractureError`] on invalid inputs, budget exhaustion,
/// cancellation, or conservation refusal. On error or [`ImpactFractureOutcome::Intact`],
/// the parent body is left completely untouched.
#[allow(clippy::too_many_lines)]
pub fn execute_impact_fracture_event(
    parent: &ImpactFractureBody,
    world_contacts: &[WorldImpactContact],
    config: &ImpactSplitConfig,
    next_child_id_start: u64,
    cx: &Cx<'_>,
) -> Result<ImpactFractureOutcome, ImpactFractureError> {
    if cx.checkpoint().is_err() {
        return Err(ImpactFractureError::Solid(ImpactSplitError::Cancelled));
    }

    let parent_pose = parent.state.pose();
    let parent_pos = parent_pose.position_world();
    let parent_rot = parent_pose.orientation();

    // Transform world-frame contact samples into parent's COM-centered body frame.
    let mut local_contacts = Vec::with_capacity(world_contacts.len());
    for wc in world_contacts {
        if wc.target_body_id != parent.body_id {
            continue;
        }
        let p_local = parent_rot.rotate_world_to_body(wc.hit_point_world_m.sub(parent_pos));
        let n_local = parent_rot.rotate_world_to_body(wc.inward_normal_world);
        local_contacts.push(ImpactContactSample {
            target_body_id: wc.target_body_id,
            striker_body_id: wc.striker_body_id,
            hit_point_local_m: [p_local.x, p_local.y, p_local.z],
            inward_normal_local: [n_local.x, n_local.y, n_local.z],
            normal_impulse_ns: wc.normal_impulse_ns,
            approach_speed_m_s: wc.approach_speed_m_s,
            effective_restitution: wc.effective_restitution,
            striker_width_m: wc.striker_width_m,
            contact_duration_s: wc.contact_duration_s,
            exact_inelastic_work_j: wc.exact_inelastic_work_j,
        });
    }

    let v_world = parent
        .state
        .center_of_mass_velocity_world(parent.mass_properties)?;
    let v_body = parent_rot.rotate_world_to_body(v_world);
    let w_body = parent
        .mass_properties
        .angular_velocity_body(parent.state.angular_momentum_body());

    let target = ImpactTargetSolid {
        body_id: parent.body_id,
        generation: parent.generation,
        mesh: parent.mesh.clone(),
        material: parent.material.clone(),
        kinematics: ParentKinematics {
            linear_velocity_m_s: [v_body.x, v_body.y, v_body.z],
            angular_velocity_rad_s: [w_body.x, w_body.y, w_body.z],
        },
    };

    let outcome = split_solid_on_impact(&target, &local_contacts, config, cx)?;
    let split = match outcome {
        ImpactSplitOutcome::NoSplit {
            reason,
            admissibility,
        } => {
            return Ok(ImpactFractureOutcome::Intact {
                reason,
                admissibility,
            });
        }
        ImpactSplitOutcome::Split(res) => *res,
    };

    // Assemble native `fs-mbd::assembly::RigidAssembly` from all fractured children
    // in parent's body coordinates.
    let n = split.children.len();
    let mut parts = Vec::with_capacity(n);
    for child in &split.children {
        let props = MassProperties::from_inertia_tensor(
            child.mass_kg,
            Vec3::ZERO,
            mat3_from_rows(child.inertia_tensor_kg_m2),
        )?;
        let com_b = Vec3::new(
            child.moments.com[0],
            child.moments.com[1],
            child.moments.com[2],
        );
        parts.push(AssemblyPart {
            properties: props,
            pose_in_reference: Pose::new(com_b, UnitQuaternion::IDENTITY)?,
        });
    }

    let p_scale = vec3_norm(parent.state.linear_momentum_world()).max(1.0);
    let l_scale = vec3_norm(parent.state.angular_momentum_body()).max(1.0);
    let e_scale = split
        .receipt
        .inelastic_work_j
        .max(split.receipt.separation_kinetic_energy_j)
        .max(1.0);

    let assembly_controls = AssemblyControls {
        maximum_parts: config.budget.max_shards.max(n),
        maximum_impulses: n.saturating_mul(2).max(4),
        linear_momentum_tolerance_ns: 1.0e-9 * p_scale,
        angular_momentum_tolerance_nms: 1.0e-9 * l_scale,
        energy_tolerance_j: 1.0e-9 * e_scale,
    };

    let assembly = RigidAssembly::new(&parts, assembly_controls, || cx.checkpoint().is_err())?;

    // Build exact parent rigid-body state at the composite COM (accounting for any
    // sub-1e-13 numerical COM shift between parent mesh and child sum).
    let comp_com_body = assembly.center_of_mass_in_reference();
    let comp_com_world = parent_pos.add(parent_rot.rotate_body_to_world(comp_com_body));
    let comp_props = assembly.properties();
    let comp_v_world = v_world.add(
        parent_rot.rotate_body_to_world(w_body.cross(comp_com_body)),
    );
    let comp_p_world = comp_v_world.scale(comp_props.mass());
    let comp_l_body_ga = comp_props.inertia_tensor_body().apply(fs_ga::Vec3::new(
        w_body.x, w_body.y, w_body.z,
    ));
    let parent_at_comp = RigidBodyState::new(
        Pose::new(comp_com_world, parent_rot)?,
        comp_p_world,
        Vec3::new(comp_l_body_ga.x, comp_l_body_ga.y, comp_l_body_ga.z),
    )?;

    // Choose reference part: prefer the largest-mass ConcaveRemainder if present,
    // else the largest-mass ExcavatedShard.
    let mut ref_idx = 0usize;
    for (idx, child) in split.children.iter().enumerate() {
        let better = match (split.children[ref_idx].role, child.role) {
            (ChildRole::ExcavatedShard, ChildRole::ConcaveRemainder) => true,
            (ChildRole::ConcaveRemainder, ChildRole::ExcavatedShard) => false,
            _ => child.mass_kg > split.children[ref_idx].mass_kg,
        };
        if better {
            ref_idx = idx;
        }
    }

    // Convert `fs-solid`'s projected `(separation_dv, separation_domega)` into
    // `RelativeSeparationTwist` relative to `ref_idx`'s final rigid velocity field.
    let ref_dv = to_mbd_vec3(split.children[ref_idx].separation_dv_m_s);
    let ref_dw = to_mbd_vec3(split.children[ref_idx].separation_domega_rad_s);
    let ref_pos = assembly.parts()[ref_idx].pose_in_reference.position_world();

    let mut targets = Vec::with_capacity(n);
    for (idx, child) in split.children.iter().enumerate() {
        if idx == ref_idx {
            targets.push(RelativeSeparationTwist::ZERO);
        } else {
            let pos_i = assembly.parts()[idx].pose_in_reference.position_world();
            let arm_rel = pos_i.sub(ref_pos);
            let dv_i = to_mbd_vec3(child.separation_dv_m_s);
            let dw_i = to_mbd_vec3(child.separation_domega_rad_s);
            // Relative COM velocity minus the reference's final rigid velocity field at pos_i:
            // v_i - (v_ref + w_ref x (pos_i - pos_ref))
            // = (dv_i - ref_dv) - ref_dw x (pos_i - pos_ref).
            let rel_v = dv_i.sub(ref_dv).sub(ref_dw.cross(arm_rel));
            let rel_w = dw_i.sub(ref_dw);
            targets.push(RelativeSeparationTwist {
                relative_velocity_assembly_m_s: rel_v,
                relative_angular_velocity_assembly_rad_s: rel_w,
            });
        }
    }

    let max_source_work = (split.receipt.separation_kinetic_energy_j + 1.0e-9 * e_scale).max(0.0);
    let sep_controls = RelativeSeparationControls {
        assembly: assembly_controls,
        relative_velocity_tolerance_m_s: 1.0e-9 * (vec3_norm(v_world).max(1.0) + 10.0),
        relative_angular_velocity_tolerance_rad_s: 1.0e-9 * (vec3_norm(w_body).max(1.0) + 10.0),
        maximum_supplied_work_j: max_source_work,
    };

    let mbd_release = assembly.release_relative_twists(
        parent_at_comp,
        ref_idx,
        &targets,
        sep_controls,
        || cx.checkpoint().is_err(),
    )?;

    // Cross-owner First-Law audit: verify `fs-mbd`'s supplied impulse work closes
    // `W_inelastic + deficit == W_surf + W_crush + mbd_supplied_work_j + Q_thermal`.
    let lhs = split.receipt.inelastic_work_j + split.receipt.energy_deficit_j;
    let rhs = split.receipt.surface_fracture_work_j
        + split.receipt.crush_dissipation_j
        + mbd_release.release.supplied_work_j
        + split.receipt.thermal_dissipation_j;
    let coupled_first_law_rel_error = (lhs - rhs).abs() / lhs.max(1.0);
    if !(coupled_first_law_rel_error.is_finite()
        && coupled_first_law_rel_error <= IMPACT_CONSERVATION_REL_TOL)
    {
        return Err(ImpactFractureError::CoupledEnergyMismatch {
            rel_error: coupled_first_law_rel_error,
            tolerance: IMPACT_CONSERVATION_REL_TOL,
        });
    }

    // Center each child mesh at its own COM so spawned children are immediately
    // ready for multi-generation secondary impact fracture!
    let mut spawns = Vec::with_capacity(n);
    for (idx, ((child, part), body_state)) in split
        .children
        .into_iter()
        .zip(parts.into_iter())
        .zip(mbd_release.release.bodies.iter().copied())
        .enumerate()
    {
        let com = child.moments.com;
        let local_mesh = shift_tagged_mesh(&child.mesh, [-com[0], -com[1], -com[2]]);
        let local_pts: Vec<[f64; 3]> = local_mesh
            .positions
            .iter()
            .map(|p| [p.x, p.y, p.z])
            .collect();
        let local_moments = MeshMoments::from_indexed(&local_pts, &local_mesh.triangles)
            .map_err(ImpactSplitError::Moments)?;
        spawns.push(ImpactFractureSpawn {
            body: ImpactFractureBody {
                body_id: next_child_id_start.saturating_add(idx as u64),
                generation: child.generation,
                parent_body_id: Some(parent.body_id),
                mesh: local_mesh,
                moments: local_moments,
                material: parent.material.clone(),
                mass_properties: part.properties,
                state: body_state,
                collider: Some(child.collider),
            },
            role: child.role,
        });
    }

    let receipt = ImpactFractureEventReceipt {
        solid_receipt: split.receipt,
        mbd_balance: mbd_release.release.balance,
        mbd_supplied_work_j: mbd_release.release.supplied_work_j,
        max_relative_velocity_residual_m_s: mbd_release.maximum_relative_velocity_residual_m_s,
        max_relative_angular_velocity_residual_rad_s: mbd_release
            .maximum_relative_angular_velocity_residual_rad_s,
        coupled_first_law_rel_error,
    };

    Ok(ImpactFractureOutcome::Fractured {
        spawns,
        retained_seeds_body_m: split.retained_seeds_m,
        receipt,
        mbd_release,
    })
}

/// Deterministic multi-generation dynamic fracture world container managing
/// active intact bodies, concave remainders, and excavated shards in canonical
/// `body_id` order.
#[derive(Clone, Debug, Default)]
pub struct ImpactFractureWorld {
    bodies: BTreeMap<u64, ImpactFractureBody>,
    next_body_id: u64,
    history: Vec<ImpactFractureEventReceipt>,
}

impl ImpactFractureWorld {
    /// Create an empty fracture world starting child ID allocation at `first_child_id`.
    #[must_use]
    pub fn new(first_child_id: u64) -> Self {
        Self {
            bodies: BTreeMap::new(),
            next_body_id: first_child_id.max(1),
            history: Vec::new(),
        }
    }

    /// Insert a breakable body, advancing the monotonic child ID watermark past `body.body_id`.
    pub fn insert_body(&mut self, body: ImpactFractureBody) {
        if body.body_id >= self.next_body_id {
            self.next_body_id = body.body_id.saturating_add(1);
        }
        self.bodies.insert(body.body_id, body);
    }

    /// Active bodies keyed in canonical ascending `body_id` order.
    #[must_use]
    pub fn bodies(&self) -> &BTreeMap<u64, ImpactFractureBody> {
        &self.bodies
    }

    /// Recorded coupled impact-fracture receipts in chronological/canonical commit order.
    #[must_use]
    pub fn receipts(&self) -> &[ImpactFractureEventReceipt] {
        &self.history
    }

    /// Apply a step's world-frame contact impulses to all matching active bodies
    /// in canonical `body_id` order, atomically retiring fractured parents and
    /// spawning their momentum-projected children.
    ///
    /// # Errors
    /// Returns [`ImpactFractureError`] without mutating the world if any split
    /// fails or [`Cx`] is cancelled.
    pub fn apply_impacts_step(
        &mut self,
        world_contacts: &[WorldImpactContact],
        config: &ImpactSplitConfig,
        cx: &Cx<'_>,
    ) -> Result<Vec<ImpactFractureEventReceipt>, ImpactFractureError> {
        // Stage all splits first so any refusal or cancellation leaves `self` untouched!
        let active_ids: Vec<u64> = self.bodies.keys().copied().collect();
        let mut staged_removals: Vec<u64> = Vec::new();
        let mut staged_spawns: Vec<ImpactFractureBody> = Vec::new();
        let mut staged_receipts: Vec<ImpactFractureEventReceipt> = Vec::new();
        let mut cursor_id = self.next_body_id;

        for id in active_ids {
            if !world_contacts.iter().any(|c| c.target_body_id == id) {
                continue;
            }
            let parent = &self.bodies[&id];
            match execute_impact_fracture_event(parent, world_contacts, config, cursor_id, cx)? {
                ImpactFractureOutcome::Intact { .. } => {}
                ImpactFractureOutcome::Fractured {
                    spawns, receipt, ..
                } => {
                    cursor_id = cursor_id.saturating_add(spawns.len() as u64);
                    staged_removals.push(id);
                    for s in spawns {
                        staged_spawns.push(s.body);
                    }
                    staged_receipts.push(receipt);
                }
            }
        }

        // Atomic commit after every target succeeded.
        for id in staged_removals {
            self.bodies.remove(&id);
        }
        for body in staged_spawns {
            self.bodies.insert(body.body_id, body);
        }
        self.next_body_id = cursor_id;
        self.history.extend(staged_receipts.iter().cloned());
        Ok(staged_receipts)
    }
}

fn shift_tagged_mesh(mesh: &TaggedMesh, delta: [f64; 3]) -> TaggedMesh {
    let positions = mesh
        .positions
        .iter()
        .map(|p| Point3::new(p.x + delta[0], p.y + delta[1], p.z + delta[2]))
        .collect();
    TaggedMesh {
        positions,
        triangles: mesh.triangles.clone(),
        source_face: mesh.source_face.clone(),
    }
}

fn mat3_from_rows(rows: [[f64; 3]; 3]) -> Mat3 {
    Mat3 {
        m: [
            rows[0][0], rows[0][1], rows[0][2], rows[1][0], rows[1][1], rows[1][2], rows[2][0],
            rows[2][1], rows[2][2],
        ],
    }
}

fn to_mbd_vec3(v: [f64; 3]) -> Vec3 {
    Vec3::new(v[0], v[1], v[2])
}

fn vec3_norm(v: Vec3) -> f64 {
    fs_math::det::sqrt(v.norm_squared())
}
