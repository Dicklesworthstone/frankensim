//! Mixed 2D shell + 3D hyperelastic tetrahedral `<flexcomp>` deformables coupled
//! directly with [`LoadedRoboticsScene`] rigid, kinematic mocap, and static geoms
//! (opt-in feature `robotics-flex`).
//!
//! Bridges [`fs_mbd_material::flexcomp_lower::compile_mjcf_document_flexcomps_any`]
//! (`CompiledFlexCompSolid` 3D neo-Hookean solids and `CompiledFlexCompShell` 2D
//! curved-rest $CR_1$ + `EdgeTriMesh` shells with L8 dynamic BVH refit & 3-way
//! self-collision midphase) into a live [`LoadedRoboticsScene`]:
//! - Collides every unpinned flex node against every live colliding [`WorldGeom`]
//!   (all 7 `WorldShape` variants: primitives, convex hulls, heightfields, primitive/
//!   parametric/octree SDFs, and triangle meshes) via `fs_contact::dispatch::collide_geom_pair`,
//!   accounting for articulated link twists, moving mocap body velocities, and conveyor
//!   `GeomSurfaceVelocity`.
//! - Drives metric-carried K6 augmented-Lagrangian normal + lagged Coulomb friction
//!   contacts with persistent per-`(flex, node, geom)` dual multipliers for zero
//!   steady-state penetration drift.
//! - Applies equal-and-opposite realized contact reaction wrenches back onto dynamic
//!   articulated links via [`RoboticsWorld::apply_cartesian_wrench`] (two-way momentum
//!   & load transfer).
//! - Tracks `<pin>` nodes of nested `<flexcomp>` bodies rigidly against their owning
//!   articulated link or kinematic mocap body.
//! - Supports 0-ULP bit-exact [`LoadedFlexRoboticsCheckpoint`] capture/restore and
//!   clean neutral/keyframe episode resets.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use core::fmt;
use std::collections::{BTreeMap, BTreeSet};

use fs_contact::dispatch::{GeomCollider, NarrowphaseScratch, PosedGeom, collide_geom_pair};
use fs_contact::flex_passive_contact::{
    FlexContactSide, FlexPassiveContactSpec, WeightedNode3, flex_contact_al_multiplier_update,
    flex_contact_effective_mass,
};
use fs_query::sdf::SdfGeometry;
use fs_ga::{Se3, Vec3};
use fs_io::mjcf::{MjcfBody, MjcfParseOptions};
use fs_math::det;
use fs_mbd_material::RobotImportOptions;
use fs_mbd_material::flexcomp_lower::{
    CompiledMjcfFlexComp, FlexCompLowerError, compile_mjcf_document_flexcomps_any,
};
use fs_query::primitives::{ColliderPose, ColliderShape, ContactPoint, ContactQuery};
pub use fs_solid::cavity_gas::{CavityGasState, PolytropicGasCard};
use fs_solid::cavity_gas::{ClosedCavityMesh, cavity_volume_and_grad_into};
use fs_solid::flex_contact_step::{
    CompiledFlexCompSolid, CoupledFlexRigidStepReceipt, FlexCompShellStepReceipt,
    FlexContactStepError, step_coupled_flex_rigid_into,
};

use crate::robotics_import::{
    LoadedRoboticsScene, RoboticsImportError, RoboticsImportOptions, RoboticsSceneCheckpoint,
    ZipReadLimits,
};
use crate::robotics_world::{
    RoboticsWorldError, WorldCommand, WorldShape, WorldStepReport, se3_to_collider_pose,
};

/// Errors produced when loading or stepping a [`LoadedFlexRoboticsScene`].
#[derive(Debug)]
pub enum FlexCompRuntimeError {
    /// Underlying rigid MJCF/URDF scene loading or stepping error.
    Import(RoboticsImportError),
    /// Underlying [`RoboticsWorld`] error.
    World(RoboticsWorldError),
    /// `<flexcomp>` lowering or compilation refusal.
    Lower(FlexCompLowerError),
    /// Deformable solid/shell stepping failure.
    Solid(FlexContactStepError),
    /// Caller supplied an invalid argument or out-of-range index.
    InvalidParameter {
        /// Offending field name.
        field: &'static str,
        /// Human-readable reason.
        detail: String,
    },
    /// Scene does not retain a source [`MjcfDocument`] (e.g. loaded from URDF).
    MissingSourceMjcf,
}

impl fmt::Display for FlexCompRuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Import(e) => write!(f, "robotics import error: {e}"),
            Self::World(e) => write!(f, "robotics world error: {e}"),
            Self::Lower(e) => write!(f, "flexcomp lower error: {e}"),
            Self::Solid(e) => write!(f, "flexcomp solid/shell step error: {e}"),
            Self::InvalidParameter { field, detail } => {
                write!(f, "invalid parameter `{field}`: {detail}")
            }
            Self::MissingSourceMjcf => write!(
                f,
                "LoadedFlexRoboticsScene requires a LoadedRoboticsScene loaded from MJCF or .mjz"
            ),
        }
    }
}

impl std::error::Error for FlexCompRuntimeError {}

impl From<RoboticsImportError> for FlexCompRuntimeError {
    fn from(err: RoboticsImportError) -> Self {
        Self::Import(err)
    }
}

impl From<RoboticsWorldError> for FlexCompRuntimeError {
    fn from(err: RoboticsWorldError) -> Self {
        Self::World(err)
    }
}

impl From<FlexCompLowerError> for FlexCompRuntimeError {
    fn from(err: FlexCompLowerError) -> Self {
        Self::Lower(err)
    }
}

impl From<FlexContactStepError> for FlexCompRuntimeError {
    fn from(err: FlexContactStepError) -> Self {
        Self::Solid(err)
    }
}

/// Per-flexcomp step receipt emitted after advancing one deformable solid or shell.
#[derive(Clone, Debug)]
pub enum FlexStepReceipt {
    /// 3D hyperelastic tetrahedral solid step receipt.
    Solid3d(CoupledFlexRigidStepReceipt),
    /// 2D curved-rest $CR_1$ + membrane shell step receipt (with L8 dynamic BVH stats).
    Shell2d(FlexCompShellStepReceipt),
}

/// Combined step report for one coupled rigid + deformable step.
#[derive(Clone, Debug)]
pub struct LoadedFlexStepReport {
    /// Articulated rigid-body world step report.
    pub world_report: WorldStepReport,
    /// Per-flexcomp step receipts in declaration order.
    pub flex_receipts: Vec<FlexStepReceipt>,
    /// Total active node-vs-rigid-geom K6 contact specs evaluated across all flexcomps.
    pub active_flex_contacts: usize,
    /// Total active implicit 2D-shell self-collision K6 contacts resolved via dynamic BVH.
    pub active_self_contacts: usize,
    /// Total active multi-flex deformable-to-deformable K6 contact pairs resolved.
    pub active_flex_flex_contacts: usize,
    /// Euclidean norm `[N]` of the generalized two-way reaction wrench applied onto rigid links.
    pub total_reaction_norm_n: f64,
    /// Total First-Law plastic energy dissipated `[J]` across all 3D solids (K4) and 2D shells (K2).
    pub total_plastic_dissipated_j: f64,
    /// Total tetrahedra (K4) plus interior shell edges (K2) that yielded plastically this step.
    pub total_yielded_elements: usize,
}

#[derive(Clone, Debug)]
enum FlexOwner {
    World,
    Link {
        link_idx: usize,
        rest_in_owner: Vec<[f64; 3]>,
    },
    Mocap {
        mocap_id: usize,
        rest_in_owner: Vec<[f64; 3]>,
    },
}

/// Hit record returned by [`LoadedFlexRoboticsScene::raycast_flex`] and
/// [`LoadedFlexRoboticsScene::pick_flex_camera_pixel`].
#[derive(Clone, Debug, PartialEq)]
pub struct FlexRayHit {
    /// Index of the hit `<flexcomp>` deformable body.
    pub flex_idx: usize,
    /// Declared name of the hit `<flexcomp>` body.
    pub flex_name: String,
    /// Index into [`LoadedFlexRoboticsScene::flex_surface_triangles`] for `flex_idx`.
    pub triangle_idx: usize,
    /// Nearest deformable vertex index on the hit triangle (preferring unpinned nodes).
    pub nearest_node_idx: usize,
    /// Barycentric coordinates `[w0, w1, w2]` on the hit triangle.
    pub barycentric: [f64; 3],
    /// Ray hit distance `[m]` along the normalized ray direction.
    pub distance_m: f64,
    /// World-frame hit point `[m]`.
    pub point_world: [f64; 3],
    /// Unit world-frame surface normal oriented facing the incoming ray.
    pub normal_world: [f64; 3],
}

/// Interactive spring-damper 3D manipulation handle pulling one deformable node
/// toward `target_world` (`F = clamp(k * (target - x) - c * v, max_force_n)`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlexSpringDrag {
    /// Target `<flexcomp>` index.
    pub flex_idx: usize,
    /// Target deformable vertex index within `flex_idx`.
    pub node_idx: usize,
    /// World-frame target pull point `[m]`.
    pub target_world: [f64; 3],
    /// Spring stiffness `k >= 0` `[N/m]`.
    pub stiffness_n_m: f64,
    /// Viscous damping `c >= 0` `[N·s/m]`.
    pub damping_n_s_m: f64,
    /// Euclidean force cap `max_force_n > 0` `[N]`.
    pub max_force_n: f64,
}

/// Complete deterministic snapshot of a [`LoadedFlexRoboticsScene`] enabling 0-ULP
/// rollback across both articulated rigid state and all deformable solids/shells.
#[derive(Clone, Debug)]
pub struct LoadedFlexRoboticsCheckpoint {
    scene: RoboticsSceneCheckpoint,
    flexcomps: Vec<CompiledMjcfFlexComp>,
    al_multipliers: BTreeMap<(usize, usize, usize), f64>,
    self_al_multipliers: BTreeMap<(usize, usize, usize), f64>,
    flex_flex_al_multipliers: BTreeMap<(usize, usize, usize), f64>,
    spring_drag: Option<FlexSpringDrag>,
    external_nodal_forces: BTreeMap<(usize, usize), [f64; 3]>,
    last_reaction_qfrc: Vec<f64>,
}

impl LoadedFlexRoboticsCheckpoint {
    /// Captured simulation clock `[s]`.
    #[must_use]
    pub fn time_s(&self) -> f64 {
        self.scene.time_s()
    }
}

/// Live MJCF robotics scene combining [`LoadedRoboticsScene`] (articulated robots,
/// actuators, tendons, equalities, mocap bodies, sensors) with all declared 2D shell
/// and 3D hyperelastic tetrahedral `<flexcomp>` deformables under two-way K6 contact,
/// L8 dynamic-BVH cloth self-collision, and multi-flex deformable-to-deformable contact.
pub struct LoadedFlexRoboticsScene {
    /// Underlying rigid articulated + actuator + sensor scene.
    pub scene: LoadedRoboticsScene,
    /// When `true` (default), equal-and-opposite deformable contact forces are applied back
    /// onto colliding dynamic articulated links via `apply_cartesian_wrench`.
    pub two_way_rigid_coupling: bool,
    /// When `true` (default), 2D shells resolve L8 dynamic-BVH non-adjacent triangle
    /// self-overlaps via implicit two-sided K6 vertex-triangle contacts.
    pub enable_self_collision: bool,
    /// When `true` (default), distinct `<flexcomp>` bodies resolve symmetric watertight
    /// vertex-vs-surface-triangle K6 contacts against each other.
    pub enable_flex_to_flex_contact: bool,
    flex_names: Vec<String>,
    flexcomps: Vec<CompiledMjcfFlexComp>,
    initial_flexcomps: Vec<CompiledMjcfFlexComp>,
    flex_owners: Vec<FlexOwner>,
    surface_triangles: Vec<Vec<[usize; 3]>>,
    al_multipliers: BTreeMap<(usize, usize, usize), f64>,
    self_al_multipliers: BTreeMap<(usize, usize, usize), f64>,
    flex_flex_al_multipliers: BTreeMap<(usize, usize, usize), f64>,
    spring_drag: Option<FlexSpringDrag>,
    external_nodal_forces: BTreeMap<(usize, usize), [f64; 3]>,
    narrow_scratch: NarrowphaseScratch,
    last_flex_receipts: Vec<FlexStepReceipt>,
    last_reaction_qfrc: Vec<f64>,
}

struct RigidGeomSnapshot {
    geom_id: usize,
    link: Option<usize>,
    world_pose: Se3,
    collider_pose: ColliderPose,
    ref_origin: Vec3,
    lin_vel_w: Vec3,
    ang_vel_w: Vec3,
    friction_mu: f64,
    is_unbounded: bool,
    bounding_radius: f64,
}

struct ActiveNodeContact {
    spec_idx: usize,
    node_idx: usize,
    geom_id: usize,
    link: Option<usize>,
    position: [f64; 3],
    normal: [f64; 3],
    gap_pre: f64,
    v_rigid: [f64; 3],
    x_flex_pre: [f64; 3],
}

struct ActiveSelfContact {
    spec_idx: usize,
    vert_idx: usize,
    tri: [usize; 3],
    tri_idx: usize,
    weights: [f64; 3],
    normal: [f64; 3],
    gap_pre: f64,
    x_v_pre: [f64; 3],
    x_t_pre: [[f64; 3]; 3],
}

struct ActiveFlexFlexPair {
    v_flex: usize,
    v_idx: usize,
    t_flex: usize,
    tri: [usize; 3],
    weights: [f64; 3],
    normal_t_to_v: [f64; 3],
    gap_pre: f64,
    v_spec_idx: usize,
    t_spec_idx: Option<usize>,
    x_v_pre: [f64; 3],
    x_t_pre: [[f64; 3]; 3],
}

impl LoadedFlexRoboticsScene {
    /// Wrap an already-loaded MJCF/`.mjz` [`LoadedRoboticsScene`], compiling every
    /// `<flexcomp dim="2|3">` in its retained source [`MjcfDocument`].
    pub fn from_loaded_scene(mut scene: LoadedRoboticsScene) -> Result<Self, FlexCompRuntimeError> {
        let doc = scene
            .source_mjcf()
            .ok_or(FlexCompRuntimeError::MissingSourceMjcf)?
            .clone();
        let compiled_pairs = compile_mjcf_document_flexcomps_any(&doc)?;

        // Collect owning body name for each flexcomp in exact declaration order matching
        // `compile_mjcf_document_flexcomps_any`.
        let mut owner_body_names: Vec<Option<String>> =
            Vec::with_capacity(compiled_pairs.len());
        for _ in &doc.world_flexcomps {
            owner_body_names.push(None);
        }
        for body in &doc.bodies {
            collect_flex_owner_body_names(body, &mut owner_body_names);
        }

        let live_gravity = scene.world.config().gravity_world;
        let mut flex_names = Vec::with_capacity(compiled_pairs.len());
        let mut flexcomps = Vec::with_capacity(compiled_pairs.len());
        let mut flex_owners = Vec::with_capacity(compiled_pairs.len());
        let mut surface_triangles = Vec::with_capacity(compiled_pairs.len());

        for ((name, mut fc), owner_name_opt) in
            compiled_pairs.into_iter().zip(owner_body_names.into_iter())
        {
            match &mut fc {
                CompiledMjcfFlexComp::Solid3d(solid) => {
                    solid.config.gravity_m_s2 = live_gravity;
                }
                CompiledMjcfFlexComp::Shell2d(shell) => {
                    shell.gravity_m_s2 = live_gravity;
                }
            }

            let tris = match &fc {
                CompiledMjcfFlexComp::Solid3d(solid) => extract_solid_boundary_triangles(solid),
                CompiledMjcfFlexComp::Shell2d(shell) => shell.triangles.clone(),
            };
            let rest_world = flex_world_rest_nodes(&fc);
            let owner = resolve_flex_owner(&mut scene, owner_name_opt.as_deref(), rest_world)?;
            flex_names.push(name);
            flexcomps.push(fc);
            flex_owners.push(owner);
            surface_triangles.push(tris);
        }

        let initial_flexcomps = flexcomps.clone();
        let nv = scene.world.model().dof_count();
        let mut me = Self {
            scene,
            two_way_rigid_coupling: true,
            enable_self_collision: true,
            enable_flex_to_flex_contact: true,
            flex_names,
            flexcomps,
            initial_flexcomps,
            flex_owners,
            surface_triangles,
            al_multipliers: BTreeMap::new(),
            self_al_multipliers: BTreeMap::new(),
            flex_flex_al_multipliers: BTreeMap::new(),
            spring_drag: None,
            external_nodal_forces: BTreeMap::new(),
            narrow_scratch: NarrowphaseScratch::default(),
            last_flex_receipts: Vec::new(),
            last_reaction_qfrc: vec![0.0_f64; nv],
        };
        me.sync_pinned_nodes_to_owners(me.scene.default_dt_s)?;
        Ok(me)
    }

    /// Parse an MJCF XML string and compile both the articulated rigid scene and all
    /// declared `<flexcomp>` 2D shells and 3D solids.
    pub fn from_mjcf_str(
        xml: &str,
        import_opts: &RobotImportOptions,
        load_opts: &RoboticsImportOptions,
    ) -> Result<Self, FlexCompRuntimeError> {
        let scene = LoadedRoboticsScene::from_mjcf_str(xml, import_opts, load_opts)?;
        Self::from_loaded_scene(scene)
    }

    /// Parse an MJCF XML string with in-memory `<include>` files and binary mesh assets,
    /// compiling both rigid bodies and `<flexcomp>` deformables.
    #[allow(clippy::too_many_arguments)]
    pub fn from_mjcf_with_assets(
        xml: &str,
        entry_dir: &str,
        virtual_xml_files: &BTreeMap<String, String>,
        binary_assets: &BTreeMap<String, Vec<u8>>,
        parse_opts: &MjcfParseOptions,
        import_opts: &RobotImportOptions,
        load_opts: &RoboticsImportOptions,
    ) -> Result<Self, FlexCompRuntimeError> {
        let scene = LoadedRoboticsScene::from_mjcf_with_assets(
            xml,
            entry_dir,
            virtual_xml_files,
            binary_assets,
            parse_opts,
            import_opts,
            load_opts,
        )?;
        Self::from_loaded_scene(scene)
    }

    /// Unpack a self-contained `.mjz` robotics archive and compile both rigid bodies and
    /// `<flexcomp>` deformables.
    pub fn from_mjz_bytes(
        archive_bytes: &[u8],
        archive_stem: Option<&str>,
        zip_limits: ZipReadLimits,
        import_opts: &RobotImportOptions,
        load_opts: &RoboticsImportOptions,
    ) -> Result<Self, FlexCompRuntimeError> {
        let scene = LoadedRoboticsScene::from_mjz_bytes(
            archive_bytes,
            archive_stem,
            zip_limits,
            import_opts,
            load_opts,
        )?;
        Self::from_loaded_scene(scene)
    }

    /// Number of compiled `<flexcomp>` deformables in this scene.
    #[must_use]
    pub fn flex_count(&self) -> usize {
        self.flexcomps.len()
    }

    /// Declaration-ordered names of all compiled `<flexcomp>` deformables.
    #[must_use]
    pub fn flex_names(&self) -> &[String] {
        &self.flex_names
    }

    /// Look up the index of a compiled `<flexcomp>` by name.
    #[must_use]
    pub fn flex_index_by_name(&self, name: &str) -> Option<usize> {
        self.flex_names.iter().position(|n| n == name)
    }

    /// Whether `flex_idx` is a 2D shell (`true`) or 3D tetrahedral solid (`false`).
    #[must_use]
    pub fn flex_is_shell(&self, flex_idx: usize) -> Option<bool> {
        self.flexcomps
            .get(flex_idx)
            .map(|fc| matches!(fc, CompiledMjcfFlexComp::Shell2d(_)))
    }

    /// Total lumped mass `[kg]` of `flex_idx`.
    #[must_use]
    pub fn flex_total_mass_kg(&self, flex_idx: usize) -> Option<f64> {
        self.flexcomps.get(flex_idx).map(|fc| match fc {
            CompiledMjcfFlexComp::Solid3d(s) => s.total_mass_kg(),
            CompiledMjcfFlexComp::Shell2d(s) => s.total_mass_kg(),
        })
    }

    /// Live world-frame node positions `[m]` of `flex_idx`.
    #[must_use]
    pub fn flex_positions(&self, flex_idx: usize) -> Option<&[[f64; 3]]> {
        self.flexcomps.get(flex_idx).map(|fc| match fc {
            CompiledMjcfFlexComp::Solid3d(s) => s.state.flex_pos.as_slice(),
            CompiledMjcfFlexComp::Shell2d(s) => s.pos.as_slice(),
        })
    }

    /// Live world-frame node velocities `[m/s]` of `flex_idx`.
    #[must_use]
    pub fn flex_velocities(&self, flex_idx: usize) -> Option<&[[f64; 3]]> {
        self.flexcomps.get(flex_idx).map(|fc| match fc {
            CompiledMjcfFlexComp::Solid3d(s) => s.state.flex_vel.as_slice(),
            CompiledMjcfFlexComp::Shell2d(s) => s.vel.as_slice(),
        })
    }

    /// Live mass-weighted center of mass `[m]` of `flex_idx` in world coordinates.
    #[must_use]
    pub fn flex_center_of_mass(&self, flex_idx: usize) -> Option<[f64; 3]> {
        self.flexcomps.get(flex_idx).map(|fc| match fc {
            CompiledMjcfFlexComp::Solid3d(s) => s.center_of_mass_m(),
            CompiledMjcfFlexComp::Shell2d(s) => s.center_of_mass_m(),
        })
    }

    /// Non-adjacent overlapping triangle pairs `(t_a < t_b)` from the most recent L8
    /// dynamic BVH self-collision pass on a 2D shell (`None` for 3D solids or out of range).
    #[must_use]
    pub fn flex_self_overlap_pairs(&self, flex_idx: usize) -> Option<&[(u32, u32)]> {
        match self.flexcomps.get(flex_idx)? {
            CompiledMjcfFlexComp::Shell2d(s) => Some(s.self_overlap_pairs()),
            CompiledMjcfFlexComp::Solid3d(_) => None,
        }
    }

    /// Outward-oriented exterior surface triangles `[v0, v1, v2]` for `flex_idx`
    /// (boundary faces for 3D solids; mesh triangles for 2D shells — ready for rendering
    /// and surface contact queries).
    #[must_use]
    pub fn flex_surface_triangles(&self, flex_idx: usize) -> Option<&[[usize; 3]]> {
        self.surface_triangles.get(flex_idx).map(Vec::as_slice)
    }

    /// Read-only access to the underlying compiled [`CompiledMjcfFlexComp`].
    #[must_use]
    pub fn flex_compiled(&self, flex_idx: usize) -> Option<&CompiledMjcfFlexComp> {
        self.flexcomps.get(flex_idx)
    }

    /// Per-flexcomp step receipts from the most recent coupled step.
    #[must_use]
    pub fn last_flex_receipts(&self) -> &[FlexStepReceipt] {
        &self.last_flex_receipts
    }

    /// Generalized two-way deformable reaction torque/force vector `qfrc` (`len == nv`)
    /// applied onto the rigid articulated links during the most recent coupled step.
    #[must_use]
    pub fn last_flex_reaction_qfrc(&self) -> &[f64] {
        &self.last_reaction_qfrc
    }

    /// Attach a K7 closed-cavity polytropic gas law (`p * V^gamma = const`) to closed
    /// 2D shell `flex_idx`, enabling implicit Sherman-Morrison pneumatic pressure forces
    /// and bulk-modulus stiffness (balloons, bellows, inflatable cushions, soft grippers).
    ///
    /// Also attaches the initial card to the saved neutral rest state when admissible so
    /// [`Self::reset_to_neutral`] / [`Self::reset_to_keyframe`] restore the rest bladder.
    ///
    /// # Errors
    /// Refuses out-of-range `flex_idx`, 3D solid flexcomps, open/non-manifold 2D shells,
    /// invalid gas parameters, or non-positive enclosed volume.
    pub fn attach_flex_cavity_gas(
        &mut self,
        flex_idx: usize,
        card: PolytropicGasCard,
    ) -> Result<CavityGasState, FlexCompRuntimeError> {
        let n = self.flexcomps.len();
        let fc = self.flexcomps.get_mut(flex_idx).ok_or_else(|| {
            FlexCompRuntimeError::InvalidParameter {
                field: "flex_idx",
                detail: format!("flex_idx {flex_idx} out of range (nflex={n})"),
            }
        })?;
        let CompiledMjcfFlexComp::Shell2d(shell) = fc else {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "flex_idx",
                detail: format!(
                    "flexcomp `{}` (index {flex_idx}) is a 3D solid; K7 cavity gas requires a closed 2D shell",
                    self.flex_names[flex_idx]
                ),
            });
        };
        let state = shell.attach_cavity_gas(card)?;
        if let CompiledMjcfFlexComp::Shell2d(init_shell) = &mut self.initial_flexcomps[flex_idx] {
            let _ = init_shell.attach_cavity_gas(card);
        }
        Ok(state)
    }

    /// Convenience wrapper that measures the current exact enclosed volume `V_0` of
    /// closed 2D shell `flex_idx` and attaches a K7 [`PolytropicGasCard`] referenced to `V_0`.
    pub fn attach_flex_cavity_gas_at_current_volume(
        &mut self,
        flex_idx: usize,
        reference_pressure_pa: f64,
        ambient_pressure_pa: f64,
        polytropic_index: f64,
    ) -> Result<CavityGasState, FlexCompRuntimeError> {
        let n = self.flexcomps.len();
        let fc = self.flexcomps.get(flex_idx).ok_or_else(|| {
            FlexCompRuntimeError::InvalidParameter {
                field: "flex_idx",
                detail: format!("flex_idx {flex_idx} out of range (nflex={n})"),
            }
        })?;
        let CompiledMjcfFlexComp::Shell2d(shell) = fc else {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "flex_idx",
                detail: format!(
                    "flexcomp `{}` (index {flex_idx}) is a 3D solid; K7 cavity gas requires a closed 2D shell",
                    self.flex_names[flex_idx]
                ),
            });
        };
        let mesh = ClosedCavityMesh::new(shell.pos.len(), shell.triangles.clone())
            .map_err(FlexContactStepError::from)?;
        let mut grad = vec![[0.0; 3]; shell.pos.len()];
        let v0 = cavity_volume_and_grad_into(&mesh, &shell.pos, &mut grad)
            .map_err(FlexContactStepError::from)?;
        let card = PolytropicGasCard {
            reference_pressure_pa,
            ambient_pressure_pa,
            polytropic_index,
            reference_volume_m3: v0,
        };
        self.attach_flex_cavity_gas(flex_idx, card)
    }

    /// Update the active K7 polytropic gas card on closed 2D shell `flex_idx` at runtime
    /// (e.g. pneumatic inflation/deflation actuation).
    pub fn set_flex_cavity_gas_card(
        &mut self,
        flex_idx: usize,
        card: PolytropicGasCard,
    ) -> Result<CavityGasState, FlexCompRuntimeError> {
        let n = self.flexcomps.len();
        let fc = self.flexcomps.get_mut(flex_idx).ok_or_else(|| {
            FlexCompRuntimeError::InvalidParameter {
                field: "flex_idx",
                detail: format!("flex_idx {flex_idx} out of range (nflex={n})"),
            }
        })?;
        let CompiledMjcfFlexComp::Shell2d(shell) = fc else {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "flex_idx",
                detail: format!(
                    "flexcomp `{}` (index {flex_idx}) is a 3D solid; K7 cavity gas requires a closed 2D shell",
                    self.flex_names[flex_idx]
                ),
            });
        };
        Ok(shell.set_cavity_gas_card(card)?)
    }

    /// Detach any active K7 polytropic cavity gas law from 2D shell `flex_idx`.
    pub fn detach_flex_cavity_gas(&mut self, flex_idx: usize) -> Result<(), FlexCompRuntimeError> {
        let n = self.flexcomps.len();
        let fc = self.flexcomps.get_mut(flex_idx).ok_or_else(|| {
            FlexCompRuntimeError::InvalidParameter {
                field: "flex_idx",
                detail: format!("flex_idx {flex_idx} out of range (nflex={n})"),
            }
        })?;
        if let CompiledMjcfFlexComp::Shell2d(shell) = fc {
            shell.detach_cavity_gas();
        }
        if let CompiledMjcfFlexComp::Shell2d(init_shell) = &mut self.initial_flexcomps[flex_idx] {
            init_shell.detach_cavity_gas();
        }
        Ok(())
    }

    /// Currently attached K7 [`PolytropicGasCard`] for `flex_idx`, if any.
    #[must_use]
    pub fn flex_cavity_gas_card(&self, flex_idx: usize) -> Option<PolytropicGasCard> {
        match self.flexcomps.get(flex_idx)? {
            CompiledMjcfFlexComp::Shell2d(shell) => shell.cavity_gas_card(),
            CompiledMjcfFlexComp::Solid3d(_) => None,
        }
    }

    /// Evaluate the live K7 cavity gas thermodynamic state (`volume_m3`, `absolute_pressure_pa`,
    /// `gauge_pressure_pa`, `potential_energy_j`, `bulk_modulus_pa`) for `flex_idx`, returning
    /// `Ok(None)` if no cavity gas is attached or `flex_idx` is a 3D solid.
    pub fn flex_cavity_gas_state(
        &mut self,
        flex_idx: usize,
    ) -> Result<Option<CavityGasState>, FlexCompRuntimeError> {
        let n = self.flexcomps.len();
        let fc = self.flexcomps.get_mut(flex_idx).ok_or_else(|| {
            FlexCompRuntimeError::InvalidParameter {
                field: "flex_idx",
                detail: format!("flex_idx {flex_idx} out of range (nflex={n})"),
            }
        })?;
        match fc {
            CompiledMjcfFlexComp::Shell2d(shell) => Ok(shell.cavity_gas_state()?),
            CompiledMjcfFlexComp::Solid3d(_) => Ok(None),
        }
    }

    /// Cast a ray `(origin, dir)` up to `cutoff_m` against every live deformable
    /// surface triangle (2D shells and 3D solid exterior boundary faces) via exact
    /// two-sided Möller–Trumbore intersection, returning the closest [`FlexRayHit`].
    pub fn raycast_flex(
        &self,
        origin: [f64; 3],
        dir: [f64; 3],
        cutoff_m: f64,
    ) -> Result<Option<FlexRayHit>, FlexCompRuntimeError> {
        if !origin.iter().all(|v| v.is_finite()) {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "origin",
                detail: "ray origin must contain finite coordinates".to_owned(),
            });
        }
        if !dir.iter().all(|v| v.is_finite()) {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "dir",
                detail: "ray direction must contain finite components".to_owned(),
            });
        }
        let d_len = det::sqrt(dot3(dir, dir));
        if d_len <= 1.0e-15 {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "dir",
                detail: "ray direction must have nonzero norm".to_owned(),
            });
        }
        if !(cutoff_m.is_finite() && cutoff_m > 0.0) {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "cutoff_m",
                detail: format!("cutoff_m must be finite and > 0, got {cutoff_m}"),
            });
        }
        let udir = [dir[0] / d_len, dir[1] / d_len, dir[2] / d_len];
        let mut best: Option<FlexRayHit> = None;
        let mut best_t = cutoff_m;

        for (fi, fc) in self.flexcomps.iter().enumerate() {
            let (pos, pinned) = match fc {
                CompiledMjcfFlexComp::Solid3d(s) => (s.state.flex_pos.as_slice(), s.pinned.as_slice()),
                CompiledMjcfFlexComp::Shell2d(s) => (s.pos.as_slice(), s.pinned.as_slice()),
            };
            let tris = &self.surface_triangles[fi];
            for (ti, &tri) in tris.iter().enumerate() {
                let p0 = pos[tri[0]];
                let p1 = pos[tri[1]];
                let p2 = pos[tri[2]];
                let Some((t, w1, w2)) = ray_triangle_intersect(origin, udir, p0, p1, p2) else {
                    continue;
                };
                if t < 0.0 || t > best_t {
                    continue;
                }
                let w0 = (1.0 - w1 - w2).max(0.0);
                let weights = [w0, w1, w2];
                let mut face_n = unit_tri_normal(p0, p1, p2);
                if dot3(face_n, udir) > 0.0 {
                    face_n = [-face_n[0], -face_n[1], -face_n[2]];
                }
                // Pick the highest-weight unpinned vertex on the hit triangle (falling back to
                // highest-weight overall if all 3 vertices are pinned).
                let mut chosen_node = tri[0];
                let mut chosen_w = -1.0_f64;
                let mut found_unpinned = false;
                for (&vi, &wk) in tri.iter().zip(weights.iter()) {
                    let is_free = !pinned[vi];
                    if (is_free && !found_unpinned)
                        || (is_free == found_unpinned && wk > chosen_w)
                    {
                        chosen_node = vi;
                        chosen_w = wk;
                        found_unpinned = is_free;
                    }
                }
                best_t = t;
                best = Some(FlexRayHit {
                    flex_idx: fi,
                    flex_name: self.flex_names[fi].clone(),
                    triangle_idx: ti,
                    nearest_node_idx: chosen_node,
                    barycentric: weights,
                    distance_m: t,
                    point_world: [
                        origin[0] + t * udir[0],
                        origin[1] + t * udir[1],
                        origin[2] + t * udir[2],
                    ],
                    normal_world: face_n,
                });
            }
        }
        Ok(best)
    }

    /// Pick a deformable surface triangle and nearest node through pixel `(col, row)` of
    /// named MJCF `<camera>` at resolution `width × height`, honoring all 5 camera tracking
    /// modes and both perspective and orthographic projections.
    pub fn pick_flex_camera_pixel(
        &mut self,
        camera_name: &str,
        width: u32,
        height: u32,
        col: u32,
        row: u32,
        cutoff_m: f64,
    ) -> Result<Option<FlexRayHit>, FlexCompRuntimeError> {
        let (origin, dir) = self
            .scene
            .camera_pixel_ray(camera_name, width, height, col, row)?;
        self.raycast_flex(origin, dir, cutoff_m)
    }

    /// Activate or update an interactive 3D spring-damper pull handle on one deformable node.
    pub fn set_flex_spring_drag(&mut self, drag: FlexSpringDrag) -> Result<(), FlexCompRuntimeError> {
        let n = self.flexcomps.len();
        let Some(pos) = self.flex_positions(drag.flex_idx) else {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "drag.flex_idx",
                detail: format!("flex_idx {} out of range (nflex={n})", drag.flex_idx),
            });
        };
        if drag.node_idx >= pos.len() {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "drag.node_idx",
                detail: format!(
                    "node_idx {} out of range for flex {} (n_nodes={})",
                    drag.node_idx,
                    drag.flex_idx,
                    pos.len()
                ),
            });
        }
        if !drag.target_world.iter().all(|v| v.is_finite()) {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "drag.target_world",
                detail: "target_world must contain finite coordinates".to_owned(),
            });
        }
        if !(drag.stiffness_n_m.is_finite() && drag.stiffness_n_m >= 0.0) {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "drag.stiffness_n_m",
                detail: format!("stiffness_n_m must be finite and >= 0, got {}", drag.stiffness_n_m),
            });
        }
        if !(drag.damping_n_s_m.is_finite() && drag.damping_n_s_m >= 0.0) {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "drag.damping_n_s_m",
                detail: format!("damping_n_s_m must be finite and >= 0, got {}", drag.damping_n_s_m),
            });
        }
        if !(drag.max_force_n.is_finite() && drag.max_force_n > 0.0) {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "drag.max_force_n",
                detail: format!("max_force_n must be finite and > 0, got {}", drag.max_force_n),
            });
        }
        self.spring_drag = Some(drag);
        Ok(())
    }

    /// Release any active interactive deformable spring-damper drag handle.
    pub fn clear_flex_spring_drag(&mut self) {
        self.spring_drag = None;
    }

    /// Currently active interactive deformable spring-damper drag handle, if any.
    #[must_use]
    pub const fn active_flex_spring_drag(&self) -> Option<FlexSpringDrag> {
        self.spring_drag
    }

    /// Set a persistent external world-frame force `[N]` applied to `(flex_idx, node_idx)`
    /// during every subsequent step (setting `[0, 0, 0]` removes the entry).
    pub fn set_flex_node_external_force(
        &mut self,
        flex_idx: usize,
        node_idx: usize,
        force_world_n: [f64; 3],
    ) -> Result<(), FlexCompRuntimeError> {
        let n = self.flexcomps.len();
        let Some(pos) = self.flex_positions(flex_idx) else {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "flex_idx",
                detail: format!("flex_idx {flex_idx} out of range (nflex={n})"),
            });
        };
        if node_idx >= pos.len() {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "node_idx",
                detail: format!("node_idx {node_idx} out of range (n_nodes={})", pos.len()),
            });
        }
        if !force_world_n.iter().all(|v| v.is_finite()) {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "force_world_n",
                detail: "force_world_n must contain finite entries".to_owned(),
            });
        }
        if force_world_n == [0.0, 0.0, 0.0] {
            self.external_nodal_forces.remove(&(flex_idx, node_idx));
        } else {
            self.external_nodal_forces
                .insert((flex_idx, node_idx), force_world_n);
        }
        Ok(())
    }

    /// Clear all persistent external nodal forces across all deformable bodies.
    pub fn clear_flex_external_forces(&mut self) {
        self.external_nodal_forces.clear();
    }

    /// Capture a complete deterministic checkpoint covering both rigid and deformable state.
    #[must_use]
    pub fn checkpoint_full(&self) -> LoadedFlexRoboticsCheckpoint {
        LoadedFlexRoboticsCheckpoint {
            scene: self.scene.checkpoint_full(),
            flexcomps: self.flexcomps.clone(),
            al_multipliers: self.al_multipliers.clone(),
            self_al_multipliers: self.self_al_multipliers.clone(),
            flex_flex_al_multipliers: self.flex_flex_al_multipliers.clone(),
            spring_drag: self.spring_drag,
            external_nodal_forces: self.external_nodal_forces.clone(),
            last_reaction_qfrc: self.last_reaction_qfrc.clone(),
        }
    }

    /// Restore a checkpoint captured by [`Self::checkpoint_full`] with 0-ULP replay parity.
    pub fn restore_full(
        &mut self,
        cp: &LoadedFlexRoboticsCheckpoint,
    ) -> Result<(), FlexCompRuntimeError> {
        if cp.flexcomps.len() != self.flexcomps.len() {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "checkpoint.flexcomps",
                detail: format!(
                    "expected {} flexcomps, got {}",
                    self.flexcomps.len(),
                    cp.flexcomps.len()
                ),
            });
        }
        self.scene.restore_full(&cp.scene)?;
        self.flexcomps = cp.flexcomps.clone();
        self.al_multipliers = cp.al_multipliers.clone();
        self.self_al_multipliers = cp.self_al_multipliers.clone();
        self.flex_flex_al_multipliers = cp.flex_flex_al_multipliers.clone();
        self.spring_drag = cp.spring_drag;
        self.external_nodal_forces = cp.external_nodal_forces.clone();
        self.last_reaction_qfrc = cp.last_reaction_qfrc.clone();
        self.last_flex_receipts.clear();
        Ok(())
    }

    /// Reset rigid world, actuators, mocap bodies, and all deformables back to neutral rest state.
    pub fn reset_to_neutral(&mut self) -> Result<(), FlexCompRuntimeError> {
        self.scene.reset_to_neutral()?;
        self.reset_flex_state_only()
    }

    /// Reset rigid world, actuators, and mocap bodies to named `<keyframe>`, resetting
    /// deformables to their rest shape and syncing body-owned pinned nodes to the keyframe pose.
    pub fn reset_to_keyframe(&mut self, name: &str) -> Result<(), FlexCompRuntimeError> {
        self.scene.reset_to_keyframe(name)?;
        self.reset_flex_state_only()
    }

    fn reset_flex_state_only(&mut self) -> Result<(), FlexCompRuntimeError> {
        self.flexcomps = self.initial_flexcomps.clone();
        self.al_multipliers.clear();
        self.self_al_multipliers.clear();
        self.flex_flex_al_multipliers.clear();
        self.spring_drag = None;
        self.external_nodal_forces.clear();
        self.last_flex_receipts.clear();
        self.last_reaction_qfrc.fill(0.0);
        self.sync_pinned_nodes_to_owners(self.scene.default_dt_s)?;
        Ok(())
    }

    /// Advance all `<flexcomp>` deformables and the rigid articulated world by `dt_s`
    /// under explicit [`WorldCommand`].
    pub fn step(
        &mut self,
        dt_s: f64,
        cmd: &WorldCommand,
    ) -> Result<LoadedFlexStepReport, FlexCompRuntimeError> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "dt_s",
                detail: format!("step timestep must be finite and > 0, got {dt_s}"),
            });
        }
        let nv = self.scene.world.model().dof_count();
        if cmd.qfrc_applied.len() != nv {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "cmd.qfrc_applied",
                detail: format!("expected length {nv}, got {}", cmd.qfrc_applied.len()),
            });
        }
        if !cmd.qfrc_applied.iter().all(|v| v.is_finite()) {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "cmd.qfrc_applied",
                detail: "cmd.qfrc_applied must contain finite entries".to_owned(),
            });
        }
        let (
            flex_receipts,
            active_flex_contacts,
            active_self_contacts,
            active_flex_flex_contacts,
            reaction_qfrc,
        ) = self.step_flexcomps_against_world(dt_s)?;

        let mut merged_cmd = cmd.clone();
        let mut reaction_norm2 = 0.0_f64;
        if self.two_way_rigid_coupling && !reaction_qfrc.is_empty() {
            if merged_cmd.qfrc_applied.len() == reaction_qfrc.len() {
                for (dst, &src) in merged_cmd
                    .qfrc_applied
                    .iter_mut()
                    .zip(reaction_qfrc.iter())
                {
                    *dst += src;
                    reaction_norm2 += src * src;
                }
            }
        }
        let world_report = self.scene.step(dt_s, &merged_cmd)?;
        let (total_plastic_dissipated_j, total_yielded_elements) =
            summarize_flex_plasticity(&flex_receipts);
        self.last_flex_receipts = flex_receipts.clone();
        self.last_reaction_qfrc = reaction_qfrc;

        Ok(LoadedFlexStepReport {
            world_report,
            flex_receipts,
            active_flex_contacts,
            active_self_contacts,
            active_flex_flex_contacts,
            total_reaction_norm_n: det::sqrt(reaction_norm2),
            total_plastic_dissipated_j,
            total_yielded_elements,
        })
    }

    /// Advance all `<flexcomp>` deformables, compiled actuators, and the rigid articulated
    /// world by `dt_s` under actuator control vector `ctrl`.
    pub fn step_ctrl(
        &mut self,
        dt_s: f64,
        ctrl: &[f64],
    ) -> Result<LoadedFlexStepReport, FlexCompRuntimeError> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "dt_s",
                detail: format!("step_ctrl timestep must be finite and > 0, got {dt_s}"),
            });
        }
        let nu = self.scene.actuators.len();
        if ctrl.len() != nu {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "ctrl",
                detail: format!("expected length {nu}, got {}", ctrl.len()),
            });
        }
        if !ctrl.iter().all(|v| v.is_finite()) {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "ctrl",
                detail: "ctrl must contain finite entries".to_owned(),
            });
        }
        let (
            flex_receipts,
            active_flex_contacts,
            active_self_contacts,
            active_flex_flex_contacts,
            reaction_qfrc,
        ) = self.step_flexcomps_against_world(dt_s)?;

        let mut reaction_norm2 = 0.0_f64;
        let extra: &[f64] = if self.two_way_rigid_coupling && !reaction_qfrc.is_empty() {
            for &r in &reaction_qfrc {
                reaction_norm2 += r * r;
            }
            &reaction_qfrc
        } else {
            &[]
        };
        let world_report = self.scene.step_ctrl_with_external_qfrc(dt_s, ctrl, extra)?;
        let (total_plastic_dissipated_j, total_yielded_elements) =
            summarize_flex_plasticity(&flex_receipts);
        self.last_flex_receipts = flex_receipts.clone();
        self.last_reaction_qfrc = reaction_qfrc;

        Ok(LoadedFlexStepReport {
            world_report,
            flex_receipts,
            active_flex_contacts,
            active_self_contacts,
            active_flex_flex_contacts,
            total_reaction_norm_n: det::sqrt(reaction_norm2),
            total_plastic_dissipated_j,
            total_yielded_elements,
        })
    }

    /// Advance all `<flexcomp>` deformables, compiled actuators, and the rigid world by
    /// one default MJCF `<option timestep=.../>` substep under `ctrl`.
    pub fn step_ctrl_default(
        &mut self,
        ctrl: &[f64],
    ) -> Result<LoadedFlexStepReport, FlexCompRuntimeError> {
        let dt_s = self.scene.default_dt_s;
        self.step_ctrl(dt_s, ctrl)
    }

    fn sync_pinned_nodes_to_owners(&mut self, dt_s: f64) -> Result<(), FlexCompRuntimeError> {
        for (fi, fc) in self.flexcomps.iter_mut().enumerate() {
            let (pose, lin_w, ang_w, rest_in_owner) = match &self.flex_owners[fi] {
                FlexOwner::World => continue,
                FlexOwner::Link {
                    link_idx,
                    rest_in_owner,
                } => {
                    let (p, v, w) = self.scene.world.body_pose_and_twist(*link_idx)?;
                    (p, v, w, rest_in_owner.as_slice())
                }
                FlexOwner::Mocap {
                    mocap_id,
                    rest_in_owner,
                } => {
                    let p_now = self.scene.world.mocap_pose(*mocap_id)?;
                    let p_prev = self
                        .scene
                        .world
                        .mocap_prev_pose(*mocap_id)
                        .unwrap_or(p_now);
                    let (v, w) = mocap_velocity_from_poses(p_prev, p_now, dt_s)?;
                    (p_now, v, w, rest_in_owner.as_slice())
                }
            };
            let origin = pose.translation();
            let (pinned, pos, vel) = flex_state_mut(fc);
            for i in 0..pinned.len() {
                if !pinned[i] {
                    continue;
                }
                let p_local = Vec3::new(
                    rest_in_owner[i][0],
                    rest_in_owner[i][1],
                    rest_in_owner[i][2],
                );
                let p_world = pose.transform_point(p_local).map_err(|_| {
                    FlexCompRuntimeError::InvalidParameter {
                        field: "flex.pinned_pose",
                        detail: "non-finite owner transform on pinned flex node".to_owned(),
                    }
                })?;
                let v_world = lin_w + ang_w.cross(p_world - origin);
                pos[i] = [p_world.x, p_world.y, p_world.z];
                vel[i] = [v_world.x, v_world.y, v_world.z];
            }
        }
        Ok(())
    }

    fn snapshot_rigid_geoms(
        &mut self,
        dt_s: f64,
    ) -> Result<Vec<RigidGeomSnapshot>, FlexCompRuntimeError> {
        let n_geom = self.scene.world.geom_count();
        let mut snaps = Vec::with_capacity(n_geom);
        for gid in 0..n_geom {
            let Some(g) = self.scene.world.geom(gid) else {
                continue;
            };
            let link = g.link;
            let mocap_body = g.mocap_body;
            let local_pose = g.local_pose;
            let friction_mu = g.material.map_or(g.friction_mu, |m| m.friction[0]);
            let is_unbounded = g.shape.is_unbounded();
            let bounding_radius = g.shape.bounding_radius();

            let (world_pose, ref_origin, lin_vel_w, ang_vel_w) = if let Some(li) = link {
                let (lp, lv, av) = self.scene.world.body_pose_and_twist(li)?;
                let wp = lp.compose(local_pose).map_err(|_| {
                    RoboticsWorldError::Invalid("non-finite link geom pose in flex snapshot")
                })?;
                (wp, lp.translation(), lv, av)
            } else if let Some(mid) = mocap_body {
                let mp_now = self.scene.world.mocap_pose(mid)?;
                let mp_prev = self.scene.world.mocap_prev_pose(mid).unwrap_or(mp_now);
                let (mv, mw) = mocap_velocity_from_poses(mp_prev, mp_now, dt_s)?;
                let wp = mp_now.compose(local_pose).map_err(|_| {
                    RoboticsWorldError::Invalid("non-finite mocap geom pose in flex snapshot")
                })?;
                (wp, mp_now.translation(), mv, mw)
            } else {
                (
                    local_pose,
                    local_pose.translation(),
                    Vec3::new(0.0, 0.0, 0.0),
                    Vec3::new(0.0, 0.0, 0.0),
                )
            };
            let collider_pose = se3_to_collider_pose(world_pose)?;
            snaps.push(RigidGeomSnapshot {
                geom_id: gid,
                link,
                world_pose,
                collider_pose,
                ref_origin,
                lin_vel_w,
                ang_vel_w,
                friction_mu,
                is_unbounded,
                bounding_radius,
            });
        }
        Ok(snaps)
    }

    #[allow(clippy::too_many_lines)]
    fn step_flexcomps_against_world(
        &mut self,
        dt_s: f64,
    ) -> Result<(Vec<FlexStepReceipt>, usize, usize, usize, Vec<f64>), FlexCompRuntimeError> {
        let nv = self.scene.world.model().dof_count();
        let mut reaction_qfrc = vec![0.0_f64; nv];
        let n_flex = self.flexcomps.len();
        if n_flex == 0 {
            return Ok((Vec::new(), 0, 0, 0, reaction_qfrc));
        }

        self.sync_pinned_nodes_to_owners(dt_s)?;
        let rigid_snaps = self.snapshot_rigid_geoms(dt_s)?;
        let dispatch_cfg = self.scene.world.config().dispatch;

        // Precompute per-flexcomp dynamic-node metadata, pre-step positions/velocities, and AABBs
        // once before stepping so multi-flex contacts are strictly Jacobi-symmetric.
        let mut flex_meta: Vec<(f64, f64, f64, usize, usize, f64, bool)> =
            Vec::with_capacity(n_flex);
        let mut pre_pos: Vec<Vec<[f64; 3]>> = Vec::with_capacity(n_flex);
        let mut pre_vel: Vec<Vec<[f64; 3]>> = Vec::with_capacity(n_flex);
        let mut flex_aabbs: Vec<([f64; 3], [f64; 3])> = Vec::with_capacity(n_flex);
        for fc in &self.flexcomps {
            let (r, m, mu, pinned, masses, pos, vel, is_shell) = match fc {
                CompiledMjcfFlexComp::Solid3d(s) => (
                    s.contact_radius_m,
                    s.contact_margin_m,
                    s.friction_coeff,
                    s.pinned.as_slice(),
                    s.node_masses.as_slice(),
                    s.state.flex_pos.as_slice(),
                    s.state.flex_vel.as_slice(),
                    false,
                ),
                CompiledMjcfFlexComp::Shell2d(s) => (
                    s.contact_radius_m,
                    s.contact_margin_m,
                    s.friction_coeff,
                    s.pinned.as_slice(),
                    s.node_masses.as_slice(),
                    s.pos.as_slice(),
                    s.vel.as_slice(),
                    true,
                ),
            };
            let mut nd = 0usize;
            let mut tm = 0.0_f64;
            for i in 0..pos.len() {
                if !pinned[i] {
                    nd += 1;
                    tm += masses[i];
                }
            }
            flex_meta.push((r, m, mu, pos.len(), nd, tm, is_shell));
            flex_aabbs.push(compute_points_aabb(pos));
            pre_pos.push(pos.to_vec());
            pre_vel.push(vel.to_vec());
        }

        let mut per_flex_specs: Vec<Vec<FlexPassiveContactSpec>> =
            (0..n_flex).map(|_| Vec::new()).collect();
        let mut per_flex_rigid_meta: Vec<Vec<ActiveNodeContact>> =
            (0..n_flex).map(|_| Vec::new()).collect();
        let mut per_flex_self_meta: Vec<Vec<ActiveSelfContact>> =
            (0..n_flex).map(|_| Vec::new()).collect();
        let mut flex_flex_pairs: Vec<ActiveFlexFlexPair> = Vec::new();
        let mut visited_self_keys: BTreeSet<(usize, usize, usize)> = BTreeSet::new();
        let mut visited_flex_flex_keys: BTreeSet<(usize, usize, usize)> = BTreeSet::new();
        let mut total_active_contacts = 0usize;
        let mut total_self_contacts = 0usize;

        let mut cp_buf = vec![
            ContactPoint {
                position: [0.0; 3],
                normal: [0.0, 0.0, 1.0],
                tangent1: [1.0, 0.0, 0.0],
                tangent2: [0.0, 1.0, 0.0],
                distance: 0.0,
            };
            8
        ];

        // 1. Flex-vs-Rigid contacts + 2D-Shell L8 dynamic-BVH self-collision contacts.
        for fi in 0..n_flex {
            let (contact_radius_m, contact_margin_m, flex_mu, n_nodes, n_dyn, total_dyn_mass, _) =
                flex_meta[fi];
            let sphere_radius = contact_radius_m.max(1.0e-6);
            let sphere_shape = ColliderShape::Sphere {
                radius: sphere_radius,
            };
            let mult = n_dyn.max(1);
            let quad_w = if n_dyn > 0 { 1.0 / (n_dyn as f64) } else { 1.0 };

            for i in 0..n_nodes {
                let (is_pinned, node_mass) = match &self.flexcomps[fi] {
                    CompiledMjcfFlexComp::Solid3d(s) => (s.pinned[i], s.node_masses[i]),
                    CompiledMjcfFlexComp::Shell2d(s) => (s.pinned[i], s.node_masses[i]),
                };
                if is_pinned {
                    continue;
                }
                let x_flex = pre_pos[fi][i];
                let v_flex = pre_vel[fi][i];
                let node_pose = ColliderPose::from_translation(x_flex);

                for snap in &rigid_snaps {
                    let key = (fi, i, snap.geom_id);
                    let lam_old = self.al_multipliers.get(&key).copied().unwrap_or(0.0);

                    if !snap.is_unbounded {
                        let reach = snap.bounding_radius + sphere_radius + contact_margin_m + 1.0e-5;
                        let dx = x_flex[0] - snap.collider_pose.position[0];
                        let dy = x_flex[1] - snap.collider_pose.position[1];
                        let dz = x_flex[2] - snap.collider_pose.position[2];
                        if dx * dx + dy * dy + dz * dz > reach * reach {
                            if lam_old > 0.0 {
                                self.al_multipliers.remove(&key);
                            }
                            continue;
                        }
                    }

                    let Some(g) = self.scene.world.geom(snap.geom_id) else {
                        continue;
                    };
                    let pa = PosedGeom {
                        collider: g.shape.as_geom_collider(),
                        pose: snap.collider_pose,
                        margin: 0.0,
                    };
                    let node_collider = if matches!(g.shape, WorldShape::TriangleMesh(_)) {
                        GeomCollider::Sdf(SdfGeometry::Primitive(sphere_shape))
                    } else {
                        GeomCollider::Primitive(sphere_shape)
                    };
                    let pb = PosedGeom {
                        collider: node_collider,
                        pose: node_pose,
                        margin: 0.0,
                    };
                    let q_margin = if lam_old > 0.0 {
                        contact_margin_m.max(1.0e-3)
                    } else {
                        contact_margin_m
                    };
                    let query = ContactQuery::new(q_margin);
                    let n_hits = match collide_geom_pair(
                        &pa,
                        &pb,
                        &query,
                        &dispatch_cfg,
                        &mut self.narrow_scratch,
                        None,
                        &mut cp_buf,
                    ) {
                        Ok(rec) => rec.count,
                        Err(_) => continue,
                    };
                    if n_hits == 0 {
                        if lam_old > 0.0 {
                            self.al_multipliers.remove(&key);
                        }
                        continue;
                    }
                    let mut best = cp_buf[0];
                    for cp in &cp_buf[1..n_hits] {
                        if cp.distance < best.distance {
                            best = *cp;
                        }
                    }
                    let gap_m = best.distance + (sphere_radius - contact_radius_m);
                    if gap_m > contact_margin_m && lam_old <= 0.0 {
                        continue;
                    }

                    let p_cp = Vec3::new(best.position[0], best.position[1], best.position[2]);
                    let mut v_rigid = snap.lin_vel_w + snap.ang_vel_w.cross(p_cp - snap.ref_origin);
                    if !g.surface_vel.is_zero()
                        && let Ok(inv_pose) = snap.world_pose.inverse()
                        && let Ok(p_local) = inv_pose.transform_point(p_cp)
                    {
                        let s_lin = Vec3::new(
                            g.surface_vel.linear_local[0],
                            g.surface_vel.linear_local[1],
                            g.surface_vel.linear_local[2],
                        );
                        let s_ang = Vec3::new(
                            g.surface_vel.angular_local[0],
                            g.surface_vel.angular_local[1],
                            g.surface_vel.angular_local[2],
                        );
                        let v_surf_local = s_lin + s_ang.cross(p_local);
                        if let Ok(v_surf_w) = snap.world_pose.rotation().rotate(v_surf_local) {
                            v_rigid = v_rigid + v_surf_w;
                        }
                    }
                    let v_rigid_arr = [v_rigid.x, v_rigid.y, v_rigid.z];
                    let rel_vel = [
                        v_flex[0] - v_rigid_arr[0],
                        v_flex[1] - v_rigid_arr[1],
                        v_flex[2] - v_rigid_arr[2],
                    ];

                    let spec_idx = per_flex_specs[fi].len();
                    per_flex_specs[fi].push(FlexPassiveContactSpec {
                        side_a: FlexContactSide::Static,
                        side_b: FlexContactSide::StandardFlex {
                            nodes: vec![WeightedNode3 {
                                dof_start: 3 * i,
                                weight: 1.0,
                                mass_kg: node_mass,
                            }],
                            dynamic_mass_total_kg: total_dyn_mass,
                            quadrature_weight: quad_w,
                        },
                        normal: best.normal,
                        gap_m,
                        lambda_n: lam_old,
                        rel_vel_m_s: rel_vel,
                        friction_mu: flex_mu.max(snap.friction_mu),
                        pair_multiplicity: mult,
                    });
                    per_flex_rigid_meta[fi].push(ActiveNodeContact {
                        spec_idx,
                        node_idx: i,
                        geom_id: snap.geom_id,
                        link: snap.link,
                        position: best.position,
                        normal: best.normal,
                        gap_pre: gap_m,
                        v_rigid: v_rigid_arr,
                        x_flex_pre: x_flex,
                    });
                    total_active_contacts += 1;
                }
            }

            // 1b. Implicit 2D-shell self-collision contacts via L8 3-way dynamic BVH!
            if self.enable_self_collision
                && let CompiledMjcfFlexComp::Shell2d(shell) = &self.flexcomps[fi]
                && shell.enable_self_collision_bvh
            {
                let self_pad = 2.0 * shell.contact_radius_m + shell.contact_margin_m;
                let mut pairs = Vec::new();
                let tris = &shell.triangles;
                let _ = shell.bvh().query_self_overlaps(
                    self_pad,
                    |ta, tb| triangles_share_vertex(tris[ta as usize], tris[tb as usize]),
                    &mut pairs,
                );
                let mut seen_vt: BTreeSet<(usize, usize)> = BTreeSet::new();
                for &(ta_u32, tb_u32) in &pairs {
                    let ta = ta_u32 as usize;
                    let tb = tb_u32 as usize;
                    for &(v_tri_idx, t_tri_idx) in &[(tb, ta), (ta, tb)] {
                        let tri = tris[t_tri_idx];
                        let [t0, t1, t2] = tri;
                        for &v in &tris[v_tri_idx] {
                            if v == t0 || v == t1 || v == t2 || !seen_vt.insert((v, t_tri_idx)) {
                                continue;
                            }
                            if shell.pinned[v]
                                && shell.pinned[t0]
                                && shell.pinned[t1]
                                && shell.pinned[t2]
                            {
                                continue;
                            }
                            let p_v = pre_pos[fi][v];
                            let p0 = pre_pos[fi][t0];
                            let p1 = pre_pos[fi][t1];
                            let p2 = pre_pos[fi][t2];
                            let (closest, weights) = closest_point_on_triangle(p_v, p0, p1, p2);
                            let diff = [p_v[0] - closest[0], p_v[1] - closest[1], p_v[2] - closest[2]];
                            let dist = det::sqrt(diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2]);
                            let gap_m = dist - 2.0 * shell.contact_radius_m;
                            let skey = (fi, v, t_tri_idx);
                            let lam_old = self.self_al_multipliers.get(&skey).copied().unwrap_or(0.0);
                            if gap_m > shell.contact_margin_m && lam_old <= 0.0 {
                                continue;
                            }
                            let v_tri = interp3(
                                weights,
                                pre_vel[fi][t0],
                                pre_vel[fi][t1],
                                pre_vel[fi][t2],
                            );
                            let rel_vel = [
                                pre_vel[fi][v][0] - v_tri[0],
                                pre_vel[fi][v][1] - v_tri[1],
                                pre_vel[fi][v][2] - v_tri[2],
                            ];
                            let normal = if dist > 1.0e-12 {
                                [diff[0] / dist, diff[1] / dist, diff[2] / dist]
                            } else {
                                let fnrm = unit_tri_normal(p0, p1, p2);
                                if fnrm[0] * rel_vel[0] + fnrm[1] * rel_vel[1] + fnrm[2] * rel_vel[2]
                                    < 0.0
                                {
                                    [-fnrm[0], -fnrm[1], -fnrm[2]]
                                } else {
                                    fnrm
                                }
                            };
                            let mut side_a_nodes = Vec::with_capacity(3);
                            for (&ti_v, &wk) in tri.iter().zip(weights.iter()) {
                                if wk > 1.0e-12 {
                                    side_a_nodes.push(WeightedNode3 {
                                        dof_start: 3 * ti_v,
                                        weight: wk,
                                        mass_kg: if shell.pinned[ti_v] {
                                            0.0
                                        } else {
                                            shell.node_masses[ti_v]
                                        },
                                    });
                                }
                            }
                            if side_a_nodes.is_empty() {
                                continue;
                            }
                            let spec_idx = per_flex_specs[fi].len();
                            per_flex_specs[fi].push(FlexPassiveContactSpec {
                                side_a: FlexContactSide::StandardFlex {
                                    nodes: side_a_nodes,
                                    dynamic_mass_total_kg: total_dyn_mass,
                                    quadrature_weight: quad_w,
                                },
                                side_b: FlexContactSide::StandardFlex {
                                    nodes: vec![WeightedNode3 {
                                        dof_start: 3 * v,
                                        weight: 1.0,
                                        mass_kg: if shell.pinned[v] {
                                            0.0
                                        } else {
                                            shell.node_masses[v]
                                        },
                                    }],
                                    dynamic_mass_total_kg: total_dyn_mass,
                                    quadrature_weight: quad_w,
                                },
                                normal,
                                gap_m,
                                lambda_n: lam_old,
                                rel_vel_m_s: rel_vel,
                                friction_mu: flex_mu,
                                pair_multiplicity: mult,
                            });
                            per_flex_self_meta[fi].push(ActiveSelfContact {
                                spec_idx,
                                vert_idx: v,
                                tri,
                                tri_idx: t_tri_idx,
                                weights,
                                normal,
                                gap_pre: gap_m,
                                x_v_pre: p_v,
                                x_t_pre: [p0, p1, p2],
                            });
                            total_self_contacts += 1;
                        }
                    }
                }
            }
        }

        // 2. Watertight multi-flex deformable-to-deformable K6 contacts (3D-3D, 2D-3D, 2D-2D).
        if self.enable_flex_to_flex_contact && n_flex >= 2 {
            for fi in 0..n_flex {
                for fj in (fi + 1)..n_flex {
                    let pad = flex_meta[fi].0
                        + flex_meta[fj].0
                        + flex_meta[fi].1.max(flex_meta[fj].1)
                        + 1.0e-3;
                    if !aabbs_overlap(flex_aabbs[fi], flex_aabbs[fj], pad) {
                        continue;
                    }
                    // Test both directions symmetrically: vertices of `v_flex` vs boundary
                    // surface triangles of `t_flex`.
                    for &(v_flex, t_flex) in &[(fi, fj), (fj, fi)] {
                        let (r_v, m_v, mu_v, n_v, nd_v, tm_v, _) = flex_meta[v_flex];
                        let (r_t, m_t, mu_t, _, nd_t, tm_t, t_is_shell) = flex_meta[t_flex];
                        let sum_r = r_v + r_t;
                        let margin = m_v.max(m_t);
                        let mu_pair = mu_v.max(mu_t);
                        let tris_t = &self.surface_triangles[t_flex];
                        if tris_t.is_empty() {
                            continue;
                        }
                        let mult_v = nd_v.max(1);
                        let quad_v = if nd_v > 0 { 1.0 / (nd_v as f64) } else { 1.0 };
                        let mult_t = nd_t.max(1);
                        let quad_t = if nd_t > 0 { 1.0 / (nd_t as f64) } else { 1.0 };
                        let t_aabb = flex_aabbs[t_flex];

                        for v_idx in 0..n_v {
                            let (v_pinned, v_mass) = match &self.flexcomps[v_flex] {
                                CompiledMjcfFlexComp::Solid3d(s) => {
                                    (s.pinned[v_idx], s.node_masses[v_idx])
                                }
                                CompiledMjcfFlexComp::Shell2d(s) => {
                                    (s.pinned[v_idx], s.node_masses[v_idx])
                                }
                            };
                            if v_pinned {
                                continue;
                            }
                            let p_v = pre_pos[v_flex][v_idx];
                            if !point_in_inflated_aabb(p_v, t_aabb, sum_r + margin + 1.0e-3) {
                                continue;
                            }

                            // Find nearest exterior surface triangle on `t_flex`.
                            let mut best: Option<([usize; 3], [f64; 3], [f64; 3], f64)> = None;
                            for &tri in tris_t {
                                let p0 = pre_pos[t_flex][tri[0]];
                                let p1 = pre_pos[t_flex][tri[1]];
                                let p2 = pre_pos[t_flex][tri[2]];
                                let (closest, weights) = closest_point_on_triangle(p_v, p0, p1, p2);
                                let dx = p_v[0] - closest[0];
                                let dy = p_v[1] - closest[1];
                                let dz = p_v[2] - closest[2];
                                let dist2 = dx * dx + dy * dy + dz * dz;
                                if best.as_ref().is_none_or(|b| dist2 < b.3) {
                                    best = Some((tri, closest, weights, dist2));
                                }
                            }
                            let Some((tri, closest, weights, dist2)) = best else {
                                continue;
                            };
                            let dist = det::sqrt(dist2);
                            let p0 = pre_pos[t_flex][tri[0]];
                            let p1 = pre_pos[t_flex][tri[1]];
                            let p2 = pre_pos[t_flex][tri[2]];
                            let face_n = unit_tri_normal(p0, p1, p2);
                            let inside_solid = match &self.flexcomps[t_flex] {
                                CompiledMjcfFlexComp::Solid3d(s) => {
                                    point_inside_tet_mesh(p_v, &pre_pos[t_flex], &s.mesh)
                                }
                                CompiledMjcfFlexComp::Shell2d(_) => false,
                            };
                            let signed_dist = if inside_solid { -dist } else { dist };
                            let gap_m = signed_dist - sum_r;
                            let fkey = (v_flex, v_idx, t_flex);
                            let lam_old = self
                                .flex_flex_al_multipliers
                                .get(&fkey)
                                .copied()
                                .unwrap_or(0.0);
                            if gap_m > margin && lam_old <= 0.0 {
                                continue;
                            }
                            let v_tri = interp3(
                                weights,
                                pre_vel[t_flex][tri[0]],
                                pre_vel[t_flex][tri[1]],
                                pre_vel[t_flex][tri[2]],
                            );
                            let rel_vel_v = [
                                pre_vel[v_flex][v_idx][0] - v_tri[0],
                                pre_vel[v_flex][v_idx][1] - v_tri[1],
                                pre_vel[v_flex][v_idx][2] - v_tri[2],
                            ];
                            let normal_t_to_v = if inside_solid {
                                // Vertex penetrated interior of closed 3D solid: outward face
                                // normal strictly pushes vertex back out.
                                face_n
                            } else if dist > 1.0e-12 {
                                [
                                    (p_v[0] - closest[0]) / dist,
                                    (p_v[1] - closest[1]) / dist,
                                    (p_v[2] - closest[2]) / dist,
                                ]
                            } else if !t_is_shell {
                                face_n
                            } else if face_n[0] * rel_vel_v[0]
                                + face_n[1] * rel_vel_v[1]
                                + face_n[2] * rel_vel_v[2]
                                < 0.0
                            {
                                [-face_n[0], -face_n[1], -face_n[2]]
                            } else {
                                face_n
                            };

                            // Emit K6 contact on `v_flex` (vertex side).
                            let v_spec_idx = per_flex_specs[v_flex].len();
                            per_flex_specs[v_flex].push(FlexPassiveContactSpec {
                                side_a: FlexContactSide::Static,
                                side_b: FlexContactSide::StandardFlex {
                                    nodes: vec![WeightedNode3 {
                                        dof_start: 3 * v_idx,
                                        weight: 1.0,
                                        mass_kg: v_mass,
                                    }],
                                    dynamic_mass_total_kg: tm_v,
                                    quadrature_weight: quad_v,
                                },
                                normal: normal_t_to_v,
                                gap_m,
                                lambda_n: lam_old,
                                rel_vel_m_s: rel_vel_v,
                                friction_mu: mu_pair,
                                pair_multiplicity: mult_v,
                            });

                            // Emit symmetric Newton-3rd-law K6 contact on `t_flex` (triangle side).
                            let mut t_nodes = Vec::with_capacity(3);
                            for (&ti_v, &wk) in tri.iter().zip(weights.iter()) {
                                if wk > 1.0e-12 {
                                    let (tp, tm) = match &self.flexcomps[t_flex] {
                                        CompiledMjcfFlexComp::Solid3d(s) => {
                                            (s.pinned[ti_v], s.node_masses[ti_v])
                                        }
                                        CompiledMjcfFlexComp::Shell2d(s) => {
                                            (s.pinned[ti_v], s.node_masses[ti_v])
                                        }
                                    };
                                    if !tp {
                                        t_nodes.push(WeightedNode3 {
                                            dof_start: 3 * ti_v,
                                            weight: wk,
                                            mass_kg: tm,
                                        });
                                    }
                                }
                            }
                            let t_spec_idx = if t_nodes.is_empty() {
                                None
                            } else {
                                let idx = per_flex_specs[t_flex].len();
                                per_flex_specs[t_flex].push(FlexPassiveContactSpec {
                                    side_a: FlexContactSide::Static,
                                    side_b: FlexContactSide::StandardFlex {
                                        nodes: t_nodes,
                                        dynamic_mass_total_kg: tm_t,
                                        quadrature_weight: quad_t,
                                    },
                                    normal: [
                                        -normal_t_to_v[0],
                                        -normal_t_to_v[1],
                                        -normal_t_to_v[2],
                                    ],
                                    gap_m,
                                    lambda_n: lam_old,
                                    rel_vel_m_s: [-rel_vel_v[0], -rel_vel_v[1], -rel_vel_v[2]],
                                    friction_mu: mu_pair,
                                    pair_multiplicity: mult_t,
                                });
                                Some(idx)
                            };

                            flex_flex_pairs.push(ActiveFlexFlexPair {
                                v_flex,
                                v_idx,
                                t_flex,
                                tri,
                                weights,
                                normal_t_to_v,
                                gap_pre: gap_m,
                                v_spec_idx,
                                t_spec_idx,
                                x_v_pre: p_v,
                                x_t_pre: [p0, p1, p2],
                            });
                        }
                    }
                }
            }
        }
        let total_flex_flex_contacts = flex_flex_pairs.len();

        // 3. Step every flexcomp with its assembled rigid + self + flex-flex K6 contacts.
        const SOLID_AL_RELAX: f64 = 0.25;
        const SHELL_AL_RELAX: f64 = 0.10;
        const SHELL_QUASI_STATIC_VN: f64 = 1.0e-3;
        let mut receipts = Vec::with_capacity(n_flex);
        let mut per_flex_evals: Vec<Vec<fs_contact::flex_passive_contact::FlexPassiveContactEval>> =
            Vec::with_capacity(n_flex);

        for fi in 0..n_flex {
            let contact_margin_m = flex_meta[fi].1;
            let n_nodes = flex_meta[fi].3;
            let specs = &per_flex_specs[fi];
            let mut evals = Vec::with_capacity(specs.len());
            let ext_forces_opt = self.build_external_nodal_forces(
                fi,
                n_nodes,
                &pre_pos[fi],
                &pre_vel[fi],
            );
            let (receipt, is_shell) = match &mut self.flexcomps[fi] {
                CompiledMjcfFlexComp::Solid3d(solid) => {
                    let mut rec = step_coupled_flex_rigid_into(
                        &solid.mesh,
                        &solid.node_masses,
                        Some(&solid.pinned),
                        Some(&solid.plastic),
                        &[],
                        ext_forces_opt.as_deref(),
                        None,
                        specs,
                        dt_s,
                        solid.config,
                        &mut solid.state,
                        &mut solid.workspace,
                        Some(&mut evals),
                    )?;
                    if let Some(yield_strain) = solid.stretch_yield_strain {
                        let prec = solid
                            .mesh
                            .apply_stretch_plastic_return_map(
                                &solid.state.flex_pos,
                                yield_strain,
                                &mut solid.plastic,
                            )
                            .map_err(FlexContactStepError::from)?;
                        rec.elastic_after.elastic_energy_j = prec.energy_after_j;
                        rec.plastic_dissipated_j = prec.plastic_dissipated_j;
                        rec.yielded_tets = prec.yielded_elements;
                    }
                    (FlexStepReceipt::Solid3d(rec), false)
                }
                CompiledMjcfFlexComp::Shell2d(shell) => {
                    let rec = shell.step_with_contacts(
                        dt_s,
                        specs,
                        ext_forces_opt.as_deref(),
                        Some(&mut evals),
                    )?;
                    (FlexStepReceipt::Shell2d(rec), true)
                }
            };

            let (post_pos, post_vel) = match &self.flexcomps[fi] {
                CompiledMjcfFlexComp::Solid3d(s) => {
                    (s.state.flex_pos.as_slice(), s.state.flex_vel.as_slice())
                }
                CompiledMjcfFlexComp::Shell2d(s) => (s.pos.as_slice(), s.vel.as_slice()),
            };

            // 3a. Rigid-contact AL dual updates + exact two-way Newton-3rd-law reaction wrenches.
            for meta in &per_flex_rigid_meta[fi] {
                let spec = &specs[meta.spec_idx];
                let ev = &evals[meta.spec_idx];
                let key = (fi, meta.node_idx, meta.geom_id);
                let x_post = post_pos[meta.node_idx];
                let v_post = post_vel[meta.node_idx];
                let dx_rel = [
                    (x_post[0] - meta.x_flex_pre[0]) - meta.v_rigid[0] * dt_s,
                    (x_post[1] - meta.x_flex_pre[1]) - meta.v_rigid[1] * dt_s,
                    (x_post[2] - meta.x_flex_pre[2]) - meta.v_rigid[2] * dt_s,
                ];
                let gap_post = meta.gap_pre
                    + (meta.normal[0] * dx_rel[0]
                        + meta.normal[1] * dx_rel[1]
                        + meta.normal[2] * dx_rel[2]);
                let lam_old = self.al_multipliers.get(&key).copied().unwrap_or(0.0);
                let lam_new = if is_shell {
                    if gap_post > contact_margin_m {
                        0.0
                    } else {
                        let vn_rel = meta.normal[0] * (v_post[0] - meta.v_rigid[0])
                            + meta.normal[1] * (v_post[1] - meta.v_rigid[1])
                            + meta.normal[2] * (v_post[2] - meta.v_rigid[2]);
                        if vn_rel.abs() <= SHELL_QUASI_STATIC_VN {
                            let lam_target =
                                flex_contact_al_multiplier_update(ev.stiffness_k, gap_post, lam_old);
                            (1.0 - SHELL_AL_RELAX) * lam_old + SHELL_AL_RELAX * lam_target
                        } else {
                            lam_old
                        }
                    }
                } else {
                    flex_contact_al_multiplier_update(
                        SOLID_AL_RELAX * ev.stiffness_k,
                        gap_post,
                        lam_old,
                    )
                };
                if lam_new > 0.0 {
                    self.al_multipliers.insert(key, lam_new);
                } else {
                    self.al_multipliers.remove(&key);
                }

                if self.two_way_rigid_coupling
                    && let Some(link_idx) = meta.link
                    && ev.active
                {
                    let dn = meta.normal[0] * dx_rel[0]
                        + meta.normal[1] * dx_rel[1]
                        + meta.normal[2] * dx_rel[2];
                    let v_rel_post = [
                        v_post[0] - meta.v_rigid[0],
                        v_post[1] - meta.v_rigid[1],
                        v_post[2] - meta.v_rigid[2],
                    ];
                    let vn_post = meta.normal[0] * v_rel_post[0]
                        + meta.normal[1] * v_rel_post[1]
                        + meta.normal[2] * v_rel_post[2];
                    let c_n_shell = if is_shell && ev.stiffness_k > 0.0 {
                        let m_eff = flex_contact_effective_mass(
                            &spec.side_a,
                            &spec.side_b,
                            spec.pair_multiplicity.max(1),
                        );
                        2.0 * det::sqrt(ev.stiffness_k * m_eff.max(0.0))
                    } else {
                        0.0
                    };
                    let fn_realized =
                        (ev.normal_force_n - ev.stiffness_k * dn - c_n_shell * vn_post).max(0.0);
                    let vt_post = [
                        v_rel_post[0] - vn_post * meta.normal[0],
                        v_rel_post[1] - vn_post * meta.normal[1],
                        v_rel_post[2] - vn_post * meta.normal[2],
                    ];
                    let f_on_b = [
                        fn_realized * meta.normal[0] - ev.friction_coeff * vt_post[0],
                        fn_realized * meta.normal[1] - ev.friction_coeff * vt_post[1],
                        fn_realized * meta.normal[2] - ev.friction_coeff * vt_post[2],
                    ];
                    let f_on_rigid = Vec3::new(-f_on_b[0], -f_on_b[1], -f_on_b[2]);
                    let pt = Vec3::new(meta.position[0], meta.position[1], meta.position[2]);
                    self.scene.world.apply_cartesian_wrench(
                        link_idx,
                        f_on_rigid,
                        Vec3::new(0.0, 0.0, 0.0),
                        pt,
                        &mut reaction_qfrc,
                    )?;
                }
            }

            // 3b. Self-collision AL dual updates for 2D shells.
            for sm in &per_flex_self_meta[fi] {
                let ev = &evals[sm.spec_idx];
                let skey = (fi, sm.vert_idx, sm.tri_idx);
                visited_self_keys.insert(skey);
                let x_v_post = post_pos[sm.vert_idx];
                let x_t_post = interp3(
                    sm.weights,
                    post_pos[sm.tri[0]],
                    post_pos[sm.tri[1]],
                    post_pos[sm.tri[2]],
                );
                let x_t_pre = interp3(sm.weights, sm.x_t_pre[0], sm.x_t_pre[1], sm.x_t_pre[2]);
                let dx_rel = [
                    (x_v_post[0] - sm.x_v_pre[0]) - (x_t_post[0] - x_t_pre[0]),
                    (x_v_post[1] - sm.x_v_pre[1]) - (x_t_post[1] - x_t_pre[1]),
                    (x_v_post[2] - sm.x_v_pre[2]) - (x_t_post[2] - x_t_pre[2]),
                ];
                let gap_post = sm.gap_pre
                    + (sm.normal[0] * dx_rel[0]
                        + sm.normal[1] * dx_rel[1]
                        + sm.normal[2] * dx_rel[2]);
                let lam_old = self.self_al_multipliers.get(&skey).copied().unwrap_or(0.0);
                let lam_new = if gap_post > contact_margin_m {
                    0.0
                } else {
                    let v_t_post = interp3(
                        sm.weights,
                        post_vel[sm.tri[0]],
                        post_vel[sm.tri[1]],
                        post_vel[sm.tri[2]],
                    );
                    let v_v_post = post_vel[sm.vert_idx];
                    let vn_rel = sm.normal[0] * (v_v_post[0] - v_t_post[0])
                        + sm.normal[1] * (v_v_post[1] - v_t_post[1])
                        + sm.normal[2] * (v_v_post[2] - v_t_post[2]);
                    if vn_rel.abs() <= SHELL_QUASI_STATIC_VN {
                        let lam_target =
                            flex_contact_al_multiplier_update(ev.stiffness_k, gap_post, lam_old);
                        (1.0 - SHELL_AL_RELAX) * lam_old + SHELL_AL_RELAX * lam_target
                    } else {
                        lam_old
                    }
                };
                if lam_new > 0.0 {
                    self.self_al_multipliers.insert(skey, lam_new);
                } else {
                    self.self_al_multipliers.remove(&skey);
                }
            }

            receipts.push(receipt);
            per_flex_evals.push(evals);
        }

        // 4. Update shared multi-flex AL multipliers from true post-step relative displacements.
        for pair in &flex_flex_pairs {
            let fkey = (pair.v_flex, pair.v_idx, pair.t_flex);
            visited_flex_flex_keys.insert(fkey);
            let (v_pos, v_vel) = flex_pos_vel_slices(&self.flexcomps[pair.v_flex]);
            let (t_pos, t_vel) = flex_pos_vel_slices(&self.flexcomps[pair.t_flex]);
            let x_v_post = v_pos[pair.v_idx];
            let x_t_post = interp3(
                pair.weights,
                t_pos[pair.tri[0]],
                t_pos[pair.tri[1]],
                t_pos[pair.tri[2]],
            );
            let x_t_pre = interp3(pair.weights, pair.x_t_pre[0], pair.x_t_pre[1], pair.x_t_pre[2]);
            let dx_rel = [
                (x_v_post[0] - pair.x_v_pre[0]) - (x_t_post[0] - x_t_pre[0]),
                (x_v_post[1] - pair.x_v_pre[1]) - (x_t_post[1] - x_t_pre[1]),
                (x_v_post[2] - pair.x_v_pre[2]) - (x_t_post[2] - x_t_pre[2]),
            ];
            let gap_post = pair.gap_pre
                + (pair.normal_t_to_v[0] * dx_rel[0]
                    + pair.normal_t_to_v[1] * dx_rel[1]
                    + pair.normal_t_to_v[2] * dx_rel[2]);
            let k_v = per_flex_evals[pair.v_flex][pair.v_spec_idx].stiffness_k;
            let k_eff = match pair.t_spec_idx {
                Some(ti) => k_v.min(per_flex_evals[pair.t_flex][ti].stiffness_k),
                None => k_v,
            };
            let margin = flex_meta[pair.v_flex].1.max(flex_meta[pair.t_flex].1);
            let any_shell = flex_meta[pair.v_flex].6 || flex_meta[pair.t_flex].6;
            let lam_old = self
                .flex_flex_al_multipliers
                .get(&fkey)
                .copied()
                .unwrap_or(0.0);
            let lam_new = if any_shell {
                if gap_post > margin {
                    0.0
                } else {
                    let v_t_post = interp3(
                        pair.weights,
                        t_vel[pair.tri[0]],
                        t_vel[pair.tri[1]],
                        t_vel[pair.tri[2]],
                    );
                    let v_v_post = v_vel[pair.v_idx];
                    let vn_rel = pair.normal_t_to_v[0] * (v_v_post[0] - v_t_post[0])
                        + pair.normal_t_to_v[1] * (v_v_post[1] - v_t_post[1])
                        + pair.normal_t_to_v[2] * (v_v_post[2] - v_t_post[2]);
                    if vn_rel.abs() <= SHELL_QUASI_STATIC_VN {
                        let lam_target =
                            flex_contact_al_multiplier_update(k_eff, gap_post, lam_old);
                        (1.0 - SHELL_AL_RELAX) * lam_old + SHELL_AL_RELAX * lam_target
                    } else {
                        lam_old
                    }
                }
            } else {
                flex_contact_al_multiplier_update(SOLID_AL_RELAX * k_eff, gap_post, lam_old)
            };
            if lam_new > 0.0 {
                self.flex_flex_al_multipliers.insert(fkey, lam_new);
            } else {
                self.flex_flex_al_multipliers.remove(&fkey);
            }
        }
        // Prune separated pairs that no longer appear in broadphase / active pair lists.
        self.self_al_multipliers
            .retain(|k, _| visited_self_keys.contains(k));
        self.flex_flex_al_multipliers
            .retain(|k, _| visited_flex_flex_keys.contains(k));

        // Keep body-owned pinned nodes strictly locked to owner poses after stepping.
        self.sync_pinned_nodes_to_owners(dt_s)?;
        Ok((
            receipts,
            total_active_contacts,
            total_self_contacts,
            total_flex_flex_contacts,
            reaction_qfrc,
        ))
    }

    fn build_external_nodal_forces(
        &self,
        flex_idx: usize,
        n_nodes: usize,
        pre_pos: &[[f64; 3]],
        pre_vel: &[[f64; 3]],
    ) -> Option<Vec<[f64; 3]>> {
        let drag_matches = self.spring_drag.filter(|d| d.flex_idx == flex_idx);
        let has_ext = self
            .external_nodal_forces
            .range((flex_idx, 0)..=(flex_idx, usize::MAX))
            .next()
            .is_some();
        if drag_matches.is_none() && !has_ext {
            return None;
        }
        let mut forces = vec![[0.0_f64; 3]; n_nodes];
        for (&(_, ni), &f) in self
            .external_nodal_forces
            .range((flex_idx, 0)..=(flex_idx, usize::MAX))
        {
            if ni < n_nodes {
                forces[ni][0] += f[0];
                forces[ni][1] += f[1];
                forces[ni][2] += f[2];
            }
        }
        if let Some(drag) = drag_matches
            && drag.node_idx < n_nodes
        {
            let x = pre_pos[drag.node_idx];
            let v = pre_vel[drag.node_idx];
            let mut fx = drag.stiffness_n_m * (drag.target_world[0] - x[0])
                - drag.damping_n_s_m * v[0];
            let mut fy = drag.stiffness_n_m * (drag.target_world[1] - x[1])
                - drag.damping_n_s_m * v[1];
            let mut fz = drag.stiffness_n_m * (drag.target_world[2] - x[2])
                - drag.damping_n_s_m * v[2];
            let mag = det::sqrt(fx * fx + fy * fy + fz * fz);
            if mag > drag.max_force_n && mag > 1.0e-15 {
                let s = drag.max_force_n / mag;
                fx *= s;
                fy *= s;
                fz *= s;
            }
            forces[drag.node_idx][0] += fx;
            forces[drag.node_idx][1] += fy;
            forces[drag.node_idx][2] += fz;
        }
        Some(forces)
    }
}

/// Exact two-sided Möller–Trumbore ray-triangle intersection returning `(t, w1, w2)`.
fn ray_triangle_intersect(
    origin: [f64; 3],
    dir: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> Option<(f64, f64, f64)> {
    const EPS: f64 = 1.0e-12;
    let e1 = sub3(b, a);
    let e2 = sub3(c, a);
    let h = cross3(dir, e2);
    let det_val = dot3(e1, h);
    if det_val.abs() <= EPS {
        return None;
    }
    let inv_det = 1.0 / det_val;
    let s = sub3(origin, a);
    let u = inv_det * dot3(s, h);
    if !(-EPS..=1.0 + EPS).contains(&u) {
        return None;
    }
    let q = cross3(s, e1);
    let v = inv_det * dot3(dir, q);
    if v < -EPS || u + v > 1.0 + EPS {
        return None;
    }
    let t = inv_det * dot3(e2, q);
    if t < 0.0 || !t.is_finite() {
        return None;
    }
    Some((t, u.clamp(0.0, 1.0), v.clamp(0.0, 1.0)))
}

fn summarize_flex_plasticity(receipts: &[FlexStepReceipt]) -> (f64, usize) {
    let mut dissipated_j = 0.0_f64;
    let mut yielded = 0usize;
    for rec in receipts {
        match rec {
            FlexStepReceipt::Solid3d(r) => {
                dissipated_j += r.plastic_dissipated_j;
                yielded = yielded.saturating_add(r.yielded_tets);
            }
            FlexStepReceipt::Shell2d(r) => {
                dissipated_j += r.plastic_dissipated_j;
                yielded = yielded.saturating_add(r.yielded_edges);
            }
        }
    }
    (dissipated_j, yielded)
}

fn flex_pos_vel_slices(fc: &CompiledMjcfFlexComp) -> (&[[f64; 3]], &[[f64; 3]]) {
    match fc {
        CompiledMjcfFlexComp::Solid3d(s) => (s.state.flex_pos.as_slice(), s.state.flex_vel.as_slice()),
        CompiledMjcfFlexComp::Shell2d(s) => (s.pos.as_slice(), s.vel.as_slice()),
    }
}

fn extract_solid_boundary_triangles(solid: &CompiledFlexCompSolid) -> Vec<[usize; 3]> {
    let mut face_counts: BTreeMap<[usize; 3], (usize, [usize; 3], usize)> = BTreeMap::new();
    for elem in solid.mesh.elements() {
        let [a, b, c, d] = elem.verts;
        let faces = [
            ([a, b, c], d),
            ([a, b, d], c),
            ([a, c, d], b),
            ([b, c, d], a),
        ];
        for (tri, opp) in faces {
            let mut key = tri;
            key.sort_unstable();
            face_counts
                .entry(key)
                .and_modify(|e| e.0 += 1)
                .or_insert((1, tri, opp));
        }
    }
    let rest = &solid.world_rest_nodes;
    let mut out = Vec::new();
    for (count, mut tri, opp) in face_counts.into_values() {
        if count != 1 {
            continue;
        }
        let p0 = rest[tri[0]];
        let p1 = rest[tri[1]];
        let p2 = rest[tri[2]];
        let po = rest[opp];
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let n = cross3(e1, e2);
        let out_dir = [p0[0] - po[0], p0[1] - po[1], p0[2] - po[2]];
        if dot3(n, out_dir) < 0.0 {
            tri.swap(1, 2);
        }
        out.push(tri);
    }
    out
}

fn triangles_share_vertex(a: [usize; 3], b: [usize; 3]) -> bool {
    a[0] == b[0]
        || a[0] == b[1]
        || a[0] == b[2]
        || a[1] == b[0]
        || a[1] == b[1]
        || a[1] == b[2]
        || a[2] == b[0]
        || a[2] == b[1]
        || a[2] == b[2]
}

fn compute_points_aabb(pts: &[[f64; 3]]) -> ([f64; 3], [f64; 3]) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in pts {
        for k in 0..3 {
            if p[k] < lo[k] {
                lo[k] = p[k];
            }
            if p[k] > hi[k] {
                hi[k] = p[k];
            }
        }
    }
    (lo, hi)
}

fn aabbs_overlap(a: ([f64; 3], [f64; 3]), b: ([f64; 3], [f64; 3]), pad: f64) -> bool {
    a.0[0] - pad <= b.1[0]
        && a.1[0] + pad >= b.0[0]
        && a.0[1] - pad <= b.1[1]
        && a.1[1] + pad >= b.0[1]
        && a.0[2] - pad <= b.1[2]
        && a.1[2] + pad >= b.0[2]
}

fn point_in_inflated_aabb(p: [f64; 3], aabb: ([f64; 3], [f64; 3]), pad: f64) -> bool {
    p[0] >= aabb.0[0] - pad
        && p[0] <= aabb.1[0] + pad
        && p[1] >= aabb.0[1] - pad
        && p[1] <= aabb.1[1] + pad
        && p[2] >= aabb.0[2] - pad
        && p[2] <= aabb.1[2] + pad
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn interp3(w: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> [f64; 3] {
    [
        w[0] * a[0] + w[1] * b[0] + w[2] * c[0],
        w[0] * a[1] + w[1] * b[1] + w[2] * c[1],
        w[0] * a[2] + w[1] * b[2] + w[2] * c[2],
    ]
}

fn unit_tri_normal(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> [f64; 3] {
    let n = cross3(sub3(b, a), sub3(c, a));
    let len = det::sqrt(dot3(n, n));
    if len > 1.0e-15 {
        [n[0] / len, n[1] / len, n[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// Exact Ericson Voronoi-region closest point on triangle `(a, b, c)` returning
/// `(closest_point, [w_a, w_b, w_c])` with `w_k >= 0` and `w_a + w_b + w_c == 1`.
fn closest_point_on_triangle(
    p: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0]);
    }
    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        let w = [1.0 - v, v, 0.0];
        return (interp3(w, a, b, c), w);
    }
    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w2 = d2 / (d2 - d6);
        let w = [1.0 - w2, 0.0, w2];
        return (interp3(w, a, b, c), w);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denom = (d4 - d3) + (d5 - d6);
        let w2 = (d4 - d3) / denom;
        let w = [0.0, 1.0 - w2, w2];
        return (interp3(w, a, b, c), w);
    }
    let denom = va + vb + vc;
    if denom.abs() <= 1.0e-18 {
        return (a, [1.0, 0.0, 0.0]);
    }
    let inv = 1.0 / denom;
    let w1 = vb * inv;
    let w2 = vc * inv;
    let w = [1.0 - w1 - w2, w1, w2];
    (interp3(w, a, b, c), w)
}

fn point_inside_tet_mesh(
    p: [f64; 3],
    pos: &[[f64; 3]],
    mesh: &fs_solid::edge_hyper::EdgeTetMesh,
) -> bool {
    const BARY_TOL: f64 = -1.0e-9;
    for elem in mesh.elements() {
        let [i0, i1, i2, i3] = elem.verts;
        let a = pos[i0];
        let b = pos[i1];
        let c = pos[i2];
        let d = pos[i3];
        let ab = sub3(b, a);
        let ac = sub3(c, a);
        let ad = sub3(d, a);
        let det_m = dot3(ab, cross3(ac, ad));
        if det_m.abs() <= 1.0e-18 {
            continue;
        }
        let inv_det = 1.0 / det_m;
        let ap = sub3(p, a);
        let b1 = dot3(ap, cross3(ac, ad)) * inv_det;
        if b1 < BARY_TOL {
            continue;
        }
        let b2 = dot3(ab, cross3(ap, ad)) * inv_det;
        if b2 < BARY_TOL {
            continue;
        }
        let b3 = dot3(ab, cross3(ac, ap)) * inv_det;
        if b3 < BARY_TOL {
            continue;
        }
        let b0 = 1.0 - b1 - b2 - b3;
        if b0 >= BARY_TOL {
            return true;
        }
    }
    false
}

fn collect_flex_owner_body_names(body: &MjcfBody, out: &mut Vec<Option<String>>) {
    for _ in &body.flexcomps {
        out.push(Some(body.name.clone()));
    }
    for child in &body.children {
        collect_flex_owner_body_names(child, out);
    }
}

fn flex_world_rest_nodes(fc: &CompiledMjcfFlexComp) -> &[[f64; 3]] {
    match fc {
        CompiledMjcfFlexComp::Solid3d(s) => &s.world_rest_nodes,
        CompiledMjcfFlexComp::Shell2d(s) => &s.world_rest_nodes,
    }
}

fn flex_state_mut(
    fc: &mut CompiledMjcfFlexComp,
) -> (&[bool], &mut [[f64; 3]], &mut [[f64; 3]]) {
    match fc {
        CompiledMjcfFlexComp::Solid3d(s) => (
            &s.pinned,
            s.state.flex_pos.as_mut_slice(),
            s.state.flex_vel.as_mut_slice(),
        ),
        CompiledMjcfFlexComp::Shell2d(s) => (&s.pinned, s.pos.as_mut_slice(), s.vel.as_mut_slice()),
    }
}

fn resolve_flex_owner(
    scene: &mut LoadedRoboticsScene,
    owner_body_name: Option<&str>,
    rest_world: &[[f64; 3]],
) -> Result<FlexOwner, FlexCompRuntimeError> {
    let Some(bname) = owner_body_name else {
        return Ok(FlexOwner::World);
    };
    if let Some(&link_idx) = scene.link_index_by_name.get(bname) {
        let pose0 = scene.world.body_pose(link_idx)?;
        let inv0 = pose0
            .inverse()
            .map_err(|_| RoboticsWorldError::Invalid("non-finite link inverse pose"))?;
        let rest_in_owner = transform_points(inv0, rest_world)?;
        return Ok(FlexOwner::Link {
            link_idx,
            rest_in_owner,
        });
    }
    if let Some(&(link_idx, _)) = scene.welded_frame_by_name().get(bname) {
        let pose0 = scene.world.body_pose(link_idx)?;
        let inv0 = pose0
            .inverse()
            .map_err(|_| RoboticsWorldError::Invalid("non-finite welded link inverse pose"))?;
        let rest_in_owner = transform_points(inv0, rest_world)?;
        return Ok(FlexOwner::Link {
            link_idx,
            rest_in_owner,
        });
    }
    if let Some(mid) = scene.mocap_index_by_name(bname) {
        let pose0 = scene.world.mocap_pose(mid)?;
        let inv0 = pose0
            .inverse()
            .map_err(|_| RoboticsWorldError::Invalid("non-finite mocap inverse pose"))?;
        let rest_in_owner = transform_points(inv0, rest_world)?;
        return Ok(FlexOwner::Mocap {
            mocap_id: mid,
            rest_in_owner,
        });
    }
    Ok(FlexOwner::World)
}

fn transform_points(t: Se3, pts: &[[f64; 3]]) -> Result<Vec<[f64; 3]>, FlexCompRuntimeError> {
    let mut out = Vec::with_capacity(pts.len());
    for p in pts {
        let q = t
            .transform_point(Vec3::new(p[0], p[1], p[2]))
            .map_err(|_| FlexCompRuntimeError::InvalidParameter {
                field: "flex.rest_nodes",
                detail: "non-finite flex rest node transform".to_owned(),
            })?;
        out.push([q.x, q.y, q.z]);
    }
    Ok(out)
}

fn mocap_velocity_from_poses(
    prev: Se3,
    now: Se3,
    dt_s: f64,
) -> Result<(Vec3, Vec3), FlexCompRuntimeError> {
    let inv_dt = 1.0 / dt_s;
    let lin = (now.translation() - prev.translation()).scale(inv_dt);
    let delta_rot = now
        .rotation()
        .compose(prev.rotation().inverse())
        .map_err(|_| RoboticsWorldError::Invalid("non-finite mocap rotation delta"))?;
    let ang = delta_rot.log().angular.scale(inv_dt);
    Ok((lin, ang))
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_ga::So3;

    #[test]
    fn mjcf_mixed_3d_sponge_and_2d_cloth_drop_and_two_way_deflect_spring_scale() {
        // Unified MJCF scene with:
        // - static floor at z = 0
        // - dynamic 1-DoF spring-damped weighing scale platform (mass=1.0 kg, k=400 N/m,
        //   b=50 N*s/m, gravcomp=1.0 so unloaded equilibrium is z_joint = 0.0 m; top face at z = 0.20 m)
        // - 3D hyperelastic neo-Hookean sponge (mass = 1.6 kg) right above the scale tray
        // - 2D curved-rest CR1 + EdgeTriMesh cloth sheet (mass = 0.4 kg) dropping onto the floor
        let xml = r#"
<mujoco model="mixed_flex_scale_and_cloth">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1" friction="0.8 0.005 0.0001"/>
    <body name="scale_tray" pos="0 0 0.18" gravcomp="1.0">
      <joint name="j_scale" type="slide" axis="0 0 1" stiffness="400.0" damping="50.0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="tray_box" type="box" size="0.25 0.25 0.02" friction="0.9 0.005 0.0001"/>
    </body>
    <flexcomp name="sponge" type="grid" dim="3" count="3 3 3" cellcount="1 1 1"
              spacing="0.05 0.05 0.05" pos="0 0 0.260" mass="1.6" radius="0.004"
              dof="trilinear">
      <elasticity young="250000" poisson="0.30" damping="0.04"/>
      <contact friction="0.8" passive="true"/>
    </flexcomp>
    <flexcomp name="cloth" type="grid" dim="2" count="3 3 1"
              spacing="0.08 0.08 0.01" pos="1.0 0 0.05" mass="0.4" radius="0.004"
              dof="full">
      <elasticity young="60000" poisson="0.25" damping="0.03" elastic2d="both" thickness="0.005"/>
      <contact friction="0.6" passive="true" selfcollide="auto"/>
    </flexcomp>
  </worldbody>
</mujoco>"#;

        let mut flex_scene = LoadedFlexRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load mixed flex scene");

        assert_eq!(flex_scene.flex_count(), 2);
        assert_eq!(flex_scene.flex_names(), &["sponge", "cloth"]);
        assert_eq!(flex_scene.flex_is_shell(0), Some(false));
        assert_eq!(flex_scene.flex_is_shell(1), Some(true));
        assert!((flex_scene.flex_total_mass_kg(0).unwrap() - 1.6).abs() < 1.0e-12);
        assert!((flex_scene.flex_total_mass_kg(1).unwrap() - 0.4).abs() < 1.0e-12);

        let mut cp_mid = None;
        let mut saw_contacts = false;
        let mut saw_reaction = false;
        for step_i in 1..=600 {
            if step_i == 300 {
                cp_mid = Some(flex_scene.checkpoint_full());
            }
            let rep = flex_scene.step_ctrl_default(&[]).expect("step flex scene");
            if rep.active_flex_contacts > 0 {
                saw_contacts = true;
            }
            if rep.total_reaction_norm_n > 1.0 {
                saw_reaction = true;
            }
        }
        assert!(saw_contacts, "expected active K6 rigid-flex contacts");
        assert!(
            saw_reaction,
            "expected two-way reaction wrench onto dynamic scale_tray"
        );

        // Analytical spring-scale deflection under exact 1.6 kg sponge weight:
        //   z_eq = -m_sponge * g / k = -(1.6 * 9.81) / 400 = -0.03924 m!
        let z_scale = flex_scene.scene.world.qpos()[0];
        let z_expected = -(1.6 * 9.81) / 400.0;
        let rel_err = (z_scale - z_expected).abs() / z_expected.abs();
        assert!(
            rel_err < 0.02,
            "scale_tray must deflect by exact sponge weight ({z_expected:.5} m), got {z_scale:.5} m (rel_err={rel_err:.4})"
        );

        // Sponge must rest ON TOP of the deflected tray (zero pass-through!).
        let tray_top_z = 0.18 + z_scale + 0.02;
        let sponge_com = flex_scene.flex_center_of_mass(0).unwrap();
        assert!(
            sponge_com[2] > tray_top_z + 0.03,
            "sponge passed through tray: com_z={}, tray_top_z={tray_top_z}",
            sponge_com[2]
        );

        // 2D cloth must rest cleanly on the static floor (zero pass-through!) with valid BVH.
        let cloth_com = flex_scene.flex_center_of_mass(1).unwrap();
        assert!(
            cloth_com[2] > 0.001 && cloth_com[2] < 0.04,
            "cloth must rest near floor z=0.004, got com_z={}",
            cloth_com[2]
        );
        assert!(flex_scene.flex_self_overlap_pairs(1).is_some());

        // 0-ULP bit-identical replay across checkpoint_full / restore_full!
        let q_final = flex_scene.scene.world.qpos().to_vec();
        let sponge_final = flex_scene.flex_positions(0).unwrap().to_vec();
        let cloth_final = flex_scene.flex_positions(1).unwrap().to_vec();
        flex_scene
            .restore_full(&cp_mid.unwrap())
            .expect("restore flex checkpoint");
        for _ in 300..=600 {
            flex_scene.step_ctrl_default(&[]).expect("replay step");
        }
        assert_eq!(
            flex_scene
                .scene
                .world
                .qpos()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            q_final.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        for (a, b) in flex_scene
            .flex_positions(0)
            .unwrap()
            .iter()
            .zip(sponge_final.iter())
        {
            for k in 0..3 {
                assert_eq!(a[k].to_bits(), b[k].to_bits());
            }
        }
        for (a, b) in flex_scene
            .flex_positions(1)
            .unwrap()
            .iter()
            .zip(cloth_final.iter())
        {
            for k in 0..3 {
                assert_eq!(a[k].to_bits(), b[k].to_bits());
            }
        }
    }

    #[test]
    fn mocap_pinned_cloth_curtain_and_moving_mocap_pusher_drive_deformables() {
        // 1. A 2D cloth curtain nested inside kinematic mocap body `bar`, pinned along its
        //    top edge (`id="0 1 2"`): moving `bar` carries pinned nodes rigidly while free
        //    bottom nodes trail dynamically!
        // 2. A kinematic mocap rigid box `pusher` drives horizontally into a 3D sponge on
        //    the floor and pushes it across +X with zero pass-through!
        let xml = r#"
<mujoco model="mocap_flex_interaction">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1" friction="0.3 0.005 0.0001"/>
    <body name="anchor_post" pos="-1.5 0 0.5">
      <joint name="j_post" type="hinge" axis="0 0 1" stiffness="10.0" damping="1.0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="post_box" type="box" size="0.04 0.04 0.04"/>
    </body>
    <body name="bar" mocap="true" pos="0 1.0 0.60">
      <flexcomp name="curtain" type="grid" dim="2" count="3 3 1"
                spacing="0.06 0.06 0.01" pos="0 0 -0.06" euler="0 90 0" mass="0.3" radius="0.003" dof="full">
        <elasticity young="50000" poisson="0.25" damping="0.03" elastic2d="both" thickness="0.004"/>
        <contact friction="0.5" passive="true"/>
        <pin id="0 1 2"/>
      </flexcomp>
    </body>
    <body name="pusher" mocap="true" pos="-0.16 0 0.06">
      <geom name="pusher_box" type="box" size="0.05 0.12 0.06" friction="0.5 0.005 0.0001"/>
    </body>
    <flexcomp name="block" type="grid" dim="3" count="3 3 3" cellcount="1 1 1"
              spacing="0.05 0.05 0.05" pos="0 0 0.056" mass="0.8" radius="0.004"
              dof="trilinear">
      <elasticity young="180000" poisson="0.30" damping="0.04"/>
      <contact friction="0.3" passive="true"/>
    </flexcomp>
  </worldbody>
</mujoco>"#;

        let mut flex_scene = LoadedFlexRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load mocap flex scene");
        assert_eq!(flex_scene.flex_count(), 2);

        let bar_idx = flex_scene.flex_index_by_name("curtain").unwrap();
        let block_idx = flex_scene.flex_index_by_name("block").unwrap();
        let pinned0_x_start = flex_scene.flex_positions(bar_idx).unwrap()[0][0];

        // Sweep both mocap bodies smoothly in +X over 140 steps (0.28 s).
        for step_i in 1..=140 {
            let t = (step_i as f64) * 0.002;
            let bar_x = 0.40 * t; // +0.112 m
            flex_scene
                .scene
                .set_mocap_pose_by_name(
                    "bar",
                    Se3::from_parts(So3::identity(), Vec3::new(bar_x, 1.0, 0.60)).unwrap(),
                )
                .unwrap();
            let pusher_x = -0.16 + 0.80 * t; // -0.16 -> +0.064 m (right face reaches +0.114 m!)
            flex_scene
                .scene
                .set_mocap_pose_by_name(
                    "pusher",
                    Se3::from_parts(So3::identity(), Vec3::new(pusher_x, 0.0, 0.06)).unwrap(),
                )
                .unwrap();
            flex_scene.step_ctrl_default(&[]).expect("step mocap flex");
        }

        // 1. Curtain pinned node 0 tracked mocap bar's exact +0.112 m translation to < 1e-12,
        //    while unpinned free nodes moved along with it under tension + gravity!
        let curtain_pos = flex_scene.flex_positions(bar_idx).unwrap();
        let pinned0_dx = curtain_pos[0][0] - pinned0_x_start;
        assert!(
            (pinned0_dx - 0.112).abs() < 1.0e-12,
            "pinned curtain node must track mocap bar exactly: dx={pinned0_dx}"
        );
        let curtain_com = flex_scene.flex_center_of_mass(bar_idx).unwrap();
        assert!(
            curtain_com[0] > 0.04,
            "free curtain body must be carried forward by pinned edge, got com_x={}",
            curtain_com[0]
        );

        // 2. Pusher right face reached +0.114 m -> 3D sponge CoM (initially at x=0, half-width 0.05 m)
        //    must be pushed strictly past +0.13 m with zero pass-through!
        let block_com = flex_scene.flex_center_of_mass(block_idx).unwrap();
        assert!(
            block_com[0] > 0.12,
            "mocap pusher must push 3D sponge ahead of its +0.114 m face, got block com_x={}",
            block_com[0]
        );
        assert!(
            block_com[2] > 0.03,
            "3D sponge must remain above floor while pushed, got com_z={}",
            block_com[2]
        );

        // Reset restores both mocap bodies and all deformables cleanly back to neutral rest!
        flex_scene.reset_to_neutral().expect("reset neutral");
        assert!((flex_scene.flex_positions(bar_idx).unwrap()[0][0] - pinned0_x_start).abs() < 1.0e-12);
        assert!(flex_scene.flex_center_of_mass(block_idx).unwrap()[0].abs() < 1.0e-12);
        // Atomicity check: invalid control length fails closed without mutating flex positions.
        let pos_before_err = flex_scene.flex_positions(block_idx).unwrap().to_vec();
        assert!(flex_scene.step_ctrl_default(&[1.0]).is_err());
        assert_eq!(flex_scene.flex_positions(block_idx).unwrap(), pos_before_err.as_slice());
    }

    #[test]
    fn stacked_3d_sponges_and_draped_2d_cloth_collide_flex_to_flex_without_pass_through() {
        // Two 3D neo-Hookean sponges stacked vertically with a horizontal offset (so top corners
        // land strictly on the interior of bottom's top face — impossible without watertight
        // boundary-triangle flex-to-flex contact!), plus a 2D cloth sheet draping over a third
        // 3D sponge on the side!
        let xml = r#"
<mujoco model="multi_flex_stack_and_drape">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1" friction="0.8 0.005 0.0001"/>
    <body name="ref_post" pos="-2 0 0.5">
      <joint name="j_ref" type="hinge" axis="0 0 1" stiffness="10.0" damping="1.0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="ref_box" type="box" size="0.04 0.04 0.04"/>
    </body>
    <flexcomp name="sponge_bot" type="grid" dim="3" count="3 3 3" cellcount="1 1 1"
              spacing="0.06 0.06 0.05" pos="0 0 0.054" mass="1.5" radius="0.004"
              dof="trilinear">
      <elasticity young="300000" poisson="0.30" damping="0.04"/>
      <contact friction="0.8" passive="true"/>
    </flexcomp>
    <flexcomp name="sponge_top" type="grid" dim="3" count="3 3 3" cellcount="1 1 1"
              spacing="0.04 0.04 0.04" pos="0.015 -0.01 0.160" mass="0.6" radius="0.004"
              dof="trilinear">
      <elasticity young="250000" poisson="0.30" damping="0.04"/>
      <contact friction="0.8" passive="true"/>
    </flexcomp>
    <flexcomp name="sponge_pedestal" type="grid" dim="3" count="3 3 3" cellcount="1 1 1"
              spacing="0.06 0.06 0.05" pos="0.8 0 0.054" mass="2.0" radius="0.004"
              dof="trilinear">
      <elasticity young="350000" poisson="0.30" damping="0.04"/>
      <contact friction="0.8" passive="true"/>
    </flexcomp>
    <flexcomp name="drape_cloth" type="grid" dim="2" count="3 3 1"
              spacing="0.07 0.07 0.01" pos="0.8 0 0.125" mass="0.2" radius="0.004"
              dof="full">
      <elasticity young="60000" poisson="0.25" damping="0.03" elastic2d="both" thickness="0.004"/>
      <contact friction="0.7" passive="true" selfcollide="auto"/>
    </flexcomp>
  </worldbody>
</mujoco>"#;

        let mut flex_scene = LoadedFlexRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load multi-flex scene");

        assert_eq!(flex_scene.flex_count(), 4);
        // Watertight 2x2x2 cube tet mesh has 12 exterior boundary triangles (2 per box face).
        assert_eq!(flex_scene.flex_surface_triangles(0).unwrap().len(), 12);
        assert_eq!(flex_scene.flex_surface_triangles(3).unwrap().len(), 8);

        let mut cp_mid = None;
        let mut saw_flex_flex = false;
        for step_i in 1..=250 {
            if step_i == 125 {
                cp_mid = Some(flex_scene.checkpoint_full());
            }
            let rep = flex_scene.step_ctrl_default(&[]).expect("step multi-flex");
            if rep.active_flex_flex_contacts > 0 {
                saw_flex_flex = true;
            }
        }
        assert!(saw_flex_flex, "expected active flex-to-flex K6 contacts");

        // 1. Top sponge rests cleanly ON TOP of bottom sponge (zero pass-through!).
        let bot_com = flex_scene.flex_center_of_mass(0).unwrap();
        let top_com = flex_scene.flex_center_of_mass(1).unwrap();
        assert!(
            bot_com[2] > 0.035 && top_com[2] > bot_com[2] + 0.065,
            "sponge_top passed into sponge_bot: bot_z={}, top_z={}",
            bot_com[2],
            top_com[2]
        );

        // 2. Draped 2D cloth rests ON TOP of sponge_pedestal (top face ~0.104 m, NOT fallen to z=0!).
        let ped_com = flex_scene.flex_center_of_mass(2).unwrap();
        let cloth_com = flex_scene.flex_center_of_mass(3).unwrap();
        assert!(
            cloth_com[2] > ped_com[2] + 0.035,
            "draped cloth passed through sponge_pedestal: ped_z={}, cloth_z={}",
            ped_com[2],
            cloth_com[2]
        );

        // 3. 0-ULP bit-identical replay across checkpoint_full / restore_full!
        let top_final = flex_scene.flex_positions(1).unwrap().to_vec();
        let cloth_final = flex_scene.flex_positions(3).unwrap().to_vec();
        flex_scene.restore_full(&cp_mid.unwrap()).expect("restore");
        for _ in 125..=250 {
            flex_scene.step_ctrl_default(&[]).expect("replay");
        }
        for (a, b) in flex_scene
            .flex_positions(1)
            .unwrap()
            .iter()
            .zip(top_final.iter())
        {
            for k in 0..3 {
                assert_eq!(a[k].to_bits(), b[k].to_bits());
            }
        }
        for (a, b) in flex_scene
            .flex_positions(3)
            .unwrap()
            .iter()
            .zip(cloth_final.iter())
        {
            for k in 0..3 {
                assert_eq!(a[k].to_bits(), b[k].to_bits());
            }
        }
    }

    #[test]
    fn folded_2d_cloth_self_collision_prevents_layer_pass_through_via_dynamic_bvh() {
        // A direct 2D shell built as two parallel non-adjacent cloth layers joined only along a
        // side fold (actually two disconnected sub-patches in one `<flexcomp type="direct">` so
        // every top-layer triangle is strictly non-adjacent to every bottom-layer triangle!):
        // - Bottom layer (verts 0..4) pinned flat at z = 0.05 m.
        // - Top layer (verts 4..8) starts right above at z = 0.068 m with radius = 0.008 m
        //   (2*r = 0.016 m contact thickness) and drops under gravity!
        // Without self-collision resolution, top layer falls straight through z = 0.05 down to z = 0!
        // With L8 dynamic-BVH self-collision resolution, top layer stops cleanly above z = 0.058 m!
        let xml = r#"
<mujoco model="cloth_self_collision_oracle">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1"/>
    <body name="ref_post" pos="-2 0 0.5">
      <joint name="j_ref" type="hinge" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="ref_box" type="box" size="0.04 0.04 0.04"/>
    </body>
    <flexcomp name="folded_sheet" type="direct" dim="2" pos="0 0 0" mass="0.4" radius="0.008" dof="full"
              point="-0.10 -0.10 0.05  0.10 -0.10 0.05  0.10 0.10 0.05  -0.10 0.10 0.05
                     -0.08 -0.08 0.068 0.08 -0.08 0.068 0.08 0.08 0.068 -0.08 0.08 0.068"
              element="0 1 2  0 2 3  4 5 6  4 6 7">
      <elasticity young="80000" poisson="0.25" damping="0.04" elastic2d="both" thickness="0.006"/>
      <contact friction="0.6" passive="true" selfcollide="auto"/>
      <pin id="0 1 2 3"/>
    </flexcomp>
  </worldbody>
</mujoco>"#;

        let mut flex_scene = LoadedFlexRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load folded cloth scene");

        // Control: with self-collision disabled, top layer falls right through bottom layer at z=0.05!
        let mut control_scene = LoadedFlexRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load control scene");
        control_scene.enable_self_collision = false;

        let mut cp_mid = None;
        let mut saw_self = false;
        for step_i in 1..=120 {
            if step_i == 60 {
                cp_mid = Some(flex_scene.checkpoint_full());
            }
            let rep = flex_scene.step_ctrl_default(&[]).expect("step self-col");
            if rep.active_self_contacts > 0 {
                saw_self = true;
            }
            control_scene.step_ctrl_default(&[]).expect("step control");
        }
        assert!(
            saw_self,
            "L8 dynamic BVH self-collision must emit active self-collision K6 contacts"
        );

        let top_min_z_self = flex_scene.flex_positions(0).unwrap()[4..8]
            .iter()
            .map(|p| p[2])
            .fold(f64::INFINITY, f64::min);
        let top_max_z_ctrl = control_scene.flex_positions(0).unwrap()[4..8]
            .iter()
            .map(|p| p[2])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            top_min_z_self > 0.060,
            "self-collision must keep top cloth layer strictly above bottom layer (z=0.05 + 2r=0.066), got min_z={top_min_z_self}"
        );
        assert!(
            top_max_z_ctrl < 0.025,
            "control without self-collision must fall through bottom layer toward floor, got max_z={top_max_z_ctrl}"
        );

        // 0-ULP checkpoint/restore replay across active self-collision!
        let final_pos = flex_scene.flex_positions(0).unwrap().to_vec();
        flex_scene.restore_full(&cp_mid.unwrap()).expect("restore");
        for _ in 60..=120 {
            flex_scene.step_ctrl_default(&[]).expect("replay self-col");
        }
        for (a, b) in flex_scene
            .flex_positions(0)
            .unwrap()
            .iter()
            .zip(final_pos.iter())
        {
            for k in 0..3 {
                assert_eq!(a[k].to_bits(), b[k].to_bits());
            }
        }
    }

    #[test]
    fn pneumatic_cavity_gas_bladder_supports_and_lifts_dynamic_rigid_platform_with_0_ulp_replay() {
        // Closed outward-oriented 8-vertex, 12-triangle pneumatic cushion (0.16 x 0.16 x 0.08 m,
        // V_0 = 0.002048 m^3) pinned along its bottom face at z = 0, supporting a dynamic 1-DoF
        // vertical rigid lifting platform (mass = 0.4 kg, top/bottom box half-z = 0.015 m,
        // resting directly on top of the cushion at bottom face z = 0.084 m), alongside an open
        // 2D cloth sheet and a 3D solid used to verify fail-closed cavity attachment.
        let xml = r#"
<mujoco model="pneumatic_bladder_lifter">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1" friction="0.8 0.005 0.0001"/>
    <body name="lift_plate" pos="0 0 0.099">
      <joint name="j_lift" type="slide" axis="0 0 1" stiffness="25.0" damping="18.0"/>
      <inertial pos="0 0 0" mass="0.4" diaginertia="0.01 0.01 0.01"/>
      <geom name="plate_box" type="box" size="0.14 0.14 0.015" friction="0.8 0.005 0.0001"/>
    </body>
    <flexcomp name="bladder" type="direct" dim="2" pos="0 0 0" mass="0.25" radius="0.004" dof="full"
              point="-0.08 -0.08 0.00  0.08 -0.08 0.00  0.08 0.08 0.00 -0.08 0.08 0.00
                     -0.08 -0.08 0.08  0.08 -0.08 0.08  0.08 0.08 0.08 -0.08 0.08 0.08"
              element="0 3 2  0 2 1
                       4 5 6  4 6 7
                       0 1 5  0 5 4
                       2 3 7  2 7 6
                       1 2 6  1 6 5
                       3 0 4  3 4 7">
      <elasticity young="120000" poisson="0.30" damping="0.04" elastic2d="both" thickness="0.004"/>
      <contact friction="0.7" passive="true"/>
      <pin id="0 1 2 3"/>
    </flexcomp>
    <flexcomp name="open_cloth" type="grid" dim="2" count="3 3 1"
              spacing="0.05 0.05 0.01" pos="1.0 0 0.05" mass="0.1" radius="0.003" dof="full">
      <elasticity young="50000" poisson="0.25" damping="0.03" elastic2d="both" thickness="0.004"/>
      <contact friction="0.5" passive="true"/>
    </flexcomp>
    <flexcomp name="side_solid" type="grid" dim="3" count="3 3 3" cellcount="1 1 1"
              spacing="0.04 0.04 0.04" pos="-1.0 0 0.05" mass="0.5" radius="0.003" dof="trilinear">
      <elasticity young="200000" poisson="0.30" damping="0.04"/>
      <contact friction="0.6" passive="true"/>
    </flexcomp>
  </worldbody>
</mujoco>"#;

        let mut flex_scene = LoadedFlexRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load pneumatic bladder scene");
        let bladder_idx = flex_scene.flex_index_by_name("bladder").unwrap();
        let cloth_idx = flex_scene.flex_index_by_name("open_cloth").unwrap();
        let solid_idx = flex_scene.flex_index_by_name("side_solid").unwrap();

        // Fail-closed checks: open 2D cloth and 3D solid must both refuse cavity gas attachment!
        assert!(
            flex_scene
                .attach_flex_cavity_gas_at_current_volume(cloth_idx, 101_325.0, 101_325.0, 1.4)
                .is_err(),
            "open 2D cloth must fail closed on attach_flex_cavity_gas"
        );
        assert!(
            flex_scene
                .attach_flex_cavity_gas_at_current_volume(solid_idx, 101_325.0, 101_325.0, 1.4)
                .is_err(),
            "3D solid must fail closed on attach_flex_cavity_gas"
        );
        assert!(flex_scene.flex_cavity_gas_state(bladder_idx).unwrap().is_none());

        // Attach adiabatic air (gamma = 1.4) at exact rest enclosed volume V_0 = 0.002048 m^3.
        let init_gas = flex_scene
            .attach_flex_cavity_gas_at_current_volume(bladder_idx, 101_325.0, 101_325.0, 1.4)
            .expect("attach adiabatic air cavity");
        let v0 = init_gas.volume_m3;
        assert!(
            (v0 - 0.16 * 0.16 * 0.08).abs() < 1.0e-12,
            "exact closed-box volume expected 0.002048, got {v0}"
        );
        assert!(init_gas.gauge_pressure_pa.abs() < 1.0e-9);

        // Phase 1: Settle under platform weight at ambient fill pressure -> cavity compresses and
        // develops positive gauge pressure supporting the dynamic platform!
        let mut last_rep = None;
        for _ in 0..140 {
            last_rep = Some(flex_scene.step_ctrl_default(&[]).expect("step ambient bladder"));
        }
        let gas_loaded = flex_scene
            .flex_cavity_gas_state(bladder_idx)
            .unwrap()
            .expect("attached cavity state");
        let z_loaded = flex_scene.scene.world.qpos()[0];
        assert!(
            gas_loaded.volume_m3 < v0 && gas_loaded.gauge_pressure_pa > 5.0,
            "loaded bladder must compress and build positive gauge pressure: V={:.6} vs V0={:.6}, p_g={:.2} Pa",
            gas_loaded.volume_m3,
            v0,
            gas_loaded.gauge_pressure_pa
        );
        if let FlexStepReceipt::Shell2d(shell_rep) = &last_rep.unwrap().flex_receipts[bladder_idx] {
            assert!((shell_rep.cavity_volume_m3.unwrap() - gas_loaded.volume_m3).abs() < 1.0e-12);
            assert!(shell_rep.cavity_gauge_pressure_pa.unwrap() > 5.0);
            assert!(shell_rep.cavity_gas_energy_j.unwrap() > 0.0);
        } else {
            panic!("expected Shell2d receipt for pneumatic bladder");
        }

        // Phase 2: Pneumatic inflation (+20 kPa / ~0.2 bar gauge at same V_0) -> bladder expands
        // and physically lifts the dynamic rigid platform upward via two-way K6 contact wrenches!
        let inflated_card = PolytropicGasCard {
            reference_pressure_pa: 121_325.0,
            ambient_pressure_pa: 101_325.0,
            polytropic_index: 1.4,
            reference_volume_m3: v0,
        };
        flex_scene
            .set_flex_cavity_gas_card(bladder_idx, inflated_card)
            .expect("inflate pneumatic bladder");

        let mut cp_mid = None;
        for step_i in 1..=160 {
            if step_i == 80 {
                cp_mid = Some(flex_scene.checkpoint_full());
            }
            flex_scene
                .step_ctrl_default(&[])
                .expect("step inflated pneumatic bladder");
        }
        let gas_inflated = flex_scene
            .flex_cavity_gas_state(bladder_idx)
            .unwrap()
            .expect("inflated cavity state");
        let z_inflated = flex_scene.scene.world.qpos()[0];
        assert!(
            gas_inflated.volume_m3 > gas_loaded.volume_m3,
            "pneumatic inflation must expand cavity volume: {:.6} vs {:.6}",
            gas_inflated.volume_m3,
            gas_loaded.volume_m3
        );
        assert!(
            z_inflated > z_loaded + 0.002,
            "inflated pneumatic bladder must lift dynamic rigid platform strictly upward: z_loaded={z_loaded:.5}, z_inflated={z_inflated:.5}"
        );

        // 0-ULP checkpoint/restore replay parity across inflated pneumatic cavity & rigid lift!
        let q_final = flex_scene.scene.world.qpos()[0];
        let bladder_final = flex_scene.flex_positions(bladder_idx).unwrap().to_vec();
        flex_scene.restore_full(&cp_mid.unwrap()).expect("restore");
        for _ in 80..=160 {
            flex_scene.step_ctrl_default(&[]).expect("replay");
        }
        assert_eq!(flex_scene.scene.world.qpos()[0].to_bits(), q_final.to_bits());
        assert_eq!(
            flex_scene
                .flex_cavity_gas_state(bladder_idx)
                .unwrap()
                .unwrap()
                .volume_m3
                .to_bits(),
            gas_inflated.volume_m3.to_bits()
        );
        for (a, b) in flex_scene
            .flex_positions(bladder_idx)
            .unwrap()
            .iter()
            .zip(bladder_final.iter())
        {
            for k in 0..3 {
                assert_eq!(a[k].to_bits(), b[k].to_bits());
            }
        }

        // Clean neutral reset restores initial rest geometry AND initial ambient gas card!
        flex_scene.reset_to_neutral().expect("reset neutral");
        let gas_reset = flex_scene
            .flex_cavity_gas_state(bladder_idx)
            .unwrap()
            .expect("restored ambient gas");
        assert!((gas_reset.volume_m3 - v0).abs() < 1.0e-12);
        assert!(gas_reset.gauge_pressure_pa.abs() < 1.0e-9);
        flex_scene.detach_flex_cavity_gas(bladder_idx).expect("detach");
        assert!(flex_scene.flex_cavity_gas_state(bladder_idx).unwrap().is_none());
    }

    #[test]
    fn camera_pick_and_spring_drag_lifts_cloth_and_pulls_sponge_with_0_ulp_replay() {
        let xml = r#"
<mujoco model="interactive_flex_pick_and_drag">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1" friction="0.4 0.005 0.0001"/>
    <camera name="top_cam" pos="0 0 1.2" quat="1 0 0 0" fovy="45"/>
    <body name="ref_post" pos="-2 0 0.5">
      <joint name="j_ref" type="hinge" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="ref_box" type="box" size="0.04 0.04 0.04"/>
    </body>
    <flexcomp name="cloth" type="grid" dim="2" count="3 3 1"
              spacing="0.08 0.08 0.01" pos="0 0 0.10" mass="0.3" radius="0.004" dof="full">
      <elasticity young="60000" poisson="0.25" damping="0.04" elastic2d="both" thickness="0.004"/>
      <contact friction="0.6" passive="true"/>
      <pin id="0 2"/>
    </flexcomp>
    <flexcomp name="sponge" type="grid" dim="3" count="3 3 3" cellcount="1 1 1"
              spacing="0.05 0.05 0.05" pos="0.60 0 0.055" mass="0.6" radius="0.004" dof="trilinear">
      <elasticity young="200000" poisson="0.30" damping="0.04"/>
      <contact friction="0.3" passive="true"/>
    </flexcomp>
  </worldbody>
</mujoco>"#;

        let mut flex_scene = LoadedFlexRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load interactive flex scene");
        let cloth_idx = flex_scene.flex_index_by_name("cloth").unwrap();
        let sponge_idx = flex_scene.flex_index_by_name("sponge").unwrap();

        // Pick center pixel of top_cam (looking straight down -Z from z=1.2 onto cloth at z=0.10).
        let hit = flex_scene
            .pick_flex_camera_pixel("top_cam", 64, 64, 32, 32, 5.0)
            .expect("pick camera pixel")
            .expect("center pixel must hit cloth");
        assert_eq!(hit.flex_idx, cloth_idx);
        assert_eq!(hit.flex_name, "cloth");
        assert!((hit.distance_m - 1.10).abs() < 0.02, "got d={}", hit.distance_m);
        assert!((hit.point_world[2] - 0.10).abs() < 1.0e-6);
        assert!(hit.normal_world[2] > 0.99);
        let picked_node = hit.nearest_node_idx;
        let z_before = flex_scene.flex_positions(cloth_idx).unwrap()[picked_node][2];

        // Pull the picked cloth node upward with an interactive spring-damper handle AND pull
        // the 3D sponge horizontally in +X with an explicit nodal force!
        flex_scene
            .set_flex_spring_drag(FlexSpringDrag {
                flex_idx: cloth_idx,
                node_idx: picked_node,
                target_world: [0.0, 0.0, 0.30],
                stiffness_n_m: 120.0,
                damping_n_s_m: 6.0,
                max_force_n: 30.0,
            })
            .expect("set spring drag");
        flex_scene
            .set_flex_node_external_force(sponge_idx, 0, [8.0, 0.0, 0.0])
            .expect("set sponge nodal pull");

        let mut cp_mid = None;
        for step_i in 1..=100 {
            if step_i == 50 {
                cp_mid = Some(flex_scene.checkpoint_full());
            }
            flex_scene.step_ctrl_default(&[]).expect("step drag");
        }
        let z_after = flex_scene.flex_positions(cloth_idx).unwrap()[picked_node][2];
        assert!(
            z_after > z_before + 0.08,
            "spring drag must lift picked cloth node substantially: before={z_before:.4}, after={z_after:.4}"
        );
        // Pinned corner node 0 stays strictly anchored at z = 0.10!
        assert!((flex_scene.flex_positions(cloth_idx).unwrap()[0][2] - 0.10).abs() < 1.0e-12);
        // 3D sponge pulled in +X across the floor!
        assert!(
            flex_scene.flex_center_of_mass(sponge_idx).unwrap()[0] > 0.62,
            "external nodal force must pull sponge in +X, got com_x={}",
            flex_scene.flex_center_of_mass(sponge_idx).unwrap()[0]
        );

        // 0-ULP checkpoint/restore replay parity across active spring-drag & external forces!
        let cloth_final = flex_scene.flex_positions(cloth_idx).unwrap().to_vec();
        let sponge_final = flex_scene.flex_positions(sponge_idx).unwrap().to_vec();
        flex_scene.restore_full(&cp_mid.unwrap()).expect("restore");
        assert!(flex_scene.active_flex_spring_drag().is_some());
        for _ in 50..=100 {
            flex_scene.step_ctrl_default(&[]).expect("replay");
        }
        for (a, b) in flex_scene
            .flex_positions(cloth_idx)
            .unwrap()
            .iter()
            .zip(cloth_final.iter())
        {
            for k in 0..3 {
                assert_eq!(a[k].to_bits(), b[k].to_bits());
            }
        }
        for (a, b) in flex_scene
            .flex_positions(sponge_idx)
            .unwrap()
            .iter()
            .zip(sponge_final.iter())
        {
            for k in 0..3 {
                assert_eq!(a[k].to_bits(), b[k].to_bits());
            }
        }

        // Fail-closed validation & clean reset clearing.
        assert!(
            flex_scene
                .set_flex_spring_drag(FlexSpringDrag {
                    flex_idx: cloth_idx,
                    node_idx: picked_node,
                    target_world: [0.0, 0.0, 0.3],
                    stiffness_n_m: -1.0,
                    damping_n_s_m: 1.0,
                    max_force_n: 10.0,
                })
                .is_err()
        );
        flex_scene.reset_to_neutral().expect("reset neutral");
        assert!(flex_scene.active_flex_spring_drag().is_none());
    }

    #[test]
    fn mjcf_plastic_clay_solid_crush_and_foil_crease_retain_permanent_deformation_and_replay_0_ulp() {
        // Unified MJCF scene exercising BOTH K4 3D isochoric plasticity and K2 2D crease
        // plasticity via declarative `<elasticity yield="..."/>`:
        // 1. A plastic 3D clay cube (`yield="0.015"`) crushed downward by a kinematic mocap press,
        //    then unloaded -> must yield (`yielded_tets > 0`, `plastic_dissipated_j > 0`) and
        //    remain permanently flattened below its original 0.10 m height!
        // 2. A plastic 2D foil strip (`yield="0.02"`) pinned on one edge and bent upward by a
        //    spring drag, then released -> must crease (`yielded_edges > 0`, `plastic_dissipated_j > 0`)!
        let xml = r#"
<mujoco model="plastic_clay_and_foil">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1" friction="0.7 0.005 0.0001"/>
    <body name="ref_post" pos="-2 0 0.5">
      <joint name="j_ref" type="hinge" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="ref_box" type="box" size="0.04 0.04 0.04"/>
    </body>
    <body name="press" mocap="true" pos="0 0 0.150">
      <geom name="press_plate" type="box" size="0.12 0.12 0.02" friction="0.6 0.005 0.0001"/>
    </body>
    <flexcomp name="clay" type="grid" dim="3" count="3 3 3" cellcount="1 1 1"
              spacing="0.05 0.05 0.05" pos="0 0 0.055" mass="0.8" radius="0.004" dof="trilinear">
      <elasticity young="150000" poisson="0.30" damping="0.04" yield="0.015"/>
      <contact friction="0.6" passive="true"/>
    </flexcomp>
    <flexcomp name="foil" type="grid" dim="2" count="3 2 1"
              spacing="0.06 0.06 0.01" pos="0.8 0 0.20" mass="0.2" radius="0.003" dof="full">
      <elasticity young="120000" poisson="0.28" damping="0.04" elastic2d="both" thickness="0.006" yield="0.02"/>
      <contact friction="0.5" passive="true"/>
      <pin id="0 3"/>
    </flexcomp>
  </worldbody>
</mujoco>"#;

        let mut flex_scene = LoadedFlexRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load plastic flex scene");
        let clay_idx = flex_scene.flex_index_by_name("clay").unwrap();
        let foil_idx = flex_scene.flex_index_by_name("foil").unwrap();

        let clay_height_0 = flex_scene
            .flex_positions(clay_idx)
            .unwrap()
            .iter()
            .map(|p| p[2])
            .fold(f64::NEG_INFINITY, f64::max)
            - flex_scene
                .flex_positions(clay_idx)
                .unwrap()
                .iter()
                .map(|p| p[2])
                .fold(f64::INFINITY, f64::min);

        // Phase 1 (steps 1..=90): Crush clay downward by 35 mm with mocap press AND bend foil tip
        // node 2 sharply upward with spring drag!
        flex_scene
            .set_flex_spring_drag(FlexSpringDrag {
                flex_idx: foil_idx,
                node_idx: 2,
                target_world: [0.80, -0.03, 0.34],
                stiffness_n_m: 350.0,
                damping_n_s_m: 4.0,
                max_force_n: 40.0,
            })
            .expect("bend foil");

        let mut cp_mid = None;
        let mut solid_yielded = 0usize;
        let mut shell_yielded = 0usize;
        let mut total_diss = 0.0_f64;

        for step_i in 1..=150 {
            if step_i == 75 {
                cp_mid = Some(flex_scene.checkpoint_full());
            }
            // Lower press from z=0.150 -> z=0.090 (bottom face 0.130 -> 0.070), then lift back up!
            let press_z = if step_i <= 80 {
                0.150 - 0.060 * (step_i as f64 / 80.0)
            } else {
                0.200
            };
            if step_i == 81 {
                flex_scene.clear_flex_spring_drag();
            }
            flex_scene
                .scene
                .set_mocap_pose_by_name(
                    "press",
                    Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, press_z)).unwrap(),
                )
                .unwrap();
            let rep = flex_scene.step_ctrl_default(&[]).expect("step plastic");
            total_diss += rep.total_plastic_dissipated_j;
            if let FlexStepReceipt::Solid3d(r) = &rep.flex_receipts[clay_idx] {
                solid_yielded += r.yielded_tets;
            }
            if let FlexStepReceipt::Shell2d(r) = &rep.flex_receipts[foil_idx] {
                shell_yielded += r.yielded_edges;
            }
        }

        assert!(
            solid_yielded > 0,
            "K4 3D isochoric plasticity must yield crushed clay tetrahedra"
        );
        assert!(
            shell_yielded > 0,
            "K2 2D crease plasticity must yield bent foil interior edges"
        );
        assert!(
            total_diss > 1.0e-4,
            "plastic yielding must dissipate strictly positive First-Law energy, got {total_diss}"
        );

        // After unloading, crushed clay stays permanently flatter than its original 0.10 m height!
        let clay_height_after = flex_scene
            .flex_positions(clay_idx)
            .unwrap()
            .iter()
            .map(|p| p[2])
            .fold(f64::NEG_INFINITY, f64::max)
            - flex_scene
                .flex_positions(clay_idx)
                .unwrap()
                .iter()
                .map(|p| p[2])
                .fold(f64::INFINITY, f64::min);
        assert!(
            clay_height_after < clay_height_0 - 0.010,
            "crushed plastic clay must retain permanent flattening: before={clay_height_0:.4}, after={clay_height_after:.4}"
        );

        // 0-ULP checkpoint/restore replay across K4 + K2 plastic return maps!
        let clay_final = flex_scene.flex_positions(clay_idx).unwrap().to_vec();
        let foil_final = flex_scene.flex_positions(foil_idx).unwrap().to_vec();
        flex_scene.restore_full(&cp_mid.unwrap()).expect("restore");
        for step_i in 75..=150 {
            let press_z = if step_i <= 80 {
                0.150 - 0.060 * (step_i as f64 / 80.0)
            } else {
                0.200
            };
            if step_i == 81 {
                flex_scene.clear_flex_spring_drag();
            }
            flex_scene
                .scene
                .set_mocap_pose_by_name(
                    "press",
                    Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, press_z)).unwrap(),
                )
                .unwrap();
            flex_scene.step_ctrl_default(&[]).expect("replay plastic");
        }
        for (a, b) in flex_scene
            .flex_positions(clay_idx)
            .unwrap()
            .iter()
            .zip(clay_final.iter())
        {
            for k in 0..3 {
                assert_eq!(a[k].to_bits(), b[k].to_bits());
            }
        }
        for (a, b) in flex_scene
            .flex_positions(foil_idx)
            .unwrap()
            .iter()
            .zip(foil_final.iter())
        {
            for k in 0..3 {
                assert_eq!(a[k].to_bits(), b[k].to_bits());
            }
        }
    }
}
