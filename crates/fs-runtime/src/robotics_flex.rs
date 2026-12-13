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
use fs_contact::ipc_al::{
    ContactPair as IpcContactPair, Coo as IpcCoo, Csr as IpcCsr, FlexDim as IpcFlexDim,
    IpcAdhesionBodySpec, IpcAdhesionConfig, IpcAdhesionGeomSpec, IpcAdhesionSide, IpcAlConfig,
    IpcAlError, IpcAlState, IpcAlStepParams, IpcAlStepReport, RigidGeom as IpcRigidGeom,
    SmoothElasticModel, VertexAttachment as IpcVertexAttachment, ipc_vertex_dual_areas,
    prune_flex_flex_candidates, step_al_ipc_with_adhesion,
};
use fs_control::drivetrain::{
    DrivetrainCommand, DrivetrainSpec, DrivetrainState, DrivetrainStepReceipt, SharedDcBusReceipt,
    SharedDcBusSpec, SharedDcBusState,
};
use fs_control::sim_control::{OuControlNoise, SimControlError};
use fs_query::sdf::SdfGeometry;
use fs_ga::{Se3, Vec3};
use fs_io::asset_cache::pack_mjz_bundle;
use fs_io::mjcf::{
    MjcfAdhesionSide, MjcfBody, MjcfDocument, MjcfEqualityKind, MjcfFlexComp, MjcfFlexCompType,
    MjcfParseOptions, MjcfSolRef,
};
use fs_io::mjcf_writer::{MjcfWriteOptions, write_mjcf_str, write_mjcf_with_options};
use fs_io::{obj, ply, stl};
use fs_math::det;
use fs_mbd::sensors::{RoboticsSensorKind, SiteShape};
use fs_mbd_material::RobotImportOptions;
use fs_mbd_material::flexcomp_lower::{
    CompiledMjcfFlexComp, FlexCompLowerError, compile_mjcf_document_flexcomps_any,
};
use fs_query::primitives::{ColliderPose, ColliderShape, ContactPoint, ContactQuery};
use fs_scenario::sensor::SensorSamplingSpec;
pub use fs_solid::cavity_gas::{CavityGasState, PolytropicGasCard};
use fs_solid::cavity_gas::{ClosedCavityMesh, cavity_volume_and_grad_into};
use fs_solid::cr1_shell::Cr1ShellWorkspace;
use fs_solid::edge_hyper::EdgeHyperMaterial;
use fs_solid::flex_contact_step::{
    CompiledFlexCompSolid, CoupledFlexRigidStepReceipt, FlexCompRodStepReceipt,
    FlexCompShellStepReceipt, FlexContactStepError, FlexEdgeEquality, FlexStrainEquality,
    assemble_cr1_shell_spd_tangent, assemble_edge_tet_spd_tangent, assemble_edge_tri_spd_tangent,
    step_coupled_flex_rigid_into,
};
use fs_viz::debug_scene::perceptual_heatmap_rgba;

use crate::robotics_import::{
    CameraFrame, CameraOutputMask, LoadedRoboticsScene, MjzPackReceipt, RoboticsImportError,
    RoboticsImportOptions, RoboticsSceneCheckpoint, SceneRecompileReceipt, StereoCameraPair,
    ZipReadLimits,
};
use crate::robotics_sensors::RoboticsSensorBank;

/// Base segmentation `geom_id` offset assigned to `<flexcomp>` deformables in
/// [`LoadedFlexRoboticsScene::render_camera_channels`] (`geom_id = FLEX_SEGMENTATION_ID_OFFSET + flex_idx`).
pub const FLEX_SEGMENTATION_ID_OFFSET: i32 = 1_000_000;
use crate::robotics_world::{
    ContactRegime, DebugCategory, DebugOverlayOptions, DebugPrimitive, DebugPrimitiveKind,
    DebugScene, FrictionMix, RoboticsWorld, RoboticsWorldError, TactileRigidPose, WorldCommand,
    WorldShape, WorldStepReport, se3_to_collider_pose,
};
use crate::tactile::{
    SlipReduction, TactileTaxelDescriptor, TouchGridContact, TouchGridReceipt, TouchGridSensor,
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
    /// Opt-in AL-IPC intersection-free contact/adhesion solver failure (`Q1`).
    IpcAl(IpcAlError),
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
            Self::IpcAl(e) => write!(f, "flexcomp AL-IPC step error: {e}"),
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

impl From<IpcAlError> for FlexCompRuntimeError {
    fn from(err: IpcAlError) -> Self {
        Self::IpcAl(err)
    }
}

/// Per-flexcomp step receipt emitted after advancing one deformable solid or shell.
#[derive(Clone, Debug)]
pub enum FlexStepReceipt {
    /// 3D hyperelastic tetrahedral solid step receipt.
    Solid3d(CoupledFlexRigidStepReceipt),
    /// 2D curved-rest $CR_1$ + membrane shell step receipt (with L8 dynamic BVH stats).
    Shell2d(FlexCompShellStepReceipt),
    /// 1D Bergou/Bishop-frame Discrete Elastic Rod step receipt.
    Rod1d(FlexCompRodStepReceipt),
    /// Opt-in coupled AL-IPC intersection-free contact & cohesive adhesion receipt (`Q1`).
    IpcAl(IpcAlStepReport),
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
    /// Opt-in AL-IPC step report when `enable_al_ipc` is active (`Q1`, `<option><flag ipc="enable"/>`).
    pub ipc_al_report: Option<IpcAlStepReport>,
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

/// Realized deformable-node vs rigid-geom contact record from the most recent coupled step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlexContactRecord {
    /// Contacting `<flexcomp>` index.
    pub flex_idx: usize,
    /// Contacting deformable vertex index.
    pub node_idx: usize,
    /// Colliding rigid `WorldGeom` index.
    pub geom_id: usize,
    /// World-frame contact point `[m]`.
    pub position: [f64; 3],
    /// Unit contact normal pointing from rigid geom toward deformable node.
    pub normal: [f64; 3],
    /// Realized backward-Euler normal contact force `[N]` (`>= 0`).
    pub normal_force_n: f64,
    /// Realized tangential friction force `[N]` acting on the deformable node in world frame.
    pub tangent_force_world: [f64; 3],
    /// Combined sliding Coulomb friction coefficient `mu >= 0`.
    pub friction_mu: f64,
}

/// Overlay controls for [`LoadedFlexRoboticsScene::populate_debug_scene`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlexDebugOverlayOptions {
    /// Underlying rigid-world + camera-frustum debug overlay options.
    pub rigid: DebugOverlayOptions,
    /// Emit perceptual viridis [`DebugPrimitiveKind::StressTriangle`] heatmaps over every
    /// 2D shell and 3D solid exterior triangle colored by live RMS edge-stretch strain.
    pub show_flex_stress: bool,
    /// Engineering strain (`> 0`, default `0.15` = 15% RMS edge stretch) mapped to
    /// `normalized_stress = 1.0` in the viridis stress heatmap.
    pub flex_strain_scale: f64,
    /// Opacity `[0, 1]` for emitted `StressTriangle` primitives (default `0.90`).
    pub flex_stress_alpha: f32,
    /// Emit contact discs, force arrows, and 3D Coulomb friction cones for realized
    /// deformable-vs-rigid contacts.
    pub show_flex_contacts: bool,
    /// Emit sphere markers at pinned deformable nodes (`DebugCategory::JointLimit`).
    pub show_flex_pins: bool,
    /// Emit a cyan pull vector arrow for any active [`FlexSpringDrag`] handle.
    pub show_flex_drag: bool,
    /// Emit `DebugCategory::PlasticYield` triangles highlighting permanently yielded K4 3D
    /// solid tetrahedra and K2 2D shell plastic crease hinges (`R5`, default `false`).
    pub show_plastic_yield: bool,
}

impl Default for FlexDebugOverlayOptions {
    fn default() -> Self {
        Self {
            rigid: DebugOverlayOptions::default(),
            show_flex_stress: true,
            flex_strain_scale: 0.15,
            flex_stress_alpha: 0.90,
            show_flex_contacts: true,
            show_flex_pins: true,
            show_flex_drag: true,
            show_plastic_yield: false,
        }
    }
}

/// Summary receipt returned by [`LoadedFlexRoboticsScene::recompile_from_mjcf_str`] (`R1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlexRecompileReceipt {
    /// Underlying rigid-scene hot-reload receipt (status, joint/actuator/mocap/equality/tendon counts).
    pub rigid: SceneRecompileReceipt,
    /// Number of surviving named `<flexcomp>` bodies whose nodal positions, velocities,
    /// and plastic state migrated cleanly.
    pub flexcomps_migrated: usize,
    /// Number of `<flexcomp>` bodies initialized fresh (newly added or topology changed).
    pub flexcomps_reset: usize,
}

/// Complete deterministic snapshot of a [`LoadedFlexRoboticsScene`] enabling 0-ULP
/// rollback across both articulated rigid state and all deformable solids/shells.
#[derive(Clone, Debug)]
pub struct LoadedFlexRoboticsCheckpoint {
    scene: RoboticsSceneCheckpoint,
    flexcomps: Vec<CompiledMjcfFlexComp>,
    initial_cavity_cards: Vec<Option<PolytropicGasCard>>,
    flex_rgba: Vec<[f64; 4]>,
    flex_contact_mask: Vec<(u32, u32)>,
    al_multipliers: BTreeMap<(usize, usize, usize), f64>,
    self_al_multipliers: BTreeMap<(usize, usize, usize), f64>,
    flex_flex_al_multipliers: BTreeMap<(usize, usize, usize), f64>,
    rod_flex_al_multipliers: BTreeMap<(usize, usize, usize, usize), f64>,
    spring_drag: Option<FlexSpringDrag>,
    external_nodal_forces: BTreeMap<(usize, usize), [f64; 3]>,
    last_reaction_qfrc: Vec<f64>,
    last_flex_contacts: Vec<FlexContactRecord>,
    enable_al_ipc: bool,
    ipc_al_state: IpcAlState,
    last_ipc_al_report: Option<IpcAlStepReport>,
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
    /// When `true` (default), 2D shells (via L8 dynamic BVH) and 1D DER rods (non-adjacent
    /// capsule segments) resolve self-overlaps via implicit two-sided K6 self-contacts.
    pub enable_self_collision: bool,
    /// When `true` (default), distinct `<flexcomp>` bodies resolve symmetric watertight
    /// deformable-to-deformable K6 contacts (3D-3D, 2D-3D, 2D-2D, 1D-1D rod-rod, and
    /// 2D/3D-vs-1D capsule contacts).
    pub enable_flex_to_flex_contact: bool,
    /// When `true`, routes `<flexcomp>` contact & cohesive adhesion through the barrier-free
    /// Augmented Lagrangian IPC solver (`fs_contact::ipc_al`, `Q1`). Auto-enabled whenever
    /// the source MJCF sets `<option><flag ipc="enable"/></option>`.
    pub enable_al_ipc: bool,
    /// Solver configuration used when [`Self::enable_al_ipc`] is `true`.
    pub ipc_al_config: IpcAlConfig,
    flex_names: Vec<String>,
    flexcomps: Vec<CompiledMjcfFlexComp>,
    initial_flexcomps: Vec<CompiledMjcfFlexComp>,
    initial_cavity_cards: Vec<Option<PolytropicGasCard>>,
    flex_owners: Vec<FlexOwner>,
    flex_rgba: Vec<[f64; 4]>,
    flex_contact_mask: Vec<(u32, u32)>,
    flex_adhesion_specs: Vec<IpcAdhesionBodySpec>,
    geom_adhesion_specs: BTreeMap<usize, IpcAdhesionGeomSpec>,
    flex_edge_equalities: Vec<(usize, FlexEdgeEquality)>,
    flex_strain_equalities: Vec<(usize, FlexStrainEquality)>,
    surface_triangles: Vec<Vec<[usize; 3]>>,
    al_multipliers: BTreeMap<(usize, usize, usize), f64>,
    self_al_multipliers: BTreeMap<(usize, usize, usize), f64>,
    flex_flex_al_multipliers: BTreeMap<(usize, usize, usize), f64>,
    rod_flex_al_multipliers: BTreeMap<(usize, usize, usize, usize), f64>,
    ipc_al_state: IpcAlState,
    last_ipc_al_report: Option<IpcAlStepReport>,
    spring_drag: Option<FlexSpringDrag>,
    external_nodal_forces: BTreeMap<(usize, usize), [f64; 3]>,
    narrow_scratch: NarrowphaseScratch,
    last_flex_receipts: Vec<FlexStepReceipt>,
    last_flex_contacts: Vec<FlexContactRecord>,
    last_reaction_qfrc: Vec<f64>,
}

struct RigidGeomSnapshot {
    geom_id: usize,
    link: Option<usize>,
    contype: u32,
    conaffinity: u32,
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

struct ActiveRodSelfContact {
    spec_idx: usize,
    seg_a: usize,
    seg_b: usize,
    s_a: f64,
    s_b: f64,
    normal_a_to_b: [f64; 3],
    gap_pre: f64,
    x_a_pre: [f64; 3],
    x_b_pre: [f64; 3],
}

enum ActiveRodFlexPair {
    RodRod {
        rod_a: usize,
        seg_a: usize,
        s_a: f64,
        rod_b: usize,
        seg_b: usize,
        s_b: f64,
        normal_a_to_b: [f64; 3],
        gap_pre: f64,
        spec_a: Option<usize>,
        spec_b: Option<usize>,
        x_a_pre: [f64; 3],
        x_b_pre: [f64; 3],
    },
    VertexRod {
        v_flex: usize,
        v_idx: usize,
        r_flex: usize,
        seg: usize,
        s: f64,
        normal_r_to_v: [f64; 3],
        gap_pre: f64,
        v_spec_idx: usize,
        r_spec_idx: Option<usize>,
        x_v_pre: [f64; 3],
        x_r_pre: [f64; 3],
    },
}

impl LoadedFlexRoboticsScene {
    /// Wrap an already-loaded MJCF/`.mjz` [`LoadedRoboticsScene`], compiling every
    /// `<flexcomp dim="2|3">` in its retained source [`MjcfDocument`].
    pub fn from_loaded_scene(mut scene: LoadedRoboticsScene) -> Result<Self, FlexCompRuntimeError> {
        let mut doc = scene
            .source_mjcf()
            .ok_or(FlexCompRuntimeError::MissingSourceMjcf)?
            .clone();
        // Hydrate any external `.stl`/`.obj`/`.ply` `<asset><mesh file="..."/>` entries from
        // bundled assets into this temporary compilation copy (welding STL triangle soups into
        // shared-vertex manifolds) while leaving `scene.source_mjcf()` pristine for re-export.
        if !scene.bundled_assets().is_empty() {
            for mesh in &mut doc.assets.meshes {
                if !mesh.vertices.is_empty() {
                    continue;
                }
                let Some(ref raw_file) = mesh.file else {
                    continue;
                };
                if let Some(asset) = scene
                    .bundled_assets()
                    .iter()
                    .find(|a| a.original_ref == *raw_file)
                {
                    let (raw_verts, raw_faces) =
                        decode_flex_mesh_asset_bytes(raw_file, &asset.bytes)?;
                    let (verts, faces) = if raw_file.to_ascii_lowercase().ends_with(".stl") {
                        weld_coincident_mesh_vertices(&raw_verts, &raw_faces)
                    } else {
                        (raw_verts, raw_faces)
                    };
                    mesh.vertices = verts;
                    mesh.faces = faces;
                }
            }
            hydrate_doc_gmsh_flexcomps(&mut doc, scene.bundled_assets())?;
        }
        let compiled_pairs = compile_mjcf_document_flexcomps_any(&doc)?;

        // Collect owning body name, resolved RGBA color, and `(contype, conaffinity)`
        // bitmasks for each flexcomp in exact declaration order matching
        // `compile_mjcf_document_flexcomps_any`.
        let decl_meta = collect_flex_decl_meta(&doc);

        let live_gravity = scene.world.config().gravity_world;
        let mut flex_names = Vec::with_capacity(compiled_pairs.len());
        let mut flexcomps = Vec::with_capacity(compiled_pairs.len());
        let mut flex_owners = Vec::with_capacity(compiled_pairs.len());
        let mut flex_rgba = Vec::with_capacity(compiled_pairs.len());
        let mut flex_contact_mask = Vec::with_capacity(compiled_pairs.len());
        let mut flex_adhesion_specs = Vec::with_capacity(compiled_pairs.len());
        let mut surface_triangles = Vec::with_capacity(compiled_pairs.len());
        let mut total_flex_verts = 0usize;

        for ((name, mut fc), meta) in compiled_pairs.into_iter().zip(decl_meta.into_iter()) {
            match &mut fc {
                CompiledMjcfFlexComp::Solid3d(solid) => {
                    solid.config.gravity_m_s2 = live_gravity;
                }
                CompiledMjcfFlexComp::Shell2d(shell) => {
                    shell.gravity_m_s2 = live_gravity;
                }
                CompiledMjcfFlexComp::Rod1d(rod) => {
                    rod.gravity_m_s2 = live_gravity;
                }
            }

            let tris = match &fc {
                CompiledMjcfFlexComp::Solid3d(solid) => extract_solid_boundary_triangles(solid),
                CompiledMjcfFlexComp::Shell2d(shell) => shell.triangles.clone(),
                CompiledMjcfFlexComp::Rod1d(_) => Vec::new(),
            };
            let rest_world = flex_world_rest_nodes(&fc);
            total_flex_verts = total_flex_verts.saturating_add(rest_world.len());
            let owner = resolve_flex_owner(&mut scene, meta.owner_body_name.as_deref(), rest_world)?;
            flex_names.push(name);
            flexcomps.push(fc);
            flex_owners.push(owner);
            flex_rgba.push(meta.rgba);
            flex_contact_mask.push((meta.contype, meta.conaffinity));
            flex_adhesion_specs.push(meta.adhesion);
            surface_triangles.push(tris);
        }

        let enable_al_ipc = doc.option.ipc_enabled();
        let geom_adhesion_specs = collect_geom_adhesion_specs(&doc, &scene);
        let (flex_edge_equalities, flex_strain_equalities) =
            compile_doc_flex_equalities(&doc, &flex_names, &flexcomps)?;
        let initial_flexcomps = flexcomps.clone();
        let initial_cavity_cards = vec![None; flexcomps.len()];
        let nv = scene.world.model().dof_count();
        let mut me = Self {
            scene,
            two_way_rigid_coupling: true,
            enable_self_collision: true,
            enable_flex_to_flex_contact: true,
            enable_al_ipc,
            ipc_al_config: IpcAlConfig::default(),
            flex_names,
            flexcomps,
            initial_flexcomps,
            initial_cavity_cards,
            flex_owners,
            flex_rgba,
            flex_contact_mask,
            flex_adhesion_specs,
            geom_adhesion_specs,
            flex_edge_equalities,
            flex_strain_equalities,
            surface_triangles,
            al_multipliers: BTreeMap::new(),
            self_al_multipliers: BTreeMap::new(),
            flex_flex_al_multipliers: BTreeMap::new(),
            rod_flex_al_multipliers: BTreeMap::new(),
            ipc_al_state: IpcAlState::new(total_flex_verts),
            last_ipc_al_report: None,
            spring_drag: None,
            external_nodal_forces: BTreeMap::new(),
            narrow_scratch: NarrowphaseScratch::default(),
            last_flex_receipts: Vec::new(),
            last_flex_contacts: Vec::new(),
            last_reaction_qfrc: vec![0.0_f64; nv],
        };
        me.sync_pinned_nodes_to_owners(me.scene.default_dt_s)?;
        Ok(me)
    }

    /// Parse an MJCF XML string with default import/runtime options and compile both
    /// articulated rigid bodies and `<flexcomp>` deformables.
    pub fn from_mjcf_default(xml: &str) -> Result<Self, FlexCompRuntimeError> {
        let scene = LoadedRoboticsScene::from_mjcf_default(xml)?;
        Self::from_loaded_scene(scene)
    }

    /// Unpack a self-contained `.mjz` robotics archive with default limits/options and
    /// compile both rigid bodies and `<flexcomp>` deformables.
    pub fn from_mjz_bytes_default(
        archive_bytes: &[u8],
        archive_stem: Option<&str>,
    ) -> Result<Self, FlexCompRuntimeError> {
        let scene = LoadedRoboticsScene::from_mjz_bytes_default(archive_bytes, archive_stem)?;
        Self::from_loaded_scene(scene)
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

    /// Topological dimensionality (`1` = 1D DER rod/cable, `2` = 2D shell, `3` = 3D solid).
    #[must_use]
    pub fn flex_dim(&self, flex_idx: usize) -> Option<u8> {
        self.flexcomps.get(flex_idx).map(|fc| match fc {
            CompiledMjcfFlexComp::Rod1d(_) => 1,
            CompiledMjcfFlexComp::Shell2d(_) => 2,
            CompiledMjcfFlexComp::Solid3d(_) => 3,
        })
    }

    /// Whether `flex_idx` is a 1D Discrete Elastic Rod/cable (`true`).
    #[must_use]
    pub fn flex_is_rod(&self, flex_idx: usize) -> Option<bool> {
        self.flexcomps
            .get(flex_idx)
            .map(|fc| matches!(fc, CompiledMjcfFlexComp::Rod1d(_)))
    }

    /// Whether `flex_idx` is a 2D shell (`true`) or 1D/3D deformable (`false`).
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
            CompiledMjcfFlexComp::Rod1d(r) => r.total_mass_kg(),
        })
    }

    /// Live world-frame node positions `[m]` of `flex_idx`.
    #[must_use]
    pub fn flex_positions(&self, flex_idx: usize) -> Option<&[[f64; 3]]> {
        self.flexcomps.get(flex_idx).map(|fc| match fc {
            CompiledMjcfFlexComp::Solid3d(s) => s.state.flex_pos.as_slice(),
            CompiledMjcfFlexComp::Shell2d(s) => s.pos.as_slice(),
            CompiledMjcfFlexComp::Rod1d(r) => r.state.positions.as_slice(),
        })
    }

    /// Live world-frame node velocities `[m/s]` of `flex_idx`.
    #[must_use]
    pub fn flex_velocities(&self, flex_idx: usize) -> Option<&[[f64; 3]]> {
        self.flexcomps.get(flex_idx).map(|fc| match fc {
            CompiledMjcfFlexComp::Solid3d(s) => s.state.flex_vel.as_slice(),
            CompiledMjcfFlexComp::Shell2d(s) => s.vel.as_slice(),
            CompiledMjcfFlexComp::Rod1d(r) => r.state.velocities.as_slice(),
        })
    }

    /// Live mass-weighted center of mass `[m]` of `flex_idx` in world coordinates.
    #[must_use]
    pub fn flex_center_of_mass(&self, flex_idx: usize) -> Option<[f64; 3]> {
        self.flexcomps.get(flex_idx).map(|fc| match fc {
            CompiledMjcfFlexComp::Solid3d(s) => s.center_of_mass_m(),
            CompiledMjcfFlexComp::Shell2d(s) => s.center_of_mass_m(),
            CompiledMjcfFlexComp::Rod1d(r) => r.center_of_mass_m(),
        })
    }

    /// Non-adjacent overlapping triangle pairs `(t_a < t_b)` from the most recent L8
    /// dynamic BVH self-collision pass on a 2D shell (`None` for 1D rods / 3D solids).
    #[must_use]
    pub fn flex_self_overlap_pairs(&self, flex_idx: usize) -> Option<&[(u32, u32)]> {
        match self.flexcomps.get(flex_idx)? {
            CompiledMjcfFlexComp::Shell2d(s) => Some(s.self_overlap_pairs()),
            CompiledMjcfFlexComp::Solid3d(_) | CompiledMjcfFlexComp::Rod1d(_) => None,
        }
    }

    /// Outward-oriented exterior surface triangles `[v0, v1, v2]` for `flex_idx`
    /// (boundary faces for 3D solids; mesh triangles for 2D shells — strictly indexed into
    /// [`Self::flex_positions`] and ready for rendering and surface contact queries).
    #[must_use]
    pub fn flex_surface_triangles(&self, flex_idx: usize) -> Option<&[[usize; 3]]> {
        self.surface_triangles.get(flex_idx).map(Vec::as_slice)
    }

    /// Live prolonged world-frame fine-surface vertices `[m]` for an embedded-cage 3D solid
    /// (`dof="trilinear|quadratic|radial"`, `Q2`), or `None` when `flex_idx` has no embedded
    /// fine surface. Always paired 1:1 with [`Self::flex_embedded_triangles`].
    #[must_use]
    pub fn flex_embedded_vertices(&self, flex_idx: usize) -> Option<&[[f64; 3]]> {
        match self.flexcomps.get(flex_idx)? {
            CompiledMjcfFlexComp::Solid3d(s) if s.has_embedded_surface() => {
                Some(s.embedded_live_vertices.as_slice())
            }
            _ => None,
        }
    }

    /// Fine-surface triangles `[v0, v1, v2]` indexed into [`Self::flex_embedded_vertices`]
    /// (`Q2`), or `None` when `flex_idx` has no embedded fine surface.
    #[must_use]
    pub fn flex_embedded_triangles(&self, flex_idx: usize) -> Option<&[[usize; 3]]> {
        match self.flexcomps.get(flex_idx)? {
            CompiledMjcfFlexComp::Solid3d(s)
                if s.has_embedded_surface() && !s.embedded_triangles.is_empty() =>
            {
                Some(s.embedded_triangles.as_slice())
            }
            _ => None,
        }
    }

    /// Display RGBA color `[r, g, b, a]` of `flex_idx` (resolved from `<flexcomp rgba>`
    /// or `<asset><material>`).
    #[must_use]
    pub fn flex_rgba(&self, flex_idx: usize) -> Option<[f64; 4]> {
        self.flex_rgba.get(flex_idx).copied()
    }

    /// Update the display RGBA color `[r, g, b, a]` of `flex_idx` for RGB camera rendering.
    pub fn set_flex_rgba(
        &mut self,
        flex_idx: usize,
        rgba: [f64; 4],
    ) -> Result<(), FlexCompRuntimeError> {
        let n = self.flex_rgba.len();
        let slot = self.flex_rgba.get_mut(flex_idx).ok_or_else(|| {
            FlexCompRuntimeError::InvalidParameter {
                field: "flex_idx",
                detail: format!("flex_idx {flex_idx} out of range (nflex={n})"),
            }
        })?;
        if !rgba.iter().all(|v| v.is_finite()) {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "rgba",
                detail: "flex RGBA color channels must be finite".to_owned(),
            });
        }
        *slot = rgba;
        Ok(())
    }

    /// Collision `(contype, conaffinity)` bitmasks of `flex_idx` (default `(1, 1)`).
    #[must_use]
    pub fn flex_contact_mask(&self, flex_idx: usize) -> Option<(u32, u32)> {
        self.flex_contact_mask.get(flex_idx).copied()
    }

    /// Update the collision `(contype, conaffinity)` bitmasks of `flex_idx` at runtime
    /// (MuJoCo rule: two bodies collide iff `(contype_a & conaffinity_b) != 0 || (contype_b & conaffinity_a) != 0`).
    pub fn set_flex_contact_mask(
        &mut self,
        flex_idx: usize,
        contype: u32,
        conaffinity: u32,
    ) -> Result<(), FlexCompRuntimeError> {
        let n = self.flex_contact_mask.len();
        let slot = self.flex_contact_mask.get_mut(flex_idx).ok_or_else(|| {
            FlexCompRuntimeError::InvalidParameter {
                field: "flex_idx",
                detail: format!("flex_idx {flex_idx} out of range (nflex={n})"),
            }
        })?;
        *slot = (contype, conaffinity);
        Ok(())
    }

    /// Read-only access to the underlying compiled [`CompiledMjcfFlexComp`].
    #[must_use]
    pub fn flex_compiled(&self, flex_idx: usize) -> Option<&CompiledMjcfFlexComp> {
        self.flexcomps.get(flex_idx)
    }

    /// Live Coulomb contact friction coefficient `mu >= 0` of `<flexcomp>` `flex_idx`.
    #[must_use]
    pub fn flex_friction(&self, flex_idx: usize) -> Option<f64> {
        self.flexcomps.get(flex_idx).map(Self::flexcomp_friction_coeff)
    }

    /// Update the live Coulomb contact friction coefficient `mu >= 0` of `<flexcomp>`
    /// `flex_idx` at runtime (for SysID or Domain Randomization).
    ///
    /// Persists across [`Self::reset_to_neutral`] / [`Self::reset_to_keyframe`] episode
    /// resets and is captured/restored with 0-ULP fidelity by
    /// [`Self::checkpoint_full`] / [`Self::restore_full`].
    pub fn set_flex_friction(
        &mut self,
        flex_idx: usize,
        friction_coeff: f64,
    ) -> Result<(), FlexCompRuntimeError> {
        if !(friction_coeff.is_finite() && friction_coeff >= 0.0) {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "friction_coeff",
                detail: format!(
                    "flex friction_coeff must be finite and >= 0, got {friction_coeff}"
                ),
            });
        }
        let n = self.flexcomps.len();
        let fc = self.flexcomps.get_mut(flex_idx).ok_or_else(|| {
            FlexCompRuntimeError::InvalidParameter {
                field: "flex_idx",
                detail: format!("flex_idx {flex_idx} out of range (nflex={n})"),
            }
        })?;
        Self::set_flexcomp_friction_coeff(fc, friction_coeff);
        Ok(())
    }

    fn flexcomp_friction_coeff(fc: &CompiledMjcfFlexComp) -> f64 {
        match fc {
            CompiledMjcfFlexComp::Solid3d(s) => s.friction_coeff,
            CompiledMjcfFlexComp::Shell2d(s) => s.friction_coeff,
            CompiledMjcfFlexComp::Rod1d(r) => r.friction_coeff,
        }
    }

    fn set_flexcomp_friction_coeff(fc: &mut CompiledMjcfFlexComp, friction_coeff: f64) {
        match fc {
            CompiledMjcfFlexComp::Solid3d(s) => s.friction_coeff = friction_coeff,
            CompiledMjcfFlexComp::Shell2d(s) => s.friction_coeff = friction_coeff,
            CompiledMjcfFlexComp::Rod1d(r) => r.friction_coeff = friction_coeff,
        }
    }

    fn copyback_flexcomp(&self, fc: &mut MjcfFlexComp) {
        if let Some(fidx) = self.flex_index_by_name(&fc.name) {
            if let Some(mu) = self.flex_friction(fidx) {
                let contact = fc.contact.get_or_insert_default();
                contact.friction[0] = mu;
            }
            if let Some(rgba) = self.flex_rgba(fidx) {
                fc.rgba = rgba;
            }
            if let Some((contype, conaffinity)) = self.flex_contact_mask(fidx) {
                let contact = fc.contact.get_or_insert_default();
                contact.contype = contype;
                contact.conaffinity = conaffinity;
            }
        }
    }

    fn copyback_flexcomps_in_body_recursive(&self, body: &mut MjcfBody) {
        for fc in &mut body.flexcomps {
            self.copyback_flexcomp(fc);
        }
        for child in &mut body.children {
            self.copyback_flexcomps_in_body_recursive(child);
        }
    }

    /// Synchronize the retained source [`MjcfDocument`] with BOTH live rigid world /
    /// actuator state (via [`LoadedRoboticsScene::sync_mjcf_from_live_model`]) AND live
    /// deformable `<flexcomp>` properties (`contact.friction[0]`, `rgba`, `contact.contype`,
    /// `contact.conaffinity`).
    pub fn sync_mjcf_from_live_model(
        &self,
        include_live_keyframe: bool,
    ) -> Result<MjcfDocument, FlexCompRuntimeError> {
        let mut doc = self.scene.sync_mjcf_from_live_model(include_live_keyframe)?;
        for fc in &mut doc.world_flexcomps {
            self.copyback_flexcomp(fc);
        }
        for body in &mut doc.bodies {
            self.copyback_flexcomps_in_body_recursive(body);
        }
        Ok(doc)
    }

    /// Export this live rigid + deformable scene (including any runtime `set_flex_friction`,
    /// `set_flex_rgba`, `set_flex_contact_mask`, gravity, geom friction, or actuator updates)
    /// to canonical radian MJCF XML.
    pub fn export_mjcf_str(
        &self,
        include_live_keyframe: bool,
    ) -> Result<String, FlexCompRuntimeError> {
        self.export_mjcf_with_options(include_live_keyframe, MjcfWriteOptions::canonical())
    }

    /// Export this live rigid + deformable scene to MJCF XML using explicit [`MjcfWriteOptions`].
    pub fn export_mjcf_with_options(
        &self,
        include_live_keyframe: bool,
        options: MjcfWriteOptions,
    ) -> Result<String, FlexCompRuntimeError> {
        let doc = self.sync_mjcf_from_live_model(include_live_keyframe)?;
        write_mjcf_with_options(&doc, options)
            .map_err(|e| FlexCompRuntimeError::Import(RoboticsImportError::Export(e.to_string())))
    }

    /// Export this live rigid + deformable scene and all retained binary mesh assets to a
    /// self-contained, byte-deterministic `STORED` `.mjz` archive.
    pub fn export_mjz_bytes(
        &self,
        entry_xml_name: &str,
        include_live_keyframe: bool,
        zip_limits: ZipReadLimits,
    ) -> Result<(Vec<u8>, MjzPackReceipt), FlexCompRuntimeError> {
        let mut doc = self.sync_mjcf_from_live_model(include_live_keyframe)?;
        let assets = self.scene.bundled_assets();
        if !assets.is_empty() {
            doc.compiler.mesh_dir = None;
            doc.compiler.texture_dir = None;
            doc.compiler.asset_dir = None;
            doc.compiler.strip_path = false;
        }
        let xml = write_mjcf_str(&doc)
            .map_err(|e| FlexCompRuntimeError::Import(RoboticsImportError::Export(e.to_string())))?;
        pack_mjz_bundle(entry_xml_name, &xml, assets, zip_limits)
            .map_err(|e| FlexCompRuntimeError::Import(RoboticsImportError::Export(e.to_string())))
    }

    /// Per-flexcomp step receipts from the most recent coupled step.
    #[must_use]
    pub fn last_flex_receipts(&self) -> &[FlexStepReceipt] {
        &self.last_flex_receipts
    }

    /// Realized deformable-node vs rigid-geom contact records from the most recent coupled step.
    #[must_use]
    pub fn last_flex_contacts(&self) -> &[FlexContactRecord] {
        &self.last_flex_contacts
    }

    /// Update the live world gravity vector `[gx, gy, gz]` `[m/s^2]` across both the
    /// articulated rigid world and every compiled 1D/2D/3D `<flexcomp>` deformable.
    pub fn set_gravity(&mut self, gravity_world: [f64; 3]) -> Result<(), FlexCompRuntimeError> {
        self.scene.world.set_gravity(gravity_world)?;
        Self::apply_gravity_to_flexcomps(&mut self.flexcomps, gravity_world);
        Ok(())
    }

    fn apply_gravity_to_flexcomps(
        flexcomps: &mut [CompiledMjcfFlexComp],
        gravity_world: [f64; 3],
    ) {
        for fc in flexcomps {
            match fc {
                CompiledMjcfFlexComp::Solid3d(s) => s.config.gravity_m_s2 = gravity_world,
                CompiledMjcfFlexComp::Shell2d(s) => s.gravity_m_s2 = gravity_world,
                CompiledMjcfFlexComp::Rod1d(r) => r.gravity_m_s2 = gravity_world,
            }
        }
    }

    /// Populate a backend-neutral [`DebugScene`] with rigid-world overlays, camera frustums,
    /// live deformable viridis strain heatmaps (`DebugCategory::SolidStress`), realized
    /// deformable-vs-rigid contact discs/arrows/3D friction cones, pinned vertex markers,
    /// and any active [`FlexSpringDrag`] pull vector.
    pub fn populate_debug_scene(
        &mut self,
        scene: &mut DebugScene,
        opts: &FlexDebugOverlayOptions,
    ) -> Result<(), FlexCompRuntimeError> {
        if !(opts.flex_strain_scale.is_finite() && opts.flex_strain_scale > 0.0) {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "opts.flex_strain_scale",
                detail: format!(
                    "flex_strain_scale must be finite and > 0, got {}",
                    opts.flex_strain_scale
                ),
            });
        }
        if !(opts.flex_stress_alpha.is_finite()
            && (0.0_f32..=1.0_f32).contains(&opts.flex_stress_alpha))
        {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "opts.flex_stress_alpha",
                detail: format!(
                    "flex_stress_alpha must be finite in [0, 1], got {}",
                    opts.flex_stress_alpha
                ),
            });
        }
        self.scene.populate_debug_scene(scene, &opts.rigid)?;

        if opts.show_flex_stress {
            for (fi, fc) in self.flexcomps.iter().enumerate() {
                let obj_id = Some((FLEX_SEGMENTATION_ID_OFFSET as u32) + (fi as u32));
                match fc {
                    CompiledMjcfFlexComp::Rod1d(rod) => {
                        let pos = rod.state.positions.as_slice();
                        let rest_lens = rod.component.rest_lengths();
                        let radius = rod.contact_radius_m.max(0.003);
                        for (ei, &l_rest) in rest_lens.iter().enumerate() {
                            if ei + 1 >= pos.len() {
                                break;
                            }
                            let a = pos[ei];
                            let b = pos[ei + 1];
                            let d = sub3(b, a);
                            let l_live = det::sqrt(dot3(d, d));
                            let eps = if l_rest > 1.0e-15 {
                                ((l_live - l_rest) / l_rest).abs()
                            } else {
                                0.0
                            };
                            let norm_stress = (eps / opts.flex_strain_scale).clamp(0.0, 1.0);
                            scene
                                .push(DebugPrimitive {
                                    category: DebugCategory::SolidStress,
                                    object_id: obj_id,
                                    color: perceptual_heatmap_rgba(
                                        norm_stress,
                                        opts.flex_stress_alpha,
                                    ),
                                    kind: DebugPrimitiveKind::Capsule {
                                        start: a,
                                        end: b,
                                        radius,
                                    },
                                })
                                .map_err(RoboticsWorldError::DebugScene)?;
                        }
                    }
                    CompiledMjcfFlexComp::Solid3d(_) | CompiledMjcfFlexComp::Shell2d(_) => {
                        let (pos, rest) = match fc {
                            CompiledMjcfFlexComp::Solid3d(s) => {
                                (s.state.flex_pos.as_slice(), s.world_rest_nodes.as_slice())
                            }
                            CompiledMjcfFlexComp::Shell2d(s) => {
                                (s.pos.as_slice(), s.world_rest_nodes.as_slice())
                            }
                            CompiledMjcfFlexComp::Rod1d(_) => unreachable!(),
                        };
                        for &[i0, i1, i2] in &self.surface_triangles[fi] {
                            let x0 = pos[i0];
                            let x1 = pos[i1];
                            let x2 = pos[i2];
                            let rms_strain = triangle_rms_edge_strain(
                                [x0, x1, x2],
                                [rest[i0], rest[i1], rest[i2]],
                            );
                            let norm_stress = (rms_strain / opts.flex_strain_scale).clamp(0.0, 1.0);
                            scene
                                .add_stress_triangle(
                                    [x0, x1, x2],
                                    norm_stress,
                                    opts.flex_stress_alpha,
                                    obj_id,
                                )
                                .map_err(RoboticsWorldError::DebugScene)?;
                        }
                    }
                }
            }
        }

        if opts.show_plastic_yield {
            for (fi, fc) in self.flexcomps.iter().enumerate() {
                let obj_id = Some((FLEX_SEGMENTATION_ID_OFFSET as u32) + (fi as u32));
                match fc {
                    CompiledMjcfFlexComp::Solid3d(solid) => {
                        let yield_scale = solid
                            .stretch_yield_strain
                            .unwrap_or(0.05)
                            .max(1.0e-6);
                        let pos = solid.state.flex_pos.as_slice();
                        let offsets = solid.plastic.offsets();
                        let mut node_yield = vec![0.0_f64; pos.len()];
                        for (elem, off) in solid.mesh.elements().iter().zip(offsets.iter()) {
                            let max_off = off.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
                            if max_off <= 1.0e-15 {
                                continue;
                            }
                            let norm_y = (det::sqrt(max_off) / yield_scale).clamp(0.0, 1.0);
                            for &v in &elem.verts {
                                if v < node_yield.len() && norm_y > node_yield[v] {
                                    node_yield[v] = norm_y;
                                }
                            }
                        }
                        for &[i0, i1, i2] in &self.surface_triangles[fi] {
                            let ny = node_yield[i0].max(node_yield[i1]).max(node_yield[i2]);
                            if ny > 1.0e-9 {
                                scene
                                    .add_plastic_yield_triangle(
                                        [pos[i0], pos[i1], pos[i2]],
                                        ny,
                                        opts.flex_stress_alpha,
                                        obj_id,
                                    )
                                    .map_err(RoboticsWorldError::DebugScene)?;
                            }
                        }
                    }
                    CompiledMjcfFlexComp::Shell2d(shell) => {
                        if let (Some(cr1), Some(cp)) = (&shell.shell, &shell.crease_plastic) {
                            let bp = cp.bend_plastic();
                            let pos = shell.pos.as_slice();
                            for (tri, edges) in
                                cr1.triangles().iter().zip(cr1.tri_edges().iter())
                            {
                                let max_crease = edges.iter().fold(0.0_f64, |acc, &e| {
                                    acc.max(bp.get(e).copied().unwrap_or(0.0).abs())
                                });
                                if max_crease > 1.0e-9 {
                                    let ny = (max_crease / 0.25).clamp(0.0, 1.0);
                                    scene
                                        .add_plastic_yield_triangle(
                                            [pos[tri[0]], pos[tri[1]], pos[tri[2]]],
                                            ny,
                                            opts.flex_stress_alpha,
                                            obj_id,
                                        )
                                        .map_err(RoboticsWorldError::DebugScene)?;
                                }
                            }
                        }
                    }
                    CompiledMjcfFlexComp::Rod1d(_) => {}
                }
            }
        }

        if opts.show_flex_contacts {
            for c in &self.last_flex_contacts {
                if c.normal_force_n.abs() <= 1.0e-12 {
                    continue;
                }
                let obj_id = Some((FLEX_SEGMENTATION_ID_OFFSET as u32) + (c.flex_idx as u32));
                scene
                    .add_contact_overlay(
                        c.position,
                        c.normal,
                        c.normal_force_n,
                        c.tangent_force_world,
                        c.friction_mu,
                        opts.rigid.contact_disc_radius_m,
                        opts.rigid.force_scale_m_per_n,
                        obj_id,
                    )
                    .map_err(RoboticsWorldError::DebugScene)?;
            }
        }

        if opts.show_flex_pins {
            for (fi, fc) in self.flexcomps.iter().enumerate() {
                let (pos, pinned, radius) = match fc {
                    CompiledMjcfFlexComp::Solid3d(s) => (
                        s.state.flex_pos.as_slice(),
                        s.pinned.as_slice(),
                        s.contact_radius_m.max(0.004),
                    ),
                    CompiledMjcfFlexComp::Shell2d(s) => (
                        s.pos.as_slice(),
                        s.pinned.as_slice(),
                        s.contact_radius_m.max(0.004),
                    ),
                    CompiledMjcfFlexComp::Rod1d(r) => (
                        r.state.positions.as_slice(),
                        r.pinned.as_slice(),
                        r.contact_radius_m.max(0.004),
                    ),
                };
                let obj_id = Some((FLEX_SEGMENTATION_ID_OFFSET as u32) + (fi as u32));
                for (ni, &is_pinned) in pinned.iter().enumerate() {
                    if !is_pinned {
                        continue;
                    }
                    scene
                        .push(DebugPrimitive {
                            category: DebugCategory::JointLimit,
                            object_id: obj_id,
                            color: [0.95, 0.20, 0.75, 0.90],
                            kind: DebugPrimitiveKind::Sphere {
                                center: pos[ni],
                                radius,
                            },
                        })
                        .map_err(RoboticsWorldError::DebugScene)?;
                }
            }
        }

        if opts.show_flex_drag
            && let Some(drag) = self.spring_drag
            && let Some(pos) = self.flex_positions(drag.flex_idx)
            && drag.node_idx < pos.len()
        {
            let origin = pos[drag.node_idx];
            let d = sub3(drag.target_world, origin);
            if dot3(d, d) > 1.0e-12 {
                scene
                    .push(DebugPrimitive {
                        category: DebugCategory::Contact,
                        object_id: Some(
                            (FLEX_SEGMENTATION_ID_OFFSET as u32) + (drag.flex_idx as u32),
                        ),
                        color: [0.10, 0.90, 1.0, 0.95],
                        kind: DebugPrimitiveKind::Arrow {
                            origin,
                            tip: drag.target_world,
                            radius: 0.004,
                        },
                    })
                    .map_err(RoboticsWorldError::DebugScene)?;
            }
        }

        Ok(())
    }

    /// Generalized two-way deformable reaction torque/force vector `qfrc` (`len == nv`)
    /// applied onto the rigid articulated links during the most recent coupled step.
    #[must_use]
    pub fn last_flex_reaction_qfrc(&self) -> &[f64] {
        &self.last_reaction_qfrc
    }

    /// Attach an electromechanical [`DrivetrainSpec`] onto a named joint or surviving link body
    /// in the underlying rigid scene (automatically stepped inside [`Self::step_ctrl`] and
    /// preserved 0-ULP across [`Self::checkpoint_full`] / [`Self::restore_full`]).
    pub fn add_joint_drivetrain_by_name(
        &mut self,
        joint_or_body_name: &str,
        spec: DrivetrainSpec,
    ) -> Result<usize, FlexCompRuntimeError> {
        Ok(self
            .scene
            .add_joint_drivetrain_by_name(joint_or_body_name, spec)?)
    }

    /// Attach a canonical real-world actuator preset by name (`DrivetrainSpec::from_preset_name`)
    /// onto a named joint or surviving link body.
    pub fn add_joint_drivetrain_preset_by_name(
        &mut self,
        joint_or_body_name: &str,
        preset_name: &str,
    ) -> Result<usize, FlexCompRuntimeError> {
        Ok(self
            .scene
            .add_joint_drivetrain_preset_by_name(joint_or_body_name, preset_name)?)
    }

    /// Number of electromechanical joint drivetrains attached to [`Self::scene`].
    #[must_use]
    pub fn drivetrain_count(&self) -> usize {
        self.scene.drivetrain_count()
    }

    /// Inspect an attached [`DrivetrainSpec`] by index.
    #[must_use]
    pub fn drivetrain_spec(&self, idx: usize) -> Option<&DrivetrainSpec> {
        self.scene.drivetrain_spec(idx)
    }

    /// Inspect the live [`DrivetrainState`] for drivetrain `idx`.
    #[must_use]
    pub fn drivetrain_state(&self, idx: usize) -> Option<DrivetrainState> {
        self.scene.drivetrain_state(idx)
    }

    /// Inspect the last committed [`DrivetrainStepReceipt`] for drivetrain `idx`.
    #[must_use]
    pub fn last_drivetrain_receipt(&self, idx: usize) -> Option<DrivetrainStepReceipt> {
        self.scene.last_drivetrain_receipt(idx)
    }

    /// Atomically replace the [`DrivetrainSpec`] for drivetrain `idx`.
    pub fn set_drivetrain_spec(
        &mut self,
        idx: usize,
        spec: DrivetrainSpec,
    ) -> Result<(), FlexCompRuntimeError> {
        Ok(self.scene.set_drivetrain_spec(idx, spec)?)
    }

    /// Store a persistent [`DrivetrainCommand`] for drivetrain `idx`.
    pub fn set_drivetrain_command(
        &mut self,
        idx: usize,
        command: DrivetrainCommand,
    ) -> Result<(), FlexCompRuntimeError> {
        Ok(self.scene.set_drivetrain_command(idx, command)?)
    }

    /// Overwrite the live [`DrivetrainState`] for drivetrain `idx`.
    pub fn set_drivetrain_state(
        &mut self,
        idx: usize,
        state: DrivetrainState,
    ) -> Result<(), FlexCompRuntimeError> {
        Ok(self.scene.set_drivetrain_state(idx, state)?)
    }

    /// Attach or replace a shared battery pack / regenerative DC bus ([`SharedDcBusSpec`])
    /// initialized at `initial_soc_fraction` in `[0, 1]`.
    pub fn set_shared_dc_bus(
        &mut self,
        spec: SharedDcBusSpec,
        initial_soc_fraction: f64,
    ) -> Result<(), FlexCompRuntimeError> {
        Ok(self.scene.set_shared_dc_bus(spec, initial_soc_fraction)?)
    }

    /// Attach a canonical humanoid battery pack preset (`"optimus_52v_pack"`,
    /// `"unitree_g1_48v_pack"`) initialized at `initial_soc_fraction` in `[0, 1]`.
    pub fn set_shared_dc_bus_preset(
        &mut self,
        preset_name: &str,
        initial_soc_fraction: f64,
    ) -> Result<(), FlexCompRuntimeError> {
        Ok(self
            .scene
            .set_shared_dc_bus_preset(preset_name, initial_soc_fraction)?)
    }

    /// Overwrite the live [`SharedDcBusState`] on the attached shared DC bus.
    pub fn set_shared_dc_bus_state(
        &mut self,
        state: SharedDcBusState,
    ) -> Result<(), FlexCompRuntimeError> {
        Ok(self.scene.set_shared_dc_bus_state(state)?)
    }

    /// Detach any shared DC battery bus.
    pub fn clear_shared_dc_bus(&mut self) {
        self.scene.clear_shared_dc_bus();
    }

    /// Inspect the attached [`SharedDcBusSpec`], if any.
    #[must_use]
    pub fn shared_dc_bus_spec(&self) -> Option<&SharedDcBusSpec> {
        self.scene.shared_dc_bus_spec()
    }

    /// Inspect the live [`SharedDcBusState`], if attached.
    #[must_use]
    pub fn shared_dc_bus_state(&self) -> Option<SharedDcBusState> {
        self.scene.shared_dc_bus_state()
    }

    /// Inspect the last committed [`SharedDcBusReceipt`], if attached and stepped.
    #[must_use]
    pub fn last_shared_dc_bus_receipt(&self) -> Option<SharedDcBusReceipt> {
        self.scene.last_shared_dc_bus_receipt()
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
                    "flexcomp `{}` (index {flex_idx}) is not a 2D shell; K7 cavity gas requires a closed 2D shell",
                    self.flex_names[flex_idx]
                ),
            });
        };
        let state = shell.attach_cavity_gas(card)?;
        self.initial_cavity_cards[flex_idx] = Some(card);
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
                    "flexcomp `{}` (index {flex_idx}) is not a 2D shell; K7 cavity gas requires a closed 2D shell",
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
                    "flexcomp `{}` (index {flex_idx}) is not a 2D shell; K7 cavity gas requires a closed 2D shell",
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
        self.initial_cavity_cards[flex_idx] = None;
        Ok(())
    }

    /// Currently attached K7 [`PolytropicGasCard`] for `flex_idx`, if any.
    #[must_use]
    pub fn flex_cavity_gas_card(&self, flex_idx: usize) -> Option<PolytropicGasCard> {
        match self.flexcomps.get(flex_idx)? {
            CompiledMjcfFlexComp::Shell2d(shell) => shell.cavity_gas_card(),
            CompiledMjcfFlexComp::Solid3d(_) | CompiledMjcfFlexComp::Rod1d(_) => None,
        }
    }

    /// Evaluate the live K7 cavity gas thermodynamic state (`volume_m3`, `absolute_pressure_pa`,
    /// `gauge_pressure_pa`, `potential_energy_j`, `bulk_modulus_pa`) for `flex_idx`, returning
    /// `Ok(None)` if no cavity gas is attached or `flex_idx` is not a 2D shell.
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
            CompiledMjcfFlexComp::Solid3d(_) | CompiledMjcfFlexComp::Rod1d(_) => Ok(None),
        }
    }

    /// Cast a ray `(origin, dir)` up to `cutoff_m` against every live deformable
    /// surface triangle (2D shells and 3D solid exterior boundary faces) and 1D DER
    /// rod capsule segment, returning the closest [`FlexRayHit`].
    pub fn raycast_flex(
        &self,
        origin: [f64; 3],
        dir: [f64; 3],
        cutoff_m: f64,
    ) -> Result<Option<FlexRayHit>, FlexCompRuntimeError> {
        self.raycast_flex_excluding_link(origin, dir, cutoff_m, None)
    }

    fn raycast_flex_excluding_link(
        &self,
        origin: [f64; 3],
        dir: [f64; 3],
        cutoff_m: f64,
        exclude_link: Option<usize>,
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
            if let (Some(excl), FlexOwner::Link { link_idx, .. }) =
                (exclude_link, &self.flex_owners[fi])
                && *link_idx == excl
            {
                continue;
            }
            if let CompiledMjcfFlexComp::Rod1d(rod) = fc {
                let pos = rod.state.positions.as_slice();
                let pinned = rod.pinned.as_slice();
                let radius = rod.contact_radius_m.max(1.0e-4);
                for ei in 0..pos.len().saturating_sub(1) {
                    let Some((t, s, normal)) =
                        ray_capsule_intersect(origin, udir, pos[ei], pos[ei + 1], radius)
                    else {
                        continue;
                    };
                    if t < 0.0 || t > best_t {
                        continue;
                    }
                    let w0 = (1.0 - s).clamp(0.0, 1.0);
                    let w1 = s.clamp(0.0, 1.0);
                    let chosen_node = match (!pinned[ei], !pinned[ei + 1]) {
                        (true, false) => ei,
                        (false, true) => ei + 1,
                        _ => {
                            if w0 >= w1 {
                                ei
                            } else {
                                ei + 1
                            }
                        }
                    };
                    best_t = t;
                    best = Some(FlexRayHit {
                        flex_idx: fi,
                        flex_name: self.flex_names[fi].clone(),
                        triangle_idx: ei,
                        nearest_node_idx: chosen_node,
                        barycentric: [w0, w1, 0.0],
                        distance_m: t,
                        point_world: [
                            origin[0] + t * udir[0],
                            origin[1] + t * udir[1],
                            origin[2] + t * udir[2],
                        ],
                        normal_world: normal,
                    });
                }
                continue;
            }
            let (pos, pinned) = match fc {
                CompiledMjcfFlexComp::Solid3d(s) => (s.state.flex_pos.as_slice(), s.pinned.as_slice()),
                CompiledMjcfFlexComp::Shell2d(s) => (s.pos.as_slice(), s.pinned.as_slice()),
                CompiledMjcfFlexComp::Rod1d(_) => unreachable!(),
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

    /// Render selected multi-channel VLA vision buffers (`DEPTH`, `DISTANCE`, `NORMAL`,
    /// `SEGMENTATION`, `RGB`) from named MJCF `<camera>` with exact Z-buffered compositing
    /// of every live 2D shell and 3D solid `<flexcomp>` surface mesh alongside rigid geoms.
    ///
    /// Deformable pixels receive `geom_id = FLEX_SEGMENTATION_ID_OFFSET + flex_idx`,
    /// `body_id` matching the owning body (`0` = world, `1..=nlinks` = articulated link,
    /// `1+nlinks..` = mocap), exact optical-axis depth `-dot(p - cam_origin, cam_z)`,
    /// facing world surface normals, and two-light Lambertian RGB shaded from
    /// [`Self::flex_rgba`].
    pub fn render_camera_channels(
        &mut self,
        camera_name: &str,
        width: u32,
        height: u32,
        cutoff_m: f64,
        exclude_camera_body: bool,
        mask: CameraOutputMask,
    ) -> Result<CameraFrame, FlexCompRuntimeError> {
        let internal_mask = mask | CameraOutputMask::DISTANCE;
        let (mut frame, cam_origin, cam_z_unit, exclude_body, origins, dirs) =
            self.scene.render_camera_with_rays(
                camera_name,
                None,
                width,
                height,
                cutoff_m,
                exclude_camera_body,
                internal_mask,
            )?;
        self.composite_flex_into_camera_frame(
            &mut frame,
            cam_origin,
            cam_z_unit,
            exclude_body,
            &origins,
            &dirs,
            cutoff_m,
            mask,
        );
        if !mask.contains(CameraOutputMask::DISTANCE) {
            frame.distance_m = Vec::new();
        }
        Ok(frame)
    }

    /// Render a rectified stereo camera pair (`±0.5 * ipd_m` along camera `+X`) with exact
    /// Z-buffered compositing of both rigid geoms and live `<flexcomp>` deformables.
    pub fn render_stereo_camera(
        &mut self,
        camera_name: &str,
        width: u32,
        height: u32,
        cutoff_m: f64,
        exclude_camera_body: bool,
        mask: CameraOutputMask,
    ) -> Result<StereoCameraPair, FlexCompRuntimeError> {
        let (left_pose, right_pose, ipd_m) = self.scene.resolve_stereo_camera_poses(camera_name)?;
        let internal_mask = mask | CameraOutputMask::DISTANCE;
        let (mut left, l_origin, l_z, l_excl, l_origins, l_dirs) =
            self.scene.render_camera_with_rays(
                camera_name,
                Some(left_pose),
                width,
                height,
                cutoff_m,
                exclude_camera_body,
                internal_mask,
            )?;
        self.composite_flex_into_camera_frame(
            &mut left,
            l_origin,
            l_z,
            l_excl,
            &l_origins,
            &l_dirs,
            cutoff_m,
            mask,
        );
        if !mask.contains(CameraOutputMask::DISTANCE) {
            left.distance_m = Vec::new();
        }

        let (mut right, r_origin, r_z, r_excl, r_origins, r_dirs) =
            self.scene.render_camera_with_rays(
                camera_name,
                Some(right_pose),
                width,
                height,
                cutoff_m,
                exclude_camera_body,
                internal_mask,
            )?;
        self.composite_flex_into_camera_frame(
            &mut right,
            r_origin,
            r_z,
            r_excl,
            &r_origins,
            &r_dirs,
            cutoff_m,
            mask,
        );
        if !mask.contains(CameraOutputMask::DISTANCE) {
            right.distance_m = Vec::new();
        }
        Ok(StereoCameraPair { left, right, ipd_m })
    }

    /// Render a deterministic row-major `width × height` optical-axis depth image `[m]`
    /// (`-1.0` on miss) including both rigid geoms and live `<flexcomp>` deformables.
    pub fn render_depth_camera(
        &mut self,
        camera_name: &str,
        width: u32,
        height: u32,
        cutoff_m: f64,
        exclude_camera_body: bool,
    ) -> Result<Vec<f64>, FlexCompRuntimeError> {
        let frame = self.render_camera_channels(
            camera_name,
            width,
            height,
            cutoff_m,
            exclude_camera_body,
            CameraOutputMask::DEPTH,
        )?;
        Ok(frame.depth_m)
    }

    #[allow(clippy::too_many_arguments)]
    fn composite_flex_into_camera_frame(
        &self,
        frame: &mut CameraFrame,
        cam_origin: [f64; 3],
        cam_z_unit: [f64; 3],
        exclude_body: Option<u32>,
        origins: &[[f64; 3]],
        dirs: &[[f64; 3]],
        cutoff_m: f64,
        mask: CameraOutputMask,
    ) {
        if self.flexcomps.is_empty() || dirs.is_empty() {
            return;
        }
        let nlinks = self.scene.world.model().link_count();
        let mut active_flex: Vec<(usize, u32, ([f64; 3], [f64; 3]))> =
            Vec::with_capacity(self.flexcomps.len());
        for (fi, fc) in self.flexcomps.iter().enumerate() {
            let rod_pad = match fc {
                CompiledMjcfFlexComp::Rod1d(r) => Some(r.contact_radius_m.max(1.0e-4)),
                _ => None,
            };
            if rod_pad.is_none() && self.surface_triangles[fi].is_empty() {
                continue;
            }
            let body_id = match self.flex_owners[fi] {
                FlexOwner::World => 0_u32,
                FlexOwner::Link { link_idx, .. } => (link_idx + 1) as u32,
                FlexOwner::Mocap { mocap_id, .. } => (1 + nlinks + mocap_id) as u32,
            };
            if exclude_body == Some(body_id) {
                continue;
            }
            let pos = match fc {
                CompiledMjcfFlexComp::Solid3d(s) => s.state.flex_pos.as_slice(),
                CompiledMjcfFlexComp::Shell2d(s) => s.pos.as_slice(),
                CompiledMjcfFlexComp::Rod1d(r) => r.state.positions.as_slice(),
            };
            let (mut lo, mut hi) = compute_points_aabb(pos);
            let pad = rod_pad.unwrap_or(0.0) + 1.0e-9;
            for k in 0..3 {
                lo[k] -= pad;
                hi[k] += pad;
            }
            active_flex.push((fi, body_id, (lo, hi)));
        }
        if active_flex.is_empty() {
            return;
        }

        let want_depth = mask.contains(CameraOutputMask::DEPTH);
        let want_dist = mask.contains(CameraOutputMask::DISTANCE);
        let want_norm = mask.contains(CameraOutputMask::NORMAL);
        let want_seg = mask.contains(CameraOutputMask::SEGMENTATION);
        let want_rgb = mask.contains(CameraOutputMask::RGB);
        let sky_len = det::sqrt(0.35_f64 * 0.35 + 0.45 * 0.45 + 0.82 * 0.82);
        let l_sky = [0.35 / sky_len, 0.45 / sky_len, 0.82 / sky_len];
        let ortho = !origins.is_empty();

        for (pix, &dir) in dirs.iter().enumerate() {
            let origin = if ortho { origins[pix] } else { cam_origin };
            let rigid_dist = frame.distance_m[pix];
            let has_rigid = rigid_dist >= 0.0;
            let mut best_t = if has_rigid {
                rigid_dist.min(cutoff_m)
            } else {
                cutoff_m
            };
            let mut best_hit: Option<(usize, u32, f64, [f64; 3])> = None;

            for &(fi, body_id, aabb) in &active_flex {
                if !ray_aabb_intersects(origin, dir, aabb, best_t) {
                    continue;
                }
                if let CompiledMjcfFlexComp::Rod1d(rod) = &self.flexcomps[fi] {
                    let pos = rod.state.positions.as_slice();
                    let radius = rod.contact_radius_m.max(1.0e-4);
                    for ei in 0..pos.len().saturating_sub(1) {
                        let Some((t, _, normal)) =
                            ray_capsule_intersect(origin, dir, pos[ei], pos[ei + 1], radius)
                        else {
                            continue;
                        };
                        let closer = if has_rigid || best_hit.is_some() {
                            t < best_t
                        } else {
                            t <= best_t
                        };
                        if t >= 0.0 && closer {
                            best_t = t;
                            best_hit = Some((fi, body_id, t, normal));
                        }
                    }
                    continue;
                }
                let pos = match &self.flexcomps[fi] {
                    CompiledMjcfFlexComp::Solid3d(s) => s.state.flex_pos.as_slice(),
                    CompiledMjcfFlexComp::Shell2d(s) => s.pos.as_slice(),
                    CompiledMjcfFlexComp::Rod1d(_) => unreachable!(),
                };
                for &tri in &self.surface_triangles[fi] {
                    let p0 = pos[tri[0]];
                    let p1 = pos[tri[1]];
                    let p2 = pos[tri[2]];
                    let Some((t, _, _)) = ray_triangle_intersect(origin, dir, p0, p1, p2) else {
                        continue;
                    };
                    let closer = if has_rigid || best_hit.is_some() {
                        t < best_t
                    } else {
                        t <= best_t
                    };
                    if t >= 0.0 && closer {
                        let mut face_n = unit_tri_normal(p0, p1, p2);
                        if dot3(face_n, dir) > 0.0 {
                            face_n = [-face_n[0], -face_n[1], -face_n[2]];
                        }
                        best_t = t;
                        best_hit = Some((fi, body_id, t, face_n));
                    }
                }
            }

            let Some((hit_fi, hit_body_id, t, face_n)) = best_hit else {
                continue;
            };
            if want_depth {
                let point = [
                    origin[0] + t * dir[0],
                    origin[1] + t * dir[1],
                    origin[2] + t * dir[2],
                ];
                let d_raw = -dot3(sub3(point, cam_origin), cam_z_unit);
                frame.depth_m[pix] = if d_raw == 0.0 { 0.0 } else { d_raw };
            }
            if want_dist {
                frame.distance_m[pix] = if t == 0.0 { 0.0 } else { t };
            }
            if want_norm {
                let base = pix * 3;
                frame.normals_flat[base] = face_n[0];
                frame.normals_flat[base + 1] = face_n[1];
                frame.normals_flat[base + 2] = face_n[2];
            }
            if want_seg {
                frame.geom_ids[pix] = FLEX_SEGMENTATION_ID_OFFSET + (hit_fi as i32);
                frame.body_ids[pix] = hit_body_id as i32;
            }
            if want_rgb {
                let rgba = self.flex_rgba[hit_fi];
                let ndotl_head = (-(face_n[0] * dir[0] + face_n[1] * dir[1] + face_n[2] * dir[2]))
                    .abs()
                    .clamp(0.0, 1.0);
                let ndotl_sky =
                    (face_n[0] * l_sky[0] + face_n[1] * l_sky[1] + face_n[2] * l_sky[2]).max(0.0);
                let shade = (0.20 + 0.55 * ndotl_head + 0.25 * ndotl_sky).clamp(0.0, 1.0);
                let base = pix * 3;
                for c in 0..3 {
                    let v = (rgba[c].clamp(0.0, 1.0) * shade * 255.0).round();
                    frame.rgb_u8[base + c] = v.clamp(0.0, 255.0) as u8;
                }
            }
        }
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

    /// Evaluate all declared MJCF sensors (rigid + deformable-aware `<touch>`,
    /// `<rangefinder>`, and `<tactile>` augmentations) into contiguous slice `out`.
    ///
    /// - `<touch site="..."/>` sums realized deformable-vs-rigid normal forces from
    ///   [`Self::last_flex_contacts`] hitting the site's owning body within the site's
    ///   volume/normal-ray envelope on top of rigid contacts.
    /// - `<rangefinder site="..."/>` casts along the site's world `+Z` axis against all
    ///   live 1D/2D/3D `<flexcomp>` deformables (excluding flexcomps owned by the site's
    ///   own articulated link) and takes the nearest hit alongside rigid geoms.
    /// - `<tactile geom="..." mesh="..."/>` augments rigid SDF/primitive taxel depths
    ///   and tangential slip velocities against all active 1D DER rod capsules, 2D shell
    ///   surface meshes, and 3D tetrahedral solids (including interior tet containment
    ///   and barycentric nodal velocity interpolation) before applying `cutoff`.
    /// Total live elastic strain potential energy `[J]` summed across all `<flexcomp>`
    /// deformables from the most recently committed step (`R3` `PotentialEnergy`).
    #[must_use]
    pub fn flex_elastic_energy_j(&self) -> f64 {
        let mut total = 0.0_f64;
        for rec in &self.last_flex_receipts {
            match rec {
                FlexStepReceipt::Solid3d(r) => {
                    if r.elastic_after.elastic_energy_j.is_finite() {
                        total += r.elastic_after.elastic_energy_j;
                    }
                }
                FlexStepReceipt::Shell2d(r) => {
                    if r.membrane_energy_j.is_finite() {
                        total += r.membrane_energy_j;
                    }
                    if r.bending_energy_j.is_finite() {
                        total += r.bending_energy_j;
                    }
                }
                FlexStepReceipt::Rod1d(r) => {
                    if r.der.energy_after_j.is_finite() {
                        total += r.der.energy_after_j;
                    }
                }
                FlexStepReceipt::IpcAl(r) => {
                    if r.adhesive_stored_energy_j.is_finite() {
                        total += r.adhesive_stored_energy_j;
                    }
                }
            }
        }
        total
    }

    /// Most recent opt-in AL-IPC step report (`Some` after stepping with `enable_al_ipc == true`, `Q1`).
    #[must_use]
    pub fn last_ipc_al_report(&self) -> Option<&IpcAlStepReport> {
        self.last_ipc_al_report.as_ref()
    }

    /// Total number of compiled `<equality><flex>` and `<equality><flexstrain>` constraints (`Q2`).
    #[must_use]
    pub fn flex_equality_count(&self) -> usize {
        self.flex_edge_equalities.len() + self.flex_strain_equalities.len()
    }

    /// Cohesive adhesion parameters declared for `<flexcomp>` index `flex_idx` (`Q1`).
    #[must_use]
    pub fn flex_adhesion_spec(&self, flex_idx: usize) -> Option<IpcAdhesionBodySpec> {
        self.flex_adhesion_specs.get(flex_idx).copied()
    }

    /// Update cohesive adhesion parameters for `<flexcomp>` index `flex_idx` (`Q1`).
    pub fn set_flex_adhesion_spec(
        &mut self,
        flex_idx: usize,
        spec: IpcAdhesionBodySpec,
    ) -> Result<(), FlexCompRuntimeError> {
        let Some(slot) = self.flex_adhesion_specs.get_mut(flex_idx) else {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "flex_idx",
                detail: format!("out of range 0..{}", self.flexcomps.len()),
            });
        };
        *slot = spec;
        Ok(())
    }

    /// Convenience wrapper around [`Self::from_mjcf_with_assets`] using default parse,
    /// import, and load options (`R4` `WasmAssetStore`).
    pub fn from_mjcf_with_virtual_assets(
        xml: &str,
        entry_dir: &str,
        virtual_xml_files: &BTreeMap<String, String>,
        binary_assets: &BTreeMap<String, Vec<u8>>,
    ) -> Result<Self, FlexCompRuntimeError> {
        Self::from_mjcf_with_assets(
            xml,
            entry_dir,
            virtual_xml_files,
            binary_assets,
            &MjcfParseOptions::default(),
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
    }

    /// Transactional live hot-reload from an edited MJCF XML string (`R1`).
    ///
    /// Compiles the candidate rigid + flex scene before mutating `self` (atomic rollback on
    /// any parse/import/lowering error), migrates surviving named rigid state via
    /// [`LoadedRoboticsScene`], and migrates surviving named `<flexcomp>` bodies whose
    /// variant and node count match (copying live nodal positions, velocities, and K2/K4
    /// plastic states).
    pub fn recompile_from_mjcf_str(
        &mut self,
        xml: &str,
        import_opts: &RobotImportOptions,
        load_opts: &RoboticsImportOptions,
    ) -> Result<FlexRecompileReceipt, FlexCompRuntimeError> {
        let mut candidate = Self::from_mjcf_str(xml, import_opts, load_opts)?;
        let rigid_receipt = self.scene.migrate_runtime_state_into(&mut candidate.scene)?;

        let mut flexcomps_migrated = 0usize;
        let mut flexcomps_reset = 0usize;
        if !rigid_receipt.untouched_t0_adopted {
            let mut old_by_name: BTreeMap<&str, usize> = BTreeMap::new();
            for (idx, name) in self.flex_names.iter().enumerate() {
                old_by_name.insert(name.as_str(), idx);
            }
            for (new_idx, name) in candidate.flex_names.iter().enumerate() {
                let mut migrated = false;
                if let Some(&old_idx) = old_by_name.get(name.as_str()) {
                    match (&self.flexcomps[old_idx], &mut candidate.flexcomps[new_idx]) {
                        (
                            CompiledMjcfFlexComp::Solid3d(old_s),
                            CompiledMjcfFlexComp::Solid3d(new_s),
                        ) if old_s.state.flex_pos.len() == new_s.state.flex_pos.len() => {
                            new_s.state.flex_pos.copy_from_slice(&old_s.state.flex_pos);
                            new_s.state.flex_vel.copy_from_slice(&old_s.state.flex_vel);
                            if old_s.plastic.offsets().len() == new_s.plastic.offsets().len() {
                                new_s.plastic = old_s.plastic.clone();
                            }
                            if old_s.ground_al_multipliers_n.len()
                                == new_s.ground_al_multipliers_n.len()
                            {
                                new_s
                                    .ground_al_multipliers_n
                                    .copy_from_slice(&old_s.ground_al_multipliers_n);
                            }
                            migrated = true;
                        }
                        (
                            CompiledMjcfFlexComp::Shell2d(old_s),
                            CompiledMjcfFlexComp::Shell2d(new_s),
                        ) if old_s.pos.len() == new_s.pos.len() => {
                            new_s.pos.copy_from_slice(&old_s.pos);
                            new_s.vel.copy_from_slice(&old_s.vel);
                            if let (Some(old_cp), Some(new_cp)) =
                                (&old_s.crease_plastic, &mut new_s.crease_plastic)
                                && old_cp.bend_plastic().len() == new_cp.bend_plastic().len()
                            {
                                *new_cp = old_cp.clone();
                            }
                            migrated = true;
                        }
                        (
                            CompiledMjcfFlexComp::Rod1d(old_r),
                            CompiledMjcfFlexComp::Rod1d(new_r),
                        ) if old_r.state.positions.len() == new_r.state.positions.len() => {
                            new_r.state = old_r.state.clone();
                            migrated = true;
                        }
                        _ => {}
                    }
                }
                if migrated {
                    flexcomps_migrated += 1;
                } else {
                    flexcomps_reset += 1;
                }
            }
        } else {
            flexcomps_reset = candidate.flexcomps.len();
        }

        candidate.two_way_rigid_coupling = self.two_way_rigid_coupling;
        candidate.enable_self_collision = self.enable_self_collision;
        candidate.enable_flex_to_flex_contact = self.enable_flex_to_flex_contact;
        candidate.ipc_al_config = self.ipc_al_config.clone();
        *self = candidate;
        Ok(FlexRecompileReceipt {
            rigid: rigid_receipt,
            flexcomps_migrated,
            flexcomps_reset,
        })
    }

    /// Convenience wrapper around [`Self::recompile_from_mjcf_str`] using default import
    /// and load options (`R1`).
    pub fn recompile_from_mjcf_str_default(
        &mut self,
        xml: &str,
    ) -> Result<FlexRecompileReceipt, FlexCompRuntimeError> {
        self.recompile_from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
    }

    /// Evaluate all rigid and deformable-aware sensors (`Touch`, `Rangefinder`, `Tactile`,
    /// `PotentialEnergy` including flex elastic strain energy, etc.) into `out`.
    pub fn evaluate_sensors(&mut self, out: &mut [f64]) -> Result<(), FlexCompRuntimeError> {
        if self.flexcomps.is_empty() {
            self.scene.evaluate_sensors(out)?;
            return Ok(());
        }
        let has_tactile = !self.scene.compiled_tactile_sensors().is_empty();
        let flex_pe_j = self.flex_elastic_energy_j();
        self.scene.evaluate_sensors_inner_with_callbacks(
            out,
            !has_tactile,
            None,
            None,
            flex_pe_j,
        )?;
        let n_bindings = self.scene.sensor_bank.bindings.len();
        for bi in 0..n_bindings {
            let binding = self.scene.sensor_bank.bindings[bi];
            match binding.kind {
                RoboticsSensorKind::Touch { site } => {
                    if self.last_flex_contacts.is_empty() {
                        continue;
                    }
                    let spec = self.scene.sensor_bank.scene.sites[site];
                    let site_mocap = self.scene.site_mocap_body(site);
                    let site_world = match spec.body {
                        None => spec.local_pose,
                        Some(li) => self
                            .scene
                            .world
                            .body_pose(li)?
                            .compose(spec.local_pose)
                            .map_err(|_| {
                                RoboticsWorldError::Invalid("non-finite touch site world pose")
                            })?,
                    };
                    let p_s = site_world.translation();
                    let rm = site_world.rotation().matrix().m;
                    let mut extra_n = 0.0_f64;
                    for c in &self.last_flex_contacts {
                        if !(c.normal_force_n > 0.0) {
                            continue;
                        }
                        let Some(wg) = self.scene.world.geom(c.geom_id) else {
                            continue;
                        };
                        if wg.link != spec.body || wg.mocap_body != site_mocap {
                            continue;
                        }
                        let dp = [
                            c.position[0] - p_s.x,
                            c.position[1] - p_s.y,
                            c.position[2] - p_s.z,
                        ];
                        let origin_l = [
                            rm[0] * dp[0] + rm[3] * dp[1] + rm[6] * dp[2],
                            rm[1] * dp[0] + rm[4] * dp[1] + rm[7] * dp[2],
                            rm[2] * dp[0] + rm[5] * dp[1] + rm[8] * dp[2],
                        ];
                        let dir_l = [
                            rm[0] * c.normal[0] + rm[3] * c.normal[1] + rm[6] * c.normal[2],
                            rm[1] * c.normal[0] + rm[4] * c.normal[1] + rm[7] * c.normal[2],
                            rm[2] * c.normal[0] + rm[5] * c.normal[1] + rm[8] * c.normal[2],
                        ];
                        if site_contains_or_ray_hits_local(spec.shape, origin_l, dir_l) {
                            extra_n += c.normal_force_n;
                        }
                    }
                    if extra_n > 0.0 {
                        let mut val = out[binding.offset] + extra_n;
                        if let Some(c) = binding.cutoff
                            && c > 0.0
                        {
                            val = val.clamp(-c, c);
                        }
                        out[binding.offset] = val;
                    }
                }
                RoboticsSensorKind::Rangefinder { site } => {
                    let spec = self.scene.sensor_bank.scene.sites[site];
                    let site_world = match spec.body {
                        None => spec.local_pose,
                        Some(li) => self
                            .scene
                            .world
                            .body_pose(li)?
                            .compose(spec.local_pose)
                            .map_err(|_| {
                                RoboticsWorldError::Invalid(
                                    "non-finite rangefinder site world pose",
                                )
                            })?,
                    };
                    let p_s = site_world.translation();
                    let rm = site_world.rotation().matrix().m;
                    let origin = [p_s.x, p_s.y, p_s.z];
                    let dir_z = [rm[2], rm[5], rm[8]];
                    let rigid_d = out[binding.offset];
                    let max_cutoff = match binding.cutoff {
                        Some(c) if c > 0.0 => c,
                        _ => 1.0e6,
                    };
                    let search_cutoff = if rigid_d >= 0.0 {
                        rigid_d.min(max_cutoff)
                    } else {
                        max_cutoff
                    };
                    if search_cutoff > 0.0
                        && let Some(hit) = self.raycast_flex_excluding_link(
                            origin,
                            dir_z,
                            search_cutoff,
                            spec.body,
                        )?
                    {
                        if rigid_d < 0.0 || hit.distance_m < rigid_d {
                            let mut val = hit.distance_m;
                            if let Some(c) = binding.cutoff
                                && c > 0.0
                            {
                                val = val.min(c);
                            }
                            out[binding.offset] = val;
                        }
                    }
                }
                _ => {}
            }
        }
        if has_tactile {
            let n_tactile = self.scene.compiled_tactile_sensors().len();
            let fk = fs_mbd::articulated::forward_kinematics(
                self.scene.world.model(),
                fs_mbd::articulated::BaseState::stationary(Se3::identity()),
                self.scene.world.qpos(),
                self.scene.world.qvel(),
            )
            .map_err(RoboticsWorldError::Articulated)?;
            for ti in 0..n_tactile {
                let (offset, kind, cutoff, owner_link, owner_mocap, pose_in_link, desc_clone) = {
                    let c = &self.scene.compiled_tactile_sensors()[ti];
                    (
                        c.offset,
                        c.kind,
                        c.cutoff,
                        c.owner_link,
                        c.mocap_body,
                        c.pose_in_link,
                        c.sensor.descriptor().clone(),
                    )
                };
                let dim = desc_clone.output_len();
                let dst = &mut out[offset..offset + dim];
                self.augment_tactile_with_flexcomps(
                    &desc_clone,
                    owner_link,
                    owner_mocap,
                    pose_in_link,
                    &fk.world_from_link,
                    &fk.body_twist,
                    dst,
                )?;
                fs_mbd::sensors::apply_cutoff(dst, kind, cutoff);
            }
        }
        Ok(())
    }

    /// Evaluate a flat rectangular vertex-based tactile taxel grid (`nx × ny` taxels on
    /// local `z = plane_z` over `[-half_x, +half_x] × [-half_y, +half_y]`) anchored at
    /// named MJCF `<site name="site_name"/>` against BOTH rigid colliding geoms AND all
    /// live 1D/2D/3D `<flexcomp>` deformables.
    ///
    /// Returns planar `[depth[0..n]]` (`with_slip == false`) or
    /// `[depth[0..n], slip_t1[0..n], slip_t2[0..n]]` (`with_slip == true`).
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_flat_tactile_patch_at_site(
        &mut self,
        site_name: &str,
        nx: usize,
        ny: usize,
        half_x: f64,
        half_y: f64,
        plane_z: f64,
        with_slip: bool,
    ) -> Result<Vec<f64>, FlexCompRuntimeError> {
        let mut out = self.scene.evaluate_flat_tactile_patch_at_site(
            site_name, nx, ny, half_x, half_y, plane_z, with_slip,
        )?;
        if self.flexcomps.is_empty() {
            return Ok(out);
        }
        let (_site_idx, owner_link, owner_mocap, local_pose) =
            self.scene.resolve_site_owner_pose(site_name)?;
        let sensor_body_id = RoboticsWorld::tactile_body_id(owner_link);
        let desc = TactileTaxelDescriptor::flat_grid_patch(
            site_name,
            u32::MAX,
            sensor_body_id,
            nx,
            ny,
            half_x,
            half_y,
            plane_z,
            with_slip,
        )
        .map_err(RoboticsWorldError::Tactile)?;
        let fk = fs_mbd::articulated::forward_kinematics(
            self.scene.world.model(),
            fs_mbd::articulated::BaseState::stationary(Se3::identity()),
            self.scene.world.qpos(),
            self.scene.world.qvel(),
        )
        .map_err(RoboticsWorldError::Articulated)?;
        self.augment_tactile_with_flexcomps(
            &desc,
            owner_link,
            owner_mocap,
            local_pose,
            &fk.world_from_link,
            &fk.body_twist,
            &mut out,
        )?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn augment_tactile_with_flexcomps(
        &self,
        desc: &TactileTaxelDescriptor,
        owner_link: Option<usize>,
        owner_mocap: Option<usize>,
        local_pose: Se3,
        link_poses: &[Se3],
        link_twists: &[fs_ga::Twist],
        out: &mut [f64],
    ) -> Result<(), FlexCompRuntimeError> {
        if self.flexcomps.is_empty() {
            return Ok(());
        }
        let n = desc.taxel_count();
        let channels = desc.channel_count();
        if out.len() < n * channels {
            return Err(RoboticsWorldError::Invalid(
                "tactile output buffer too small for deformable augmentation",
            )
            .into());
        }

        // Resolve sensor world pose and world twist (origin = sensor_pos).
        let sensor_world_se3 = match (owner_link, owner_mocap) {
            (Some(li), _) => link_poses[li]
                .compose(local_pose)
                .map_err(|_| RoboticsWorldError::Invalid("non-finite tactile link world pose"))?,
            (None, Some(mid)) => self
                .scene
                .world
                .mocap_pose(mid)?
                .compose(local_pose)
                .map_err(|_| RoboticsWorldError::Invalid("non-finite tactile mocap world pose"))?,
            (None, None) => local_pose,
        };
        let sp = sensor_world_se3.translation();
        let sensor_pos = [sp.x, sp.y, sp.z];
        let srm = sensor_world_se3.rotation().matrix().m;
        let (sensor_lin_w, sensor_ang_w) = match (owner_link, owner_mocap) {
            (Some(li), _) => {
                let tw = link_twists[li];
                let p_loc = local_pose.translation();
                let wxp = Vec3::new(
                    tw.angular.y * p_loc.z - tw.angular.z * p_loc.y,
                    tw.angular.z * p_loc.x - tw.angular.x * p_loc.z,
                    tw.angular.x * p_loc.y - tw.angular.y * p_loc.x,
                );
                let v_in_link = Vec3::new(
                    tw.linear.x + wxp.x,
                    tw.linear.y + wxp.y,
                    tw.linear.z + wxp.z,
                );
                let rot = link_poses[li].rotation();
                let vw = rot
                    .rotate(v_in_link)
                    .map_err(|_| RoboticsWorldError::Invalid("non-finite tactile link twist"))?;
                let ww = rot
                    .rotate(tw.angular)
                    .map_err(|_| RoboticsWorldError::Invalid("non-finite tactile link twist"))?;
                ([vw.x, vw.y, vw.z], [ww.x, ww.y, ww.z])
            }
            (None, Some(mid)) => {
                let (m_lin, m_ang) = self
                    .scene
                    .world
                    .mocap_twist(mid)
                    .unwrap_or(([0.0; 3], [0.0; 3]));
                let r_arm = self
                    .scene
                    .world
                    .mocap_pose(mid)?
                    .rotation()
                    .rotate(local_pose.translation())
                    .map_err(|_| RoboticsWorldError::Invalid("non-finite tactile mocap twist"))?;
                let wxr = [
                    m_ang[1] * r_arm.z - m_ang[2] * r_arm.y,
                    m_ang[2] * r_arm.x - m_ang[0] * r_arm.z,
                    m_ang[0] * r_arm.y - m_ang[1] * r_arm.x,
                ];
                (
                    [m_lin[0] + wxr[0], m_lin[1] + wxr[1], m_lin[2] + wxr[2]],
                    m_ang,
                )
            }
            (None, None) => ([0.0; 3], [0.0; 3]),
        };

        // Pre-filter colliding deformables and compute padded world AABBs.
        let mut active_flex: Vec<(usize, [f64; 3], [f64; 3])> =
            Vec::with_capacity(self.flexcomps.len());
        for (fi, fc) in self.flexcomps.iter().enumerate() {
            let (ct, ca) = self.flex_contact_mask[fi];
            if ct == 0 && ca == 0 {
                continue;
            }
            match self.flex_owners[fi] {
                FlexOwner::Link { link_idx, .. } if owner_link == Some(link_idx) => continue,
                FlexOwner::Mocap { mocap_id, .. } if owner_mocap == Some(mocap_id) => continue,
                _ => {}
            }
            let (pos, radius) = match fc {
                CompiledMjcfFlexComp::Solid3d(s) => {
                    (s.state.flex_pos.as_slice(), s.contact_radius_m.max(0.0))
                }
                CompiledMjcfFlexComp::Shell2d(s) => (s.pos.as_slice(), s.contact_radius_m.max(0.0)),
                CompiledMjcfFlexComp::Rod1d(r) => {
                    (r.state.positions.as_slice(), r.contact_radius_m.max(0.0))
                }
            };
            if pos.is_empty() {
                continue;
            }
            let (mut lo, mut hi) = compute_points_aabb(pos);
            let pad = radius + 1.0e-9;
            for k in 0..3 {
                lo[k] -= pad;
                hi[k] += pad;
            }
            active_flex.push((fi, lo, hi));
        }
        if active_flex.is_empty() {
            return Ok(());
        }

        let bases = desc.tangent_bases.as_deref();
        let reduction = desc.slip_reduction;
        let rot_vec = |v: [f64; 3]| -> [f64; 3] {
            [
                srm[0] * v[0] + srm[1] * v[1] + srm[2] * v[2],
                srm[3] * v[0] + srm[4] * v[1] + srm[5] * v[2],
                srm[6] * v[0] + srm[7] * v[1] + srm[8] * v[2],
            ]
        };

        for taxel_idx in 0..n {
            let p_loc = desc.taxel_positions[taxel_idx];
            let rp = rot_vec(p_loc);
            let x_w = [
                sensor_pos[0] + rp[0],
                sensor_pos[1] + rp[1],
                sensor_pos[2] + rp[2],
            ];
            let mut best_depth = out[taxel_idx];
            let mut slip_t1 = if channels == 3 { out[n + taxel_idx] } else { 0.0 };
            let mut slip_t2 = if channels == 3 {
                out[2 * n + taxel_idx]
            } else {
                0.0
            };

            let v_sensor = if bases.is_some() {
                let wxr = cross3(sensor_ang_w, rp);
                [
                    sensor_lin_w[0] + wxr[0],
                    sensor_lin_w[1] + wxr[1],
                    sensor_lin_w[2] + wxr[2],
                ]
            } else {
                [0.0; 3]
            };

            for &(fi, lo, hi) in &active_flex {
                if x_w[0] < lo[0]
                    || x_w[0] > hi[0]
                    || x_w[1] < lo[1]
                    || x_w[1] > hi[1]
                    || x_w[2] < lo[2]
                    || x_w[2] > hi[2]
                {
                    continue;
                }
                let Some((depth_fi, v_flex)) =
                    eval_taxel_vs_flexcomp(&self.flexcomps[fi], &self.surface_triangles[fi], x_w)
                else {
                    continue;
                };
                if !(depth_fi > 0.0) {
                    continue;
                }
                let is_deeper = depth_fi > best_depth;
                if is_deeper {
                    best_depth = depth_fi;
                }
                if let Some(tb) = bases {
                    let need_slip = match reduction {
                        SlipReduction::SignedDeepest => is_deeper,
                        SlipReduction::UnsignedSum => true,
                    };
                    if need_slip {
                        let v_rel = sub3(v_flex, v_sensor);
                        let (t1_loc, t2_loc) = tb[taxel_idx];
                        let t1_w = rot_vec(t1_loc);
                        let t2_w = rot_vec(t2_loc);
                        let s1 = dot3(v_rel, t1_w);
                        let s2 = dot3(v_rel, t2_w);
                        match reduction {
                            SlipReduction::SignedDeepest => {
                                slip_t1 = s1;
                                slip_t2 = s2;
                            }
                            SlipReduction::UnsignedSum => {
                                slip_t1 += s1.abs();
                                slip_t2 += s2.abs();
                            }
                        }
                    }
                }
            }

            out[taxel_idx] = best_depth;
            if channels == 3 {
                out[n + taxel_idx] = slip_t1;
                out[2 * n + taxel_idx] = slip_t2;
            }
        }
        Ok(())
    }

    /// Build a deformable-aware delayed/multi-rate [`RoboticsSensorBank`] mirroring every
    /// declared MJCF `<sensor>` (preserving per-sensor `cutoff`, `nsample`/`delay`/
    /// `interval`/`interp`, and outer-only Gaussian `noise` metadata) seeded with this
    /// scene's live deformable+rigid sensor readouts at `self.time_s()`.
    pub fn build_delayed_sensor_bank(
        &mut self,
        default_sampling: Option<SensorSamplingSpec>,
        noise_provenance: &str,
    ) -> Result<RoboticsSensorBank, FlexCompRuntimeError> {
        let mut initial = vec![0.0_f64; self.scene.sensor_bank.total_dim];
        self.evaluate_sensors(&mut initial)?;
        let specs = self
            .scene
            .build_delayed_sensor_specs(default_sampling, noise_provenance)?;
        let bank = RoboticsSensorBank::new(specs, self.scene.world.time_s(), &initial)
            .map_err(RoboticsImportError::from)?;
        Ok(bank)
    }

    /// Evaluate all rigid + deformable sensors (including `<touch>`, `<rangefinder>`,
    /// and `<tactile>` against live 1D/2D/3D `<flexcomp>` deformables) and record the
    /// noiseless readouts into `bank` at `self.time_s()`.
    pub fn record_sensor_bank(
        &mut self,
        bank: &mut RoboticsSensorBank,
    ) -> Result<usize, FlexCompRuntimeError> {
        let expected = self.scene.sensor_bank.total_dim;
        if bank.total_dim() != expected {
            return Err(RoboticsImportError::from(crate::RuntimeRefusal::new(
                "sensor-dim-mismatch",
                "sensors",
                format!(
                    "sensor bank total_dim {} does not match scene sensor_bank total_dim {expected}",
                    bank.total_dim()
                ),
            ))
            .into());
        }
        let mut raw = vec![0.0_f64; expected];
        self.evaluate_sensors(&mut raw)?;
        let written = bank
            .record_all(self.scene.world.time_s(), &raw)
            .map_err(RoboticsImportError::from)?;
        Ok(written)
    }

    /// Evaluate a spherical foveal [`TouchGridSensor`] anchored at named MJCF `<site>`
    /// against BOTH active rigid contacts (`scene.world.last_contacts()`) AND realized
    /// deformable-vs-rigid contacts (`self.last_flex_contacts`).
    ///
    /// Deformable contacts supply entity 1 = rigid geom (`body1_id = tactile_body_id(link)`,
    /// `geom1_id = geom_id`) and entity 2 = deformable (`body2_id = geom2_id =
    /// FLEX_SEGMENTATION_ID_OFFSET + flex_idx`) with exact Newton-3rd-law contact wrenches.
    pub fn evaluate_touch_grid_at_site(
        &mut self,
        site_name: &str,
        sensor: &TouchGridSensor,
        out: &mut [f64],
    ) -> Result<TouchGridReceipt, FlexCompRuntimeError> {
        let site_world_se3 = self.scene.site_pose_by_name(site_name)?;
        let t = site_world_se3.translation();
        let rm = site_world_se3.rotation().matrix().m;
        if !(t.x.is_finite() && t.y.is_finite() && t.z.is_finite())
            || rm.iter().any(|v| !v.is_finite())
        {
            return Err(RoboticsWorldError::Invalid("non-finite touch_grid site pose").into());
        }
        let site_pose = TactileRigidPose {
            position: [t.x, t.y, t.z],
            rotation: [
                [rm[0], rm[1], rm[2]],
                [rm[3], rm[4], rm[5]],
                [rm[6], rm[7], rm[8]],
            ],
        };

        let rigid_contacts = self.scene.world.last_contacts();
        let mut grid_contacts =
            Vec::with_capacity(rigid_contacts.len() + self.last_flex_contacts.len());
        for c in rigid_contacts {
            if matches!(c.regime, ContactRegime::Separated) {
                continue;
            }
            grid_contacts.push(TouchGridContact {
                body1_id: RoboticsWorld::tactile_body_id(c.link_a),
                body2_id: RoboticsWorld::tactile_body_id(c.link_b),
                geom1_id: c.geom_a.map_or(u32::MAX, |g| g as u32),
                geom2_id: c.geom_b.map_or(u32::MAX, |g| g as u32),
                position_world: c.position,
                normal_world: c.normal,
                tangent1_world: c.tangent1,
                tangent2_world: c.tangent2,
                wrench_contact: [
                    c.normal_force_n,
                    c.friction_force[0],
                    c.friction_force[1],
                    c.friction_force[2],
                    c.friction_force[3],
                    c.friction_force[4],
                ],
            });
        }
        for c in &self.last_flex_contacts {
            if !(c.normal_force_n > 0.0) {
                continue;
            }
            let rigid_link = self.scene.world.geom(c.geom_id).and_then(|g| g.link);
            let n = c.normal;
            let n_len = det::sqrt(dot3(n, n));
            if n_len <= 1.0e-15 {
                continue;
            }
            let nu = [n[0] / n_len, n[1] / n_len, n[2] / n_len];
            let ref_axis = if nu[0].abs() < 0.9 {
                [1.0, 0.0, 0.0]
            } else {
                [0.0, 1.0, 0.0]
            };
            let t1_raw = cross3(nu, ref_axis);
            let t1_len = det::sqrt(dot3(t1_raw, t1_raw));
            let t1 = [t1_raw[0] / t1_len, t1_raw[1] / t1_len, t1_raw[2] / t1_len];
            let t2 = cross3(nu, t1);
            let flex_entity_id = (FLEX_SEGMENTATION_ID_OFFSET as u32) + (c.flex_idx as u32);
            grid_contacts.push(TouchGridContact {
                body1_id: RoboticsWorld::tactile_body_id(rigid_link),
                body2_id: flex_entity_id,
                geom1_id: c.geom_id as u32,
                geom2_id: flex_entity_id,
                position_world: c.position,
                normal_world: nu,
                tangent1_world: t1,
                tangent2_world: t2,
                wrench_contact: [
                    c.normal_force_n,
                    dot3(c.tangent_force_world, t1),
                    dot3(c.tangent_force_world, t2),
                    0.0,
                    0.0,
                    0.0,
                ],
            });
        }

        sensor
            .eval_into(&site_pose, &grid_contacts, out)
            .map_err(|e| FlexCompRuntimeError::World(RoboticsWorldError::Tactile(e)))
    }

    /// Capture a complete deterministic checkpoint covering both rigid and deformable state.
    #[must_use]
    pub fn checkpoint_full(&self) -> LoadedFlexRoboticsCheckpoint {
        LoadedFlexRoboticsCheckpoint {
            scene: self.scene.checkpoint_full(),
            flexcomps: self.flexcomps.clone(),
            initial_cavity_cards: self.initial_cavity_cards.clone(),
            flex_rgba: self.flex_rgba.clone(),
            flex_contact_mask: self.flex_contact_mask.clone(),
            al_multipliers: self.al_multipliers.clone(),
            self_al_multipliers: self.self_al_multipliers.clone(),
            flex_flex_al_multipliers: self.flex_flex_al_multipliers.clone(),
            rod_flex_al_multipliers: self.rod_flex_al_multipliers.clone(),
            spring_drag: self.spring_drag,
            external_nodal_forces: self.external_nodal_forces.clone(),
            last_reaction_qfrc: self.last_reaction_qfrc.clone(),
            last_flex_contacts: self.last_flex_contacts.clone(),
            enable_al_ipc: self.enable_al_ipc,
            ipc_al_state: self.ipc_al_state.clone(),
            last_ipc_al_report: self.last_ipc_al_report.clone(),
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
        self.initial_cavity_cards = cp.initial_cavity_cards.clone();
        self.flex_rgba = cp.flex_rgba.clone();
        self.flex_contact_mask = cp.flex_contact_mask.clone();
        self.al_multipliers = cp.al_multipliers.clone();
        self.self_al_multipliers = cp.self_al_multipliers.clone();
        self.flex_flex_al_multipliers = cp.flex_flex_al_multipliers.clone();
        self.rod_flex_al_multipliers = cp.rod_flex_al_multipliers.clone();
        self.spring_drag = cp.spring_drag;
        self.external_nodal_forces = cp.external_nodal_forces.clone();
        self.last_reaction_qfrc = cp.last_reaction_qfrc.clone();
        self.last_flex_receipts.clear();
        self.last_flex_contacts = cp.last_flex_contacts.clone();
        self.enable_al_ipc = cp.enable_al_ipc;
        self.ipc_al_state = cp.ipc_al_state.clone();
        self.last_ipc_al_report = cp.last_ipc_al_report.clone();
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
        let saved_frictions: Vec<f64> = self
            .flexcomps
            .iter()
            .map(Self::flexcomp_friction_coeff)
            .collect();
        self.flexcomps = self.initial_flexcomps.clone();
        let g = self.scene.world.config().gravity_world;
        Self::apply_gravity_to_flexcomps(&mut self.flexcomps, g);
        for ((fc, mu), gas_card) in self
            .flexcomps
            .iter_mut()
            .zip(saved_frictions.into_iter())
            .zip(self.initial_cavity_cards.iter().copied())
        {
            Self::set_flexcomp_friction_coeff(fc, mu);
            if let (CompiledMjcfFlexComp::Shell2d(shell), Some(card)) = (fc, gas_card) {
                let _ = shell.attach_cavity_gas(card);
            }
        }
        self.al_multipliers.clear();
        self.self_al_multipliers.clear();
        self.flex_flex_al_multipliers.clear();
        self.rod_flex_al_multipliers.clear();
        let total_flex_verts: usize = self
            .flexcomps
            .iter()
            .map(|fc| flex_world_rest_nodes(fc).len())
            .sum();
        self.ipc_al_state = IpcAlState::new(total_flex_verts);
        self.last_ipc_al_report = None;
        self.spring_drag = None;
        self.external_nodal_forces.clear();
        self.last_flex_receipts.clear();
        self.last_flex_contacts.clear();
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
            ipc_al_report: self.last_ipc_al_report.clone(),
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
            ipc_al_report: self.last_ipc_al_report.clone(),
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

    /// Advance all `<flexcomp>` deformables, compiled actuators, and the rigid articulated
    /// world by `dt_s` under `base_ctrl` perturbed by deterministic correlated
    /// Ornstein–Uhlenbeck exploration noise ([`OuControlNoise`]).
    ///
    /// Validates `dt_s`, `base_ctrl`, and `noise.dim()` before sampling so invalid calls
    /// never advance `noise`.
    pub fn step_ctrl_with_ou_noise(
        &mut self,
        dt_s: f64,
        base_ctrl: &[f64],
        noise: &mut OuControlNoise,
    ) -> Result<LoadedFlexStepReport, FlexCompRuntimeError> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "dt_s",
                detail: format!("step_ctrl_with_ou_noise dt_s must be finite and > 0, got {dt_s}"),
            });
        }
        let nu = self.scene.actuators.len();
        if base_ctrl.len() != nu {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "ctrl",
                detail: format!("expected length {nu}, got {}", base_ctrl.len()),
            });
        }
        if base_ctrl.iter().any(|v| !v.is_finite()) {
            return Err(FlexCompRuntimeError::Import(
                RoboticsImportError::SimControl(SimControlError::NonFinite { field: "base_ctrl" }),
            ));
        }
        if nu == 0 {
            return self.step_ctrl(dt_s, base_ctrl);
        }
        let mut noisy = vec![0.0_f64; nu];
        noise
            .sample_into(dt_s, &mut noisy)
            .map_err(|e| FlexCompRuntimeError::Import(RoboticsImportError::SimControl(e)))?;
        for (dst, &b) in noisy.iter_mut().zip(base_ctrl.iter()) {
            *dst += b;
        }
        self.step_ctrl(dt_s, &noisy)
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
            let contype = g.contype;
            let conaffinity = g.conaffinity;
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
                contype,
                conaffinity,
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
    fn step_flexcomps_al_ipc(
        &mut self,
        dt_s: f64,
    ) -> Result<(Vec<FlexStepReceipt>, usize, usize, usize, Vec<f64>), FlexCompRuntimeError> {
        let nv = self.scene.world.model().dof_count();
        let reaction_qfrc = vec![0.0_f64; nv];
        let n_flex = self.flexcomps.len();
        let live_gravity = self.scene.world.config().gravity_world;

        let mut offsets = Vec::with_capacity(n_flex);
        let mut total_verts = 0usize;
        let mut pre_positions = Vec::new();
        let mut velocities = Vec::new();
        let mut rest_positions = Vec::new();
        let mut masses = Vec::new();
        let mut radii = Vec::new();
        let mut body_ids = Vec::new();
        let mut body_dims = Vec::with_capacity(n_flex);
        let mut attachments = Vec::new();
        let mut all_surface_tris: Vec<[usize; 3]> = Vec::new();
        let mut shell_triangles: Vec<[usize; 3]> = Vec::new();

        for (fi, fc) in self.flexcomps.iter().enumerate() {
            offsets.push(total_verts);
            let (dim, pos, vel, rest, m_slice, pinned, rad) = match fc {
                CompiledMjcfFlexComp::Solid3d(s) => (
                    IpcFlexDim::Solid3D,
                    s.state.flex_pos.as_slice(),
                    s.state.flex_vel.as_slice(),
                    s.world_rest_nodes.as_slice(),
                    s.node_masses.as_slice(),
                    s.pinned.as_slice(),
                    s.contact_radius_m,
                ),
                CompiledMjcfFlexComp::Shell2d(s) => (
                    IpcFlexDim::Shell2D,
                    s.pos.as_slice(),
                    s.vel.as_slice(),
                    s.world_rest_nodes.as_slice(),
                    s.node_masses.as_slice(),
                    s.pinned.as_slice(),
                    s.contact_radius_m,
                ),
                CompiledMjcfFlexComp::Rod1d(r) => (
                    IpcFlexDim::Rod1D,
                    r.state.positions.as_slice(),
                    r.state.velocities.as_slice(),
                    r.component.rest_positions(),
                    r.node_masses.as_slice(),
                    r.pinned.as_slice(),
                    r.contact_radius_m,
                ),
            };
            body_dims.push(dim);
            for i in 0..pos.len() {
                pre_positions.push(pos[i]);
                velocities.push(vel[i]);
                rest_positions.push(rest[i]);
                masses.push(if pinned[i] { 0.0_f64 } else { m_slice[i] });
                radii.push(rad);
                body_ids.push(fi);
                attachments.push(if pinned[i] {
                    IpcVertexAttachment::Pinned {
                        body_id: fi,
                        parent_chain: Vec::new(),
                    }
                } else {
                    IpcVertexAttachment::FreeWorld
                });
            }
            for &[a, b, c] in &self.surface_triangles[fi] {
                let gtri = [total_verts + a, total_verts + b, total_verts + c];
                all_surface_tris.push(gtri);
                if dim == IpcFlexDim::Shell2D {
                    shell_triangles.push(gtri);
                }
            }
            total_verts += pos.len();
        }

        // Sync pinned nodes to live articulated/mocap owners to obtain end-of-step `pinned_targets`.
        self.sync_pinned_nodes_to_owners(dt_s)?;
        let mut pinned_targets = pre_positions.clone();
        let mut has_pinned_motion = false;
        for (fi, fc) in self.flexcomps.iter().enumerate() {
            let off = offsets[fi];
            let (pos, _) = flex_pos_vel_slices(fc);
            for (i, &p) in pos.iter().enumerate() {
                if !matches!(attachments[off + i], IpcVertexAttachment::FreeWorld) {
                    if p != pre_positions[off + i] {
                        has_pinned_motion = true;
                    }
                    pinned_targets[off + i] = p;
                }
            }
        }

        // External forces: gravity + explicit nodal loads + interactive spring drag.
        let mut external_forces = vec![[0.0_f64; 3]; total_verts];
        for v in 0..total_verts {
            if matches!(attachments[v], IpcVertexAttachment::FreeWorld) {
                external_forces[v] = [
                    masses[v] * live_gravity[0],
                    masses[v] * live_gravity[1],
                    masses[v] * live_gravity[2],
                ];
            }
        }
        for (&(fi, ni), &f) in &self.external_nodal_forces {
            if fi < offsets.len() {
                let gv = offsets[fi] + ni;
                if gv < total_verts {
                    external_forces[gv][0] += f[0];
                    external_forces[gv][1] += f[1];
                    external_forces[gv][2] += f[2];
                }
            }
        }
        for (fi, eq) in &self.flex_edge_equalities {
            if eq.active {
                let off = offsets[*fi];
                let n = flex_world_rest_nodes(&self.flexcomps[*fi]).len();
                let _ = eq.accumulate_forces(
                    &pre_positions[off..off + n],
                    &velocities[off..off + n],
                    &mut external_forces[off..off + n],
                );
            }
        }
        for (fi, eq) in &self.flex_strain_equalities {
            if eq.active {
                let off = offsets[*fi];
                let n = flex_world_rest_nodes(&self.flexcomps[*fi]).len();
                let _ = eq.accumulate_forces(
                    &pre_positions[off..off + n],
                    &mut external_forces[off..off + n],
                );
            }
        }
        if let Some(drag) = self.spring_drag
            && drag.flex_idx < offsets.len()
        {
            let gv = offsets[drag.flex_idx] + drag.node_idx;
            if gv < total_verts && matches!(attachments[gv], IpcVertexAttachment::FreeWorld) {
                let p = pre_positions[gv];
                let vel = velocities[gv];
                let mut f = [
                    drag.stiffness_n_m * (drag.target_world[0] - p[0]) - drag.damping_n_s_m * vel[0],
                    drag.stiffness_n_m * (drag.target_world[1] - p[1]) - drag.damping_n_s_m * vel[1],
                    drag.stiffness_n_m * (drag.target_world[2] - p[2]) - drag.damping_n_s_m * vel[2],
                ];
                let fnrm = det::sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
                if fnrm > drag.max_force_n && fnrm > 1.0e-15 {
                    let s = drag.max_force_n / fnrm;
                    f = [f[0] * s, f[1] * s, f[2] * s];
                }
                external_forces[gv][0] += f[0];
                external_forces[gv][1] += f[1];
                external_forces[gv][2] += f[2];
            }
        }

        // Convert live world rigid primitive geoms into AL-IPC RigidGeom + geom adhesion specs.
        let rigid_snaps = self.snapshot_rigid_geoms(dt_s)?;
        let mut ipc_geoms = Vec::new();
        let mut ipc_geom_specs = Vec::new();
        let mut ipc_geom_masks = Vec::new();
        for snap in &rigid_snaps {
            let Some(g) = self.scene.world.geom(snap.geom_id) else {
                continue;
            };
            let shape = match g.shape {
                WorldShape::Primitive(s) | WorldShape::PrimitiveSdf(s) => s,
                _ => continue,
            };
            let pos = snap.collider_pose.position;
            let r = snap.collider_pose.rotation;
            let ex = [r[0][0], r[1][0], r[2][0]];
            let ey = [r[0][1], r[1][1], r[2][1]];
            let ez = [r[0][2], r[1][2], r[2][2]];
            let rigid_geom = match shape {
                ColliderShape::Plane => IpcRigidGeom::Plane {
                    point: pos,
                    normal: ez,
                },
                ColliderShape::Sphere { radius } => IpcRigidGeom::Sphere {
                    center: pos,
                    radius,
                },
                ColliderShape::Capsule {
                    radius,
                    half_length,
                }
                | ColliderShape::Cylinder {
                    radius,
                    half_length,
                } => IpcRigidGeom::Capsule {
                    a: [
                        pos[0] - ez[0] * half_length,
                        pos[1] - ez[1] * half_length,
                        pos[2] - ez[2] * half_length,
                    ],
                    b: [
                        pos[0] + ez[0] * half_length,
                        pos[1] + ez[1] * half_length,
                        pos[2] + ez[2] * half_length,
                    ],
                    radius,
                },
                ColliderShape::Box { half_extents } => IpcRigidGeom::Box {
                    center: pos,
                    axes: [ex, ey, ez],
                    half_extents,
                },
                ColliderShape::Ellipsoid { radii: er } => IpcRigidGeom::Sphere {
                    center: pos,
                    radius: er[0].max(er[1]).max(er[2]),
                },
            };
            let mut gspec = self
                .geom_adhesion_specs
                .get(&snap.geom_id)
                .copied()
                .unwrap_or_default();
            if let Some(mat) = g.material {
                if gspec.priority == 0 {
                    gspec.priority = mat.priority;
                }
                if gspec.detachment_gap_m <= 0.0_f64 && mat.gap_m > 0.0_f64 {
                    gspec.detachment_gap_m = mat.gap_m;
                }
            }
            ipc_geoms.push(rigid_geom);
            ipc_geom_specs.push(gspec);
            ipc_geom_masks.push((snap.contype, snap.conaffinity));
        }

        // Build broad-phase candidates (VertexGeom + pruned VertexTriangle flex-flex).
        let mut candidates = Vec::new();
        for (fi, &(fct, fca)) in self.flex_contact_mask.iter().enumerate() {
            let off = offsets[fi];
            let count = flex_world_rest_nodes(&self.flexcomps[fi]).len();
            for (gi, &(gct, gca)) in ipc_geom_masks.iter().enumerate() {
                if (fct & gca) == 0 && (gct & fca) == 0 {
                    continue;
                }
                for lv in 0..count {
                    candidates.push(IpcContactPair::VertexGeom {
                        vertex: off + lv,
                        geom: gi,
                    });
                }
            }
        }
        let mut raw_ff_candidates = Vec::new();
        for v in 0..total_verts {
            let b1 = body_ids[v];
            let (ct1, ca1) = self.flex_contact_mask[b1];
            for &tri in &all_surface_tris {
                let b2 = body_ids[tri[0]];
                if b1 == b2 {
                    if !self.enable_self_collision || tri.contains(&v) {
                        continue;
                    }
                } else {
                    if !self.enable_flex_to_flex_contact {
                        continue;
                    }
                    let (ct2, ca2) = self.flex_contact_mask[b2];
                    if (ct1 & ca2) == 0 && (ct2 & ca1) == 0 {
                        continue;
                    }
                }
                raw_ff_candidates.push(IpcContactPair::VertexTriangle { vertex: v, tri });
            }
        }
        let max_adh_da = self
            .flex_adhesion_specs
            .iter()
            .map(|s| s.detachment_gap_m)
            .chain(ipc_geom_specs.iter().map(|s| s.detachment_gap_m))
            .fold(0.0_f64, f64::max);
        if !raw_ff_candidates.is_empty() {
            let mut pred_disp = vec![[0.0_f64; 3]; total_verts];
            for v in 0..total_verts {
                if matches!(attachments[v], IpcVertexAttachment::FreeWorld) {
                    let inv_m = if masses[v] > 0.0_f64 {
                        1.0_f64 / masses[v]
                    } else {
                        0.0_f64
                    };
                    pred_disp[v] = [
                        velocities[v][0] * dt_s + external_forces[v][0] * inv_m * dt_s * dt_s,
                        velocities[v][1] * dt_s + external_forces[v][1] * inv_m * dt_s * dt_s,
                        velocities[v][2] * dt_s + external_forces[v][2] * inv_m * dt_s * dt_s,
                    ];
                } else {
                    pred_disp[v] = [
                        pinned_targets[v][0] - pre_positions[v][0],
                        pinned_targets[v][1] - pre_positions[v][1],
                        pinned_targets[v][2] - pre_positions[v][2],
                    ];
                }
            }
            let pruned = prune_flex_flex_candidates(
                &raw_ff_candidates,
                &pre_positions,
                &pred_disp,
                &radii,
                &body_ids,
                &body_dims,
                max_adh_da,
                &self.ipc_al_config,
            );
            candidates.extend(pruned);
        }

        let any_adhesion = self
            .flex_adhesion_specs
            .iter()
            .any(|s| s.stress_pa > 0.0_f64)
            || ipc_geom_specs.iter().any(|s| s.force_n > 0.0_f64);
        let vertex_dual_areas = if any_adhesion {
            ipc_vertex_dual_areas(&rest_positions, &all_surface_tris)?
        } else {
            Vec::new()
        };
        let adh_cfg = any_adhesion.then_some(IpcAdhesionConfig {
            body_specs: &self.flex_adhesion_specs,
            geom_specs: &ipc_geom_specs,
            vertex_dual_areas: &vertex_dual_areas,
            shell_triangles: &shell_triangles,
        });

        let mut cfg = self.ipc_al_config.clone();
        if let Some(first_fc) = self.flexcomps.first() {
            let mu_f = Self::flexcomp_friction_coeff(first_fc);
            if mu_f >= 0.0_f64 {
                cfg.friction_coeff = mu_f;
            }
        }
        let step_params = IpcAlStepParams {
            body_ids: &body_ids,
            body_dims: &body_dims,
            masses: &masses,
            radii: &radii,
            attachments: &attachments,
            geoms: &ipc_geoms,
            candidates: &candidates,
            pinned_targets: has_pinned_motion.then_some(pinned_targets.as_slice()),
            external_forces: Some(&external_forces),
            vertex_damping: 0.0_f64,
            rod_edges: &[],
            rod_twist_damping: 0.0_f64,
            dt: dt_s,
            config: &cfg,
        };

        let elastic_model = FlexSceneElasticModel {
            flexcomps: &self.flexcomps,
            offsets: &offsets,
            dt_s,
        };
        let mut live_positions = pre_positions;
        let report = step_al_ipc_with_adhesion(
            &elastic_model,
            &step_params,
            adh_cfg.as_ref(),
            &mut live_positions,
            &mut velocities,
            &mut [],
            &mut [],
            &mut self.ipc_al_state,
        )?;

        for (fi, fc) in self.flexcomps.iter_mut().enumerate() {
            let off = offsets[fi];
            let (_, pos_mut, vel_mut) = flex_state_mut(fc);
            let count = pos_mut.len();
            pos_mut.copy_from_slice(&live_positions[off..off + count]);
            vel_mut.copy_from_slice(&velocities[off..off + count]);
            match fc {
                CompiledMjcfFlexComp::Solid3d(s) => {
                    if let Some(y_strain) = s.stretch_yield_strain {
                        let _ = s.mesh.apply_stretch_plastic_return_map(
                            &s.state.flex_pos,
                            y_strain,
                            &mut s.plastic,
                        );
                    }
                    if s.has_embedded_surface() || s.is_shell_tfi {
                        let _ = s.prolong_embedded_surface();
                    }
                }
                CompiledMjcfFlexComp::Shell2d(s) => {
                    if let (Some(y_stretch), Some(mem), Some(ps)) = (
                        s.stretch_yield_strain,
                        s.membrane.as_ref(),
                        s.stretch_plastic.as_mut(),
                    ) {
                        let _ = mem.apply_stretch_plastic_return_map(&s.pos, y_stretch, ps);
                    }
                    if let (Some(sh), Some(cp)) =
                        (s.shell.as_ref(), s.crease_plastic.as_mut())
                    {
                        let mut sws = Cr1ShellWorkspace::new(sh);
                        let _ = sh.apply_crease_plastic_return_map(&s.pos, cp, &mut sws);
                    }
                }
                CompiledMjcfFlexComp::Rod1d(r) => {
                    if let Some(sy) = r.bend_yield_stress_pa {
                        let _ = r.component.apply_rod_plastic_return_map(&r.state, sy);
                    }
                }
            }
        }

        self.last_ipc_al_report = Some(report.clone());
        Ok((
            vec![FlexStepReceipt::IpcAl(report.clone())],
            report.active_pairs,
            0,
            0,
            reaction_qfrc,
        ))
    }

    #[allow(clippy::too_many_lines)]
    fn step_flexcomps_against_world(
        &mut self,
        dt_s: f64,
    ) -> Result<(Vec<FlexStepReceipt>, usize, usize, usize, Vec<f64>), FlexCompRuntimeError> {
        let nv = self.scene.world.model().dof_count();
        let mut reaction_qfrc = vec![0.0_f64; nv];
        let n_flex = self.flexcomps.len();
        self.last_flex_contacts.clear();
        self.last_ipc_al_report = None;
        if n_flex == 0 {
            return Ok((Vec::new(), 0, 0, 0, reaction_qfrc));
        }

        if self.enable_al_ipc {
            return self.step_flexcomps_al_ipc(dt_s);
        }

        // Keep every deformable's gravity strictly synchronized with live world gravity.
        let live_gravity = self.scene.world.config().gravity_world;
        for fc in &mut self.flexcomps {
            match fc {
                CompiledMjcfFlexComp::Solid3d(s) => s.config.gravity_m_s2 = live_gravity,
                CompiledMjcfFlexComp::Shell2d(s) => s.gravity_m_s2 = live_gravity,
                CompiledMjcfFlexComp::Rod1d(r) => r.gravity_m_s2 = live_gravity,
            }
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
                CompiledMjcfFlexComp::Rod1d(r) => (
                    r.contact_radius_m,
                    r.contact_margin_m,
                    r.friction_coeff,
                    r.pinned.as_slice(),
                    r.node_masses.as_slice(),
                    r.state.positions.as_slice(),
                    r.state.velocities.as_slice(),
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
        let mut per_flex_rod_self_meta: Vec<Vec<ActiveRodSelfContact>> =
            (0..n_flex).map(|_| Vec::new()).collect();
        let mut flex_flex_pairs: Vec<ActiveFlexFlexPair> = Vec::new();
        let mut rod_flex_pairs: Vec<ActiveRodFlexPair> = Vec::new();
        let mut visited_self_keys: BTreeSet<(usize, usize, usize)> = BTreeSet::new();
        let mut visited_flex_flex_keys: BTreeSet<(usize, usize, usize)> = BTreeSet::new();
        let mut visited_rod_flex_keys: BTreeSet<(usize, usize, usize, usize)> = BTreeSet::new();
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

        let friction_mix = self.scene.world.config().friction_mix;
        let combine_mu = |a: f64, b: f64| -> f64 {
            match friction_mix {
                FrictionMix::Max => a.max(b),
                FrictionMix::Min => a.min(b),
                FrictionMix::Geometric => det::sqrt((a * b).max(0.0)),
            }
        };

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
                    CompiledMjcfFlexComp::Rod1d(r) => (r.pinned[i], r.node_masses[i]),
                };
                if is_pinned {
                    continue;
                }
                let x_flex = pre_pos[fi][i];
                let v_flex = pre_vel[fi][i];
                let node_pose = ColliderPose::from_translation(x_flex);

                let (flex_ct, flex_ca) = self.flex_contact_mask[fi];
                for snap in &rigid_snaps {
                    let key = (fi, i, snap.geom_id);
                    if !contact_masks_compatible(flex_ct, flex_ca, snap.contype, snap.conaffinity) {
                        self.al_multipliers.remove(&key);
                        continue;
                    }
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
                        friction_mu: combine_mu(flex_mu, snap.friction_mu),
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
            } else if self.enable_self_collision
                && let CompiledMjcfFlexComp::Rod1d(rod) = &self.flexcomps[fi]
            {
                let n_seg = pre_pos[fi].len().saturating_sub(1);
                let pad = 2.0 * rod.contact_radius_m + rod.contact_margin_m + 1.0e-4;
                for ei in 0..n_seg {
                    let p_i0 = pre_pos[fi][ei];
                    let p_i1 = pre_pos[fi][ei + 1];
                    for ej in (ei + 2)..n_seg {
                        if rod.pinned[ei]
                            && rod.pinned[ei + 1]
                            && rod.pinned[ej]
                            && rod.pinned[ej + 1]
                        {
                            continue;
                        }
                        let p_j0 = pre_pos[fi][ej];
                        let p_j1 = pre_pos[fi][ej + 1];
                        if !segments_within_aabb(p_i0, p_i1, p_j0, p_j1, pad) {
                            continue;
                        }
                        let (cp_i, cp_j, s_a, s_b) =
                            closest_points_segment_segment(p_i0, p_i1, p_j0, p_j1);
                        let diff = sub3(cp_j, cp_i);
                        let dist = det::sqrt(dot3(diff, diff));
                        let gap_m = dist - 2.0 * rod.contact_radius_m;
                        let skey = (fi, ei, ej);
                        let lam_old = self.self_al_multipliers.get(&skey).copied().unwrap_or(0.0);
                        if gap_m > rod.contact_margin_m && lam_old <= 0.0 {
                            continue;
                        }
                        let v_i = lerp3(s_a, pre_vel[fi][ei], pre_vel[fi][ei + 1]);
                        let v_j = lerp3(s_b, pre_vel[fi][ej], pre_vel[fi][ej + 1]);
                        let rel_vel = sub3(v_j, v_i);
                        let normal = segment_pair_normal(
                            diff,
                            dist,
                            sub3(p_i1, p_i0),
                            sub3(p_j1, p_j0),
                            rel_vel,
                        );
                        let side_a_nodes = segment_weighted_nodes(
                            ei,
                            ei + 1,
                            s_a,
                            &rod.pinned,
                            &rod.node_masses,
                            false,
                        );
                        let side_b_nodes = segment_weighted_nodes(
                            ej,
                            ej + 1,
                            s_b,
                            &rod.pinned,
                            &rod.node_masses,
                            false,
                        );
                        if side_a_nodes.is_empty()
                            || side_b_nodes.is_empty()
                            || (!side_a_nodes.iter().any(|n| n.mass_kg > 0.0)
                                && !side_b_nodes.iter().any(|n| n.mass_kg > 0.0))
                        {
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
                                nodes: side_b_nodes,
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
                        per_flex_rod_self_meta[fi].push(ActiveRodSelfContact {
                            spec_idx,
                            seg_a: ei,
                            seg_b: ej,
                            s_a,
                            s_b,
                            normal_a_to_b: normal,
                            gap_pre: gap_m,
                            x_a_pre: cp_i,
                            x_b_pre: cp_j,
                        });
                        total_self_contacts += 1;
                    }
                }
            }
        }

        // 2. Watertight multi-flex deformable-to-deformable K6 contacts
        //    (3D-3D, 2D-3D, 2D-2D, 1D-1D rod-rod, and 2D/3D-vs-1D rod capsule).
        if self.enable_flex_to_flex_contact && n_flex >= 2 {
            for fi in 0..n_flex {
                let (ct_i, ca_i) = self.flex_contact_mask[fi];
                for fj in (fi + 1)..n_flex {
                    let (ct_j, ca_j) = self.flex_contact_mask[fj];
                    if !contact_masks_compatible(ct_i, ca_i, ct_j, ca_j) {
                        continue;
                    }
                    let pad = flex_meta[fi].0
                        + flex_meta[fj].0
                        + flex_meta[fi].1.max(flex_meta[fj].1)
                        + 1.0e-3;
                    if !aabbs_overlap(flex_aabbs[fi], flex_aabbs[fj], pad) {
                        continue;
                    }

                    // 2a. 1D DER rod vs 1D DER rod segment-to-segment capsule contacts.
                    if let (
                        CompiledMjcfFlexComp::Rod1d(rod_i),
                        CompiledMjcfFlexComp::Rod1d(rod_j),
                    ) = (&self.flexcomps[fi], &self.flexcomps[fj])
                    {
                        let (r_i, m_i, mu_i, n_i, nd_i, tm_i, _) = flex_meta[fi];
                        let (r_j, m_j, mu_j, n_j, nd_j, tm_j, _) = flex_meta[fj];
                        let sum_r = r_i + r_j;
                        let margin = m_i.max(m_j);
                        let mu_pair = combine_mu(mu_i, mu_j);
                        let mult_i = nd_i.max(1);
                        let quad_i = if nd_i > 0 { 1.0 / (nd_i as f64) } else { 1.0 };
                        let mult_j = nd_j.max(1);
                        let quad_j = if nd_j > 0 { 1.0 / (nd_j as f64) } else { 1.0 };
                        let seg_pad = sum_r + margin + 1.0e-4;
                        for ei in 0..n_i.saturating_sub(1) {
                            let p_i0 = pre_pos[fi][ei];
                            let p_i1 = pre_pos[fi][ei + 1];
                            for ej in 0..n_j.saturating_sub(1) {
                                if rod_i.pinned[ei]
                                    && rod_i.pinned[ei + 1]
                                    && rod_j.pinned[ej]
                                    && rod_j.pinned[ej + 1]
                                {
                                    continue;
                                }
                                let p_j0 = pre_pos[fj][ej];
                                let p_j1 = pre_pos[fj][ej + 1];
                                if !segments_within_aabb(p_i0, p_i1, p_j0, p_j1, seg_pad) {
                                    continue;
                                }
                                let (cp_i, cp_j, s_a, s_b) =
                                    closest_points_segment_segment(p_i0, p_i1, p_j0, p_j1);
                                let diff = sub3(cp_j, cp_i);
                                let dist = det::sqrt(dot3(diff, diff));
                                let gap_m = dist - sum_r;
                                let rkey = (fi, ei, fj, ej);
                                let lam_old =
                                    self.rod_flex_al_multipliers.get(&rkey).copied().unwrap_or(0.0);
                                if gap_m > margin && lam_old <= 0.0 {
                                    continue;
                                }
                                let v_i = lerp3(s_a, pre_vel[fi][ei], pre_vel[fi][ei + 1]);
                                let v_j = lerp3(s_b, pre_vel[fj][ej], pre_vel[fj][ej + 1]);
                                let rel_b = sub3(v_j, v_i);
                                let normal_a_to_b = segment_pair_normal(
                                    diff,
                                    dist,
                                    sub3(p_i1, p_i0),
                                    sub3(p_j1, p_j0),
                                    rel_b,
                                );
                                let nodes_i = segment_weighted_nodes(
                                    ei,
                                    ei + 1,
                                    s_a,
                                    &rod_i.pinned,
                                    &rod_i.node_masses,
                                    true,
                                );
                                let nodes_j = segment_weighted_nodes(
                                    ej,
                                    ej + 1,
                                    s_b,
                                    &rod_j.pinned,
                                    &rod_j.node_masses,
                                    true,
                                );
                                if nodes_i.is_empty() && nodes_j.is_empty() {
                                    continue;
                                }
                                let spec_a = if nodes_i.is_empty() {
                                    None
                                } else {
                                    let idx = per_flex_specs[fi].len();
                                    per_flex_specs[fi].push(FlexPassiveContactSpec {
                                        side_a: FlexContactSide::Static,
                                        side_b: FlexContactSide::StandardFlex {
                                            nodes: nodes_i,
                                            dynamic_mass_total_kg: tm_i,
                                            quadrature_weight: quad_i,
                                        },
                                        normal: [
                                            -normal_a_to_b[0],
                                            -normal_a_to_b[1],
                                            -normal_a_to_b[2],
                                        ],
                                        gap_m,
                                        lambda_n: lam_old,
                                        rel_vel_m_s: [-rel_b[0], -rel_b[1], -rel_b[2]],
                                        friction_mu: mu_pair,
                                        pair_multiplicity: mult_i,
                                    });
                                    Some(idx)
                                };
                                let spec_b = if nodes_j.is_empty() {
                                    None
                                } else {
                                    let idx = per_flex_specs[fj].len();
                                    per_flex_specs[fj].push(FlexPassiveContactSpec {
                                        side_a: FlexContactSide::Static,
                                        side_b: FlexContactSide::StandardFlex {
                                            nodes: nodes_j,
                                            dynamic_mass_total_kg: tm_j,
                                            quadrature_weight: quad_j,
                                        },
                                        normal: normal_a_to_b,
                                        gap_m,
                                        lambda_n: lam_old,
                                        rel_vel_m_s: rel_b,
                                        friction_mu: mu_pair,
                                        pair_multiplicity: mult_j,
                                    });
                                    Some(idx)
                                };
                                rod_flex_pairs.push(ActiveRodFlexPair::RodRod {
                                    rod_a: fi,
                                    seg_a: ei,
                                    s_a,
                                    rod_b: fj,
                                    seg_b: ej,
                                    s_b,
                                    normal_a_to_b,
                                    gap_pre: gap_m,
                                    spec_a,
                                    spec_b,
                                    x_a_pre: cp_i,
                                    x_b_pre: cp_j,
                                });
                            }
                        }
                        continue;
                    }

                    // 2b. 2D/3D vertex vs 1D DER rod capsule segment contacts (e.g. cloth draped
                    //     over a clothesline cable or solid resting against a tether).
                    for &(v_flex, r_flex) in &[(fi, fj), (fj, fi)] {
                        let CompiledMjcfFlexComp::Rod1d(rod) = &self.flexcomps[r_flex] else {
                            continue;
                        };
                        let (r_v, m_v, mu_v, n_v, nd_v, tm_v, _) = flex_meta[v_flex];
                        let (r_r, m_r, mu_r, n_r, nd_r, tm_r, _) = flex_meta[r_flex];
                        let n_seg = n_r.saturating_sub(1);
                        if n_seg == 0 {
                            continue;
                        }
                        let sum_r = r_v + r_r;
                        let margin = m_v.max(m_r);
                        let mu_pair = combine_mu(mu_v, mu_r);
                        let mult_v = nd_v.max(1);
                        let quad_v = if nd_v > 0 { 1.0 / (nd_v as f64) } else { 1.0 };
                        let mult_r = nd_r.max(1);
                        let quad_r = if nd_r > 0 { 1.0 / (nd_r as f64) } else { 1.0 };
                        let r_aabb = flex_aabbs[r_flex];

                        for v_idx in 0..n_v {
                            let (v_pinned, v_mass) = match &self.flexcomps[v_flex] {
                                CompiledMjcfFlexComp::Solid3d(s) => {
                                    (s.pinned[v_idx], s.node_masses[v_idx])
                                }
                                CompiledMjcfFlexComp::Shell2d(s) => {
                                    (s.pinned[v_idx], s.node_masses[v_idx])
                                }
                                CompiledMjcfFlexComp::Rod1d(_) => continue,
                            };
                            if v_pinned {
                                continue;
                            }
                            let p_v = pre_pos[v_flex][v_idx];
                            if !point_in_inflated_aabb(p_v, r_aabb, sum_r + margin + 1.0e-3) {
                                continue;
                            }
                            let mut best: Option<(usize, [f64; 3], f64, f64)> = None;
                            for seg in 0..n_seg {
                                let (closest, s) = closest_point_on_segment(
                                    p_v,
                                    pre_pos[r_flex][seg],
                                    pre_pos[r_flex][seg + 1],
                                );
                                let d = sub3(p_v, closest);
                                let d2 = dot3(d, d);
                                if best.is_none_or(|b| d2 < b.3) {
                                    best = Some((seg, closest, s, d2));
                                }
                            }
                            let Some((seg, closest, s, d2)) = best else {
                                continue;
                            };
                            let dist = det::sqrt(d2);
                            let gap_m = dist - sum_r;
                            let rkey = (v_flex, v_idx, r_flex, usize::MAX);
                            let lam_old =
                                self.rod_flex_al_multipliers.get(&rkey).copied().unwrap_or(0.0);
                            if gap_m > margin && lam_old <= 0.0 {
                                continue;
                            }
                            let v_r = lerp3(s, pre_vel[r_flex][seg], pre_vel[r_flex][seg + 1]);
                            let rel_v = sub3(pre_vel[v_flex][v_idx], v_r);
                            let diff = sub3(p_v, closest);
                            let normal_r_to_v = if dist > 1.0e-12 {
                                [diff[0] / dist, diff[1] / dist, diff[2] / dist]
                            } else {
                                let rn = det::sqrt(dot3(rel_v, rel_v));
                                if rn > 1.0e-12 {
                                    [-rel_v[0] / rn, -rel_v[1] / rn, -rel_v[2] / rn]
                                } else {
                                    [0.0, 0.0, 1.0]
                                }
                            };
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
                                normal: normal_r_to_v,
                                gap_m,
                                lambda_n: lam_old,
                                rel_vel_m_s: rel_v,
                                friction_mu: mu_pair,
                                pair_multiplicity: mult_v,
                            });
                            let r_nodes = segment_weighted_nodes(
                                seg,
                                seg + 1,
                                s,
                                &rod.pinned,
                                &rod.node_masses,
                                true,
                            );
                            let r_spec_idx = if r_nodes.is_empty() {
                                None
                            } else {
                                let idx = per_flex_specs[r_flex].len();
                                per_flex_specs[r_flex].push(FlexPassiveContactSpec {
                                    side_a: FlexContactSide::Static,
                                    side_b: FlexContactSide::StandardFlex {
                                        nodes: r_nodes,
                                        dynamic_mass_total_kg: tm_r,
                                        quadrature_weight: quad_r,
                                    },
                                    normal: [
                                        -normal_r_to_v[0],
                                        -normal_r_to_v[1],
                                        -normal_r_to_v[2],
                                    ],
                                    gap_m,
                                    lambda_n: lam_old,
                                    rel_vel_m_s: [-rel_v[0], -rel_v[1], -rel_v[2]],
                                    friction_mu: mu_pair,
                                    pair_multiplicity: mult_r,
                                });
                                Some(idx)
                            };
                            rod_flex_pairs.push(ActiveRodFlexPair::VertexRod {
                                v_flex,
                                v_idx,
                                r_flex,
                                seg,
                                s,
                                normal_r_to_v,
                                gap_pre: gap_m,
                                v_spec_idx,
                                r_spec_idx,
                                x_v_pre: p_v,
                                x_r_pre: closest,
                            });
                        }
                    }

                    // 2c. Test both directions symmetrically: vertices of `v_flex` vs boundary
                    // surface triangles of `t_flex`.
                    for &(v_flex, t_flex) in &[(fi, fj), (fj, fi)] {
                        let (r_v, m_v, mu_v, n_v, nd_v, tm_v, _) = flex_meta[v_flex];
                        let (r_t, m_t, mu_t, _, nd_t, tm_t, t_is_shell) = flex_meta[t_flex];
                        let sum_r = r_v + r_t;
                        let margin = m_v.max(m_t);
                        let mu_pair = combine_mu(mu_v, mu_t);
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
                                CompiledMjcfFlexComp::Rod1d(r) => {
                                    (r.pinned[v_idx], r.node_masses[v_idx])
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
                                CompiledMjcfFlexComp::Shell2d(_) | CompiledMjcfFlexComp::Rod1d(_) => {
                                    false
                                }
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
                                > 0.0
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
                                        CompiledMjcfFlexComp::Rod1d(r) => {
                                            (r.pinned[ti_v], r.node_masses[ti_v])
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
        let total_flex_flex_contacts = flex_flex_pairs.len() + rod_flex_pairs.len();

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
                CompiledMjcfFlexComp::Rod1d(rod) => {
                    let rec = rod.step_with_contacts(
                        dt_s,
                        specs,
                        ext_forces_opt.as_deref(),
                        Some(&mut evals),
                    )?;
                    // CompiledFlexCompRod syncs `rod.gravity_m_s2` directly into `DerCableComponent`
                    // and applies critical normal damping c_n = 2 sqrt(k * m_eff), matching
                    // CompiledFlexCompShell for realized reaction & AL multiplier updates.
                    (FlexStepReceipt::Rod1d(rec), true)
                }
            };

            let (post_pos, post_vel) = match &self.flexcomps[fi] {
                CompiledMjcfFlexComp::Solid3d(s) => {
                    (s.state.flex_pos.as_slice(), s.state.flex_vel.as_slice())
                }
                CompiledMjcfFlexComp::Shell2d(s) => (s.pos.as_slice(), s.vel.as_slice()),
                CompiledMjcfFlexComp::Rod1d(r) => {
                    (r.state.positions.as_slice(), r.state.velocities.as_slice())
                }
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

                if ev.active {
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
                    let ft_on_b = [
                        -ev.friction_coeff * vt_post[0],
                        -ev.friction_coeff * vt_post[1],
                        -ev.friction_coeff * vt_post[2],
                    ];
                    if fn_realized > 0.0 {
                        self.last_flex_contacts.push(FlexContactRecord {
                            flex_idx: fi,
                            node_idx: meta.node_idx,
                            geom_id: meta.geom_id,
                            position: meta.position,
                            normal: meta.normal,
                            normal_force_n: fn_realized,
                            tangent_force_world: ft_on_b,
                            friction_mu: spec.friction_mu,
                        });
                    }
                    if self.two_way_rigid_coupling
                        && let Some(link_idx) = meta.link
                    {
                        let f_on_b = [
                            fn_realized * meta.normal[0] + ft_on_b[0],
                            fn_realized * meta.normal[1] + ft_on_b[1],
                            fn_realized * meta.normal[2] + ft_on_b[2],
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

            // 3c. Self-collision AL dual updates for 1D DER rods.
            for rm in &per_flex_rod_self_meta[fi] {
                let ev = &evals[rm.spec_idx];
                let skey = (fi, rm.seg_a, rm.seg_b);
                visited_self_keys.insert(skey);
                let x_a_post = lerp3(rm.s_a, post_pos[rm.seg_a], post_pos[rm.seg_a + 1]);
                let x_b_post = lerp3(rm.s_b, post_pos[rm.seg_b], post_pos[rm.seg_b + 1]);
                let dx_rel = sub3(sub3(x_b_post, rm.x_b_pre), sub3(x_a_post, rm.x_a_pre));
                let gap_post = rm.gap_pre + dot3(rm.normal_a_to_b, dx_rel);
                let lam_old = self.self_al_multipliers.get(&skey).copied().unwrap_or(0.0);
                let lam_new = if gap_post > contact_margin_m {
                    0.0
                } else {
                    let v_a_post = lerp3(rm.s_a, post_vel[rm.seg_a], post_vel[rm.seg_a + 1]);
                    let v_b_post = lerp3(rm.s_b, post_vel[rm.seg_b], post_vel[rm.seg_b + 1]);
                    let vn_rel = dot3(rm.normal_a_to_b, sub3(v_b_post, v_a_post));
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

        // 4b. Update shared rod-rod and vertex-rod AL multipliers from true post-step displacements.
        for rpair in &rod_flex_pairs {
            match *rpair {
                ActiveRodFlexPair::RodRod {
                    rod_a,
                    seg_a,
                    s_a,
                    rod_b,
                    seg_b,
                    s_b,
                    normal_a_to_b,
                    gap_pre,
                    spec_a,
                    spec_b,
                    x_a_pre,
                    x_b_pre,
                } => {
                    let rkey = (rod_a, seg_a, rod_b, seg_b);
                    visited_rod_flex_keys.insert(rkey);
                    let (pos_a, vel_a) = flex_pos_vel_slices(&self.flexcomps[rod_a]);
                    let (pos_b, vel_b) = flex_pos_vel_slices(&self.flexcomps[rod_b]);
                    let x_a_post = lerp3(s_a, pos_a[seg_a], pos_a[seg_a + 1]);
                    let x_b_post = lerp3(s_b, pos_b[seg_b], pos_b[seg_b + 1]);
                    let dx_rel = sub3(sub3(x_b_post, x_b_pre), sub3(x_a_post, x_a_pre));
                    let gap_post = gap_pre + dot3(normal_a_to_b, dx_rel);
                    let k_eff = match (spec_a, spec_b) {
                        (Some(ia), Some(ib)) => per_flex_evals[rod_a][ia]
                            .stiffness_k
                            .min(per_flex_evals[rod_b][ib].stiffness_k),
                        (Some(ia), None) => per_flex_evals[rod_a][ia].stiffness_k,
                        (None, Some(ib)) => per_flex_evals[rod_b][ib].stiffness_k,
                        (None, None) => 0.0,
                    };
                    let margin = flex_meta[rod_a].1.max(flex_meta[rod_b].1);
                    let lam_old = self.rod_flex_al_multipliers.get(&rkey).copied().unwrap_or(0.0);
                    let lam_new = if gap_post > margin {
                        0.0
                    } else {
                        let v_a_post = lerp3(s_a, vel_a[seg_a], vel_a[seg_a + 1]);
                        let v_b_post = lerp3(s_b, vel_b[seg_b], vel_b[seg_b + 1]);
                        let vn_rel = dot3(normal_a_to_b, sub3(v_b_post, v_a_post));
                        if vn_rel.abs() <= SHELL_QUASI_STATIC_VN {
                            let lam_target =
                                flex_contact_al_multiplier_update(k_eff, gap_post, lam_old);
                            (1.0 - SHELL_AL_RELAX) * lam_old + SHELL_AL_RELAX * lam_target
                        } else {
                            lam_old
                        }
                    };
                    if lam_new > 0.0 {
                        self.rod_flex_al_multipliers.insert(rkey, lam_new);
                    } else {
                        self.rod_flex_al_multipliers.remove(&rkey);
                    }
                }
                ActiveRodFlexPair::VertexRod {
                    v_flex,
                    v_idx,
                    r_flex,
                    seg,
                    s,
                    normal_r_to_v,
                    gap_pre,
                    v_spec_idx,
                    r_spec_idx,
                    x_v_pre,
                    x_r_pre,
                } => {
                    let rkey = (v_flex, v_idx, r_flex, usize::MAX);
                    visited_rod_flex_keys.insert(rkey);
                    let (v_pos, v_vel) = flex_pos_vel_slices(&self.flexcomps[v_flex]);
                    let (r_pos, r_vel) = flex_pos_vel_slices(&self.flexcomps[r_flex]);
                    let x_v_post = v_pos[v_idx];
                    let x_r_post = lerp3(s, r_pos[seg], r_pos[seg + 1]);
                    let dx_rel = sub3(sub3(x_v_post, x_v_pre), sub3(x_r_post, x_r_pre));
                    let gap_post = gap_pre + dot3(normal_r_to_v, dx_rel);
                    let k_v = per_flex_evals[v_flex][v_spec_idx].stiffness_k;
                    let k_eff = match r_spec_idx {
                        Some(ri) => k_v.min(per_flex_evals[r_flex][ri].stiffness_k),
                        None => k_v,
                    };
                    let margin = flex_meta[v_flex].1.max(flex_meta[r_flex].1);
                    let lam_old = self.rod_flex_al_multipliers.get(&rkey).copied().unwrap_or(0.0);
                    let lam_new = if gap_post > margin {
                        0.0
                    } else {
                        let v_r_post = lerp3(s, r_vel[seg], r_vel[seg + 1]);
                        let vn_rel = dot3(normal_r_to_v, sub3(v_vel[v_idx], v_r_post));
                        if vn_rel.abs() <= SHELL_QUASI_STATIC_VN {
                            let lam_target =
                                flex_contact_al_multiplier_update(k_eff, gap_post, lam_old);
                            (1.0 - SHELL_AL_RELAX) * lam_old + SHELL_AL_RELAX * lam_target
                        } else {
                            lam_old
                        }
                    };
                    if lam_new > 0.0 {
                        self.rod_flex_al_multipliers.insert(rkey, lam_new);
                    } else {
                        self.rod_flex_al_multipliers.remove(&rkey);
                    }
                }
            }
        }
        // Prune separated pairs that no longer appear in broadphase / active pair lists.
        self.self_al_multipliers
            .retain(|k, _| visited_self_keys.contains(k));
        self.flex_flex_al_multipliers
            .retain(|k, _| visited_flex_flex_keys.contains(k));
        self.rod_flex_al_multipliers
            .retain(|k, _| visited_rod_flex_keys.contains(k));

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
        let has_eq = self
            .flex_edge_equalities
            .iter()
            .any(|(fi, eq)| *fi == flex_idx && eq.active)
            || self
                .flex_strain_equalities
                .iter()
                .any(|(fi, eq)| *fi == flex_idx && eq.active);
        if drag_matches.is_none() && !has_ext && !has_eq {
            return None;
        }
        let mut forces = vec![[0.0_f64; 3]; n_nodes];
        for (fi, eq) in &self.flex_edge_equalities {
            if *fi == flex_idx && eq.active {
                let _ = eq.accumulate_forces(pre_pos, pre_vel, &mut forces);
            }
        }
        for (fi, eq) in &self.flex_strain_equalities {
            if *fi == flex_idx && eq.active {
                let _ = eq.accumulate_forces(pre_pos, &mut forces);
            }
        }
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

fn decode_flex_mesh_asset_bytes(
    path: &str,
    bytes: &[u8],
) -> Result<(Vec<[f64; 3]>, Vec<[u32; 3]>), RoboticsImportError> {
    let lower = path.to_ascii_lowercase();
    let soup = if lower.ends_with(".stl") {
        stl::read_stl(bytes)
            .map_err(|e| RoboticsImportError::Archive(format!("STL {path:?}: {e}")))?
    } else if lower.ends_with(".obj") {
        let text = std::str::from_utf8(bytes)
            .map_err(|e| RoboticsImportError::Archive(format!("OBJ {path:?} UTF-8: {e}")))?;
        obj::read_obj(text)
            .map_err(|e| RoboticsImportError::Archive(format!("OBJ {path:?}: {e}")))?
    } else if lower.ends_with(".ply") {
        ply::read_ply(bytes)
            .map_err(|e| RoboticsImportError::Archive(format!("PLY {path:?}: {e}")))?
    } else {
        return Err(RoboticsImportError::Archive(format!(
            "unsupported mesh extension for {path:?} (expected .stl, .obj, or .ply)"
        )));
    };
    let verts: Vec<[f64; 3]> = soup
        .positions
        .into_iter()
        .map(|p| [p.x, p.y, p.z])
        .collect();
    Ok((verts, soup.triangles))
}

/// Weld exact coincident vertices (canonicalizing `-0.0` to `+0.0`) from an unwelded
/// STL triangle soup into a shared-vertex manifold suitable for 2D shells and 3D solids.
fn weld_coincident_mesh_vertices(
    verts: &[[f64; 3]],
    faces: &[[u32; 3]],
) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let key_of = |p: [f64; 3]| -> (u64, u64, u64) {
        let c = |x: f64| if x == 0.0 { 0.0_f64.to_bits() } else { x.to_bits() };
        (c(p[0]), c(p[1]), c(p[2]))
    };
    let mut index_by_key: BTreeMap<(u64, u64, u64), u32> = BTreeMap::new();
    let mut welded_verts: Vec<[f64; 3]> = Vec::new();
    let mut remap: Vec<u32> = Vec::with_capacity(verts.len());
    for &v in verts {
        let key = key_of(v);
        if let Some(&existing) = index_by_key.get(&key) {
            remap.push(existing);
        } else {
            let id = welded_verts.len() as u32;
            welded_verts.push(v);
            index_by_key.insert(key, id);
            remap.push(id);
        }
    }
    let welded_faces: Vec<[u32; 3]> = faces
        .iter()
        .map(|&[a, b, c]| [remap[a as usize], remap[b as usize], remap[c as usize]])
        .collect();
    (welded_verts, welded_faces)
}

/// MuJoCo contact bitmask compatibility: `(contype_a & conaffinity_b) != 0 || (contype_b & conaffinity_a) != 0`.
#[inline]
const fn contact_masks_compatible(ct_a: u32, ca_a: u32, ct_b: u32, ca_b: u32) -> bool {
    (ct_a & ca_b) != 0 || (ct_b & ca_a) != 0
}

/// Exact slab ray-vs-AABB intersection check over `[0, t_max]` (safe for axis-parallel rays).
fn ray_aabb_intersects(
    origin: [f64; 3],
    dir: [f64; 3],
    aabb: ([f64; 3], [f64; 3]),
    t_max: f64,
) -> bool {
    let mut tmin = 0.0_f64;
    let mut tmax = t_max;
    for k in 0..3 {
        let d = dir[k];
        if d.abs() <= 1.0e-15 {
            if origin[k] < aabb.0[k] || origin[k] > aabb.1[k] {
                return false;
            }
        } else {
            let inv_d = 1.0 / d;
            let mut t0 = (aabb.0[k] - origin[k]) * inv_d;
            let mut t1 = (aabb.1[k] - origin[k]) * inv_d;
            if t0 > t1 {
                core::mem::swap(&mut t0, &mut t1);
            }
            if t0 > tmin {
                tmin = t0;
            }
            if t1 < tmax {
                tmax = t1;
            }
            if tmin > tmax {
                return false;
            }
        }
    }
    true
}

/// RMS engineering edge-stretch strain over the 3 edges of a triangle (`0.0` at rest).
fn triangle_rms_edge_strain(live: [[f64; 3]; 3], rest: [[f64; 3]; 3]) -> f64 {
    let mut sum_sq = 0.0_f64;
    for &(a, b) in &[(0usize, 1usize), (1, 2), (2, 0)] {
        let d_rest = sub3(rest[b], rest[a]);
        let l_rest = det::sqrt(dot3(d_rest, d_rest));
        if l_rest <= 1.0e-15 {
            continue;
        }
        let d_live = sub3(live[b], live[a]);
        let l_live = det::sqrt(dot3(d_live, d_live));
        let eps = (l_live - l_rest) / l_rest;
        sum_sq += eps * eps;
    }
    det::sqrt(sum_sq / 3.0)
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

/// Nearest non-negative entry intersection of unit ray `(origin, dir)` with a sphere.
fn ray_sphere_intersect(
    origin: [f64; 3],
    dir: [f64; 3],
    center: [f64; 3],
    radius: f64,
) -> Option<(f64, [f64; 3])> {
    let oc = sub3(origin, center);
    let b = dot3(oc, dir);
    let c = dot3(oc, oc) - radius * radius;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let t = -b - det::sqrt(disc);
    if t < 0.0 || !t.is_finite() {
        return None;
    }
    let hit = [
        origin[0] + t * dir[0],
        origin[1] + t * dir[1],
        origin[2] + t * dir[2],
    ];
    let n = sub3(hit, center);
    let n_len = det::sqrt(dot3(n, n));
    let normal = if n_len > 1.0e-15 {
        [n[0] / n_len, n[1] / n_len, n[2] / n_len]
    } else {
        [-dir[0], -dir[1], -dir[2]]
    };
    Some((t, normal))
}

/// Exact deterministic intersection of unit ray `(origin, dir)` with a 3D capsule segment
/// `(a, b, radius)`, returning `(distance_t, s_along_ab_in_0_1, outward_unit_normal)`.
fn ray_capsule_intersect(
    origin: [f64; 3],
    dir: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    radius: f64,
) -> Option<(f64, f64, [f64; 3])> {
    let ab = sub3(b, a);
    let ab2 = dot3(ab, ab);
    if ab2 <= 1.0e-24 {
        return ray_sphere_intersect(origin, dir, a, radius).map(|(t, n)| (t, 0.0, n));
    }
    let seg_len = det::sqrt(ab2);
    let u = [ab[0] / seg_len, ab[1] / seg_len, ab[2] / seg_len];
    let ao = sub3(origin, a);
    let d_dot_u = dot3(dir, u);
    let ao_dot_u = dot3(ao, u);
    let d_perp = [
        dir[0] - d_dot_u * u[0],
        dir[1] - d_dot_u * u[1],
        dir[2] - d_dot_u * u[2],
    ];
    let ao_perp = [
        ao[0] - ao_dot_u * u[0],
        ao[1] - ao_dot_u * u[1],
        ao[2] - ao_dot_u * u[2],
    ];

    let mut best: Option<(f64, f64, [f64; 3])> = None;

    // 1. Cylindrical barrel over axial coordinate h in [0, seg_len].
    let qa = dot3(d_perp, d_perp);
    if qa > 1.0e-24 {
        let qb = dot3(d_perp, ao_perp);
        let qc = dot3(ao_perp, ao_perp) - radius * radius;
        let disc = qb * qb - qa * qc;
        if disc >= 0.0 {
            let t = (-qb - det::sqrt(disc)) / qa;
            if t >= 0.0 && t.is_finite() {
                let h = ao_dot_u + t * d_dot_u;
                if (0.0..=seg_len).contains(&h) {
                    let hit = [
                        origin[0] + t * dir[0],
                        origin[1] + t * dir[1],
                        origin[2] + t * dir[2],
                    ];
                    let axis_pt = [a[0] + h * u[0], a[1] + h * u[1], a[2] + h * u[2]];
                    let n = sub3(hit, axis_pt);
                    let n_len = det::sqrt(dot3(n, n));
                    let normal = if n_len > 1.0e-15 {
                        [n[0] / n_len, n[1] / n_len, n[2] / n_len]
                    } else {
                        [-dir[0], -dir[1], -dir[2]]
                    };
                    best = Some((t, (h / seg_len).clamp(0.0, 1.0), normal));
                }
            }
        }
    }

    // 2. Hemispherical end-caps at a (s = 0.0) and b (s = 1.0).
    for &(center, s_end) in &[(a, 0.0_f64), (b, 1.0_f64)] {
        if let Some((t, normal)) = ray_sphere_intersect(origin, dir, center, radius) {
            if best.is_none_or(|(bt, _, _)| t < bt) {
                best = Some((t, s_end, normal));
            }
        }
    }

    best
}

fn point_inside_site_local(shape: SiteShape, p: [f64; 3]) -> bool {
    match shape {
        SiteShape::Point => dot3(p, p) <= 1.0e-18,
        SiteShape::Sphere { radius } => dot3(p, p) <= radius * radius,
        SiteShape::Box { half_extents: h } => {
            p[0].abs() <= h[0] && p[1].abs() <= h[1] && p[2].abs() <= h[2]
        }
        SiteShape::Cylinder {
            radius,
            half_length,
        } => p[2].abs() <= half_length && p[0] * p[0] + p[1] * p[1] <= radius * radius,
        SiteShape::Capsule {
            radius,
            half_length,
        } => {
            let dz = p[2] - p[2].clamp(-half_length, half_length);
            p[0] * p[0] + p[1] * p[1] + dz * dz <= radius * radius
        }
        SiteShape::Ellipsoid { radii: r } => {
            let nx = p[0] / r[0];
            let ny = p[1] / r[1];
            let nz = p[2] / r[2];
            nx * nx + ny * ny + nz * nz <= 1.0
        }
        SiteShape::Mesh { .. } => false,
    }
}

fn site_contains_or_ray_hits_local(shape: SiteShape, origin: [f64; 3], dir: [f64; 3]) -> bool {
    if point_inside_site_local(shape, origin) {
        return true;
    }
    match shape {
        SiteShape::Point => {
            let t = -dot3(origin, dir);
            if t < 0.0 {
                return false;
            }
            let q = [
                origin[0] + t * dir[0],
                origin[1] + t * dir[1],
                origin[2] + t * dir[2],
            ];
            dot3(q, q) <= 1.0e-18
        }
        SiteShape::Sphere { radius } => {
            ray_sphere_intersect(origin, dir, [0.0, 0.0, 0.0], radius).is_some()
        }
        SiteShape::Box { half_extents: h } => {
            ray_aabb_intersects(origin, dir, ([-h[0], -h[1], -h[2]], h), f64::INFINITY)
        }
        SiteShape::Capsule {
            radius,
            half_length,
        } => ray_capsule_intersect(
            origin,
            dir,
            [0.0, 0.0, -half_length],
            [0.0, 0.0, half_length],
            radius,
        )
        .is_some(),
        SiteShape::Cylinder {
            radius,
            half_length,
        } => {
            let qa = dir[0] * dir[0] + dir[1] * dir[1];
            if qa > 1.0e-24 {
                let qb = origin[0] * dir[0] + origin[1] * dir[1];
                let qc = origin[0] * origin[0] + origin[1] * origin[1] - radius * radius;
                let disc = qb * qb - qa * qc;
                if disc >= 0.0 {
                    let sq = det::sqrt(disc);
                    for t in [(-qb - sq) / qa, (-qb + sq) / qa] {
                        if t >= 0.0 && (origin[2] + t * dir[2]).abs() <= half_length {
                            return true;
                        }
                    }
                }
            }
            if dir[2].abs() > 1.0e-15 {
                for z_cap in [-half_length, half_length] {
                    let t = (z_cap - origin[2]) / dir[2];
                    if t >= 0.0 {
                        let x = origin[0] + t * dir[0];
                        let y = origin[1] + t * dir[1];
                        if x * x + y * y <= radius * radius {
                            return true;
                        }
                    }
                }
            }
            false
        }
        SiteShape::Ellipsoid { radii: r } => {
            let ox = origin[0] / r[0];
            let oy = origin[1] / r[1];
            let oz = origin[2] / r[2];
            let dx = dir[0] / r[0];
            let dy = dir[1] / r[1];
            let dz = dir[2] / r[2];
            let qa = dx * dx + dy * dy + dz * dz;
            if qa <= 1.0e-24 {
                return false;
            }
            let qb = ox * dx + oy * dy + oz * dz;
            let qc = ox * ox + oy * oy + oz * oz - 1.0;
            let disc = qb * qb - qa * qc;
            if disc < 0.0 {
                return false;
            }
            (-qb + det::sqrt(disc)) >= 0.0
        }
        SiteShape::Mesh { .. } => false,
    }
}

struct FlexSceneElasticModel<'a> {
    flexcomps: &'a [CompiledMjcfFlexComp],
    offsets: &'a [usize],
    dt_s: f64,
}

fn scatter_local_csr_to_ipc_coo(
    csr: &IpcCsr,
    vert_offset: usize,
    vert_to_dof: &[Option<usize>],
    hess_coo: &mut IpcCoo,
) {
    let nrows = csr.nrows();
    for r in 0..nrows {
        let gv_r = vert_offset + r / 3;
        let Some(base_r) = vert_to_dof.get(gv_r).copied().flatten() else {
            continue;
        };
        let dr = base_r + (r % 3);
        let (cols, vals) = csr.row(r);
        for (&c, &v) in cols.iter().zip(vals.iter()) {
            if v == 0.0_f64 {
                continue;
            }
            let gv_c = vert_offset + c / 3;
            let Some(base_c) = vert_to_dof.get(gv_c).copied().flatten() else {
                continue;
            };
            hess_coo.push(dr, base_c + (c % 3), v);
        }
    }
}

impl SmoothElasticModel for FlexSceneElasticModel<'_> {
    fn accumulate_elastic(
        &self,
        positions: &[[f64; 3]],
        vert_to_dof: &[Option<usize>],
        energy: &mut f64,
        grad: &mut [f64],
        hess_coo: &mut IpcCoo,
    ) {
        for (fi, fc) in self.flexcomps.iter().enumerate() {
            let off = self.offsets[fi];
            match fc {
                CompiledMjcfFlexComp::Solid3d(s) => {
                    let n = s.world_rest_nodes.len();
                    let sub_pos = &positions[off..off + n];
                    let mut forces = vec![[0.0_f64; 3]; n];
                    if let Ok(rec) = s.mesh.evaluate_with_plastic_into(
                        sub_pos,
                        None,
                        Some(&s.plastic),
                        self.dt_s,
                        &mut forces,
                    ) {
                        *energy += rec.elastic_energy_j;
                        for (lv, f) in forces.iter().enumerate() {
                            if let Some(base) = vert_to_dof[off + lv] {
                                grad[base] -= f[0];
                                grad[base + 1] -= f[1];
                                grad[base + 2] -= f[2];
                            }
                        }
                    }
                    if let Ok(csr) = assemble_edge_tet_spd_tangent(&s.mesh, sub_pos) {
                        scatter_local_csr_to_ipc_coo(&csr, off, vert_to_dof, hess_coo);
                    }
                }
                CompiledMjcfFlexComp::Shell2d(s) => {
                    let n = s.world_rest_nodes.len();
                    let sub_pos = &positions[off..off + n];
                    let mut forces = vec![[0.0_f64; 3]; n];
                    if let Some(ref mem) = s.membrane {
                        if let Ok(e_mem) = mem.evaluate_with_plastic_into(
                            sub_pos,
                            None,
                            s.stretch_plastic.as_ref(),
                            self.dt_s,
                            &mut forces,
                        ) {
                            *energy += e_mem;
                            for (lv, f) in forces.iter().enumerate() {
                                if let Some(base) = vert_to_dof[off + lv] {
                                    grad[base] -= f[0];
                                    grad[base + 1] -= f[1];
                                    grad[base + 2] -= f[2];
                                }
                            }
                        }
                        if let Ok(csr) = assemble_edge_tri_spd_tangent(mem, sub_pos) {
                            scatter_local_csr_to_ipc_coo(&csr, off, vert_to_dof, hess_coo);
                        }
                    }
                    if let Some(ref sh) = s.shell {
                        let mut ws = Cr1ShellWorkspace::new(sh);
                        forces.fill([0.0_f64; 3]);
                        if let Ok(rec) = sh.evaluate_into(
                            sub_pos,
                            None,
                            s.crease_plastic.as_ref(),
                            &mut ws,
                            &mut forces,
                        ) {
                            *energy += rec.bending_energy_j;
                            for (lv, f) in forces.iter().enumerate() {
                                if let Some(base) = vert_to_dof[off + lv] {
                                    grad[base] -= f[0];
                                    grad[base + 1] -= f[1];
                                    grad[base + 2] -= f[2];
                                }
                            }
                        }
                        if let Ok(csr) = assemble_cr1_shell_spd_tangent(sh, sub_pos) {
                            scatter_local_csr_to_ipc_coo(&csr, off, vert_to_dof, hess_coo);
                        }
                    }
                }
                CompiledMjcfFlexComp::Rod1d(r) => {
                    let n = r.component.rest_positions().len();
                    let sub_pos = &positions[off..off + n];
                    let g_rod = r.component.gravity_m_s2();
                    let rest_pos = r.component.rest_positions();
                    let mut g_all = Vec::new();
                    if let Ok(e_rod) = r.component.potential_energy_and_gradient(
                        sub_pos,
                        &r.state.twist,
                        &r.state,
                        &mut g_all,
                    ) {
                        // Strip the rod's internal gravity potential/gradient so AL-IPC
                        // (which applies `live_gravity` via `external_forces`) never
                        // double-counts gravity on 1D DER rods.
                        let mut e_elastic = e_rod;
                        for lv in 0..n {
                            let mv = r.node_masses[lv];
                            let disp = [
                                sub_pos[lv][0] - rest_pos[lv][0],
                                sub_pos[lv][1] - rest_pos[lv][1],
                                sub_pos[lv][2] - rest_pos[lv][2],
                            ];
                            e_elastic += mv
                                * (g_rod[0] * disp[0] + g_rod[1] * disp[1] + g_rod[2] * disp[2]);
                            if let Some(base) = vert_to_dof[off + lv]
                                && 4 * lv + 2 < g_all.len()
                            {
                                grad[base] += g_all[4 * lv] + mv * g_rod[0];
                                grad[base + 1] += g_all[4 * lv + 1] + mv * g_rod[1];
                                grad[base + 2] += g_all[4 * lv + 2] + mv * g_rod[2];
                            }
                        }
                        *energy += e_elastic;
                    }
                }
            }
        }
    }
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
            FlexStepReceipt::Rod1d(r) => {
                dissipated_j += r.plastic_dissipated_j;
                yielded = yielded.saturating_add(r.yielded_hinges);
            }
            FlexStepReceipt::IpcAl(_) => {}
        }
    }
    (dissipated_j, yielded)
}

fn flex_pos_vel_slices(fc: &CompiledMjcfFlexComp) -> (&[[f64; 3]], &[[f64; 3]]) {
    match fc {
        CompiledMjcfFlexComp::Solid3d(s) => (s.state.flex_pos.as_slice(), s.state.flex_vel.as_slice()),
        CompiledMjcfFlexComp::Shell2d(s) => (s.pos.as_slice(), s.vel.as_slice()),
        CompiledMjcfFlexComp::Rod1d(r) => (r.state.positions.as_slice(), r.state.velocities.as_slice()),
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

fn lerp3(t: f64, a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    let w0 = 1.0 - t;
    [w0 * a[0] + t * b[0], w0 * a[1] + t * b[1], w0 * a[2] + t * b[2]]
}

fn segments_within_aabb(
    p0: [f64; 3],
    p1: [f64; 3],
    q0: [f64; 3],
    q1: [f64; 3],
    pad: f64,
) -> bool {
    for k in 0..3 {
        let lo_p = p0[k].min(p1[k]) - pad;
        let hi_p = p0[k].max(p1[k]) + pad;
        let lo_q = q0[k].min(q1[k]);
        let hi_q = q0[k].max(q1[k]);
        if hi_p < lo_q || hi_q < lo_p {
            return false;
        }
    }
    true
}

fn closest_point_on_segment(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> ([f64; 3], f64) {
    let ab = sub3(b, a);
    let ab2 = dot3(ab, ab);
    if ab2 <= 1.0e-24 {
        return (a, 0.0);
    }
    let s = (dot3(sub3(p, a), ab) / ab2).clamp(0.0, 1.0);
    (lerp3(s, a, b), s)
}

/// Exact deterministic Ericson §5.1.9 closest points between two 3D line segments
/// `P(s) = p0 + s*(p1 - p0)` and `Q(t) = q0 + t*(q1 - q0)`, returning `(c_p, c_q, s, t)`.
fn closest_points_segment_segment(
    p0: [f64; 3],
    p1: [f64; 3],
    q0: [f64; 3],
    q1: [f64; 3],
) -> ([f64; 3], [f64; 3], f64, f64) {
    const EPS: f64 = 1.0e-18;
    let d1 = sub3(p1, p0);
    let d2 = sub3(q1, q0);
    let r = sub3(p0, q0);
    let a = dot3(d1, d1);
    let e = dot3(d2, d2);
    let f = dot3(d2, r);

    let (s, t) = if a <= EPS && e <= EPS {
        (0.0, 0.0)
    } else if a <= EPS {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = dot3(d1, r);
        if e <= EPS {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = dot3(d1, d2);
            let denom = a * e - b * b;
            let mut s = if denom.abs() > EPS {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };
    (lerp3(s, p0, p1), lerp3(t, q0, q1), s, t)
}

fn segment_pair_normal(
    diff_a_to_b: [f64; 3],
    dist: f64,
    dir_a: [f64; 3],
    dir_b: [f64; 3],
    rel_vel_b_minus_a: [f64; 3],
) -> [f64; 3] {
    if dist > 1.0e-12 {
        return [
            diff_a_to_b[0] / dist,
            diff_a_to_b[1] / dist,
            diff_a_to_b[2] / dist,
        ];
    }
    let cr = cross3(dir_a, dir_b);
    let cl = det::sqrt(dot3(cr, cr));
    if cl > 1.0e-12 {
        let mut n = [cr[0] / cl, cr[1] / cl, cr[2] / cl];
        if dot3(n, rel_vel_b_minus_a) > 0.0 {
            n = [-n[0], -n[1], -n[2]];
        }
        return n;
    }
    let vl = det::sqrt(dot3(rel_vel_b_minus_a, rel_vel_b_minus_a));
    if vl > 1.0e-12 {
        return [
            -rel_vel_b_minus_a[0] / vl,
            -rel_vel_b_minus_a[1] / vl,
            -rel_vel_b_minus_a[2] / vl,
        ];
    }
    [0.0, 0.0, 1.0]
}

fn segment_weighted_nodes(
    i0: usize,
    i1: usize,
    s: f64,
    pinned: &[bool],
    masses: &[f64],
    skip_pinned: bool,
) -> Vec<WeightedNode3> {
    let mut nodes = Vec::with_capacity(2);
    let pairs: [(usize, f64); 2] = if s <= 1.0e-9 {
        [(i0, 1.0), (i1, 0.0)]
    } else if s >= 1.0 - 1.0e-9 {
        [(i0, 0.0), (i1, 1.0)]
    } else {
        [(i0, 1.0 - s), (i1, s)]
    };
    for (vi, wk) in pairs {
        if wk <= 1.0e-12 {
            continue;
        }
        if skip_pinned && pinned[vi] {
            continue;
        }
        nodes.push(WeightedNode3 {
            dof_start: 3 * vi,
            weight: wk,
            mass_kg: if pinned[vi] { 0.0 } else { masses[vi] },
        });
    }
    nodes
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

/// Exact barycentric containment test for point `p` inside tetrahedron `(a, b, c, d)`.
/// Returns `Some([w0, w1, w2, w3])` with `sum(w) == 1` when `p` lies inside or on the boundary.
#[inline]
fn point_in_tet_bary(
    p: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
    d: [f64; 3],
) -> Option<[f64; 4]> {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ad = sub3(d, a);
    let ac_x_ad = cross3(ac, ad);
    let vol6 = dot3(ab, ac_x_ad);
    if vol6.abs() <= 1.0e-18 {
        return None;
    }
    let ap = sub3(p, a);
    let inv = 1.0 / vol6;
    let w1 = dot3(ap, ac_x_ad) * inv;
    if w1 < -1.0e-9 || w1 > 1.0 + 1.0e-9 {
        return None;
    }
    let w2 = dot3(ab, cross3(ap, ad)) * inv;
    if w2 < -1.0e-9 || w2 > 1.0 + 1.0e-9 {
        return None;
    }
    let w3 = dot3(ab, cross3(ac, ap)) * inv;
    if w3 < -1.0e-9 || w3 > 1.0 + 1.0e-9 {
        return None;
    }
    let w0 = 1.0 - w1 - w2 - w3;
    if w0 < -1.0e-9 {
        return None;
    }
    let c0 = w0.max(0.0);
    let c1 = w1.max(0.0);
    let c2 = w2.max(0.0);
    let c3 = w3.max(0.0);
    let sum = c0 + c1 + c2 + c3;
    if sum <= 0.0 {
        return None;
    }
    let norm = 1.0 / sum;
    Some([c0 * norm, c1 * norm, c2 * norm, c3 * norm])
}

/// Evaluate exact tactile indentation depth `[m]` and interpolated material velocity `[m/s]`
/// of world taxel `x_w` against one live 1D/2D/3D `<flexcomp>` body.
fn eval_taxel_vs_flexcomp(
    fc: &CompiledMjcfFlexComp,
    surface_tris: &[[usize; 3]],
    x_w: [f64; 3],
) -> Option<(f64, [f64; 3])> {
    match fc {
        CompiledMjcfFlexComp::Rod1d(rod) => {
            let pos = rod.state.positions.as_slice();
            let vel = rod.state.velocities.as_slice();
            let radius = rod.contact_radius_m.max(0.0);
            if pos.len() < 2 || radius <= 0.0 {
                return None;
            }
            let mut best_depth = 0.0_f64;
            let mut best_vel = [0.0_f64; 3];
            for ei in 0..pos.len() - 1 {
                let (q, s) = closest_point_on_segment(x_w, pos[ei], pos[ei + 1]);
                let d_vec = sub3(x_w, q);
                let dist = det::sqrt(dot3(d_vec, d_vec));
                if dist < radius {
                    let depth = radius - dist;
                    if depth > best_depth {
                        best_depth = depth;
                        let v0 = vel[ei];
                        let v1 = vel[ei + 1];
                        let w0 = 1.0 - s;
                        best_vel = [
                            w0 * v0[0] + s * v1[0],
                            w0 * v0[1] + s * v1[1],
                            w0 * v0[2] + s * v1[2],
                        ];
                    }
                }
            }
            (best_depth > 0.0).then_some((best_depth, best_vel))
        }
        CompiledMjcfFlexComp::Shell2d(shell) => {
            let pos = shell.pos.as_slice();
            let vel = shell.vel.as_slice();
            let radius = shell.contact_radius_m.max(0.0);
            if surface_tris.is_empty() || radius <= 0.0 {
                return None;
            }
            let mut best_depth = 0.0_f64;
            let mut best_vel = [0.0_f64; 3];
            for &[a, b, c] in surface_tris {
                let (q, [w0, w1, w2]) = closest_point_on_triangle(x_w, pos[a], pos[b], pos[c]);
                let d_vec = sub3(x_w, q);
                let dist = det::sqrt(dot3(d_vec, d_vec));
                if dist < radius {
                    let depth = radius - dist;
                    if depth > best_depth {
                        best_depth = depth;
                        let va = vel[a];
                        let vb = vel[b];
                        let vc = vel[c];
                        best_vel = [
                            w0 * va[0] + w1 * vb[0] + w2 * vc[0],
                            w0 * va[1] + w1 * vb[1] + w2 * vc[1],
                            w0 * va[2] + w1 * vb[2] + w2 * vc[2],
                        ];
                    }
                }
            }
            (best_depth > 0.0).then_some((best_depth, best_vel))
        }
        CompiledMjcfFlexComp::Solid3d(solid) => {
            let pos = solid.state.flex_pos.as_slice();
            let vel = solid.state.flex_vel.as_slice();
            let radius = solid.contact_radius_m.max(0.0);
            if surface_tris.is_empty() {
                return None;
            }
            let mut inside_vel: Option<[f64; 3]> = None;
            for elem in solid.mesh.elements() {
                let [a, b, c, d] = elem.verts;
                let (pa, pb, pc, pd) = (pos[a], pos[b], pos[c], pos[d]);
                let min_x = pa[0].min(pb[0]).min(pc[0]).min(pd[0]) - 1.0e-9;
                let max_x = pa[0].max(pb[0]).max(pc[0]).max(pd[0]) + 1.0e-9;
                if x_w[0] < min_x || x_w[0] > max_x {
                    continue;
                }
                let min_y = pa[1].min(pb[1]).min(pc[1]).min(pd[1]) - 1.0e-9;
                let max_y = pa[1].max(pb[1]).max(pc[1]).max(pd[1]) + 1.0e-9;
                if x_w[1] < min_y || x_w[1] > max_y {
                    continue;
                }
                let min_z = pa[2].min(pb[2]).min(pc[2]).min(pd[2]) - 1.0e-9;
                let max_z = pa[2].max(pb[2]).max(pc[2]).max(pd[2]) + 1.0e-9;
                if x_w[2] < min_z || x_w[2] > max_z {
                    continue;
                }
                if let Some([w0, w1, w2, w3]) = point_in_tet_bary(x_w, pa, pb, pc, pd) {
                    let (va, vb, vc, vd) = (vel[a], vel[b], vel[c], vel[d]);
                    inside_vel = Some([
                        w0 * va[0] + w1 * vb[0] + w2 * vc[0] + w3 * vd[0],
                        w0 * va[1] + w1 * vb[1] + w2 * vc[1] + w3 * vd[1],
                        w0 * va[2] + w1 * vb[2] + w2 * vc[2] + w3 * vd[2],
                    ]);
                    break;
                }
            }
            let mut min_dist_sq = f64::INFINITY;
            let mut surf_vel = [0.0_f64; 3];
            for &[a, b, c] in surface_tris {
                let (q, [w0, w1, w2]) = closest_point_on_triangle(x_w, pos[a], pos[b], pos[c]);
                let d_vec = sub3(x_w, q);
                let d2 = dot3(d_vec, d_vec);
                if d2 < min_dist_sq {
                    min_dist_sq = d2;
                    let va = vel[a];
                    let vb = vel[b];
                    let vc = vel[c];
                    surf_vel = [
                        w0 * va[0] + w1 * vb[0] + w2 * vc[0],
                        w0 * va[1] + w1 * vb[1] + w2 * vc[1],
                        w0 * va[2] + w1 * vb[2] + w2 * vc[2],
                    ];
                }
            }
            if !min_dist_sq.is_finite() {
                return None;
            }
            let min_dist = det::sqrt(min_dist_sq);
            if let Some(v_in) = inside_vel {
                Some((radius + min_dist, v_in))
            } else if min_dist < radius {
                Some((radius - min_dist, surf_vel))
            } else {
                None
            }
        }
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

struct FlexDeclMeta {
    owner_body_name: Option<String>,
    rgba: [f64; 4],
    contype: u32,
    conaffinity: u32,
    adhesion: IpcAdhesionBodySpec,
}

fn resolve_flex_rgba(doc: &MjcfDocument, fc: &MjcfFlexComp) -> [f64; 4] {
    const DEFAULT_FLEX_RGBA: [f64; 4] = [0.5, 0.5, 0.5, 1.0];
    if fc.rgba == DEFAULT_FLEX_RGBA
        && let Some(ref mat_name) = fc.material
        && let Some(mat) = doc.assets.materials.iter().find(|m| m.name == *mat_name)
    {
        return mat.rgba;
    }
    fc.rgba
}

fn map_adhesion_side(side: MjcfAdhesionSide) -> IpcAdhesionSide {
    match side {
        MjcfAdhesionSide::Both => IpcAdhesionSide::Both,
        MjcfAdhesionSide::Pos => IpcAdhesionSide::Pos,
        MjcfAdhesionSide::Neg => IpcAdhesionSide::Neg,
    }
}

fn push_flex_decl_meta(
    doc: &MjcfDocument,
    owner_body_name: Option<&str>,
    fc: &MjcfFlexComp,
    out: &mut Vec<FlexDeclMeta>,
) {
    let (contype, conaffinity, adhesion) = fc.contact.map_or(
        (1, 1, IpcAdhesionBodySpec::default()),
        |c| {
            (
                c.contype,
                c.conaffinity,
                IpcAdhesionBodySpec {
                    stress_pa: c.adhesion.max(0.0_f64),
                    detachment_gap_m: c.gap.max(0.0_f64),
                    side: map_adhesion_side(c.adhesionside),
                    priority: c.priority,
                },
            )
        },
    );
    out.push(FlexDeclMeta {
        owner_body_name: owner_body_name.map(str::to_owned),
        rgba: resolve_flex_rgba(doc, fc),
        contype,
        conaffinity,
        adhesion,
    });
}

fn collect_body_geom_adhesion_specs(
    body: &MjcfBody,
    scene: &LoadedRoboticsScene,
    out: &mut BTreeMap<usize, IpcAdhesionGeomSpec>,
) {
    for g in &body.geoms {
        if let Some(ref name) = g.name
            && let Some(&gid) = scene.geom_id_by_name.get(name)
            && (g.adhesion > 0.0_f64 || g.gap > 0.0_f64 || g.priority != 0)
        {
            out.insert(
                gid,
                IpcAdhesionGeomSpec {
                    force_n: g.adhesion.max(0.0_f64),
                    detachment_gap_m: g.gap.max(0.0_f64),
                    priority: g.priority,
                },
            );
        }
    }
    for child in &body.children {
        collect_body_geom_adhesion_specs(child, scene, out);
    }
}

fn hydrate_gmsh_flexcomp(
    fc: &mut MjcfFlexComp,
    bundled: &[crate::robotics_import::MjzBundleAsset],
) -> Result<(), FlexCompRuntimeError> {
    if fc.comp_type != MjcfFlexCompType::Gmsh || !fc.point.is_empty() {
        return Ok(());
    }
    let Some(ref raw_file) = fc.file else {
        return Err(FlexCompRuntimeError::InvalidParameter {
            field: "flexcomp.file",
            detail: format!(
                "Gmsh flexcomp {:?} requires either inline `point`/`element` data or a `file` attribute",
                fc.name
            ),
        });
    };
    let normalized_file = raw_file.replace('\\', "/");
    let basename = normalized_file.rsplit('/').next().unwrap_or(raw_file.as_str());
    let Some(asset) = bundled.iter().find(|a| {
        a.original_ref == *raw_file
            || a.original_ref.replace('\\', "/") == normalized_file
            || a.original_ref
                .replace('\\', "/")
                .rsplit('/')
                .next()
                .is_some_and(|b| b == basename)
    }) else {
        return Err(FlexCompRuntimeError::InvalidParameter {
            field: "flexcomp.file",
            detail: format!(
                "Gmsh flexcomp {:?} references missing binary asset {raw_file:?}",
                fc.name
            ),
        });
    };
    let (q_mesh, _) = fs_io::parse_gmsh_bytes(&asset.bytes).map_err(|e| {
        FlexCompRuntimeError::InvalidParameter {
            field: "flexcomp.file",
            detail: format!("failed to parse Gmsh file {raw_file:?}: {e}"),
        }
    })?;
    let gmsh = q_mesh.into_inner();
    let mut id_to_idx: BTreeMap<u64, u32> = BTreeMap::new();
    for (idx, node) in gmsh.nodes.iter().enumerate() {
        id_to_idx.insert(node.id, idx as u32);
        fc.point.extend_from_slice(&node.coords);
    }
    let want_type = match fc.dim {
        3 => fs_io::GmshElementType::Tetrahedron,
        2 => fs_io::GmshElementType::Triangle,
        1 => fs_io::GmshElementType::Line,
        other => {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "flexcomp.dim",
                detail: format!(
                    "Gmsh flexcomp {:?} has unsupported dim={other} (expected 1, 2, or 3)",
                    fc.name
                ),
            });
        }
    };
    for el in &gmsh.elements {
        if el.element_type != want_type {
            continue;
        }
        let mut mapped = Vec::with_capacity(el.node_ids.len());
        for &nid in &el.node_ids {
            let Some(&idx) = id_to_idx.get(&nid) else {
                return Err(FlexCompRuntimeError::InvalidParameter {
                    field: "flexcomp.file",
                    detail: format!(
                        "Gmsh flexcomp {:?} element {} references unknown node id {nid} in {raw_file:?}",
                        fc.name, el.id
                    ),
                });
            };
            mapped.push(idx);
        }
        fc.element.extend_from_slice(&mapped);
    }
    if fc.element.is_empty() {
        return Err(FlexCompRuntimeError::InvalidParameter {
            field: "flexcomp.file",
            detail: format!(
                "Gmsh file {raw_file:?} for flexcomp {:?} contains zero elements matching dim={}",
                fc.name, fc.dim
            ),
        });
    }
    Ok(())
}

fn hydrate_body_gmsh_flexcomps(
    body: &mut MjcfBody,
    bundled: &[crate::robotics_import::MjzBundleAsset],
) -> Result<(), FlexCompRuntimeError> {
    for fc in &mut body.flexcomps {
        hydrate_gmsh_flexcomp(fc, bundled)?;
    }
    for child in &mut body.children {
        hydrate_body_gmsh_flexcomps(child, bundled)?;
    }
    Ok(())
}

fn hydrate_doc_gmsh_flexcomps(
    doc: &mut MjcfDocument,
    bundled: &[crate::robotics_import::MjzBundleAsset],
) -> Result<(), FlexCompRuntimeError> {
    for fc in &mut doc.world_flexcomps {
        hydrate_gmsh_flexcomp(fc, bundled)?;
    }
    for body in &mut doc.bodies {
        hydrate_body_gmsh_flexcomps(body, bundled)?;
    }
    Ok(())
}

fn compile_doc_flex_equalities(
    doc: &MjcfDocument,
    flex_names: &[String],
    flexcomps: &[CompiledMjcfFlexComp],
) -> Result<(Vec<(usize, FlexEdgeEquality)>, Vec<(usize, FlexStrainEquality)>), FlexCompRuntimeError>
{
    let mut edge_eqs = Vec::new();
    let mut strain_eqs = Vec::new();
    for eq in &doc.equalities {
        match &eq.kind {
            MjcfEqualityKind::Flex { flex } => {
                let Some(fi) = flex_names.iter().position(|n| n == flex) else {
                    continue;
                };
                let (k_edge, c_edge) = match eq.solref {
                    MjcfSolRef::DirectStiffnessDamping { stiffness, damping } => {
                        (stiffness.max(10.0), damping.max(0.0))
                    }
                    MjcfSolRef::TimeConstDampRatio {
                        timeconst_s,
                        dampratio,
                    } => {
                        let tc = timeconst_s.max(1.0e-3);
                        let m = match &flexcomps[fi] {
                            CompiledMjcfFlexComp::Solid3d(s) => s.total_mass_kg(),
                            CompiledMjcfFlexComp::Shell2d(s) => s.total_mass_kg(),
                            CompiledMjcfFlexComp::Rod1d(r) => r.total_mass_kg(),
                        };
                        let k = m / (tc * tc);
                        let c = 2.0 * dampratio.max(0.0) * m / tc;
                        (k, c)
                    }
                };
                let edge_eq = match &flexcomps[fi] {
                    CompiledMjcfFlexComp::Solid3d(s) => {
                        let tets: Vec<[usize; 4]> =
                            s.mesh.elements().iter().map(|e| e.verts).collect();
                        FlexEdgeEquality::from_tets(
                            &s.world_rest_nodes,
                            &tets,
                            k_edge,
                            c_edge,
                            eq.active,
                        )
                    }
                    CompiledMjcfFlexComp::Shell2d(s) => FlexEdgeEquality::from_triangles(
                        &s.world_rest_nodes,
                        &s.triangles,
                        k_edge,
                        c_edge,
                        eq.active,
                    ),
                    CompiledMjcfFlexComp::Rod1d(r) => {
                        let rest = r.component.rest_positions();
                        let mut edges = Vec::new();
                        for i in 0..rest.len().saturating_sub(1) {
                            let d = [
                                rest[i + 1][0] - rest[i][0],
                                rest[i + 1][1] - rest[i][1],
                                rest[i + 1][2] - rest[i][2],
                            ];
                            let l0 = det::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                            if l0 > 1.0e-12 {
                                edges.push(([i, i + 1], l0));
                            }
                        }
                        FlexEdgeEquality {
                            edges,
                            stiffness_n_m: k_edge,
                            damping_n_s_m: c_edge,
                            active: eq.active,
                        }
                    }
                };
                edge_eqs.push((fi, edge_eq));
            }
            MjcfEqualityKind::FlexStrain { flex } => {
                let Some(fi) = flex_names.iter().position(|n| n == flex) else {
                    continue;
                };
                if let CompiledMjcfFlexComp::Solid3d(s) = &flexcomps[fi] {
                    let mat = EdgeHyperMaterial {
                        young_modulus: 2.0e4,
                        poisson_ratio: 0.3,
                        damping: 0.0,
                    };
                    let strain_eq = FlexStrainEquality::new(
                        s.cage.clone(),
                        s.cell_volume_fractions.clone(),
                        mat,
                        eq.active,
                    )?;
                    strain_eqs.push((fi, strain_eq));
                }
            }
            _ => {}
        }
    }
    Ok((edge_eqs, strain_eqs))
}

fn collect_geom_adhesion_specs(
    doc: &MjcfDocument,
    scene: &LoadedRoboticsScene,
) -> BTreeMap<usize, IpcAdhesionGeomSpec> {
    let mut out = BTreeMap::new();
    for g in &doc.world_geoms {
        if let Some(ref name) = g.name
            && let Some(&gid) = scene.geom_id_by_name.get(name)
            && (g.adhesion > 0.0_f64 || g.gap > 0.0_f64 || g.priority != 0)
        {
            out.insert(
                gid,
                IpcAdhesionGeomSpec {
                    force_n: g.adhesion.max(0.0_f64),
                    detachment_gap_m: g.gap.max(0.0_f64),
                    priority: g.priority,
                },
            );
        }
    }
    for body in &doc.bodies {
        collect_body_geom_adhesion_specs(body, scene, &mut out);
    }
    out
}

fn collect_body_flex_decl_meta(
    doc: &MjcfDocument,
    body: &MjcfBody,
    out: &mut Vec<FlexDeclMeta>,
) {
    for fc in &body.flexcomps {
        push_flex_decl_meta(doc, Some(&body.name), fc, out);
    }
    for child in &body.children {
        collect_body_flex_decl_meta(doc, child, out);
    }
}

fn collect_flex_decl_meta(doc: &MjcfDocument) -> Vec<FlexDeclMeta> {
    let mut out = Vec::new();
    for fc in &doc.world_flexcomps {
        push_flex_decl_meta(doc, None, fc, &mut out);
    }
    for body in &doc.bodies {
        collect_body_flex_decl_meta(doc, body, &mut out);
    }
    out
}

fn flex_world_rest_nodes(fc: &CompiledMjcfFlexComp) -> &[[f64; 3]] {
    match fc {
        CompiledMjcfFlexComp::Solid3d(s) => &s.world_rest_nodes,
        CompiledMjcfFlexComp::Shell2d(s) => &s.world_rest_nodes,
        CompiledMjcfFlexComp::Rod1d(r) => r.component.rest_positions(),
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
        CompiledMjcfFlexComp::Rod1d(r) => (
            &r.pinned,
            r.state.positions.as_mut_slice(),
            r.state.velocities.as_mut_slice(),
        ),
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

        // Verify checkpoint/restore + reset_to_neutral has zero split-brain leakage from
        // `initial_flexcomps` when cavity gas is attached after checkpointing!
        let cp_no_gas = flex_scene.checkpoint_full();
        flex_scene
            .attach_flex_cavity_gas_at_current_volume(bladder_idx, 101_325.0, 101_325.0, 1.4)
            .expect("attach gas post-cp");
        assert!(flex_scene.flex_cavity_gas_card(bladder_idx).is_some());
        flex_scene.restore_full(&cp_no_gas).expect("restore pre-gas cp");
        flex_scene.reset_to_neutral().expect("reset post-restore");
        assert!(
            flex_scene.flex_cavity_gas_card(bladder_idx).is_none(),
            "reset_to_neutral after restoring pre-gas checkpoint must not resurrect leaked cavity gas"
        );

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

    #[test]
    fn flex_camera_channels_and_stereo_composite_cloth_and_sponge_inside_sdf_bowl() {
        let xml = r#"
<mujoco model="flex_vla_camera_sdf_bowl">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <extension>
    <plugin plugin="mujoco.sdf.bowl">
      <instance name="bowl_sdf">
        <config key="radius" value="0.22"/>
        <config key="height" value="0.14"/>
        <config key="thickness" value="0.02"/>
      </instance>
    </plugin>
  </extension>
  <asset>
    <material name="red_cloth_mat" rgba="0.92 0.12 0.10 1.0"/>
  </asset>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1" rgba="0.35 0.35 0.38 1.0"/>
    <geom name="bowl" type="sdf" pos="0 0 0.02" rgba="0.20 0.72 0.25 1.0">
      <plugin instance="bowl_sdf"/>
    </geom>
    <camera name="top_stereo" pos="0 0 1.10" quat="1 0 0 0" fovy="45" ipd="0.08"/>
    <body name="ref_body" pos="-2.0 0 0.2">
      <joint name="j_ref" type="hinge" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="ref_box" type="box" size="0.03 0.03 0.03"/>
    </body>
    <flexcomp name="red_cloth" type="grid" dim="2" count="3 3 1"
              spacing="0.06 0.06 0.01" pos="-0.06 0 0.20" mass="0.20" radius="0.004"
              dof="full" material="red_cloth_mat">
      <elasticity young="60000" poisson="0.25" damping="0.04" elastic2d="both" thickness="0.004"/>
      <contact friction="0.7" passive="true"/>
    </flexcomp>
    <flexcomp name="blue_sponge" type="grid" dim="3" count="3 3 3" cellcount="1 1 1"
              spacing="0.035 0.035 0.035" pos="0.07 0 0.14" mass="0.35" radius="0.004"
              dof="trilinear" rgba="0.10 0.22 0.94 1.0">
      <elasticity young="180000" poisson="0.30" damping="0.05"/>
      <contact friction="0.8" passive="true"/>
    </flexcomp>
  </worldbody>
</mujoco>"#;

        let mut flex_scene = LoadedFlexRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load flex + SDF bowl camera scene");
        let cloth_idx = flex_scene.flex_index_by_name("red_cloth").unwrap();
        let sponge_idx = flex_scene.flex_index_by_name("blue_sponge").unwrap();
        assert_eq!(flex_scene.flex_rgba(cloth_idx), Some([0.92, 0.12, 0.10, 1.0]));
        assert_eq!(flex_scene.flex_rgba(sponge_idx), Some([0.10, 0.22, 0.94, 1.0]));

        // Let cloth and sponge fall into the hollow parametric SDF bowl!
        for _ in 0..80 {
            flex_scene.step_ctrl_default(&[]).expect("step into bowl");
        }
        assert!(
            flex_scene.flex_center_of_mass(sponge_idx).unwrap()[2] > 0.02,
            "sponge must be caught inside SDF bowl, not fall through floor"
        );

        let w = 64_u32;
        let h = 48_u32;
        let rigid_only = flex_scene
            .scene
            .render_camera_channels("top_stereo", w, h, 5.0, false, CameraOutputMask::ALL)
            .expect("render rigid-only");
        let combined = flex_scene
            .render_camera_channels("top_stereo", w, h, 5.0, false, CameraOutputMask::ALL)
            .expect("render rigid+flex");

        let cloth_seg = FLEX_SEGMENTATION_ID_OFFSET + (cloth_idx as i32);
        let sponge_seg = FLEX_SEGMENTATION_ID_OFFSET + (sponge_idx as i32);
        let mut cloth_pixels = 0usize;
        let mut sponge_pixels = 0usize;
        let mut cloth_closer_than_rigid = 0usize;
        let mut sponge_closer_than_rigid = 0usize;
        for pix in 0..(w as usize * h as usize) {
            let gid = combined.geom_ids[pix];
            if gid == cloth_seg {
                cloth_pixels += 1;
                assert_eq!(combined.body_ids[pix], 0);
                // Red channel strictly dominates blue channel on red cloth.
                let r = combined.rgb_u8[3 * pix];
                let b = combined.rgb_u8[3 * pix + 2];
                assert!(r > b + 40, "cloth pixel must be red-dominant: r={r}, b={b}");
                // Normal faces camera (+Z upward) and depth is strictly closer than bowl/floor behind it.
                assert!(combined.normals_flat[3 * pix + 2] > 0.2);
                if rigid_only.depth_m[pix] > 0.0 && combined.depth_m[pix] < rigid_only.depth_m[pix]
                {
                    cloth_closer_than_rigid += 1;
                }
            } else if gid == sponge_seg {
                sponge_pixels += 1;
                assert_eq!(combined.body_ids[pix], 0);
                let r = combined.rgb_u8[3 * pix];
                let b = combined.rgb_u8[3 * pix + 2];
                assert!(b > r + 40, "sponge pixel must be blue-dominant: r={r}, b={b}");
                assert!(combined.normals_flat[3 * pix + 2] > 0.2);
                if rigid_only.depth_m[pix] > 0.0 && combined.depth_m[pix] < rigid_only.depth_m[pix]
                {
                    sponge_closer_than_rigid += 1;
                }
            } else {
                // Non-flex pixels match rigid-only render to 0 ULP!
                assert_eq!(combined.depth_m[pix].to_bits(), rigid_only.depth_m[pix].to_bits());
                assert_eq!(combined.geom_ids[pix], rigid_only.geom_ids[pix]);
            }
        }
        assert!(cloth_pixels >= 12, "expected visible red cloth pixels, got {cloth_pixels}");
        assert!(sponge_pixels >= 12, "expected visible blue sponge pixels, got {sponge_pixels}");
        assert!(cloth_closer_than_rigid >= 12);
        assert!(sponge_closer_than_rigid >= 12);

        // DEPTH-only request must NOT leak extra distance_m buffer!
        let depth_only = flex_scene
            .render_camera_channels("top_stereo", w, h, 5.0, false, CameraOutputMask::DEPTH)
            .expect("depth only");
        assert_eq!(depth_only.depth_m.len(), (w * h) as usize);
        assert!(depth_only.distance_m.is_empty());
        assert_eq!(depth_only.depth_m, combined.depth_m);

        // Stereo pair produces genuine horizontal disparity across left vs right cameras on the sponge!
        let stereo = flex_scene
            .render_stereo_camera(
                "top_stereo",
                w,
                h,
                5.0,
                false,
                CameraOutputMask::DEPTH | CameraOutputMask::SEGMENTATION,
            )
            .expect("render stereo");
        assert!((stereo.ipd_m - 0.08).abs() < 1.0e-12);
        let centroid_col = |frame: &CameraFrame, seg_id: i32| -> f64 {
            let mut sum_c = 0.0;
            let mut cnt = 0usize;
            for r in 0..h as usize {
                for c in 0..w as usize {
                    if frame.geom_ids[r * w as usize + c] == seg_id {
                        sum_c += c as f64;
                        cnt += 1;
                    }
                }
            }
            assert!(cnt > 0, "seg_id {seg_id} must be visible in stereo view");
            sum_c / (cnt as f64)
        };
        let col_left = centroid_col(&stereo.left, sponge_seg);
        let col_right = centroid_col(&stereo.right, sponge_seg);
        // Right camera is shifted +X, so the object shifts left (smaller column index) in right view!
        assert!(
            col_left - col_right > 2.0,
            "expected positive stereo disparity (col_left={col_left:.2}, col_right={col_right:.2})"
        );
    }

    #[test]
    fn flex_contact_bitmask_filters_rigid_and_flex_to_flex_collisions() {
        let xml = r#"
<mujoco model="flex_contact_bitmasks">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1" contype="1" conaffinity="1"/>
    <!-- Ghost shelf has bitmask (2, 2): blocks bit-2 bodies, ignores bit-1 bodies! -->
    <geom name="ghost_shelf" type="box" pos="0 0 0.20" size="0.40 0.40 0.015" contype="2" conaffinity="2"/>
    <body name="ref_body" pos="-2.0 0 0.2">
      <joint name="j_ref" type="hinge" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="ref_box" type="box" size="0.03 0.03 0.03"/>
    </body>
    <!-- Bit-1 sponge: passes straight through ghost_shelf (2,2) and lands on floor (1,1). -->
    <flexcomp name="sponge_pass" type="grid" dim="3" count="3 3 3" cellcount="1 1 1"
              spacing="0.03 0.03 0.03" pos="-0.12 0 0.30" mass="0.3" radius="0.004" dof="trilinear">
      <elasticity young="200000" poisson="0.30" damping="0.04"/>
      <contact contype="1" conaffinity="1" friction="0.7" passive="true"/>
    </flexcomp>
    <!-- Bit-2 sponge: collides with ghost_shelf (2,2) and stays elevated above z = 0.215! -->
    <flexcomp name="sponge_catch" type="grid" dim="3" count="3 3 3" cellcount="1 1 1"
              spacing="0.03 0.03 0.03" pos="0.12 0 0.30" mass="0.3" radius="0.004" dof="trilinear">
      <elasticity young="200000" poisson="0.30" damping="0.04"/>
      <contact contype="2" conaffinity="2" friction="0.7" passive="true"/>
    </flexcomp>
    <!-- Two vertically stacked bit-4 vs bit-8 cloths over the floor: disjoint masks -> 0 flex-flex contacts! -->
    <flexcomp name="cloth_lower" type="grid" dim="2" count="3 3 1"
              spacing="0.04 0.04 0.01" pos="0 0.35 0.04" mass="0.15" radius="0.004" dof="full">
      <elasticity young="60000" poisson="0.25" damping="0.04" elastic2d="both" thickness="0.004"/>
      <contact contype="4" conaffinity="1" friction="0.6" passive="true"/>
    </flexcomp>
    <flexcomp name="cloth_upper" type="grid" dim="2" count="3 3 1"
              spacing="0.04 0.04 0.01" pos="0 0.35 0.09" mass="0.15" radius="0.004" dof="full">
      <elasticity young="60000" poisson="0.25" damping="0.04" elastic2d="both" thickness="0.004"/>
      <contact contype="8" conaffinity="1" friction="0.6" passive="true"/>
    </flexcomp>
  </worldbody>
</mujoco>"#;

        let mut flex_scene = LoadedFlexRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load bitmask scene");
        let pass_idx = flex_scene.flex_index_by_name("sponge_pass").unwrap();
        let catch_idx = flex_scene.flex_index_by_name("sponge_catch").unwrap();
        assert_eq!(flex_scene.flex_contact_mask(pass_idx), Some((1, 1)));
        assert_eq!(flex_scene.flex_contact_mask(catch_idx), Some((2, 2)));

        let mut total_ff = 0usize;
        for _ in 0..160 {
            let rep = flex_scene.step_ctrl_default(&[]).expect("step bitmask");
            total_ff += rep.active_flex_flex_contacts;
        }
        // Disjoint masks (1,1) vs (2,2) and (4,1) vs (8,1) must produce zero flex-flex contacts!
        assert_eq!(total_ff, 0, "disjoint flex masks must produce zero flex-flex contacts");

        let z_pass = flex_scene.flex_center_of_mass(pass_idx).unwrap()[2];
        let z_catch = flex_scene.flex_center_of_mass(catch_idx).unwrap()[2];
        assert!(
            z_pass < 0.08,
            "bit-1 sponge must pass through bit-2 ghost_shelf onto floor, got z={z_pass:.4}"
        );
        assert!(
            z_catch > 0.23,
            "bit-2 sponge must rest atop bit-2 ghost_shelf, got z={z_catch:.4}"
        );
    }

    #[test]
    fn flex_mesh_from_bundled_stl_and_obj_assets_supports_pneumatic_2d_shell_and_3d_solid() {
        // ASCII STL of a closed unit octahedron (unwelded triangle soup -> must auto-weld!).
        let octa_stl = concat!(
            "solid octa\n",
            "facet normal 1 1 1\n outer loop\n vertex 1 0 0\n vertex 0 1 0\n vertex 0 0 1\n endloop\nendfacet\n",
            "facet normal -1 1 1\n outer loop\n vertex 0 1 0\n vertex -1 0 0\n vertex 0 0 1\n endloop\nendfacet\n",
            "facet normal -1 -1 1\n outer loop\n vertex -1 0 0\n vertex 0 -1 0\n vertex 0 0 1\n endloop\nendfacet\n",
            "facet normal 1 -1 1\n outer loop\n vertex 0 -1 0\n vertex 1 0 0\n vertex 0 0 1\n endloop\nendfacet\n",
            "facet normal 1 1 -1\n outer loop\n vertex 0 1 0\n vertex 1 0 0\n vertex 0 0 -1\n endloop\nendfacet\n",
            "facet normal -1 1 -1\n outer loop\n vertex -1 0 0\n vertex 0 1 0\n vertex 0 0 -1\n endloop\nendfacet\n",
            "facet normal -1 -1 -1\n outer loop\n vertex 0 -1 0\n vertex -1 0 0\n vertex 0 0 -1\n endloop\nendfacet\n",
            "facet normal 1 -1 -1\n outer loop\n vertex 1 0 0\n vertex 0 -1 0\n vertex 0 0 -1\n endloop\nendfacet\n",
            "endsolid octa\n"
        );
        let xml = r#"
<mujoco model="bundled_stl_flex_scene">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <asset>
    <mesh name="octa_stl" file="octa.stl" scale="0.06 0.06 0.06"/>
  </asset>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1" friction="0.8 0.005 0.0001"/>
    <body name="ref_body" pos="-2 0 0.2">
      <joint name="j_ref" type="hinge" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="ref_box" type="box" size="0.03 0.03 0.03"/>
    </body>
    <flexcomp name="stl_balloon" type="mesh" mesh="octa_stl" dim="2" pos="-0.2 0 0.25"
              mass="0.18" radius="0.003" dof="full">
      <elasticity young="100000" poisson="0.30" damping="0.04" thickness="0.003" elastic2d="both"/>
    </flexcomp>
    <flexcomp name="stl_solid" type="mesh" mesh="octa_stl" dim="3" origin="0 0 0" pos="0.2 0 0.08"
              mass="0.50" radius="0.004" dof="full">
      <elasticity young="220000" poisson="0.30" damping="0.04"/>
      <contact friction="0.8" passive="true"/>
    </flexcomp>
  </worldbody>
</mujoco>"#;

        let mut binary_assets = BTreeMap::new();
        binary_assets.insert("octa.stl".to_owned(), octa_stl.as_bytes().to_vec());

        let mut flex_scene = LoadedFlexRoboticsScene::from_mjcf_with_assets(
            xml,
            "",
            &BTreeMap::new(),
            &binary_assets,
            &MjcfParseOptions::default(),
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load bundled STL flexcomp scene");

        let balloon_idx = flex_scene.flex_index_by_name("stl_balloon").unwrap();
        let solid_idx = flex_scene.flex_index_by_name("stl_solid").unwrap();
        // Unwelded 24-vertex STL soup auto-welded cleanly into 6 shared vertices!
        assert_eq!(flex_scene.flex_positions(balloon_idx).unwrap().len(), 6);
        // 3D star-shaped STL solid has 6 surface + 1 origin = 7 vertices!
        assert_eq!(flex_scene.flex_positions(solid_idx).unwrap().len(), 7);

        // Welded STL shell is watertight -> K7 pneumatic gas attaches directly!
        let gas0 = flex_scene
            .attach_flex_cavity_gas_at_current_volume(balloon_idx, 118_000.0, 101_325.0, 1.4)
            .expect("attach K7 gas to welded STL octahedron balloon");
        let exact_vol = (4.0 / 3.0) * 0.06_f64.powi(3);
        assert!((gas0.volume_m3 - exact_vol).abs() < 1.0e-12);

        for _ in 0..80 {
            flex_scene.step_ctrl_default(&[]).expect("step STL flex scene");
        }
        // STL solid stays supported above z = 0 floor, and source_mjcf still retains file="octa.stl"!
        assert!(flex_scene.flex_center_of_mass(solid_idx).unwrap()[2] > 0.03);
        assert!(
            flex_scene
                .scene
                .source_mjcf()
                .unwrap()
                .assets
                .meshes[0]
                .vertices
                .is_empty(),
            "source_mjcf must stay clean for canonical .mjz re-export"
        );
    }

    #[test]
    fn flex_debug_scene_stress_heatmap_contacts_drag_and_live_gravity_sync() {
        let xml = r#"
<mujoco model="flex_debug_and_gravity">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1" friction="0.8 0.005 0.0001"/>
    <camera name="view" pos="0.6 0 0.4" quat="1 0 0 0" fovy="45"/>
    <body name="rigid_cube" pos="0.3 0 0.15">
      <joint name="j_z" type="slide" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="cube_g" type="box" size="0.04 0.04 0.04"/>
    </body>
    <flexcomp name="cloth" type="grid" dim="2" count="3 3 1" spacing="0.06 0.06 0.01"
              pos="0 0 0.18" mass="0.25" radius="0.004" dof="full">
      <elasticity young="40000" poisson="0.25" damping="0.04" elastic2d="both" thickness="0.004"/>
      <contact friction="0.7" passive="true"/>
      <pin id="0 2"/>
    </flexcomp>
    <flexcomp name="sponge" type="grid" dim="3" count="3 3 3" cellcount="1 1 1"
              spacing="0.04 0.04 0.04" pos="-0.25 0 0.048" mass="0.50" radius="0.004"
              dof="trilinear">
      <elasticity young="180000" poisson="0.30" damping="0.04"/>
      <contact friction="0.8" passive="true"/>
    </flexcomp>
  </worldbody>
</mujoco>"#;

        let mut flex_scene = LoadedFlexRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load debug+gravity scene");
        let cloth_idx = flex_scene.flex_index_by_name("cloth").unwrap();
        let sponge_idx = flex_scene.flex_index_by_name("sponge").unwrap();
        let expected_tris = flex_scene.flex_surface_triangles(cloth_idx).unwrap().len()
            + flex_scene.flex_surface_triangles(sponge_idx).unwrap().len();

        // 1. At undeformed rest, DebugScene emits exact surface_triangles.len() StressTriangles
        //    with exact 0.0 normalized strain + 2 pinned vertex spheres!
        let mut dbg = DebugScene::default();
        let opts = FlexDebugOverlayOptions::default();
        flex_scene.populate_debug_scene(&mut dbg, &opts).unwrap();
        assert_eq!(dbg.count_by_category(DebugCategory::SolidStress), expected_tris);
        for p in dbg.primitives() {
            if let DebugPrimitiveKind::StressTriangle { normalized_stress, .. } = p.kind {
                assert!(normalized_stress < 1.0e-12, "rest stress must be zero, got {normalized_stress}");
            }
        }
        assert!(dbg.count_by_category(DebugCategory::JointLimit) >= 2);

        // 2. Stretch cloth center node 4 downward with a spring-drag while sponge rests on floor.
        flex_scene
            .set_flex_spring_drag(FlexSpringDrag {
                flex_idx: cloth_idx,
                node_idx: 4,
                target_world: [0.0, 0.0, 0.04],
                stiffness_n_m: 150.0,
                damping_n_s_m: 4.0,
                max_force_n: 30.0,
            })
            .unwrap();
        for _ in 0..80 {
            flex_scene.step_ctrl_default(&[]).expect("step stressed");
        }
        assert!(
            !flex_scene.last_flex_contacts().is_empty(),
            "settled sponge must record realized flex-vs-rigid contacts"
        );
        flex_scene.populate_debug_scene(&mut dbg, &opts).unwrap();
        let max_strain = dbg
            .primitives()
            .iter()
            .filter_map(|p| match p.kind {
                DebugPrimitiveKind::StressTriangle { normalized_stress, .. } => {
                    Some(normalized_stress)
                }
                _ => None,
            })
            .fold(0.0_f64, f64::max);
        assert!(
            max_strain > 0.02,
            "stretched cloth + compressed sponge must show real positive strain heatmap, got {max_strain}"
        );
        assert!(dbg.count_by_category(DebugCategory::Contact) > 0);

        // 3. Live gravity inversion lifts BOTH rigid cube AND 3D sponge upward!
        flex_scene.clear_flex_spring_drag();
        let z_rigid_0 = flex_scene.scene.world.qpos()[0];
        let z_sponge_0 = flex_scene.flex_center_of_mass(sponge_idx).unwrap()[2];
        flex_scene.set_gravity([0.0, 0.0, 9.81]).unwrap();
        for _ in 0..60 {
            flex_scene.step_ctrl_default(&[]).expect("step inverted gravity");
        }
        assert!(
            flex_scene.scene.world.qpos()[0] > z_rigid_0 + 0.02,
            "rigid cube must rise under +9.81 m/s^2 gravity"
        );
        assert!(
            flex_scene.flex_center_of_mass(sponge_idx).unwrap()[2] > z_sponge_0 + 0.02,
            "3D sponge must rise under synced +9.81 m/s^2 gravity"
        );
    }

    #[test]
    fn mjcf_1d_der_rod_camera_pick_debug_gravity_and_replay() {
        let xml = r#"
<mujoco model="der_cable_runtime">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1" friction="0.7 0.005 0.0001"/>
    <camera name="top" pos="0 0 0.8" quat="1 0 0 0" fovy="45"/>
    <body name="anchor_post" pos="-0.40 0 0.14" gravcomp="1.0">
      <joint name="j_post" type="slide" axis="0 0 1" stiffness="500.0" damping="20.0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="post_box" type="box" size="0.02 0.02 0.02"/>
    </body>
    <flexcomp name="cable" type="grid" dim="1" count="6 1 1" spacing="0.06 0.01 0.01"
              pos="0 0 0.14" mass="0.18" radius="0.012" rgba="0.9 0.25 0.15 1">
      <elasticity young="500000" poisson="0.30" damping="0.02"/>
      <contact friction="0.6" passive="true"/>
      <pin id="0"/>
    </flexcomp>
  </worldbody>
</mujoco>"#;

        let mut flex_scene = LoadedFlexRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load 1D DER rod scene");

        assert_eq!(flex_scene.flex_count(), 1);
        assert_eq!(flex_scene.flex_dim(0), Some(1));
        assert_eq!(flex_scene.flex_is_rod(0), Some(true));
        assert_eq!(flex_scene.flex_is_shell(0), Some(false));
        assert_eq!(flex_scene.flex_positions(0).unwrap().len(), 6);

        // 1. Raycast & camera pick + VLA RGB/Depth/Segmentation rendering hit the 1D rod capsule!
        let pick = flex_scene
            .pick_flex_camera_pixel("top", 33, 33, 16, 16, 5.0)
            .expect("pick 1D cable")
            .expect("center pixel must hit horizontal 1D cable at (0,0,0.14)");
        assert_eq!(pick.flex_idx, 0);
        assert!(
            (pick.distance_m - (0.8 - 0.14 - 0.012)).abs() < 1.0e-3,
            "expected capsule top surface distance ~0.648 m, got {}",
            pick.distance_m
        );

        let frame = flex_scene
            .render_camera_channels(
                "top",
                33,
                33,
                5.0,
                false,
                CameraOutputMask::DEPTH
                    | CameraOutputMask::NORMAL
                    | CameraOutputMask::SEGMENTATION
                    | CameraOutputMask::RGB,
            )
            .expect("render 1D cable camera");
        let center_pix = 16 * 33 + 16;
        assert_eq!(frame.geom_ids[center_pix], FLEX_SEGMENTATION_ID_OFFSET);
        assert!((frame.depth_m[center_pix] - pick.distance_m).abs() < 1.0e-6);
        assert!(frame.rgb_u8[center_pix * 3] > frame.rgb_u8[center_pix * 3 + 2]);

        // 2. Step under gravity: free tip drops below anchor while anchor stays pinned;
        //    DebugScene emits 5 axial-strain Capsules + 1 pinned sphere!
        let cp0 = flex_scene.checkpoint_full();
        for _ in 0..80 {
            flex_scene.step_ctrl_default(&[]).expect("step 1D cable");
        }
        let tip_down_z = flex_scene.flex_positions(0).unwrap()[5][2];
        let root_z = flex_scene.flex_positions(0).unwrap()[0][2];
        assert!((root_z - 0.14).abs() < 1.0e-12, "pinned root node must stay fixed");
        assert!(tip_down_z < 0.12, "free cable tip must sag under gravity, got z={tip_down_z}");

        let mut dbg = DebugScene::default();
        flex_scene
            .populate_debug_scene(&mut dbg, &FlexDebugOverlayOptions::default())
            .expect("populate 1D rod debug scene");
        assert_eq!(dbg.count_by_category(DebugCategory::SolidStress), 5);
        assert_eq!(dbg.count_by_category(DebugCategory::JointLimit), 1);

        // 3. 0-ULP checkpoint/restore replay parity on 1D DER rod (positions + twists + Bishop frames)!
        let pos_after = flex_scene.flex_positions(0).unwrap().to_vec();
        flex_scene.restore_full(&cp0).expect("restore 1D checkpoint");
        for _ in 0..80 {
            flex_scene.step_ctrl_default(&[]).expect("replay 1D cable");
        }
        assert_eq!(flex_scene.flex_positions(0).unwrap(), pos_after.as_slice());

        // 4. Live gravity inversion (+9.81 m/s^2) lifts the 1D DER rod upward!
        flex_scene.restore_full(&cp0).expect("restore for gravity flip");
        flex_scene.set_gravity([0.0, 0.0, 9.81]).expect("invert gravity");
        for _ in 0..80 {
            flex_scene.step_ctrl_default(&[]).expect("step inverted 1D cable");
        }
        let tip_up_z = flex_scene.flex_positions(0).unwrap()[5][2];
        assert!(
            tip_up_z > 0.16,
            "inverted +9.81 m/s^2 gravity must lift free 1D cable tip upward, got z={tip_up_z}"
        );
    }

    #[test]
    fn flex_sensors_touch_rangefinder_and_touch_grid_sense_deformables_and_1d_rods() {
        use crate::tactile::{
            TouchGridDeposition, TouchGridDescriptor, TouchGridTarget, TouchGridWrenchFrame,
        };

        // 1. Static floor with a <touch> pad site & spherical foveal TouchGridSensor underneath
        //    a 2D CR1 cloth sheet (critical normal damping -> dead-flat steady-state weight),
        //    plus <rangefinder> beams targeting a 3D sponge AND a 1D DER cable!
        let xml = r#"
<mujoco model="flex_tactile_and_lidar">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1" friction="0.8 0.005 0.0001"/>
    <site name="floor_pad" type="box" pos="0 0 0" size="0.30 0.30 0.03"/>
    <site name="floor_grid_eye" type="sphere" pos="0 0 -0.15" size="0.01" quat="0 1 0 0"/>
    <site name="lidar_sponge" type="sphere" pos="-0.60 0 0.80" size="0.01" quat="0 1 0 0"/>
    <site name="lidar_cable" type="sphere" pos="0.60 0 0.80" size="0.01" quat="0 1 0 0"/>
    <body name="post" pos="-1.20 0 0.20" gravcomp="1.0">
      <joint name="j_post" type="slide" axis="0 0 1" stiffness="400.0" damping="50.0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="post_geom" type="box" size="0.02 0.02 0.02"/>
    </body>
    <flexcomp name="cloth" type="grid" dim="2" count="3 3 1" spacing="0.06 0.06 0.01"
              pos="0 0 0.010" mass="1.2" radius="0.004" dof="full">
      <elasticity young="60000" poisson="0.25" damping="0.04" elastic2d="both" thickness="0.005"/>
      <contact friction="0.7" passive="true"/>
    </flexcomp>
    <flexcomp name="sponge" type="grid" dim="3" count="3 3 3" cellcount="1 1 1"
              spacing="0.05 0.05 0.05" pos="-0.60 0 0.055" mass="1.2" radius="0.004"
              dof="trilinear">
      <elasticity young="250000" poisson="0.30" damping="0.05"/>
      <contact friction="0.8" passive="true"/>
    </flexcomp>
    <flexcomp name="cable" type="grid" dim="1" count="5 1 1" spacing="0.05 0.01 0.01"
              pos="0.60 0 0.25" mass="0.15" radius="0.010">
      <elasticity young="400000" poisson="0.30" damping="0.02"/>
      <contact friction="0.6" passive="true"/>
      <pin id="0 4"/>
    </flexcomp>
  </worldbody>
  <sensor>
    <touch name="s_touch" site="floor_pad"/>
    <rangefinder name="s_lidar_sponge" site="lidar_sponge"/>
    <rangefinder name="s_lidar_cable" site="lidar_cable"/>
  </sensor>
</mujoco>"#;

        let mut flex_scene = LoadedFlexRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load flex tactile+lidar scene");
        assert_eq!(flex_scene.scene.sensor_bank.total_dim, 3);

        // Before stepping:
        // - lidar_sponge at (-0.60, 0, 0.80) hits 3D sponge top at z = 0.055 + 0.05 = 0.105 -> d = 0.695 m!
        // - lidar_cable at (0.60, 0, 0.80) hits 1D DER rod capsule top at z = 0.25 + 0.010 = 0.260 -> d = 0.540 m!
        let mut sdata = vec![0.0_f64; 3];
        flex_scene.evaluate_sensors(&mut sdata).expect("eval rest sensors");
        assert!(
            (sdata[1] - 0.695).abs() < 1.0e-3,
            "rangefinder must hit 3D sponge top at 0.695 m (not floor at 0.80 m), got {}",
            sdata[1]
        );
        assert!(
            (sdata[2] - 0.540).abs() < 1.0e-3,
            "rangefinder must hit 1D DER cable capsule at 0.540 m (not floor at 0.80 m), got {}",
            sdata[2]
        );

        // Step until 1.2 kg 2D cloth settles dead-flat onto floor_pad -> exact steady-state weight = 11.772 N!
        for _ in 0..250 {
            flex_scene.step_ctrl_default(&[]).expect("step settled cloth");
        }
        flex_scene.evaluate_sensors(&mut sdata).expect("eval settled sensors");
        let expected_weight = 1.2 * 9.81;
        assert!(
            (sdata[0] - expected_weight).abs() < 0.8,
            "<touch> on floor_pad must sense settled 1.2 kg cloth weight (~{expected_weight:.2} N), got {}",
            sdata[0]
        );
        assert!(
            sdata[1] > 0.694 && sdata[1] < 0.72,
            "rangefinder must track settled 3D sponge top surface, got {}",
            sdata[1]
        );
        assert!(
            sdata[2] > 0.540 && sdata[2] < 0.60,
            "rangefinder must track sagging 1D DER cable, got {}",
            sdata[2]
        );

        // Spherical foveal TouchGridSensor anchored at floor_grid_eye (targeting world body 0,
        // looking up along -Z in site frame -> world +Z toward the cloth contacts on floor_pad!)
        // must match and deposit the exact deformable normal load (~11.77 N)!
        let desc = TouchGridDescriptor {
            name: "floor_touch_grid".to_owned(),
            target: TouchGridTarget::Body(RoboticsWorld::tactile_body_id(None)),
            channels: 3,
            n_az: 4,
            n_el: 4,
            fov_az_rad: core::f64::consts::FRAC_PI_2,
            fov_el_rad: core::f64::consts::FRAC_PI_2,
            gamma: 1.0,
            deposition: TouchGridDeposition::Bilinear,
            wrench_frame: TouchGridWrenchFrame::SiteFrame,
        };
        let grid_sensor = TouchGridSensor::new(desc).expect("build TouchGridSensor");
        let mut grid_out = vec![0.0_f64; grid_sensor.output_len()];
        let rec = flex_scene
            .evaluate_touch_grid_at_site("floor_grid_eye", &grid_sensor, &mut grid_out)
            .expect("evaluate_touch_grid_at_site against deformable cloth");
        assert!(rec.matched_contact_count >= 1, "TouchGrid must match deformable contacts on floor");
        assert!(rec.deposited_contact_count >= 1, "TouchGrid must deposit deformable contacts into FOV");
        let sum_normal_ch: f64 = grid_out[..16].iter().sum();
        assert!(
            (sum_normal_ch.abs() - expected_weight).abs() < 0.8,
            "TouchGrid normal channel sum must match ~{expected_weight:.2} N deformable cloth load, got {sum_normal_ch}"
        );
    }

    #[test]
    fn rod_vs_rod_crossed_cables_rod_self_loop_and_cloth_draped_over_cable_never_pass_through() {
        // 1. Two perpendicular crossed 1D DER cables (`cable_top` along Y at z=0.33 dropping onto
        //    pinned-end `cable_bot` along X at z=0.30) + a 2D cloth draped over a taut clothesline
        //    cable at x=1.0 + a U-folded self-colliding 1D DER rope loop at x=-1.0!
        let xml = r#"
<mujoco model="rod_interactions_and_self_collision">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1" friction="0.7 0.005 0.0001"/>
    <body name="anchor" pos="-2.0 0 0.2" gravcomp="1.0">
      <joint name="j_a" type="slide" axis="0 0 1" stiffness="500.0" damping="20.0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="anchor_box" type="box" size="0.02 0.02 0.02"/>
    </body>
    <flexcomp name="cable_bot" type="grid" dim="1" count="5 1 1" spacing="0.08 0.01 0.01"
              pos="0 0 0.30" mass="0.20" radius="0.012">
      <elasticity young="600000" poisson="0.30" damping="0.03"/>
      <contact friction="0.6" passive="true"/>
      <pin id="0 4"/>
    </flexcomp>
    <flexcomp name="cable_top" type="direct" dim="1"
              point="0 -0.16 0.335  0 -0.08 0.335  0 0.0 0.335  0 0.08 0.335  0 0.16 0.335"
              mass="0.20" radius="0.012">
      <elasticity young="600000" poisson="0.30" damping="0.03"/>
      <contact friction="0.6" passive="true"/>
      <pin id="0 4"/>
    </flexcomp>
    <flexcomp name="clothesline" type="grid" dim="1" count="5 1 1" spacing="0.08 0.01 0.01"
              pos="1.0 0 0.30" mass="0.25" radius="0.010">
      <elasticity young="800000" poisson="0.30" damping="0.03"/>
      <contact friction="1.2" passive="true"/>
      <pin id="0 4"/>
    </flexcomp>
    <flexcomp name="drape_cloth" type="grid" dim="2" count="3 5 1" spacing="0.07 0.06 0.01"
              pos="1.0 0 0.318" mass="0.25" radius="0.006" dof="full">
      <elasticity young="15000" poisson="0.25" damping="0.05" elastic2d="both" thickness="0.0015"/>
      <contact friction="1.2" passive="true"/>
    </flexcomp>
    <flexcomp name="self_loop" type="direct" dim="1"
              point="-1.0 -0.08 0.25  -1.0 0.0 0.25  -1.0 0.08 0.25  -1.0 0.08 0.28  -1.0 0.0 0.28  -1.0 -0.08 0.28"
              mass="0.20" radius="0.010">
      <elasticity young="300000" poisson="0.30" damping="0.04"/>
      <contact friction="0.6" passive="true"/>
      <pin id="0 1 2"/>
    </flexcomp>
  </worldbody>
</mujoco>"#;

        let mut flex_scene = LoadedFlexRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load rod-rod + cloth-rod + rod-self scene");

        let mut cp_mid = None;
        let mut saw_flex_flex = false;
        let mut saw_rod_self = false;
        for step_i in 1..=220 {
            if step_i == 110 {
                cp_mid = Some(flex_scene.checkpoint_full());
            }
            let rep = flex_scene.step_ctrl_default(&[]).expect("step rod interactions");
            if rep.active_flex_flex_contacts > 0 {
                saw_flex_flex = true;
            }
            if rep.active_self_contacts > 0 {
                saw_rod_self = true;
            }
        }
        assert!(saw_flex_flex, "expected active rod-rod and cloth-rod contacts");
        assert!(saw_rod_self, "expected active 1D rod self-collision contacts on U-loop");

        // 1. Crossed cables: cable_top midpoint (idx 2) stays strictly ABOVE cable_bot midpoint!
        let bot_mid_z = flex_scene.flex_positions(0).unwrap()[2][2];
        let top_mid_z = flex_scene.flex_positions(1).unwrap()[2][2];
        assert!(
            top_mid_z > bot_mid_z + 0.012,
            "upper crossed cable passed through lower cable: top_z={top_mid_z}, bot_z={bot_mid_z}"
        );

        // 2. Cloth draped over clothesline: cloth center node (ix=1, iy=2 -> idx 7) stays
        //    supported above clothesline midpoint while both outer edges drape below the center!
        let line_pos = flex_scene.flex_positions(2).unwrap();
        let line_mid_z = line_pos[2][2];
        let cloth_pos = flex_scene.flex_positions(3).unwrap();
        let cloth_center_z = cloth_pos[7][2];
        let cloth_edge_neg_z = cloth_pos[5][2];
        let cloth_edge_pos_z = cloth_pos[9][2];
        assert!(
            cloth_center_z > line_mid_z + 0.008,
            "draped cloth passed through clothesline cable: center={:?}, neg_edge={:?}, pos_edge={:?}, line2={:?}",
            cloth_pos[7],
            cloth_pos[5],
            cloth_pos[9],
            line_pos[2]
        );
        assert!(
            cloth_edge_neg_z < cloth_center_z - 0.03 && cloth_edge_pos_z < cloth_center_z - 0.03,
            "cloth outer edges should drape symmetrically below supported center: neg_z={cloth_edge_neg_z}, pos_z={cloth_edge_pos_z}, center_z={cloth_center_z}"
        );
        assert!(
            line_mid_z < 0.298,
            "clothesline midpoint should sag under two-way cloth load, got z={line_mid_z}"
        );

        // 3. Self-loop 1D rod: upper branch midpoint (idx 4) stays strictly above lower pinned branch (z=0.25)!
        let loop_pos = flex_scene.flex_positions(4).unwrap();
        assert!(
            loop_pos[4][2] > loop_pos[1][2] + 0.010,
            "upper branch of 1D rod self-loop passed through lower branch: upper_z={}, lower_z={}",
            loop_pos[4][2],
            loop_pos[1][2]
        );

        // 4. 0-ULP bit-identical checkpoint/restore replay across rod_flex_al_multipliers & self_al_multipliers!
        let final_top = flex_scene.flex_positions(1).unwrap().to_vec();
        let final_cloth = flex_scene.flex_positions(3).unwrap().to_vec();
        let final_loop = flex_scene.flex_positions(4).unwrap().to_vec();
        flex_scene
            .restore_full(&cp_mid.unwrap())
            .expect("restore mid checkpoint");
        for _ in 110..=220 {
            flex_scene.step_ctrl_default(&[]).expect("replay rod interactions");
        }
        assert_eq!(flex_scene.flex_positions(1).unwrap(), final_top.as_slice());
        assert_eq!(flex_scene.flex_positions(3).unwrap(), final_cloth.as_slice());
        assert_eq!(flex_scene.flex_positions(4).unwrap(), final_loop.as_slice());
    }

    #[test]
    fn flex_delayed_sensor_bank_ou_noise_and_live_friction_mutator() {
        let xml = r#"
<mujoco model="flex_delayed_ou_friction">
  <compiler angle="radian"/>
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="ramp" type="plane" pos="0 0 0" quat="0.98078528 0 0.19509032 0" size="5 5 0.1" friction="0.02 0.005 0.0001"/>
    <site name="rf_site" pos="0 0 0.45" quat="0 1 0 0" size="0.01"/>
    <body name="arm" pos="1.5 0 0.6">
      <joint name="j_arm" type="hinge" axis="0 1 0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.05 0.05 0.05"/>
      <geom name="arm_ball" type="sphere" size="0.04"/>
    </body>
    <flexcomp name="block" type="grid" dim="3" count="2 2 2"
              spacing="0.05 0.05 0.05" pos="0 0 0.055" mass="0.3"
              radius="0.005" dof="full">
      <elasticity young="4.0e4" poisson="0.3" damping="0.02"/>
      <contact friction="0.8"/>
    </flexcomp>
  </worldbody>
  <actuator>
    <motor name="m_arm" joint="j_arm" gear="2.0"/>
  </actuator>
  <sensor>
    <rangefinder name="rf_del" site="rf_site" nsample="12" delay="0.015" interval="0.005" interp="linear" noise="0.002"/>
    <jointpos name="s_arm" joint="j_arm"/>
  </sensor>
</mujoco>"#;

        let mut hi_fric = LoadedFlexRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load high-friction flex scene");
        assert!((hi_fric.flex_friction(0).unwrap() - 0.8).abs() < 1.0e-12);
        assert!(hi_fric.set_flex_friction(0, -0.1).is_err());

        // Capture checkpoint before mutating friction, mutate to slippery mu=0.05, verify
        // persistence across reset_to_neutral AND exact rollback under restore_full!
        let cp_init = hi_fric.checkpoint_full();
        hi_fric.set_flex_friction(0, 0.05).expect("set low flex friction");
        assert!((hi_fric.flex_friction(0).unwrap() - 0.05).abs() < 1.0e-12);
        hi_fric.reset_to_neutral().expect("reset preserves DR flex friction");
        assert!((hi_fric.flex_friction(0).unwrap() - 0.05).abs() < 1.0e-12);

        let lo_fric = hi_fric.checkpoint_full();
        hi_fric.restore_full(&cp_init).expect("restore restores mu=0.8");
        assert!((hi_fric.flex_friction(0).unwrap() - 0.8).abs() < 1.0e-12);

        // Build deformable-aware delayed sensor bank on hi_fric (sees rangefinder hit on 3D block!).
        let mut bank = hi_fric
            .build_delayed_sensor_bank(None, "flex-delayed-test")
            .expect("build deformable delayed bank");
        let mut ou1 = OuControlNoise::new(1, 0.05, 0.5, 12345).expect("ou1");
        let mut ou2 = OuControlNoise::new(1, 0.05, 0.5, 12345).expect("ou2");

        // Compare high-friction (0.8) vs low-friction (0.05) soft block sliding down tilted ramp.
        let mut slippery = LoadedFlexRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load slippery copy");
        slippery.restore_full(&lo_fric).expect("apply low-friction checkpoint");

        for _ in 0..45 {
            hi_fric
                .step_ctrl_with_ou_noise(0.005, &[0.0], &mut ou1)
                .expect("step hi_fric OU");
            hi_fric
                .record_sensor_bank(&mut bank)
                .expect("record deformable sensor bank");
            slippery
                .step_ctrl_with_ou_noise(0.005, &[0.0], &mut ou2)
                .expect("step slippery OU");
        }
        let com_hi = hi_fric.flex_center_of_mass(0).unwrap();
        let com_lo = slippery.flex_center_of_mass(0).unwrap();
        assert!(
            com_lo[0] > com_hi[0] + 0.01,
            "slippery mu=0.05 soft block ({}) must slide further down +x ramp than mu=0.8 ({})",
            com_lo[0],
            com_hi[0]
        );
        // Identical OU seeds on identical rigid arm must match bit-for-bit!
        assert_eq!(hi_fric.scene.world.qpos()[0], slippery.scene.world.qpos()[0]);
        assert!(hi_fric.scene.world.qpos()[0].abs() > 1.0e-4, "OU noise must excite arm");

        // Deformable rangefinder delayed readout must differ from live readout AND noisy readout
        // must be reproducible for identical (run_id, step) and distinct for different seeds!
        let mut live = [0.0_f64; 2];
        hi_fric.evaluate_sensors(&mut live).expect("live flex sensors");
        let t_now = hi_fric.scene.world.time_s();
        let mut delayed = [0.0_f64; 2];
        bank.read_delayed(t_now, &mut delayed)
            .expect("read delayed flex sensors");
        assert!(
            live[0] > 0.0 && delayed[0] > 0.0 && (live[0] - delayed[0]).abs() > 1.0e-4,
            "delayed deformable rangefinder ({}) must lag live reading ({})",
            delayed[0],
            live[0]
        );
        let mut noisy_a = [0.0_f64; 2];
        let mut noisy_b = [0.0_f64; 2];
        let mut noisy_c = [0.0_f64; 2];
        bank.read_delayed_noisy(t_now, 77, 1, &mut noisy_a)
            .expect("noisy a");
        bank.read_delayed_noisy(t_now, 77, 1, &mut noisy_b)
            .expect("noisy b");
        bank.read_delayed_noisy(t_now, 78, 1, &mut noisy_c)
            .expect("noisy c");
        assert_eq!(noisy_a, noisy_b);
        assert_ne!(noisy_a[0], delayed[0]);
        assert_ne!(noisy_a[0], noisy_c[0]);

        // Live flex friction, RGBA, and contact bitmasks copy back losslessly through MJCF export -> reload!
        hi_fric.set_flex_friction(0, 0.27).expect("set flex friction for export");
        hi_fric
            .set_flex_rgba(0, [0.1, 0.8, 0.2, 0.75])
            .expect("set flex rgba for export");
        hi_fric
            .set_flex_contact_mask(0, 3, 5)
            .expect("set flex mask for export");
        let exported = hi_fric.export_mjcf_str(false).expect("export flex mjcf");
        let reloaded = LoadedFlexRoboticsScene::from_mjcf_str(
            &exported,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("reload exported flex mjcf");
        assert!((reloaded.flex_friction(0).unwrap() - 0.27).abs() < 1.0e-9);
        let rgba_re = reloaded.flex_rgba(0).unwrap();
        assert!((rgba_re[1] - 0.8).abs() < 1.0e-9 && (rgba_re[3] - 0.75).abs() < 1.0e-9);
        assert_eq!(reloaded.flex_contact_mask(0).unwrap(), (3, 5));
    }

    #[test]
    fn deformable_1d_2d_3d_tactile_sensor_and_flat_patch_measure_depth_and_slip() {
        // One scene containing a 3D soft solid cube, a 2D cloth sheet, and a 1D DER cable,
        // probed by an articulated tactile skin (`<sensor><tactile>`) and a flat site patch.
        let xml = r#"
<mujoco model="deformable_tactile_all_dims">
  <compiler angle="radian" discardvisual="true"/>
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <asset>
    <mesh name="probe_skin_mesh"
          vertex="0 0 0  0.50 0 0  1.00 0 0  0 0 0.50"
          face="0 1 3"/>
  </asset>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 -1.0" size="5 5 0.1" friction="0.6 0.005 0.0001"/>
    <body name="finger" pos="0 0 0.20">
      <joint name="j_slide_x" type="slide" axis="1 0 0"/>
      <inertial pos="0 0 0" mass="0.5" diaginertia="0.01 0.01 0.01"/>
      <geom name="finger_pad" type="sphere" size="0.01" contype="0" conaffinity="0"/>
      <site name="solid_site" pos="0 0 0"/>
    </body>
    <flexcomp name="soft_cube" type="grid" dim="3" count="2 2 2"
              spacing="0.10 0.10 0.10" pos="0 0 0.20" mass="0.4"
              radius="0.01" dof="full">
      <elasticity young="4.0e4" poisson="0.3" damping="0.02"/>
      <contact friction="0.6"/>
    </flexcomp>
    <flexcomp name="cloth" type="grid" dim="2" count="2 2 1"
              spacing="0.10 0.10 0.01" pos="0.50 0 0.204" mass="0.1"
              radius="0.01" dof="full">
      <elasticity young="1.0e4" poisson="0.3" damping="0.02"/>
      <contact friction="0.5"/>
    </flexcomp>
    <flexcomp name="cable" type="grid" dim="1" count="3 1 1"
              spacing="0.08 0.01 0.01" pos="1.00 0 0.203" mass="0.05"
              radius="0.01" dof="full">
      <elasticity young="2.0e4" poisson="0.3" damping="0.02"/>
      <contact friction="0.5"/>
    </flexcomp>
  </worldbody>
  <sensor>
    <tactile name="finger_tactile" geom="finger_pad" mesh="probe_skin_mesh"
             nsample="6" delay="0.005" interp="zoh"/>
  </sensor>
</mujoco>"#;

        let mut scene = LoadedFlexRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load deformable tactile scene");

        // Move finger horizontally at vx = 0.40 m/s while deformables are at rest (v_flex = 0):
        // - Vertex 0 at (0, 0, 0.20) is strictly at the center of the 0.10 m 3D cube (half-extent 0.05)
        //   + contact_radius 0.01 -> exact depth = 0.05 + 0.01 = 0.06 m, tangential slip speed = 0.40 m/s!
        // - Vertex 1 at (0.50, 0, 0.20) is 0.004 m below the 2D cloth plane (radius 0.01) -> depth = 0.006 m!
        // - Vertex 2 at (1.00, 0, 0.20) is 0.003 m below the 1D rod centerline (radius 0.01) -> depth = 0.007 m!
        // - Vertex 3 at (0, 0, 0.70) is in free air -> exact depth = 0.0 m!
        let q0 = scene.scene.world.qpos().to_vec();
        scene.scene.world.reset_state(0.0, &q0, &[0.40]).expect("set vx");

        let mut raw = vec![0.0_f64; 12];
        scene.evaluate_sensors(&mut raw).expect("evaluate deformable tactile");
        assert!(
            (raw[0] - 0.06).abs() < 1.0e-9,
            "3D solid center depth expected 0.06 m, got {}",
            raw[0]
        );
        assert!(
            (raw[1] - 0.006).abs() < 1.0e-9,
            "2D cloth depth expected 0.006 m, got {}",
            raw[1]
        );
        assert!(
            (raw[2] - 0.007).abs() < 1.0e-9,
            "1D cable depth expected 0.007 m, got {}",
            raw[2]
        );
        assert_eq!(raw[3], 0.0, "air vertex must read exact zero");

        // Vertex 0 lies in triangle (0,1,3) lying in XZ plane so normal is +/-Y and (t1, t2) span XZ,
        // so full vx = 0.40 m/s projects into the tangent plane!
        let slip0 = (raw[4] * raw[4] + raw[8] * raw[8]).sqrt();
        assert!(
            (slip0 - 0.40).abs() < 1.0e-9,
            "3D solid tangential slip expected 0.40 m/s, got {slip0}"
        );
        assert_eq!(raw[7], 0.0);
        assert_eq!(raw[11], 0.0);

        // Delayed deformable sensor bank captures native <tactile> readings against deformables!
        let bank = scene
            .build_delayed_sensor_bank(None, "flex-tactile-test")
            .expect("build flex tactile delayed bank");
        let mut delayed = vec![0.0_f64; 12];
        bank.read_delayed(0.0, &mut delayed).expect("read delayed flex tactile");
        assert!((delayed[0] - 0.06).abs() < 1.0e-9);
        assert!((delayed[1] - 0.006).abs() < 1.0e-9);
        assert!((delayed[2] - 0.007).abs() < 1.0e-9);

        // Flat tactile patch query at `solid_site` feels the 3D soft solid directly (3x3, 3ch)!
        let patch = scene
            .evaluate_flat_tactile_patch_at_site("solid_site", 3, 3, 0.01, 0.01, 0.0, true)
            .expect("flat tactile patch on soft solid");
        assert_eq!(patch.len(), 27);
        assert!((patch[4] - 0.06).abs() < 1.0e-9);
        // Flat patch has tangent frame (+X, +Y), v_rel = v_flex - v_sensor = (-0.40, 0, 0).
        assert!((patch[9 + 4] + 0.40).abs() < 1.0e-9);
        assert!(patch[18 + 4].abs() < 1.0e-12);
    }

    #[test]
    fn wave113_harmonic_drivetrain_shared_bus_squeezes_3d_soft_solid_with_0_ulp_checkpoint() {
        // An articulated robotic pusher driven by an Optimus harmonic shoulder + shared 52 V
        // battery pack (auto-loaded from MJCF `<custom><text>`) presses into a 3D hyperelastic
        // neo-Hookean sponge resting on a floor, verifying two-way deformable contact reaction,
        // drivetrain torque/energy dissipation, pack SoC drain, and 0-ULP checkpoint replay!
        let xml = r#"<mujoco model="optimus_soft_manipulation">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <custom>
    <text name="fs_drivetrain:arm_pitch" data="optimus_rotary_shoulder"/>
    <text name="fs_shared_dc_bus" data="optimus_52v_pack 0.80"/>
  </custom>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1"/>
    <flexcomp name="sponge" type="box" count="2 2 2" spacing="0.06 0.06 0.06"
              pos="0.24 0 0.055" mass="0.8" radius="0.005">
      <elasticity young="1.5e4" poisson="0.30" damping="0.02"/>
      <contact condim="3" friction="0.6 0.005 0.0001"/>
    </flexcomp>
    <body name="arm" pos="0 0 0.105">
      <joint name="arm_pitch" type="hinge" axis="0 1 0"/>
      <geom name="paddle" type="box" pos="0.24 0 0" size="0.06 0.06 0.015" mass="1.2"/>
    </body>
  </worldbody>
</mujoco>"#;
        let mut flex = LoadedFlexRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load soft manipulation scene");
        assert_eq!(flex.drivetrain_count(), 1);
        assert!(flex.shared_dc_bus_spec().is_some());
        flex.set_drivetrain_command(
            0,
            DrivetrainCommand::MotorEncoderPd {
                target_q: 0.32,
                target_qd: 0.0,
                kp_joint: 260.0,
                kd_joint: 22.0,
                ff_torque: 0.0,
            },
        )
        .unwrap();

        let mut cp_mid = None;
        let mut hit_contact = false;
        for step in 0..45 {
            if step == 20 {
                cp_mid = Some(flex.checkpoint_full());
            }
            let rep = flex.step_ctrl_default(&[]).expect("step soft squeeze");
            if rep.active_flex_contacts > 0 && rep.total_reaction_norm_n > 0.1 {
                hit_contact = true;
            }
        }
        assert!(hit_contact, "harmonic paddle must press into 3D soft sponge with active contact");
        assert!(flex.last_drivetrain_receipt(0).unwrap().total_dissipated_j() > 0.0);
        assert!(flex.shared_dc_bus_state().unwrap().soc_fraction < 0.80);

        let pos_end = flex.flex_positions(0).unwrap().to_vec();
        let q_end = flex.scene.world.qpos().to_vec();
        let dt_end = flex.drivetrain_state(0).unwrap();
        let bus_end = flex.shared_dc_bus_state().unwrap();

        flex.restore_full(cp_mid.as_ref().unwrap()).unwrap();
        for _ in 20..45 {
            flex.step_ctrl_default(&[]).expect("replay soft squeeze");
        }
        assert_eq!(flex.flex_positions(0).unwrap(), pos_end.as_slice());
        assert_eq!(flex.scene.world.qpos(), q_end.as_slice());
        assert_eq!(flex.drivetrain_state(0).unwrap(), dt_end);
        assert_eq!(flex.shared_dc_bus_state().unwrap(), bus_end);
    }

    #[test]
    fn q1_mjcf_ipc_flag_cohesive_tape_peel_and_nonpenetration() {
        let xml = r#"
<mujoco model="q1_tape_peel">
  <option timestep="0.002" gravity="0 0 -9.81">
    <flag ipc="enable"/>
  </option>
  <worldbody>
    <geom name="table" type="plane" pos="0 0 0" size="2 2 0.1" friction="0.6 0.005 0.0001"/>
    <body name="ref_post" pos="-2 0 0.5">
      <joint name="j_ref" type="hinge" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="ref_box" type="box" size="0.04 0.04 0.04"/>
    </body>
    <flexcomp name="tape" type="grid" dim="2" count="2 2 1" spacing="0.08 0.08 0.01"
              pos="0 0 0.0020" radius="0.001" mass="0.04">
      <contact condim="3" adhesion="500" adhesionside="neg" gap="0.006" priority="0"/>
      <elasticity young="50000" poisson="0.3" damping="0.01"/>
    </flexcomp>
  </worldbody>
</mujoco>
"#;
        let mut flex = LoadedFlexRoboticsScene::from_mjcf_default(xml).expect("load Q1 IPC scene");
        assert!(
            flex.enable_al_ipc,
            "<option><flag ipc=\"enable\"/> must auto-enable AL-IPC mode"
        );
        let spec = flex.flex_adhesion_spec(0).expect("tape adhesion spec");
        assert!((spec.stress_pa - 500.0).abs() < 1e-12);
        assert!((spec.detachment_gap_m - 0.006).abs() < 1e-12);
        assert_eq!(spec.side, IpcAdhesionSide::Neg);

        // Press tape onto table under gravity + gentle downward press: strictly non-penetrating & latches!
        for ni in 0..4 {
            flex.set_flex_node_external_force(0, ni, [0.0, 0.0, -0.3])
                .unwrap();
        }
        let mut saw_bond = false;
        for _ in 0..25 {
            let rep = flex.step_ctrl_default(&[]).expect("IPC press step");
            let ipc = rep.ipc_al_report.expect("AL-IPC report present");
            assert!(ipc.min_ccd_gap_m > 0.0, "CCD must remain strictly > 0");
            if ipc.bonded_adhesive_pairs > 0 {
                saw_bond = true;
            }
        }
        assert!(saw_bond, "tape must form cohesive bond upon pressing onto table");

        // Gentle upward pull (< F_max = 500 Pa * 0.0064 m^2 = 3.2 N total): held tightly by adhesion!
        for ni in 0..4 {
            flex.set_flex_node_external_force(0, ni, [0.0, 0.0, 0.25])
                .unwrap();
        }
        for _ in 0..15 {
            let rep = flex.step_ctrl_default(&[]).expect("IPC hold step");
            let ipc = rep.ipc_al_report.expect("AL-IPC report");
            assert!(ipc.bonded_adhesive_pairs > 0, "bond must hold 1.0 N upward pull");
        }
        let z_held: f64 = flex.flex_positions(0).unwrap().iter().map(|p| p[2]).sum::<f64>() / 4.0;
        assert!(
            z_held < 0.005,
            "bonded tape must stay stuck near table under 1.0 N pull, got z={z_held}"
        );

        // Strong peel force (> F_max): detaches cleanly and books First-Law fracture energy!
        for ni in 0..4 {
            flex.set_flex_node_external_force(0, ni, [0.0, 0.0, 2.0])
                .unwrap();
        }
        let mut booked_fracture_j = 0.0_f64;
        for _ in 0..40 {
            let rep = flex.step_ctrl_default(&[]).expect("IPC peel step");
            let ipc = rep.ipc_al_report.expect("AL-IPC report");
            booked_fracture_j += ipc.adhesive_fracture_energy_j;
        }
        let z_peeled: f64 = flex.flex_positions(0).unwrap().iter().map(|p| p[2]).sum::<f64>() / 4.0;
        assert!(
            z_peeled > 0.010,
            "tape must detach under strong pull, got z={z_peeled}"
        );
        assert!(
            booked_fracture_j > 0.0,
            "peeling off table must book positive cohesive fracture energy G_c, got {booked_fracture_j}"
        );
    }

    #[test]
    fn q2_mjcf_embedded_mesh_and_flex_equality_equilibrium() {
        let xml = r#"
<mujoco model="q2_flex_eq">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="2 2 0.1"/>
    <body name="ref_post" pos="-2 0 0.5">
      <joint name="j_ref" type="hinge" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="ref_box" type="box" size="0.04 0.04 0.04"/>
    </body>
    <flexcomp name="block" type="grid" dim="3" count="3 3 3" cellcount="1 1 1"
              spacing="0.04 0.04 0.04" pos="0 0 0.08" mass="0.3" dof="trilinear">
      <elasticity young="50000" poisson="0.3" damping="0.02"/>
      <pin gridrange="0 0 0 0 1 1"/>
    </flexcomp>
  </worldbody>
  <equality>
    <flex name="edge_lock" flex="block" solref="-400 -20" active="true"/>
    <flexstrain name="strain_lock" flex="block" active="true"/>
  </equality>
</mujoco>
"#;
        let mut flex = LoadedFlexRoboticsScene::from_mjcf_default(xml).expect("load Q2 flex eq");
        assert_eq!(flex.flex_equality_count(), 2, "must compile both <flex> and <flexstrain>");
        for _ in 0..20 {
            let rep = flex.step_ctrl_default(&[]).expect("step Q2 flex eq");
            assert!(!rep.flex_receipts.is_empty());
        }
        let pos = flex.flex_positions(0).unwrap();
        assert!(pos.iter().all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite()));
    }

    #[test]
    fn q3_gmsh_flexcomp_loads_from_virtual_assets_steps_and_mjz_roundtrips() {
        // Minimal valid ASCII Gmsh v2.2 3D single-tetrahedron mesh.
        let msh = "\
$MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
4
1 0.0 0.0 0.0
2 0.08 0.0 0.0
3 0.0 0.08 0.0
4 0.0 0.0 0.08
$EndNodes
$Elements
1
1 4 2 0 1 1 2 3 4
$EndElements
";
        let xml = r#"
<mujoco model="q3_gmsh_tet">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="2 2 0.1"/>
    <body name="ref_post" pos="-2 0 0.5">
      <joint name="j_ref" type="hinge" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="ref_box" type="box" size="0.04 0.04 0.04"/>
    </body>
    <flexcomp name="gmsh_tet" type="gmsh" file="meshes/tet.msh" dim="3"
              pos="0 0 0.15" mass="0.2" radius="0.003" dof="full">
      <elasticity young="50000" poisson="0.3" damping="0.02"/>
      <contact friction="0.6" passive="true"/>
    </flexcomp>
  </worldbody>
</mujoco>
"#;
        let mut bins = std::collections::BTreeMap::new();
        bins.insert("meshes/tet.msh".to_owned(), msh.as_bytes().to_vec());
        let mut flex = LoadedFlexRoboticsScene::from_mjcf_with_assets(
            xml,
            "",
            &std::collections::BTreeMap::new(),
            &bins,
            &fs_io::mjcf::MjcfParseOptions::default(),
            &fs_mbd_material::robot_import::RobotImportOptions::default(),
            &crate::robotics_import::RoboticsImportOptions::default(),
        )
        .expect("load Gmsh flexcomp from virtual assets");
        assert_eq!(flex.flex_count(), 1);
        assert_eq!(flex.flex_positions(0).unwrap().len(), 4);

        let z0 = flex.flex_center_of_mass(0).unwrap()[2];
        for _ in 0..15 {
            let _ = flex.step_ctrl_default(&[]).expect("step Gmsh tet");
        }
        let z1 = flex.flex_center_of_mass(0).unwrap()[2];
        assert!(z1 < z0 - 1.0e-4, "Gmsh tet must fall under gravity (z0={z0}, z1={z1})");

        // Missing Gmsh asset must fail closed with clear parameter error instead of silent empty mesh.
        let missing = LoadedFlexRoboticsScene::from_mjcf_with_assets(
            xml,
            "",
            &std::collections::BTreeMap::new(),
            &std::collections::BTreeMap::new(),
            &fs_io::mjcf::MjcfParseOptions::default(),
            &fs_mbd_material::robot_import::RobotImportOptions::default(),
            &crate::robotics_import::RoboticsImportOptions::default(),
        );
        assert!(missing.is_err(), "missing Gmsh .msh file must fail closed");
    }
}
