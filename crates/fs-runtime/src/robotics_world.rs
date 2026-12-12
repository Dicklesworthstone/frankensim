//! Unified, `wasm32`-clean multi-robot / multi-prop simulation world facade
//! (`frankensim-lhv7v.6`, `T0-14`).
//!
//! Wires together FrankenSim's `k6d9k` robotics leaf modules into one cohesive
//! owner so downstream applications (such as `franken_robotics` `kitchen_world_wasm`
//! and `frob-fsim`) do not need to re-implement broadphase, narrowphase dispatch,
//! constraint-row assembly, dynamic workspace resizing, tree sleeping, or split
//! peer-substep orchestration:
//!
//! - **Kinematics & Jacobians:** [`fs_mbd::articulated::ArticulatedModel`],
//!   [`fs_mbd::articulated::com_frame::ComFrameWorkspace`] (`subtree_com`-rooted
//!   world-oriented Jacobians), and `O(n)` `inverse_dynamics_into` RNEA bias.
//! - **Broadphase:** covariance-aligned radix-sort [`SapBroadPhase`] with
//!   [`CollisionFilter`] (`contype`/`conaffinity`, parent-child & `<exclude>`).
//! - **Narrowphase:** canonical symmetric [`collide_geom_pair`] unifying
//!   `primitives`, `multiccd` (GJK/EPA + MultiCCD), `heightfield` (incl. `ConvexHull`),
//!   and `sdf`, with explicit refusal counting (`narrowphase_error_count`,
//!   `last_narrowphase_error` — never silently dropped!).
//! - **Time Integration & Contact Solvers (`M + h D + h² K`):**
//!   - [`RoboticsSolverLane::PrimalCoupledCones`] — single-pass coupled elliptic
//!     or pyramidal `condim ∈ {1, 3, 4, 6}` Coulomb cones via
//!     [`step_discrete_metric_primal_into`] (opt-in `Estimate` authority, optional
//!     `primalnoslip`, no two-pass scalar box-friction hack).
//!   - [`RoboticsSolverLane::DualCoupledCones`] — single-pass Nesterov-accelerated
//!     shuffled coupled elliptic/pyramidal dual PGS via
//!     [`step_discrete_metric_dual_pgs_into`] (MuJoCo `mj_solPGS`, non-associated
//!     Coulomb friction with zero sliding normal dilation).
//!   - [`RoboticsSolverLane::DualScalarBox`] — warmstarted scalar box-constrained
//!     dual solve via [`step_discrete_metric_into`] with bounded dynamic capacity
//!     doubling ([`DEFAULT_MAX_CONSTRAINT_ROWS`] = `2048`, `64 MiB` WASM-safe).
//! - **Tree Sleeping:** velocity-threshold dormancy with contact wake propagation
//!   wired directly into `O(nv_awake)` masked CRBA/factor/solve/integration.
//! - **Split Peer-Substep Hook:** [`Self::prepare_substep`],
//!   [`Self::preview_substep`], and [`Self::finish_substep`] for callers injecting
//!   external peer contact manifolds (matching `kitchen_wasm` commit `7b7c95bd`).
//! - **Sensors:** direct 3-stage [`fs_mbd::sensors`] evaluation via cached
//!   [`SensorEvalCache`].
#![forbid(unsafe_code)]

use core::fmt;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use fs_contact::broad_phase::filter::{
    BodyFilterState, BodyPairExclude, CanonicalPair, CollisionFilter, PairOverride,
    SleepState as FilterSleep,
};
use fs_contact::broad_phase::mid_phase::{BodyBvh, GeomLocalBounds};
use fs_contact::broad_phase::sap::{SapBodyInput, SapBroadPhase, SapGeomInput, SapGeomShape};
pub use fs_contact::dispatch::{GeomDistanceOutcome, ObjectDistanceOutcome};
use fs_contact::dispatch::{
    DispatchConfig, DispatchError, GeomCollider, NarrowphaseScratch, PosedGeom, collide_geom_pair,
    geom_distance as dispatch_geom_distance, object_distance as dispatch_object_distance,
};
pub use fs_contact::frictional_multicontact::surfacevel::GeomSurfaceVelocity;
use fs_contact::frictional_multicontact::surfacevel::relative_contact_surface_velocity;
pub use fs_contact::impedance::{
    ConstraintIsland, ContactMaterial, ContactMixConvention, ContactMixPolicy,
    ContactPairOverride, FrictionMix, SolMixRule, SolverImp, SolverRef,
};
use fs_contact::impedance::{
    DEFAULT_MANIFOLD_DEDUP_TOL_M, DEFAULT_MAX_CONTACTS_PER_PAIR, ImpedanceResult, MIN_COMPLIANCE,
    ResolvedContactParams, combine_contact_materials_with_policy, cull_contact_manifold,
    discover_contact_islands, joint_space_diag_approx, make_friction_damping_b, make_impedance,
};
pub use fs_contact::manifold_cache::{
    ContactManifoldCache, FrictionBound, ManifoldCacheConfig, ManifoldCommitReceipt, ManifoldKey,
    ManifoldMatchKind, ManifoldQueryReceipt,
};
use fs_contact::manifold_cache::{ContactFrame, WitnessQuery};
use fs_contact::primal_proximal::{
    ConeEncoding, ContactDim, EqualityRow, FrictionLossRow, PrimalContact, PrimalSolution,
    PrimalSolverConfig,
};
use fs_contact::speculative::{
    SpeculativeConfig, SpeculativeContact, SpeculativeDistanceMode, SpeculativeGeom,
    SpeculativeScratch, speculative_advance_pair_into,
};
pub use fs_control::ControlError;
pub use fs_control::drivetrain::{
    CoggingHarmonic, ComplianceLaw, DrivetrainCommand, DrivetrainOutputEval, DrivetrainSpec,
    DrivetrainState, DrivetrainStepReceipt, KteHarmonic, LinkageKinematics, MotorFrictionParams,
    PmsmMotorParams, SharedDcBusReceipt, SharedDcBusSpec, SharedDcBusState, TransmissionKind,
    screw_thread_efficiencies,
};
pub use fs_control::perturb::{PerturbConfig, PerturbMode, PerturbState, PerturbWrench, RigidPose};
use fs_control::perturb::{
    SelectedBodyKinematics, effective_mass_from_inv_trace, paused_free_root_pose_for_child_drag,
};
pub use fs_control::sim_control::{
    DEFAULT_SIM_PROFILER_FRAMES, DivergenceReason, OuControlNoise, ProfilerClock, SimControlError,
    SimHistory, SimProfiler, SolverStat, StepControl, StepProfile, TimerLedger, TimerStage,
    TimerStat, WarningStat,
};
use fs_alloc::{ArenaConfig, ArenaPool, DualArena};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ga::{Mat3, Quat, Se3, So3, Twist, Vec3, Wrench};
use fs_geom::heightfield::HeightFieldChart;
use fs_math::det;
pub use fs_viz::debug_scene::{
    BatchedSceneDiff, CameraInput, DebugCategory, DebugPrimitive, DebugPrimitiveKind, DebugScene,
    DebugSceneError, MIN_FLY_SPEED, Rgba, ViewportCamera, ViewportCameraFrame, ViewportCameraMode,
    orthographic_eye,
};
use fs_viz::debug_scene::perceptual_heatmap_rgba;
pub use fs_mbd::articulated::com_frame::InvWeight0;
use fs_mbd::articulated::com_frame::{
    ComFrameError, ComFrameWorkspace, com_apply_ft_into, com_crb_into, com_jac_dif_pair_world_into,
    com_point_jacobian_dot_local_into, com_point_jacobian_dot_world_into,
    com_point_jacobian_local_into, com_point_jacobian_world_into, com_pos_into, com_rne_into,
    com_subtree_angmom_matrix_into, com_subtree_com_jacobian_into, com_subtree_momentum_into,
    com_vel_into, compute_invweight0, normalize_qpos_quats_into,
};
pub use fs_mbd::articulated::discrete_metric::{
    CoupledIslandStepReceipt, PgsNesterovConfig, PgsNesterovReceipt, QaccSmoothSkipReason,
};
use fs_mbd::articulated::discrete_metric::{
    ArticulatedIntegrator, CompliantConstraintRow, CoupledConeIslandSolver, CrossBranchCoupling,
    DEFAULT_MAX_CONSTRAINT_ROWS, DEFAULT_MAX_DUAL_MATRIX_BYTES, DiscreteMetricError,
    DiscreteMetricInputs, DiscreteMetricWorkspace, DiscreteStepReceipt, UnsymImplicitWorkspace,
    eval_compliant_constraint_forces_into, solve_unsymmetric_implicit_acc_into,
    step_discrete_metric_coupled_islands_into, step_discrete_metric_into,
    unsymmetric_implicit_mul_vec_into,
};
use fs_mbd::articulated::parallel_islands::ParallelIslandConfig;
pub use fs_mbd::articulated::inverse_discrete::FwdInvReceipt;
use fs_mbd::articulated::inverse_discrete::{
    InverseDiscreteWorkspace, check_fwdinv as check_fwdinv_vectors, discrete_qacc_from_velocities,
    inverse_discrete_primal_step_into, inverse_discrete_step_into,
};
pub use fs_mbd::articulated::derivatives::{
    DerivativeError, SparseVelDerivRow, SparseVelocityJacobian, VelocityJacobianPattern,
};
use fs_mbd::articulated::derivatives::{
    SmoothVelInputs, SmoothVelWorkspace, smooth_vel_jacobian_from_com_into,
};
pub use fs_mbd::articulated::equality::EqualityConstraint;
use fs_mbd::articulated::equality::{
    EqualityEvaluation, EqualitySet, EqualityWorkspace, evaluate_equalities_with_workspace_into,
};
pub use fs_mbd::articulated::fluid::{
    EllipsoidFluidCoeffs, EllipsoidFluidGeom, FluidAccumulationReceipt, FluidError,
    FluidJacobianMode, FluidMedium,
};
use fs_mbd::articulated::fluid::{FluidWorkspace, accumulate_fluid_forces_and_jacobians};
pub use fs_mbd::articulated::joint_dynamics::{JointPlasticState, PlasticReturnReceipt};
use fs_mbd::articulated::joint_dynamics::{
    apply_joint_plastic_return_map, evaluate_gravcomp, poly_spring_force_coeff,
    poly_spring_tangent_stiffness,
};
pub use fs_mbd::articulated::tendon::{
    SiteAttachment, SpatialPathItem, SpoolAttachment, TendonKind, TendonLimits, TendonPlasticSpec,
    TendonSpec, TendonSpringLaw, WrapGeomAttachment,
};
use fs_mbd::articulated::sleep::{
    validate_sleep_cycles, wake_island_cycle, weighted_velocity_below_tol,
};
use fs_mbd::articulated::tendon::{
    CompiledTendon, TendonError, TendonEvalResult, TendonWorkspace,
    accumulate_armature_coriolis_bias, accumulate_armature_mass_dense, evaluate_tendon_into,
    update_plastic_yield,
};
use fs_mbd::articulated::tree_sparse::{TreeSparseFactor, TreeSparseMatrix, crba_into_masked};
use fs_mbd::articulated::workspace::{
    ArticulatedWorkspace, KinematicsRef, forward_kinematics_into, inverse_dynamics_into,
};
use fs_mbd::articulated::{
    ArticulatedError, ArticulatedModel, BaseState, JointKind, JointLimitPolicy, Kinematics,
    SpatialInertia, differentiate_pos_into, integrate_pos_into,
};
pub use fs_mbd::sensors::{
    CameraRangefinderSample, RayDataFieldMask as SensorRayDataFieldMask, SensorPlugin,
    SiteMeshRef, SiteRaySample, UserSensorCallback,
};
use fs_mbd::sensors::{
    CameraSpec, CollisionTarget, GeomShape, GeomSpec, PairDistanceSample, RangefinderSample,
    RoboticsSensorKind, SensorBinding, SensorContact, SensorError, SensorEvalCache, SensorInputs,
    SensorScene, SensorStage, SiteShape, SiteSpec, SpatialTendonWrench, evaluate_sensor,
    evaluate_stage,
};
use crate::descriptor::RuntimeRefusal;
pub use crate::parity::{
    DEFAULT_CONTACT_DIST_TOLERANCE_M, ExtraRoundingBounds, ForwardParityReport, ForwardSnapshot,
    ForwardTolerances, ParityContact, ParityRng, ParityStage, RolloutParityVerdict,
    classify_rollout_parity, compare_forward_stages, contact_mismatches, has_grazing_contact,
    mass_matrix_scale, mass_rounding_atol, round_slice_f32,
};
use crate::robotics_sensors::RoboticsSensorBank;
pub use crate::tactile::{
    FovealWarp, RigidPose as TactileRigidPose, RigidTwist as TactileRigidTwist, SlipReduction,
    TactileChannelMode, TactileError, TactileEvalConfig, TactileEvalReceipt, TactileScratch,
    TactileTargetGeom, TactileTargetShape, TactileTaxelDescriptor, TactileTaxelSensor,
    TouchGridContact, TouchGridDeposition, TouchGridDescriptor, TouchGridReceipt, TouchGridSensor,
    TouchGridTarget, TouchGridWrenchFrame,
};
use fs_query::gjk_epa::{CcdWarmStart, ConvexGeom};
use fs_query::hull::ConvexHull;
use fs_query::primitives::{ColliderPose, ColliderShape, ContactPoint, ContactQuery};
pub use fs_query::ray_batch::{
    MultiRayOptions, MultiRayOutput, MultiRayWorkspace, RayBatchError, RayDataFieldMask,
    RayOpticalPolicy, SdfRayConfig,
};
use fs_query::ray_batch::{
    RayGeom, RayGeomShape, multi_ray as query_multi_ray,
    multi_ray_per_origin as query_multi_ray_per_origin,
};
pub use fs_query::sdf::ParametricSdf;
use fs_query::sdf::SdfGeometry;
use fs_query::sdf::octree_sdf::{OctreeSdf, TriangleBvh};

/// Starting dense dual constraint-row capacity (`ensure_constraint_capacity` doubles on demand).
pub const DEFAULT_INITIAL_CONSTRAINT_ROWS: usize = 256;

/// WASM-safe `64 MiB` byte limit for the two dense `nc × nc` dual scratch matrices
/// (`2 × 2048² × 8 B`).
pub const DEFAULT_WASM_DUAL_BYTE_BUDGET: usize =
    2 * DEFAULT_MAX_CONSTRAINT_ROWS * DEFAULT_MAX_CONSTRAINT_ROWS * core::mem::size_of::<f64>();

/// Owned collider geometry attached to a world fixture or articulated link.
#[derive(Clone, Debug)]
pub enum WorldShape {
    /// Analytic primitive (`Plane`, `Sphere`, `Capsule`, `Ellipsoid`, `Cylinder`, `Box`).
    Primitive(ColliderShape),
    /// Shared validated 3D convex hull.
    Hull(Arc<ConvexHull>),
    /// Shared heightfield terrain grid.
    HeightField(Arc<HeightFieldChart>),
    /// Analytic primitive SDF chart.
    PrimitiveSdf(ColliderShape),
    /// Parametric assembly SDF chart (`Torus`, `Bowl`, `Bolt`, `Nut`, `InvoluteGear`).
    ParametricSdf(ParametricSdf),
    /// Shared crack-free `C^0` octree signed distance field.
    OctreeSdf(Arc<OctreeSdf>),
    /// Shared indexed triangle-mesh BVH (collidable against SDF geometries).
    TriangleMesh(Arc<TriangleBvh>),
}

impl WorldShape {
    pub(crate) fn as_geom_collider(&self) -> GeomCollider<'_> {
        match self {
            Self::Primitive(s) => GeomCollider::Primitive(*s),
            Self::Hull(h) => GeomCollider::Hull(h.as_ref()),
            Self::HeightField(hf) => GeomCollider::HeightField(hf.as_ref()),
            Self::PrimitiveSdf(s) => GeomCollider::Sdf(SdfGeometry::Primitive(*s)),
            Self::ParametricSdf(p) => GeomCollider::Sdf(SdfGeometry::Parametric(*p)),
            Self::OctreeSdf(oct) => GeomCollider::Sdf(SdfGeometry::Octree(oct.as_ref())),
            Self::TriangleMesh(mesh) => GeomCollider::TriangleMesh(mesh.as_ref()),
        }
    }

    fn as_convex_geom(&self) -> Option<ConvexGeom<'_>> {
        match self {
            Self::Primitive(s) | Self::PrimitiveSdf(s) => Some(match *s {
                ColliderShape::Plane => ConvexGeom::Plane,
                ColliderShape::Sphere { radius } => ConvexGeom::Sphere { radius },
                ColliderShape::Capsule {
                    radius,
                    half_length,
                } => ConvexGeom::Capsule {
                    radius,
                    half_length,
                },
                ColliderShape::Ellipsoid { radii } => ConvexGeom::Ellipsoid { radii },
                ColliderShape::Cylinder {
                    radius,
                    half_length,
                } => ConvexGeom::Cylinder {
                    radius,
                    half_length,
                },
                ColliderShape::Box { half_extents } => ConvexGeom::Box { half_extents },
            }),
            Self::Hull(h) => Some(ConvexGeom::Hull(h.as_ref())),
            Self::HeightField(_)
            | Self::ParametricSdf(_)
            | Self::OctreeSdf(_)
            | Self::TriangleMesh(_) => None,
        }
    }

    fn as_sap_shape(&self) -> SapGeomShape {
        match self {
            Self::Primitive(s) | Self::PrimitiveSdf(s) => SapGeomShape::from(*s),
            Self::Hull(h) => {
                let mut lo = [f64::INFINITY; 3];
                let mut hi = [f64::NEG_INFINITY; 3];
                let mut r2 = 0.0_f64;
                for &v in h.vertices() {
                    r2 = r2.max(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                    for k in 0..3 {
                        lo[k] = lo[k].min(v[k]);
                        hi[k] = hi[k].max(v[k]);
                    }
                }
                SapGeomShape::Bounded {
                    local_center: [
                        0.5 * (lo[0] + hi[0]),
                        0.5 * (lo[1] + hi[1]),
                        0.5 * (lo[2] + hi[2]),
                    ],
                    local_half_extents: [
                        0.5 * (hi[0] - lo[0]),
                        0.5 * (hi[1] - lo[1]),
                        0.5 * (hi[2] - lo[2]),
                    ],
                    bounding_radius: det::sqrt(r2),
                }
            }
            Self::HeightField(hf) => {
                let ext = hf.extent();
                let z_lo = -ext.base_thickness_m;
                let z_hi = hf.max_elevation_m().max(z_lo);
                let hx = ext.size_x_m;
                let hy = ext.size_y_m;
                let hz = 0.5 * (z_hi - z_lo);
                let cz = 0.5 * (z_hi + z_lo);
                let mz = z_hi.abs().max(z_lo.abs());
                SapGeomShape::Bounded {
                    local_center: [0.0, 0.0, cz],
                    local_half_extents: [hx, hy, hz],
                    bounding_radius: det::sqrt(hx * hx + hy * hy + mz * mz),
                }
            }
            Self::ParametricSdf(p) => {
                let (lo, hi) = p.local_aabb();
                let mx = lo[0].abs().max(hi[0].abs());
                let my = lo[1].abs().max(hi[1].abs());
                let mz = lo[2].abs().max(hi[2].abs());
                SapGeomShape::Bounded {
                    local_center: [
                        0.5 * (lo[0] + hi[0]),
                        0.5 * (lo[1] + hi[1]),
                        0.5 * (lo[2] + hi[2]),
                    ],
                    local_half_extents: [
                        0.5 * (hi[0] - lo[0]),
                        0.5 * (hi[1] - lo[1]),
                        0.5 * (hi[2] - lo[2]),
                    ],
                    bounding_radius: det::sqrt(mx * mx + my * my + mz * mz),
                }
            }
            Self::OctreeSdf(oct) => {
                let c = oct.root_center();
                let h = oct.root_half_extents();
                let (lo, hi) = oct.root_aabb();
                let mx = lo[0].abs().max(hi[0].abs());
                let my = lo[1].abs().max(hi[1].abs());
                let mz = lo[2].abs().max(hi[2].abs());
                SapGeomShape::Bounded {
                    local_center: c,
                    local_half_extents: h,
                    bounding_radius: det::sqrt(mx * mx + my * my + mz * mz),
                }
            }
            Self::TriangleMesh(mesh) => {
                let (lo, hi) = mesh.root_aabb();
                let mx = lo[0].abs().max(hi[0].abs());
                let my = lo[1].abs().max(hi[1].abs());
                let mz = lo[2].abs().max(hi[2].abs());
                SapGeomShape::Bounded {
                    local_center: [
                        0.5 * (lo[0] + hi[0]),
                        0.5 * (lo[1] + hi[1]),
                        0.5 * (lo[2] + hi[2]),
                    ],
                    local_half_extents: [
                        0.5 * (hi[0] - lo[0]),
                        0.5 * (hi[1] - lo[1]),
                        0.5 * (hi[2] - lo[2]),
                    ],
                    bounding_radius: det::sqrt(mx * mx + my * my + mz * mz),
                }
            }
        }
    }

    pub(crate) fn is_unbounded(&self) -> bool {
        matches!(
            self,
            Self::Primitive(ColliderShape::Plane)
                | Self::PrimitiveSdf(ColliderShape::Plane)
                | Self::HeightField(_)
        )
    }

    pub(crate) fn bounding_radius(&self) -> f64 {
        match self {
            Self::Primitive(s) | Self::PrimitiveSdf(s) => s.bounding_radius().unwrap_or(0.0),
            Self::Hull(h) => {
                let mut r2 = 0.0_f64;
                for &v in h.vertices() {
                    r2 = r2.max(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                }
                det::sqrt(r2)
            }
            Self::HeightField(_) => 0.0,
            Self::ParametricSdf(p) => {
                let (lo, hi) = p.local_aabb();
                let mx = lo[0].abs().max(hi[0].abs());
                let my = lo[1].abs().max(hi[1].abs());
                let mz = lo[2].abs().max(hi[2].abs());
                det::sqrt(mx * mx + my * my + mz * mz)
            }
            Self::OctreeSdf(oct) => {
                let (lo, hi) = oct.root_aabb();
                let mx = lo[0].abs().max(hi[0].abs());
                let my = lo[1].abs().max(hi[1].abs());
                let mz = lo[2].abs().max(hi[2].abs());
                det::sqrt(mx * mx + my * my + mz * mz)
            }
            Self::TriangleMesh(mesh) => {
                let (lo, hi) = mesh.root_aabb();
                let mx = lo[0].abs().max(hi[0].abs());
                let my = lo[1].abs().max(hi[1].abs());
                let mz = lo[2].abs().max(hi[2].abs());
                det::sqrt(mx * mx + my * my + mz * mz)
            }
        }
    }
}

/// One collision geometry attached either to the static world (`link: None, mocap_body: None`),
/// to a kinematic mocap body (`link: None, mocap_body: Some(mid)`), or to an articulated link
/// (`link: Some(idx), mocap_body: None`).
#[derive(Clone, Debug)]
pub struct WorldGeom {
    /// Owning link index (`None` = fixed world fixture or kinematic mocap body).
    pub link: Option<usize>,
    /// Owning kinematic mocap body index (`Some(mid)` requires `link == None`).
    pub mocap_body: Option<usize>,
    /// Pose relative to owning link frame (or owning mocap body / world when `link == None`).
    pub local_pose: Se3,
    /// Shape geometry.
    pub shape: WorldShape,
    /// Collision type bitmask (default `1`).
    pub contype: u32,
    /// Collision affinity bitmask (default `1`).
    pub conaffinity: u32,
    /// Coulomb sliding friction coefficient `mu >= 0` (used when `material` is `None`).
    pub friction_mu: f64,
    /// Contact dimensionality (`1`, `3`, `4`, or `6`, default `3`; used when `material` is `None`).
    pub condim: ContactDim,
    /// Per-geom additive margin `[m]` (used when `material` is `None`).
    pub margin_m: f64,
    /// Optional full MuJoCo-class contact surface material (`priority`, `solmix`,
    /// 5-tuple friction, `solref`, `solimp`, `margin_m`, `gap_m`).
    pub material: Option<ContactMaterial>,
    /// Optional static fixture group identifier for per-fixture manifold culling.
    ///
    /// When a static geom (`link == None`) has `fixture_group: Some(id)`, its
    /// contacts against a given dynamic link are culled together with other
    /// static geoms sharing `id`. When `None`, each static geom is culled
    /// independently so a floor, wall, and counter never crowd each other out.
    pub fixture_group: Option<u32>,
    /// Local-frame 6D tangential/spin surface velocity (`linear_local [m/s]`,
    /// `angular_local [rad/s]`) for conveyor belts, powered rollers, and
    /// spinning turntables (MuJoCo `geom_surfacevel[6]`).
    pub surface_vel: GeomSurfaceVelocity,
    /// Runtime enable toggle (`true` by default). Setting `false` via
    /// [`RoboticsWorld::set_geom_enabled`] removes the geom from collision
    /// detection, raycasting, and distance queries without shifting registered
    /// geom IDs.
    pub enabled: bool,
}

impl WorldGeom {
    /// Construct a standard `condim = 3` collider with `contype = conaffinity = 1`.
    #[must_use]
    pub fn new(link: Option<usize>, local_pose: Se3, shape: WorldShape, friction_mu: f64) -> Self {
        Self {
            link,
            mocap_body: None,
            local_pose,
            shape,
            contype: 1,
            conaffinity: 1,
            friction_mu,
            condim: ContactDim::Slide3,
            margin_m: 0.0,
            material: None,
            fixture_group: None,
            surface_vel: GeomSurfaceVelocity::ZERO,
            enabled: true,
        }
    }

    /// Attach this geom to kinematic mocap body `mocap_id` (`link` is cleared to `None`,
    /// and `local_pose` is interpreted in the mocap body's local frame).
    #[must_use]
    pub const fn with_mocap_body(mut self, mocap_id: usize) -> Self {
        self.link = None;
        self.mocap_body = Some(mocap_id);
        self
    }

    /// Assign a 6D local surface velocity (`linear_local`, `angular_local`) for
    /// conveyor belts, powered rollers, or spinning turntables.
    #[must_use]
    pub const fn with_surface_velocity(mut self, surface_vel: GeomSurfaceVelocity) -> Self {
        self.surface_vel = surface_vel;
        self
    }

    /// Assign a static fixture group ID so multi-box fixtures cull together.
    #[must_use]
    pub const fn with_fixture_group(mut self, group_id: u32) -> Self {
        self.fixture_group = Some(group_id);
        self
    }

    /// Attach a full [`ContactMaterial`] overriding `friction_mu`, `condim`, and `margin_m`.
    #[must_use]
    pub fn with_material(mut self, material: ContactMaterial) -> Self {
        self.friction_mu = material.friction[0];
        self.condim = material.condim;
        self.margin_m = material.margin_m;
        self.material = Some(material);
        self
    }

    /// Set `(contype, conaffinity)` collision bitmasks.
    #[must_use]
    pub const fn with_bitmask(mut self, contype: u32, conaffinity: u32) -> Self {
        self.contype = contype;
        self.conaffinity = conaffinity;
        self
    }

    /// Set contact dimensionality (`1`, `3`, `4`, or `6`).
    #[must_use]
    pub fn with_condim(mut self, condim: ContactDim) -> Self {
        self.condim = condim;
        if let Some(ref mut m) = self.material {
            m.condim = condim;
        }
        self
    }

    /// Set explicit 5-tuple friction `[slide1, slide2, spin, roll1, roll2]`.
    #[must_use]
    pub fn with_friction_tuple(mut self, friction: [f64; 5]) -> Self {
        let mut mat = self
            .material
            .unwrap_or_else(|| ContactMaterial::from_sliding_mu(self.friction_mu).with_condim(self.condim).with_margin_m(self.margin_m));
        mat.friction = friction;
        self.friction_mu = friction[0];
        self.material = Some(mat);
        self
    }

    /// Set material combination priority (strictly higher priority dominates pair properties).
    #[must_use]
    pub fn with_priority(mut self, priority: i32) -> Self {
        let mut mat = self
            .material
            .unwrap_or_else(|| ContactMaterial::from_sliding_mu(self.friction_mu).with_condim(self.condim).with_margin_m(self.margin_m));
        mat.priority = priority;
        self.material = Some(mat);
        self
    }

    /// Set `solmix` blending weight for equal-priority pairs.
    #[must_use]
    pub fn with_solmix(mut self, solmix: f64) -> Self {
        let mut mat = self
            .material
            .unwrap_or_else(|| ContactMaterial::from_sliding_mu(self.friction_mu).with_condim(self.condim).with_margin_m(self.margin_m));
        mat.solmix = solmix;
        self.material = Some(mat);
        self
    }

    /// Set per-geom detection margin `[m]`.
    #[must_use]
    pub fn with_margin_m(mut self, margin_m: f64) -> Self {
        self.margin_m = margin_m;
        if let Some(ref mut m) = self.material {
            m.margin_m = margin_m;
        }
        self
    }

    /// Set non-forcing proximity buffer `gap_m` `[m]` (`includemargin = margin_m - gap_m`).
    #[must_use]
    pub fn with_gap_m(mut self, gap_m: f64) -> Self {
        let mut mat = self
            .material
            .unwrap_or_else(|| ContactMaterial::from_sliding_mu(self.friction_mu).with_condim(self.condim).with_margin_m(self.margin_m));
        mat.gap_m = gap_m;
        self.material = Some(mat);
        self
    }

    /// Set nonnegative translated-cone normal adhesion capacity `adhesion_n` `[N]`.
    #[must_use]
    pub fn with_adhesion_n(mut self, adhesion_n: f64) -> Self {
        let mut mat = self
            .material
            .unwrap_or_else(|| ContactMaterial::from_sliding_mu(self.friction_mu).with_condim(self.condim).with_margin_m(self.margin_m));
        mat.adhesion_n = adhesion_n;
        self.material = Some(mat);
        self
    }

    /// Set per-geom `solref` spring-damper reference parameters.
    #[must_use]
    pub fn with_solref(mut self, solref: SolverRef) -> Self {
        let mut mat = self
            .material
            .unwrap_or_else(|| ContactMaterial::from_sliding_mu(self.friction_mu).with_condim(self.condim).with_margin_m(self.margin_m));
        mat.solref = solref;
        self.material = Some(mat);
        self
    }

    /// Set per-geom `solimp` depth-dependent impedance parameters.
    #[must_use]
    pub fn with_solimp(mut self, solimp: SolverImp) -> Self {
        let mut mat = self
            .material
            .unwrap_or_else(|| ContactMaterial::from_sliding_mu(self.friction_mu).with_condim(self.condim).with_margin_m(self.margin_m));
        mat.solimp = solimp;
        self.material = Some(mat);
        self
    }

    fn effective_material(&self, cfg: &RoboticsWorldConfig) -> ContactMaterial {
        if let Some(m) = self.material {
            m
        } else {
            ContactMaterial::from_sliding_mu(self.friction_mu)
                .with_condim(self.condim)
                .with_margin_m(self.margin_m)
                .with_solref(cfg.effective_default_solref())
                .with_solimp(cfg.effective_default_solimp())
        }
    }
}

/// Bilateral 6-DoF grasp weld pinning `link_a` and `link_b` at their captured
/// relative pose `a_from_b`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GraspWeld {
    /// Unique handle returned by [`RoboticsWorld::add_grasp`].
    pub id: u64,
    /// First link (e.g. robot end effector).
    pub link_a: usize,
    /// Second link (e.g. grasped prop).
    pub link_b: usize,
    /// Local anchor point in `link_a`.
    pub local_point_a: Vec3,
    /// Local anchor point in `link_b`.
    pub local_point_b: Vec3,
    /// Target relative rotation `R_a^T R_b`.
    pub rel_rot_a_from_b: So3,
    /// Compliance regularization `R > 0`.
    pub compliance: f64,
}

/// External peer-supplied contact point injected during [`RoboticsWorld::finish_substep`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExternalContact {
    /// First link (`None` = static world/environment).
    pub link_a: Option<usize>,
    /// Second link (`None` = static world/environment).
    pub link_b: Option<usize>,
    /// World contact position `[m]`.
    pub position: [f64; 3],
    /// Unit normal pointing from `link_a` toward `link_b`.
    pub normal: [f64; 3],
    /// First unit tangent.
    pub tangent1: [f64; 3],
    /// Second unit tangent (`normal x tangent1`).
    pub tangent2: [f64; 3],
    /// Signed surface distance `[m]` (`< 0` penetration).
    pub distance: f64,
    /// Sliding friction coefficient `mu >= 0`.
    pub friction_mu: f64,
    /// Contact dimensionality (`1`, `3`, `4`, or `6`).
    pub condim: ContactDim,
}

/// Solver lane executing constrained stepping inside the discrete effective metric.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RoboticsSolverLane {
    /// Single-pass coupled elliptic/pyramidal Coulomb cones via `fs_contact::primal_proximal`
    /// (`Estimate` authority, optional `primalnoslip`).
    PrimalCoupledCones {
        /// Cone encoding (`Elliptic` default).
        encoding: ConeEncoding,
        /// Primal solver tolerances, iteration limits, and `primalnoslip` toggle.
        solver: PrimalSolverConfig,
    },
    /// Single-pass Nesterov-accelerated shuffled coupled elliptic/pyramidal dual PGS
    /// via `step_discrete_metric_dual_pgs_into` (`Estimate` authority, MuJoCo `mj_solPGS`
    /// non-associated Coulomb friction with zero sliding normal dilation).
    DualCoupledCones {
        /// Cone encoding (`Elliptic` or `Pyramidal`).
        encoding: ConeEncoding,
        /// Dual PGS iterations, tolerance, Nesterov momentum, and deterministic shuffle seed.
        solver: PgsNesterovConfig,
    },
    /// Warmstarted scalar box-constrained dual solve via `step_discrete_metric_into`
    /// (unilateral normal contacts and scalar joint limits; bilateral grasp welds and
    /// adhesive contacts require [`Self::PrimalCoupledCones`] or [`Self::DualCoupledCones`]).
    DualScalarBox,
}

impl Default for RoboticsSolverLane {
    fn default() -> Self {
        Self::PrimalCoupledCones {
            encoding: ConeEncoding::Elliptic,
            solver: PrimalSolverConfig::default(),
        }
    }
}

/// Strategy for computing the diagonal inverse inertia `diagApprox` used by
/// MuJoCo mass-scaled impedance (`use_mass_scaled_impedance = true`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ImpedanceDiagMode {
    /// Factor `M_eff = M(q) + h D + h^2 K` once per step via `TreeSparseFactor`
    /// and evaluate exact `J M_eff^{-1} J^T` per constraint row (default).
    #[default]
    ExactTreeFactor,
    /// Use precomputed reference `InvWeight0` (`body_invweight0` `O(1)` lookup
    /// for contacts and `dof_invweight0` dot product for joint/tendon/equality
    /// rows), skipping per-step CRBA and tree factorization for impedance
    /// (MuJoCo's classic `diagApprox` fast path).
    InvWeight0Approx,
}

/// Optional per-constraint MuJoCo impedance overrides (`solref` + `solimp`) for
/// joint limits, joint dry frictionloss, tendon limits, tendon frictionloss, or
/// equality constraints. Any `None` field inherits [`RoboticsWorldConfig`]'s default.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ConstraintImpedance {
    /// Optional `solref` override (timeconst/dampratio or direct stiffness/damping).
    pub solref: Option<SolverRef>,
    /// Optional 5-parameter `solimp` override.
    pub solimp: Option<SolverImp>,
}

impl ConstraintImpedance {
    /// Validate that any specified `solref`/`solimp` overrides are finite and admissible.
    pub fn validate(&self) -> Result<(), RoboticsWorldError> {
        if let Some(sr) = self.solref
            && sr.validate().is_err()
        {
            return Err(RoboticsWorldError::Invalid(
                "invalid per-constraint solref override",
            ));
        }
        if let Some(si) = self.solimp
            && si.validate().is_err()
        {
            return Err(RoboticsWorldError::Invalid(
                "invalid per-constraint solimp override",
            ));
        }
        Ok(())
    }

    fn resolve(self, default_solref: SolverRef, default_solimp: SolverImp) -> (SolverRef, SolverImp) {
        (
            self.solref.unwrap_or(default_solref),
            self.solimp.unwrap_or(default_solimp),
        )
    }
}

/// World-frame 6D spatial Jacobian (`3×nv` linear `jac_lin` + `3×nv` angular `jac_ang`,
/// stored per DoF column `0..nv`) for a point rigidly attached to an articulated link
/// (MuJoCo `mj_jac` / `mj_jacBody` / `mj_jacSite` / `mj_jacGeom` / `mj_jacDot`).
#[derive(Clone, Debug, PartialEq)]
pub struct SpatialJacobian {
    /// Linear velocity (or `dJ_p/dt`) columns `J_p[:, d]` (`[m/s per qvel_d]`, length `nv`).
    pub jac_lin: Vec<[f64; 3]>,
    /// Angular velocity (or `dJ_r/dt`) columns `J_r[:, d]` (`[rad/s per qvel_d]`, length `nv`).
    pub jac_ang: Vec<[f64; 3]>,
}

impl SpatialJacobian {
    /// Construct an all-zero spatial Jacobian of dimension `nv` (e.g. for static world or mocap mounts).
    #[must_use]
    pub fn zeros(nv: usize) -> Self {
        Self {
            jac_lin: vec![[0.0; 3]; nv],
            jac_ang: vec![[0.0; 3]; nv],
        }
    }

    /// Number of generalized velocity columns (`nv`).
    #[must_use]
    pub fn dof_count(&self) -> usize {
        self.jac_lin.len()
    }

    /// Multiply `(J_lin * qvel, J_ang * qvel)` in world coordinates.
    pub fn multiply_qvel(&self, qvel: &[f64]) -> Result<([f64; 3], [f64; 3]), RoboticsWorldError> {
        if qvel.len() != self.jac_lin.len() || self.jac_ang.len() != self.jac_lin.len() {
            return Err(RoboticsWorldError::Invalid(
                "SpatialJacobian::multiply_qvel length mismatch",
            ));
        }
        let mut v_lin = [0.0_f64; 3];
        let mut v_ang = [0.0_f64; 3];
        for (d, &qd) in qvel.iter().enumerate() {
            let jl = self.jac_lin[d];
            let ja = self.jac_ang[d];
            v_lin[0] += jl[0] * qd;
            v_lin[1] += jl[1] * qd;
            v_lin[2] += jl[2] * qd;
            v_ang[0] += ja[0] * qd;
            v_ang[1] += ja[1] * qd;
            v_ang[2] += ja[2] * qd;
        }
        Ok((v_lin, v_ang))
    }

    /// Map a world-frame Cartesian wrench `(force_world [N], torque_world [N·m])` to
    /// generalized joint torques `Jᵀ [f; τ]` (`len == nv`).
    #[must_use]
    pub fn transpose_multiply_wrench(
        &self,
        force_world: [f64; 3],
        torque_world: [f64; 3],
    ) -> Vec<f64> {
        let nv = self.jac_lin.len().min(self.jac_ang.len());
        let mut qfrc = Vec::with_capacity(nv);
        for d in 0..nv {
            let jl = self.jac_lin[d];
            let ja = self.jac_ang[d];
            let f_dot = jl[0] * force_world[0] + jl[1] * force_world[1] + jl[2] * force_world[2];
            let t_dot = ja[0] * torque_world[0] + ja[1] * torque_world[1] + ja[2] * torque_world[2];
            qfrc.push(f_dot + t_dot);
        }
        qfrc
    }
}

/// World-frame subtree center-of-mass kinematics and centroidal angular momentum
/// about each link's subtree CoM (MuJoCo `subtree_mass`, `subtree_com`,
/// `subtree_linvel`, `subtree_angmom`, length `link_count()`).
#[derive(Clone, Debug, PartialEq)]
pub struct SubtreeKinematics {
    /// Total mass `[kg]` of the subtree rooted at each link.
    pub mass_kg: Vec<f64>,
    /// World-frame center of mass `[m]` of each link's subtree.
    pub com_world: Vec<[f64; 3]>,
    /// World-frame linear velocity `[m/s]` of each link's subtree CoM.
    pub linvel_world: Vec<[f64; 3]>,
    /// World-frame centroidal angular momentum `[kg·m²/s]` of each link's subtree
    /// expressed about its own `com_world[link]`.
    pub angmom_world: Vec<[f64; 3]>,
}

/// Physical impedance, speculative margin, budget, and sleep settings for [`RoboticsWorld`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoboticsWorldConfig {
    /// World gravity acceleration `[m/s²]` (default `[0, 0, -9.81]`).
    pub gravity_world: [f64; 3],
    /// Integrator lane (`DiscreteMetric` default).
    pub integrator: ArticulatedIntegrator,
    /// Constraint solver lane (`PrimalCoupledCones` default).
    pub solver_lane: RoboticsSolverLane,
    /// Contact impedance `d in (0, 1)` (default `0.90`).
    pub contact_impedance: f64,
    /// Contact time constant `[s]` (default `0.020`, 20 ms).
    pub contact_timeconst_s: f64,
    /// Fallback normal compliance regularization `R_n > 0` when mass-scaled
    /// impedance is disabled or a constraint row has zero effective inertia (default `1e-4`).
    pub normal_compliance: f64,
    /// Normal-to-tangential impedance ratio `impratio > 0` (default `1.0`).
    pub impratio: f64,
    /// Joint-limit unilateral compliance `R_lim > 0` (default `4e-3`).
    pub limit_compliance: f64,
    /// Joint-limit engagement margin `[rad or m]` (default `0.02`).
    pub limit_engage_margin: f64,
    /// Bilateral grasp-weld compliance `R_weld > 0` (default `1e-3`).
    pub grasp_compliance: f64,
    /// Minimum speculative contact detection margin `[m]` (default `0.002`).
    pub margin_min_m: f64,
    /// Maximum speculative contact detection margin `[m]` (default `0.25`).
    pub margin_max_m: f64,
    /// Enable MuJoCo `refsafe` anti-stiffness time-constant clamp (`tc >= 2 * dt`)
    /// and unilateral anti-rebound clamping.
    pub refsafe_enabled: bool,
    /// KKT tolerance (`DualScalarBox` lane).
    pub constraint_tolerance: f64,
    /// Maximum dense dual constraint rows (default `2048` = `64 MiB`).
    pub max_constraint_rows: usize,
    /// Narrowphase dispatcher config.
    pub dispatch: DispatchConfig,
    /// Enable automatic per-tree velocity-threshold sleeping.
    pub enable_sleep: bool,
    /// Generalized speed norm threshold below which a tree counts as dormant.
    pub sleep_vel_tol: f64,
    /// Consecutive dormant substeps required before a tree sleeps.
    pub sleep_steps_required: u32,
    /// Compute per-contact mass-scaled compliance `R = ((1 - d) / d) * (J M_eff^{-1} J^T)`
    /// via MuJoCo `mj_makeImpedance` (default `true`). Ensures consistent contact
    /// stiffness and equilibrium sag across huge mass ratios (e.g. `0.1 kg` props on `200 kg` robots).
    pub use_mass_scaled_impedance: bool,
    /// Diagonal inverse-inertia strategy when `use_mass_scaled_impedance` is `true`
    /// (`ExactTreeFactor` default, or fast `O(1)` `InvWeight0Approx`).
    pub impedance_diag_mode: ImpedanceDiagMode,
    /// Optional explicit default `solref` overriding `contact_timeconst_s` (default `None`).
    pub default_solref: Option<SolverRef>,
    /// Optional explicit default 5-parameter `solimp` overriding `contact_impedance` (default `None`).
    pub default_solimp: Option<SolverImp>,
    /// Equal-priority friction combination rule (`Max` default, `Min`, or `Geometric`).
    pub friction_mix: FrictionMix,
    /// Equal-priority compliance (`solref`/`solimp`) combination rule (`WeightedAverage`
    /// default for legacy MuJoCo 3.x compatibility, or `Series` for MuJoCo 4.1.0+ `mjSOLMIX_SERIES`).
    pub contact_sol_mix: SolMixRule,
    /// Margin/gap/adhesion combination convention (`LegacyMuJoCo3` default, or
    /// `AdditiveMuJoCo4` for MuJoCo 4.1.0+ additive `margin`/`gap`/`adhesion`).
    pub contact_mix_convention: ContactMixConvention,
    /// Optional global contact margin override `[m]` (`<option o_margin="..."><flag override="enable"/></option>`).
    /// Preserves per-geom and per-pair `gap_m` even when set to `Some(0.0)` (MuJoCo `30ab43a`).
    pub contact_margin_override_m: Option<f64>,
    /// Per-body-pair contact manifold cap after deduplication (`0` = unlimited, default `8`).
    pub max_contacts_per_pair: usize,
    /// Near-coincident contact deduplication tolerance `[m]` (default `1e-4`).
    pub manifold_dedup_tol_m: f64,
    /// Enable opt-in `Estimate`-authority rotating-link speculative CCD fallback
    /// (`fs_contact::speculative`) on fast convex pairs missed by discrete narrowphase (default `true`).
    pub enable_speculative_ccd: bool,
    /// Retain per-geom-pair GJK/EPA [`CcdWarmStart`] support witnesses across committed steps
    /// for temporal narrowphase coherence (default `true`; checkpointed for 0-ULP replay).
    pub enable_narrowphase_warmstart: bool,
    /// Maintain a retry-pure [`ContactManifoldCache`] across committed steps for minimal-rotation
    /// parallel transport of tangential friction impulses, dual PGS contact-force warmstarting,
    /// and persistent contact age tracking (`ContactOutcome::persistence_age_steps`,
    /// default `true`; checkpointed for 0-ULP replay).
    pub enable_manifold_warmstart: bool,
    /// Configuration for the persistent [`ContactManifoldCache`] (proximity handoff tolerance,
    /// migration thresholds, and entry ceiling).
    pub manifold_cache_config: ManifoldCacheConfig,
    /// World uniform magnetic flux density `B_world` `[T]` fed to `Magnetometer`
    /// sensors (default `[0.0, 0.0, 0.0]`).
    pub magnetic_world: [f64; 3],
    /// Wire dry joint bearing `frictionloss` rows from `ArticulatedModel` into both
    /// solver lanes (default `true`).
    pub enable_joint_frictionloss: bool,
    /// Warmstart `PrimalCoupledCones` from the previous committed substep's `qacc_last`
    /// gated by MuJoCo's exact primal cost-comparison guard (default `true`).
    pub enable_primal_warmstart: bool,
    /// Decompose multi-tree coupled-cone solves (`PrimalCoupledCones` and `DualCoupledCones`)
    /// into independent canonical-root DSU constraint islands (`fs_mbd::articulated::islands`
    /// + `parallel_islands`), solving unconstrained awake trees directly (default `true`).
    pub enable_island_decomposition: bool,
    /// Worker thread count for parallel constraint-island dispatch (clamped to `1..=8`,
    /// `1` = inline sequential/WASM-safe default; 0-ULP bit-identical across `1..=8` threads).
    pub island_solver_threads: usize,
    /// Worker thread count for strict prefix-ordered parallel narrowphase collision detection
    /// (clamped to `1..=8`, `1` = inline zero-alloc sequential/WASM-safe default; 0-ULP
    /// bit-identical contacts, warmstarts, and trajectories across `1..=8` threads).
    pub narrowphase_threads: usize,
    /// Opt-in MuJoCo H3 `mj_effSkipQaccSmooth` pre-solve skip on eligible warmstarted
    /// constrained primal Newton/CG islands, strictly audited by `can_skip_qacc_smooth`
    /// (default `false`).
    pub enable_skip_qacc_smooth: bool,
    /// Ambient uniform aerodynamic/hydrodynamic fluid medium (`density`, `viscosity`, `wind`;
    /// defaults to [`FluidMedium::vacuum`] with zero runtime overhead).
    pub fluid_medium: FluidMedium,
    /// Enable MuJoCo equivalent inertia-box fluid fallback on awake links that have no
    /// registered [`EllipsoidFluidGeom`]s when `fluid_medium.is_active()` (default `true`).
    pub enable_fluid_inertia_box_fallback: bool,
    /// Fold diagonal dissipative fluid drag velocity derivatives (`-∂qfrc_fluid/∂qvel >= 0`
    /// from `FluidJacobianMode::DragOnlyDissipative`) implicitly into `M + h D` under
    /// `DiscreteMetric` and `ImplicitFast` (default `true`), preventing explicit fluid
    /// instability on lightweight or high-viscosity bodies while preserving exact `fwdinv`.
    pub enable_implicit_fluid_damping: bool,
    /// Enable unilateral joint and tendon limit constraints (default `true`; maps to
    /// MuJoCo `<flag limit="enable|disable"/>`).
    pub enable_limits: bool,
    /// Enable registered [`EqualitySet`] bilateral constraints (default `true`; maps to
    /// MuJoCo `<flag equality="enable|disable"/>`).
    pub enable_equalities: bool,
    /// Enable passive joint/tendon spring forces and plastic return mapping (default `true`;
    /// maps to MuJoCo `<flag spring="enable|disable"/>` and `<flag passive="disable"/>`).
    pub enable_passive_springs: bool,
    /// Enable passive joint/tendon viscous damping forces (default `true`; maps to MuJoCo
    /// `<flag damper="enable|disable"/>` and `<flag passive="disable"/>`).
    pub enable_passive_dampers: bool,
    /// Fold passive joint damping implicitly into `M + h D` under `ImplicitFast` (`Euler`,
    /// default `true`; set `false` for MuJoCo `<flag eulerdamp="disable"/>` explicit damping).
    pub enable_euler_damp: bool,
    /// Enable passive fluid interaction and passive-routed gravity compensation (default
    /// `true`; maps to MuJoCo `<flag passive="enable|disable"/>`).
    pub enable_passive_fluid: bool,
    /// Enable actuator forces, implicit actuator stiffness/damping, and actuator-routed
    /// gravity compensation (default `true`; maps to MuJoCo `<flag actuation="enable|disable"/>`).
    pub enable_actuation: bool,
}

impl Default for RoboticsWorldConfig {
    fn default() -> Self {
        Self {
            gravity_world: [0.0, 0.0, -9.81],
            magnetic_world: [0.0, 0.0, 0.0],
            integrator: ArticulatedIntegrator::DiscreteMetric,
            solver_lane: RoboticsSolverLane::default(),
            contact_impedance: 0.90,
            contact_timeconst_s: 0.020,
            normal_compliance: 1.0e-4,
            impratio: 1.0,
            limit_compliance: 0.004,
            limit_engage_margin: 0.02,
            grasp_compliance: 1.0e-3,
            margin_min_m: 0.002,
            margin_max_m: 0.25,
            refsafe_enabled: true,
            constraint_tolerance: 1.0e-10,
            max_constraint_rows: DEFAULT_MAX_CONSTRAINT_ROWS,
            dispatch: DispatchConfig::default(),
            enable_sleep: false,
            sleep_vel_tol: 1.0e-3,
            sleep_steps_required: 20,
            use_mass_scaled_impedance: true,
            impedance_diag_mode: ImpedanceDiagMode::ExactTreeFactor,
            default_solref: None,
            default_solimp: None,
            friction_mix: FrictionMix::Max,
            contact_sol_mix: SolMixRule::WeightedAverage,
            contact_mix_convention: ContactMixConvention::LegacyMuJoCo3,
            contact_margin_override_m: None,
            max_contacts_per_pair: DEFAULT_MAX_CONTACTS_PER_PAIR,
            manifold_dedup_tol_m: DEFAULT_MANIFOLD_DEDUP_TOL_M,
            enable_speculative_ccd: true,
            enable_narrowphase_warmstart: true,
            enable_manifold_warmstart: true,
            manifold_cache_config: ManifoldCacheConfig::default(),
            enable_joint_frictionloss: true,
            enable_primal_warmstart: true,
            enable_island_decomposition: true,
            island_solver_threads: 1,
            narrowphase_threads: 1,
            enable_skip_qacc_smooth: false,
            fluid_medium: FluidMedium::vacuum(),
            enable_fluid_inertia_box_fallback: true,
            enable_implicit_fluid_damping: true,
            enable_limits: true,
            enable_equalities: true,
            enable_passive_springs: true,
            enable_passive_dampers: true,
            enable_euler_damp: true,
            enable_passive_fluid: true,
            enable_actuation: true,
        }
    }
}

impl RoboticsWorldConfig {
    /// Effective [`ContactMixPolicy`] derived from `friction_mix`, `contact_sol_mix`,
    /// `contact_mix_convention`, and `contact_margin_override_m`.
    #[must_use]
    pub const fn contact_mix_policy(&self) -> ContactMixPolicy {
        ContactMixPolicy {
            friction_mix: self.friction_mix,
            sol_mix: self.contact_sol_mix,
            convention: self.contact_mix_convention,
            margin_override_m: self.contact_margin_override_m,
        }
    }

    fn effective_default_solref(&self) -> SolverRef {
        self.default_solref.unwrap_or(SolverRef::Standard {
            timeconst_s: self.contact_timeconst_s,
            dampratio: 1.0,
        })
    }

    fn effective_default_solimp(&self) -> SolverImp {
        self.default_solimp.unwrap_or_else(|| {
            if (self.contact_impedance - 0.90).abs() <= 1.0e-12 {
                SolverImp::default()
            } else {
                SolverImp::constant(self.contact_impedance)
            }
        })
    }
}

/// Per-step control & impedance commands passed to [`RoboticsWorld::step`].
#[derive(Clone, Debug)]
pub struct WorldCommand {
    /// Feedforward generalized forces `[N or N·m]` (length `nv`).
    pub qfrc_applied: Vec<f64>,
    /// Actuator proportional gains `kp >= 0` rolled into `M + hD + h²K` (length `nv`).
    pub act_stiffness: Vec<f64>,
    /// Actuator target positions `q_des` or tangent displacement `q - q_des` (length `nv`).
    pub act_displacement: Vec<f64>,
    /// Actuator derivative gains `kd >= 0` rolled into `M + hD + h²K` (length `nv`).
    pub act_damping: Vec<f64>,
    /// Additional actuator generalized forces (length `nv`).
    pub qfrc_act_other: Vec<f64>,
}

impl WorldCommand {
    /// Allocate a zeroed command vector for `nv` velocity DoFs.
    #[must_use]
    pub fn zero(nv: usize) -> Self {
        Self {
            qfrc_applied: vec![0.0; nv],
            act_stiffness: vec![0.0; nv],
            act_displacement: vec![0.0; nv],
            act_damping: vec![0.0; nv],
            qfrc_act_other: vec![0.0; nv],
        }
    }
}

/// Stick / slip / separated physical regime of a solved contact.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ContactRegime {
    /// No active normal or adhesive reaction (`f_n + adhesion_n <= 1e-12 N`).
    Separated,
    /// Active contact resisting tangential shear inside the friction cone.
    Sticking,
    /// Active contact sliding on the friction cone boundary (or frictionless in motion).
    Slipping,
}

/// Complete physical readback of one solved contact (normal reaction, 5-tuple
/// friction forces, post-step normal/slip velocities, dissipation power, regime).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactOutcome {
    /// First link (`None` = static world fixture).
    pub link_a: Option<usize>,
    /// Second link (`None` = static world fixture).
    pub link_b: Option<usize>,
    /// First geom index (`None` for externally injected contacts).
    pub geom_a: Option<usize>,
    /// Second geom index (`None` for externally injected contacts).
    pub geom_b: Option<usize>,
    /// World contact position `[m]`.
    pub position: [f64; 3],
    /// Unit normal pointing from `link_a` toward `link_b`.
    pub normal: [f64; 3],
    /// First unit tangent.
    pub tangent1: [f64; 3],
    /// Second unit tangent (`normal x tangent1`).
    pub tangent2: [f64; 3],
    /// Raw geometric signed surface distance `[m]` (`< 0` penetration).
    pub distance_m: f64,
    /// Effective contact dimensionality (`1`, `3`, `4`, or `6`).
    pub condim: ContactDim,
    /// Effective 5-tuple friction `[slide1, slide2, spin, roll1, roll2]`.
    pub friction: [f64; 5],
    /// Solved normal reaction force `[N]` (`>= 0` for standard unilateral contacts;
    /// may be negative down to `-adhesion_n` under tensile pull-off on adhesive contacts).
    pub normal_force_n: f64,
    /// Solved tangential/spin/roll forces `[f_t1, f_t2, f_spin, f_roll1, f_roll2]`.
    pub friction_force: [f64; 5],
    /// Post-step normal relative velocity `(v_b - v_a) . n` `[m/s]`.
    pub normal_velocity_m_s: f64,
    /// Post-step tangential slip velocity `[v_t1, v_t2]` `[m/s]`.
    pub slip_velocity_m_s: [f64; 2],
    /// Post-step tangential slip speed `hypot(v_t1, v_t2)` `[m/s]`.
    pub slip_speed_m_s: f64,
    /// Instantaneous frictional power dissipation `max(0, -f_t . v_t)` `[W]`.
    pub dissipated_power_w: f64,
    /// Classified physical stick/slip/separated regime.
    pub regime: ContactRegime,
    /// `true` when emitted by rotating-link speculative CCD rather than discrete narrowphase.
    pub speculative_ccd: bool,
    /// Consecutive active steps this contact witness (including migrated rolling/sliding
    /// lineage) has persisted in [`ContactManifoldCache`] (`1` on first active step,
    /// `0` when separated or when `enable_manifold_warmstart` is `false`).
    pub persistence_age_steps: u64,
    /// Classification of how this contact matched the prior step's [`ContactManifoldCache`].
    pub manifold_match: ManifoldMatchKind,
}

#[derive(Clone, Copy, Debug)]
struct DetectedContactMeta {
    geom_a: Option<usize>,
    geom_b: Option<usize>,
    params: ResolvedContactParams,
    speculative_ccd: bool,
}

/// Intermediate snapshot captured by [`RoboticsWorld::prepare_substep`] for split
/// peer-manifold orchestration (`prepare` → optional `preview` → `finish`).
#[derive(Clone, Debug)]
pub struct PreparedSubstep {
    /// Substep duration `[s]`.
    pub dt_s: f64,
    /// Link world poses at `t`.
    pub link_poses: Vec<Se3>,
    /// Link body twists at `t`.
    pub link_twists: Vec<Twist>,
    /// Internal broadphase+narrowphase contacts detected at `t`.
    pub detected_contacts: Vec<ExternalContact>,
    /// Number of candidate broadphase body pairs checked at `t`.
    pub broadphase_pairs: usize,
    /// Number of redundant/excess contacts culled by per-pair manifold reduction.
    pub contacts_culled: usize,
    /// Number of contacts predicted via rotating-link speculative CCD.
    pub speculative_ccd_contacts: usize,
    /// Effective per-tree awake flags at `t` (after waking contact pairs).
    pub tree_awake: Vec<bool>,
    /// Command cloned for preview/finish purity.
    pub command: WorldCommand,
    detected_meta: Vec<DetectedContactMeta>,
    ccd_warmstarts: BTreeMap<(usize, usize), CcdWarmStart>,
}

/// Forward-evaluation skip stage for [`RoboticsWorld::preview_skip`]
/// (matching MuJoCo `mjSTAGE_NONE` / `mjSTAGE_POS` / `mjSTAGE_VEL`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkipStage {
    /// Recompute everything from scratch (FK, SAP broadphase, narrowphase, dynamics).
    None,
    /// Reuse the cached [`PreparedSubstep`] kinematics and contacts (position unchanged),
    /// re-solving dynamics and constraints for a new control command.
    Position,
    /// Reuse the cached [`PreparedSubstep`] kinematics and contacts (position and velocity
    /// unchanged), re-solving dynamics and constraints for a new control command.
    Velocity,
}

/// Scoped closed-loop control and custom passive-force callbacks invoked between
/// [`RoboticsWorld::step1`] (command-free kinematics + collision detection) and
/// [`RoboticsWorld::step2`] (dynamics + constraint solve + integration),
/// matching MuJoCo `mjcb_control` / `mjcb_passive` without global static state.
pub trait StepHooks {
    /// Populate or modify the generalized [`WorldCommand`] using the live
    /// post-`step1` world state and kinematics/contacts in `prepared`.
    ///
    /// # Errors
    /// Propagates any caller-raised [`RoboticsWorldError`] and aborts the step atomically.
    fn on_control(
        &mut self,
        _world: &RoboticsWorld,
        _prepared: &PreparedSubstep,
        _command: &mut WorldCommand,
    ) -> Result<(), RoboticsWorldError> {
        Ok(())
    }

    /// Add custom passive generalized forces (`qfrc_passive_extra`, length `nv`,
    /// summed into `command.qfrc_applied`) and/or extra external contacts before
    /// `step2` solves constrained dynamics.
    ///
    /// # Errors
    /// Propagates any caller-raised [`RoboticsWorldError`] and aborts the step atomically.
    fn on_passive(
        &mut self,
        _world: &RoboticsWorld,
        _prepared: &PreparedSubstep,
        _qfrc_passive_extra: &mut [f64],
        _extra_contacts: &mut Vec<ExternalContact>,
    ) -> Result<(), RoboticsWorldError> {
        Ok(())
    }
}

/// Output summary of one completed [`RoboticsWorld`] substep.
#[derive(Clone, Debug)]
pub struct WorldStepReport {
    /// Simulation time after advancing `[s]`.
    pub time_s: f64,
    /// Number of candidate contacts processed (internal + external).
    pub contact_count: usize,
    /// Number of redundant/excess contacts culled by per-pair manifold reduction.
    pub contacts_culled: usize,
    /// Number of contacts emitted via rotating-link speculative CCD.
    pub speculative_ccd_contacts: usize,
    /// Number of independent constrained tree islands discovered on this step.
    pub island_count: usize,
    /// Number of broadphase body pairs checked.
    pub broadphase_pairs: usize,
    /// Number of awake dynamic trees on this step.
    pub awake_trees: usize,
    /// Discrete effective-metric receipt (energy ledger + residuals).
    pub metric_receipt: DiscreteStepReceipt,
    /// Coupled-cone solution details when running [`RoboticsSolverLane::PrimalCoupledCones`]
    /// or [`RoboticsSolverLane::DualCoupledCones`].
    pub primal_solution: Option<PrimalSolution>,
    /// Dual PGS receipt when running [`RoboticsSolverLane::DualCoupledCones`].
    pub pgs_receipt: Option<PgsNesterovReceipt>,
}

/// Outcome of one wall-clock paced interactive frame tick via
/// [`RoboticsWorld::step_interactive_frame`] or
/// `LoadedRoboticsScene::step_interactive_frame_ctrl`.
#[derive(Clone, Debug)]
pub struct InteractiveFrameReport {
    /// Number of fixed physics steps executed during this frame tick.
    pub steps_executed: usize,
    /// Step report from the final executed physics step (`None` if zero steps ran).
    pub last_report: Option<WorldStepReport>,
    /// Automatic divergence fault latched during this tick, if any.
    pub divergence: Option<DivergenceReason>,
    /// Whether the pacer is paused at the end of this tick.
    pub paused: bool,
    /// Number of retained frames in the attached [`SimHistory`] (`0` if none).
    pub history_len: usize,
    /// Logical scrub cursor of the attached [`SimHistory`] (`0` if empty/none).
    pub history_cursor: usize,
}

/// Layer toggles and geometric scales for [`RoboticsWorld::populate_debug_scene`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DebugOverlayOptions {
    /// Emit contact discs, split normal/tangent force arrows, and 3D Coulomb friction cones.
    pub show_contacts: bool,
    /// Emit island/sleep-colored equivalent rigid-body inertia boxes.
    pub show_inertia_boxes: bool,
    /// Scale inertia boxes isotropically to water-density volume (`1000 kg/m³`).
    pub scale_inertia_by_water_density: bool,
    /// Emit scalar joint-limit engagement indicators.
    pub show_joint_limits: bool,
    /// Emit spatial tendon waypoint polylines colored by normalized tension/limit ratio.
    pub show_tendons: bool,
    /// Emit camera frustum wireframes when cameras are provided.
    pub show_cameras: bool,
    /// Emit scalar joint axis arrows (`DebugCategory::JointAxis`, `R5`).
    pub show_joint_axes: bool,
    /// Emit whole-body CoM sphere, plumb line, and floor disc (`DebugCategory::ComPlumb`, `R5`).
    pub show_com_plumb: bool,
    /// Emit per-joint actuator load gauges (`DebugCategory::ActuatorGauge`, `R5`).
    pub show_actuator_gauges: bool,
    /// Emit active 3D pick/drag perturbation spring line (`DebugCategory::PerturbSpring`, `R5`).
    pub show_perturb_spring: bool,
    /// Emit bilateral equality anchor spheres and link lines (`DebugCategory::EqualityAnchor`, `R5`).
    pub show_equality_anchors: bool,
    /// Emit rangefinder rays when sensor scene/bindings are supplied (`DebugCategory::RangefinderRay`, `R5`).
    pub show_rangefinder_rays: bool,
    /// Emit static/dynamic geom AABB wireframes (`DebugCategory::BvhBounds`, `R5`).
    pub show_bvh_bounds: bool,
    /// Emit RGB coordinate frame triads on every link (`DebugCategory::FrameAxes`, `R5`).
    pub show_frame_axes: bool,
    /// Emit 3D label anchors on links (`DebugCategory::Label3d`, `R5`).
    pub show_labels_3d: bool,
    /// Floor elevation `[m]` used for `show_com_plumb` projection (default `0.0`).
    pub com_plumb_floor_z_m: f64,
    /// Joint axis & frame triad length `[m]` (default `0.12`).
    pub axis_length_m: f64,
    /// Contact disc radius `[m]` (default `0.015`).
    pub contact_disc_radius_m: f64,
    /// Force-arrow & 3D friction-cone length scale `[m/N]` (default `0.02`).
    pub force_scale_m_per_n: f64,
    /// Spatial tendon capsule radius `[m]` (default `0.004`).
    pub tendon_radius_m: f64,
    /// Camera frustum `[near, far]` clip distances `[m]` (default `[0.05, 0.6]`).
    pub camera_clip_m: [f64; 2],
}

impl Default for DebugOverlayOptions {
    fn default() -> Self {
        Self {
            show_contacts: true,
            show_inertia_boxes: true,
            scale_inertia_by_water_density: false,
            show_joint_limits: true,
            show_tendons: true,
            show_cameras: true,
            show_joint_axes: false,
            show_com_plumb: false,
            show_actuator_gauges: false,
            show_perturb_spring: false,
            show_equality_anchors: false,
            show_rangefinder_rays: false,
            show_bvh_bounds: false,
            show_frame_axes: false,
            show_labels_3d: false,
            com_plumb_floor_z_m: 0.0,
            axis_length_m: 0.12,
            contact_disc_radius_m: 0.015,
            force_scale_m_per_n: 0.02,
            tendon_radius_m: 0.004,
            camera_clip_m: [0.05, 0.6],
        }
    }
}

impl DebugOverlayOptions {
    /// Enable every debug overlay layer (including `R5` joint axes, CoM plumb, actuator
    /// gauges, perturb spring, equality anchors, rangefinders, BVH bounds, frame axes, and labels).
    #[must_use]
    pub fn all() -> Self {
        Self {
            show_joint_axes: true,
            show_com_plumb: true,
            show_actuator_gauges: true,
            show_perturb_spring: true,
            show_equality_anchors: true,
            show_rangefinder_rays: true,
            show_bvh_bounds: true,
            show_frame_axes: true,
            show_labels_3d: true,
            ..Self::default()
        }
    }
}

/// Typed refusal from [`RoboticsWorld`].
#[derive(Debug)]
pub enum RoboticsWorldError {
    /// Invalid caller parameter or state length.
    Invalid(&'static str),
    /// `finish_substep` / `preview_substep` called without an active `prepare_substep`.
    NoPreparedSubstep,
    /// Underlying articulated model error.
    Articulated(ArticulatedError),
    /// Shared-frame spatial algebra / Jacobian error.
    ComFrame(ComFrameError),
    /// Discrete effective-metric solver error.
    DiscreteMetric(DiscreteMetricError),
    /// Broadphase SAP refusal.
    BroadPhase(String),
    /// Narrowphase dispatch refusal.
    NarrowPhase(DispatchError),
    /// Sensor evaluation refusal.
    Sensor(SensorError),
    /// Tendon compilation or evaluation refusal.
    Tendon(TendonError),
    /// Delayed/multi-rate [`RoboticsSensorBank`] recording refusal.
    SensorBank(RuntimeRefusal),
    /// Interactive simulation timeline / pacer / OU noise refusal.
    SimControl(SimControlError),
    /// Headless debug overlay scene refusal.
    DebugScene(DebugSceneError),
    /// Frontier tactile taxel or spherical touch-grid sensor refusal.
    Tactile(TactileError),
    /// Aerodynamic/hydrodynamic fluid model refusal.
    Fluid(FluidError),
    /// Analytical velocity-Jacobian (`mjd_smooth_vel`) derivative refusal.
    Derivative(DerivativeError),
    /// Spherical-grid raycast / depth-camera batch query refusal.
    RayBatch(RayBatchError),
    /// Electromechanical joint drivetrain / gearbox refusal.
    Drivetrain(ControlError),
}

impl fmt::Display for RoboticsWorldError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(msg) => write!(f, "robotics world invalid input: {msg}"),
            Self::NoPreparedSubstep => f.write_str("no prepared robotics world substep"),
            Self::Articulated(e) => write!(f, "articulated error: {e}"),
            Self::ComFrame(e) => write!(f, "com-frame error: {e}"),
            Self::DiscreteMetric(e) => write!(f, "discrete metric error: {e}"),
            Self::BroadPhase(msg) => write!(f, "broadphase error: {msg}"),
            Self::NarrowPhase(e) => write!(f, "narrowphase error: {e}"),
            Self::Sensor(e) => write!(f, "sensor error: {e}"),
            Self::Tendon(e) => write!(f, "tendon error: {e}"),
            Self::SensorBank(e) => write!(f, "sensor bank refusal: {e}"),
            Self::SimControl(e) => write!(f, "sim control error: {e}"),
            Self::DebugScene(e) => write!(f, "debug scene error: {e}"),
            Self::Tactile(e) => write!(f, "tactile sensor error: {e}"),
            Self::Fluid(e) => write!(f, "fluid model error: {e}"),
            Self::Derivative(e) => write!(f, "derivative error: {e}"),
            Self::RayBatch(e) => write!(f, "raycast error: {e}"),
            Self::Drivetrain(e) => write!(f, "drivetrain error: {e}"),
        }
    }
}

impl std::error::Error for RoboticsWorldError {}

/// Single-ray surface intersection hit returned by [`RoboticsWorld::raycast`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldRayHit {
    /// Struck [`RoboticsWorld`] geom ID (as returned by [`RoboticsWorld::add_geom`]).
    pub geom_id: usize,
    /// Struck articulated link index (`None` for static world fixtures).
    pub link_index: Option<usize>,
    /// Distance along the unit ray direction `[m]`.
    pub distance_m: f64,
    /// World hit point `[m]`.
    pub point_world: [f64; 3],
    /// Unit outward surface normal at the hit point in world coordinates.
    pub normal_world: [f64; 3],
}

/// Options for analytical smooth velocity Jacobian assembly (`mjd_smooth_vel`)
/// via [`RoboticsWorld::smooth_vel_jacobian`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SmoothVelJacobianConfig {
    /// When `true` (MuJoCo `implicit`), subtract analytical `mjd_rne_vel`
    /// (`-∂qfrc_bias / ∂qvel`); when `false` (MuJoCo `implicitfast`), omit bias.
    pub include_bias: bool,
    /// Analytical aerodynamic/hydrodynamic fluid velocity Jacobian mode
    /// (`None`, `DragOnlyDissipative`, or `Full`).
    pub fluid_jacobian_mode: FluidJacobianMode,
    /// Include passive joint & tendon viscous damping derivatives (also gated
    /// by `config.enable_passive_dampers`).
    pub include_passive: bool,
    /// Include actuator velocity derivatives (`-act_damping` and `actuator_rows`;
    /// also gated by `config.enable_actuation`).
    pub include_actuation: bool,
}

impl Default for SmoothVelJacobianConfig {
    fn default() -> Self {
        Self {
            include_bias: true,
            fluid_jacobian_mode: FluidJacobianMode::Full,
            include_passive: true,
            include_actuation: true,
        }
    }
}

/// Analytical smooth velocity Jacobian
/// `qDeriv = ∂(qfrc_actuator + qfrc_passive - [qfrc_bias]) / ∂qvel`
/// (`nv × nv` row-major dense + sparse non-fluid skeleton + fluid evaluation receipt).
#[derive(Clone, Debug)]
pub struct WorldSmoothVelJacobian {
    /// Generalized velocity DoF count `nv`.
    pub nv: usize,
    /// Full `nv × nv` row-major analytical `qDeriv` (including fluid when active).
    pub dense: Vec<f64>,
    /// Sparse non-fluid `qDeriv` (`mjd_smooth_vel`: joints + tendons + actuators - RNEA bias).
    pub sparse: SparseVelocityJacobian,
    /// Fluid evaluation receipt (zeroed when fluid is inactive or `FluidJacobianMode::None`).
    pub fluid_receipt: FluidAccumulationReceipt,
}

impl WorldSmoothVelJacobian {
    /// Read entry `qDeriv[row, col]` from the full `nv × nv` dense Jacobian.
    #[must_use]
    pub fn at(&self, row: usize, col: usize) -> Option<f64> {
        (row < self.nv && col < self.nv).then(|| self.dense[row * self.nv + col])
    }
}

/// Configuration for finite-difference discrete-time linearization
/// ([`RoboticsWorld::transition_fd`] / `LoadedRoboticsScene::transition_fd`,
/// matching MuJoCo `mjd_transitionFD`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransitionFdConfig {
    /// Finite-difference perturbation step size (default `1e-6`, strictly `> 0`).
    pub eps: f64,
    /// Use 2-point centered differences when interior to bounds (`true` by default;
    /// automatically falls back to exact 1-sided stencils near clamping boundaries).
    pub centered: bool,
    /// Also assemble sensor output Jacobians `C = ds / dx` and `D = ds / du` (`false` by default).
    pub include_sensors: bool,
}

impl Default for TransitionFdConfig {
    fn default() -> Self {
        Self {
            eps: 1.0e-6,
            centered: true,
            include_sensors: false,
        }
    }
}

/// Discrete-time linearized state transition `dx_{k+1} = A dx_k + B du_k`
/// (and optional sensor output linearization `dy_k = C dx_k + D du_k`) on the
/// articulated tangent manifold `[dq (nv) | dv (nv) | da (na)]`.
#[derive(Clone, Debug, PartialEq)]
pub struct TransitionLinearization {
    /// Total state tangent dimension `2 * nv + na`.
    pub nx: usize,
    /// Generalized velocity / position-tangent dimension `nv`.
    pub nv: usize,
    /// Actuator activation state dimension `na` (`0` for raw [`RoboticsWorld`]).
    pub na: usize,
    /// Control input dimension `nu` (`nv` for `RoboticsWorld::transition_fd`, `actuators.len()` for `LoadedRoboticsScene::transition_fd`).
    pub nu: usize,
    /// Sensor output dimension `ns` (`0` when `include_sensors == false`).
    pub ns: usize,
    /// Row-major `nx × nx` state-transition Jacobian `A = dx_{k+1} / dx_k`.
    pub a: Vec<f64>,
    /// Row-major `nx × nu` control-input Jacobian `B = dx_{k+1} / du_k`.
    pub b: Vec<f64>,
    /// Optional row-major `ns × nx` sensor state Jacobian `C = ds / dx_k`.
    pub c: Option<Vec<f64>>,
    /// Optional row-major `ns × nu` sensor input Jacobian `D = ds / du_k`.
    pub d: Option<Vec<f64>>,
    /// Whether centered differences were requested.
    pub centered: bool,
    /// Finite-difference step size `eps` used.
    pub eps: f64,
}

impl TransitionLinearization {
    /// Read entry `A[row, col]`.
    #[must_use]
    pub fn a_at(&self, row: usize, col: usize) -> f64 {
        self.a[row * self.nx + col]
    }

    /// Read entry `B[row, col]`.
    #[must_use]
    pub fn b_at(&self, row: usize, col: usize) -> f64 {
        self.b[row * self.nu + col]
    }

    /// Read entry `C[row, col]` when sensor Jacobians were computed.
    #[must_use]
    pub fn c_at(&self, row: usize, col: usize) -> Option<f64> {
        self.c.as_ref().map(|c| c[row * self.nx + col])
    }

    /// Read entry `D[row, col]` when sensor Jacobians were computed.
    #[must_use]
    pub fn d_at(&self, row: usize, col: usize) -> Option<f64> {
        self.d.as_ref().map(|d| d[row * self.nu + col])
    }
}

/// Configuration for contact-consistent discrete inverse-dynamics finite-difference
/// Jacobians ([`RoboticsWorld::inverse_fd`], `LoadedRoboticsScene::inverse_fd`,
/// matching MuJoCo `mjd_inverseFD`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InverseFdConfig {
    /// Finite-difference perturbation step size (default `1e-6`, strictly `> 0`).
    pub eps: f64,
    /// Use 2-point centered differences (`true` by default) or 1-sided forward differences.
    pub centered: bool,
    /// Also assemble sensor output Jacobians `(ds_dq, ds_dv, ds_da)` (`false` by default).
    pub include_sensors: bool,
}

impl Default for InverseFdConfig {
    fn default() -> Self {
        Self {
            eps: 1.0e-6,
            centered: true,
            include_sensors: false,
        }
    }
}

/// Finite-difference Jacobians of contact-consistent discrete inverse dynamics
/// `qfrc_inverse(q, v, a)` (and optional sensors `s(q, v, a)`) on the articulated
/// Lie tangent manifold `R^n × SO(3)^k × SE(3)^m` (matching MuJoCo `mjd_inverseFD`).
#[derive(Clone, Debug, PartialEq)]
pub struct InverseDynamicsJacobians {
    /// Generalized velocity / position-tangent dimension `nv`.
    pub nv: usize,
    /// Sensor output dimension `ns` (`0` when `include_sensors == false`).
    pub ns: usize,
    /// Row-major `nv × nv` Jacobian `DfDq = ∂qfrc_inverse / ∂qpos`.
    pub df_dq: Vec<f64>,
    /// Row-major `nv × nv` Jacobian `DfDv = ∂qfrc_inverse / ∂qvel`.
    pub df_dv: Vec<f64>,
    /// Row-major `nv × nv` Jacobian `DfDa = ∂qfrc_inverse / ∂qacc`.
    pub df_da: Vec<f64>,
    /// Optional row-major `ns × nv` sensor Jacobian `DsDq = ∂s / ∂qpos`.
    pub ds_dq: Option<Vec<f64>>,
    /// Optional row-major `ns × nv` sensor Jacobian `DsDv = ∂s / ∂qvel`.
    pub ds_dv: Option<Vec<f64>>,
    /// Optional row-major `ns × nv` sensor Jacobian `DsDa = ∂s / ∂qacc`.
    pub ds_da: Option<Vec<f64>>,
    /// Whether centered differences were used.
    pub centered: bool,
    /// Finite-difference step size `eps` used.
    pub eps: f64,
}

impl InverseDynamicsJacobians {
    /// Read entry `DfDq[row, col]`.
    #[must_use]
    pub fn df_dq_at(&self, row: usize, col: usize) -> f64 {
        self.df_dq[row * self.nv + col]
    }

    /// Read entry `DfDv[row, col]`.
    #[must_use]
    pub fn df_dv_at(&self, row: usize, col: usize) -> f64 {
        self.df_dv[row * self.nv + col]
    }

    /// Read entry `DfDa[row, col]`.
    #[must_use]
    pub fn df_da_at(&self, row: usize, col: usize) -> f64 {
        self.df_da[row * self.nv + col]
    }

    /// Read entry `DsDq[row, col]` when sensor Jacobians were computed.
    #[must_use]
    pub fn ds_dq_at(&self, row: usize, col: usize) -> Option<f64> {
        self.ds_dq.as_ref().map(|m| m[row * self.nv + col])
    }

    /// Read entry `DsDv[row, col]` when sensor Jacobians were computed.
    #[must_use]
    pub fn ds_dv_at(&self, row: usize, col: usize) -> Option<f64> {
        self.ds_dv.as_ref().map(|m| m[row * self.nv + col])
    }

    /// Read entry `DsDa[row, col]` when sensor Jacobians were computed.
    #[must_use]
    pub fn ds_da_at(&self, row: usize, col: usize) -> Option<f64> {
        self.ds_da.as_ref().map(|m| m[row * self.nv + col])
    }
}

/// Complete Level-1 GPU (`f32`) ↔ CPU (`f64`) referee parity snapshot extracted
/// non-mutatingly from a live [`RoboticsWorld`] (MuJoCo M1).
#[derive(Clone, Debug, PartialEq)]
pub struct WorldParitySnapshot {
    /// Six-stage forward-dynamics snapshot (`Kinematics` → `ConstraintDynamics`).
    pub snapshot: ForwardSnapshot,
    /// Detected geom-pair contacts with signed distance and `include_margin`
    /// ready for [`contact_mismatches`] and [`has_grazing_contact`].
    pub contacts: Vec<ParityContact>,
    /// Automatic CRB parallel-axis and `|M⁻¹|` conditioning bounds for `M`,
    /// `qacc_smooth`, and `qacc` (`ExtraRoundingBounds`).
    pub mass_rounding_bounds: ExtraRoundingBounds,
}

/// Contact-consistent discrete inverse dynamics result from
/// [`RoboticsWorld::inverse_discrete`] (unfactored `M_tilde * qacc` + constraint
/// force law `J^T f(qacc)` matching MuJoCo `mj_inverse`).
#[derive(Clone, Debug, PartialEq)]
pub struct WorldInverseResult {
    /// Discrete inverse generalized forces `qfrc_inverse` (length `nv`):
    /// `M_tilde * qacc - efm_c - efm_ca + qfrc_bias - qfrc_passive - qfrc_act - J^T f(qacc)`
    /// (`0.0` on sleeping DoFs).
    pub qfrc_inverse: Vec<f64>,
    /// Evaluated constraint generalized force `J^T f(qacc)` (length `nv`).
    pub qfrc_constraint: Vec<f64>,
    /// Number of active constraint groups/rows evaluated at `qacc`.
    pub active_constraints: usize,
    /// Number of decoupled standalone `Free` subtrees multiplied by local 6×6 unsymmetric `M_hat`.
    pub gyro_patches_applied: usize,
}

/// Combined forward-vs-inverse algebraic consistency audit from
/// [`RoboticsWorld::check_fwdinv`] (MuJoCo `fwdinv` self-check oracle).
#[derive(Clone, Debug, PartialEq)]
pub struct WorldFwdInvAudit {
    /// Forward discrete acceleration `qacc = (qvel_next - qvel) / dt_s` (length `nv`).
    pub qacc_discrete: Vec<f64>,
    /// Contact-consistent discrete inverse forces evaluated at `qacc_discrete`.
    pub inverse: WorldInverseResult,
    /// Algebraic discrepancy receipt comparing `qfrc_inverse` against `qfrc_applied`.
    pub receipt: FwdInvReceipt,
}

/// Complete dynamic state snapshot of a [`RoboticsWorld`] enabling zero-reallocation
/// episode resets and deterministic rollback for MPC/RL rollouts or interactive scrubbing.
#[derive(Clone, Debug)]
pub struct RoboticsWorldCheckpoint {
    topology_hash: u64,
    nq: usize,
    nv: usize,
    nlink: usize,
    ntree: usize,
    ntendon: usize,
    neq: usize,
    nmocap: usize,
    time_s: f64,
    qpos: Vec<f64>,
    qvel: Vec<f64>,
    qacc_last: Vec<f64>,
    has_committed_step: bool,
    joint_plastic: JointPlasticState,
    last_joint_plastic_return: Option<PlasticReturnReceipt>,
    tendon_plastic: Vec<f64>,
    last_tendon_lengths: Vec<f64>,
    last_tendon_velocities: Vec<f64>,
    last_tendon_scalar_forces: Vec<f64>,
    tree_awake: Vec<bool>,
    tree_dormant_steps: Vec<u32>,
    tree_sleep_cycle: Vec<i32>,
    grasps: Vec<GraspWeld>,
    next_grasp_id: u64,
    equality_active: Vec<bool>,
    last_qfrc_actuator: Vec<f64>,
    last_actuator_pos: Vec<f64>,
    last_actuator_vel: Vec<f64>,
    last_actuator_frc: Vec<f64>,
    last_eq_multipliers: Vec<f64>,
    last_joint_limit_pos: Vec<f64>,
    last_joint_limit_vel: Vec<f64>,
    last_joint_limit_frc: Vec<f64>,
    last_tendon_limit_pos: Vec<f64>,
    last_tendon_limit_vel: Vec<f64>,
    last_tendon_limit_frc: Vec<f64>,
    narrowphase_error_count: u64,
    last_narrowphase_error: Option<String>,
    last_contacts: Vec<ContactOutcome>,
    last_islands: Vec<ConstraintIsland>,
    last_total_adhesion_pull_n: f64,
    last_pgs_receipt: Option<PgsNesterovReceipt>,
    last_island_step_receipt: CoupledIslandStepReceipt,
    geom_adhesions: Vec<f64>,
    geom_frictions: Vec<(f64, Option<[f64; 5]>)>,
    geom_surface_vels: Vec<GeomSurfaceVelocity>,
    gravity_world: [f64; 3],
    joint_actuator_frc_ranges: Vec<Option<[f64; 2]>>,
    fluid_medium: FluidMedium,
    last_qfrc_fluid: Vec<f64>,
    last_fluid_receipt: FluidAccumulationReceipt,
    ccd_warmstarts: BTreeMap<(usize, usize), CcdWarmStart>,
    manifold_cache: ContactManifoldCache,
    last_manifold_query: ManifoldQueryReceipt,
    last_manifold_commit: ManifoldCommitReceipt,
    mocap_poses: Vec<Se3>,
    mocap_prev_poses: Vec<Se3>,
    last_mocap_twists: Vec<([f64; 3], [f64; 3])>,
    geom_enabled: Vec<bool>,
    link_loads: Vec<Option<LinkPointLoad>>,
    joint_speed_limits: Vec<Option<f64>>,
    drivetrain_states: Vec<DrivetrainState>,
    drivetrain_commands: Vec<DrivetrainCommand>,
    last_drivetrain_receipts: Vec<Option<DrivetrainStepReceipt>>,
    shared_dc_bus_state: Option<SharedDcBusState>,
    last_shared_dc_bus_receipt: Option<SharedDcBusReceipt>,
}

/// Four-group selective recomputation mask matching MuJoCo `set_const` (`c5bb63c`)
/// for runtime inertial, kinematic, and geometry domain randomization without
/// rebuilding [`RoboticsWorld`] or re-parsing XML/MJCF.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SetConstGroupMask(u8);

impl SetConstGroupMask {
    /// No constant groups selected.
    pub const NONE: Self = Self(0);
    /// Fixed topology/geometry/fluid derived constants: standalone `Free` composite
    /// inertias (`DiscreteMetricWorkspace`), `InertiaBoxFluidBody` caches (`FluidWorkspace`),
    /// tendon tree lists, static-world BVH invalidation, and hull ray-BVH cache invalidation.
    pub const FIXED: Self = Self(1 << 0);
    /// `qpos0`-dependent kinematic constants: `dof_length_m` and resting `tendon_length0`.
    pub const KIN0: Self = Self(1 << 1);
    /// `qpos0`-dependent inertial inverse weights: `invweight0` (`body_invweight0`, `dof_invweight0`).
    pub const INERT0: Self = Self(1 << 2);
    /// Spring reference state refresh (`joint_plastic` re-initialized from joint spring refs).
    pub const SPRING: Self = Self(1 << 3);
    /// All four constant groups (`FIXED | KIN0 | INERT0 | SPRING`).
    pub const ALL: Self = Self(0x0F);

    /// Combine two group masks.
    #[inline]
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns `true` when `self` contains every bit in `other`.
    #[inline]
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns `true` when `self` shares at least one bit with `other`.
    #[inline]
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Returns `true` when no groups are set.
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl core::ops::BitOr for SetConstGroupMask {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

impl core::ops::BitOrAssign for SetConstGroupMask {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

/// Dynamic point payload attached to an articulated link (e.g., carried tray,
/// utensil, or payload mass applied in gravity without rebuilding the model).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinkPointLoad {
    /// Point payload mass `[kg]` (`>= 0`).
    pub mass_kg: f64,
    /// Attachment offset in the owning link's local body frame `[m]`.
    pub offset_local_m: [f64; 3],
}

impl LinkPointLoad {
    /// Construct a point payload of `mass_kg >= 0` at `offset_local_m`.
    #[must_use]
    pub const fn new(mass_kg: f64, offset_local_m: [f64; 3]) -> Self {
        Self {
            mass_kg,
            offset_local_m,
        }
    }

    fn validate(&self) -> Result<(), RoboticsWorldError> {
        if !(self.mass_kg.is_finite() && self.mass_kg >= 0.0)
            || !self.offset_local_m.iter().all(|v| v.is_finite())
        {
            return Err(RoboticsWorldError::Invalid(
                "LinkPointLoad mass_kg must be finite >= 0 and offset_local_m finite",
            ));
        }
        Ok(())
    }
}

/// Minimum number of enabled static world geoms before building the cached SAH
/// [`BodyBvh`] midphase accelerator (below this threshold the flat loop is already O(1)).
const STATIC_WORLD_BVH_MIN_GEOMS: usize = 8;

/// Cached static-world SAH [`BodyBvh`] + static geom poses/materials so scenes
/// with thousands of static fixture boxes (e.g. 21,505 kitchen fixtures) run
/// `O(log G_static)` midphase queries instead of `O(G_dyn * G_static)` brute force.
#[derive(Clone, Debug)]
struct StaticWorldBvhCache {
    bvh: BodyBvh,
    /// Maps BVH leaf slot (`0..slot_to_gid.len()`) back to `RoboticsWorld::geoms` index.
    slot_to_gid: Vec<usize>,
    /// Enabled unbounded static geoms (e.g. infinite planes), sorted by `gid`.
    unbounded_gids: Vec<usize>,
    /// Precomputed world `ColliderPose` per enabled static slot (`slot_to_gid` order).
    static_poses: Vec<ColliderPose>,
    /// Precomputed `ContactMaterial` per enabled static slot (`slot_to_gid` order).
    static_materials: Vec<ContactMaterial>,
    /// Reverse lookup `gid -> slot` (`u32::MAX` for non-static or disabled geoms).
    gid_to_slot: Vec<u32>,
    /// Combined `contype` across all enabled static geoms.
    root_contype: u32,
    /// Combined `conaffinity` across all enabled static geoms.
    root_conaffinity: u32,
    /// Explicit `<pair>` partners on static world `bid == 0` keyed by dynamic/mocap `gid`.
    explicit_static_partners: BTreeMap<usize, Vec<usize>>,
}

/// Internal binding attaching a [`DrivetrainSpec`] to one scalar joint (`Revolute`,
/// `Prismatic`, or `Helical`) on `link_index`.
#[derive(Clone, Copy, Debug)]
struct AttachedJointDrivetrain {
    link_index: usize,
    qpos_index: usize,
    dof_index: usize,
    spec: DrivetrainSpec,
}

/// Optional shared battery pack / regenerative DC bus supplying all attached drivetrains.
#[derive(Clone, Copy, Debug)]
struct AttachedSharedDcBus {
    spec: SharedDcBusSpec,
    initial_soc_fraction: f64,
    state: SharedDcBusState,
    last_receipt: Option<SharedDcBusReceipt>,
}

/// Internal binding linking a world-anchored spatial equality (`Connect`, `Weld`, or `Distance`)
/// to a kinematic mocap body.
#[derive(Clone, Copy, Debug, PartialEq)]
struct MocapEqualityBinding {
    equality_index: usize,
    mocap_id: usize,
    local_anchor: Vec3,
    local_rel_rot: Option<So3>,
}

impl RoboticsWorldCheckpoint {
    /// Captured simulation clock `[s]`.
    #[must_use]
    pub const fn time_s(&self) -> f64 {
        self.time_s
    }

    /// Captured generalized positions `qpos`.
    #[must_use]
    pub fn qpos(&self) -> &[f64] {
        &self.qpos
    }

    /// Captured generalized velocities `qvel`.
    #[must_use]
    pub fn qvel(&self) -> &[f64] {
        &self.qvel
    }
}

/// Reusable per-step scratch buffers + cache-line-aligned [`DualArena<f64>`]
/// eliminating recurring per-substep heap allocations across broadphase, narrowphase,
/// island assembly, and constraint setup (`O2`).
#[derive(Debug)]
struct WorldStepScratch {
    step_arena: DualArena<f64>,
    dyn_poses: Vec<ColliderPose>,
    dyn_speed_bounds: Vec<f64>,
    dyn_linear_steps: Vec<[f64; 3]>,
    dyn_angular_steps: Vec<[f64; 3]>,
    dyn_materials: Vec<ContactMaterial>,
    gid_to_dyn_slot: Vec<u32>,
    flat_poses: Vec<ColliderPose>,
    flat_speeds: Vec<f64>,
    flat_lin_steps: Vec<[f64; 3]>,
    flat_ang_steps: Vec<[f64; 3]>,
    flat_materials: Vec<ContactMaterial>,
    body_geom_lists: Vec<Vec<usize>>,
    body_sap_geoms: Vec<Vec<SapGeomInput>>,
    body_pairs: Vec<CanonicalPair>,
    cp_buf: Vec<ContactPoint>,
    spec_out: Vec<SpeculativeContact>,
    dif_ang: Vec<[f64; 3]>,
    dif_lin: Vec<[f64; 3]>,
    island_edges: Vec<(Option<usize>, Option<usize>)>,
}

impl Default for WorldStepScratch {
    fn default() -> Self {
        Self {
            step_arena: DualArena::new(0),
            dyn_poses: Vec::new(),
            dyn_speed_bounds: Vec::new(),
            dyn_linear_steps: Vec::new(),
            dyn_angular_steps: Vec::new(),
            dyn_materials: Vec::new(),
            gid_to_dyn_slot: Vec::new(),
            flat_poses: Vec::new(),
            flat_speeds: Vec::new(),
            flat_lin_steps: Vec::new(),
            flat_ang_steps: Vec::new(),
            flat_materials: Vec::new(),
            body_geom_lists: Vec::new(),
            body_sap_geoms: Vec::new(),
            body_pairs: Vec::new(),
            cp_buf: Vec::new(),
            spec_out: Vec::new(),
            dif_ang: Vec::new(),
            dif_lin: Vec::new(),
            island_edges: Vec::new(),
        }
    }
}

impl WorldStepScratch {
    fn for_model(nq: usize, nv: usize) -> Self {
        let arena_elems = (8 * nv + 2 * nq + 512).max(4096);
        Self {
            step_arena: DualArena::try_new(arena_elems).unwrap_or_else(|| DualArena::new(0)),
            dif_ang: vec![[0.0; 3]; nv],
            dif_lin: vec![[0.0; 3]; nv],
            ..Self::default()
        }
    }
}

/// Single-owner articulated multi-robot & dynamic-prop physics world.
pub struct RoboticsWorld {
    model: Arc<ArticulatedModel>,
    qpos0: Vec<f64>,
    config: RoboticsWorldConfig,
    time_s: f64,
    qpos: Vec<f64>,
    qvel: Vec<f64>,
    qpos_next: Vec<f64>,
    qvel_next: Vec<f64>,
    qacc_last: Vec<f64>,
    has_committed_step: bool,
    geoms: Vec<WorldGeom>,
    excluded_link_pairs: BTreeSet<(usize, usize)>,
    excluded_mocap_link_pairs: BTreeSet<(usize, usize)>,
    explicit_pairs: BTreeMap<(usize, usize), ContactPairOverride>,
    mocap_poses: Vec<Se3>,
    mocap_prev_poses: Vec<Se3>,
    mocap_initial_poses: Vec<Se3>,
    last_mocap_twists: Vec<([f64; 3], [f64; 3])>,
    mocap_eq_bindings: Vec<MocapEqualityBinding>,
    grasps: Vec<GraspWeld>,
    next_grasp_id: u64,
    equalities: EqualitySet,
    equality_compliances: Vec<Option<f64>>,
    equality_impedances: Vec<ConstraintImpedance>,
    eq_eval: EqualityEvaluation,
    joint_limit_impedances: Vec<ConstraintImpedance>,
    joint_friction_impedances: Vec<ConstraintImpedance>,
    joint_actuator_frc_ranges: Vec<Option<[f64; 2]>>,
    tendons: Vec<CompiledTendon>,
    tendon_limit_impedances: Vec<ConstraintImpedance>,
    tendon_friction_impedances: Vec<ConstraintImpedance>,
    tendon_limit_margins: Vec<f64>,
    tendon_plastic: Vec<f64>,
    tendon_ws: Vec<TendonWorkspace>,
    tendon_trees: Vec<Vec<usize>>,
    tendon_length0: Vec<f64>,
    last_tendon_evals: Vec<TendonEvalResult>,
    last_tendon_lengths: Vec<f64>,
    last_tendon_velocities: Vec<f64>,
    last_tendon_scalar_forces: Vec<f64>,
    last_tendon_limit_pos: Vec<f64>,
    last_tendon_limit_vel: Vec<f64>,
    last_tendon_limit_frc: Vec<f64>,
    last_qfrc_actuator: Vec<f64>,
    last_actuator_pos: Vec<f64>,
    last_actuator_vel: Vec<f64>,
    last_actuator_frc: Vec<f64>,
    last_eq_multipliers: Vec<f64>,
    last_joint_limit_pos: Vec<f64>,
    last_joint_limit_vel: Vec<f64>,
    last_joint_limit_frc: Vec<f64>,
    joint_plastic: JointPlasticState,
    last_joint_plastic_return: Option<PlasticReturnReceipt>,
    dof_length_m: Vec<f64>,
    tree_awake: Vec<bool>,
    tree_dormant_steps: Vec<u32>,
    tree_sleep_cycle: Vec<i32>,
    actuator_tree_couplings: Vec<(usize, usize)>,
    step_scratch: WorldStepScratch,
    broad_phase: SapBroadPhase,
    narrow_scratch: NarrowphaseScratch,
    spec_scratch: SpeculativeScratch,
    art_ws: ArticulatedWorkspace,
    com_ws: ComFrameWorkspace,
    metric_ws: DiscreteMetricWorkspace,
    imp_mass: TreeSparseMatrix,
    imp_factor: TreeSparseFactor,
    invweight0: InvWeight0,
    sensor_cache: SensorEvalCache,
    sensor_raw_buf: Vec<f64>,
    state_pack_scratch: Vec<f64>,
    narrowphase_error_count: u64,
    last_narrowphase_error: Option<String>,
    last_contacts: Vec<ContactOutcome>,
    last_islands: Vec<ConstraintIsland>,
    last_total_adhesion_pull_n: f64,
    last_pgs_receipt: Option<PgsNesterovReceipt>,
    last_island_step_receipt: CoupledIslandStepReceipt,
    island_arena_pool: ArenaPool,
    ellipsoid_fluid_geoms: Vec<EllipsoidFluidGeom>,
    fluid_ws: Option<FluidWorkspace>,
    unsym_ws: Option<UnsymImplicitWorkspace>,
    last_qfrc_fluid: Vec<f64>,
    last_fluid_receipt: FluidAccumulationReceipt,
    ccd_warmstarts: BTreeMap<(usize, usize), CcdWarmStart>,
    manifold_cache: ContactManifoldCache,
    last_manifold_query: ManifoldQueryReceipt,
    last_manifold_commit: ManifoldCommitReceipt,
    hull_ray_bvhs: BTreeMap<usize, Arc<TriangleBvh>>,
    static_bvh: Option<StaticWorldBvhCache>,
    static_bvh_dirty: bool,
    equality_ws: EqualityWorkspace,
    fluid_vel_jac_buf: Vec<f64>,
    link_loads: Vec<Option<LinkPointLoad>>,
    joint_speed_limits: Vec<Option<f64>>,
    joint_drivetrains: Vec<AttachedJointDrivetrain>,
    drivetrain_states: Vec<DrivetrainState>,
    drivetrain_commands: Vec<DrivetrainCommand>,
    last_drivetrain_receipts: Vec<Option<DrivetrainStepReceipt>>,
    shared_dc_bus: Option<AttachedSharedDcBus>,
    prepared: Option<PreparedSubstep>,
    prepared_contacts_stale: bool,
    /// Strictly opt-in rolling CPU profiler (kept outside `RoboticsWorldCheckpoint`, `R5`).
    profiler: Option<SimProfiler>,
}

/// Optional extended sensor evaluation context supplied to
/// [`RoboticsWorld::evaluate_sensors_extended`] / [`RoboticsWorld::record_sensor_bank_extended`]
/// (`R3`: mesh-bounded site zones, flex/extra elastic potential energy, scoped sensor plugins,
/// and scoped user callbacks).
#[derive(Default, Clone, Copy)]
pub struct SensorExtraEval<'a> {
    /// Triangle-mesh zones indexed by [`SiteShape::Mesh::mesh_index`].
    pub site_meshes: &'a [SiteMeshRef<'a>],
    /// Additional elastic potential energy `[J]` (e.g. deformable flex strain energy) added
    /// on top of rigid gravity, joint springs, and tendon springs in `PotentialEnergy`.
    pub extra_potential_energy_j: f64,
    /// Optional scoped [`SensorPlugin`] evaluator (`RoboticsSensorKind::Plugin`).
    pub plugin_evaluator: Option<&'a dyn SensorPlugin>,
    /// Optional scoped [`UserSensorCallback`] evaluator (`RoboticsSensorKind::User`).
    pub user_evaluator: Option<&'a dyn UserSensorCallback>,
}

/// Owned bundle of precomputed full-scene geometry sensor overrides returned by
/// `RoboticsWorld::collect_sensor_geometry_overrides`.
struct SensorGeometryOverrides {
    pair_overrides: Vec<PairDistanceSample>,
    rf_overrides: Vec<RangefinderSample>,
    site_ray_overrides: Vec<SiteRaySample>,
    camera_rf_bufs: Vec<(usize, SensorRayDataFieldMask, Vec<f64>)>,
}

impl RoboticsWorld {
    /// Construct a new [`RoboticsWorld`] around `model` with initial state `(qpos, qvel)`.
    pub fn new(
        model: Arc<ArticulatedModel>,
        qpos: Vec<f64>,
        qvel: Vec<f64>,
        config: RoboticsWorldConfig,
    ) -> Result<Self, RoboticsWorldError> {
        let nq = model.qpos_count();
        let nv = model.dof_count();
        if qpos.len() != nq || qvel.len() != nv {
            return Err(RoboticsWorldError::Invalid(
                "initial qpos/qvel length mismatch with ArticulatedModel",
            ));
        }
        if !qpos.iter().all(|v| v.is_finite()) || !qvel.iter().all(|v| v.is_finite()) {
            return Err(RoboticsWorldError::Invalid(
                "initial qpos/qvel must be finite",
            ));
        }
        if !config.gravity_world.iter().all(|g| g.is_finite()) {
            return Err(RoboticsWorldError::Invalid("gravity_world must be finite"));
        }
        if !config.magnetic_world.iter().all(|b| b.is_finite()) {
            return Err(RoboticsWorldError::Invalid("magnetic_world must be finite"));
        }
        if config.manifold_cache_config.validate().is_err() {
            return Err(RoboticsWorldError::Invalid(
                "invalid manifold_cache_config",
            ));
        }
        let manifold_cache = ContactManifoldCache::new(config.manifold_cache_config)
            .map_err(|_| RoboticsWorldError::Invalid("invalid manifold_cache_config"))?;
        if !config.contact_impedance.is_finite()
            || config.contact_impedance <= 0.0
            || config.contact_impedance >= 1.0
            || !config.contact_timeconst_s.is_finite()
            || config.contact_timeconst_s <= 0.0
            || !config.normal_compliance.is_finite()
            || config.normal_compliance <= 0.0
            || !config.impratio.is_finite()
            || config.impratio <= 0.0
            || !config.limit_compliance.is_finite()
            || config.limit_compliance <= 0.0
            || !config.limit_engage_margin.is_finite()
            || config.limit_engage_margin < 0.0
            || !config.grasp_compliance.is_finite()
            || config.grasp_compliance <= 0.0
            || !config.margin_min_m.is_finite()
            || config.margin_min_m < 0.0
            || !config.margin_max_m.is_finite()
            || config.margin_max_m < config.margin_min_m
            || !config.constraint_tolerance.is_finite()
            || config.constraint_tolerance <= 0.0
            || !config.sleep_vel_tol.is_finite()
            || config.sleep_vel_tol < 0.0
            || !config.manifold_dedup_tol_m.is_finite()
            || config.manifold_dedup_tol_m < 0.0
        {
            return Err(RoboticsWorldError::Invalid(
                "invalid contact impedance/compliance configuration",
            ));
        }
        if let Some(sr) = config.default_solref
            && sr.validate().is_err()
        {
            return Err(RoboticsWorldError::Invalid("invalid default_solref configuration"));
        }
        if let Some(si) = config.default_solimp
            && si.validate().is_err()
        {
            return Err(RoboticsWorldError::Invalid("invalid default_solimp configuration"));
        }
        if let Some(om) = config.contact_margin_override_m
            && !(om.is_finite() && om >= 0.0)
        {
            return Err(RoboticsWorldError::Invalid(
                "contact_margin_override_m must be finite and >= 0",
            ));
        }
        config.fluid_medium.validate().map_err(RoboticsWorldError::Fluid)?;
        if let RoboticsSolverLane::DualCoupledCones { solver, .. } = config.solver_lane
            && (solver.max_iterations == 0
                || !(solver.tolerance.is_finite() && solver.tolerance >= 0.0)
                || !(solver.improvement_scale.is_finite() && solver.improvement_scale > 0.0)
                || !(solver.noslip_tolerance.is_finite() && solver.noslip_tolerance >= 0.0))
        {
            return Err(RoboticsWorldError::Invalid(
                "invalid DualCoupledCones PgsNesterovConfig",
            ));
        }
        let init_rows = match config.solver_lane {
            RoboticsSolverLane::PrimalCoupledCones { .. }
            | RoboticsSolverLane::DualCoupledCones { .. } => 0,
            RoboticsSolverLane::DualScalarBox => {
                DEFAULT_INITIAL_CONSTRAINT_ROWS.min(config.max_constraint_rows)
            }
        };
        let byte_budget = config
            .max_constraint_rows
            .checked_mul(config.max_constraint_rows)
            .and_then(|sq| sq.checked_mul(2 * core::mem::size_of::<f64>()))
            .ok_or(RoboticsWorldError::Invalid(
                "max_constraint_rows dual matrix byte size overflow",
            ))?;
        if byte_budget > DEFAULT_MAX_DUAL_MATRIX_BYTES {
            return Err(RoboticsWorldError::Invalid(
                "max_constraint_rows exceeds 256 MiB dual matrix byte budget",
            ));
        }
        let enable_dense = nv <= 256;
        let metric_ws =
            DiscreteMetricWorkspace::with_budget(&model, init_rows, byte_budget, enable_dense)
                .map_err(RoboticsWorldError::DiscreteMetric)?;
        let imp_mass = TreeSparseMatrix::new(metric_ws.pattern());
        let imp_factor = TreeSparseFactor::new(metric_ws.pattern());
        let invweight0 = compute_invweight0(&model, BaseState::stationary(Se3::identity()), &qpos)
            .or_else(|_| {
                compute_invweight0(
                    &model,
                    BaseState::stationary(Se3::identity()),
                    &model.neutral_qpos(),
                )
            })
            .unwrap_or_else(|_| InvWeight0 {
                body_invweight0: vec![[0.0; 2]; model.link_count()],
                dof_invweight0: vec![0.0; nv],
            });
        let ntree = model.tree_count();
        let mut art_ws = ArticulatedWorkspace::new(&model);
        let com_ws = ComFrameWorkspace::new(&model);
        let nlink = model.link_count();
        let sensor_cache = SensorEvalCache::new(&model);
        let joint_plastic = JointPlasticState::from_model(&model);
        let narrow_scratch = NarrowphaseScratch::for_config(&config.dispatch);
        let spec_scratch = SpeculativeScratch::default();
        let qpos0_ref = model.neutral_qpos();
        let v_zero = vec![0.0; nv];
        let dof_length_m = forward_kinematics_into(
            &model,
            BaseState::stationary(Se3::identity()),
            &qpos0_ref,
            &v_zero,
            &mut art_ws,
        )
        .map(|fk| compute_dof_lengths_m(&model, &[], fk.world_from_link))
        .unwrap_or_else(|_| vec![1.0; nv]);
        let step_scratch = WorldStepScratch::for_model(nq, nv);
        Ok(Self {
            model,
            qpos0: qpos0_ref,
            config,
            time_s: 0.0,
            qpos,
            qvel,
            qpos_next: vec![0.0; nq],
            qvel_next: vec![0.0; nv],
            qacc_last: vec![0.0; nv],
            has_committed_step: false,
            geoms: Vec::new(),
            excluded_link_pairs: BTreeSet::new(),
            excluded_mocap_link_pairs: BTreeSet::new(),
            explicit_pairs: BTreeMap::new(),
            mocap_poses: Vec::new(),
            mocap_prev_poses: Vec::new(),
            mocap_initial_poses: Vec::new(),
            last_mocap_twists: Vec::new(),
            mocap_eq_bindings: Vec::new(),
            grasps: Vec::new(),
            next_grasp_id: 1,
            equalities: EqualitySet::new(Vec::new()),
            equality_compliances: Vec::new(),
            equality_impedances: Vec::new(),
            eq_eval: EqualityEvaluation::default(),
            joint_limit_impedances: vec![ConstraintImpedance::default(); nlink],
            joint_friction_impedances: vec![ConstraintImpedance::default(); nlink],
            joint_actuator_frc_ranges: vec![None; nlink],
            tendons: Vec::new(),
            tendon_limit_impedances: Vec::new(),
            tendon_friction_impedances: Vec::new(),
            tendon_limit_margins: Vec::new(),
            tendon_plastic: Vec::new(),
            tendon_ws: Vec::new(),
            tendon_trees: Vec::new(),
            tendon_length0: Vec::new(),
            last_tendon_evals: Vec::new(),
            last_tendon_lengths: Vec::new(),
            last_tendon_velocities: Vec::new(),
            last_tendon_scalar_forces: Vec::new(),
            last_tendon_limit_pos: Vec::new(),
            last_tendon_limit_vel: Vec::new(),
            last_tendon_limit_frc: Vec::new(),
            last_qfrc_actuator: vec![0.0; nv],
            last_actuator_pos: Vec::new(),
            last_actuator_vel: Vec::new(),
            last_actuator_frc: Vec::new(),
            last_eq_multipliers: Vec::new(),
            last_joint_limit_pos: vec![0.0; nlink],
            last_joint_limit_vel: vec![0.0; nlink],
            last_joint_limit_frc: vec![0.0; nlink],
            joint_plastic,
            last_joint_plastic_return: None,
            dof_length_m,
            tree_awake: vec![true; ntree],
            tree_dormant_steps: vec![0; ntree],
            tree_sleep_cycle: vec![-1; ntree],
            actuator_tree_couplings: Vec::new(),
            step_scratch,
            broad_phase: SapBroadPhase::default(),
            narrow_scratch,
            spec_scratch,
            art_ws,
            com_ws,
            metric_ws,
            imp_mass,
            imp_factor,
            invweight0,
            sensor_cache,
            sensor_raw_buf: Vec::new(),
            state_pack_scratch: vec![0.0; nq + nv],
            narrowphase_error_count: 0,
            last_narrowphase_error: None,
            last_contacts: Vec::new(),
            last_islands: Vec::new(),
            last_total_adhesion_pull_n: 0.0,
            last_pgs_receipt: None,
            last_island_step_receipt: CoupledIslandStepReceipt::default(),
            island_arena_pool: ArenaPool::new(ArenaConfig {
                chunk_bytes: 4096,
                max_chunk_bytes: 4096,
                free_list_max_bytes: 4096,
                ..ArenaConfig::default()
            }),
            ellipsoid_fluid_geoms: Vec::new(),
            fluid_ws: None,
            unsym_ws: None,
            last_qfrc_fluid: vec![0.0; nv],
            last_fluid_receipt: FluidAccumulationReceipt::default(),
            ccd_warmstarts: BTreeMap::new(),
            manifold_cache,
            last_manifold_query: ManifoldQueryReceipt::default(),
            last_manifold_commit: ManifoldCommitReceipt::default(),
            hull_ray_bvhs: BTreeMap::new(),
            static_bvh: None,
            static_bvh_dirty: false,
            equality_ws: EqualityWorkspace::new(),
            fluid_vel_jac_buf: Vec::new(),
            link_loads: vec![None; nlink],
            joint_speed_limits: vec![None; nlink],
            joint_drivetrains: Vec::new(),
            drivetrain_states: Vec::new(),
            drivetrain_commands: Vec::new(),
            last_drivetrain_receipts: Vec::new(),
            shared_dc_bus: None,
            prepared: None,
            prepared_contacts_stale: false,
            profiler: None,
        })
    }

    /// Enable the opt-in rolling [`SimProfiler`] (`R5`, kept completely outside `D2` checkpoints).
    pub fn enable_profiler(&mut self, capacity: usize) {
        self.profiler = Some(SimProfiler::with_capacity(capacity));
    }

    /// Disable and clear the opt-in [`SimProfiler`].
    pub fn disable_profiler(&mut self) {
        self.profiler = None;
    }

    /// Borrow the active opt-in [`SimProfiler`], if enabled.
    #[must_use]
    pub const fn profiler(&self) -> Option<&SimProfiler> {
        self.profiler.as_ref()
    }

    /// Mutably borrow the active opt-in [`SimProfiler`], if enabled.
    pub fn profiler_mut(&mut self) -> Option<&mut SimProfiler> {
        self.profiler.as_mut()
    }

    /// Advance one physics substep while recording per-stage timings via caller-injected
    /// `clock` into [`Self::profiler`] when enabled (`0`-ULP identical to [`Self::step`], `R5`).
    pub fn step_with_clock(
        &mut self,
        dt_s: f64,
        cmd: &WorldCommand,
        clock: &dyn ProfilerClock,
    ) -> Result<WorldStepReport, RoboticsWorldError> {
        let t0 = clock.now_s();
        let _ = self.prepare_substep(dt_s, cmd)?;
        let t1 = clock.now_s();
        let report = self.finish_substep(&[])?;
        let t2 = clock.now_s();
        if let Some(ref mut prof) = self.profiler {
            let prep = (t1 - t0).max(0.0);
            let solve = (t2 - t1).max(0.0);
            let total = (t2 - t0).max(0.0);
            let iters = report
                .primal_solution
                .as_ref()
                .map_or(0, |p| p.receipt.inner_iterations as u32);
            prof.push_step(StepProfile {
                time_s: self.time_s,
                total_s: total,
                collision_s: prep * 0.5,
                prepare_s: prep * 0.5,
                solve_s: solve,
                other_s: 0.0,
                dim_dof: self.model.dof_count() as u32,
                dim_body: self.model.link_count() as u32,
                dim_constraint: report.contact_count as u32,
                dim_contact: report.contact_count as u32,
                dim_iteration: iters,
                solver_stat: SolverStat::default(),
            });
        }
        Ok(report)
    }

    /// Compute total elastic potential energy `[J]` stored in passive tendon springs
    /// (including plastic-shifted rest ranges) at current live tendon lengths (`R3`).
    #[must_use]
    pub fn tendon_spring_potential_energy_j(&self) -> f64 {
        let mut pe = 0.0_f64;
        for (ti, tendon) in self.tendons.iter().enumerate() {
            let len = match self.last_tendon_lengths.get(ti).copied() {
                Some(v) if v.is_finite() => v,
                _ => continue,
            };
            let plastic = self.tendon_plastic.get(ti).copied().unwrap_or(0.0);
            match tendon.spec().spring {
                TendonSpringLaw::None => {}
                TendonSpringLaw::TwoSided {
                    rest_range,
                    stiffness,
                    ..
                } => {
                    if stiffness > 0.0 {
                        let lo = rest_range[0] + plastic;
                        let hi = rest_range[1] + plastic;
                        let dl = if len > hi {
                            len - hi
                        } else if len < lo {
                            len - lo
                        } else {
                            0.0
                        };
                        pe += 0.5 * stiffness * dl * dl;
                    }
                }
                TendonSpringLaw::PullOnlyDampedCable {
                    rest_length,
                    stiffness,
                    ..
                } => {
                    if stiffness > 0.0 {
                        let rest = rest_length + plastic;
                        if len > rest {
                            let dl = len - rest;
                            pe += 0.5 * stiffness * dl * dl;
                        }
                    }
                }
            }
        }
        pe
    }

    /// Active simulation world configuration.
    #[must_use]
    pub const fn config(&self) -> &RoboticsWorldConfig {
        &self.config
    }

    /// Active ambient fluid medium (`density`, `viscosity`, `wind`).
    #[must_use]
    pub const fn fluid_medium(&self) -> FluidMedium {
        self.config.fluid_medium
    }

    /// Update the ambient aerodynamic/hydrodynamic fluid medium at runtime (e.g., wind gusts
    /// or underwater transition). Wakes sleeping trees if active wind or fluid medium changes.
    pub fn set_fluid_medium(&mut self, medium: FluidMedium) -> Result<(), RoboticsWorldError> {
        medium.validate().map_err(RoboticsWorldError::Fluid)?;
        let prev = self.config.fluid_medium;
        self.config.fluid_medium = medium;
        if prev != medium && (self.fluid_has_active_wind() || prev.is_active() || medium.is_active())
        {
            let mut woke_any = false;
            for tid in 0..self.tree_awake.len() {
                if !self.tree_awake[tid] {
                    woke_any = true;
                }
                self.mark_tree_awake(tid);
            }
            if woke_any && self.prepared.is_some() {
                self.prepared_contacts_stale = true;
            }
        }
        Ok(())
    }

    /// Register an ellipsoid aerodynamic/hydrodynamic fluid geom attached to an articulated
    /// link (works for both colliding and visual-only wings/fins/rotors).
    pub fn add_ellipsoid_fluid_geom(
        &mut self,
        geom: EllipsoidFluidGeom,
    ) -> Result<usize, RoboticsWorldError> {
        if geom.link >= self.model.link_count() {
            return Err(RoboticsWorldError::Invalid(
                "ellipsoid fluid geom link index out of range",
            ));
        }
        geom.coeffs.validate().map_err(RoboticsWorldError::Fluid)?;
        let idx = self.ellipsoid_fluid_geoms.len();
        self.ellipsoid_fluid_geoms.push(geom);
        Ok(idx)
    }

    /// Registered ellipsoid fluid geoms.
    #[must_use]
    pub fn ellipsoid_fluid_geoms(&self) -> &[EllipsoidFluidGeom] {
        &self.ellipsoid_fluid_geoms
    }

    /// Generalized aerodynamic/hydrodynamic forces `qfrc_fluid` (length `nv`) from the most
    /// recently committed substep.
    #[must_use]
    pub fn last_qfrc_fluid(&self) -> &[f64] {
        &self.last_qfrc_fluid
    }

    /// Fluid evaluation receipt (ellipsoid geoms & inertia-box fallback links evaluated) from
    /// the most recently committed substep.
    #[must_use]
    pub const fn last_fluid_receipt(&self) -> FluidAccumulationReceipt {
        self.last_fluid_receipt
    }

    fn fluid_has_active_wind(&self) -> bool {
        if !self.config.enable_passive_fluid {
            return false;
        }
        let m = &self.config.fluid_medium;
        m.is_active()
            && (m.wind_world_m_s.x != 0.0
                || m.wind_world_m_s.y != 0.0
                || m.wind_world_m_s.z != 0.0)
    }

    /// Set per-joint unilateral limit `solref`/`solimp` overrides for link `link`.
    pub fn set_joint_limit_impedance(
        &mut self,
        link: usize,
        impedance: ConstraintImpedance,
    ) -> Result<(), RoboticsWorldError> {
        if link >= self.model.link_count() {
            return Err(RoboticsWorldError::Invalid(
                "joint limit impedance link index out of range",
            ));
        }
        impedance.validate()?;
        self.joint_limit_impedances[link] = impedance;
        Ok(())
    }

    /// Set per-joint dry `frictionloss` `solref`/`solimp` overrides for link `link`.
    pub fn set_joint_friction_impedance(
        &mut self,
        link: usize,
        impedance: ConstraintImpedance,
    ) -> Result<(), RoboticsWorldError> {
        if link >= self.model.link_count() {
            return Err(RoboticsWorldError::Invalid(
                "joint friction impedance link index out of range",
            ));
        }
        impedance.validate()?;
        self.joint_friction_impedances[link] = impedance;
        Ok(())
    }

    /// Set an optional per-joint asymmetric actuator generalized-force clamp `[lo, hi]`
    /// (MuJoCo `jnt_actfrclimited` / `jnt_actfrcrange`) on scalar 1-DoF link `link`.
    ///
    /// When set, the net actuator generalized force on that DoF (including `act_gravcomp`)
    /// is clamped to `[lo, hi]` with matching implicit stiffness/damping saturation drop-out.
    pub fn set_joint_actuator_frc_range(
        &mut self,
        link: usize,
        range: Option<[f64; 2]>,
    ) -> Result<(), RoboticsWorldError> {
        if link >= self.model.link_count() {
            return Err(RoboticsWorldError::Invalid(
                "joint actuator_frc_range link index out of range",
            ));
        }
        if let Some([lo, hi]) = range {
            if !self.model.links()[link].joint().is_scalar() {
                return Err(RoboticsWorldError::Invalid(
                    "joint actuator_frc_range is only supported on scalar 1-DoF joints",
                ));
            }
            if !lo.is_finite() || !hi.is_finite() || lo > hi {
                return Err(RoboticsWorldError::Invalid(
                    "joint actuator_frc_range must have finite bounds with lo <= hi",
                ));
            }
        }
        self.joint_actuator_frc_ranges[link] = range;
        if let Some(tid) = self.model.tree_id(link) {
            self.mark_tree_awake(tid);
        }
        Ok(())
    }

    /// Read the active per-joint actuator generalized-force clamp `[lo, hi]` on link `link`, if any.
    #[must_use]
    pub fn joint_actuator_frc_range(&self, link: usize) -> Option<[f64; 2]> {
        self.joint_actuator_frc_ranges.get(link).copied().flatten()
    }

    /// Set per-tendon unilateral limit `solref`/`solimp` overrides and optional activation
    /// margin (`>= 0`, finite) for registered tendon `index`.
    pub fn set_tendon_limit_params(
        &mut self,
        index: usize,
        impedance: ConstraintImpedance,
        margin: f64,
    ) -> Result<(), RoboticsWorldError> {
        if index >= self.tendons.len() {
            return Err(RoboticsWorldError::Invalid(
                "tendon limit params index out of range",
            ));
        }
        impedance.validate()?;
        if !(margin.is_finite() && margin >= 0.0) {
            return Err(RoboticsWorldError::Invalid(
                "tendon limit margin must be finite and >= 0",
            ));
        }
        self.tendon_limit_impedances[index] = impedance;
        self.tendon_limit_margins[index] = margin;
        Ok(())
    }

    /// Set per-tendon dry `frictionloss` `solref`/`solimp` overrides for registered tendon `index`.
    pub fn set_tendon_friction_impedance(
        &mut self,
        index: usize,
        impedance: ConstraintImpedance,
    ) -> Result<(), RoboticsWorldError> {
        if index >= self.tendons.len() {
            return Err(RoboticsWorldError::Invalid(
                "tendon friction impedance index out of range",
            ));
        }
        impedance.validate()?;
        self.tendon_friction_impedances[index] = impedance;
        Ok(())
    }

    /// Set per-equality `solref`/`solimp` overrides for registered equality constraint `index`.
    pub fn set_equality_impedance(
        &mut self,
        index: usize,
        impedance: ConstraintImpedance,
    ) -> Result<(), RoboticsWorldError> {
        if index >= self.equality_impedances.len() {
            return Err(RoboticsWorldError::Invalid(
                "equality impedance index out of range",
            ));
        }
        impedance.validate()?;
        self.equality_impedances[index] = impedance;
        Ok(())
    }

    /// Borrow the underlying articulated forest model.
    #[must_use]
    pub fn model(&self) -> &Arc<ArticulatedModel> {
        &self.model
    }

    /// Atomically replace the underlying [`ArticulatedModel`] with a parameter-updated
    /// model that preserves exact link count, tree topology, and per-link joint kinds
    /// (for system identification, domain randomization, and online inertia updates).
    ///
    /// Recomputes reference diagonal inverse inertia weights (`invweight0`) at the
    /// current `qpos` and refuses any structural topology mismatch without mutating state.
    pub fn replace_model_preserving_topology(
        &mut self,
        new_model: Arc<ArticulatedModel>,
    ) -> Result<(), RoboticsWorldError> {
        if new_model.link_count() != self.model.link_count()
            || new_model.qpos_count() != self.model.qpos_count()
            || new_model.dof_count() != self.model.dof_count()
        {
            return Err(RoboticsWorldError::Invalid(
                "replacement model dimensions do not match existing ArticulatedModel",
            ));
        }
        for (old_link, new_link) in self.model.links().iter().zip(new_model.links().iter()) {
            if old_link.parent() != new_link.parent()
                || old_link.joint().kind() != new_link.joint().kind()
            {
                return Err(RoboticsWorldError::Invalid(
                    "replacement model changes link parent topology or joint kind",
                ));
            }
        }
        let nv = new_model.dof_count();
        let init_rows = match self.config.solver_lane {
            RoboticsSolverLane::PrimalCoupledCones { .. }
            | RoboticsSolverLane::DualCoupledCones { .. } => 0,
            RoboticsSolverLane::DualScalarBox => {
                DEFAULT_INITIAL_CONSTRAINT_ROWS.min(self.config.max_constraint_rows)
            }
        };
        let byte_budget = self
            .config
            .max_constraint_rows
            .checked_mul(self.config.max_constraint_rows)
            .and_then(|sq| sq.checked_mul(2 * core::mem::size_of::<f64>()))
            .ok_or(RoboticsWorldError::Invalid(
                "max_constraint_rows dual matrix byte size overflow",
            ))?;
        let next_metric_ws = DiscreteMetricWorkspace::with_budget(
            &new_model,
            init_rows,
            byte_budget,
            nv <= 256,
        )
        .map_err(RoboticsWorldError::DiscreteMetric)?;
        let next_imp_mass = TreeSparseMatrix::new(next_metric_ws.pattern());
        let next_imp_factor = TreeSparseFactor::new(next_metric_ws.pattern());
        let next_invweight0 = compute_invweight0(
            &new_model,
            BaseState::stationary(Se3::identity()),
            &self.qpos,
        )
        .map_err(RoboticsWorldError::ComFrame)?;
        self.art_ws = ArticulatedWorkspace::new(&new_model);
        self.com_ws = ComFrameWorkspace::new(&new_model);
        self.metric_ws = next_metric_ws;
        self.imp_mass = next_imp_mass;
        self.imp_factor = next_imp_factor;
        self.sensor_cache = SensorEvalCache::new(&new_model);
        self.fluid_ws = None;
        self.unsym_ws = None;
        self.prepared = None;
        self.model = new_model;
        self.invweight0 = next_invweight0;
        Ok(())
    }

    /// Update the live world-frame gravity acceleration `[gx, gy, gz]` `[m/s²]`
    /// without rebuilding workspaces, invalidating any staged split-step cache.
    ///
    /// # Errors
    /// Refuses any non-finite gravity component.
    pub fn set_gravity(&mut self, gravity_world: [f64; 3]) -> Result<(), RoboticsWorldError> {
        if !gravity_world.iter().all(|g| g.is_finite()) {
            return Err(RoboticsWorldError::Invalid(
                "gravity_world components must all be finite",
            ));
        }
        let prev = self.config.gravity_world;
        self.config.gravity_world = gravity_world;
        if prev != gravity_world {
            for tid in 0..self.tree_awake.len() {
                self.mark_tree_awake(tid);
            }
        }
        self.prepared = None;
        Ok(())
    }

    /// Detailed per-contact force, slip velocity, power dissipation, and stick/slip
    /// regime readback from the most recently committed substep.
    #[must_use]
    pub fn last_contacts(&self) -> &[ContactOutcome] {
        &self.last_contacts
    }

    /// Constrained dynamic-tree islands discovered on the most recently committed substep.
    #[must_use]
    pub fn last_islands(&self) -> &[ConstraintIsland] {
        &self.last_islands
    }

    /// Total realized tensile adhesive pull-off force `sum max(0, -f_n)` `[N]` from the
    /// most recently committed `PrimalCoupledCones` substep (`0.0` when non-adhesive or `DualScalarBox`).
    #[must_use]
    pub const fn last_total_adhesion_pull_n(&self) -> f64 {
        self.last_total_adhesion_pull_n
    }

    /// Borrow the reference diagonal inverse inertia weights (`InvWeight0`)
    /// precomputed at world construction (used directly by
    /// [`ImpedanceDiagMode::InvWeight0Approx`]).
    #[must_use]
    pub const fn invweight0(&self) -> &InvWeight0 {
        &self.invweight0
    }

    /// Precompute MuJoCo-class reference diagonal inverse inertia weights (`invweight0`)
    /// for every link and DoF at `qpos_ref` (defaults to the world's current `qpos`).
    pub fn compute_invweight0(
        &self,
        qpos_ref: Option<&[f64]>,
    ) -> Result<InvWeight0, RoboticsWorldError> {
        let q = qpos_ref.unwrap_or(&self.qpos);
        compute_invweight0(&self.model, BaseState::stationary(Se3::identity()), q)
            .map_err(RoboticsWorldError::ComFrame)
    }

    /// Build `SelectedBodyKinematics` for `link` at the current `(qpos, qvel)`.
    fn selected_body_kinematics(
        &mut self,
        link: usize,
    ) -> Result<SelectedBodyKinematics, RoboticsWorldError> {
        if link >= self.model.link_count() {
            return Err(RoboticsWorldError::Invalid(
                "perturb link index out of range",
            ));
        }
        let base = BaseState::stationary(Se3::identity());
        let fk = forward_kinematics_into(&self.model, base, &self.qpos, &self.qvel, &mut self.art_ws)
            .map_err(RoboticsWorldError::Articulated)?;
        let pose = fk.world_from_link[link];
        let pos = pose.translation();
        let q = *pose.rotation().as_quat();
        let com_local = self.model.links()[link].inertia().center_of_mass();
        let com_world = pose
            .transform_point(com_local)
            .map_err(|_| RoboticsWorldError::Invalid("non-finite body CoM pose"))?;
        let twist = fk.body_twist[link];
        let v_com_body = twist.linear + twist.angular.cross(com_local);
        let linvel_w = pose
            .rotation()
            .rotate(v_com_body)
            .map_err(|_| RoboticsWorldError::Invalid("non-finite body linear velocity"))?;
        let rotvel_w = pose
            .rotation()
            .rotate(twist.angular)
            .map_err(|_| RoboticsWorldError::Invalid("non-finite body angular velocity"))?;
        Ok(SelectedBodyKinematics {
            xpos: [pos.x, pos.y, pos.z],
            xquat: [q.w, q.x, q.y, q.z],
            xipos: [com_world.x, com_world.y, com_world.z],
            body_iquat: [1.0, 0.0, 0.0, 0.0],
            linvel_world: [linvel_w.x, linvel_w.y, linvel_w.z],
            rotvel_world: [rotvel_w.x, rotvel_w.y, rotvel_w.z],
        })
    }

    /// Initialize an inertia-normalized 3D interactive drag anchor ([`PerturbState`])
    /// grabbing `local_grab_point` (in `link`'s body frame) at the world's current pose.
    ///
    /// Computes exact articulated effective translational mass
    /// `local_mass = 3 / trace(J_p M^{-1} J_p^T)` and effective rotational inertia
    /// `rot_inertia = 3 / trace(J_r M^{-1} J_r^T)` using the world's `TreeSparseFactor`
    /// so drag stiffness feels uniform from 20 g mugs to 80 kg robots.
    pub fn init_perturb(
        &mut self,
        link: usize,
        local_grab_point: [f64; 3],
        mode: PerturbMode,
    ) -> Result<PerturbState, RoboticsWorldError> {
        if !local_grab_point.iter().all(|v| v.is_finite()) {
            return Err(RoboticsWorldError::Invalid(
                "local_grab_point must be finite",
            ));
        }
        let body = self.selected_body_kinematics(link)?;
        let nv = self.model.dof_count();
        if nv == 0 {
            return Ok(PerturbState::init(mode, &body, local_grab_point, 1.0, 1.0));
        }
        let base = BaseState::stationary(Se3::identity());
        com_pos_into(&self.model, base, &self.qpos, &mut self.com_ws)
            .map_err(RoboticsWorldError::ComFrame)?;
        crba_into_masked(&self.model, &self.qpos, None, &mut self.art_ws, &mut self.imp_mass)
            .map_err(RoboticsWorldError::Articulated)?;
        self.imp_factor
            .factor_into(&self.imp_mass)
            .map_err(RoboticsWorldError::Articulated)?;

        let sel_w = {
            let pose = Se3::from_parts(
                So3::try_from_quat(Quat {
                    w: body.xquat[0],
                    x: body.xquat[1],
                    y: body.xquat[2],
                    z: body.xquat[3],
                })
                .map_err(ArticulatedError::from)
                .map_err(RoboticsWorldError::Articulated)?,
                Vec3::new(body.xpos[0], body.xpos[1], body.xpos[2]),
            )
            .map_err(|_| RoboticsWorldError::Invalid("non-finite link pose"))?;
            pose.transform_point(Vec3::new(
                local_grab_point[0],
                local_grab_point[1],
                local_grab_point[2],
            ))
            .map_err(|_| RoboticsWorldError::Invalid("non-finite grab point"))?
        };
        let mut jac_ang = vec![[0.0_f64; 3]; nv];
        let mut jac_lin = vec![[0.0_f64; 3]; nv];
        let _ = com_point_jacobian_world_into(
            &self.com_ws,
            link,
            sel_w,
            &mut jac_ang,
            &mut jac_lin,
        )
        .map_err(RoboticsWorldError::ComFrame)?;

        let mut rhs = vec![0.0_f64; nv];
        let mut sol = vec![0.0_f64; nv];
        let mut trace_lin = 0.0_f64;
        let mut trace_ang = 0.0_f64;
        for axis in 0..3 {
            for d in 0..nv {
                rhs[d] = jac_lin[d][axis];
            }
            self.imp_factor
                .solve_into(&rhs, &mut sol)
                .map_err(RoboticsWorldError::Articulated)?;
            for d in 0..nv {
                trace_lin += rhs[d] * sol[d];
            }
            for d in 0..nv {
                rhs[d] = jac_ang[d][axis];
            }
            self.imp_factor
                .solve_into(&rhs, &mut sol)
                .map_err(RoboticsWorldError::Articulated)?;
            for d in 0..nv {
                trace_ang += rhs[d] * sol[d];
            }
        }
        let local_mass = effective_mass_from_inv_trace(trace_lin);
        let rot_inertia = effective_mass_from_inv_trace(trace_ang);
        Ok(PerturbState::init(
            mode,
            &body,
            local_grab_point,
            local_mass,
            rot_inertia,
        ))
    }

    /// Evaluate the inertia-normalized interactive drag wrench on `link` at the current state.
    pub fn compute_perturb_wrench(
        &mut self,
        link: usize,
        perturb: &PerturbState,
        cfg: &PerturbConfig,
    ) -> Result<PerturbWrench, RoboticsWorldError> {
        let body = self.selected_body_kinematics(link)?;
        Ok(perturb.compute_wrench(&body, cfg))
    }

    /// Evaluate the interactive drag wrench on `link` and accumulate its generalized force
    /// `J_com^T [torque_com; force]` directly into `qfrc_out` (length `nv`).
    pub fn accumulate_perturb_qfrc(
        &mut self,
        link: usize,
        perturb: &PerturbState,
        cfg: &PerturbConfig,
        qfrc_out: &mut [f64],
    ) -> Result<PerturbWrench, RoboticsWorldError> {
        let nv = self.model.dof_count();
        if qfrc_out.len() != nv {
            return Err(RoboticsWorldError::Invalid(
                "accumulate_perturb_qfrc output length mismatch with nv",
            ));
        }
        let body = self.selected_body_kinematics(link)?;
        let wrench = perturb.compute_wrench(&body, cfg);
        let base = BaseState::stationary(Se3::identity());
        com_pos_into(&self.model, base, &self.qpos, &mut self.com_ws)
            .map_err(RoboticsWorldError::ComFrame)?;
        let _ = com_apply_ft_into(
            &self.com_ws,
            link,
            Vec3::new(
                wrench.force_world_n[0],
                wrench.force_world_n[1],
                wrench.force_world_n[2],
            ),
            Vec3::new(
                wrench.torque_com_world_nm[0],
                wrench.torque_com_world_nm[1],
                wrench.torque_com_world_nm[2],
            ),
            Vec3::new(body.xipos[0], body.xipos[1], body.xipos[2]),
            qfrc_out,
        )
        .map_err(RoboticsWorldError::ComFrame)?;
        if (wrench.force_world_n.iter().any(|&v| v != 0.0)
            || wrench.torque_com_world_nm.iter().any(|&v| v != 0.0))
            && let Some(tid) = self.model.tree_id(link)
        {
            self.mark_tree_awake(tid);
        }
        Ok(wrench)
    }

    /// Apply a paused-simulation interactive 3D drag target ([`PerturbState`]) on
    /// `link` by rigidly moving its floating ancestor root body (`JointKind::Free`)
    /// via `root_new = ref * inv(child) * root_current` (MuJoCo `mjv_applyPerturbPose`),
    /// returning the updated root link index.
    ///
    /// Preserves all other trees' state and fails closed without mutating `qpos` if
    /// `link` is out of range or belongs to a fixed/pinned tree without a `Free` root.
    pub fn apply_paused_perturb_pose(
        &mut self,
        link: usize,
        perturb: &PerturbState,
    ) -> Result<usize, RoboticsWorldError> {
        if link >= self.model.link_count() {
            return Err(RoboticsWorldError::Invalid(
                "perturb link index out of range",
            ));
        }
        let mut root_link = link;
        while let Some(parent) = self.model.links()[root_link].parent() {
            root_link = parent;
        }
        if self.model.links()[root_link].joint().kind() != JointKind::Free {
            return Err(RoboticsWorldError::Invalid(
                "paused perturb pose requires an ancestor JointKind::Free root",
            ));
        }
        let Some(root_qa) = self.model.qpos_adr(root_link) else {
            return Err(RoboticsWorldError::Invalid(
                "free root link missing qpos address",
            ));
        };
        let base = BaseState::stationary(Se3::identity());
        let fk = forward_kinematics_into(&self.model, base, &self.qpos, &self.qvel, &mut self.art_ws)
            .map_err(RoboticsWorldError::Articulated)?;
        let child_se3 = fk.world_from_link[link];
        let root_se3 = fk.world_from_link[root_link];
        let se3_to_rigid = |s: Se3| -> RigidPose {
            let p = s.translation();
            let q = *s.rotation().as_quat();
            RigidPose {
                pos: [p.x, p.y, p.z],
                quat: [q.w, q.x, q.y, q.z],
            }
        };
        let com_local = self.model.links()[link].inertia().center_of_mass();
        let child_target = perturb.target_body_xpose(
            [com_local.x, com_local.y, com_local.z],
            [1.0, 0.0, 0.0, 0.0],
        );
        let root_new_rigid = paused_free_root_pose_for_child_drag(
            child_target,
            se3_to_rigid(child_se3),
            se3_to_rigid(root_se3),
        );
        let root_new_world = Se3::from_parts(
            So3::try_from_quat(Quat {
                w: root_new_rigid.quat[0],
                x: root_new_rigid.quat[1],
                y: root_new_rigid.quat[2],
                z: root_new_rigid.quat[3],
            })
            .map_err(ArticulatedError::from)
            .map_err(RoboticsWorldError::Articulated)?,
            Vec3::new(
                root_new_rigid.pos[0],
                root_new_rigid.pos[1],
                root_new_rigid.pos[2],
            ),
        )
        .map_err(|_| RoboticsWorldError::Invalid("non-finite paused perturb root pose"))?;
        let parent_zero_inv = self.model.links()[root_link]
            .parent_from_child_zero()
            .inverse()
            .map_err(|_| RoboticsWorldError::Invalid("non-invertible free root offset"))?;
        let joint_se3 = parent_zero_inv
            .compose(root_new_world)
            .map_err(|_| RoboticsWorldError::Invalid("non-finite free joint pose"))?;
        let jt = joint_se3.translation();
        let jq = *joint_se3.rotation().as_quat();
        let mut next_q = self.qpos.clone();
        next_q[root_qa] = jt.x;
        next_q[root_qa + 1] = jt.y;
        next_q[root_qa + 2] = jt.z;
        next_q[root_qa + 3] = jq.w;
        next_q[root_qa + 4] = jq.x;
        next_q[root_qa + 5] = jq.y;
        next_q[root_qa + 6] = jq.z;
        normalize_qpos_quats_into(&self.model, &mut next_q)
            .map_err(RoboticsWorldError::Articulated)?;
        let _ = forward_kinematics_into(&self.model, base, &next_q, &self.qvel, &mut self.art_ws)
            .map_err(RoboticsWorldError::Articulated)?;
        self.qpos.copy_from_slice(&next_q);
        self.qpos_next.copy_from_slice(&next_q);
        self.prepared = None;
        self.prepared_contacts_stale = true;
        self.sensor_cache.begin_step();
        if let Some(tid) = self.model.tree_id(root_link) {
            self.mark_tree_awake(tid);
        }
        Ok(root_link)
    }

    /// Receipt from the most recently committed [`RoboticsSolverLane::DualCoupledCones`]
    /// step (`None` on other lanes or before any committed step).
    #[must_use]
    pub const fn last_pgs_receipt(&self) -> Option<PgsNesterovReceipt> {
        self.last_pgs_receipt
    }

    /// Number of registered MuJoCo equality constraints.
    #[must_use]
    pub fn equality_count(&self) -> usize {
        self.equalities.constraints().len()
    }

    /// Whether registered MuJoCo equality constraint `index` is currently active (`eq_active[index]`).
    #[must_use]
    pub fn equality_active(&self, index: usize) -> Option<bool> {
        self.equalities.eq_active().get(index).copied()
    }

    pub(crate) fn equality_set(&self) -> &EqualitySet {
        &self.equalities
    }

    pub(crate) fn replace_equality_set(&mut self, set: EqualitySet) {
        self.equalities = set;
    }

    pub(crate) fn scale_qvel_in_place(&mut self, scale: f64) {
        for v in &mut self.qvel {
            *v *= scale;
        }
    }

    /// Number of registered fixed/spatial tendons.
    #[must_use]
    pub fn tendon_count(&self) -> usize {
        self.tendons.len()
    }

    /// Most recently committed tendon lengths `[m]` (one entry per registered tendon).
    #[must_use]
    pub fn last_tendon_lengths(&self) -> &[f64] {
        &self.last_tendon_lengths
    }

    /// Most recently committed tendon length velocities `[m/s]` (one entry per registered tendon).
    #[must_use]
    pub fn last_tendon_velocities(&self) -> &[f64] {
        &self.last_tendon_velocities
    }

    /// Borrow the current elastic-plastic joint spring reference state (`StateMask::PLASTIC`).
    #[must_use]
    pub const fn joint_plastic(&self) -> &JointPlasticState {
        &self.joint_plastic
    }

    /// Atomically restore elastic-plastic joint spring references from a canonical
    /// `StateMask::PLASTIC` slice. Refuses mismatched lengths, non-finite values, or
    /// non-unit ball quaternions without mutating the world.
    pub fn set_joint_plastic_slice(&mut self, values: &[f64]) -> Result<(), RoboticsWorldError> {
        self.joint_plastic
            .decode_from(&self.model, values)
            .map_err(RoboticsWorldError::Articulated)?;
        self.last_joint_plastic_return = None;
        Ok(())
    }

    /// Borrow current elastic-plastic tendon resting-length shifts (`tendon_plastic`, len `ntendon`).
    #[must_use]
    pub fn tendon_plastic(&self) -> &[f64] {
        &self.tendon_plastic
    }

    /// Atomically replace elastic-plastic tendon resting-length shifts (`len == tendons.len()`).
    pub fn set_tendon_plastic(&mut self, values: &[f64]) -> Result<(), RoboticsWorldError> {
        if values.len() != self.tendon_plastic.len() {
            return Err(RoboticsWorldError::Invalid("tendon_plastic length mismatch"));
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err(RoboticsWorldError::Invalid("tendon_plastic entries must be finite"));
        }
        self.tendon_plastic.copy_from_slice(values);
        Ok(())
    }

    /// Receipt from the most recently committed elastic-plastic joint return mapping
    /// (`None` if the model has no plastic joints or no substep has committed yet).
    #[must_use]
    pub const fn last_joint_plastic_return(&self) -> Option<PlasticReturnReceipt> {
        self.last_joint_plastic_return
    }

    /// Most recently committed net actuator generalized forces `qfrc_actuator` (length `nv`).
    #[must_use]
    pub fn last_qfrc_actuator(&self) -> &[f64] {
        &self.last_qfrc_actuator
    }

    /// Most recently recorded scalar actuator transmission lengths `actuator_pos` (`nu`).
    #[must_use]
    pub fn last_actuator_pos(&self) -> &[f64] {
        &self.last_actuator_pos
    }

    /// Most recently recorded scalar actuator transmission velocities `actuator_vel` (`nu`).
    #[must_use]
    pub fn last_actuator_vel(&self) -> &[f64] {
        &self.last_actuator_vel
    }

    /// Most recently recorded scalar actuator output forces/torques `actuator_frc` (`nu`).
    #[must_use]
    pub fn last_actuator_frc(&self) -> &[f64] {
        &self.last_actuator_frc
    }

    /// Record scalar actuator readbacks (`actuator_pos`, `actuator_vel`, `actuator_frc`,
    /// equal lengths `nu`) so `<actuatorpos>`, `<actuatorvel>`, and `<actuatorfrc>`
    /// sensors read live actuator telemetry in [`Self::evaluate_sensors`] and
    /// [`Self::record_sensor_bank`].
    pub fn set_actuator_readbacks(
        &mut self,
        pos: &[f64],
        vel: &[f64],
        frc: &[f64],
    ) -> Result<(), RoboticsWorldError> {
        if pos.len() != vel.len() || pos.len() != frc.len() {
            return Err(RoboticsWorldError::Invalid(
                "actuator readback pos/vel/frc slice lengths must match",
            ));
        }
        if pos
            .iter()
            .chain(vel.iter())
            .chain(frc.iter())
            .any(|v| !v.is_finite())
        {
            return Err(RoboticsWorldError::Invalid(
                "actuator readback pos/vel/frc must be finite",
            ));
        }
        self.last_actuator_pos.clear();
        self.last_actuator_pos.extend_from_slice(pos);
        self.last_actuator_vel.clear();
        self.last_actuator_vel.extend_from_slice(vel);
        self.last_actuator_frc.clear();
        self.last_actuator_frc.extend_from_slice(frc);
        Ok(())
    }

    /// Most recently committed solved multipliers `lambda` for active `EqualitySet` rows.
    #[must_use]
    pub fn last_eq_multipliers(&self) -> &[f64] {
        &self.last_eq_multipliers
    }

    /// Most recently committed per-link unilateral joint-limit reaction forces `[N or N·m]`.
    #[must_use]
    pub fn last_joint_limit_forces(&self) -> &[f64] {
        &self.last_joint_limit_frc
    }

    /// Most recently committed per-tendon unilateral length-limit reaction forces `[N]`.
    #[must_use]
    pub fn last_tendon_limit_forces(&self) -> &[f64] {
        &self.last_tendon_limit_frc
    }

    /// Build a [`SensorScene`] populated with every primitive [`WorldGeom`] registered
    /// in this world (`Plane`, `Sphere`, `Box`, `Capsule`, `Cylinder`, `Ellipsoid`)
    /// paired with caller-supplied `sites` and `cameras`.
    ///
    /// Returns `(scene, world_geom_to_sensor_geom)` where `world_geom_to_sensor_geom[gid]`
    /// is `Some(gid)` for every registered world geom; primitive shapes map to their analytic
    /// [`GeomShape`] and non-primitive shapes (`Hull`, `HeightField`, `ParametricSdf`,
    /// `OctreeSdf`, `TriangleMesh`) map to [`GeomShape::FrameOnly`] so frame, rangefinder,
    /// and override-backed proximity sensors stay 1:1 aligned with [`RoboticsWorld`] geom IDs.
    #[must_use]
    pub fn build_sensor_scene(
        &self,
        sites: Vec<SiteSpec>,
        cameras: Vec<CameraSpec>,
    ) -> (SensorScene, Vec<Option<usize>>) {
        let mut geoms = Vec::with_capacity(self.geoms.len());
        let mut map = Vec::with_capacity(self.geoms.len());
        for (idx, g) in self.geoms.iter().enumerate() {
            let shape = if !g.enabled {
                GeomShape::FrameOnly
            } else {
                match &g.shape {
                    WorldShape::Primitive(s) | WorldShape::PrimitiveSdf(s) => {
                        collider_to_sensor_shape(*s)
                    }
                    WorldShape::Hull(_)
                    | WorldShape::HeightField(_)
                    | WorldShape::ParametricSdf(_)
                    | WorldShape::OctreeSdf(_)
                    | WorldShape::TriangleMesh(_) => GeomShape::FrameOnly,
                }
            };
            let local_pose = match g.mocap_body {
                Some(mid) => self.mocap_poses[mid]
                    .compose(g.local_pose)
                    .unwrap_or(g.local_pose),
                None => g.local_pose,
            };
            geoms.push(GeomSpec {
                body: g.link,
                local_pose,
                shape,
            });
            map.push(Some(idx));
        }
        (
            SensorScene {
                sites,
                geoms,
                cameras,
            },
            map,
        )
    }

    /// Current simulation clock `[s]`.
    #[must_use]
    pub const fn time_s(&self) -> f64 {
        self.time_s
    }

    /// Current generalized positions `qpos`.
    #[must_use]
    pub fn qpos(&self) -> &[f64] {
        &self.qpos
    }

    /// Current generalized velocities `qvel`.
    #[must_use]
    pub fn qvel(&self) -> &[f64] {
        &self.qvel
    }

    /// Atomically reset dynamic state `(time_s, qpos, qvel)` without reallocating
    /// solver workspaces or re-registering geoms, `<pair>` overrides, `<exclude>`
    /// filters, equalities, tendons, or attached grasp welds (MuJoCo `mj_resetData`
    /// / keyframe reset; release dynamic grasps explicitly via [`Self::release_grasp`]
    /// when starting a grasp-free episode).
    ///
    /// Normalizes `Ball`/`Free` quaternions via `normalize_qpos_quats_into`,
    /// validates forward kinematics and joint limits before mutating any field,
    /// clears warmstarts, narrowphase error counters, and transient readbacks,
    /// wakes all trees, resets elastic-plastic joint/tendon yield state, and
    /// re-evaluates tendon kinematics at the reset pose. Fails atomically on
    /// invalid inputs.
    pub fn reset_state(
        &mut self,
        time_s: f64,
        qpos: &[f64],
        qvel: &[f64],
    ) -> Result<(), RoboticsWorldError> {
        if !time_s.is_finite() {
            return Err(RoboticsWorldError::Invalid("reset time_s must be finite"));
        }
        if qpos.len() != self.qpos.len() || qvel.len() != self.qvel.len() {
            return Err(RoboticsWorldError::Invalid(
                "reset qpos/qvel length mismatch with ArticulatedModel",
            ));
        }
        if !qpos.iter().all(|v| v.is_finite()) || !qvel.iter().all(|v| v.is_finite()) {
            return Err(RoboticsWorldError::Invalid(
                "reset qpos/qvel entries must be finite",
            ));
        }
        let mut q_norm = qpos.to_vec();
        normalize_qpos_quats_into(&self.model, &mut q_norm)
            .map_err(RoboticsWorldError::Articulated)?;
        let base = BaseState::stationary(Se3::identity());
        let fk = forward_kinematics_into(&self.model, base, &q_norm, qvel, &mut self.art_ws)
            .map_err(RoboticsWorldError::Articulated)?;
        let mut next_t_len = Vec::with_capacity(self.tendons.len());
        let mut next_t_vel = Vec::with_capacity(self.tendons.len());
        if !self.tendons.is_empty() {
            let kin_ref = KinematicsRef {
                world_from_link: fk.world_from_link,
                body_twist: fk.body_twist,
            };
            for (ti, tendon) in self.tendons.iter().enumerate() {
                let ev = evaluate_tendon_into(
                    &self.model,
                    base,
                    &kin_ref,
                    &q_norm,
                    qvel,
                    tendon,
                    0.0,
                    &mut self.tendon_ws[ti],
                    None,
                )
                .map_err(RoboticsWorldError::Tendon)?;
                next_t_len.push(ev.length);
                next_t_vel.push(ev.velocity);
            }
        }

        let mut next_drivetrain_states = Vec::with_capacity(self.joint_drivetrains.len());
        for dt in &self.joint_drivetrains {
            let st = dt
                .spec
                .initial_state(q_norm[dt.qpos_index], qvel[dt.dof_index])
                .map_err(RoboticsWorldError::Drivetrain)?;
            next_drivetrain_states.push(st);
        }
        let next_shared_dc_bus_state = if let Some(bus) = self.shared_dc_bus {
            Some(
                bus.spec
                    .initial_state(bus.initial_soc_fraction)
                    .map_err(RoboticsWorldError::Drivetrain)?,
            )
        } else {
            None
        };

        // All validation passed; commit atomically.
        self.time_s = time_s;
        self.qpos.copy_from_slice(&q_norm);
        self.qvel.copy_from_slice(qvel);
        self.qpos_next.copy_from_slice(&q_norm);
        self.qvel_next.copy_from_slice(qvel);
        self.qacc_last.fill(0.0);
        self.has_committed_step = false;
        self.metric_ws.reset_constraint_warmstart();
        self.prepared = None;
        self.prepared_contacts_stale = false;
        self.joint_plastic = JointPlasticState::from_model(&self.model);
        self.last_joint_plastic_return = None;
        self.tendon_plastic.fill(0.0);
        self.last_tendon_lengths = next_t_len;
        self.last_tendon_velocities = next_t_vel;
        self.last_tendon_scalar_forces.fill(0.0);
        self.tree_awake.fill(true);
        self.tree_dormant_steps.fill(0);
        self.tree_sleep_cycle.fill(-1);
        self.last_qfrc_actuator.fill(0.0);
        self.last_actuator_pos.fill(0.0);
        self.last_actuator_vel.fill(0.0);
        self.last_actuator_frc.fill(0.0);
        self.last_eq_multipliers = vec![0.0; self.equalities.active_row_count()];
        self.last_joint_limit_pos.fill(0.0);
        self.last_joint_limit_vel.fill(0.0);
        self.last_joint_limit_frc.fill(0.0);
        self.last_tendon_limit_pos.fill(0.0);
        self.last_tendon_limit_vel.fill(0.0);
        self.last_tendon_limit_frc.fill(0.0);
        self.narrowphase_error_count = 0;
        self.last_narrowphase_error = None;
        self.last_contacts.clear();
        self.last_islands.clear();
        self.last_total_adhesion_pull_n = 0.0;
        self.last_pgs_receipt = None;
        self.last_island_step_receipt = CoupledIslandStepReceipt::default();
        self.last_qfrc_fluid.fill(0.0);
        self.last_fluid_receipt = FluidAccumulationReceipt::default();
        self.ccd_warmstarts.clear();
        self.manifold_cache.clear();
        self.last_manifold_query = ManifoldQueryReceipt::default();
        self.last_manifold_commit = ManifoldCommitReceipt::default();
        self.mocap_poses.clone_from(&self.mocap_initial_poses);
        self.mocap_prev_poses.clone_from(&self.mocap_initial_poses);
        self.last_mocap_twists.fill(([0.0; 3], [0.0; 3]));
        self.drivetrain_states = next_drivetrain_states;
        self.last_drivetrain_receipts.fill(None);
        if let (Some(bus), Some(st0)) = (&mut self.shared_dc_bus, next_shared_dc_bus_state) {
            bus.state = st0;
            bus.last_receipt = None;
        }
        self.sync_mocap_equalities()?;
        self.sensor_cache.begin_step();
        Ok(())
    }

    fn geom_world_pose_with_links(
        &self,
        gid: usize,
        link_poses: &[Se3],
    ) -> Result<Se3, RoboticsWorldError> {
        resolve_geom_world_pose(&self.geoms[gid], link_poses, &self.mocap_poses)
    }

    fn sync_mocap_equalities(&mut self) -> Result<(), RoboticsWorldError> {
        for b in &self.mocap_eq_bindings {
            let pose = self.mocap_poses[b.mocap_id];
            let new_anchor = pose
                .transform_point(b.local_anchor)
                .map_err(|_| RoboticsWorldError::Invalid("non-finite mocap equality anchor"))?;
            let new_rel = match b.local_rel_rot {
                Some(lr) => Some(
                    lr.compose(pose.rotation().inverse()).map_err(|_| {
                        RoboticsWorldError::Invalid("non-finite mocap weld orientation")
                    })?,
                ),
                None => None,
            };
            self.equalities
                .update_world_target(b.equality_index, new_anchor, new_rel)
                .map_err(RoboticsWorldError::Articulated)?;
        }
        Ok(())
    }

    fn topology_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, v: u64| {
            *h ^= v;
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        };
        mix(&mut h, self.qpos.len() as u64);
        mix(&mut h, self.qvel.len() as u64);
        mix(&mut h, self.model.link_count() as u64);
        mix(&mut h, self.tree_awake.len() as u64);
        mix(&mut h, self.tendons.len() as u64);
        mix(&mut h, self.equalities.constraints().len() as u64);
        mix(&mut h, self.mocap_poses.len() as u64);
        for link in self.model.links() {
            mix(&mut h, link.parent().map_or(u64::MAX, |p| p as u64));
            let kind_tag: u64 = match link.joint().kind() {
                JointKind::Fixed => 1,
                JointKind::Revolute => 2,
                JointKind::Prismatic => 3,
                JointKind::Ball => 4,
                JointKind::Free => 5,
                JointKind::Helical => 6,
            };
            mix(&mut h, kind_tag);
            mix(&mut h, link.joint().qpos_count() as u64);
            mix(&mut h, link.joint().dof_count() as u64);
        }
        for eq in self.equalities.constraints() {
            mix(&mut h, eq.row_count() as u64);
        }
        mix(&mut h, self.joint_drivetrains.len() as u64);
        for dt in &self.joint_drivetrains {
            mix(&mut h, dt.link_index as u64);
        }
        if self.shared_dc_bus.is_some() {
            mix(&mut h, 0x5348_4442_5553_0001);
        }
        h
    }

    /// Capture a reusable [`RoboticsWorldCheckpoint`] of the complete dynamic state
    /// (`time_s`, `qpos`, `qvel`, `qacc_last`, plasticity, sleep/dormancy, grasps,
    /// equality active flags, and committed sensor/contact readbacks).
    #[must_use]
    pub fn checkpoint(&self) -> RoboticsWorldCheckpoint {
        RoboticsWorldCheckpoint {
            topology_hash: self.topology_hash(),
            nq: self.qpos.len(),
            nv: self.qvel.len(),
            nlink: self.model.link_count(),
            ntree: self.tree_awake.len(),
            ntendon: self.tendons.len(),
            neq: self.equalities.constraints().len(),
            nmocap: self.mocap_poses.len(),
            time_s: self.time_s,
            qpos: self.qpos.clone(),
            qvel: self.qvel.clone(),
            qacc_last: self.qacc_last.clone(),
            has_committed_step: self.has_committed_step,
            joint_plastic: self.joint_plastic.clone(),
            last_joint_plastic_return: self.last_joint_plastic_return,
            tendon_plastic: self.tendon_plastic.clone(),
            last_tendon_lengths: self.last_tendon_lengths.clone(),
            last_tendon_velocities: self.last_tendon_velocities.clone(),
            last_tendon_scalar_forces: self.last_tendon_scalar_forces.clone(),
            tree_awake: self.tree_awake.clone(),
            tree_dormant_steps: self.tree_dormant_steps.clone(),
            tree_sleep_cycle: self.tree_sleep_cycle.clone(),
            grasps: self.grasps.clone(),
            next_grasp_id: self.next_grasp_id,
            equality_active: self.equalities.eq_active().to_vec(),
            last_qfrc_actuator: self.last_qfrc_actuator.clone(),
            last_actuator_pos: self.last_actuator_pos.clone(),
            last_actuator_vel: self.last_actuator_vel.clone(),
            last_actuator_frc: self.last_actuator_frc.clone(),
            last_eq_multipliers: self.last_eq_multipliers.clone(),
            last_joint_limit_pos: self.last_joint_limit_pos.clone(),
            last_joint_limit_vel: self.last_joint_limit_vel.clone(),
            last_joint_limit_frc: self.last_joint_limit_frc.clone(),
            last_tendon_limit_pos: self.last_tendon_limit_pos.clone(),
            last_tendon_limit_vel: self.last_tendon_limit_vel.clone(),
            last_tendon_limit_frc: self.last_tendon_limit_frc.clone(),
            narrowphase_error_count: self.narrowphase_error_count,
            last_narrowphase_error: self.last_narrowphase_error.clone(),
            last_contacts: self.last_contacts.clone(),
            last_islands: self.last_islands.clone(),
            last_total_adhesion_pull_n: self.last_total_adhesion_pull_n,
            last_pgs_receipt: self.last_pgs_receipt,
            last_island_step_receipt: self.last_island_step_receipt,
            geom_adhesions: self
                .geoms
                .iter()
                .map(|g| g.material.map_or(0.0, |m| m.adhesion_n))
                .collect(),
            geom_frictions: self
                .geoms
                .iter()
                .map(|g| (g.friction_mu, g.material.map(|m| m.friction)))
                .collect(),
            geom_surface_vels: self.geoms.iter().map(|g| g.surface_vel).collect(),
            gravity_world: self.config.gravity_world,
            joint_actuator_frc_ranges: self.joint_actuator_frc_ranges.clone(),
            fluid_medium: self.config.fluid_medium,
            last_qfrc_fluid: self.last_qfrc_fluid.clone(),
            last_fluid_receipt: self.last_fluid_receipt,
            ccd_warmstarts: self.ccd_warmstarts.clone(),
            manifold_cache: self.manifold_cache.clone(),
            last_manifold_query: self.last_manifold_query.clone(),
            last_manifold_commit: self.last_manifold_commit.clone(),
            mocap_poses: self.mocap_poses.clone(),
            mocap_prev_poses: self.mocap_prev_poses.clone(),
            last_mocap_twists: self.last_mocap_twists.clone(),
            geom_enabled: self.geoms.iter().map(|g| g.enabled).collect(),
            link_loads: self.link_loads.clone(),
            joint_speed_limits: self.joint_speed_limits.clone(),
            drivetrain_states: self.drivetrain_states.clone(),
            drivetrain_commands: self.drivetrain_commands.clone(),
            last_drivetrain_receipts: self.last_drivetrain_receipts.clone(),
            shared_dc_bus_state: self.shared_dc_bus.map(|b| b.state),
            last_shared_dc_bus_receipt: self.shared_dc_bus.and_then(|b| b.last_receipt),
        }
    }

    /// Atomically restore dynamic state from a [`RoboticsWorldCheckpoint`].
    ///
    /// Refuses checkpoints whose kinematic/constraint topology fingerprint,
    /// dimensions, equality row counts, geom indices, or plastic layout disagree
    /// with this world without mutating live state. Under `PrimalCoupledCones`,
    /// restoring a checkpoint and replaying identical commands reproduces
    /// trajectories 0-ULP bit-identically.
    pub fn restore(
        &mut self,
        cp: &RoboticsWorldCheckpoint,
    ) -> Result<(), RoboticsWorldError> {
        let expected_eq_rows: usize = self
            .equalities
            .constraints()
            .iter()
            .zip(cp.equality_active.iter())
            .filter_map(|(eq, &active)| active.then_some(eq.row_count()))
            .sum();
        if cp.topology_hash != self.topology_hash()
            || cp.nq != self.qpos.len()
            || cp.nv != self.qvel.len()
            || cp.nlink != self.model.link_count()
            || cp.ntree != self.tree_awake.len()
            || cp.ntendon != self.tendons.len()
            || cp.neq != self.equalities.constraints().len()
            || cp.nmocap != self.mocap_poses.len()
            || cp.mocap_poses.len() != self.mocap_poses.len()
            || cp.mocap_prev_poses.len() != self.mocap_prev_poses.len()
            || cp.last_mocap_twists.len() != self.last_mocap_twists.len()
            || cp.equality_active.len() != self.equalities.constraints().len()
            || cp.last_eq_multipliers.len() != expected_eq_rows
            || cp.joint_plastic.as_slice().len() != self.joint_plastic.as_slice().len()
            || cp.grasps.iter().any(|g| g.link_a >= cp.nlink || g.link_b >= cp.nlink)
            || cp.last_contacts.iter().any(|c| {
                c.geom_a.is_some_and(|g| g >= self.geoms.len())
                    || c.geom_b.is_some_and(|g| g >= self.geoms.len())
            })
            || cp.geom_adhesions.len() > self.geoms.len()
            || cp.geom_frictions.len() > self.geoms.len()
            || cp.geom_surface_vels.len() > self.geoms.len()
            || cp.geom_enabled.len() > self.geoms.len()
            || cp.link_loads.len() != self.link_loads.len()
            || cp.joint_speed_limits.len() != self.joint_speed_limits.len()
            || cp.joint_actuator_frc_ranges.len() != self.joint_actuator_frc_ranges.len()
            || cp.drivetrain_states.len() != self.drivetrain_states.len()
            || cp.drivetrain_commands.len() != self.drivetrain_commands.len()
            || cp.last_drivetrain_receipts.len() != self.last_drivetrain_receipts.len()
            || cp.shared_dc_bus_state.is_some() != self.shared_dc_bus.is_some()
        {
            return Err(RoboticsWorldError::Invalid(
                "checkpoint dimensions or topology mismatch with RoboticsWorld",
            ));
        }
        if let (Some(bus), Some(bus_st)) = (self.shared_dc_bus, cp.shared_dc_bus_state) {
            bus.spec
                .validate_state(&bus_st)
                .map_err(RoboticsWorldError::Drivetrain)?;
        }
        for (idx, &active) in cp.equality_active.iter().enumerate() {
            self.equalities
                .set_active(idx, active)
                .map_err(RoboticsWorldError::Articulated)?;
        }
        self.time_s = cp.time_s;
        self.qpos.copy_from_slice(&cp.qpos);
        self.qvel.copy_from_slice(&cp.qvel);
        self.qpos_next.copy_from_slice(&cp.qpos);
        self.qvel_next.copy_from_slice(&cp.qvel);
        self.qacc_last.copy_from_slice(&cp.qacc_last);
        self.has_committed_step = cp.has_committed_step;
        self.joint_plastic = cp.joint_plastic.clone();
        self.last_joint_plastic_return = cp.last_joint_plastic_return;
        self.tendon_plastic.copy_from_slice(&cp.tendon_plastic);
        self.last_tendon_lengths = cp.last_tendon_lengths.clone();
        self.last_tendon_velocities = cp.last_tendon_velocities.clone();
        self.last_tendon_scalar_forces = cp.last_tendon_scalar_forces.clone();
        self.tree_awake.copy_from_slice(&cp.tree_awake);
        self.tree_dormant_steps.copy_from_slice(&cp.tree_dormant_steps);
        self.tree_sleep_cycle.copy_from_slice(&cp.tree_sleep_cycle);
        self.grasps = cp.grasps.clone();
        self.next_grasp_id = cp.next_grasp_id;
        self.last_qfrc_actuator.copy_from_slice(&cp.last_qfrc_actuator);
        self.last_actuator_pos.clear();
        self.last_actuator_pos.extend_from_slice(&cp.last_actuator_pos);
        self.last_actuator_vel.clear();
        self.last_actuator_vel.extend_from_slice(&cp.last_actuator_vel);
        self.last_actuator_frc.clear();
        self.last_actuator_frc.extend_from_slice(&cp.last_actuator_frc);
        self.last_eq_multipliers = cp.last_eq_multipliers.clone();
        self.last_joint_limit_pos.copy_from_slice(&cp.last_joint_limit_pos);
        self.last_joint_limit_vel.copy_from_slice(&cp.last_joint_limit_vel);
        self.last_joint_limit_frc.copy_from_slice(&cp.last_joint_limit_frc);
        self.last_tendon_limit_pos.copy_from_slice(&cp.last_tendon_limit_pos);
        self.last_tendon_limit_vel.copy_from_slice(&cp.last_tendon_limit_vel);
        self.last_tendon_limit_frc.copy_from_slice(&cp.last_tendon_limit_frc);
        self.narrowphase_error_count = cp.narrowphase_error_count;
        self.last_narrowphase_error = cp.last_narrowphase_error.clone();
        self.last_contacts = cp.last_contacts.clone();
        self.last_islands = cp.last_islands.clone();
        self.last_total_adhesion_pull_n = cp.last_total_adhesion_pull_n;
        self.last_pgs_receipt = cp.last_pgs_receipt;
        self.last_island_step_receipt = cp.last_island_step_receipt;
        for (gid, &(mu, mat_fric)) in cp.geom_frictions.iter().enumerate() {
            self.geoms[gid].friction_mu = mu;
            if let Some(fric) = mat_fric {
                if let Some(ref mut mat) = self.geoms[gid].material {
                    mat.friction = fric;
                } else {
                    let mut mat = self.geoms[gid].effective_material(&self.config);
                    mat.friction = fric;
                    self.geoms[gid].material = Some(mat);
                }
            } else if let Some(ref mut mat) = self.geoms[gid].material {
                let default_fric = ContactMaterial::from_sliding_mu(mu).friction;
                mat.friction = default_fric;
            }
        }
        for (gid, &adh) in cp.geom_adhesions.iter().enumerate() {
            if let Some(ref mut mat) = self.geoms[gid].material {
                mat.adhesion_n = adh;
            } else if adh > 0.0 {
                let mut mat = self.geoms[gid].effective_material(&self.config);
                mat.adhesion_n = adh;
                self.geoms[gid].material = Some(mat);
            }
        }
        for (gid, &svel) in cp.geom_surface_vels.iter().enumerate() {
            self.geoms[gid].surface_vel = svel;
        }
        for (gid, &enabled) in cp.geom_enabled.iter().enumerate() {
            self.geoms[gid].enabled = enabled;
        }
        self.static_bvh_dirty = true;
        self.link_loads.clone_from(&cp.link_loads);
        self.joint_speed_limits.clone_from(&cp.joint_speed_limits);
        self.config.gravity_world = cp.gravity_world;
        self.joint_actuator_frc_ranges
            .clone_from(&cp.joint_actuator_frc_ranges);
        self.config.fluid_medium = cp.fluid_medium;
        self.last_qfrc_fluid.copy_from_slice(&cp.last_qfrc_fluid);
        self.last_fluid_receipt = cp.last_fluid_receipt;
        self.ccd_warmstarts = cp.ccd_warmstarts.clone();
        self.manifold_cache = cp.manifold_cache.clone();
        self.last_manifold_query = cp.last_manifold_query.clone();
        self.last_manifold_commit = cp.last_manifold_commit.clone();
        self.mocap_poses.clone_from(&cp.mocap_poses);
        self.mocap_prev_poses.clone_from(&cp.mocap_prev_poses);
        self.last_mocap_twists.clone_from(&cp.last_mocap_twists);
        self.drivetrain_states.clone_from(&cp.drivetrain_states);
        self.drivetrain_commands.clone_from(&cp.drivetrain_commands);
        self.last_drivetrain_receipts
            .clone_from(&cp.last_drivetrain_receipts);
        if let (Some(bus), Some(bus_st)) = (&mut self.shared_dc_bus, cp.shared_dc_bus_state) {
            bus.state = bus_st;
            bus.last_receipt = cp.last_shared_dc_bus_receipt;
        }
        self.sync_mocap_equalities()?;
        self.metric_ws.reset_constraint_warmstart();
        self.prepared = None;
        self.prepared_contacts_stale = false;
        self.sensor_cache.begin_step();
        Ok(())
    }

    /// Per-tree awake flags (length `model.tree_count()`).
    #[must_use]
    pub fn tree_awake(&self) -> &[bool] {
        &self.tree_awake
    }

    /// Number of registered collision geoms in this world.
    #[must_use]
    pub fn geom_count(&self) -> usize {
        self.geoms.len()
    }

    /// Read-only access to registered collision geom `geom_id`.
    #[must_use]
    pub fn geom(&self, geom_id: usize) -> Option<&WorldGeom> {
        self.geoms.get(geom_id)
    }

    /// Previous-step pose of kinematic mocap body `mocap_id` (for finite-difference velocity).
    #[must_use]
    pub fn mocap_prev_pose(&self, mocap_id: usize) -> Option<Se3> {
        self.mocap_prev_poses.get(mocap_id).copied()
    }

    /// World-frame `(linear_m_s, angular_rad_s)` finite-difference velocity of kinematic
    /// mocap body `mocap_id` observed on the most recently committed physics step.
    #[must_use]
    pub fn mocap_twist(&self, mocap_id: usize) -> Option<([f64; 3], [f64; 3])> {
        self.last_mocap_twists.get(mocap_id).copied()
    }

    /// Compute the current world pose `T_world_from_link` and world-frame linear/angular
    /// velocity `(v_origin_world, omega_world)` of articulated `link` (non-mutating).
    pub fn body_pose_and_twist(
        &mut self,
        link: usize,
    ) -> Result<(Se3, Vec3, Vec3), RoboticsWorldError> {
        if link >= self.model.link_count() {
            return Err(RoboticsWorldError::Invalid(
                "body_pose_and_twist link index out of range",
            ));
        }
        let fk = forward_kinematics_into(
            &self.model,
            BaseState::stationary(Se3::identity()),
            &self.qpos,
            &self.qvel,
            &mut self.art_ws,
        )
        .map_err(RoboticsWorldError::Articulated)?;
        let pose = fk.world_from_link[link];
        let twist = fk.body_twist[link];
        let lin_w = pose
            .rotation()
            .rotate(twist.linear)
            .map_err(|_| RoboticsWorldError::Invalid("non-finite link linear velocity"))?;
        let ang_w = pose
            .rotation()
            .rotate(twist.angular)
            .map_err(|_| RoboticsWorldError::Invalid("non-finite link angular velocity"))?;
        Ok((pose, lin_w, ang_w))
    }

    /// Write every articulated link's world pose `[px, py, pz, qw, qx, qy, qz]`
    /// sequentially into `out` (`out.len() == 7 * model.link_count()`) with zero heap
    /// allocations (reusing `self.art_ws` — `R4` zero-copy render pose stream).
    pub fn write_link_poses_flat_into(&mut self, out: &mut [f64]) -> Result<(), RoboticsWorldError> {
        let expected = self.model.link_count() * 7;
        if out.len() != expected {
            return Err(RoboticsWorldError::Invalid(
                "write_link_poses_flat_into output slice length mismatch",
            ));
        }
        let fk = forward_kinematics_into(
            &self.model,
            BaseState::stationary(Se3::identity()),
            &self.qpos,
            &self.qvel,
            &mut self.art_ws,
        )
        .map_err(RoboticsWorldError::Articulated)?;
        for (li, pose) in fk.world_from_link.iter().enumerate() {
            let t = pose.translation();
            let q = *pose.rotation().as_quat();
            let base = li * 7;
            out[base] = t.x;
            out[base + 1] = t.y;
            out[base + 2] = t.z;
            out[base + 3] = q.w;
            out[base + 4] = q.x;
            out[base + 5] = q.y;
            out[base + 6] = q.z;
        }
        Ok(())
    }

    /// Owning articulated link index of `geom_id`, or `None` for static world / mocap geoms.
    #[must_use]
    pub fn geom_link(&self, geom_id: usize) -> Option<usize> {
        self.geoms.get(geom_id).and_then(|g| g.link)
    }

    /// Canonical MuJoCo body ID owning `geom_id`:
    /// - `0` for static worldbody geoms,
    /// - `1..=nlinks` for articulated links (`link_index + 1`),
    /// - `1 + nlinks + mocap_id` for kinematic mocap bodies.
    #[must_use]
    pub fn geom_body_id(&self, geom_id: usize) -> Option<u32> {
        let g = self.geoms.get(geom_id)?;
        let nlink = self.model.link_count();
        Some(match (g.link, g.mocap_body) {
            (Some(li), _) => (li + 1) as u32,
            (None, Some(mid)) => (1 + nlink + mid) as u32,
            (None, None) => 0u32,
        })
    }

    /// Number of active per-geom-pair GJK/EPA [`CcdWarmStart`] entries cached for narrowphase
    /// temporal coherence.
    #[must_use]
    pub fn narrowphase_warmstart_count(&self) -> usize {
        self.ccd_warmstarts.len()
    }

    /// Inspect the persistent [`ContactManifoldCache`] holding minimal-rotation-transportable
    /// contact witnesses and persistence ages from the most recently committed substep.
    #[must_use]
    pub fn manifold_cache(&self) -> &ContactManifoldCache {
        &self.manifold_cache
    }

    /// Number of active persistent contact witnesses currently stored in [`Self::manifold_cache`].
    #[must_use]
    pub fn manifold_cache_len(&self) -> usize {
        self.manifold_cache.len()
    }

    /// Receipt from the most recently committed substep's [`ContactManifoldCache::query_seeds`]
    /// lookup (exact/migrated/clamped/new/evicted counts and per-contact match kinds).
    #[must_use]
    pub fn last_manifold_query_receipt(&self) -> &ManifoldQueryReceipt {
        &self.last_manifold_query
    }

    /// Receipt from the most recently committed substep's [`ContactManifoldCache::commit_next`]
    /// update (retained/evicted/exact/migrated/inserted witness counts).
    #[must_use]
    pub fn last_manifold_commit_receipt(&self) -> &ManifoldCommitReceipt {
        &self.last_manifold_commit
    }

    /// Telemetry receipt from the most recently committed substep's coupled-cone island
    /// decomposition & H3 `can_skip_qacc_smooth` audit (`island_count`, `threads_used`,
    /// `unconstrained_awake_trees`, `qacc_smooth_skipped_islands`, `skip_reason`).
    #[must_use]
    pub const fn last_island_step_receipt(&self) -> CoupledIslandStepReceipt {
        self.last_island_step_receipt
    }

    /// Characteristic linear-equivalent length weight `dof_length_m[d]` `[m]` per
    /// velocity DoF (MuJoCo `dof_length`, `1.0` for translational DoFs, body/geom
    /// radius for rotational DoFs).
    #[must_use]
    pub fn dof_lengths_m(&self) -> &[f64] {
        &self.dof_length_m
    }

    /// Circular sleeping-island link table (`tree_sleep_cycle[t] < 0` when awake;
    /// `0..ntree` pointing to the next tree in the sleeping island cycle when asleep).
    #[must_use]
    pub fn tree_sleep_cycle(&self) -> &[i32] {
        &self.tree_sleep_cycle
    }

    /// Peak combined byte usage observed in the world's cache-line-aligned
    /// [`DualArena<f64>`] step scratch buffer.
    #[must_use]
    pub fn step_arena_peak_bytes(&self) -> usize {
        self.step_scratch.step_arena.maxuse_total_bytes()
    }

    /// Most recently solved scalar generalized force per tendon (`passive + limit`).
    #[must_use]
    pub fn last_tendon_scalar_forces(&self) -> &[f64] {
        &self.last_tendon_scalar_forces
    }

    /// Registered multi-tree actuator transmission coupling edges `(tree_a, tree_b)`.
    #[must_use]
    pub fn actuator_tree_couplings(&self) -> &[(usize, usize)] {
        &self.actuator_tree_couplings
    }

    /// Replace explicit multi-tree actuator transmission edges `(tree_a, tree_b)`
    /// (for actuators whose transmission spans multiple dynamic trees, e.g., site-refsite
    /// or slider-crank couplings). Included in both wake propagation and island discovery.
    pub fn set_actuator_tree_couplings(
        &mut self,
        pairs: Vec<(usize, usize)>,
    ) -> Result<(), RoboticsWorldError> {
        let ntree = self.tree_awake.len();
        for &(ta, tb) in &pairs {
            if ta >= ntree || tb >= ntree {
                return Err(RoboticsWorldError::Invalid(
                    "actuator tree coupling index out of range",
                ));
            }
        }
        self.actuator_tree_couplings = pairs;
        Ok(())
    }

    /// Register one multi-tree actuator transmission coupling edge `(tree_a, tree_b)`.
    pub fn add_actuator_tree_coupling(
        &mut self,
        tree_a: usize,
        tree_b: usize,
    ) -> Result<(), RoboticsWorldError> {
        let ntree = self.tree_awake.len();
        if tree_a >= ntree || tree_b >= ntree {
            return Err(RoboticsWorldError::Invalid(
                "actuator tree coupling index out of range",
            ));
        }
        if tree_a != tree_b {
            let pair = if tree_a < tree_b {
                (tree_a, tree_b)
            } else {
                (tree_b, tree_a)
            };
            if !self.actuator_tree_couplings.contains(&pair) {
                self.actuator_tree_couplings.push(pair);
            }
        }
        Ok(())
    }

    fn refresh_dof_lengths_from_qpos0(&mut self) {
        let nv = self.model.dof_count();
        let v_zero = vec![0.0; nv];
        if let Ok(fk) = forward_kinematics_into(
            &self.model,
            BaseState::stationary(Se3::identity()),
            &self.qpos0,
            &v_zero,
            &mut self.art_ws,
        ) {
            self.dof_length_m = compute_dof_lengths_m(&self.model, &self.geoms, fk.world_from_link);
        }
    }

    /// Reference neutral/rest configuration `qpos0` used by [`Self::set_const`].
    #[must_use]
    pub fn qpos0(&self) -> &[f64] {
        &self.qpos0
    }

    /// Cached resting tendon lengths evaluated at `qpos0`.
    #[must_use]
    pub fn tendon_length0(&self) -> &[f64] {
        &self.tendon_length0
    }

    /// Borrow the registered collision shape of `geom_id`, if valid.
    #[must_use]
    pub fn geom_shape(&self, geom_id: usize) -> Option<&WorldShape> {
        self.geoms.get(geom_id).map(|g| &g.shape)
    }

    /// Selectively recompute derived constants for the requested [`SetConstGroupMask`]
    /// groups (`FIXED`, `KIN0`, `INERT0`, `SPRING`) without disturbing live simulation
    /// state `(time_s, qpos, qvel, tree_awake)` (matching MuJoCo `set_const`, `c5bb63c`).
    pub fn set_const(&mut self, groups: SetConstGroupMask) -> Result<(), RoboticsWorldError> {
        if groups.is_empty() {
            return Ok(());
        }
        let nv = self.model.dof_count();

        if groups.intersects(SetConstGroupMask::FIXED) {
            self.metric_ws
                .refresh_inertial_caches(&self.model)
                .map_err(RoboticsWorldError::DiscreteMetric)?;
            if self.fluid_ws.is_some() {
                self.fluid_ws = Some(
                    FluidWorkspace::for_model(&self.model).map_err(RoboticsWorldError::Fluid)?,
                );
            }
            self.tendon_trees.clear();
            for tendon in &self.tendons {
                let mut t_trees: Vec<usize> = tendon
                    .spec()
                    .touched_links()
                    .into_iter()
                    .filter_map(|li| self.model.tree_id(li))
                    .collect();
                t_trees.sort_unstable();
                t_trees.dedup();
                self.tendon_trees.push(t_trees);
            }
            self.hull_ray_bvhs.clear();
            self.static_bvh_dirty = true;
            self.prepared_contacts_stale = true;
        }

        if groups.intersects(SetConstGroupMask::KIN0) {
            let base = BaseState::stationary(Se3::identity());
            let v_zero = vec![0.0_f64; nv];
            let fk = forward_kinematics_into(
                &self.model,
                base,
                &self.qpos0,
                &v_zero,
                &mut self.art_ws,
            )
            .map_err(RoboticsWorldError::Articulated)?;
            self.dof_length_m =
                compute_dof_lengths_m(&self.model, &self.geoms, fk.world_from_link);
            if !self.tendons.is_empty() {
                let kin_ref = KinematicsRef {
                    world_from_link: fk.world_from_link,
                    body_twist: fk.body_twist,
                };
                let mut tmp_ws = TendonWorkspace::for_model(&self.model, 8);
                self.tendon_length0.clear();
                self.tendon_length0.reserve(self.tendons.len());
                for tendon in &self.tendons {
                    let ev0 = evaluate_tendon_into(
                        &self.model,
                        base,
                        &kin_ref,
                        &self.qpos0,
                        &v_zero,
                        tendon,
                        0.0,
                        &mut tmp_ws,
                        None,
                    )
                    .map_err(RoboticsWorldError::Tendon)?;
                    self.tendon_length0.push(ev0.length);
                }
            }
        }

        if groups.intersects(SetConstGroupMask::INERT0) {
            self.invweight0 = compute_invweight0(
                &self.model,
                BaseState::stationary(Se3::identity()),
                &self.qpos0,
            )
            .map_err(RoboticsWorldError::ComFrame)?;
        }

        if groups.intersects(SetConstGroupMask::SPRING) {
            self.joint_plastic = JointPlasticState::from_model(&self.model);
        }

        Ok(())
    }

    /// Update the reference configuration `qpos0` (normalizing `Ball`/`Free` quaternions)
    /// and immediately refresh `KIN0 | INERT0` derived constants without altering live state.
    pub fn set_qpos0(&mut self, qpos0: Vec<f64>) -> Result<(), RoboticsWorldError> {
        if qpos0.len() != self.model.qpos_count() {
            return Err(RoboticsWorldError::Invalid("qpos0 length mismatch"));
        }
        if qpos0.iter().any(|v| !v.is_finite()) {
            return Err(RoboticsWorldError::Invalid("qpos0 must be finite"));
        }
        let mut q_norm = qpos0;
        normalize_qpos_quats_into(&self.model, &mut q_norm)
            .map_err(RoboticsWorldError::Articulated)?;
        let prev = core::mem::replace(&mut self.qpos0, q_norm);
        if let Err(err) = self.set_const(SetConstGroupMask::KIN0 | SetConstGroupMask::INERT0) {
            self.qpos0 = prev;
            return Err(err);
        }
        Ok(())
    }

    /// Update `link`'s spatial inertia in place without running [`Self::set_const`] yet;
    /// returns the minimal [`SetConstGroupMask`] required (`FIXED | KIN0 | INERT0`) so
    /// batched domain-randomization callers can coalesce a single `set_const` call.
    pub fn set_link_mass_inertia_deferred(
        &mut self,
        link: usize,
        inertia: SpatialInertia,
    ) -> Result<SetConstGroupMask, RoboticsWorldError> {
        if link >= self.model.link_count() {
            return Err(RoboticsWorldError::Invalid("link index out of range"));
        }
        let model_mut = Arc::make_mut(&mut self.model);
        model_mut
            .set_link_inertia(link, inertia)
            .map_err(RoboticsWorldError::Articulated)?;
        if let Some(tid) = self.model.tree_id(link) {
            self.mark_tree_awake(tid);
        }
        self.prepared_contacts_stale = true;
        Ok(SetConstGroupMask::FIXED | SetConstGroupMask::KIN0 | SetConstGroupMask::INERT0)
    }

    /// Update `link`'s spatial inertia and immediately recompute `FIXED | KIN0 | INERT0`.
    pub fn set_link_mass_inertia(
        &mut self,
        link: usize,
        inertia: SpatialInertia,
    ) -> Result<(), RoboticsWorldError> {
        let mask = self.set_link_mass_inertia_deferred(link, inertia)?;
        self.set_const(mask)
    }

    /// Scale `link`'s mass by `mass_scale > 0` and CoM inertia tensor by `inertia_scale > 0`
    /// without running [`Self::set_const`] yet; returns the minimal dirty [`SetConstGroupMask`].
    pub fn scale_link_mass_inertia_deferred(
        &mut self,
        link: usize,
        mass_scale: f64,
        inertia_scale: f64,
    ) -> Result<SetConstGroupMask, RoboticsWorldError> {
        if !(mass_scale.is_finite() && mass_scale > 0.0) {
            return Err(RoboticsWorldError::Invalid(
                "mass_scale must be finite and > 0",
            ));
        }
        if !(inertia_scale.is_finite() && inertia_scale > 0.0) {
            return Err(RoboticsWorldError::Invalid(
                "inertia_scale must be finite and > 0",
            ));
        }
        let Some(cur_link) = self.model.links().get(link) else {
            return Err(RoboticsWorldError::Invalid("link index out of range"));
        };
        let cur = cur_link.inertia();
        let new_mass = cur.mass() * mass_scale;
        let mut new_im = cur.inertia_com().m;
        for entry in &mut new_im {
            *entry *= inertia_scale;
        }
        let new_inertia = SpatialInertia::new(new_mass, cur.center_of_mass(), Mat3 { m: new_im })
            .map_err(RoboticsWorldError::Articulated)?;
        self.set_link_mass_inertia_deferred(link, new_inertia)
    }

    /// Update `link`'s joint `armature` (`>= 0`) and/or viscous `damping` (`>= 0`) without
    /// running [`Self::set_const`] yet; returns `INERT0` if armature changed, else `NONE`.
    pub fn set_link_joint_armature_damping_deferred(
        &mut self,
        link: usize,
        armature: Option<f64>,
        damping: Option<f64>,
    ) -> Result<SetConstGroupMask, RoboticsWorldError> {
        let Some(cur_link) = self.model.links().get(link) else {
            return Err(RoboticsWorldError::Invalid("link index out of range"));
        };
        if cur_link.joint().dof_count() == 0 {
            return Err(RoboticsWorldError::Invalid(
                "cannot set armature or damping on a Fixed joint",
            ));
        }
        let mut dyn_p = cur_link.joint().dynamics();
        let mut mask = SetConstGroupMask::NONE;
        if let Some(arm) = armature {
            dyn_p = dyn_p
                .with_armature(arm)
                .map_err(RoboticsWorldError::Articulated)?;
            mask |= SetConstGroupMask::INERT0;
        }
        if let Some(damp) = damping {
            dyn_p = dyn_p
                .with_damping(damp)
                .map_err(RoboticsWorldError::Articulated)?;
        }
        let model_mut = Arc::make_mut(&mut self.model);
        model_mut
            .set_link_joint_dynamics(link, dyn_p)
            .map_err(RoboticsWorldError::Articulated)?;
        if let Some(tid) = self.model.tree_id(link) {
            self.mark_tree_awake(tid);
        }
        self.prepared_contacts_stale = true;
        Ok(mask)
    }

    /// Update `link`'s joint `armature` and/or `damping` and recompute `INERT0` if needed.
    pub fn set_link_joint_armature_damping(
        &mut self,
        link: usize,
        armature: Option<f64>,
        damping: Option<f64>,
    ) -> Result<(), RoboticsWorldError> {
        let mask = self.set_link_joint_armature_damping_deferred(link, armature, damping)?;
        self.set_const(mask)
    }

    /// Replace registered `geom_id`'s collision [`WorldShape`] without running
    /// [`Self::set_const`] yet; returns `FIXED | KIN0`.
    pub fn set_geom_shape_deferred(
        &mut self,
        geom_id: usize,
        shape: WorldShape,
    ) -> Result<SetConstGroupMask, RoboticsWorldError> {
        if geom_id >= self.geoms.len() {
            return Err(RoboticsWorldError::Invalid("geom_id out of range"));
        }
        match &shape {
            WorldShape::Primitive(s) | WorldShape::PrimitiveSdf(s) => {
                s.validate()
                    .map_err(|_| RoboticsWorldError::Invalid("invalid primitive collider shape"))?;
            }
            WorldShape::ParametricSdf(p) => {
                p.validate().map_err(|_| {
                    RoboticsWorldError::Invalid("invalid parametric SDF collider shape")
                })?;
            }
            WorldShape::Hull(_)
            | WorldShape::HeightField(_)
            | WorldShape::OctreeSdf(_)
            | WorldShape::TriangleMesh(_) => {}
        }
        let owner_link = self.geoms[geom_id].link;
        self.geoms[geom_id].shape = shape;
        if let Some(li) = owner_link {
            if let Some(tid) = self.model.tree_id(li) {
                self.mark_tree_awake(tid);
            }
        } else {
            for tid in 0..self.tree_awake.len() {
                self.mark_tree_awake(tid);
            }
        }
        self.static_bvh_dirty = true;
        self.prepared_contacts_stale = true;
        Ok(SetConstGroupMask::FIXED | SetConstGroupMask::KIN0)
    }

    /// Replace `geom_id`'s shape and immediately recompute `FIXED | KIN0`.
    pub fn set_geom_shape(
        &mut self,
        geom_id: usize,
        shape: WorldShape,
    ) -> Result<(), RoboticsWorldError> {
        let mask = self.set_geom_shape_deferred(geom_id, shape)?;
        self.set_const(mask)
    }

    /// Uniformly scale an analytic primitive (`Sphere`, `Capsule`, `Ellipsoid`, `Cylinder`,
    /// `Box`, or `PrimitiveSdf` thereof) by `scale > 0` without running [`Self::set_const`] yet.
    pub fn scale_geom_size_deferred(
        &mut self,
        geom_id: usize,
        scale: f64,
    ) -> Result<SetConstGroupMask, RoboticsWorldError> {
        if !(scale.is_finite() && scale > 0.0) {
            return Err(RoboticsWorldError::Invalid(
                "geom size scale must be finite and > 0",
            ));
        }
        let Some(geom) = self.geoms.get(geom_id) else {
            return Err(RoboticsWorldError::Invalid("geom_id out of range"));
        };
        let scale_prim = |s: ColliderShape| -> Result<ColliderShape, RoboticsWorldError> {
            match s {
                ColliderShape::Plane => Err(RoboticsWorldError::Invalid(
                    "cannot scale infinite Plane geom",
                )),
                ColliderShape::Sphere { radius } => Ok(ColliderShape::Sphere {
                    radius: radius * scale,
                }),
                ColliderShape::Capsule {
                    radius,
                    half_length,
                } => Ok(ColliderShape::Capsule {
                    radius: radius * scale,
                    half_length: half_length * scale,
                }),
                ColliderShape::Ellipsoid { radii } => Ok(ColliderShape::Ellipsoid {
                    radii: [radii[0] * scale, radii[1] * scale, radii[2] * scale],
                }),
                ColliderShape::Cylinder {
                    radius,
                    half_length,
                } => Ok(ColliderShape::Cylinder {
                    radius: radius * scale,
                    half_length: half_length * scale,
                }),
                ColliderShape::Box { half_extents } => Ok(ColliderShape::Box {
                    half_extents: [
                        half_extents[0] * scale,
                        half_extents[1] * scale,
                        half_extents[2] * scale,
                    ],
                }),
            }
        };
        let scaled = match geom.shape {
            WorldShape::Primitive(s) => WorldShape::Primitive(scale_prim(s)?),
            WorldShape::PrimitiveSdf(s) => WorldShape::PrimitiveSdf(scale_prim(s)?),
            _ => {
                return Err(RoboticsWorldError::Invalid(
                    "scale_geom_size only supports analytic primitive or primitive SDF geoms",
                ));
            }
        };
        self.set_geom_shape_deferred(geom_id, scaled)
    }

    /// Uniformly scale an analytic primitive geom by `scale > 0` and immediately recompute
    /// `FIXED | KIN0`.
    pub fn scale_geom_size(
        &mut self,
        geom_id: usize,
        scale: f64,
    ) -> Result<(), RoboticsWorldError> {
        let mask = self.scale_geom_size_deferred(geom_id, scale)?;
        self.set_const(mask)
    }

    /// Internal rollback helper restoring a saved `Arc<ArticulatedModel>` and geom shapes
    /// atomically when a composite domain-randomization batch fails midway.
    pub(crate) fn rollback_model_and_geom_shapes(
        &mut self,
        model: Arc<ArticulatedModel>,
        geom_shapes: Vec<WorldShape>,
    ) {
        self.model = model;
        for (g, shape) in self.geoms.iter_mut().zip(geom_shapes) {
            g.shape = shape;
        }
        let _ = self.set_const(SetConstGroupMask::ALL);
    }

    /// Apply MuJoCo `b97209e` post-sleep zeroing to every DoF of `tree_id`
    /// (`qvel`, `qvel_next`, `qacc_last`, `last_qfrc_actuator`, `last_qfrc_fluid`,
    /// and `metric_ws` cached accelerations) so sleeping trees emit exact `0.0`
    /// velocities/accelerations and zero ghost sensor spikes.
    fn zero_sleeping_tree_state(&mut self, tree_id: usize) {
        let mut tree_dofs = Vec::new();
        for (li, link) in self.model.links().iter().enumerate() {
            if self.model.tree_id(li) == Some(tree_id)
                && let Some(va) = self.model.dof_index(li)
            {
                for d in va..va + link.joint().dof_count() {
                    self.qvel[d] = 0.0;
                    self.qvel_next[d] = 0.0;
                    self.qacc_last[d] = 0.0;
                    self.last_qfrc_actuator[d] = 0.0;
                    self.last_qfrc_fluid[d] = 0.0;
                    tree_dofs.push(d);
                }
            }
        }
        self.metric_ws.zero_sleeping_dof_caches(&tree_dofs);
    }

    fn mark_tree_awake(&mut self, tree_id: usize) {
        if tree_id < self.tree_sleep_cycle.len() && self.tree_sleep_cycle[tree_id] >= 0 {
            let _ = wake_island_cycle(&mut self.tree_sleep_cycle, tree_id, -1);
            for tid in 0..self.tree_awake.len() {
                if self.tree_sleep_cycle[tid] < 0 && !self.tree_awake[tid] {
                    self.tree_awake[tid] = true;
                    self.tree_dormant_steps[tid] = 0;
                    if let Some(ref mut prep) = self.prepared
                        && tid < prep.tree_awake.len()
                        && !prep.tree_awake[tid]
                    {
                        prep.tree_awake[tid] = true;
                        self.prepared_contacts_stale = true;
                    }
                }
            }
        }
        self.tree_awake[tree_id] = true;
        self.tree_dormant_steps[tree_id] = 0;
        if tree_id < self.tree_sleep_cycle.len() {
            self.tree_sleep_cycle[tree_id] = -1;
        }
        if let Some(ref mut prep) = self.prepared
            && tree_id < prep.tree_awake.len()
            && !prep.tree_awake[tree_id]
        {
            prep.tree_awake[tree_id] = true;
            self.prepared_contacts_stale = true;
        }
    }

    /// Explicitly mark tree `tree_id` awake or asleep (waking wakes its full
    /// sleeping island cycle and resets dormancy; sleeping applies `b97209e` zeroing).
    pub fn set_tree_awake(&mut self, tree_id: usize, awake: bool) -> Result<(), RoboticsWorldError> {
        if tree_id >= self.tree_awake.len() {
            return Err(RoboticsWorldError::Invalid("tree_id out of range"));
        }
        if awake {
            self.mark_tree_awake(tree_id);
        } else {
            if self.tree_sleep_cycle[tree_id] >= 0
                && self.tree_sleep_cycle[tree_id] as usize != tree_id
            {
                let _ = wake_island_cycle(&mut self.tree_sleep_cycle, tree_id, -1);
                for tid in 0..self.tree_awake.len() {
                    if self.tree_sleep_cycle[tid] < 0 {
                        self.tree_awake[tid] = true;
                        self.tree_dormant_steps[tid] = 0;
                    }
                }
            }
            self.tree_awake[tree_id] = false;
            self.tree_sleep_cycle[tree_id] = tree_id as i32;
            self.zero_sleeping_tree_state(tree_id);
        }
        Ok(())
    }

    /// Total number of narrowphase refusals observed since construction (never silently lost).
    #[must_use]
    pub const fn narrowphase_error_count(&self) -> u64 {
        self.narrowphase_error_count
    }

    /// Diagnostic text of the most recent narrowphase refusal, if any.
    #[must_use]
    pub fn last_narrowphase_error(&self) -> Option<&str> {
        self.last_narrowphase_error.as_deref()
    }

    /// Register a collision geom (static world, mocap-attached, or link-attached) and return its index.
    pub fn add_geom(&mut self, geom: WorldGeom) -> Result<usize, RoboticsWorldError> {
        if let Some(link) = geom.link
            && link >= self.model.link_count()
        {
            return Err(RoboticsWorldError::Invalid("geom link index out of range"));
        }
        if let Some(mid) = geom.mocap_body {
            if geom.link.is_some() {
                return Err(RoboticsWorldError::Invalid(
                    "mocap geom cannot also specify a dynamic link",
                ));
            }
            if mid >= self.mocap_poses.len() {
                return Err(RoboticsWorldError::Invalid(
                    "geom mocap_body index out of range",
                ));
            }
        }
        if !geom.friction_mu.is_finite() || geom.friction_mu < 0.0 {
            return Err(RoboticsWorldError::Invalid(
                "geom friction_mu must be finite and >= 0",
            ));
        }
        if !geom.margin_m.is_finite() || geom.margin_m < 0.0 {
            return Err(RoboticsWorldError::Invalid(
                "geom margin_m must be finite and >= 0",
            ));
        }
        if let Some(mat) = geom.material
            && mat.validate().is_err()
        {
            return Err(RoboticsWorldError::Invalid("invalid geom ContactMaterial"));
        }
        if !geom.surface_vel.is_finite() {
            return Err(RoboticsWorldError::Invalid(
                "geom surface_vel must be finite",
            ));
        }
        let _ = se3_to_collider_pose(geom.local_pose)?;
        match &geom.shape {
            WorldShape::Primitive(s) | WorldShape::PrimitiveSdf(s) => {
                s.validate()
                    .map_err(|_| RoboticsWorldError::Invalid("invalid primitive collider shape"))?;
            }
            WorldShape::ParametricSdf(p) => {
                p.validate().map_err(|_| {
                    RoboticsWorldError::Invalid("invalid parametric SDF collider shape")
                })?;
            }
            WorldShape::Hull(_)
            | WorldShape::HeightField(_)
            | WorldShape::OctreeSdf(_)
            | WorldShape::TriangleMesh(_) => {}
        }
        let id = self.geoms.len();
        let is_static = geom.link.is_none() && geom.mocap_body.is_none();
        let has_dynamic_link = geom.link.is_some();
        self.geoms.push(geom);
        if is_static || self.static_bvh.is_some() {
            self.static_bvh_dirty = true;
        }
        if has_dynamic_link {
            self.refresh_dof_lengths_from_qpos0();
        }
        self.prepared_contacts_stale = true;
        Ok(id)
    }

    /// Return whether registered geom `geom_id` is currently enabled for collisions,
    /// raycasting, and distance queries.
    #[must_use]
    pub fn is_geom_enabled(&self, geom_id: usize) -> Option<bool> {
        self.geoms.get(geom_id).map(|g| g.enabled)
    }

    /// Toggle whether registered geom `geom_id` participates in collisions,
    /// raycasting, and distance queries without shifting registered geom IDs.
    ///
    /// Wakes affected trees, invalidates the cached static-world BVH when a
    /// static fixture changes, and marks any staged prepared contacts stale.
    pub fn set_geom_enabled(
        &mut self,
        geom_id: usize,
        enabled: bool,
    ) -> Result<(), RoboticsWorldError> {
        let Some(geom) = self.geoms.get_mut(geom_id) else {
            return Err(RoboticsWorldError::Invalid("geom_id out of range"));
        };
        if geom.enabled == enabled {
            return Ok(());
        }
        geom.enabled = enabled;
        let owner_link = geom.link;
        let is_static = geom.link.is_none() && geom.mocap_body.is_none();
        if is_static || !self.explicit_pairs.is_empty() {
            self.static_bvh_dirty = true;
        }
        if let Some(li) = owner_link {
            if let Some(tid) = self.model.tree_id(li) {
                self.mark_tree_awake(tid);
            }
            self.refresh_dof_lengths_from_qpos0();
        } else {
            for tid in 0..self.tree_awake.len() {
                self.mark_tree_awake(tid);
            }
        }
        self.prepared_contacts_stale = true;
        Ok(())
    }

    /// Return the current dynamic point payload attached to `link`, if any.
    #[must_use]
    pub fn link_load(&self, link: usize) -> Option<LinkPointLoad> {
        self.link_loads.get(link).copied().flatten()
    }

    /// Attach or clear a runtime dynamic point payload ([`LinkPointLoad`]) on `link`
    /// without rebuilding the articulated model (applied under world gravity at
    /// `offset_local_m` in `link`'s body frame; checkpointed for 0-ULP replay).
    pub fn set_link_load(
        &mut self,
        link: usize,
        load: Option<LinkPointLoad>,
    ) -> Result<(), RoboticsWorldError> {
        if link >= self.model.link_count() {
            return Err(RoboticsWorldError::Invalid("link_load link index out of range"));
        }
        if let Some(ref l) = load {
            l.validate()?;
        }
        self.link_loads[link] = load;
        if let Some(tid) = self.model.tree_id(link) {
            self.mark_tree_awake(tid);
        }
        Ok(())
    }

    /// Return the runtime unilateral joint speed limit `[rad/s]` or `[m/s]` on `link`, if any.
    #[must_use]
    pub fn joint_speed_limit(&self, link: usize) -> Option<f64> {
        self.joint_speed_limits.get(link).copied().flatten()
    }

    /// Set or clear a symmetric unilateral speed bound `|qvel| <= max_speed`
    /// (`max_speed > 0`, enforced in the constraint solver) on scalar joint `link`
    /// (Revolute, Prismatic, or Helical; checkpointed for 0-ULP replay).
    pub fn set_joint_speed_limit(
        &mut self,
        link: usize,
        max_speed: Option<f64>,
    ) -> Result<(), RoboticsWorldError> {
        if link >= self.model.link_count() {
            return Err(RoboticsWorldError::Invalid(
                "joint_speed_limit link index out of range",
            ));
        }
        if let Some(vmax) = max_speed {
            if !(vmax.is_finite() && vmax > 0.0) {
                return Err(RoboticsWorldError::Invalid(
                    "joint_speed_limit max_speed must be finite and > 0",
                ));
            }
            if !self.model.links()[link].joint().is_scalar() {
                return Err(RoboticsWorldError::Invalid(
                    "joint_speed_limit requires a scalar joint (Revolute, Prismatic, or Helical)",
                ));
            }
        }
        self.joint_speed_limits[link] = max_speed;
        if let Some(tid) = self.model.tree_id(link) {
            self.mark_tree_awake(tid);
        }
        Ok(())
    }

    /// Number of nodes in the cached static-world SAH [`BodyBvh`] (`0` when fewer
    /// than 8 enabled static geoms exist or before first contact detection).
    #[must_use]
    pub fn static_world_bvh_node_count(&self) -> usize {
        self.static_bvh
            .as_ref()
            .map_or(0, |cache| cache.bvh.nodes().len())
    }

    /// Return the effective 5-tuple Coulomb friction `[slide1, slide2, spin, roll1, roll2]`
    /// of registered geom `geom_id`.
    #[must_use]
    pub fn geom_friction(&self, geom_id: usize) -> Option<[f64; 5]> {
        self.geoms
            .get(geom_id)
            .map(|g| g.effective_material(&self.config).friction)
    }

    /// Update isotropic Coulomb sliding friction `mu >= 0` (`friction[0] = friction[1] = mu`)
    /// on registered `geom_id` at runtime (preserving spin/roll components, `condim`,
    /// `solref`, `solimp`, `margin_m`, and `adhesion_n`).
    ///
    /// Wakes the owning tree (or all dynamic trees for a static fixture geom) and
    /// marks any cached prepared contacts stale.
    pub fn set_geom_sliding_friction(
        &mut self,
        geom_id: usize,
        mu: f64,
    ) -> Result<(), RoboticsWorldError> {
        if !(mu.is_finite() && mu >= 0.0) {
            return Err(RoboticsWorldError::Invalid(
                "geom sliding friction mu must be finite and >= 0",
            ));
        }
        let Some(geom) = self.geoms.get_mut(geom_id) else {
            return Err(RoboticsWorldError::Invalid("geom_id out of range"));
        };
        let mut mat = geom.effective_material(&self.config);
        mat.friction[0] = mu;
        mat.friction[1] = mu;
        geom.friction_mu = mu;
        geom.material = Some(mat);
        let owner_link = geom.link;
        if let Some(li) = owner_link {
            if let Some(tid) = self.model.tree_id(li) {
                self.mark_tree_awake(tid);
            }
        } else {
            self.static_bvh_dirty = true;
            for tid in 0..self.tree_awake.len() {
                self.mark_tree_awake(tid);
            }
        }
        self.prepared_contacts_stale = true;
        Ok(())
    }

    /// Update the full 5-tuple friction `[slide1, slide2, spin, roll1, roll2]`
    /// (every entry finite and `>= 0`) on registered `geom_id` at runtime.
    pub fn set_geom_friction_tuple(
        &mut self,
        geom_id: usize,
        friction: [f64; 5],
    ) -> Result<(), RoboticsWorldError> {
        if !friction.iter().all(|v| v.is_finite() && *v >= 0.0) {
            return Err(RoboticsWorldError::Invalid(
                "geom friction tuple entries must be finite and >= 0",
            ));
        }
        let Some(geom) = self.geoms.get_mut(geom_id) else {
            return Err(RoboticsWorldError::Invalid("geom_id out of range"));
        };
        let mut mat = geom.effective_material(&self.config);
        mat.friction = friction;
        geom.friction_mu = friction[0];
        geom.material = Some(mat);
        let owner_link = geom.link;
        if let Some(li) = owner_link {
            if let Some(tid) = self.model.tree_id(li) {
                self.mark_tree_awake(tid);
            }
        } else {
            self.static_bvh_dirty = true;
            for tid in 0..self.tree_awake.len() {
                self.mark_tree_awake(tid);
            }
        }
        self.prepared_contacts_stale = true;
        Ok(())
    }

    /// Read the active translated-cone normal adhesion pull `[N]` on `geom_id`.
    #[must_use]
    pub fn geom_adhesion(&self, geom_id: usize) -> Option<f64> {
        self.geoms
            .get(geom_id)
            .map(|g| g.material.map_or(0.0, |m| m.adhesion_n))
    }

    /// Update the translated-cone normal adhesion pull `adhesion_n` `[N]` (`>= 0`)
    /// on registered `geom_id` at runtime (e.g. toggling a suction gripper on/off),
    /// waking the owning tree so release drops immediately.
    pub fn set_geom_adhesion(
        &mut self,
        geom_id: usize,
        adhesion_n: f64,
    ) -> Result<(), RoboticsWorldError> {
        if !(adhesion_n.is_finite() && adhesion_n >= 0.0) {
            return Err(RoboticsWorldError::Invalid(
                "geom adhesion_n must be finite and >= 0",
            ));
        }
        let Some(geom) = self.geoms.get_mut(geom_id) else {
            return Err(RoboticsWorldError::Invalid("geom_id out of range"));
        };
        let mut mat = geom.effective_material(&self.config);
        mat.adhesion_n = adhesion_n;
        geom.material = Some(mat);
        let owner_link = geom.link;
        if let Some(li) = owner_link {
            if let Some(tid) = self.model.tree_id(li) {
                self.mark_tree_awake(tid);
            }
        } else {
            self.static_bvh_dirty = true;
        }
        self.prepared_contacts_stale = true;
        Ok(())
    }

    /// Set the translated-cone normal adhesion pull `adhesion_n` `[N]` (`>= 0`)
    /// on every registered geom owned by `link` (backing MuJoCo `<adhesion body=.../>`),
    /// waking `link`'s tree and returning the number of updated geoms.
    pub fn set_link_adhesion(
        &mut self,
        link: usize,
        adhesion_n: f64,
    ) -> Result<usize, RoboticsWorldError> {
        if link >= self.model.link_count() {
            return Err(RoboticsWorldError::Invalid("adhesion link index out of range"));
        }
        if !(adhesion_n.is_finite() && adhesion_n >= 0.0) {
            return Err(RoboticsWorldError::Invalid(
                "link adhesion_n must be finite and >= 0",
            ));
        }
        let mut count = 0usize;
        for geom in &mut self.geoms {
            if geom.link == Some(link) {
                let mut mat = geom.effective_material(&self.config);
                mat.adhesion_n = adhesion_n;
                geom.material = Some(mat);
                count += 1;
            }
        }
        if let Some(tid) = self.model.tree_id(link) {
            self.mark_tree_awake(tid);
        }
        if count > 0 {
            self.prepared_contacts_stale = true;
        }
        Ok(count)
    }

    /// Return the configured 6D local surface velocity of registered geom `geom_id`.
    #[must_use]
    pub fn geom_surface_velocity(&self, geom_id: usize) -> Option<GeomSurfaceVelocity> {
        self.geoms.get(geom_id).map(|g| g.surface_vel)
    }

    /// Update the 6D local surface velocity of registered geom `geom_id` at runtime
    /// (e.g. conveyor belt speed or turntable angular rate).
    ///
    /// Wakes the owning tree (or all dynamic trees when activating a moving static
    /// world conveyor) and marks any cached prepared contacts stale.
    pub fn set_geom_surface_velocity(
        &mut self,
        geom_id: usize,
        surface_vel: GeomSurfaceVelocity,
    ) -> Result<(), RoboticsWorldError> {
        if !surface_vel.is_finite() {
            return Err(RoboticsWorldError::Invalid(
                "geom surface_vel must be finite",
            ));
        }
        let Some(geom) = self.geoms.get_mut(geom_id) else {
            return Err(RoboticsWorldError::Invalid("geom_id out of range"));
        };
        let changed = geom.surface_vel != surface_vel;
        geom.surface_vel = surface_vel;
        let owner_link = geom.link;
        if changed || !surface_vel.is_zero() {
            if let Some(li) = owner_link {
                if let Some(tid) = self.model.tree_id(li) {
                    self.mark_tree_awake(tid);
                }
            } else {
                for tid in 0..self.tree_awake.len() {
                    self.mark_tree_awake(tid);
                }
            }
            self.prepared_contacts_stale = true;
        }
        Ok(())
    }

    /// Register an explicit MuJoCo `<pair>` contact override between `geom_a` and `geom_b`.
    ///
    /// Bypasses `contype`/`conaffinity`, `<exclude>`, and parent-child filters for
    /// this exact geom pair and applies `pair`'s `condim`, 5-tuple friction, `solref`,
    /// `solimp`, `margin_m`, and `gap_m`.
    pub fn add_pair_override(
        &mut self,
        geom_a: usize,
        geom_b: usize,
        pair: ContactPairOverride,
    ) -> Result<(), RoboticsWorldError> {
        if geom_a >= self.geoms.len() || geom_b >= self.geoms.len() || geom_a == geom_b {
            return Err(RoboticsWorldError::Invalid(
                "pair override geom indices must be distinct and registered",
            ));
        }
        pair.validate()
            .map_err(|_| RoboticsWorldError::Invalid("invalid ContactPairOverride"))?;
        let key = if geom_a < geom_b {
            (geom_a, geom_b)
        } else {
            (geom_b, geom_a)
        };
        if self.explicit_pairs.contains_key(&key) {
            return Err(RoboticsWorldError::Invalid(
                "duplicate explicit ContactPairOverride for geom pair",
            ));
        }
        self.explicit_pairs.insert(key, pair);
        self.static_bvh_dirty = true;
        self.prepared_contacts_stale = true;
        Ok(())
    }

    /// Exclude all collision checks between `link_a` and `link_b`.
    pub fn exclude_link_pair(&mut self, link_a: usize, link_b: usize) {
        let pair = if link_a <= link_b {
            (link_a, link_b)
        } else {
            (link_b, link_a)
        };
        self.excluded_link_pairs.insert(pair);
    }

    /// Exclude all collision checks between kinematic mocap body `mocap_id` and articulated `link`.
    pub fn exclude_mocap_link_pair(&mut self, mocap_id: usize, link: usize) {
        self.excluded_mocap_link_pairs.insert((mocap_id, link));
    }

    /// Register a kinematic mocap body (`<body mocap="true">`, MuJoCo `mocap_pos`/`mocap_quat`)
    /// at `initial_pose` and return its mocap body index.
    pub fn add_mocap_body(&mut self, initial_pose: Se3) -> Result<usize, RoboticsWorldError> {
        let _ = se3_to_collider_pose(initial_pose)?;
        let id = self.mocap_poses.len();
        self.mocap_poses.push(initial_pose);
        self.mocap_prev_poses.push(initial_pose);
        self.mocap_initial_poses.push(initial_pose);
        self.last_mocap_twists.push(([0.0; 3], [0.0; 3]));
        Ok(id)
    }

    /// Number of registered kinematic mocap bodies.
    #[must_use]
    pub fn mocap_count(&self) -> usize {
        self.mocap_poses.len()
    }

    /// Read the current world pose of kinematic mocap body `mocap_id`.
    pub fn mocap_pose(&self, mocap_id: usize) -> Result<Se3, RoboticsWorldError> {
        self.mocap_poses
            .get(mocap_id)
            .copied()
            .ok_or(RoboticsWorldError::Invalid("mocap_id out of range"))
    }

    fn set_mocap_pose_inner(
        &mut self,
        mocap_id: usize,
        pose: Se3,
        snap_prev: bool,
    ) -> Result<(), RoboticsWorldError> {
        if mocap_id >= self.mocap_poses.len() {
            return Err(RoboticsWorldError::Invalid("mocap_id out of range"));
        }
        let _ = se3_to_collider_pose(pose)?;
        let mut pending: Vec<(usize, Vec3, Option<So3>)> = Vec::new();
        for b in &self.mocap_eq_bindings {
            if b.mocap_id == mocap_id {
                let new_anchor = pose
                    .transform_point(b.local_anchor)
                    .map_err(|_| RoboticsWorldError::Invalid("non-finite mocap equality anchor"))?;
                let new_rel = match b.local_rel_rot {
                    Some(lr) => Some(lr.compose(pose.rotation().inverse()).map_err(|_| {
                        RoboticsWorldError::Invalid("non-finite mocap weld orientation")
                    })?),
                    None => None,
                };
                pending.push((b.equality_index, new_anchor, new_rel));
            }
        }
        for &(eq_idx, anchor, rel) in &pending {
            self.equalities
                .update_world_target(eq_idx, anchor, rel)
                .map_err(RoboticsWorldError::Articulated)?;
        }
        let old_pose = self.mocap_poses[mocap_id];
        self.mocap_poses[mocap_id] = pose;
        if snap_prev {
            self.mocap_prev_poses[mocap_id] = pose;
            self.last_mocap_twists[mocap_id] = ([0.0; 3], [0.0; 3]);
        }
        let changed = old_pose.translation() != pose.translation()
            || old_pose.rotation().as_quat() != pose.rotation().as_quat();
        if changed {
            self.prepared_contacts_stale = true;
            for tid in 0..self.tree_awake.len() {
                self.mark_tree_awake(tid);
            }
        }
        Ok(())
    }

    /// Update the live world pose of kinematic mocap body `mocap_id` (`d->mocap_pos` /
    /// `d->mocap_quat`), updating all bound spatial equalities (`Connect`, `Weld`, `Distance`),
    /// invalidating stale prepared contacts, and waking sleeping trees if the pose changed.
    pub fn set_mocap_pose(
        &mut self,
        mocap_id: usize,
        pose: Se3,
    ) -> Result<(), RoboticsWorldError> {
        self.set_mocap_pose_inner(mocap_id, pose, false)
    }

    /// Teleport kinematic mocap body `mocap_id` to `pose` and snap its previous pose to `pose`
    /// (for episode/keyframe resets so speculative CCD does not treat the reset as high-speed motion).
    pub fn reset_mocap_pose(
        &mut self,
        mocap_id: usize,
        pose: Se3,
    ) -> Result<(), RoboticsWorldError> {
        self.set_mocap_pose_inner(mocap_id, pose, true)
    }

    /// Bind a world-anchored (`link_b == None`) spatial equality constraint (`Connect`, `Weld`,
    /// or `Distance`) to kinematic mocap body `mocap_id`, immediately synchronizing its target
    /// to `mocap_id`'s current pose.
    pub fn bind_equality_to_mocap(
        &mut self,
        equality_index: usize,
        mocap_id: usize,
        local_anchor: Vec3,
        local_rel_rot: Option<So3>,
    ) -> Result<(), RoboticsWorldError> {
        let pose = self.mocap_pose(mocap_id)?;
        let new_anchor = pose
            .transform_point(local_anchor)
            .map_err(|_| RoboticsWorldError::Invalid("non-finite mocap equality anchor"))?;
        let new_rel = match local_rel_rot {
            Some(lr) => Some(lr.compose(pose.rotation().inverse()).map_err(|_| {
                RoboticsWorldError::Invalid("non-finite mocap weld orientation")
            })?),
            None => None,
        };
        self.equalities
            .update_world_target(equality_index, new_anchor, new_rel)
            .map_err(RoboticsWorldError::Articulated)?;
        self.mocap_eq_bindings.push(MocapEqualityBinding {
            equality_index,
            mocap_id,
            local_anchor,
            local_rel_rot,
        });
        self.prepared_contacts_stale = true;
        Ok(())
    }

    /// Register a bilateral 6-DoF grasp weld between `link_a` and `link_b` at their
    /// current world pose, waking both owning trees.
    pub fn add_grasp(
        &mut self,
        link_a: usize,
        link_b: usize,
        local_point_a: Vec3,
    ) -> Result<u64, RoboticsWorldError> {
        if link_a >= self.model.link_count() || link_b >= self.model.link_count() || link_a == link_b
        {
            return Err(RoboticsWorldError::Invalid("invalid grasp link pair"));
        }
        let fk = forward_kinematics_into(
            &self.model,
            BaseState::stationary(Se3::identity()),
            &self.qpos,
            &self.qvel,
            &mut self.art_ws,
        )
        .map_err(RoboticsWorldError::Articulated)?;
        let pa = fk.world_from_link[link_a];
        let pb = fk.world_from_link[link_b];
        let world_pt = pa
            .transform_point(local_point_a)
            .map_err(|_| RoboticsWorldError::Invalid("non-finite grasp anchor"))?;
        let local_point_b = pb
            .inverse()
            .and_then(|inv| inv.transform_point(world_pt))
            .map_err(|_| RoboticsWorldError::Invalid("non-finite grasp inverse pose"))?;
        let rel_rot = pa
            .rotation()
            .inverse()
            .compose(pb.rotation())
            .map_err(|_| RoboticsWorldError::Invalid("non-finite grasp relative rotation"))?;
        let id = self.next_grasp_id;
        self.next_grasp_id += 1;
        self.grasps.push(GraspWeld {
            id,
            link_a,
            link_b,
            local_point_a,
            local_point_b,
            rel_rot_a_from_b: rel_rot,
            compliance: self.config.grasp_compliance,
        });
        for link in [link_a, link_b] {
            if let Some(tid) = self.model.tree_id(link) {
                self.mark_tree_awake(tid);
            }
        }
        Ok(id)
    }

    /// Release a previously created grasp weld (`true` if found and removed),
    /// waking both previously welded trees so released props respond immediately.
    pub fn release_grasp(&mut self, grasp_id: u64) -> bool {
        let mut released_links: Option<(usize, usize)> = None;
        for g in &self.grasps {
            if g.id == grasp_id {
                released_links = Some((g.link_a, g.link_b));
                break;
            }
        }
        let Some((la, lb)) = released_links else {
            return false;
        };
        self.grasps.retain(|g| g.id != grasp_id);
        for link in [la, lb] {
            if let Some(tid) = self.model.tree_id(link) {
                self.mark_tree_awake(tid);
            }
        }
        true
    }

    /// Register a MuJoCo-class equality constraint (`Connect`, `Weld`, `Distance`,
    /// `JointPoly`, `BodyPointNoSlip`, or `PfaffianRow`) using mass-scaled impedance
    /// (or `config.grasp_compliance` when `use_mass_scaled_impedance` is `false`).
    pub fn add_equality(
        &mut self,
        constraint: EqualityConstraint,
    ) -> Result<usize, RoboticsWorldError> {
        self.add_equality_inner(constraint, None)
    }

    /// Register a MuJoCo-class equality constraint with an explicit positive compliance `R > 0`.
    pub fn add_equality_with_compliance(
        &mut self,
        constraint: EqualityConstraint,
        compliance: f64,
    ) -> Result<usize, RoboticsWorldError> {
        if !(compliance.is_finite() && compliance > 0.0) {
            return Err(RoboticsWorldError::Invalid(
                "equality constraint compliance must be finite and > 0",
            ));
        }
        self.add_equality_inner(constraint, Some(compliance))
    }

    fn add_equality_inner(
        &mut self,
        constraint: EqualityConstraint,
        explicit_compliance: Option<f64>,
    ) -> Result<usize, RoboticsWorldError> {
        let mut next_constraints = self.equalities.constraints().to_vec();
        let mut next_active = self.equalities.eq_active().to_vec();
        let idx = next_constraints.len();
        next_constraints.push(constraint.clone());
        next_active.push(true);
        let candidate = EqualitySet::with_active(
            next_constraints,
            next_active,
            self.config.max_constraint_rows.max(64),
        )
        .map_err(RoboticsWorldError::Articulated)?;
        candidate
            .validate(&self.model)
            .map_err(RoboticsWorldError::Articulated)?;
        self.equalities = candidate;
        self.equality_compliances.push(explicit_compliance);
        self.equality_impedances.push(ConstraintImpedance::default());
        self.last_eq_multipliers = vec![0.0; self.equalities.active_row_count()];
        for tid in equality_trees(&self.model, &constraint) {
            self.mark_tree_awake(tid);
        }
        Ok(idx)
    }

    /// Toggle runtime activation (`eq_active[index]`) of a registered equality constraint.
    pub fn set_equality_active(
        &mut self,
        index: usize,
        active: bool,
    ) -> Result<(), RoboticsWorldError> {
        self.equalities
            .set_active(index, active)
            .map_err(RoboticsWorldError::Articulated)?;
        self.last_eq_multipliers = vec![0.0; self.equalities.active_row_count()];
        let c = self.equalities.constraints()[index].clone();
        for tid in equality_trees(&self.model, &c) {
            self.mark_tree_awake(tid);
        }
        Ok(())
    }

    /// Compile and register a fixed or spatial MuJoCo tendon (`TwoSided` or
    /// `PullOnlyDampedCable`, optional unilateral length limits, dry `frictionloss`,
    /// reflected `armature` inertia + Coriolis bias, and elasto-plastic `spring_yield`).
    pub fn add_tendon(&mut self, spec: TendonSpec) -> Result<usize, RoboticsWorldError> {
        let compiled =
            CompiledTendon::compile(&self.model, spec).map_err(RoboticsWorldError::Tendon)?;
        let mut ws = TendonWorkspace::for_model(&self.model, 8);
        let base = BaseState::stationary(Se3::identity());
        let fk = forward_kinematics_into(
            &self.model,
            base,
            &self.qpos,
            &self.qvel,
            &mut self.art_ws,
        )
        .map_err(RoboticsWorldError::Articulated)?;
        let kin_ref = KinematicsRef {
            world_from_link: fk.world_from_link,
            body_twist: fk.body_twist,
        };
        let ev = evaluate_tendon_into(
            &self.model,
            base,
            &kin_ref,
            &self.qpos,
            &self.qvel,
            &compiled,
            0.0,
            &mut ws,
            None,
        )
        .map_err(RoboticsWorldError::Tendon)?;
        let idx = self.tendons.len();
        let mut t_trees: Vec<usize> = compiled
            .spec()
            .touched_links()
            .into_iter()
            .filter_map(|li| self.model.tree_id(li))
            .collect();
        t_trees.sort_unstable();
        t_trees.dedup();
        self.tendons.push(compiled);
        self.tendon_limit_impedances
            .push(ConstraintImpedance::default());
        self.tendon_friction_impedances
            .push(ConstraintImpedance::default());
        self.tendon_limit_margins.push(0.0);
        self.tendon_plastic.push(0.0);
        self.tendon_ws.push(ws);
        self.tendon_trees.push(t_trees);
        self.tendon_length0.push(ev.length);
        self.last_tendon_evals.push(ev);
        self.last_tendon_lengths.push(ev.length);
        self.last_tendon_velocities.push(ev.velocity);
        self.last_tendon_scalar_forces.push(ev.force.frc_total);
        self.last_tendon_limit_pos.push(0.0);
        self.last_tendon_limit_vel.push(0.0);
        self.last_tendon_limit_frc.push(0.0);
        Ok(idx)
    }

    /// Borrow the [`TendonSpec`] of registered tendon `index`.
    #[must_use]
    pub fn tendon_spec(&self, index: usize) -> Option<&TendonSpec> {
        self.tendons.get(index).map(CompiledTendon::spec)
    }

    /// Replace the [`TendonSpec`] of registered tendon `index` in place (e.g. during
    /// system identification of tendon stiffness, damping, or dry frictionloss).
    ///
    /// # Errors
    /// Refuses out-of-range `index` or invalid tendon parameters without mutating the world.
    pub fn set_tendon_spec(
        &mut self,
        index: usize,
        spec: TendonSpec,
    ) -> Result<(), RoboticsWorldError> {
        if index >= self.tendons.len() {
            return Err(RoboticsWorldError::Invalid("tendon index out of range"));
        }
        let compiled =
            CompiledTendon::compile(&self.model, spec).map_err(RoboticsWorldError::Tendon)?;
        let mut t_trees: Vec<usize> = compiled
            .spec()
            .touched_links()
            .into_iter()
            .filter_map(|li| self.model.tree_id(li))
            .collect();
        t_trees.sort_unstable();
        t_trees.dedup();
        self.tendons[index] = compiled;
        self.tendon_trees[index] = t_trees;
        Ok(())
    }

    /// Phase 1 of a split peer substep: compute FK, run SAP broadphase +
    /// unified symmetric `collide_geom_pair` narrowphase with speculative closing
    /// margins, wake any sleeping tree touched by an awake contact, and retain
    /// the [`PreparedSubstep`] for [`Self::preview_substep`] / [`Self::finish_substep`].
    pub fn prepare_substep(
        &mut self,
        dt_s: f64,
        command: &WorldCommand,
    ) -> Result<&PreparedSubstep, RoboticsWorldError> {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(RoboticsWorldError::Invalid("dt_s must be finite and > 0"));
        }
        let nv = self.model.dof_count();
        if command.qfrc_applied.len() != nv
            || command.act_stiffness.len() != nv
            || command.act_displacement.len() != nv
            || command.act_damping.len() != nv
            || command.qfrc_act_other.len() != nv
        {
            return Err(RoboticsWorldError::Invalid("WorldCommand length mismatch"));
        }

        let fk = forward_kinematics_into(
            &self.model,
            BaseState::stationary(Se3::identity()),
            &self.qpos,
            &self.qvel,
            &mut self.art_ws,
        )
        .map_err(RoboticsWorldError::Articulated)?;
        let link_poses: Vec<Se3> = fk.world_from_link.to_vec();
        let link_twists: Vec<Twist> = fk.body_twist.to_vec();

        // Wake any sleeping tree receiving a nonzero feedforward/actuator command BEFORE
        // SAP broadphase so newly driven bodies immediately test sleeping neighbors.
        let active_wind = self.fluid_has_active_wind();
        let mut awake_next = self.tree_awake.clone();
        for (tid, awake) in awake_next.iter_mut().enumerate() {
            if !*awake && (active_wind || tree_has_active_command(&self.model, tid, command)) {
                *awake = true;
            }
        }
        let batch = self.detect_contacts_fixpoint(
            dt_s,
            &link_poses,
            &link_twists,
            &[],
            &mut awake_next,
            true,
        )?;
        self.prepared_contacts_stale = false;
        self.prepared = Some(PreparedSubstep {
            dt_s,
            link_poses,
            link_twists,
            detected_contacts: batch.contacts,
            broadphase_pairs: batch.broadphase_pairs,
            contacts_culled: batch.contacts_culled,
            speculative_ccd_contacts: batch.speculative_ccd_contacts,
            tree_awake: awake_next,
            command: command.clone(),
            detected_meta: batch.meta,
            ccd_warmstarts: batch.ccd_warmstarts,
        });
        Ok(self.prepared.as_ref().expect("just set"))
    }

    fn ensure_static_bvh(&mut self) -> Result<(), RoboticsWorldError> {
        if !self.static_bvh_dirty {
            return Ok(());
        }
        let ngeom = self.geoms.len();
        let mut enabled_static_count = 0usize;
        for g in &self.geoms {
            if g.enabled && g.link.is_none() && g.mocap_body.is_none() {
                enabled_static_count += 1;
            }
        }
        if enabled_static_count < STATIC_WORLD_BVH_MIN_GEOMS {
            self.static_bvh = None;
            self.static_bvh_dirty = false;
            return Ok(());
        }

        let mut slot_to_gid = Vec::with_capacity(enabled_static_count);
        let mut static_poses = Vec::with_capacity(enabled_static_count);
        let mut static_materials = Vec::with_capacity(enabled_static_count);
        let mut unbounded_gids = Vec::new();
        let mut gid_to_slot = vec![u32::MAX; ngeom];
        let mut entries = Vec::with_capacity(enabled_static_count);
        let mut root_contype = 0u32;
        let mut root_conaffinity = 0u32;
        let global_ov_margin = self.config.contact_margin_override_m.unwrap_or(0.0);

        for (gid, g) in self.geoms.iter().enumerate() {
            if !g.enabled || g.link.is_some() || g.mocap_body.is_some() {
                continue;
            }
            let cpose = se3_to_collider_pose(g.local_pose)?;
            let mat = g.effective_material(&self.config);
            let slot = slot_to_gid.len();
            gid_to_slot[gid] = slot as u32;
            slot_to_gid.push(gid);
            static_poses.push(cpose);
            static_materials.push(mat);
            root_contype |= g.contype;
            root_conaffinity |= g.conaffinity;

            let sap_shape = g.shape.as_sap_shape();
            let bounds = GeomLocalBounds::from_shape_in_body_frame(&sap_shape, &cpose);
            if bounds.is_infinite() {
                unbounded_gids.push(gid);
            }
            let leaf_margin = mat.margin_m.max(global_ov_margin) + mat.gap_m;
            entries.push((gid as u32, bounds, g.contype, g.conaffinity, leaf_margin));
        }

        let bvh = BodyBvh::build_from_bounds(&entries)
            .map_err(|e| RoboticsWorldError::BroadPhase(format!("static world BVH build: {e}")))?;

        let mut explicit_static_partners: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &(ga, gb) in self.explicit_pairs.keys() {
            if ga >= ngeom || gb >= ngeom || !self.geoms[ga].enabled || !self.geoms[gb].enabled {
                continue;
            }
            let a_static = gid_to_slot[ga] != u32::MAX;
            let b_static = gid_to_slot[gb] != u32::MAX;
            if a_static && !b_static {
                explicit_static_partners.entry(gb).or_default().push(ga);
            } else if b_static && !a_static {
                explicit_static_partners.entry(ga).or_default().push(gb);
            }
        }
        for partners in explicit_static_partners.values_mut() {
            partners.sort_unstable();
            partners.dedup();
        }

        self.static_bvh = Some(StaticWorldBvhCache {
            bvh,
            slot_to_gid,
            unbounded_gids,
            static_poses,
            static_materials,
            gid_to_slot,
            root_contype,
            root_conaffinity,
            explicit_static_partners,
        });
        self.static_bvh_dirty = false;
        Ok(())
    }

    fn detect_contacts_fixpoint(
        &mut self,
        dt_s: f64,
        link_poses: &[Se3],
        link_twists: &[Twist],
        extra_contacts: &[ExternalContact],
        awake_next: &mut [bool],
        record_np_errors: bool,
    ) -> Result<DetectedBatch, RoboticsWorldError> {
        let mut scratch = core::mem::take(&mut self.step_scratch);
        let res = self.detect_contacts_fixpoint_with_scratch(
            dt_s,
            link_poses,
            link_twists,
            extra_contacts,
            awake_next,
            record_np_errors,
            &mut scratch,
        );
        self.step_scratch = scratch;
        res
    }

    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn detect_contacts_fixpoint_with_scratch(
        &mut self,
        dt_s: f64,
        link_poses: &[Se3],
        link_twists: &[Twist],
        extra_contacts: &[ExternalContact],
        awake_next: &mut [bool],
        record_np_errors: bool,
        scratch: &mut WorldStepScratch,
    ) -> Result<DetectedBatch, RoboticsWorldError> {
        self.ensure_static_bvh()?;
        let static_cache_active = self.static_bvh.is_some();

        // Build per-body SAP records:
        //   body 0                  = static world
        //   body (link + 1)         = articulated link (0..nlink)
        //   body (1 + nlink + mid)  = kinematic mocap body (0..nmocap)
        let nlink = self.model.link_count();
        let nmocap = self.mocap_poses.len();
        let nb = 1 + nlink + nmocap;
        let ngeom = self.geoms.len();
        let policy = self.config.contact_mix_policy();

        let dyn_poses = &mut scratch.dyn_poses;
        let dyn_speed_bounds = &mut scratch.dyn_speed_bounds;
        let dyn_linear_steps = &mut scratch.dyn_linear_steps;
        let dyn_angular_steps = &mut scratch.dyn_angular_steps;
        let dyn_materials = &mut scratch.dyn_materials;
        let gid_to_dyn_slot = &mut scratch.gid_to_dyn_slot;
        let flat_poses = &mut scratch.flat_poses;
        let flat_speeds = &mut scratch.flat_speeds;
        let flat_lin_steps = &mut scratch.flat_lin_steps;
        let flat_ang_steps = &mut scratch.flat_ang_steps;
        let flat_materials = &mut scratch.flat_materials;
        let body_geom_lists = &mut scratch.body_geom_lists;
        let body_sap_geoms = &mut scratch.body_sap_geoms;
        dyn_poses.clear();
        dyn_speed_bounds.clear();
        dyn_linear_steps.clear();
        dyn_angular_steps.clear();
        dyn_materials.clear();
        gid_to_dyn_slot.clear();
        if static_cache_active {
            gid_to_dyn_slot.resize(ngeom, u32::MAX);
        }
        flat_poses.clear();
        flat_speeds.clear();
        flat_lin_steps.clear();
        flat_ang_steps.clear();
        flat_materials.clear();
        if body_geom_lists.len() < nb {
            body_geom_lists.resize_with(nb, Vec::new);
        }
        for list in body_geom_lists.iter_mut().take(nb) {
            list.clear();
        }
        if body_sap_geoms.len() < nb {
            body_sap_geoms.resize_with(nb, Vec::new);
        }
        for list in body_sap_geoms.iter_mut().take(nb) {
            list.clear();
        }

        for (gid, g) in self.geoms.iter().enumerate() {
            let is_static = g.link.is_none() && g.mocap_body.is_none();
            if static_cache_active && is_static {
                continue;
            }
            if !g.enabled {
                if !static_cache_active {
                    flat_poses.push(ColliderPose::IDENTITY);
                    flat_speeds.push(0.0);
                    flat_lin_steps.push([0.0; 3]);
                    flat_ang_steps.push([0.0; 3]);
                    flat_materials.push(ContactMaterial::from_sliding_mu(0.0));
                }
                continue;
            }
            let world_se3 = self.geom_world_pose_with_links(gid, link_poses)?;
            let cpose = se3_to_collider_pose(world_se3)?;
            let mat = g.effective_material(&self.config);
            let (lin_step, ang_step, v_bound) = match (g.link, g.mocap_body) {
                (None, None) => ([0.0; 3], [0.0; 3], 0.0),
                (None, Some(mid)) => {
                    let cur = self.mocap_poses[mid];
                    let prev = self.mocap_prev_poses[mid];
                    let dp = cur.translation() - prev.translation();
                    let dp_norm = det::sqrt(dp.x * dp.x + dp.y * dp.y + dp.z * dp.z);
                    let dtheta = cur
                        .rotation()
                        .compose(prev.rotation().inverse())
                        .map_or(Vec3::new(0.0, 0.0, 0.0), |r| r.log().angular);
                    let dtheta_norm = det::sqrt(
                        dtheta.x * dtheta.x + dtheta.y * dtheta.y + dtheta.z * dtheta.z,
                    );
                    if dp_norm <= 0.5 && dtheta_norm <= 1.0 && (dp_norm > 0.0 || dtheta_norm > 0.0) {
                        let r_arm = cur
                            .rotation()
                            .rotate(g.local_pose.translation())
                            .map_err(|_| {
                                RoboticsWorldError::Invalid("non-finite mocap geom offset")
                            })?;
                        let wxr = Vec3::new(
                            dtheta.y * r_arm.z - dtheta.z * r_arm.y,
                            dtheta.z * r_arm.x - dtheta.x * r_arm.z,
                            dtheta.x * r_arm.y - dtheta.y * r_arm.x,
                        );
                        let lin = Vec3::new(dp.x + wxr.x, dp.y + wxr.y, dp.z + wxr.z);
                        let lin_mag =
                            det::sqrt(lin.x * lin.x + lin.y * lin.y + lin.z * lin.z);
                        let inv_dt = 1.0 / dt_s.max(1.0e-9);
                        (
                            [lin.x, lin.y, lin.z],
                            [dtheta.x, dtheta.y, dtheta.z],
                            (lin_mag + dtheta_norm * g.shape.bounding_radius()) * inv_dt,
                        )
                    } else {
                        ([0.0; 3], [0.0; 3], 0.0)
                    }
                }
                (Some(li), _) => {
                    let tw = link_twists[li];
                    let p_loc = g.local_pose.translation();
                    // Transport link-frame velocity to geom origin: v_g = v_link + omega x p_loc.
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
                    let r_link = link_poses[li].rotation();
                    let v_world = r_link
                        .rotate(v_in_link)
                        .map_err(|_| RoboticsWorldError::Invalid("non-finite geom velocity"))?;
                    let w_world = r_link
                        .rotate(tw.angular)
                        .map_err(|_| RoboticsWorldError::Invalid("non-finite geom omega"))?;
                    let lin_speed = det::sqrt(
                        v_world.x * v_world.x + v_world.y * v_world.y + v_world.z * v_world.z,
                    );
                    let ang_speed = det::sqrt(
                        w_world.x * w_world.x + w_world.y * w_world.y + w_world.z * w_world.z,
                    );
                    (
                        [v_world.x * dt_s, v_world.y * dt_s, v_world.z * dt_s],
                        [w_world.x * dt_s, w_world.y * dt_s, w_world.z * dt_s],
                        lin_speed + ang_speed * g.shape.bounding_radius(),
                    )
                }
            };
            let disc_pad = (self.config.margin_min_m + v_bound * dt_s)
                .clamp(self.config.margin_min_m, self.config.margin_max_m);
            let ccd_pad = if self.config.enable_speculative_ccd {
                v_bound * dt_s
            } else {
                0.0
            };
            // MuJoCo `30ab43a`: global `o_margin` override must NEVER drop per-geom `gap_m`
            // in SAP broadphase (including when `o_margin == 0.0`).
            let geom_eff_margin = match (
                self.config.contact_margin_override_m,
                self.config.contact_mix_convention,
            ) {
                (Some(om), ContactMixConvention::AdditiveMuJoCo4) => 0.5 * om,
                (Some(om), ContactMixConvention::LegacyMuJoCo3) => om,
                (None, _) => mat.margin_m,
            };
            let pad = disc_pad.max(ccd_pad) + geom_eff_margin;
            let bid = match (g.link, g.mocap_body) {
                (Some(li), _) => li + 1,
                (None, Some(mid)) => 1 + nlink + mid,
                (None, None) => 0,
            };
            body_geom_lists[bid].push(gid);
            body_sap_geoms[bid].push(SapGeomInput {
                geom_id: gid as u32,
                shape: g.shape.as_sap_shape(),
                pose: cpose,
                contype: g.contype,
                conaffinity: g.conaffinity,
                margin: pad,
                gap: mat.gap_m,
            });
            if static_cache_active {
                let dslot = dyn_poses.len() as u32;
                gid_to_dyn_slot[gid] = dslot;
                dyn_poses.push(cpose);
                dyn_speed_bounds.push(v_bound);
                dyn_linear_steps.push(lin_step);
                dyn_angular_steps.push(ang_step);
                dyn_materials.push(mat);
            } else {
                flat_poses.push(cpose);
                flat_speeds.push(v_bound);
                flat_lin_steps.push(lin_step);
                flat_ang_steps.push(ang_step);
                flat_materials.push(mat);
            }
        }

        propagate_wake_fixpoint_all(
            &self.model,
            &[],
            extra_contacts,
            &self.grasps,
            &self.equalities,
            &self.tree_sleep_cycle,
            &self.actuator_tree_couplings,
            awake_next,
        );

        if let Some(ref sc) = self.static_bvh
            && let Some(&rep_gid) = sc.slot_to_gid.first()
        {
            // Represent the cached static-world BVH with a single O(1) always-colliding
            // placeholder so SapBroadPhase pairs body 0 against awake dynamic bodies
            // (SapBroadPhase skips bodies with empty `geoms`) while midphase queries
            // `sc.bvh` in O(log G_static).
            body_sap_geoms[0].push(SapGeomInput {
                geom_id: rep_gid as u32,
                shape: SapGeomShape::Plane,
                pose: ColliderPose::IDENTITY,
                contype: sc.root_contype,
                conaffinity: sc.root_conaffinity,
                margin: 0.0,
                gap: 0.0,
            });
        }

        let mut sap_bodies = Vec::with_capacity(nb);
        for bid in 0..nb {
            let (ct, ca, unbounded) = if bid == 0
                && let Some(ref sc) = self.static_bvh
            {
                (sc.root_contype, sc.root_conaffinity, !sc.unbounded_gids.is_empty())
            } else {
                let mut ct = 0u32;
                let mut ca = 0u32;
                let mut unbounded = false;
                for &gid in &body_geom_lists[bid] {
                    ct |= self.geoms[gid].contype;
                    ca |= self.geoms[gid].conaffinity;
                    if self.geoms[gid].shape.is_unbounded() {
                        unbounded = true;
                    }
                }
                (ct, ca, unbounded)
            };
            let filter_state = if bid == 0 {
                BodyFilterState::static_world(0, ct, ca)
            } else if bid <= nlink {
                let li = bid - 1;
                let parent_weld = self.model.links()[li].parent().map_or(0, |p| (p + 1) as u32);
                let is_awake = self
                    .model
                    .tree_id(li)
                    .is_none_or(|tid| awake_next[tid]);
                BodyFilterState {
                    body_id: bid as u32,
                    weld_id: bid as u32,
                    parent_weld_id: parent_weld,
                    weld_dof_count: self.model.links()[li].joint().dof_count() as u32,
                    is_mocap: false,
                    sleep_state: if is_awake {
                        FilterSleep::Awake
                    } else {
                        FilterSleep::Asleep
                    },
                    contype: ct,
                    conaffinity: ca,
                }
            } else {
                BodyFilterState::mocap(bid as u32, ct, ca)
            };
            sap_bodies.push(SapBodyInput {
                filter: filter_state,
                geoms: &body_sap_geoms[bid],
                always_colliding: bid == 0 || unbounded,
            });
        }

        let mut excludes: Vec<BodyPairExclude> = self
            .excluded_link_pairs
            .iter()
            .map(|&(a, b)| BodyPairExclude::new((a + 1) as u32, (b + 1) as u32))
            .collect();
        for &(mid, li) in &self.excluded_mocap_link_pairs {
            excludes.push(BodyPairExclude::new(
                (1 + nlink + mid) as u32,
                (li + 1) as u32,
            ));
        }
        let geom_sap_body = |g: &WorldGeom| -> u32 {
            match (g.link, g.mocap_body) {
                (Some(li), _) => (li + 1) as u32,
                (None, Some(mid)) => (1 + nlink + mid) as u32,
                (None, None) => 0,
            }
        };
        let sap_explicit_pairs: Vec<PairOverride> = self
            .explicit_pairs
            .iter()
            .enumerate()
            .filter(|&(_, (&(ga, gb), _))| self.geoms[ga].enabled && self.geoms[gb].enabled)
            .map(|(idx, (&(ga, gb), ov))| {
                let ba = geom_sap_body(&self.geoms[ga]);
                let bb = geom_sap_body(&self.geoms[gb]);
                let eff_margin = self.config.contact_margin_override_m.unwrap_or(ov.margin_m);
                PairOverride::new(ba, bb, ga as u32, gb as u32, idx as u32)
                    .with_margin(eff_margin)
                    .with_gap(ov.gap_m)
            })
            .collect();
        let filter = CollisionFilter::try_new(
            true,
            self.config.enable_sleep,
            &excludes,
            &sap_explicit_pairs,
        )
        .map_err(|e| RoboticsWorldError::BroadPhase(e.to_string()))?;

        let body_pairs = &mut scratch.body_pairs;
        body_pairs.clear();
        let mut detected = Vec::new();
        let mut detected_meta = Vec::new();
        let cp_cap = 64
            .max(self.config.dispatch.heightfield_max_contacts)
            .max(self.config.dispatch.sdf.max_contacts_per_pair);
        let cp_buf = &mut scratch.cp_buf;
        if cp_buf.len() < cp_cap {
            cp_buf.resize(
                cp_cap,
                ContactPoint {
                    position: [0.0; 3],
                    normal: [0.0, 0.0, 1.0],
                    tangent1: [1.0, 0.0, 0.0],
                    tangent2: [0.0, 1.0, 0.0],
                    distance: 0.0,
                },
            );
        }
        let spec_out = &mut scratch.spec_out;
        spec_out.clear();
        let mut pair_buckets: BTreeMap<u64, (Vec<ContactPoint>, Vec<DetectedContactMeta>)> =
            BTreeMap::new();

        // Repeat SAP + narrowphase only when contacts/grasps wake at least one new tree so
        // newly awakened bodies pick up resting static-world and sleeping-neighbor contacts
        // on the same substep. Strictly terminates because `awake_next` grows monotonically.
        loop {
            let prev_awake_count = awake_next.iter().filter(|&&a| a).count();
            self.broad_phase
                .detect_body_pairs(&sap_bodies, &filter, &mut *body_pairs)
                .map_err(|e| RoboticsWorldError::BroadPhase(format!("{e:?}")))?;
            detected.clear();
            detected_meta.clear();
            let mut pass_np_errors = 0u64;
            let mut pass_last_np_error: Option<String> = None;
            let mut pass_culled = 0usize;
            let mut pass_speculative_ccd = 0usize;
            let mut pass_warmstarts: BTreeMap<(usize, usize), CcdWarmStart> = BTreeMap::new();
            if self.config.enable_narrowphase_warmstart && self.config.enable_sleep {
                // Preserve cached warmstarts for sleeping geom pairs skipped by SAP broadphase.
                for (&(ga, gb), &ws) in &self.ccd_warmstarts {
                    if ga < ngeom && gb < ngeom {
                        let a_awake = self.geoms[ga]
                            .link
                            .and_then(|li| self.model.tree_id(li))
                            .is_some_and(|tid| awake_next[tid]);
                        let b_awake = self.geoms[gb]
                            .link
                            .and_then(|li| self.model.tree_id(li))
                            .is_some_and(|tid| awake_next[tid]);
                        if !a_awake && !b_awake && ws.valid {
                            pass_warmstarts.insert((ga, gb), ws);
                        }
                    }
                }
            }

            let np_threads = self
                .config
                .narrowphase_threads
                .clamp(1, 8)
                .min(body_pairs.len().max(1));

            let process_one_pair = |pair: CanonicalPair,
                                    narrow_scratch: &mut NarrowphaseScratch,
                                    spec_scratch: &mut SpeculativeScratch,
                                    cp_buf: &mut [ContactPoint],
                                    spec_out: &mut Vec<SpeculativeContact>,
                                    pair_buckets: &mut BTreeMap<
                u64,
                (Vec<ContactPoint>, Vec<DetectedContactMeta>),
            >,
                                    out_contacts: &mut Vec<ExternalContact>,
                                    out_meta: &mut Vec<DetectedContactMeta>,
                                    out_warmstarts: &mut Vec<((usize, usize), CcdWarmStart)>,
                                    out_culled: &mut usize,
                                    out_spec_ccd: &mut usize,
                                    out_np_errors: &mut u64,
                                    out_last_np_error: &mut Option<String>|
             -> Result<(), RoboticsWorldError> {
                let b1 = pair.hi as usize;
                let b2 = pair.lo as usize;
                let b1_is_link = b1 >= 1 && b1 <= nlink;
                let b2_is_link = b2 >= 1 && b2 <= nlink;
                let b1_is_mocap = b1 > nlink;
                let b2_is_mocap = b2 > nlink;
                let body_pair_dynamic_allowed = if b1 == b2 {
                    false
                } else if b1_is_link && b2_is_link {
                    let l1 = b1 - 1;
                    let l2 = b2 - 1;
                    let key = if l1 <= l2 { (l1, l2) } else { (l2, l1) };
                    !self.excluded_link_pairs.contains(&key)
                        && self.model.links()[l1].parent() != Some(l2)
                        && self.model.links()[l2].parent() != Some(l1)
                } else if b1_is_mocap && b2_is_link {
                    !self
                        .excluded_mocap_link_pairs
                        .contains(&(b1 - 1 - nlink, b2 - 1))
                } else if b2_is_mocap && b1_is_link {
                    !self
                        .excluded_mocap_link_pairs
                        .contains(&(b2 - 1 - nlink, b1 - 1))
                } else if !b1_is_link && !b2_is_link {
                    false
                } else {
                    true
                };

                let pose_of = |gid: usize| -> ColliderPose {
                    if let Some(ref sc) = self.static_bvh {
                        let sslot = sc.gid_to_slot.get(gid).copied().unwrap_or(u32::MAX);
                        if sslot != u32::MAX {
                            return sc.static_poses[sslot as usize];
                        }
                        dyn_poses[gid_to_dyn_slot[gid] as usize]
                    } else {
                        flat_poses[gid]
                    }
                };
                let mat_of = |gid: usize| -> ContactMaterial {
                    if let Some(ref sc) = self.static_bvh {
                        let sslot = sc.gid_to_slot.get(gid).copied().unwrap_or(u32::MAX);
                        if sslot != u32::MAX {
                            return sc.static_materials[sslot as usize];
                        }
                        dyn_materials[gid_to_dyn_slot[gid] as usize]
                    } else {
                        flat_materials[gid]
                    }
                };
                let speed_of = |gid: usize| -> f64 {
                    if let Some(ref sc) = self.static_bvh {
                        if sc.gid_to_slot.get(gid).copied().unwrap_or(u32::MAX) != u32::MAX {
                            return 0.0;
                        }
                        dyn_speed_bounds[gid_to_dyn_slot[gid] as usize]
                    } else {
                        flat_speeds[gid]
                    }
                };
                let lin_step_of = |gid: usize| -> [f64; 3] {
                    if let Some(ref sc) = self.static_bvh {
                        if sc.gid_to_slot.get(gid).copied().unwrap_or(u32::MAX) != u32::MAX {
                            return [0.0; 3];
                        }
                        dyn_linear_steps[gid_to_dyn_slot[gid] as usize]
                    } else {
                        flat_lin_steps[gid]
                    }
                };
                let ang_step_of = |gid: usize| -> [f64; 3] {
                    if let Some(ref sc) = self.static_bvh {
                        if sc.gid_to_slot.get(gid).copied().unwrap_or(u32::MAX) != u32::MAX {
                            return [0.0; 3];
                        }
                        dyn_angular_steps[gid_to_dyn_slot[gid] as usize]
                    } else {
                        flat_ang_steps[gid]
                    }
                };

                pair_buckets.clear();
                let mut bvh_candidates: Vec<usize> = Vec::new();
                let ga_slice: &[usize] = if b1 == 0
                    && b2 > 0
                    && let Some(ref sc) = self.static_bvh
                {
                    let ov_m = self.config.contact_margin_override_m.unwrap_or(0.0);
                    let nodes = sc.bvh.nodes();
                    for &gb in &body_geom_lists[b2] {
                        let geom_b = &self.geoms[gb];
                        if body_pair_dynamic_allowed {
                            let pose_b = pose_of(gb);
                            let mat_b = mat_of(gb);
                            let dyn_sweep = speed_of(gb) * dt_s;
                            let dyn_disc = (self.config.margin_min_m + dyn_sweep)
                                .clamp(self.config.margin_min_m, self.config.margin_max_m);
                            let dyn_ccd = if self.config.enable_speculative_ccd {
                                dyn_sweep
                            } else {
                                0.0
                            };
                            let dyn_reach = dyn_disc.max(dyn_ccd)
                                + mat_b.margin_m.max(ov_m)
                                + mat_b.gap_m
                                + 1.0e-5;
                            let dyn_bounds = GeomLocalBounds::from_shape_in_body_frame(
                                &geom_b.shape.as_sap_shape(),
                                &pose_b,
                            );
                            if !nodes.is_empty() {
                                let mut stack = [0u32; 64];
                                let mut sp = 1usize;
                                while sp > 0 {
                                    sp -= 1;
                                    let n = &nodes[stack[sp] as usize];
                                    if (geom_b.contype & n.conaffinity) == 0
                                        && (n.contype & geom_b.conaffinity) == 0
                                    {
                                        continue;
                                    }
                                    if !dyn_bounds.is_infinite() {
                                        let pad = dyn_reach + n.max_margin;
                                        let dx = (dyn_bounds.center[0] - n.bounds.center[0]).abs();
                                        let dy = (dyn_bounds.center[1] - n.bounds.center[1]).abs();
                                        let dz = (dyn_bounds.center[2] - n.bounds.center[2]).abs();
                                        if dx > dyn_bounds.half_extents[0]
                                            + n.bounds.half_extents[0]
                                            + pad
                                            || dy > dyn_bounds.half_extents[1]
                                                + n.bounds.half_extents[1]
                                                + pad
                                            || dz > dyn_bounds.half_extents[2]
                                                + n.bounds.half_extents[2]
                                                + pad
                                        {
                                            continue;
                                        }
                                    }
                                    if n.is_leaf() {
                                        bvh_candidates.push(sc.slot_to_gid[n.leaf_geom as usize]);
                                    } else if sp + 2 <= stack.len() {
                                        stack[sp] = n.right;
                                        stack[sp + 1] = n.left;
                                        sp += 2;
                                    } else {
                                        // Extremely deep degenerate tree: fall back safely to full scan.
                                        bvh_candidates.clear();
                                        bvh_candidates.extend_from_slice(&sc.slot_to_gid);
                                        break;
                                    }
                                }
                            }
                            bvh_candidates.extend_from_slice(&sc.unbounded_gids);
                        }
                        if let Some(partners) = sc.explicit_static_partners.get(&gb) {
                            bvh_candidates.extend_from_slice(partners);
                        }
                    }
                    bvh_candidates.sort_unstable();
                    bvh_candidates.dedup();
                    bvh_candidates.as_slice()
                } else {
                    body_geom_lists[b1].as_slice()
                };

                for (ia, &ga) in ga_slice.iter().enumerate() {
                    let geom_a = &self.geoms[ga];
                    let pose_a = pose_of(ga);
                    let mat_a = mat_of(ga);
                    let speed_a = speed_of(ga);
                    let b2_start = if b1 == b2 { ia + 1 } else { 0 };
                    for &gb in &body_geom_lists[b2][b2_start..] {
                        let geom_b = &self.geoms[gb];
                        let pair_key = if ga <= gb { (ga, gb) } else { (gb, ga) };
                        let pair_ov = self.explicit_pairs.get(&pair_key);
                        if pair_ov.is_none() {
                            if !body_pair_dynamic_allowed {
                                continue;
                            }
                            if (geom_a.contype & geom_b.conaffinity) == 0
                                && (geom_b.contype & geom_a.conaffinity) == 0
                            {
                                continue;
                            }
                        }

                        let mat_b = mat_of(gb);
                        let resolved = combine_contact_materials_with_policy(
                            &mat_a,
                            &mat_b,
                            pair_ov,
                            policy,
                        )
                        .map_err(|_| {
                            RoboticsWorldError::Invalid("failed to combine contact materials")
                        })?;

                        let pair_sweep = (speed_a + speed_of(gb)) * dt_s;
                        let disc_spec = (self.config.margin_min_m + pair_sweep)
                            .clamp(self.config.margin_min_m, self.config.margin_max_m);
                        let query_margin = if resolved.gap_m > 0.0 {
                            resolved.detection_reach_m
                        } else {
                            disc_spec.max(resolved.detection_reach_m)
                        };

                        let pose_b = pose_of(gb);
                        // O(1) bounding-sphere quick-reject for bounded shape pairs.
                        if !geom_a.shape.is_unbounded() && !geom_b.shape.is_unbounded() {
                            let ccd_reach = if self.config.enable_speculative_ccd {
                                pair_sweep
                            } else {
                                0.0
                            };
                            let reach =
                                query_margin.max(ccd_reach) + resolved.detection_reach_m + 1.0e-6;
                            let r_sum = geom_a.shape.bounding_radius()
                                + geom_b.shape.bounding_radius()
                                + reach;
                            let pa_pos = pose_a.position;
                            let pb_pos = pose_b.position;
                            let dx = pa_pos[0] - pb_pos[0];
                            let dy = pa_pos[1] - pb_pos[1];
                            let dz = pa_pos[2] - pb_pos[2];
                            if dx * dx + dy * dy + dz * dz > r_sum * r_sum {
                                continue;
                            }
                        }

                        // Static world and mocap geoms cull per `fixture_group` (or per geom
                        // when ungrouped) so floor/walls/counters/mocap pushers never starve each other.
                        let bucket_key: u64 = if !b1_is_link {
                            match geom_a.fixture_group {
                                Some(grp) => (1_u64 << 63) | (grp as u64),
                                None => ga as u64,
                            }
                        } else if !b2_is_link {
                            match geom_b.fixture_group {
                                Some(grp) => (1_u64 << 63) | (grp as u64),
                                None => gb as u64,
                            }
                        } else {
                            0
                        };

                        let query = ContactQuery::new(query_margin);
                        let pa = PosedGeom {
                            collider: geom_a.shape.as_geom_collider(),
                            pose: pose_a,
                            margin: 0.0,
                        };
                        let pb = PosedGeom {
                            collider: geom_b.shape.as_geom_collider(),
                            pose: pose_b,
                            margin: 0.0,
                        };
                        let mut pair_ws = if self.config.enable_narrowphase_warmstart {
                            self.ccd_warmstarts.get(&(ga, gb)).copied().unwrap_or_default()
                        } else {
                            CcdWarmStart::default()
                        };
                        let ws_arg = self
                            .config
                            .enable_narrowphase_warmstart
                            .then_some(&mut pair_ws);
                        match collide_geom_pair(
                            &pa,
                            &pb,
                            &query,
                            &self.config.dispatch,
                            narrow_scratch,
                            ws_arg,
                            cp_buf,
                        ) {
                            Ok(rec) => {
                                if self.config.enable_narrowphase_warmstart && pair_ws.valid {
                                    out_warmstarts.push(((ga, gb), pair_ws));
                                }
                                let mut emitted_discrete = 0usize;
                                for cp in &cp_buf[..rec.count] {
                                    // MuJoCo `gap`: contacts inside `[includemargin, detection_reach]`
                                    // are proximity-only and emit no active constraint force,
                                    // EXCEPT adhesive contacts (`adhesion_n > 0`) which attract
                                    // across the gap as normal-only (`condim = 1`) rows so
                                    // there is no phantom tangential friction across open air
                                    // (MuJoCo `engine_collision_driver.c:3202-3212`).
                                    let in_gap = resolved.gap_m > 0.0
                                        && cp.distance > resolved.includemargin_m;
                                    if in_gap && resolved.adhesion_n <= 0.0 {
                                        continue;
                                    }
                                    let mut params = resolved;
                                    if in_gap && params.adhesion_n > 0.0 {
                                        params.condim = ContactDim::Normal1;
                                    }
                                    let entry = pair_buckets.entry(bucket_key).or_default();
                                    entry.0.push(*cp);
                                    entry.1.push(DetectedContactMeta {
                                        geom_a: Some(ga),
                                        geom_b: Some(gb),
                                        params,
                                        speculative_ccd: false,
                                    });
                                    emitted_discrete += 1;
                                }
                                if emitted_discrete == 0
                                    && self.config.enable_speculative_ccd
                                    && pair_sweep > 1.0e-6
                                    && (geom_a.link.is_some() || geom_b.link.is_some())
                                    && let (Some(ca), Some(cb)) = (
                                        geom_a.shape.as_convex_geom(),
                                        geom_b.shape.as_convex_geom(),
                                    )
                                    && !(matches!(ca, ConvexGeom::Plane)
                                        && matches!(cb, ConvexGeom::Plane))
                                {
                                    let sg_a = build_speculative_geom(
                                        ga,
                                        geom_a,
                                        ca,
                                        pose_a,
                                        lin_step_of(ga),
                                        ang_step_of(ga),
                                        &self.model,
                                    );
                                    let sg_b = build_speculative_geom(
                                        gb,
                                        geom_b,
                                        cb,
                                        pose_b,
                                        lin_step_of(gb),
                                        ang_step_of(gb),
                                        &self.model,
                                    );
                                    // Zero blind spot when step travel exceeds discrete query margin.
                                    let speed_ratio = if pair_sweep > query_margin { 0.0 } else { 0.5 };
                                    let spec_cfg = SpeculativeConfig {
                                        margin: resolved.includemargin_m.max(0.0),
                                        speed_threshold_ratio: speed_ratio,
                                        condim: resolved.condim as u8,
                                        distance_mode: SpeculativeDistanceMode::GapAtStart,
                                        enable_multiccd: self.config.dispatch.convex.enable_multiccd,
                                        ..SpeculativeConfig::default()
                                    };
                                    if let Ok(srec) = speculative_advance_pair_into(
                                        &sg_a,
                                        &sg_b,
                                        &[],
                                        &excludes,
                                        &spec_cfg,
                                        spec_scratch,
                                        spec_out,
                                    ) && srec.emitted_contacts > 0
                                    {
                                        *out_spec_ccd += srec.emitted_contacts;
                                        let entry = pair_buckets.entry(bucket_key).or_default();
                                        for sc in &spec_out[..srec.emitted_contacts] {
                                            entry.0.push(sc.to_contact_point());
                                            entry.1.push(DetectedContactMeta {
                                                geom_a: Some(ga),
                                                geom_b: Some(gb),
                                                params: resolved,
                                                speculative_ccd: true,
                                            });
                                        }
                                    }
                                }
                            }
                            Err(err) => {
                                *out_np_errors += 1;
                                *out_last_np_error = Some(err.to_string());
                            }
                        }
                    }
                }

                let link_a = if b1_is_link { Some(b1 - 1) } else { None };
                let link_b = if b2_is_link { Some(b2 - 1) } else { None };
                for (bucket_cps, bucket_meta) in pair_buckets.values() {
                    if bucket_cps.is_empty() {
                        continue;
                    }
                    let cull = cull_contact_manifold(
                        bucket_cps,
                        self.config.max_contacts_per_pair,
                        self.config.manifold_dedup_tol_m,
                    )
                    .map_err(|_| RoboticsWorldError::Invalid("invalid contact manifold"))?;
                    *out_culled += cull.culled_count;
                    for idx in cull.kept_indices {
                        let cp = bucket_cps[idx];
                        let meta = bucket_meta[idx];
                        out_contacts.push(ExternalContact {
                            link_a,
                            link_b,
                            position: cp.position,
                            normal: cp.normal,
                            tangent1: cp.tangent1,
                            tangent2: cp.tangent2,
                            distance: cp.distance,
                            friction_mu: meta.params.friction[0],
                            condim: meta.params.condim,
                        });
                        out_meta.push(meta);
                    }
                }
                Ok(())
            };

            if np_threads <= 1 {
                let mut seq_ws = Vec::new();
                for &pair in body_pairs.iter() {
                    seq_ws.clear();
                    process_one_pair(
                        pair,
                        &mut self.narrow_scratch,
                        &mut self.spec_scratch,
                        &mut *cp_buf,
                        &mut *spec_out,
                        &mut pair_buckets,
                        &mut detected,
                        &mut detected_meta,
                        &mut seq_ws,
                        &mut pass_culled,
                        &mut pass_speculative_ccd,
                        &mut pass_np_errors,
                        &mut pass_last_np_error,
                    )?;
                    for (k, ws) in seq_ws.drain(..) {
                        pass_warmstarts.insert(k, ws);
                    }
                }
            } else {
                #[derive(Default)]
                struct PairSlot {
                    contacts: Vec<ExternalContact>,
                    meta: Vec<DetectedContactMeta>,
                    warmstarts: Vec<((usize, usize), CcdWarmStart)>,
                    culled: usize,
                    spec_ccd: usize,
                    np_errors: u64,
                    last_np_error: Option<String>,
                }
                let n_pairs = body_pairs.len();
                let slots: Vec<Mutex<Option<PairSlot>>> =
                    (0..n_pairs).map(|_| Mutex::new(None)).collect();
                let first_err: Mutex<Option<(usize, RoboticsWorldError)>> = Mutex::new(None);
                let pairs_ref = body_pairs.as_slice();
                let slots_ref = slots.as_slice();
                let process_ref = &process_one_pair;
                struct PairWorkerScratch {
                    narrow: NarrowphaseScratch,
                    spec: SpeculativeScratch,
                    cp_buf: Vec<ContactPoint>,
                    spec_out: Vec<SpeculativeContact>,
                    buckets: BTreeMap<u64, (Vec<ContactPoint>, Vec<DetectedContactMeta>)>,
                }
                let worker_scratches: Vec<Mutex<PairWorkerScratch>> = (0..np_threads)
                    .map(|_| {
                        Mutex::new(PairWorkerScratch {
                            narrow: NarrowphaseScratch::default(),
                            spec: SpeculativeScratch::default(),
                            cp_buf: vec![
                                ContactPoint {
                                    position: [0.0; 3],
                                    normal: [0.0, 0.0, 1.0],
                                    tangent1: [1.0, 0.0, 0.0],
                                    tangent2: [0.0, 1.0, 0.0],
                                    distance: 0.0,
                                };
                                cp_cap
                            ],
                            spec_out: Vec::with_capacity(4),
                            buckets: BTreeMap::new(),
                        })
                    })
                    .collect();
                fs_exec::parallel_for_steal(np_threads, n_pairs, |worker_id, pi| {
                    let mut ws = worker_scratches[worker_id]
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let PairWorkerScratch {
                        narrow,
                        spec,
                        cp_buf: t_cp_buf,
                        spec_out: t_spec_out,
                        buckets: t_buckets,
                    } = &mut *ws;
                    let mut slot = PairSlot::default();
                    match process_ref(
                        pairs_ref[pi],
                        narrow,
                        spec,
                        t_cp_buf,
                        t_spec_out,
                        t_buckets,
                        &mut slot.contacts,
                        &mut slot.meta,
                        &mut slot.warmstarts,
                        &mut slot.culled,
                        &mut slot.spec_ccd,
                        &mut slot.np_errors,
                        &mut slot.last_np_error,
                    ) {
                        Ok(()) => {
                            let mut g = slots_ref[pi]
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            *g = Some(slot);
                        }
                        Err(err) => {
                            let mut g = first_err
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            if g.as_ref().is_none_or(|(prev, _)| pi < *prev) {
                                *g = Some((pi, err));
                            }
                        }
                    }
                });
                if let Some((_, err)) = first_err
                    .into_inner()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                {
                    return Err(err);
                }
                // Strict 0..n_pairs canonical prefix commit -> 0-ULP bit-identical across 1..=8 threads.
                for slot_mu in slots {
                    if let Some(slot) = slot_mu
                        .into_inner()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                    {
                        detected.extend(slot.contacts);
                        detected_meta.extend(slot.meta);
                        for (k, ws) in slot.warmstarts {
                            pass_warmstarts.insert(k, ws);
                        }
                        pass_culled += slot.culled;
                        pass_speculative_ccd += slot.spec_ccd;
                        pass_np_errors += slot.np_errors;
                        if slot.last_np_error.is_some() {
                            pass_last_np_error = slot.last_np_error;
                        }
                    }
                }
            }

            // Wake any sleeping dynamic tree directly touched by a mocap geom contact.
            for (c, meta) in detected.iter().zip(detected_meta.iter()) {
                let has_mocap = meta
                    .geom_a
                    .and_then(|gid| self.geoms.get(gid))
                    .is_some_and(|g| g.mocap_body.is_some())
                    || meta
                        .geom_b
                        .and_then(|gid| self.geoms.get(gid))
                        .is_some_and(|g| g.mocap_body.is_some());
                if has_mocap {
                    if let Some(tid) = c.link_a.and_then(|li| self.model.tree_id(li)) {
                        awake_next[tid] = true;
                    }
                    if let Some(tid) = c.link_b.and_then(|li| self.model.tree_id(li)) {
                        awake_next[tid] = true;
                    }
                }
            }
            propagate_wake_fixpoint_all(
                &self.model,
                &detected,
                extra_contacts,
                &self.grasps,
                &self.equalities,
                &self.tree_sleep_cycle,
                &self.actuator_tree_couplings,
                awake_next,
            );
            if !self.config.enable_sleep
                || awake_next.iter().filter(|&&a| a).count() == prev_awake_count
            {
                if record_np_errors && pass_np_errors > 0 {
                    self.narrowphase_error_count += pass_np_errors;
                    self.last_narrowphase_error = pass_last_np_error;
                }
                return Ok(DetectedBatch {
                    contacts: detected,
                    meta: detected_meta,
                    broadphase_pairs: body_pairs.len(),
                    contacts_culled: pass_culled,
                    speculative_ccd_contacts: pass_speculative_ccd,
                    ccd_warmstarts: pass_warmstarts,
                });
            }
            for (li, body) in sap_bodies.iter_mut().skip(1).take(nlink).enumerate() {
                if self.model.tree_id(li).is_none_or(|tid| awake_next[tid]) {
                    body.filter.sleep_state = FilterSleep::Awake;
                }
            }
        }
    }

    /// Non-mutating preview of the currently prepared substep with optional extra
    /// peer contacts — returns `(qpos_next, qvel_next, report)` leaving live state untouched.
    pub fn preview_substep(
        &mut self,
        extra_contacts: &[ExternalContact],
    ) -> Result<(Vec<f64>, Vec<f64>, WorldStepReport), RoboticsWorldError> {
        let prep = self
            .prepared
            .clone()
            .ok_or(RoboticsWorldError::NoPreparedSubstep)?;
        let res = self.solve_prepared(&prep, extra_contacts, false);
        // Never leak a speculative preview's dual warmstart into the committed finish_substep,
        // even when `solve_prepared` fails mid-step.
        self.metric_ws.reset_constraint_warmstart();
        let solved = res?;
        Ok((solved.qpos_next, solved.qvel_next, solved.report))
    }

    /// Commit the currently prepared substep with caller-supplied `extra_contacts`
    /// merged alongside the internally detected contacts.
    pub fn finish_substep(
        &mut self,
        extra_contacts: &[ExternalContact],
    ) -> Result<WorldStepReport, RoboticsWorldError> {
        let prep = self
            .prepared
            .take()
            .ok_or(RoboticsWorldError::NoPreparedSubstep)?;
        let solved = match self.solve_prepared(&prep, extra_contacts, true) {
            Ok(res) => res,
            Err(err) => {
                self.prepared = Some(prep);
                return Err(err);
            }
        };
        let SolvedSubstep {
            qpos_next: qn,
            qvel_next: vn,
            report: rep,
            mut awake_after,
            outcomes,
            islands,
            tendon_lengths,
            tendon_vels,
            tendon_evals,
            tendon_scalar_forces,
            next_tendon_plastic: next_plastic,
            qfrc_actuator,
            eq_multipliers,
            joint_limit_pos,
            joint_limit_vel,
            joint_limit_frc,
            tendon_limit_pos,
            tendon_limit_vel,
            tendon_limit_frc,
            qfrc_fluid,
            fluid_receipt,
            qfrc_bias: _,
            parity_contacts: _,
            ccd_warmstarts: next_ccd_warmstarts,
            next_manifold_cache,
            manifold_query_receipt,
            manifold_commit_receipt,
            island_step_receipt,
        } = solved;
        // Advance elastic-plastic joint spring return map atomically before mutating world state.
        let joint_plastic_update =
            if !self.config.enable_passive_springs || self.joint_plastic.is_empty() {
                None
            } else {
            let mut next_jp = self.joint_plastic.clone();
            let jp_rec = match apply_joint_plastic_return_map(
                &self.model,
                &qn,
                &mut next_jp,
                Some(&awake_after),
            ) {
                Ok(rec) => rec,
                Err(err) => {
                    self.prepared = Some(prep);
                    return Err(RoboticsWorldError::Articulated(err));
                }
            };
            Some((next_jp, jp_rec))
        };
        self.prepared_contacts_stale = false;
        self.qpos_next.copy_from_slice(&qn);
        self.qvel_next.copy_from_slice(&vn);
        self.qpos.copy_from_slice(&qn);
        self.qvel.copy_from_slice(&vn);
        self.qacc_last.copy_from_slice(self.metric_ws.qacc());
        let inv_dt = if prep.dt_s.is_finite() && prep.dt_s > 0.0 {
            1.0 / prep.dt_s
        } else {
            0.0
        };
        for mid in 0..self.mocap_poses.len() {
            let cur = self.mocap_poses[mid];
            let prev = self.mocap_prev_poses[mid];
            let dp = cur.translation() - prev.translation();
            let dtheta = cur
                .rotation()
                .compose(prev.rotation().inverse())
                .map_or(Vec3::new(0.0, 0.0, 0.0), |r| r.log().angular);
            self.last_mocap_twists[mid] = (
                [dp.x * inv_dt, dp.y * inv_dt, dp.z * inv_dt],
                [dtheta.x * inv_dt, dtheta.y * inv_dt, dtheta.z * inv_dt],
            );
        }
        self.mocap_prev_poses.clone_from(&self.mocap_poses);
        self.has_committed_step = true;
        self.last_contacts = outcomes;
        self.last_islands = islands;
        self.last_total_adhesion_pull_n = rep
            .primal_solution
            .as_ref()
            .map_or(0.0, |s| s.receipt.total_adhesion_pull);
        self.last_pgs_receipt = rep.pgs_receipt;
        self.last_island_step_receipt = island_step_receipt;
        self.tendon_plastic = next_plastic;
        self.last_tendon_evals = tendon_evals;
        self.last_tendon_scalar_forces = tendon_scalar_forces;
        self.last_qfrc_actuator = qfrc_actuator;
        self.last_eq_multipliers = eq_multipliers;
        self.last_joint_limit_pos = joint_limit_pos;
        self.last_joint_limit_vel = joint_limit_vel;
        self.last_joint_limit_frc = joint_limit_frc;
        self.last_tendon_limit_pos = tendon_limit_pos;
        self.last_tendon_limit_vel = tendon_limit_vel;
        self.last_tendon_limit_frc = tendon_limit_frc;
        self.last_qfrc_fluid = qfrc_fluid;
        self.last_fluid_receipt = fluid_receipt;
        if self.config.enable_narrowphase_warmstart {
            self.ccd_warmstarts = next_ccd_warmstarts;
        } else {
            self.ccd_warmstarts.clear();
        }
        if self.config.enable_manifold_warmstart {
            self.manifold_cache = next_manifold_cache;
            self.last_manifold_query = manifold_query_receipt;
            self.last_manifold_commit = manifold_commit_receipt;
        } else {
            self.manifold_cache.clear();
            self.last_manifold_query = ManifoldQueryReceipt::default();
            self.last_manifold_commit = ManifoldCommitReceipt::default();
        }
        if let Some((next_jp, jp_rec)) = joint_plastic_update {
            self.joint_plastic = next_jp;
            self.last_joint_plastic_return = Some(jp_rec);
        } else {
            self.last_joint_plastic_return = None;
        }
        if self.tendons.is_empty() {
            self.last_tendon_lengths = tendon_lengths;
            self.last_tendon_velocities = tendon_vels;
        } else {
            // Re-evaluate committed post-step tendon lengths/velocities for tendons touching
            // at least one awake tree; skip all-asleep tendons cleanly (O(1) sleep skip).
            let any_tendon_awake = self.tendon_trees.iter().any(|ts| {
                ts.is_empty() || ts.iter().any(|&t| awake_after[t])
            });
            self.last_tendon_lengths.resize(self.tendons.len(), 0.0);
            self.last_tendon_velocities.resize(self.tendons.len(), 0.0);
            if any_tendon_awake {
                let base = BaseState::stationary(Se3::identity());
                let fk = forward_kinematics_into(
                    &self.model,
                    base,
                    &self.qpos,
                    &self.qvel,
                    &mut self.art_ws,
                )
                .map_err(RoboticsWorldError::Articulated)?;
                let kin_ref = KinematicsRef {
                    world_from_link: fk.world_from_link,
                    body_twist: fk.body_twist,
                };
                for (ti, tendon) in self.tendons.iter().enumerate() {
                    let all_asleep = self.config.enable_sleep
                        && !self.tendon_trees[ti].is_empty()
                        && self.tendon_trees[ti].iter().all(|&t| !awake_after[t]);
                    if all_asleep {
                        self.last_tendon_velocities[ti] = 0.0;
                        continue;
                    }
                    let ev = evaluate_tendon_into(
                        &self.model,
                        base,
                        &kin_ref,
                        &self.qpos,
                        &self.qvel,
                        tendon,
                        self.tendon_plastic[ti],
                        &mut self.tendon_ws[ti],
                        None,
                    )
                    .map_err(RoboticsWorldError::Tendon)?;
                    self.last_tendon_lengths[ti] = ev.length;
                    self.last_tendon_velocities[ti] = ev.velocity;
                    self.last_tendon_evals[ti] = ev;
                }
            } else {
                self.last_tendon_velocities.fill(0.0);
            }
        }
        if awake_after.iter().any(|&a| !a) {
            for (li, link) in self.model.links().iter().enumerate() {
                if self.model.tree_id(li).is_some_and(|tid| !awake_after[tid])
                    && let Some(va) = self.model.dof_index(li)
                {
                    for d in va..va + link.joint().dof_count() {
                        self.qacc_last[d] = 0.0;
                    }
                }
            }
        }
        self.time_s = rep.time_s;

        if self.config.enable_sleep {
            let active_wind = self.fluid_has_active_wind();
            let ntree = awake_after.len();
            // Clear stale cycle entries for any tree that woke during this step.
            for tid in 0..ntree {
                if awake_after[tid] {
                    self.tree_sleep_cycle[tid] = -1;
                }
            }
            let mut tree_ready = vec![false; ntree];
            for tid in 0..ntree {
                if !awake_after[tid] {
                    continue;
                }
                let on_moving_surface = self.last_contacts.iter().any(|c| {
                    if matches!(c.regime, ContactRegime::Separated) {
                        return false;
                    }
                    let touches_tid = c.link_a.and_then(|l| self.model.tree_id(l)) == Some(tid)
                        || c.link_b.and_then(|l| self.model.tree_id(l)) == Some(tid);
                    touches_tid
                        && (c
                            .geom_a
                            .and_then(|g| self.geoms.get(g))
                            .is_some_and(|g| !g.surface_vel.is_zero())
                            || c.geom_b
                                .and_then(|g| self.geoms.get(g))
                                .is_some_and(|g| !g.surface_vel.is_zero()))
                });
                if !self.tree_awake[tid]
                    || active_wind
                    || tree_has_active_command(&self.model, tid, &prep.command)
                    || on_moving_surface
                {
                    self.tree_dormant_steps[tid] = 0;
                    continue;
                }
                // Dimensionally weighted linear-equivalent velocity check (`dof_length_m[d] * |qvel[d]|`)
                // matching `fs_mbd::articulated::sleep::weighted_velocity_below_tol`.
                let mut quiet = true;
                for (li, link) in self.model.links().iter().enumerate() {
                    if self.model.tree_id(li) == Some(tid)
                        && let Some(va) = self.model.dof_index(li)
                    {
                        let n_dofs = link.joint().dof_count();
                        let qv_slice = &self.qvel[va..va + n_dofs];
                        let dl_slice = &self.dof_length_m[va..va + n_dofs];
                        let below = if self.config.sleep_vel_tol == 0.0 {
                            weighted_velocity_below_tol(qv_slice, dl_slice, 0.0).unwrap_or(false)
                        } else {
                            qv_slice
                                .iter()
                                .zip(dl_slice.iter())
                                .all(|(&v, &w)| v.is_finite() && w * v.abs() <= self.config.sleep_vel_tol)
                        };
                        if !below {
                            quiet = false;
                            break;
                        }
                    }
                }
                if quiet {
                    self.tree_dormant_steps[tid] = self.tree_dormant_steps[tid].saturating_add(1);
                    if self.tree_dormant_steps[tid] >= self.config.sleep_steps_required {
                        tree_ready[tid] = true;
                    }
                } else {
                    self.tree_dormant_steps[tid] = 0;
                }
            }

            // Whole-island sleep gating (`engine_sleep.c:719-789`): a tree inside a
            // constrained island sleeps iff EVERY tree in that island is ready, forming a
            // circular linked cycle in `tree_sleep_cycle`; waking any member later wakes all.
            let mut in_island = vec![false; ntree];
            let mut newly_slept: Vec<usize> = Vec::new();
            for island in &self.last_islands {
                if island.trees.is_empty() {
                    continue;
                }
                for &t in &island.trees {
                    if t < ntree {
                        in_island[t] = true;
                    }
                }
                let all_ready = island
                    .trees
                    .iter()
                    .all(|&t| t < ntree && awake_after[t] && tree_ready[t]);
                if all_ready {
                    let m = island.trees.len();
                    for k in 0..m {
                        let cur = island.trees[k];
                        let nxt = island.trees[(k + 1) % m];
                        self.tree_sleep_cycle[cur] = nxt as i32;
                        awake_after[cur] = false;
                        newly_slept.push(cur);
                    }
                }
            }
            for tid in 0..ntree {
                if !in_island[tid] && awake_after[tid] && tree_ready[tid] {
                    self.tree_sleep_cycle[tid] = tid as i32;
                    awake_after[tid] = false;
                    newly_slept.push(tid);
                }
            }
            // MuJoCo `b97209e` post-sleep zeroing for every newly sleeping tree.
            for tid in newly_slept {
                self.zero_sleeping_tree_state(tid);
            }
            debug_assert!(validate_sleep_cycles(&self.tree_sleep_cycle).is_ok());
        } else {
            self.tree_sleep_cycle.fill(-1);
        }
        self.tree_awake = awake_after;
        Ok(rep)
    }

    /// Borrow the currently prepared substep (from [`Self::prepare_substep`] or
    /// [`Self::step1`]), if one is active.
    #[must_use]
    pub fn prepared_substep(&self) -> Option<&PreparedSubstep> {
        self.prepared.as_ref()
    }

    /// Discard any cached [`PreparedSubstep`] without mutating live dynamic state.
    pub fn clear_prepared_substep(&mut self) {
        self.prepared = None;
        self.prepared_contacts_stale = false;
    }

    /// Convenience monolithic substep (`prepare_substep` followed by `finish_substep(&[])`).
    pub fn step(
        &mut self,
        dt_s: f64,
        command: &WorldCommand,
    ) -> Result<WorldStepReport, RoboticsWorldError> {
        self.prepare_substep(dt_s, command)?;
        self.finish_substep(&[])
    }

    /// Attach an electromechanical [`DrivetrainSpec`] (harmonic drive, QDD planetary gearbox,
    /// planetary roller/ball screw with optional triangle-law crank-slider linkage, cycloidal
    /// drive, or Capstan-wrap tendon) to a scalar 1-DoF joint on `link_index`.
    ///
    /// Initializes the rotor state with zero transmission deflection matched to the current
    /// joint state `(qpos, qvel)` and returns the stable drivetrain index (`0..drivetrain_count()`).
    pub fn add_joint_drivetrain(
        &mut self,
        link_index: usize,
        spec: DrivetrainSpec,
    ) -> Result<usize, RoboticsWorldError> {
        if link_index >= self.model.link_count() {
            return Err(RoboticsWorldError::Invalid(
                "add_joint_drivetrain link_index out of range",
            ));
        }
        let link = &self.model.links()[link_index];
        if !link.joint().is_scalar() {
            return Err(RoboticsWorldError::Invalid(
                "add_joint_drivetrain requires a scalar 1-DoF joint (Revolute, Prismatic, or Helical)",
            ));
        }
        let qpos_index = self.model.qpos_adr(link_index).ok_or(
            RoboticsWorldError::Invalid("drivetrain link missing qpos index"),
        )?;
        let dof_index = self.model.dof_index(link_index).ok_or(
            RoboticsWorldError::Invalid("drivetrain link missing dof index"),
        )?;
        spec.validate().map_err(RoboticsWorldError::Drivetrain)?;
        let init_state = spec
            .initial_state(self.qpos[qpos_index], self.qvel[dof_index])
            .map_err(RoboticsWorldError::Drivetrain)?;
        let id = self.joint_drivetrains.len();
        self.joint_drivetrains.push(AttachedJointDrivetrain {
            link_index,
            qpos_index,
            dof_index,
            spec,
        });
        self.drivetrain_states.push(init_state);
        self.drivetrain_commands
            .push(DrivetrainCommand::MotorCurrentA(0.0));
        self.last_drivetrain_receipts.push(None);
        Ok(id)
    }

    /// Number of attached joint drivetrains.
    #[must_use]
    pub fn drivetrain_count(&self) -> usize {
        self.joint_drivetrains.len()
    }

    /// Inspect an attached [`DrivetrainSpec`] by drivetrain index.
    #[must_use]
    pub fn drivetrain_spec(&self, idx: usize) -> Option<&DrivetrainSpec> {
        self.joint_drivetrains.get(idx).map(|d| &d.spec)
    }

    /// Inspect the live [`DrivetrainState`] (rotor angle/velocity, Dahl hysteresis, winding temperature).
    #[must_use]
    pub fn drivetrain_state(&self, idx: usize) -> Option<DrivetrainState> {
        self.drivetrain_states.get(idx).copied()
    }

    /// Link index driven by drivetrain `idx`.
    #[must_use]
    pub fn drivetrain_link(&self, idx: usize) -> Option<usize> {
        self.joint_drivetrains.get(idx).map(|d| d.link_index)
    }

    /// Overwrite the live [`DrivetrainState`] for drivetrain `idx` (validating finiteness and `T > 0`).
    pub fn set_drivetrain_state(
        &mut self,
        idx: usize,
        state: DrivetrainState,
    ) -> Result<(), RoboticsWorldError> {
        let Some(attached) = self.joint_drivetrains.get(idx) else {
            return Err(RoboticsWorldError::Invalid("drivetrain index out of range"));
        };
        attached
            .spec
            .validate_state(&state)
            .map_err(RoboticsWorldError::Drivetrain)?;
        self.drivetrain_states[idx] = state;
        if let Some(tid) = self.model.tree_id(attached.link_index) {
            self.tree_awake[tid] = true;
            self.tree_dormant_steps[tid] = 0;
        }
        Ok(())
    }

    /// Atomically replace the [`DrivetrainSpec`] on drivetrain `idx` (for sim-to-real
    /// actuator domain randomization or online parameter identification), preserving its
    /// joint binding and validating both the new spec and current live [`DrivetrainState`].
    pub fn set_drivetrain_spec(
        &mut self,
        idx: usize,
        spec: DrivetrainSpec,
    ) -> Result<(), RoboticsWorldError> {
        let Some(attached) = self.joint_drivetrains.get(idx) else {
            return Err(RoboticsWorldError::Invalid("drivetrain index out of range"));
        };
        spec.validate().map_err(RoboticsWorldError::Drivetrain)?;
        spec.validate_state(&self.drivetrain_states[idx])
            .map_err(RoboticsWorldError::Drivetrain)?;
        let link_index = attached.link_index;
        self.joint_drivetrains[idx].spec = spec;
        if let Some(tid) = self.model.tree_id(link_index) {
            self.tree_awake[tid] = true;
            self.tree_dormant_steps[tid] = 0;
        }
        Ok(())
    }

    /// Store a persistent [`DrivetrainCommand`] for drivetrain `idx` (used by
    /// [`Self::step_drivetrains`] and [`Self::step2_drivetrains`]), validating finiteness
    /// and nonnegative PD gains upfront.
    pub fn set_drivetrain_command(
        &mut self,
        idx: usize,
        command: DrivetrainCommand,
    ) -> Result<(), RoboticsWorldError> {
        let Some(attached) = self.joint_drivetrains.get(idx) else {
            return Err(RoboticsWorldError::Invalid("drivetrain index out of range"));
        };
        if command.validate().is_err() {
            return Err(RoboticsWorldError::Invalid(
                "drivetrain command must be finite with nonnegative PD gains",
            ));
        }
        self.drivetrain_commands[idx] = command;
        if let Some(tid) = self.model.tree_id(attached.link_index) {
            self.tree_awake[tid] = true;
            self.tree_dormant_steps[tid] = 0;
        }
        Ok(())
    }

    /// Last committed [`DrivetrainStepReceipt`] for drivetrain `idx`.
    #[must_use]
    pub fn last_drivetrain_receipt(&self, idx: usize) -> Option<DrivetrainStepReceipt> {
        self.last_drivetrain_receipts.get(idx).copied().flatten()
    }

    /// Attach or replace a shared humanoid battery pack / regenerative DC bus
    /// ([`SharedDcBusSpec`]) initialized at `initial_soc_fraction` in `[0, 1]`.
    ///
    /// Once attached, all joint drivetrains draw from and regenerate into the same
    /// Thevenin bus voltage solved self-consistently at every step (capturing multi-joint
    /// voltage sag, cross-joint regen sharing, brake-chopper clamping, and pack SoC drain).
    pub fn set_shared_dc_bus(
        &mut self,
        spec: SharedDcBusSpec,
        initial_soc_fraction: f64,
    ) -> Result<(), RoboticsWorldError> {
        let state = spec
            .initial_state(initial_soc_fraction)
            .map_err(RoboticsWorldError::Drivetrain)?;
        self.shared_dc_bus = Some(AttachedSharedDcBus {
            spec,
            initial_soc_fraction,
            state,
            last_receipt: None,
        });
        for attached in &self.joint_drivetrains {
            if let Some(tid) = self.model.tree_id(attached.link_index) {
                self.tree_awake[tid] = true;
                self.tree_dormant_steps[tid] = 0;
            }
        }
        Ok(())
    }

    /// Overwrite the live [`SharedDcBusState`] (SoC and bus voltage) on the attached shared
    /// DC bus, validating against its [`SharedDcBusSpec`].
    pub fn set_shared_dc_bus_state(
        &mut self,
        state: SharedDcBusState,
    ) -> Result<(), RoboticsWorldError> {
        let Some(bus) = &mut self.shared_dc_bus else {
            return Err(RoboticsWorldError::Invalid(
                "no shared DC bus attached to RoboticsWorld",
            ));
        };
        bus.spec
            .validate_state(&state)
            .map_err(RoboticsWorldError::Drivetrain)?;
        bus.state = state;
        for attached in &self.joint_drivetrains {
            if let Some(tid) = self.model.tree_id(attached.link_index) {
                self.tree_awake[tid] = true;
                self.tree_dormant_steps[tid] = 0;
            }
        }
        Ok(())
    }

    /// Detach any shared DC battery bus (restoring independent per-motor `bus_voltage_v`).
    pub fn clear_shared_dc_bus(&mut self) {
        self.shared_dc_bus = None;
    }

    /// Inspect the attached [`SharedDcBusSpec`], if any.
    #[must_use]
    pub fn shared_dc_bus_spec(&self) -> Option<&SharedDcBusSpec> {
        self.shared_dc_bus.as_ref().map(|b| &b.spec)
    }

    /// Inspect the live [`SharedDcBusState`] (`soc_fraction`, `bus_voltage_v`), if attached.
    #[must_use]
    pub fn shared_dc_bus_state(&self) -> Option<SharedDcBusState> {
        self.shared_dc_bus.map(|b| b.state)
    }

    /// Inspect the last committed [`SharedDcBusReceipt`], if attached and stepped.
    #[must_use]
    pub fn last_shared_dc_bus_receipt(&self) -> Option<SharedDcBusReceipt> {
        self.shared_dc_bus.and_then(|b| b.last_receipt)
    }

    #[allow(clippy::type_complexity)]
    fn evaluate_drivetrains_with_optional_bus(
        &self,
        dt_s: f64,
        q_vals: &[f64],
        v_vals: &[f64],
        drivetrain_commands: &[DrivetrainCommand],
    ) -> Result<
        (
            Vec<DrivetrainState>,
            Vec<DrivetrainStepReceipt>,
            Option<(SharedDcBusState, SharedDcBusReceipt)>,
        ),
        RoboticsWorldError,
    > {
        let n = self.joint_drivetrains.len();
        let Some(bus) = self.shared_dc_bus else {
            let mut states = Vec::with_capacity(n);
            let mut recs = Vec::with_capacity(n);
            for (idx, attached) in self.joint_drivetrains.iter().enumerate() {
                let (st, rec) = attached
                    .spec
                    .step(
                        &self.drivetrain_states[idx],
                        drivetrain_commands[idx],
                        q_vals[idx],
                        v_vals[idx],
                        dt_s,
                    )
                    .map_err(RoboticsWorldError::Drivetrain)?;
                states.push(st);
                recs.push(rec);
            }
            return Ok((states, recs, None));
        };

        let eval_at_v_throttle = |v_bus: f64,
                                  throttle: f64|
         -> Result<
            (
                Vec<DrivetrainState>,
                Vec<DrivetrainStepReceipt>,
                SharedDcBusState,
                SharedDcBusReceipt,
                f64,
            ),
            RoboticsWorldError,
        > {
            let mut states = Vec::with_capacity(n);
            let mut recs = Vec::with_capacity(n);
            let mut total_e_elec = 0.0_f64;
            for (idx, attached) in self.joint_drivetrains.iter().enumerate() {
                let (st, rec) = attached
                    .spec
                    .step_with_bus_sink_and_throttle(
                        &self.drivetrain_states[idx],
                        drivetrain_commands[idx],
                        q_vals[idx],
                        v_vals[idx],
                        dt_s,
                        Some(v_bus),
                        None,
                        throttle,
                    )
                    .map_err(RoboticsWorldError::Drivetrain)?;
                total_e_elec += rec.electrical_input_j;
                states.push(st);
                recs.push(rec);
            }
            let (bus_next, bus_rec) = bus
                .spec
                .step(&bus.state, total_e_elec, dt_s)
                .map_err(RoboticsWorldError::Drivetrain)?;
            Ok((states, recs, bus_next, bus_rec, total_e_elec))
        };
        let eval_at_v = |v_bus: f64| eval_at_v_throttle(v_bus, 1.0);

        // Fixed-point solve for self-consistent shared bus voltage `V_bus = g(V_bus)`.
        // Since `g(V)` is monotonically non-increasing (higher bus voltage -> higher or equal
        // electrical draw -> lower or equal Thevenin terminal voltage), `f(V) = g(V) - V` is
        // strictly decreasing with a unique root in `[v_min_cutoff_v, v_regen_clamp_v]`.
        let v0 = bus
            .state
            .bus_voltage_v
            .clamp(bus.spec.v_min_cutoff_v, bus.spec.v_regen_clamp_v);
        let r0 = eval_at_v(v0)?;
        let v1 = r0.3.bus_voltage_v;
        let f0 = v1 - v0;
        let mut best = if f0.abs() <= 1.0e-6 {
            r0
        } else {
            let r1 = eval_at_v(v1)?;
            let v2 = r1.3.bus_voltage_v;
            let f1 = v2 - v1;
            if f1.abs() <= 1.0e-6 {
                r1
            } else {
                let (mut cand, mut best_err) = if f1.abs() <= f0.abs() {
                    (r1, f1.abs())
                } else {
                    (r0, f0.abs())
                };
                let mut bracket: Option<(f64, f64, f64, f64)> = if (f0 > 0.0) != (f1 > 0.0) {
                    Some(if v0 < v1 {
                        (v0, f0, v1, f1)
                    } else {
                        (v1, f1, v0, f0)
                    })
                } else if f1 > 0.0 {
                    let vh = bus.spec.v_regen_clamp_v;
                    let rh = eval_at_v(vh)?;
                    let fh = rh.3.bus_voltage_v - vh;
                    if fh.abs() < best_err {
                        best_err = fh.abs();
                        cand = rh;
                    }
                    if fh >= 0.0 {
                        None
                    } else {
                        Some((v1, f1, vh, fh))
                    }
                } else {
                    let vl = bus.spec.v_min_cutoff_v;
                    let rl = eval_at_v(vl)?;
                    let fl = rl.3.bus_voltage_v - vl;
                    if fl.abs() < best_err {
                        best_err = fl.abs();
                        cand = rl;
                    }
                    if fl <= 0.0 {
                        None
                    } else {
                        Some((vl, fl, v1, f1))
                    }
                };
                if let Some((mut v_lo, mut f_lo, mut v_hi, mut f_hi)) = bracket.take() {
                    for iter in 0..8 {
                        let span = v_hi - v_lo;
                        if span <= 1.0e-5 {
                            break;
                        }
                        let v_mid = if iter % 2 == 0 && (f_lo - f_hi) > 1.0e-12 {
                            let frac = (f_lo / (f_lo - f_hi)).clamp(0.15, 0.85);
                            v_lo + span * frac
                        } else {
                            0.5 * (v_lo + v_hi)
                        };
                        let rm = eval_at_v(v_mid)?;
                        let fm = rm.3.bus_voltage_v - v_mid;
                        if fm.abs() < best_err {
                            best_err = fm.abs();
                            cand = rm;
                        }
                        if best_err <= 1.0e-5 {
                            break;
                        }
                        if fm > 0.0 {
                            v_lo = v_mid;
                            f_lo = fm;
                        } else {
                            v_hi = v_mid;
                            f_hi = fm;
                        }
                    }
                }
                cand
            }
        };

        // BMS brownout / dead-battery (`SoC == 0`) first-law enforcement:
        // If aggregate motoring demand exceeds what the battery pack can physically deliver
        // over `dt_s`, solve for the exact BMS motoring throttle in `[0, 1]` at the pack's
        // deliverable bus voltage so `sum(drivetrain.electrical_input_j) <= bus_rec.load_energy_j`
        // (zero free energy from a dead or current-capped pack, while leaving passive regen intact).
        if best.3.brownout_limited && best.4 > best.3.load_energy_j + 1.0e-9 * (1.0 + best.3.load_energy_j.abs()) {
            let e_max = bus.spec.max_deliverable_power_w(bus.state.soc_fraction, dt_s) * dt_s;
            let v_cap = bus
                .spec
                .step(&bus.state, e_max, dt_s)
                .map_err(RoboticsWorldError::Drivetrain)?
                .1
                .bus_voltage_v;
            let mut r_lo = eval_at_v_throttle(v_cap, 0.0)?;
            if r_lo.4 >= e_max - 1.0e-12 {
                r_lo.3.brownout_limited = true;
                return Ok((r_lo.0, r_lo.1, Some((r_lo.2, r_lo.3))));
            }
            let mut t_lo = 0.0_f64;
            let mut t_hi = 1.0_f64;
            let mut chosen = r_lo;
            for _ in 0..16 {
                let t_mid = 0.5 * (t_lo + t_hi);
                let rm = eval_at_v_throttle(v_cap, t_mid)?;
                if rm.4 <= e_max {
                    t_lo = t_mid;
                    chosen = rm;
                } else {
                    t_hi = t_mid;
                }
                if (e_max - chosen.4).abs() <= 1.0e-9 * (1.0 + e_max.abs()) {
                    break;
                }
            }
            chosen.3.brownout_limited = true;
            best = chosen;
        }

        Ok((best.0, best.1, Some((best.2, best.3))))
    }

    /// Non-mutatingly fold all attached joint drivetrains (and optional shared DC bus)
    /// into a copy of `base_command` over `dt_s` using stored per-drivetrain commands,
    /// for consistent `check_fwdinv` and `extract_forward_snapshot` inspection.
    pub fn fold_drivetrains_command(
        &self,
        dt_s: f64,
        base_command: &WorldCommand,
    ) -> Result<WorldCommand, RoboticsWorldError> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(RoboticsWorldError::Invalid("dt_s must be finite and > 0"));
        }
        let nv = self.model.dof_count();
        if base_command.qfrc_applied.len() != nv
            || base_command.act_stiffness.len() != nv
            || base_command.act_displacement.len() != nv
            || base_command.act_damping.len() != nv
            || base_command.qfrc_act_other.len() != nv
        {
            return Err(RoboticsWorldError::Invalid("WorldCommand length mismatch"));
        }
        if self.joint_drivetrains.is_empty() || !self.config.enable_actuation {
            return Ok(base_command.clone());
        }
        let (cmd, _) =
            self.fold_drivetrains_into_command(dt_s, base_command, &self.drivetrain_commands)?;
        Ok(cmd)
    }

    fn fold_drivetrains_into_command(
        &self,
        dt_s: f64,
        base_command: &WorldCommand,
        drivetrain_commands: &[DrivetrainCommand],
    ) -> Result<(WorldCommand, Vec<f64>), RoboticsWorldError> {
        let mut q_before = Vec::with_capacity(self.joint_drivetrains.len());
        let mut v_before = Vec::with_capacity(self.joint_drivetrains.len());
        for attached in &self.joint_drivetrains {
            q_before.push(self.qpos[attached.qpos_index]);
            v_before.push(self.qvel[attached.dof_index]);
        }
        let (_states, recs, _bus) = self.evaluate_drivetrains_with_optional_bus(
            dt_s,
            &q_before,
            &v_before,
            drivetrain_commands,
        )?;
        let mut cmd = base_command.clone();
        for (idx, attached) in self.joint_drivetrains.iter().enumerate() {
            let q = q_before[idx];
            let qd = v_before[idx];
            let rec = recs[idx];
            // Exact 2x2 Schur-complement implicit linearization around `qd` for `DiscreteMetric`:
            //   - `alpha = 1` when sticking (locks the joint rigidly at full `(k_out, d_out)`),
            //   - `alpha = J_ref / (J_ref + h d_out + h^2 k_out)` when moving (exact reflected
            //     rotor inertia in the rigid limit, ZERO phantom viscous drag at `v_next == qd`).
            // Fold `d_fold = d_eff + h * k_eff` into `act_damping` (with `+d_fold * qd` in
            // `qfrc_act_other`) so `M + h * d_eff + h^2 * k_eff` is ALWAYS active across every
            // integrator (including `ImplicitFast` where `act_stiffness` is omitted from `efm_diag`).
            let d = attached.dof_index;
            let k_out = rec.output_tangent_stiffness;
            let d_out = rec.output_tangent_damping;
            let j_ref = attached.spec.reflected_inertia_at(q).unwrap_or(0.0);
            let s_step = dt_s * d_out + dt_s * dt_s * k_out;
            let alpha = if rec.is_sticking || j_ref <= 0.0 || s_step <= 0.0 {
                1.0
            } else {
                j_ref / (j_ref + s_step)
            };
            let k_eff = alpha * k_out;
            let d_eff = alpha * d_out;
            let d_fold = d_eff + dt_s * k_eff;
            cmd.qfrc_act_other[d] += rec.output_torque_nm + d_fold * qd;
            cmd.act_damping[d] += d_fold;
        }
        Ok((cmd, q_before))
    }

    fn reconcile_drivetrains_after_step(
        &mut self,
        dt_s: f64,
        q_before: &[f64],
        drivetrain_commands: &[DrivetrainCommand],
    ) -> Result<(), RoboticsWorldError> {
        // Symplectic post-step reconciliation: re-integrate every rotor (and optional shared DC
        // battery bus) from pre-step state along the ACTUAL realized joint displacement
        // `(q_before -> q_after)` over `dt_s`, eliminating 1-step operator-splitting phase-lag.
        let mut v_actual = Vec::with_capacity(self.joint_drivetrains.len());
        for (idx, attached) in self.joint_drivetrains.iter().enumerate() {
            v_actual.push((self.qpos[attached.qpos_index] - q_before[idx]) / dt_s);
        }
        let (next_states, recs, next_bus) = self.evaluate_drivetrains_with_optional_bus(
            dt_s,
            q_before,
            &v_actual,
            drivetrain_commands,
        )?;
        self.drivetrain_states = next_states;
        self.drivetrain_commands.copy_from_slice(drivetrain_commands);
        self.last_drivetrain_receipts = recs.into_iter().map(Some).collect();
        if let (Some(bus), Some((bus_next, bus_rec))) = (&mut self.shared_dc_bus, next_bus) {
            bus.state = bus_next;
            bus.last_receipt = Some(bus_rec);
        }
        Ok(())
    }

    /// Step the articulated world coupled with all attached joint drivetrains using the
    /// stored per-drivetrain commands set via [`Self::set_drivetrain_command`].
    pub fn step_drivetrains(
        &mut self,
        dt_s: f64,
        base_command: &WorldCommand,
    ) -> Result<WorldStepReport, RoboticsWorldError> {
        let cmds = self.drivetrain_commands.clone();
        self.step_with_drivetrains(dt_s, base_command, &cmds)
    }

    /// Atomically step all attached joint drivetrains (`drivetrain_commands.len() ==
    /// self.drivetrain_count()`), fold their output torques and output-side tangent
    /// stiffness/damping (`k_out`, `d_out`) implicitly into `DiscreteMetric` (`M + h D + h² K`
    /// with zero crosstalk against `base_command`), advance full multibody contact dynamics,
    /// and commit drivetrain states only after the physics step succeeds.
    pub fn step_with_drivetrains(
        &mut self,
        dt_s: f64,
        base_command: &WorldCommand,
        drivetrain_commands: &[DrivetrainCommand],
    ) -> Result<WorldStepReport, RoboticsWorldError> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(RoboticsWorldError::Invalid("dt_s must be finite and > 0"));
        }
        let nv = self.model.dof_count();
        if base_command.qfrc_applied.len() != nv
            || base_command.act_stiffness.len() != nv
            || base_command.act_displacement.len() != nv
            || base_command.act_damping.len() != nv
            || base_command.qfrc_act_other.len() != nv
        {
            return Err(RoboticsWorldError::Invalid("WorldCommand length mismatch"));
        }
        if drivetrain_commands.len() != self.joint_drivetrains.len() {
            return Err(RoboticsWorldError::Invalid(
                "drivetrain_commands length mismatch with attached drivetrains",
            ));
        }
        if self.joint_drivetrains.is_empty() || !self.config.enable_actuation {
            return self.step(dt_s, base_command);
        }

        let (cmd, q_before) =
            self.fold_drivetrains_into_command(dt_s, base_command, drivetrain_commands)?;
        let report = self.step(dt_s, &cmd)?;
        self.reconcile_drivetrains_after_step(dt_s, &q_before, drivetrain_commands)?;
        Ok(report)
    }

    /// Split-step Phase 2 (`mj_step2`) coupled with all attached joint drivetrains using the
    /// stored per-drivetrain commands set via [`Self::set_drivetrain_command`].
    pub fn step2_drivetrains(
        &mut self,
        base_command: &WorldCommand,
        extra_contacts: &[ExternalContact],
    ) -> Result<WorldStepReport, RoboticsWorldError> {
        let cmds = self.drivetrain_commands.clone();
        self.step2_with_drivetrains(base_command, extra_contacts, &cmds)
    }

    /// Split-step Phase 2 (`mj_step2`) coupled with explicit `drivetrain_commands`, sharing the
    /// exact Schur-complement implicit folding and symplectic post-step rotor reconciliation of
    /// [`Self::step_with_drivetrains`]. Atomic on error.
    pub fn step2_with_drivetrains(
        &mut self,
        base_command: &WorldCommand,
        extra_contacts: &[ExternalContact],
        drivetrain_commands: &[DrivetrainCommand],
    ) -> Result<WorldStepReport, RoboticsWorldError> {
        let nv = self.model.dof_count();
        if base_command.qfrc_applied.len() != nv
            || base_command.act_stiffness.len() != nv
            || base_command.act_displacement.len() != nv
            || base_command.act_damping.len() != nv
            || base_command.qfrc_act_other.len() != nv
        {
            return Err(RoboticsWorldError::Invalid("WorldCommand length mismatch"));
        }
        if drivetrain_commands.len() != self.joint_drivetrains.len() {
            return Err(RoboticsWorldError::Invalid(
                "drivetrain_commands length mismatch with attached drivetrains",
            ));
        }
        let dt_s = self
            .prepared
            .as_ref()
            .ok_or(RoboticsWorldError::NoPreparedSubstep)?
            .dt_s;
        if self.joint_drivetrains.is_empty() || !self.config.enable_actuation {
            return self.step2(base_command, extra_contacts);
        }

        let (cmd, q_before) =
            self.fold_drivetrains_into_command(dt_s, base_command, drivetrain_commands)?;
        let report = self.step2(&cmd, extra_contacts)?;
        self.reconcile_drivetrains_after_step(dt_s, &q_before, drivetrain_commands)?;
        Ok(report)
    }

    /// Command-free Phase 1 of a MuJoCo-style split step (`mj_step1`): compute FK,
    /// run SAP broadphase + unified narrowphase + speculative CCD, and cache the
    /// [`PreparedSubstep`] so a closed-loop controller can inspect live kinematics,
    /// detected contacts, and position/velocity sensors BEFORE computing its
    /// [`WorldCommand`] for [`Self::step2`].
    ///
    /// Does not mutate `qpos`, `qvel`, or `time_s`.
    pub fn step1(&mut self, dt_s: f64) -> Result<&PreparedSubstep, RoboticsWorldError> {
        let zero_cmd = WorldCommand::zero(self.model.dof_count());
        self.prepare_substep(dt_s, &zero_cmd)
    }

    /// Phase 2 of a MuJoCo-style split step (`mj_step2`): apply `command` and
    /// optional `extra_contacts` onto the cached [`Self::step1`] snapshot, wake
    /// any sleeping tree newly energized by `command` (re-running contact
    /// detection only when a sleeping tree actually wakes), solve constrained
    /// dynamics, and commit the integrated state.
    ///
    /// Atomic on error: invalid `command` dimensions or solver refusals leave
    /// live world state and the active `step1` snapshot intact.
    pub fn step2(
        &mut self,
        command: &WorldCommand,
        extra_contacts: &[ExternalContact],
    ) -> Result<WorldStepReport, RoboticsWorldError> {
        let nv = self.model.dof_count();
        if command.qfrc_applied.len() != nv
            || command.act_stiffness.len() != nv
            || command.act_displacement.len() != nv
            || command.act_damping.len() != nv
            || command.qfrc_act_other.len() != nv
        {
            return Err(RoboticsWorldError::Invalid("WorldCommand length mismatch"));
        }
        let Some(ref mut prep) = self.prepared else {
            return Err(RoboticsWorldError::NoPreparedSubstep);
        };
        let prev_cmd = prep.command.clone();
        let prev_awake = prep.tree_awake.clone();
        let prev_stale = self.prepared_contacts_stale;

        prep.command = command.clone();
        let mut woke_any = false;
        for (tid, awake) in prep.tree_awake.iter_mut().enumerate() {
            if !*awake && tree_has_active_command(&self.model, tid, command) {
                *awake = true;
                woke_any = true;
            }
        }
        if woke_any {
            self.prepared_contacts_stale = true;
        }

        match self.finish_substep(extra_contacts) {
            Ok(report) => Ok(report),
            Err(err) => {
                if let Some(ref mut restored) = self.prepared {
                    restored.command = prev_cmd;
                    restored.tree_awake = prev_awake;
                }
                self.prepared_contacts_stale = prev_stale;
                Err(err)
            }
        }
    }

    /// Execute one closed-loop substep via scoped [`StepHooks`] (`step1` ->
    /// `hooks.on_control` -> `hooks.on_passive` -> `step2`).
    ///
    /// Atomic on error: if any hook or solver phase refuses, live state is
    /// untouched.
    pub fn step_with_hooks<H: StepHooks>(
        &mut self,
        dt_s: f64,
        base_command: &WorldCommand,
        hooks: &mut H,
    ) -> Result<WorldStepReport, RoboticsWorldError> {
        let nv = self.model.dof_count();
        if base_command.qfrc_applied.len() != nv
            || base_command.act_stiffness.len() != nv
            || base_command.act_displacement.len() != nv
            || base_command.act_damping.len() != nv
            || base_command.qfrc_act_other.len() != nv
        {
            return Err(RoboticsWorldError::Invalid("WorldCommand length mismatch"));
        }
        let _ = self.step1(dt_s)?;
        let mut cmd = base_command.clone();
        let mut extra_qfrc = vec![0.0_f64; nv];
        let mut extra_contacts: Vec<ExternalContact> = Vec::new();
        {
            let prep = self.prepared.as_ref().expect("step1 just populated prepared");
            if let Err(err) = hooks.on_control(self, prep, &mut cmd) {
                self.prepared = None;
                return Err(err);
            }
            if let Err(err) =
                hooks.on_passive(self, prep, &mut extra_qfrc, &mut extra_contacts)
            {
                self.prepared = None;
                return Err(err);
            }
        }
        if !extra_qfrc.iter().all(|v| v.is_finite()) {
            self.prepared = None;
            return Err(RoboticsWorldError::Invalid(
                "StepHooks::on_passive produced non-finite force",
            ));
        }
        if cmd.qfrc_applied.len() != nv {
            self.prepared = None;
            return Err(RoboticsWorldError::Invalid("WorldCommand length mismatch"));
        }
        for d in 0..nv {
            cmd.qfrc_applied[d] += extra_qfrc[d];
        }
        let step_res = if !self.joint_drivetrains.is_empty() && self.config.enable_actuation {
            self.step2_drivetrains(&cmd, &extra_contacts)
        } else {
            self.step2(&cmd, &extra_contacts)
        };
        match step_res {
            Ok(report) => Ok(report),
            Err(err) => {
                self.prepared = None;
                Err(err)
            }
        }
    }

    /// Stage-skipping non-mutating forward dynamics preview (`mj_forwardSkip`
    /// equivalent): when `skip` is [`SkipStage::Position`] or [`SkipStage::Velocity`],
    /// reuses the cached [`Self::step1`] / [`Self::prepare_substep`] kinematics
    /// and collision manifold while swapping in `command` (zero redundant FK/SAP/narrowphase
    /// across control sweeps or MPC action perturbations).
    pub fn preview_skip(
        &mut self,
        dt_s: f64,
        skip: SkipStage,
        command: &WorldCommand,
        extra_contacts: &[ExternalContact],
    ) -> Result<(Vec<f64>, Vec<f64>, WorldStepReport), RoboticsWorldError> {
        let nv = self.model.dof_count();
        if command.qfrc_applied.len() != nv
            || command.act_stiffness.len() != nv
            || command.act_displacement.len() != nv
            || command.act_damping.len() != nv
            || command.qfrc_act_other.len() != nv
        {
            return Err(RoboticsWorldError::Invalid("WorldCommand length mismatch"));
        }
        match skip {
            SkipStage::None => {
                self.prepare_substep(dt_s, command)?;
                self.preview_substep(extra_contacts)
            }
            SkipStage::Position | SkipStage::Velocity => {
                let mut prep = self
                    .prepared
                    .clone()
                    .ok_or(RoboticsWorldError::NoPreparedSubstep)?;
                if (prep.dt_s - dt_s).abs() > 1.0e-15 {
                    return Err(RoboticsWorldError::Invalid(
                        "preview_skip dt_s mismatch with cached step1 prepared substep",
                    ));
                }
                let prev_stale = self.prepared_contacts_stale;
                prep.command = command.clone();
                let mut woke_any = false;
                for (tid, awake) in prep.tree_awake.iter_mut().enumerate() {
                    if !*awake && tree_has_active_command(&self.model, tid, command) {
                        *awake = true;
                        woke_any = true;
                    }
                }
                if woke_any {
                    self.prepared_contacts_stale = true;
                }
                let res = self.solve_prepared(&prep, extra_contacts, false);
                self.prepared_contacts_stale = prev_stale;
                self.metric_ws.reset_constraint_warmstart();
                let solved = res?;
                Ok((solved.qpos_next, solved.qvel_next, solved.report))
            }
        }
    }

    /// Packed scalar length `[qpos | qvel | joint_plastic | tendon_plastic]` stored in a
    /// [`SimHistory`] scrub frame for this world.
    #[must_use]
    pub fn state_vector_len(&self) -> usize {
        self.qpos.len()
            + self.qvel.len()
            + self.joint_plastic.as_slice().len()
            + self.tendon_plastic.len()
            + self.drivetrain_states.len() * 5
            + if self.shared_dc_bus.is_some() { 2 } else { 0 }
    }

    /// Pack `[qpos | qvel | joint_plastic | tendon_plastic | drivetrain_states | shared_dc_bus]`
    /// into `out` with zero heap allocations (for feeding [`SimHistory::push`]).
    pub fn pack_state_vector_into(&self, out: &mut [f64]) -> Result<(), RoboticsWorldError> {
        let expected = self.state_vector_len();
        if out.len() != expected {
            return Err(RoboticsWorldError::SimControl(
                SimControlError::LengthMismatch {
                    field: "world_state_vector",
                    expected,
                    actual: out.len(),
                },
            ));
        }
        let nq = self.qpos.len();
        let nv = self.qvel.len();
        let jp = self.joint_plastic.as_slice();
        let np = jp.len();
        let nt = self.tendon_plastic.len();
        out[..nq].copy_from_slice(&self.qpos);
        out[nq..nq + nv].copy_from_slice(&self.qvel);
        out[nq + nv..nq + nv + np].copy_from_slice(jp);
        out[nq + nv + np..nq + nv + np + nt].copy_from_slice(&self.tendon_plastic);
        let mut off = nq + nv + np + nt;
        for st in &self.drivetrain_states {
            out[off] = st.motor_pos_rad;
            out[off + 1] = st.motor_vel_rad_s;
            out[off + 2] = st.motor_current_a;
            out[off + 3] = st.hysteresis_z;
            out[off + 4] = st.winding_temp_k;
            off += 5;
        }
        if let Some(bus) = self.shared_dc_bus {
            out[off] = bus.state.soc_fraction;
            out[off + 1] = bus.state.bus_voltage_v;
        }
        Ok(())
    }

    /// Atomically restore
    /// `[qpos | qvel | joint_plastic | tendon_plastic | drivetrain_states | shared_dc_bus]`
    /// at `time_s` (from a [`SimHistory`] scrub snapshot), leaving live state untouched on any error.
    pub fn restore_state_vector(
        &mut self,
        time_s: f64,
        state: &[f64],
    ) -> Result<(), RoboticsWorldError> {
        let expected = self.state_vector_len();
        if state.len() != expected {
            return Err(RoboticsWorldError::SimControl(
                SimControlError::LengthMismatch {
                    field: "world_state_vector",
                    expected,
                    actual: state.len(),
                },
            ));
        }
        if !time_s.is_finite() {
            return Err(RoboticsWorldError::SimControl(SimControlError::NonFinite {
                field: "time_s",
            }));
        }
        if state.iter().any(|v| !v.is_finite()) {
            return Err(RoboticsWorldError::SimControl(SimControlError::NonFinite {
                field: "world_state_vector",
            }));
        }
        let nq = self.qpos.len();
        let nv = self.qvel.len();
        let np = self.joint_plastic.as_slice().len();
        let nt = self.tendon_plastic.len();
        let ndt = self.joint_drivetrains.len() * 5;
        let qpos = &state[..nq];
        let qvel = &state[nq..nq + nv];
        let jp_slice = &state[nq + nv..nq + nv + np];
        let tp_slice = &state[nq + nv + np..nq + nv + np + nt];
        let dt_slice = &state[nq + nv + np + nt..nq + nv + np + nt + ndt];
        let bus_slice = &state[nq + nv + np + nt + ndt..];

        // Validate plastic, drivetrain, and optional shared DC bus states before mutating live state.
        let mut next_jp = self.joint_plastic.clone();
        if np > 0 {
            next_jp
                .decode_from(&self.model, jp_slice)
                .map_err(RoboticsWorldError::Articulated)?;
        }
        let mut next_dt_states = Vec::with_capacity(self.joint_drivetrains.len());
        for (idx, attached) in self.joint_drivetrains.iter().enumerate() {
            let base_i = idx * 5;
            let st = DrivetrainState {
                motor_pos_rad: dt_slice[base_i],
                motor_vel_rad_s: dt_slice[base_i + 1],
                motor_current_a: dt_slice[base_i + 2],
                hysteresis_z: dt_slice[base_i + 3],
                winding_temp_k: dt_slice[base_i + 4],
            };
            attached
                .spec
                .validate_state(&st)
                .map_err(RoboticsWorldError::Drivetrain)?;
            next_dt_states.push(st);
        }
        let next_bus_state = if let Some(bus) = self.shared_dc_bus {
            let bus_st = SharedDcBusState {
                soc_fraction: bus_slice[0],
                bus_voltage_v: bus_slice[1],
            };
            bus.spec
                .validate_state(&bus_st)
                .map_err(RoboticsWorldError::Drivetrain)?;
            Some(bus_st)
        } else {
            None
        };
        self.reset_state(time_s, qpos, qvel)?;
        self.joint_plastic = next_jp;
        self.tendon_plastic.copy_from_slice(tp_slice);
        self.drivetrain_states = next_dt_states;
        if let (Some(bus), Some(bus_st)) = (&mut self.shared_dc_bus, next_bus_state) {
            bus.state = bus_st;
            bus.last_receipt = None;
        }
        if !self.tendons.is_empty() && tp_slice.iter().any(|&v| v != 0.0) {
            let base = BaseState::stationary(Se3::identity());
            let fk = forward_kinematics_into(
                &self.model,
                base,
                &self.qpos,
                &self.qvel,
                &mut self.art_ws,
            )
            .map_err(RoboticsWorldError::Articulated)?;
            let kin_ref = KinematicsRef {
                world_from_link: fk.world_from_link,
                body_twist: fk.body_twist,
            };
            for (ti, tendon) in self.tendons.iter().enumerate() {
                let ev = evaluate_tendon_into(
                    &self.model,
                    base,
                    &kin_ref,
                    &self.qpos,
                    &self.qvel,
                    tendon,
                    self.tendon_plastic[ti],
                    &mut self.tendon_ws[ti],
                    None,
                )
                .map_err(RoboticsWorldError::Tendon)?;
                self.last_tendon_lengths[ti] = ev.length;
                self.last_tendon_velocities[ti] = ev.velocity;
            }
        }
        Ok(())
    }

    /// Execute one wall-clock paced interactive frame tick driven by [`StepControl`]
    /// (`12 ms` default spiral-of-death cap, pause/resume/single-step, automatic
    /// divergence latch) and optionally record every healthy step into [`SimHistory`]
    /// (zero warm heap allocations and `O(1)` branch-on-resume).
    pub fn step_interactive_frame(
        &mut self,
        wall_dt_s: f64,
        pacer: &mut StepControl,
        command: &WorldCommand,
        mut history: Option<&mut SimHistory>,
    ) -> Result<InteractiveFrameReport, RoboticsWorldError> {
        let slen = self.state_vector_len();
        if let Some(ref hist) = history
            && hist.state_len() != slen
        {
            return Err(RoboticsWorldError::SimControl(
                SimControlError::LengthMismatch {
                    field: "history.state_len",
                    expected: slen,
                    actual: hist.state_len(),
                },
            ));
        }
        if self.state_pack_scratch.len() != slen {
            self.state_pack_scratch.resize(slen, 0.0);
        }
        let steps_requested = pacer.steps_for_frame(wall_dt_s);
        let dt_s = pacer.sim_dt_s();
        let mut steps_executed = 0usize;
        let mut last_report = None;
        let mut divergence = pacer.divergence();

        for _ in 0..steps_requested {
            let rep = if !self.joint_drivetrains.is_empty() && self.config.enable_actuation {
                self.step_drivetrains(dt_s, command)?
            } else {
                self.step(dt_s, command)?
            };
            steps_executed += 1;
            last_report = Some(rep);
            if let Some(div) = pacer
                .check_state(&self.qpos)
                .or_else(|| pacer.check_state(&self.qvel))
            {
                divergence = Some(div);
                break;
            }
            if let Some(ref mut hist) = history {
                let mut buf = core::mem::take(&mut self.state_pack_scratch);
                let pack_res = self.pack_state_vector_into(&mut buf);
                let push_res = pack_res.and_then(|()| {
                    hist.push(self.time_s, &buf)
                        .map_err(RoboticsWorldError::SimControl)
                });
                self.state_pack_scratch = buf;
                push_res?;
            }
        }

        let (history_len, history_cursor) = history
            .as_deref()
            .map_or((0, 0), |h| (h.len(), h.cursor()));
        Ok(InteractiveFrameReport {
            steps_executed,
            last_report,
            divergence,
            paused: pacer.is_paused(),
            history_len,
            history_cursor,
        })
    }

    /// Scrub `history` to `logical_idx`, atomically restore this world's state to that
    /// snapshot, and pause `pacer` (if supplied). Returns `Ok(false)` if `history` is empty.
    pub fn scrub_history_to(
        &mut self,
        history: &mut SimHistory,
        logical_idx: usize,
        pacer: Option<&mut StepControl>,
    ) -> Result<bool, RoboticsWorldError> {
        let slen = self.state_vector_len();
        if history.state_len() != slen {
            return Err(RoboticsWorldError::SimControl(
                SimControlError::LengthMismatch {
                    field: "history.state_len",
                    expected: slen,
                    actual: history.state_len(),
                },
            ));
        }
        let old_cursor = history.cursor();
        let Some((t, snap)) = history.scrub_to(logical_idx) else {
            return Ok(false);
        };
        let snap_owned = snap.to_vec();
        if let Err(err) = self.restore_state_vector(t, &snap_owned) {
            let _ = history.scrub_to(old_cursor);
            return Err(err);
        }
        if let Some(p) = pacer {
            p.pause();
        }
        Ok(true)
    }

    /// Scrub `history` by signed `delta` frames (`< 0` backward, `> 0` forward),
    /// atomically restore this world's state, and pause `pacer` (if supplied).
    /// Returns `Ok(false)` if `history` is empty.
    pub fn scrub_history_by(
        &mut self,
        history: &mut SimHistory,
        delta: isize,
        pacer: Option<&mut StepControl>,
    ) -> Result<bool, RoboticsWorldError> {
        let slen = self.state_vector_len();
        if history.state_len() != slen {
            return Err(RoboticsWorldError::SimControl(
                SimControlError::LengthMismatch {
                    field: "history.state_len",
                    expected: slen,
                    actual: history.state_len(),
                },
            ));
        }
        let old_cursor = history.cursor();
        let Some((t, snap)) = history.scrub_by(delta) else {
            return Ok(false);
        };
        let snap_owned = snap.to_vec();
        if let Err(err) = self.restore_state_vector(t, &snap_owned) {
            let _ = history.scrub_to(old_cursor);
            return Err(err);
        }
        if let Some(p) = pacer {
            p.pause();
        }
        Ok(true)
    }

    /// Populate a backend-neutral headless [`DebugScene`] (`fs_viz::debug_scene`)
    /// with active contacts (discs, normal/tangent force arrows, 3D Coulomb friction cones),
    /// island/sleep-colored equivalent rigid-body inertia boxes, scalar joint-limit
    /// engagement indicators, and spatial tendon polylines.
    pub fn populate_debug_scene(
        &mut self,
        scene: &mut DebugScene,
        opts: &DebugOverlayOptions,
    ) -> Result<(), RoboticsWorldError> {
        self.populate_debug_scene_with_cameras(scene, opts, &[])
    }

    /// Populate a backend-neutral headless [`DebugScene`] with all live world overlays
    /// plus optional pinhole camera frustum wireframes from `cameras`.
    pub fn populate_debug_scene_with_cameras(
        &mut self,
        scene: &mut DebugScene,
        opts: &DebugOverlayOptions,
        cameras: &[CameraSpec],
    ) -> Result<(), RoboticsWorldError> {
        self.populate_debug_scene_full(scene, opts, cameras, None, None, None, None)
    }

    /// Populate a backend-neutral headless [`DebugScene`] with all live world overlays,
    /// camera frustums, optional active perturbation spring `(link, &PerturbState)`,
    /// optional sensor scene + bindings (for rangefinder rays), and optional link labels (`R5`).
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    pub fn populate_debug_scene_full(
        &mut self,
        scene: &mut DebugScene,
        opts: &DebugOverlayOptions,
        cameras: &[CameraSpec],
        perturb: Option<(usize, &PerturbState)>,
        sensor_scene: Option<&SensorScene>,
        sensor_bindings: Option<&[SensorBinding]>,
        link_names: Option<&[String]>,
    ) -> Result<(), RoboticsWorldError> {
        let base = BaseState::stationary(Se3::identity());
        let fk = forward_kinematics_into(
            &self.model,
            base,
            &self.qpos,
            &self.qvel,
            &mut self.art_ws,
        )
        .map_err(RoboticsWorldError::Articulated)?;
        let link_poses: Vec<Se3> = fk.world_from_link.to_vec();

        if opts.show_contacts {
            for (ci, c) in self.last_contacts.iter().enumerate() {
                if c.regime == ContactRegime::Separated {
                    continue;
                }
                let tan_world = [
                    c.friction_force[0] * c.tangent1[0] + c.friction_force[1] * c.tangent2[0],
                    c.friction_force[0] * c.tangent1[1] + c.friction_force[1] * c.tangent2[1],
                    c.friction_force[0] * c.tangent1[2] + c.friction_force[1] * c.tangent2[2],
                ];
                let mu = if c.condim != ContactDim::Normal1 {
                    c.friction[0].max(0.0)
                } else {
                    0.0
                };
                scene
                    .add_contact_overlay(
                        c.position,
                        c.normal,
                        c.normal_force_n,
                        tan_world,
                        mu,
                        opts.contact_disc_radius_m,
                        opts.force_scale_m_per_n,
                        Some(ci as u32),
                    )
                    .map_err(RoboticsWorldError::DebugScene)?;
            }
        }

        if opts.show_inertia_boxes {
            let ntree = self.model.tree_count();
            let mut tree_island = vec![usize::MAX; ntree];
            for (iid, island) in self.last_islands.iter().enumerate() {
                for &tid in &island.trees {
                    if tid < ntree {
                        tree_island[tid] = iid;
                    }
                }
            }
            let base_unconstrained = self.last_islands.len();
            for (li, link) in self.model.links().iter().enumerate() {
                let inertia = link.inertia();
                let pose = link_poses[li];
                let com_world_v = pose
                    .transform_point(inertia.center_of_mass())
                    .map_err(|_| RoboticsWorldError::Invalid("non-finite link CoM world pos"))?;
                let (principal, local_axes) = sym3_eigen(inertia.inertia_com().m);
                let rot = pose.rotation();
                let mut world_axes = [[0.0_f64; 3]; 3];
                for k in 0..3 {
                    let a_loc = Vec3::new(local_axes[k][0], local_axes[k][1], local_axes[k][2]);
                    let a_w = rot.rotate(a_loc).map_err(|_| {
                        RoboticsWorldError::Invalid("non-finite principal inertia axis")
                    })?;
                    world_axes[k] = [a_w.x, a_w.y, a_w.z];
                }
                let (island_id, is_sleeping) = match self.model.tree_id(li) {
                    Some(tid) => {
                        let iid = if tree_island[tid] != usize::MAX {
                            tree_island[tid]
                        } else {
                            base_unconstrained + tid
                        };
                        (iid, !self.tree_awake[tid])
                    }
                    None => (base_unconstrained + ntree, true),
                };
                scene
                    .add_inertia_box(
                        [com_world_v.x, com_world_v.y, com_world_v.z],
                        world_axes,
                        inertia.mass(),
                        principal,
                        opts.scale_inertia_by_water_density,
                        island_id,
                        is_sleeping,
                        Some(li as u32),
                    )
                    .map_err(RoboticsWorldError::DebugScene)?;
            }
        }

        if opts.show_joint_limits {
            let margin = self.config.limit_engage_margin.max(1.0e-6);
            for (li, link) in self.model.links().iter().enumerate() {
                if !link.joint().is_scalar() {
                    continue;
                }
                let (Some(lim), Some(qa)) = (link.joint().limits(), self.model.qpos_adr(li)) else {
                    continue;
                };
                let q = self.qpos[qa];
                let min_clear = (q - lim.lower()).min(lim.upper() - q);
                let frc = self.last_joint_limit_frc.get(li).copied().unwrap_or(0.0);
                let engage = if frc > 0.0 || min_clear <= 0.0 {
                    1.0
                } else if min_clear < margin {
                    (1.0 - min_clear / margin).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let p = link_poses[li].translation();
                scene
                    .push(DebugPrimitive {
                        category: DebugCategory::JointLimit,
                        object_id: Some(li as u32),
                        color: perceptual_heatmap_rgba(engage, 0.90),
                        kind: DebugPrimitiveKind::Sphere {
                            center: [p.x, p.y, p.z],
                            radius: (0.65 * opts.contact_disc_radius_m).max(0.004),
                        },
                    })
                    .map_err(RoboticsWorldError::DebugScene)?;
            }
        }

        if opts.show_tendons {
            for (ti, tendon) in self.tendons.iter().enumerate() {
                let TendonKind::Spatial { path, .. } = &tendon.spec().kind else {
                    continue;
                };
                let mut pts = Vec::with_capacity(path.len());
                for item in path {
                    if let SpatialPathItem::Site(site) = item {
                        let p_loc =
                            Vec3::new(site.local_pos[0], site.local_pos[1], site.local_pos[2]);
                        let p_w = match site.link {
                            Some(li) => link_poses[li].transform_point(p_loc).map_err(|_| {
                                RoboticsWorldError::Invalid("non-finite tendon site pose")
                            })?,
                            None => p_loc,
                        };
                        pts.push([p_w.x, p_w.y, p_w.z]);
                    }
                }
                let lim_frc = self.last_tendon_limit_frc.get(ti).copied().unwrap_or(0.0);
                let tension_ratio = if lim_frc > 0.0 {
                    (lim_frc / (lim_frc + 10.0)).clamp(0.0, 1.0)
                } else if let Some(lim) = tendon.spec().limits {
                    let span = (lim.range[1] - lim.range[0]).abs();
                    let cur = self.last_tendon_lengths.get(ti).copied().unwrap_or(lim.range[0]);
                    if span > 1.0e-12 {
                        ((cur - lim.range[0]) / span).clamp(0.0, 1.0)
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                scene
                    .add_tendon_polyline(&pts, opts.tendon_radius_m, tension_ratio, Some(ti as u32))
                    .map_err(RoboticsWorldError::DebugScene)?;
            }
        }

        if opts.show_cameras {
            for (ci, cam) in cameras.iter().enumerate() {
                if cam.resolution[0] == 0 || cam.resolution[1] == 0 {
                    continue;
                }
                let world_cam = match cam.body {
                    Some(li) if li < link_poses.len() => link_poses[li]
                        .compose(cam.local_pose)
                        .map_err(|_| RoboticsWorldError::Invalid("non-finite camera pose"))?,
                    None => cam.local_pose,
                    Some(_) => {
                        return Err(RoboticsWorldError::Invalid(
                            "camera body link index out of range",
                        ));
                    }
                };
                let o = world_cam.translation();
                let rot = world_cam.rotation();
                let rx = rot
                    .rotate(Vec3::new(1.0, 0.0, 0.0))
                    .map_err(|_| RoboticsWorldError::Invalid("non-finite camera right axis"))?;
                let ry = rot
                    .rotate(Vec3::new(0.0, 1.0, 0.0))
                    .map_err(|_| RoboticsWorldError::Invalid("non-finite camera up axis"))?;
                let rz = rot
                    .rotate(Vec3::new(0.0, 0.0, -1.0))
                    .map_err(|_| RoboticsWorldError::Invalid("non-finite camera forward axis"))?;
                let aspect = f64::from(cam.resolution[0]) / f64::from(cam.resolution[1]);
                let fovy_rad = match (cam.intrinsic, cam.sensor_size) {
                    (Some([_, fy]), Some([_, sy])) if fy > 0.0 && sy > 0.0 => {
                        2.0 * det::atan2(0.5 * sy, fy)
                    }
                    _ => cam.fovy_deg * (core::f64::consts::PI / 180.0),
                };
                scene
                    .add_camera_frustum(
                        [o.x, o.y, o.z],
                        [rx.x, rx.y, rx.z],
                        [ry.x, ry.y, ry.z],
                        [rz.x, rz.y, rz.z],
                        fovy_rad,
                        aspect,
                        opts.camera_clip_m[0],
                        opts.camera_clip_m[1],
                        [0.35, 0.85, 0.98, 0.90],
                        Some(ci as u32),
                    )
                    .map_err(RoboticsWorldError::DebugScene)?;
            }
        }

        if opts.show_joint_axes {
            let axis_len = opts.axis_length_m.max(0.02);
            let axis_rad = (0.18 * opts.contact_disc_radius_m).max(0.0025);
            for (li, link) in self.model.links().iter().enumerate() {
                let s = link.joint().motion_subspace();
                let (axis_local, color) = match link.joint().kind() {
                    JointKind::Revolute => (s.angular, [0.22, 0.62, 0.98, 0.95]),
                    JointKind::Prismatic => (s.linear, [0.22, 0.90, 0.45, 0.95]),
                    JointKind::Helical => (s.angular, [0.75, 0.38, 0.98, 0.95]),
                    JointKind::Fixed | JointKind::Ball | JointKind::Free => continue,
                };
                let norm = det::sqrt(
                    axis_local.x * axis_local.x
                        + axis_local.y * axis_local.y
                        + axis_local.z * axis_local.z,
                );
                if norm <= 1.0e-12 {
                    continue;
                }
                let unit_local =
                    Vec3::new(axis_local.x / norm, axis_local.y / norm, axis_local.z / norm);
                let p = link_poses[li].translation();
                let aw = link_poses[li]
                    .rotation()
                    .rotate(unit_local)
                    .map_err(|_| RoboticsWorldError::Invalid("non-finite joint axis"))?;
                scene
                    .push(DebugPrimitive {
                        category: DebugCategory::JointAxis,
                        object_id: Some(li as u32),
                        color,
                        kind: DebugPrimitiveKind::Arrow {
                            origin: [p.x, p.y, p.z],
                            tip: [
                                p.x + aw.x * axis_len,
                                p.y + aw.y * axis_len,
                                p.z + aw.z * axis_len,
                            ],
                            radius: axis_rad,
                        },
                    })
                    .map_err(RoboticsWorldError::DebugScene)?;
            }
        }

        if opts.show_com_plumb {
            let mut total_mass = 0.0_f64;
            let mut weighted_com = [0.0_f64; 3];
            for (li, link) in self.model.links().iter().enumerate() {
                let m = link.inertia().mass();
                if m > 0.0 && m.is_finite() {
                    let c_w = link_poses[li]
                        .transform_point(link.inertia().center_of_mass())
                        .map_err(|_| RoboticsWorldError::Invalid("non-finite CoM point"))?;
                    total_mass += m;
                    weighted_com[0] += m * c_w.x;
                    weighted_com[1] += m * c_w.y;
                    weighted_com[2] += m * c_w.z;
                }
            }
            if total_mass > 0.0 {
                let com = [
                    weighted_com[0] / total_mass,
                    weighted_com[1] / total_mass,
                    weighted_com[2] / total_mass,
                ];
                let mut floor_z = 0.0_f64;
                for g in &self.geoms {
                    if g.enabled
                        && g.link.is_none()
                        && g.mocap_body.is_none()
                        && matches!(g.shape, WorldShape::Primitive(ColliderShape::Plane))
                    {
                        floor_z = g.local_pose.translation().z;
                        break;
                    }
                }
                scene
                    .add_com_plumb(
                        com,
                        floor_z,
                        (0.9 * opts.contact_disc_radius_m).max(0.008),
                        None,
                    )
                    .map_err(RoboticsWorldError::DebugScene)?;
            }
        }

        if opts.show_actuator_gauges {
            let gauge_len = opts.axis_length_m.max(0.04);
            let gauge_rad = (0.35 * opts.contact_disc_radius_m).max(0.004);
            for (li, link) in self.model.links().iter().enumerate() {
                if !link.joint().is_scalar() {
                    continue;
                }
                let Some(va) = self.model.dof_index(li) else {
                    continue;
                };
                let frc = self.last_qfrc_actuator.get(va).copied().unwrap_or(0.0);
                let ratio = if let Some(Some([lo, hi])) = self.joint_actuator_frc_ranges.get(li) {
                    let cap = lo.abs().max(hi.abs()).max(1.0e-9);
                    (frc.abs() / cap).clamp(0.0, 1.0)
                } else {
                    (frc.abs() / (frc.abs() + 10.0)).clamp(0.0, 1.0)
                };
                let p = link_poses[li].translation();
                let s = link.joint().motion_subspace();
                let local_dir = match link.joint().kind() {
                    JointKind::Prismatic => s.linear,
                    _ => s.angular,
                };
                let dn = det::sqrt(
                    local_dir.x * local_dir.x
                        + local_dir.y * local_dir.y
                        + local_dir.z * local_dir.z,
                );
                let dir_w = if dn > 1.0e-12 {
                    link_poses[li]
                        .rotation()
                        .rotate(Vec3::new(
                            local_dir.x / dn,
                            local_dir.y / dn,
                            local_dir.z / dn,
                        ))
                        .map_err(|_| RoboticsWorldError::Invalid("non-finite gauge axis"))?
                } else {
                    Vec3::new(0.0, 0.0, 1.0)
                };
                let sign = if frc < 0.0 { -1.0 } else { 1.0 };
                let half_len = 0.5 * gauge_len * (0.2 + 0.8 * ratio);
                let ax = [sign * dir_w.x, sign * dir_w.y, sign * dir_w.z];
                scene
                    .push(DebugPrimitive {
                        category: DebugCategory::ActuatorGauge,
                        object_id: Some(li as u32),
                        color: perceptual_heatmap_rgba(ratio, 0.92),
                        kind: DebugPrimitiveKind::Cylinder {
                            center: [
                                p.x + ax[0] * half_len,
                                p.y + ax[1] * half_len,
                                p.z + ax[2] * half_len,
                            ],
                            axis: ax,
                            radius: gauge_rad,
                            half_length: half_len,
                        },
                    })
                    .map_err(RoboticsWorldError::DebugScene)?;
            }
        }

        if opts.show_perturb_spring
            && let Some((link_idx, ps)) = perturb
            && ps.mode.is_active()
            && link_idx < link_poses.len()
        {
            let anchor = link_poses[link_idx]
                .transform_point(Vec3::new(ps.local_pos[0], ps.local_pos[1], ps.local_pos[2]))
                .map_err(|_| RoboticsWorldError::Invalid("non-finite perturb anchor"))?;
            let a = [anchor.x, anchor.y, anchor.z];
            let target = ps.ref_sel_pos;
            scene
                .push(DebugPrimitive {
                    category: DebugCategory::PerturbSpring,
                    object_id: Some(link_idx as u32),
                    color: [1.0, 0.45, 0.15, 0.95],
                    kind: DebugPrimitiveKind::Arrow {
                        origin: a,
                        tip: target,
                        radius: (0.25 * opts.contact_disc_radius_m).max(0.003),
                    },
                })
                .map_err(RoboticsWorldError::DebugScene)?;
        }

        if opts.show_equality_anchors {
            let anchor_rad = (0.45 * opts.contact_disc_radius_m).max(0.004);
            let active = self.equalities.eq_active();
            for (ei, eq) in self.equalities.constraints().iter().enumerate() {
                if !active.get(ei).copied().unwrap_or(true) {
                    continue;
                }
                let endpoints = match eq {
                    EqualityConstraint::Connect {
                        link_a,
                        anchor_a,
                        link_b,
                        anchor_b,
                    }
                    | EqualityConstraint::Weld {
                        link_a,
                        anchor_a,
                        link_b,
                        anchor_b,
                        ..
                    }
                    | EqualityConstraint::Distance {
                        link_a,
                        anchor_a,
                        link_b,
                        anchor_b,
                        ..
                    } => {
                        if *link_a >= link_poses.len() {
                            None
                        } else {
                            let pa = link_poses[*link_a].transform_point(*anchor_a).map_err(|_| {
                                RoboticsWorldError::Invalid("non-finite equality anchor_a")
                            })?;
                            let pb = match link_b {
                                Some(lb) if *lb < link_poses.len() => link_poses[*lb]
                                    .transform_point(*anchor_b)
                                    .map_err(|_| {
                                        RoboticsWorldError::Invalid("non-finite equality anchor_b")
                                    })?,
                                None => *anchor_b,
                                Some(_) => continue,
                            };
                            Some(([pa.x, pa.y, pa.z], [pb.x, pb.y, pb.z]))
                        }
                    }
                    _ => None,
                };
                if let Some((pa, pb)) = endpoints {
                    let eq_color = [0.95, 0.30, 0.85, 0.92];
                    scene
                        .push(DebugPrimitive {
                            category: DebugCategory::EqualityAnchor,
                            object_id: Some(ei as u32),
                            color: eq_color,
                            kind: DebugPrimitiveKind::Sphere {
                                center: pa,
                                radius: anchor_rad,
                            },
                        })
                        .map_err(RoboticsWorldError::DebugScene)?;
                    scene
                        .push(DebugPrimitive {
                            category: DebugCategory::EqualityAnchor,
                            object_id: Some(ei as u32),
                            color: eq_color,
                            kind: DebugPrimitiveKind::Sphere {
                                center: pb,
                                radius: anchor_rad,
                            },
                        })
                        .map_err(RoboticsWorldError::DebugScene)?;
                    scene
                        .push(DebugPrimitive {
                            category: DebugCategory::EqualityAnchor,
                            object_id: Some(ei as u32),
                            color: eq_color,
                            kind: DebugPrimitiveKind::Line { start: pa, end: pb },
                        })
                        .map_err(RoboticsWorldError::DebugScene)?;
                }
            }
        }

        if opts.show_rangefinder_rays
            && let (Some(s_scene), Some(s_bindings)) = (sensor_scene, sensor_bindings)
        {
            self.ensure_hull_ray_bvhs()?;
            let (ray_geoms, _slot_to_gid) = self.build_ray_geoms(&link_poses)?;
            let mut ws = MultiRayWorkspace::with_capacity(ray_geoms.len());
            let mut ray_out = MultiRayOutput::with_capacity(1, RayDataFieldMask::DIST);
            for (bi, b) in s_bindings.iter().enumerate() {
                let site_id = match b.kind {
                    RoboticsSensorKind::Rangefinder { site }
                    | RoboticsSensorKind::RangefinderFields { site, .. } => site,
                    _ => continue,
                };
                let Some(s) = s_scene.sites.get(site_id) else {
                    continue;
                };
                let site_pose = match s.body {
                    None => s.local_pose,
                    Some(li) if li < link_poses.len() => link_poses[li]
                        .compose(s.local_pose)
                        .map_err(|_| RoboticsWorldError::Invalid("non-finite site pose"))?,
                    Some(_) => continue,
                };
                let o = site_pose.translation();
                let rm = site_pose.rotation().matrix();
                let origin_w = [o.x, o.y, o.z];
                let dir_w = [rm.m[2], rm.m[5], rm.m[8]];
                let cutoff = b.cutoff.filter(|c| c.is_finite() && *c > 0.0).unwrap_or(5.0);
                let ray_opts = MultiRayOptions {
                    include_static: s.body.is_some(),
                    exclude_body: s.body.map(|li| (li + 1) as u32),
                    cutoff,
                    field_mask: RayDataFieldMask::DIST,
                    ..MultiRayOptions::DEFAULT
                };
                query_multi_ray(
                    &ray_geoms,
                    origin_w,
                    &[dir_w],
                    &ray_opts,
                    &mut ws,
                    &mut ray_out,
                )
                .map_err(RoboticsWorldError::RayBatch)?;
                let hit = ray_out
                    .geom_ids()
                    .first()
                    .copied()
                    .unwrap_or(-1)
                    >= 0;
                let dist = if hit {
                    ray_out.distance(0).filter(|d| d.is_finite() && *d >= 0.0).unwrap_or(cutoff)
                } else {
                    cutoff
                };
                let end = [
                    origin_w[0] + dir_w[0] * dist,
                    origin_w[1] + dir_w[1] * dist,
                    origin_w[2] + dir_w[2] * dist,
                ];
                let ray_color = if hit {
                    [1.0, 0.25, 0.25, 0.90]
                } else {
                    [0.35, 0.90, 0.35, 0.65]
                };
                scene
                    .push(DebugPrimitive {
                        category: DebugCategory::RangefinderRay,
                        object_id: Some(bi as u32),
                        color: ray_color,
                        kind: DebugPrimitiveKind::Line {
                            start: origin_w,
                            end,
                        },
                    })
                    .map_err(RoboticsWorldError::DebugScene)?;
                if hit {
                    scene
                        .push(DebugPrimitive {
                            category: DebugCategory::RangefinderRay,
                            object_id: Some(bi as u32),
                            color: [1.0, 0.15, 0.15, 0.95],
                            kind: DebugPrimitiveKind::Sphere {
                                center: end,
                                radius: (0.40 * opts.contact_disc_radius_m).max(0.003),
                            },
                        })
                        .map_err(RoboticsWorldError::DebugScene)?;
                }
            }
        }

        if opts.show_bvh_bounds {
            for (gid, g) in self.geoms.iter().enumerate() {
                if !g.enabled {
                    continue;
                }
                let world_pose = self.geom_world_pose_with_links(gid, &link_poses)?;
                let cpose = se3_to_collider_pose(world_pose)?;
                let bounds =
                    GeomLocalBounds::from_shape_in_body_frame(&g.shape.as_sap_shape(), &cpose);
                if bounds.is_infinite() {
                    continue;
                }
                let color = if g.link.is_none() && g.mocap_body.is_none() {
                    [0.45, 0.72, 0.95, 0.65]
                } else {
                    [0.95, 0.78, 0.25, 0.75]
                };
                scene
                    .add_aabb_wireframe(
                        bounds.min(),
                        bounds.max(),
                        color,
                        DebugCategory::BvhBounds,
                        Some(gid as u32),
                    )
                    .map_err(RoboticsWorldError::DebugScene)?;
            }
        }

        if opts.show_frame_axes {
            let axis_len = opts.axis_length_m.max(0.01);
            let axis_rad = (0.14 * opts.contact_disc_radius_m).max(0.002);
            for (li, pose) in link_poses.iter().enumerate() {
                let p = pose.translation();
                let rm = pose.rotation().matrix();
                let axes = [
                    [rm.m[0], rm.m[3], rm.m[6]],
                    [rm.m[1], rm.m[4], rm.m[7]],
                    [rm.m[2], rm.m[5], rm.m[8]],
                ];
                scene
                    .add_frame_axes([p.x, p.y, p.z], axes, axis_len, axis_rad, Some(li as u32))
                    .map_err(RoboticsWorldError::DebugScene)?;
            }
        }

        if opts.show_labels_3d {
            let _ = link_names;
            for (li, pose) in link_poses.iter().enumerate() {
                let p = pose.translation();
                scene
                    .push(DebugPrimitive {
                        category: DebugCategory::Label3d,
                        object_id: Some(li as u32),
                        color: [0.96, 0.96, 0.98, 0.95],
                        kind: DebugPrimitiveKind::Label3d {
                            position: [p.x, p.y, p.z + 0.03],
                            code: li as u32,
                        },
                    })
                    .map_err(RoboticsWorldError::DebugScene)?;
            }
        }

        Ok(())
    }

    /// Evaluate one stage (`Pos`, `Vel`, or `Acc`) of `fs_mbd::sensors` at the
    /// current world state, supplying live solved contact forces (`last_contacts`),
    /// tendon states (`last_tendon_lengths`, `last_tendon_velocities`), and automatic
    /// full-scene geometry overrides for `Rangefinder`, `GeomDist`, `GeomNormal`, and
    /// `GeomFromTo` across all 7 [`WorldShape`] variants and general convex primitive pairs.
    pub fn evaluate_sensors(
        &mut self,
        scene: &SensorScene,
        bindings: &[SensorBinding],
        stage: SensorStage,
        out: &mut [f64],
    ) -> Result<usize, RoboticsWorldError> {
        self.evaluate_sensors_with_geom_map(scene, bindings, stage, None, out)
    }

    /// Evaluate a [`SensorStage`] with an explicit mapping from `scene.geoms[sgid]` to
    /// `Option<world_geom_id>` (used by MJCF scenes where visual-only geoms remain in
    /// `SensorScene::geoms` while only colliding geoms are registered in [`RoboticsWorld`]).
    pub fn evaluate_sensors_with_geom_map(
        &mut self,
        scene: &SensorScene,
        bindings: &[SensorBinding],
        stage: SensorStage,
        sensor_geom_to_world_geom: Option<&[Option<usize>]>,
        out: &mut [f64],
    ) -> Result<usize, RoboticsWorldError> {
        self.evaluate_sensors_with_geom_and_mocap_map(
            scene,
            bindings,
            stage,
            sensor_geom_to_world_geom,
            None,
            out,
        )
    }

    /// Evaluate one stage (`Pos`, `Vel`, or `Acc`) of `fs_mbd::sensors` with optional
    /// geom/mocap maps and extended `R3` context (`site_meshes`, extra elastic potential
    /// energy, scoped `SensorPlugin`, and scoped `UserSensorCallback`).
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_sensors_extended(
        &mut self,
        scene: &SensorScene,
        bindings: &[SensorBinding],
        stage: SensorStage,
        sensor_geom_to_world_geom: Option<&[Option<usize>]>,
        site_to_mocap_body: Option<&[Option<usize>]>,
        extra: &SensorExtraEval<'_>,
        out: &mut [f64],
    ) -> Result<usize, RoboticsWorldError> {
        self.evaluate_sensors_with_maps_impl(
            scene,
            bindings,
            stage,
            sensor_geom_to_world_geom,
            site_to_mocap_body,
            extra,
            out,
        )
    }

    #[cfg(feature = "robotics-import")]
    pub(crate) fn evaluate_sensors_with_geom_and_mocap_map(
        &mut self,
        scene: &SensorScene,
        bindings: &[SensorBinding],
        stage: SensorStage,
        sensor_geom_to_world_geom: Option<&[Option<usize>]>,
        site_to_mocap_body: Option<&[Option<usize>]>,
        out: &mut [f64],
    ) -> Result<usize, RoboticsWorldError> {
        self.evaluate_sensors_with_maps_impl(
            scene,
            bindings,
            stage,
            sensor_geom_to_world_geom,
            site_to_mocap_body,
            &SensorExtraEval::default(),
            out,
        )
    }

    #[cfg(not(feature = "robotics-import"))]
    fn evaluate_sensors_with_geom_and_mocap_map(
        &mut self,
        scene: &SensorScene,
        bindings: &[SensorBinding],
        stage: SensorStage,
        sensor_geom_to_world_geom: Option<&[Option<usize>]>,
        site_to_mocap_body: Option<&[Option<usize>]>,
        out: &mut [f64],
    ) -> Result<usize, RoboticsWorldError> {
        self.evaluate_sensors_with_maps_impl(
            scene,
            bindings,
            stage,
            sensor_geom_to_world_geom,
            site_to_mocap_body,
            &SensorExtraEval::default(),
            out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_sensors_with_maps_impl(
        &mut self,
        scene: &SensorScene,
        bindings: &[SensorBinding],
        stage: SensorStage,
        sensor_geom_to_world_geom: Option<&[Option<usize>]>,
        site_to_mocap_body: Option<&[Option<usize>]>,
        extra: &SensorExtraEval<'_>,
        out: &mut [f64],
    ) -> Result<usize, RoboticsWorldError> {
        let base = BaseState::stationary(Se3::identity());
        let fk = forward_kinematics_into(
            &self.model,
            base,
            &self.qpos,
            &self.qvel,
            &mut self.art_ws,
        )
        .map_err(RoboticsWorldError::Articulated)?;
        let kin = Kinematics {
            world_from_link: fk.world_from_link.to_vec(),
            body_twist: fk.body_twist.to_vec(),
        };
        if stage == SensorStage::Pos {
            self.sensor_cache.begin_step();
        }
        let gravity = Vec3::new(
            self.config.gravity_world[0],
            self.config.gravity_world[1],
            self.config.gravity_world[2],
        );
        let overrides = if stage == SensorStage::Pos {
            self.collect_sensor_geometry_overrides(
                scene,
                bindings,
                base,
                gravity,
                &kin,
                sensor_geom_to_world_geom,
                site_to_mocap_body,
            )?
        } else {
            SensorGeometryOverrides {
                pair_overrides: Vec::new(),
                rf_overrides: Vec::new(),
                site_ray_overrides: Vec::new(),
                camera_rf_bufs: Vec::new(),
            }
        };
        let cam_rf_refs: Vec<CameraRangefinderSample<'_>> = overrides
            .camera_rf_bufs
            .iter()
            .map(|(cam, mask, buf)| CameraRangefinderSample {
                camera: *cam,
                data_mask: *mask,
                packed: buf.as_slice(),
            })
            .collect();
        let sensor_contacts = build_sensor_contacts(&self.last_contacts);
        let mut inputs = SensorInputs::minimal(
            self.time_s,
            base,
            &self.qpos,
            &self.qvel,
            &self.qacc_last,
            gravity,
            &kin,
        );
        inputs.magnetic_world = self.config.magnetic_world;
        inputs.contacts = &sensor_contacts;
        if self.equalities.active_row_count() > 0
            && self.last_eq_multipliers.len() == self.equalities.active_row_count()
        {
            inputs.equalities = Some((&self.equalities, &self.last_eq_multipliers));
        }
        inputs.actuator_pos = &self.last_actuator_pos;
        inputs.actuator_vel = &self.last_actuator_vel;
        inputs.actuator_frc = &self.last_actuator_frc;
        inputs.qfrc_actuator = &self.last_qfrc_actuator;
        inputs.joint_limit_pos = &self.last_joint_limit_pos;
        inputs.joint_limit_vel = &self.last_joint_limit_vel;
        inputs.joint_limit_frc = &self.last_joint_limit_frc;
        inputs.tendon_pos = &self.last_tendon_lengths;
        inputs.tendon_vel = &self.last_tendon_velocities;
        inputs.tendon_limit_pos = &self.last_tendon_limit_pos;
        inputs.tendon_limit_vel = &self.last_tendon_limit_vel;
        inputs.tendon_limit_frc = &self.last_tendon_limit_frc;
        let mut spatial_tendon_wrenches: Vec<SpatialTendonWrench> = Vec::new();
        for (ti, &f_ten) in self.last_tendon_scalar_forces.iter().enumerate() {
            if f_ten != 0.0 && ti < self.tendon_ws.len() {
                self.tendon_ws[ti].append_spatial_wrenches(f_ten, &mut spatial_tendon_wrenches);
            }
        }
        inputs.tendon_wrenches = &spatial_tendon_wrenches;
        inputs.pair_distance_overrides = &overrides.pair_overrides;
        inputs.rangefinder_overrides = &overrides.rf_overrides;
        inputs.site_ray_overrides = &overrides.site_ray_overrides;
        inputs.camera_rangefinder_overrides = &cam_rf_refs;
        inputs.site_meshes = extra.site_meshes;
        inputs.extra_potential_energy_j =
            self.tendon_spring_potential_energy_j() + extra.extra_potential_energy_j;
        inputs.tree_awake = if self.config.enable_sleep {
            &self.tree_awake
        } else {
            &[]
        };
        inputs.plugin_evaluator = extra.plugin_evaluator;
        inputs.user_evaluator = extra.user_evaluator;
        evaluate_stage(
            &self.model,
            scene,
            &inputs,
            bindings,
            stage,
            &mut self.sensor_cache,
            out,
        )
        .map_err(RoboticsWorldError::Sensor)
    }

    /// Evaluate all 3 sensor stages (`Pos`, `Vel`, `Acc`) in one pass and record
    /// the cutoff-clamped noiseless readouts into a delayed/multi-rate
    /// [`RoboticsSensorBank`] at `self.time_s()`.
    ///
    /// Returns the number of sensor channels that committed a sample on this tick.
    pub fn record_sensor_bank(
        &mut self,
        scene: &SensorScene,
        bindings: &[SensorBinding],
        bank: &mut RoboticsSensorBank,
    ) -> Result<usize, RoboticsWorldError> {
        self.record_sensor_bank_with_geom_map(scene, bindings, None, bank)
    }

    /// Variant of [`Self::record_sensor_bank`] accepting an explicit mapping from
    /// `scene.geoms[sgid]` to `Option<world_geom_id>`.
    pub fn record_sensor_bank_with_geom_map(
        &mut self,
        scene: &SensorScene,
        bindings: &[SensorBinding],
        sensor_geom_to_world_geom: Option<&[Option<usize>]>,
        bank: &mut RoboticsSensorBank,
    ) -> Result<usize, RoboticsWorldError> {
        self.record_sensor_bank_with_maps_impl(
            scene,
            bindings,
            sensor_geom_to_world_geom,
            None,
            &SensorExtraEval::default(),
            bank,
        )
    }

    /// Variant of [`Self::record_sensor_bank`] supplying extended `R3` sensor context
    /// (`site_meshes`, extra elastic potential energy, scoped `SensorPlugin`, `UserSensorCallback`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_sensor_bank_extended(
        &mut self,
        scene: &SensorScene,
        bindings: &[SensorBinding],
        sensor_geom_to_world_geom: Option<&[Option<usize>]>,
        site_to_mocap_body: Option<&[Option<usize>]>,
        extra: &SensorExtraEval<'_>,
        bank: &mut RoboticsSensorBank,
    ) -> Result<usize, RoboticsWorldError> {
        self.record_sensor_bank_with_maps_impl(
            scene,
            bindings,
            sensor_geom_to_world_geom,
            site_to_mocap_body,
            extra,
            bank,
        )
    }

    #[cfg(feature = "robotics-import")]
    pub(crate) fn record_sensor_bank_with_geom_and_mocap_map(
        &mut self,
        scene: &SensorScene,
        bindings: &[SensorBinding],
        sensor_geom_to_world_geom: Option<&[Option<usize>]>,
        site_to_mocap_body: Option<&[Option<usize>]>,
        bank: &mut RoboticsSensorBank,
    ) -> Result<usize, RoboticsWorldError> {
        self.record_sensor_bank_with_maps_impl(
            scene,
            bindings,
            sensor_geom_to_world_geom,
            site_to_mocap_body,
            &SensorExtraEval::default(),
            bank,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn record_sensor_bank_with_maps_impl(
        &mut self,
        scene: &SensorScene,
        bindings: &[SensorBinding],
        sensor_geom_to_world_geom: Option<&[Option<usize>]>,
        site_to_mocap_body: Option<&[Option<usize>]>,
        extra: &SensorExtraEval<'_>,
        bank: &mut RoboticsSensorBank,
    ) -> Result<usize, RoboticsWorldError> {
        let width = bank.total_dim();
        if self.sensor_raw_buf.len() != width {
            self.sensor_raw_buf.resize(width, 0.0);
            self.sensor_raw_buf.fill(0.0);
        } else if !self.config.enable_sleep {
            self.sensor_raw_buf.fill(0.0);
        }

        let base = BaseState::stationary(Se3::identity());
        let fk = forward_kinematics_into(
            &self.model,
            base,
            &self.qpos,
            &self.qvel,
            &mut self.art_ws,
        )
        .map_err(RoboticsWorldError::Articulated)?;
        let kin = Kinematics {
            world_from_link: fk.world_from_link.to_vec(),
            body_twist: fk.body_twist.to_vec(),
        };
        self.sensor_cache.begin_step();
        let gravity = Vec3::new(
            self.config.gravity_world[0],
            self.config.gravity_world[1],
            self.config.gravity_world[2],
        );
        let overrides = self.collect_sensor_geometry_overrides(
            scene,
            bindings,
            base,
            gravity,
            &kin,
            sensor_geom_to_world_geom,
            site_to_mocap_body,
        )?;
        let cam_rf_refs: Vec<CameraRangefinderSample<'_>> = overrides
            .camera_rf_bufs
            .iter()
            .map(|(cam, mask, buf)| CameraRangefinderSample {
                camera: *cam,
                data_mask: *mask,
                packed: buf.as_slice(),
            })
            .collect();
        let sensor_contacts = build_sensor_contacts(&self.last_contacts);
        let mut inputs = SensorInputs::minimal(
            self.time_s,
            base,
            &self.qpos,
            &self.qvel,
            &self.qacc_last,
            gravity,
            &kin,
        );
        inputs.magnetic_world = self.config.magnetic_world;
        inputs.contacts = &sensor_contacts;
        if self.equalities.active_row_count() > 0
            && self.last_eq_multipliers.len() == self.equalities.active_row_count()
        {
            inputs.equalities = Some((&self.equalities, &self.last_eq_multipliers));
        }
        inputs.actuator_pos = &self.last_actuator_pos;
        inputs.actuator_vel = &self.last_actuator_vel;
        inputs.actuator_frc = &self.last_actuator_frc;
        inputs.qfrc_actuator = &self.last_qfrc_actuator;
        inputs.joint_limit_pos = &self.last_joint_limit_pos;
        inputs.joint_limit_vel = &self.last_joint_limit_vel;
        inputs.joint_limit_frc = &self.last_joint_limit_frc;
        inputs.tendon_pos = &self.last_tendon_lengths;
        inputs.tendon_vel = &self.last_tendon_velocities;
        inputs.tendon_limit_pos = &self.last_tendon_limit_pos;
        inputs.tendon_limit_vel = &self.last_tendon_limit_vel;
        inputs.tendon_limit_frc = &self.last_tendon_limit_frc;
        let mut spatial_tendon_wrenches: Vec<SpatialTendonWrench> = Vec::new();
        for (ti, &f_ten) in self.last_tendon_scalar_forces.iter().enumerate() {
            if f_ten != 0.0 && ti < self.tendon_ws.len() {
                self.tendon_ws[ti].append_spatial_wrenches(f_ten, &mut spatial_tendon_wrenches);
            }
        }
        inputs.tendon_wrenches = &spatial_tendon_wrenches;
        inputs.pair_distance_overrides = &overrides.pair_overrides;
        inputs.rangefinder_overrides = &overrides.rf_overrides;
        inputs.site_ray_overrides = &overrides.site_ray_overrides;
        inputs.camera_rangefinder_overrides = &cam_rf_refs;
        inputs.site_meshes = extra.site_meshes;
        inputs.extra_potential_energy_j =
            self.tendon_spring_potential_energy_j() + extra.extra_potential_energy_j;
        inputs.tree_awake = if self.config.enable_sleep {
            &self.tree_awake
        } else {
            &[]
        };
        inputs.plugin_evaluator = extra.plugin_evaluator;
        inputs.user_evaluator = extra.user_evaluator;
        for stage in [SensorStage::Pos, SensorStage::Vel, SensorStage::Acc] {
            evaluate_stage(
                &self.model,
                scene,
                &inputs,
                bindings,
                stage,
                &mut self.sensor_cache,
                &mut self.sensor_raw_buf,
            )
            .map_err(RoboticsWorldError::Sensor)?;
        }
        bank.record_all(self.time_s, &self.sensor_raw_buf)
            .map_err(RoboticsWorldError::SensorBank)
    }

    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn collect_sensor_geometry_overrides(
        &mut self,
        scene: &SensorScene,
        bindings: &[SensorBinding],
        base: BaseState,
        gravity: Vec3,
        kin: &Kinematics,
        sensor_geom_to_world_geom: Option<&[Option<usize>]>,
        site_to_mocap_body: Option<&[Option<usize>]>,
    ) -> Result<SensorGeometryOverrides, RoboticsWorldError> {
        let mut need_pair_dist = false;
        let mut need_rangefinder = false;
        let mut need_rf_fields = false;
        let mut need_camera_rf = false;
        for b in bindings {
            match b.kind {
                RoboticsSensorKind::GeomDist { .. }
                | RoboticsSensorKind::GeomNormal { .. }
                | RoboticsSensorKind::GeomFromTo { .. } => need_pair_dist = true,
                RoboticsSensorKind::Rangefinder { .. } => need_rangefinder = true,
                RoboticsSensorKind::RangefinderFields { .. } => need_rf_fields = true,
                RoboticsSensorKind::CameraRangefinder { .. } => need_camera_rf = true,
                _ => {}
            }
        }
        if !need_pair_dist && !need_rangefinder && !need_rf_fields && !need_camera_rf {
            return Ok(SensorGeometryOverrides {
                pair_overrides: Vec::new(),
                rf_overrides: Vec::new(),
                site_ray_overrides: Vec::new(),
                camera_rf_bufs: Vec::new(),
            });
        }

        let identity_map = sensor_geom_to_world_geom.is_none()
            && !self.geoms.is_empty()
            && scene.geoms.len() == self.geoms.len()
            && scene.geoms.iter().zip(self.geoms.iter()).all(|(sg, wg)| {
                if sg.body != wg.link {
                    return false;
                }
                match &wg.shape {
                    WorldShape::Primitive(cs) | WorldShape::PrimitiveSdf(cs) => {
                        sg.shape == collider_to_sensor_shape(*cs)
                    }
                    WorldShape::Hull(_)
                    | WorldShape::HeightField(_)
                    | WorldShape::ParametricSdf(_)
                    | WorldShape::OctreeSdf(_)
                    | WorldShape::TriangleMesh(_) => matches!(sg.shape, GeomShape::FrameOnly),
                }
            });

        let n_world_geoms = self.geoms.len();
        let resolve_world_gid = |sgid: usize| -> Option<usize> {
            if let Some(map) = sensor_geom_to_world_geom {
                map.get(sgid).copied().flatten().filter(|&w| w < n_world_geoms)
            } else if identity_map {
                (sgid < n_world_geoms).then_some(sgid)
            } else {
                None
            }
        };

        // 1. Full-scene rangefinder, RangefinderFields, and CameraRangefinder overrides
        //    across all 7 WorldShape variants.
        let mut rf_overrides = Vec::new();
        let mut site_ray_overrides = Vec::new();
        let mut camera_rf_bufs: Vec<(usize, SensorRayDataFieldMask, Vec<f64>)> = Vec::new();
        let world_matches_scene = sensor_geom_to_world_geom.is_some() || identity_map;
        if (need_rangefinder || need_rf_fields || need_camera_rf)
            && !self.geoms.is_empty()
            && world_matches_scene
        {
            let mut rf_sites: Vec<usize> = Vec::new();
            let mut rf_field_sites: Vec<usize> = Vec::new();
            let mut cam_rfs: Vec<(usize, SensorRayDataFieldMask)> = Vec::new();
            for b in bindings {
                match b.kind {
                    RoboticsSensorKind::Rangefinder { site }
                        if site < scene.sites.len() && !rf_sites.contains(&site) =>
                    {
                        rf_sites.push(site);
                    }
                    RoboticsSensorKind::RangefinderFields { site, .. }
                        if site < scene.sites.len() && !rf_field_sites.contains(&site) =>
                    {
                        rf_field_sites.push(site);
                    }
                    RoboticsSensorKind::CameraRangefinder {
                        camera, data_mask, ..
                    }
                        if camera < scene.cameras.len()
                            && !cam_rfs.contains(&(camera, data_mask)) =>
                    {
                        cam_rfs.push((camera, data_mask));
                    }
                    _ => {}
                }
            }
            if !rf_sites.is_empty() || !rf_field_sites.is_empty() || !cam_rfs.is_empty() {
                let has_unmapped_primitives = scene.geoms.iter().enumerate().any(|(sgid, g)| {
                    resolve_world_gid(sgid).is_none() && !matches!(g.shape, GeomShape::FrameOnly)
                });
                self.ensure_hull_ray_bvhs()?;
                let (ray_geoms, _slot_to_gid) = self.build_ray_geoms(&kin.world_from_link)?;
                let mut ws = MultiRayWorkspace::with_capacity(ray_geoms.len());
                let mut ray_out = MultiRayOutput::with_capacity(
                    1,
                    RayDataFieldMask::DIST | RayDataFieldMask::NORMAL,
                );
                let mut scene_probe_cache = if has_unmapped_primitives {
                    Some(SensorEvalCache::new(&self.model))
                } else {
                    None
                };
                for site_id in rf_sites {
                    let s = &scene.sites[site_id];
                    let site_world_pose = match s.body {
                        None => s.local_pose,
                        Some(li) => {
                            if li >= kin.world_from_link.len() {
                                continue;
                            }
                            match kin.world_from_link[li].compose(s.local_pose) {
                                Ok(p) => p,
                                Err(_) => continue,
                            }
                        }
                    };
                    let t = site_world_pose.translation();
                    let r = site_world_pose.rotation().matrix();
                    let origin_w = [t.x, t.y, t.z];
                    let dir_w = [r.m[2], r.m[5], r.m[8]];
                    let nlink = self.model.link_count();
                    let site_mocap = site_to_mocap_body
                        .and_then(|map| map.get(site_id).copied().flatten());
                    let (include_static, exclude_body) = match (s.body, site_mocap) {
                        (Some(li), _) => (true, Some((li + 1) as u32)),
                        (None, Some(mid)) => (true, Some((1 + nlink + mid) as u32)),
                        (None, None) => (false, None),
                    };
                    let opts = MultiRayOptions {
                        include_static,
                        exclude_body,
                        cutoff: f64::INFINITY,
                        field_mask: RayDataFieldMask::DIST,
                        ..MultiRayOptions::DEFAULT
                    };
                    query_multi_ray(
                        &ray_geoms,
                        origin_w,
                        &[dir_w],
                        &opts,
                        &mut ws,
                        &mut ray_out,
                    )
                    .map_err(RoboticsWorldError::RayBatch)?;
                    let gid_i32 = *ray_out.geom_ids().first().unwrap_or(&-1);
                    if gid_i32 >= 0
                        && let Some(d_world) = ray_out.distance(0)
                        && d_world.is_finite()
                        && d_world >= 0.0
                    {
                        let mut best_d = d_world;
                        if let Some(ref mut probe_cache) = scene_probe_cache {
                            let bare = SensorInputs::minimal(
                                self.time_s,
                                base,
                                &self.qpos,
                                &self.qvel,
                                &self.qacc_last,
                                gravity,
                                kin,
                            );
                            let mut prim_out = [-1.0];
                            if evaluate_sensor(
                                &self.model,
                                scene,
                                &bare,
                                RoboticsSensorKind::Rangefinder { site: site_id },
                                None,
                                probe_cache,
                                &mut prim_out,
                            )
                            .is_ok()
                                && prim_out[0].is_finite()
                                && prim_out[0] >= 0.0
                                && prim_out[0] < best_d
                            {
                                best_d = prim_out[0];
                            }
                        }
                        rf_overrides.push(RangefinderSample {
                            site: site_id,
                            distance: best_d,
                        });
                    }
                }
                // 1b. Multi-field site rangefinder overrides (distance + world normal).
                for site_id in rf_field_sites {
                    let s = &scene.sites[site_id];
                    let site_world_pose = match s.body {
                        None => s.local_pose,
                        Some(li) => {
                            if li >= kin.world_from_link.len() {
                                continue;
                            }
                            match kin.world_from_link[li].compose(s.local_pose) {
                                Ok(p) => p,
                                Err(_) => continue,
                            }
                        }
                    };
                    let t = site_world_pose.translation();
                    let r = site_world_pose.rotation().matrix();
                    let origin_w = [t.x, t.y, t.z];
                    let dir_w = [r.m[2], r.m[5], r.m[8]];
                    let nlink = self.model.link_count();
                    let site_mocap = site_to_mocap_body
                        .and_then(|map| map.get(site_id).copied().flatten());
                    let (include_static, exclude_body) = match (s.body, site_mocap) {
                        (Some(li), _) => (true, Some((li + 1) as u32)),
                        (None, Some(mid)) => (true, Some((1 + nlink + mid) as u32)),
                        (None, None) => (false, None),
                    };
                    let opts = MultiRayOptions {
                        include_static,
                        exclude_body,
                        cutoff: f64::INFINITY,
                        field_mask: RayDataFieldMask::DIST | RayDataFieldMask::NORMAL,
                        ..MultiRayOptions::DEFAULT
                    };
                    query_multi_ray(
                        &ray_geoms,
                        origin_w,
                        &[dir_w],
                        &opts,
                        &mut ws,
                        &mut ray_out,
                    )
                    .map_err(RoboticsWorldError::RayBatch)?;
                    let gid_i32 = *ray_out.geom_ids().first().unwrap_or(&-1);
                    let (distance, normal_world) = if gid_i32 >= 0
                        && let Some(d_world) = ray_out.distance(0)
                        && d_world.is_finite()
                        && d_world >= 0.0
                    {
                        (d_world, ray_out.normal(0).unwrap_or([0.0; 3]))
                    } else {
                        (-1.0, [0.0; 3])
                    };
                    site_ray_overrides.push(SiteRaySample {
                        site: site_id,
                        distance,
                        normal_world,
                    });
                }
                // 1c. Camera-grid multi-field rangefinder overrides across all 7 WorldShapes.
                for (cam_id, data_mask) in cam_rfs {
                    let cam = &scene.cameras[cam_id];
                    let width = cam.resolution[0] as usize;
                    let height = cam.resolution[1] as usize;
                    if width == 0 || height == 0 {
                        continue;
                    }
                    let cam_world_pose = match cam.body {
                        None => cam.local_pose,
                        Some(li) => {
                            if li >= kin.world_from_link.len() {
                                continue;
                            }
                            match kin.world_from_link[li].compose(cam.local_pose) {
                                Ok(p) => p,
                                Err(_) => continue,
                            }
                        }
                    };
                    let ct = cam_world_pose.translation();
                    let cam_pos = [ct.x, ct.y, ct.z];
                    let rm = cam_world_pose.rotation().matrix();
                    let cam_z = [rm.m[2], rm.m[5], rm.m[8]];
                    let res_x = width as f64;
                    let res_y = height as f64;
                    let (cx_px, cy_px) = match (cam.principal, cam.sensor_size) {
                        (Some([pcx, pcy]), Some([sx, sy])) if sx > 0.0 && sy > 0.0 => (
                            0.5 * res_x - (pcx / sx) * res_x,
                            0.5 * res_y + (pcy / sy) * res_y,
                        ),
                        (Some([pcx, pcy]), None) => (0.5 * res_x + pcx, 0.5 * res_y + pcy),
                        _ => (0.5 * res_x, 0.5 * res_y),
                    };
                    let (fx, fy) = match (cam.intrinsic, cam.sensor_size) {
                        (Some([ifx, ify]), Some([sx, sy])) if sx > 0.0 && sy > 0.0 => {
                            (ifx / sx * res_x, ify / sy * res_y)
                        }
                        _ => {
                            let f =
                                0.5 / det::tan(cam.fovy_deg * core::f64::consts::PI / 360.0) * res_y;
                            (f, f)
                        }
                    };
                    let n_px = width * height;
                    let mut origins = Vec::with_capacity(if cam.orthographic { n_px } else { 0 });
                    let mut dirs = Vec::with_capacity(n_px);
                    for row in 0..height {
                        for col in 0..width {
                            let u = (col as f64) + 0.5;
                            let v = (row as f64) + 0.5;
                            if cam.orthographic {
                                let extent_y = cam.fovy_deg.max(1.0e-12);
                                let pixel_m = extent_y / res_y;
                                let ox = (u - cx_px) * pixel_m;
                                let oy = -(v - cy_px) * pixel_m;
                                let o_w = [
                                    cam_pos[0] + rm.m[0] * ox + rm.m[1] * oy,
                                    cam_pos[1] + rm.m[3] * ox + rm.m[4] * oy,
                                    cam_pos[2] + rm.m[6] * ox + rm.m[7] * oy,
                                ];
                                origins.push(o_w);
                                dirs.push([-cam_z[0], -cam_z[1], -cam_z[2]]);
                            } else {
                                let dx = (u - cx_px) / fx;
                                let dy = -(v - cy_px) / fy;
                                let dz = -1.0;
                                let dn = det::sqrt(dx * dx + dy * dy + dz * dz).max(1.0e-15);
                                let cx_n = dx / dn;
                                let cy_n = dy / dn;
                                let cz_n = dz / dn;
                                let wx = rm.m[0] * cx_n + rm.m[1] * cy_n + rm.m[2] * cz_n;
                                let wy = rm.m[3] * cx_n + rm.m[4] * cy_n + rm.m[5] * cz_n;
                                let wz = rm.m[6] * cx_n + rm.m[7] * cy_n + rm.m[8] * cz_n;
                                let wn = det::sqrt(wx * wx + wy * wy + wz * wz).max(1.0e-15);
                                dirs.push([wx / wn, wy / wn, wz / wn]);
                            }
                        }
                    }
                    let need_normal = data_mask.contains(SensorRayDataFieldMask::NORMAL);
                    let batch_mask = if need_normal {
                        RayDataFieldMask::DIST | RayDataFieldMask::NORMAL
                    } else {
                        RayDataFieldMask::DIST
                    };
                    let opts = MultiRayOptions {
                        include_static: true,
                        exclude_body: cam.body.map(|li| (li + 1) as u32),
                        cutoff: f64::INFINITY,
                        field_mask: batch_mask,
                        ..MultiRayOptions::DEFAULT
                    };
                    let mut cam_out = MultiRayOutput::with_capacity(n_px, batch_mask);
                    if cam.orthographic {
                        query_multi_ray_per_origin(
                            &ray_geoms,
                            &origins,
                            &dirs,
                            &opts,
                            &mut ws,
                            &mut cam_out,
                        )
                        .map_err(RoboticsWorldError::RayBatch)?;
                    } else {
                        query_multi_ray(
                            &ray_geoms,
                            cam_pos,
                            &dirs,
                            &opts,
                            &mut ws,
                            &mut cam_out,
                        )
                        .map_err(RoboticsWorldError::RayBatch)?;
                    }
                    let stride = data_mask.scalar_dim();
                    let mut packed = vec![0.0_f64; n_px * stride];
                    for idx in 0..n_px {
                        let gid_i32 = cam_out.geom_ids().get(idx).copied().unwrap_or(-1);
                        let (dist, normal_w) = if gid_i32 >= 0
                            && let Some(d_w) = cam_out.distance(idx)
                            && d_w.is_finite()
                            && d_w >= 0.0
                        {
                            let nw = if need_normal {
                                cam_out.normal(idx).unwrap_or([0.0; 3])
                            } else {
                                [0.0; 3]
                            };
                            (d_w, nw)
                        } else {
                            (-1.0, [0.0; 3])
                        };
                        let ray_o = if cam.orthographic {
                            origins[idx]
                        } else {
                            cam_pos
                        };
                        data_mask.fill_raydata(
                            &mut packed[idx * stride..(idx + 1) * stride],
                            dist,
                            ray_o,
                            dirs[idx],
                            normal_w,
                            Some(cam_pos),
                            Some(cam_z),
                        );
                    }
                    camera_rf_bufs.push((cam_id, data_mask, packed));
                }
            }
        }

        // 2. General convex & non-primitive pair-distance overrides for GeomDist/GeomNormal/GeomFromTo.
        let mut pair_overrides = Vec::new();
        if need_pair_dist {
            const UNBOUNDED_DISTMAX_M: f64 = 1.0e9;
            const POINT_PROBE_RADIUS_M: f64 = 1.0e-7;

            // Canonical unordered pair key: (tag_kind: 0=Geom, 1=Site, id).
            let mut unique_pairs: BTreeMap<((u8, usize), (u8, usize)), f64> = BTreeMap::new();
            let mut leaves1: Vec<(u8, usize)> = Vec::new();
            let mut leaves2: Vec<(u8, usize)> = Vec::new();

            for b in bindings {
                let (t1, t2) = match b.kind {
                    RoboticsSensorKind::GeomDist { target1, target2 }
                    | RoboticsSensorKind::GeomNormal { target1, target2 }
                    | RoboticsSensorKind::GeomFromTo { target1, target2 } => (target1, target2),
                    _ => continue,
                };
                let req_distmax = match b.cutoff {
                    Some(c) if c.is_finite() && c > 0.0 => c,
                    _ => UNBOUNDED_DISTMAX_M,
                };
                leaves1.clear();
                leaves2.clear();
                collect_collision_target_leaves(&self.model, scene, t1, &mut leaves1);
                collect_collision_target_leaves(&self.model, scene, t2, &mut leaves2);
                for &la in &leaves1 {
                    for &lb in &leaves2 {
                        let key = if la <= lb { (la, lb) } else { (lb, la) };
                        unique_pairs
                            .entry(key)
                            .and_modify(|prev| {
                                if req_distmax > *prev {
                                    *prev = req_distmax;
                                }
                            })
                            .or_insert(req_distmax);
                    }
                }
            }

            let leaf_tag = |(kind, id): (u8, usize)| -> CollisionTarget {
                if kind == 0 {
                    CollisionTarget::Geom(id)
                } else {
                    CollisionTarget::Site(id)
                }
            };

            let sensor_leaf_shape = |(kind, id): (u8, usize)| -> Option<GeomShape> {
                if kind == 0 {
                    scene.geoms.get(id).map(|g| g.shape)
                } else {
                    scene.sites.get(id).map(|s| site_shape_to_geom_shape(s.shape))
                }
            };

            let leaf_is_non_primitive_world = |(kind, id): (u8, usize)| -> bool {
                if kind != 0 {
                    return false;
                }
                resolve_world_gid(id).is_some_and(|wgid| {
                    !matches!(self.geoms[wgid].shape, WorldShape::Primitive(_))
                })
            };

            for ((la, lb), distmax) in unique_pairs {
                // Keep analytic primitive pairs untouched (0-ULP parity with fs-mbd::sensors)
                // whenever neither leaf maps to a non-primitive WorldShape.
                if !leaf_is_non_primitive_world(la)
                    && !leaf_is_non_primitive_world(lb)
                    && let (Some(sa), Some(sb)) = (sensor_leaf_shape(la), sensor_leaf_shape(lb))
                    && is_sensor_analytic_pair(sa, sb)
                {
                    continue;
                }

                let resolve_leaf = |(kind, id): (u8, usize)| -> Option<(
                    Option<usize>,
                    Option<ColliderShape>,
                    ColliderPose,
                    [f64; 3],
                    f64,
                )> {
                    if kind == 0 {
                        if let Some(wgid) = resolve_world_gid(id) {
                            let wg = &self.geoms[wgid];
                            let pose = resolve_geom_world_pose(
                                wg,
                                &kin.world_from_link,
                                &self.mocap_poses,
                            )
                            .ok()?;
                            let cpose = se3_to_collider_pose(pose).ok()?;
                            let t = pose.translation();
                            return Some((Some(wgid), None, cpose, [t.x, t.y, t.z], 0.0));
                        }
                        let g = scene.geoms.get(id)?;
                        let pose = match g.body {
                            None => g.local_pose,
                            Some(li) => {
                                kin.world_from_link.get(li)?.compose(g.local_pose).ok()?
                            }
                        };
                        let cpose = se3_to_collider_pose(pose).ok()?;
                        let t = pose.translation();
                        let cshape = sensor_shape_to_collider_shape(g.shape)?;
                        Some((None, Some(cshape), cpose, [t.x, t.y, t.z], 0.0))
                    } else {
                        let s = scene.sites.get(id)?;
                        let pose = match s.body {
                            None => s.local_pose,
                            Some(li) => {
                                kin.world_from_link.get(li)?.compose(s.local_pose).ok()?
                            }
                        };
                        let cpose = se3_to_collider_pose(pose).ok()?;
                        let t = pose.translation();
                        let pos = [t.x, t.y, t.z];
                        match s.shape {
                            SiteShape::Point => Some((
                                None,
                                Some(ColliderShape::Sphere {
                                    radius: POINT_PROBE_RADIUS_M,
                                }),
                                cpose,
                                pos,
                                POINT_PROBE_RADIUS_M,
                            )),
                            other => {
                                let cshape = sensor_shape_to_collider_shape(
                                    site_shape_to_geom_shape(other),
                                )?;
                                Some((None, Some(cshape), cpose, pos, 0.0))
                            }
                        }
                    }
                };

                let Some((wgid_a, prim_a, pose_a, pos_a, shift_a)) = resolve_leaf(la) else {
                    continue;
                };
                let Some((wgid_b, prim_b, pose_b, pos_b, shift_b)) = resolve_leaf(lb) else {
                    continue;
                };
                if shift_a > 0.0 && shift_b > 0.0 {
                    // Point-vs-Point is already handled analytically by fs-mbd::sensors.
                    continue;
                }

                let col_a = match (wgid_a, prim_a) {
                    (Some(w), _) => self.geoms[w].shape.as_geom_collider(),
                    (None, Some(c)) => GeomCollider::Primitive(c),
                    _ => continue,
                };
                let col_b = match (wgid_b, prim_b) {
                    (Some(w), _) => self.geoms[w].shape.as_geom_collider(),
                    (None, Some(c)) => GeomCollider::Primitive(c),
                    _ => continue,
                };
                let pa = PosedGeom {
                    collider: col_a,
                    pose: pose_a,
                    margin: 0.0,
                };
                let pb = PosedGeom {
                    collider: col_b,
                    pose: pose_b,
                    margin: 0.0,
                };
                let total_shift = shift_a + shift_b;
                let query_max = distmax + total_shift;
                if let Ok(outcome) = dispatch_geom_distance(
                    &pa,
                    &pb,
                    query_max,
                    &self.config.dispatch,
                    &mut self.narrow_scratch,
                ) {
                    let (dist, p1, p2) = if outcome.within_cutoff {
                        let d = outcome.distance_m + total_shift;
                        let pt_a = if shift_a > 0.0 { pos_a } else { outcome.from_a };
                        let pt_b = if shift_b > 0.0 { pos_b } else { outcome.to_b };
                        (d, pt_a, pt_b)
                    } else {
                        (distmax, [0.0; 3], [0.0; 3])
                    };
                    if dist.is_finite() {
                        pair_overrides.push(PairDistanceSample {
                            first: leaf_tag(la),
                            second: leaf_tag(lb),
                            dist,
                            point_first_world: p1,
                            point_second_world: p2,
                        });
                    }
                }
            }
        }

        Ok(SensorGeometryOverrides {
            pair_overrides,
            rf_overrides,
            site_ray_overrides,
            camera_rf_bufs,
        })
    }

    /// Map an optional [`RoboticsWorld`] link index (`None` = static world, `Some(li)` =
    /// articulated link) to the canonical `body_id` used by [`TactileTaxelDescriptor`]
    /// and [`TouchGridTarget::Body`] (`0` for static world, `li + 1` for dynamic link).
    #[must_use]
    pub const fn tactile_body_id(link: Option<usize>) -> u32 {
        match link {
            None => 0,
            Some(li) => (li + 1) as u32,
        }
    }

    /// Evaluate a vertex-based [`TactileTaxelSensor`] (`mjSENS_TACTILE`) mounted on
    /// `(owner_link, local_pose)` against all colliding primitives, [`ConvexHull`],
    /// [`HeightFieldChart`], [`ParametricSdf`] (`Torus`, `Bowl`, `Bolt`, `Nut`,
    /// `InvoluteGear`), and [`OctreeSdf`] geoms registered in this world.
    ///
    /// - Visual-only geoms (`contype == 0 && conaffinity == 0`) and sibling collision
    ///   geoms welded onto the same dynamic `owner_link` are excluded automatically
    ///   (while the sensor's own `sensor_geom_id` is passed through so `skipped_self_count`
    ///   is reported honestly).
    /// - Moving-surface [`GeomSurfaceVelocity`] on conveyor belts, powered rollers, and
    ///   turntables is folded into each target's world [`TactileRigidTwist`] so 3-channel
    ///   taxels measure true surface slip velocity.
    /// - Unsupported shapes (`TriangleMesh` without an attached SDF) are gracefully
    ///   skipped and tallied in the returned [`TactileEvalReceipt`].
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_tactile_taxels(
        &mut self,
        sensor: &TactileTaxelSensor,
        owner_link: Option<usize>,
        local_pose: Se3,
        config: TactileEvalConfig,
        scratch: &mut TactileScratch,
        cx: &Cx<'_>,
        out: &mut [f64],
    ) -> Result<TactileEvalReceipt, RoboticsWorldError> {
        self.evaluate_tactile_taxels_for_owner(
            sensor, owner_link, None, local_pose, config, scratch, cx, out,
        )
    }

    /// Evaluate a vertex-based [`TactileTaxelSensor`] anchored either to an articulated
    /// `owner_link`, a kinematic `owner_mocap` body, or the static world frame, skipping
    /// sibling colliding geoms mounted on the same owning body.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn evaluate_tactile_taxels_for_owner(
        &mut self,
        sensor: &TactileTaxelSensor,
        owner_link: Option<usize>,
        owner_mocap: Option<usize>,
        local_pose: Se3,
        config: TactileEvalConfig,
        scratch: &mut TactileScratch,
        cx: &Cx<'_>,
        out: &mut [f64],
    ) -> Result<TactileEvalReceipt, RoboticsWorldError> {
        if let Some(li) = owner_link
            && li >= self.model.link_count()
        {
            return Err(RoboticsWorldError::Invalid(
                "tactile sensor owner_link out of range",
            ));
        }
        if let Some(mid) = owner_mocap
            && mid >= self.mocap_poses.len()
        {
            return Err(RoboticsWorldError::Invalid(
                "tactile sensor owner_mocap out of range",
            ));
        }
        let base = BaseState::stationary(Se3::identity());
        let fk = forward_kinematics_into(
            &self.model,
            base,
            &self.qpos,
            &self.qvel,
            &mut self.art_ws,
        )
        .map_err(RoboticsWorldError::Articulated)?;
        let link_poses = fk.world_from_link;
        let link_twists = fk.body_twist;

        let sensor_world_se3 = match (owner_link, owner_mocap) {
            (Some(li), _) => link_poses[li]
                .compose(local_pose)
                .map_err(|_| RoboticsWorldError::Invalid("non-finite tactile sensor world pose"))?,
            (None, Some(mid)) => self.mocap_poses[mid]
                .compose(local_pose)
                .map_err(|_| RoboticsWorldError::Invalid("non-finite tactile sensor mocap pose"))?,
            (None, None) => local_pose,
        };
        let sensor_pose = se3_to_tactile_pose(sensor_world_se3)?;
        let sensor_twist = world_twist_for_local_frame(
            link_poses,
            link_twists,
            owner_link,
            owner_mocap,
            &self.mocap_poses,
            &self.last_mocap_twists,
            local_pose,
            &sensor_pose,
            GeomSurfaceVelocity::ZERO,
        )?;

        let self_geom_id = sensor.descriptor().sensor_geom_id;
        let mut targets: Vec<TactileTargetGeom<'_>> = Vec::with_capacity(self.geoms.len());
        for (gid, g) in self.geoms.iter().enumerate() {
            let gid_u32 = gid as u32;
            let is_self_geom = gid_u32 == self_geom_id;
            if !is_self_geom {
                if !g.enabled || (g.contype == 0 && g.conaffinity == 0) {
                    continue;
                }
                if owner_link.is_some() && g.link == owner_link {
                    continue;
                }
                if owner_mocap.is_some() && g.mocap_body == owner_mocap {
                    continue;
                }
            }
            let geom_world_se3 = resolve_geom_world_pose(g, link_poses, &self.mocap_poses)?;
            let pose = se3_to_tactile_pose(geom_world_se3)?;
            let twist = world_twist_for_local_frame(
                link_poses,
                link_twists,
                g.link,
                g.mocap_body,
                &self.mocap_poses,
                &self.last_mocap_twists,
                g.local_pose,
                &pose,
                g.surface_vel,
            )?;
            targets.push(TactileTargetGeom {
                geom_id: gid_u32,
                body_id: Self::tactile_body_id(g.link),
                pose,
                twist,
                shape: world_shape_to_tactile_shape(&g.shape),
            });
        }

        sensor
            .eval_into(
                &sensor_pose,
                &sensor_twist,
                &targets,
                config,
                scratch,
                cx,
                out,
            )
            .map_err(RoboticsWorldError::Tactile)
    }

    /// Evaluate a spherical foveal contact-wrench [`TouchGridSensor`] mounted at
    /// `(owner_link, site_local_pose)` against all active (non-separated) contacts in
    /// [`Self::last_contacts`].
    ///
    /// Uses [`Self::tactile_body_id`] (`0` = static world, `link + 1` = dynamic link)
    /// and registered geom IDs (`geom_id as u32`, or `u32::MAX` for external contacts).
    pub fn evaluate_touch_grid(
        &mut self,
        sensor: &TouchGridSensor,
        owner_link: Option<usize>,
        site_local_pose: Se3,
        out: &mut [f64],
    ) -> Result<TouchGridReceipt, RoboticsWorldError> {
        if let Some(li) = owner_link
            && li >= self.model.link_count()
        {
            return Err(RoboticsWorldError::Invalid(
                "touch_grid owner_link out of range",
            ));
        }
        let base = BaseState::stationary(Se3::identity());
        let fk = forward_kinematics_into(
            &self.model,
            base,
            &self.qpos,
            &self.qvel,
            &mut self.art_ws,
        )
        .map_err(RoboticsWorldError::Articulated)?;
        let site_world_se3 = match owner_link {
            None => site_local_pose,
            Some(li) => fk.world_from_link[li]
                .compose(site_local_pose)
                .map_err(|_| RoboticsWorldError::Invalid("non-finite touch_grid site pose"))?,
        };
        let site_pose = se3_to_tactile_pose(site_world_se3)?;

        let mut grid_contacts: Vec<TouchGridContact> = Vec::with_capacity(self.last_contacts.len());
        for c in &self.last_contacts {
            if matches!(c.regime, ContactRegime::Separated) {
                continue;
            }
            grid_contacts.push(TouchGridContact {
                body1_id: Self::tactile_body_id(c.link_a),
                body2_id: Self::tactile_body_id(c.link_b),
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
        sensor
            .eval_into(&site_pose, &grid_contacts, out)
            .map_err(RoboticsWorldError::Tactile)
    }

    /// Extract a complete six-stage Level-1 parity snapshot ([`WorldParitySnapshot`])
    /// covering `Kinematics`, `TendonsAndLengths`, `MassMatrix`, `VelocityAndForces`,
    /// `SmoothDynamics`, and `ConstraintDynamics`, plus detected [`ParityContact`]s and
    /// CRB [`ExtraRoundingBounds`], **without** mutating committed world state or any
    /// in-flight [`Self::prepare_substep`].
    pub fn extract_forward_snapshot(
        &mut self,
        dt_s: f64,
        command: &WorldCommand,
        sites: &[SiteSpec],
        actuator_lengths: &[f64],
        actuator_forces: &[f64],
    ) -> Result<WorldParitySnapshot, RoboticsWorldError> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(RoboticsWorldError::Invalid("dt_s must be finite and > 0"));
        }
        let nv = self.model.dof_count();
        let nlink = self.model.link_count();
        if command.qfrc_applied.len() != nv
            || command.act_stiffness.len() != nv
            || command.act_displacement.len() != nv
            || command.act_damping.len() != nv
            || command.qfrc_act_other.len() != nv
        {
            return Err(RoboticsWorldError::Invalid("WorldCommand length mismatch"));
        }
        if actuator_lengths.iter().any(|v| !v.is_finite())
            || actuator_forces.iter().any(|v| !v.is_finite())
        {
            return Err(RoboticsWorldError::Invalid(
                "actuator_lengths and actuator_forces must be finite",
            ));
        }

        let base = BaseState::stationary(Se3::identity());
        let fk = forward_kinematics_into(
            &self.model,
            base,
            &self.qpos,
            &self.qvel,
            &mut self.art_ws,
        )
        .map_err(RoboticsWorldError::Articulated)?;
        let link_poses: Vec<Se3> = fk.world_from_link.to_vec();
        let link_twists: Vec<Twist> = fk.body_twist.to_vec();

        // Stage 1: xpos, xquat, site_xpos, subtree_com.
        let mut xpos = Vec::with_capacity(3 * nlink);
        let mut xquat = Vec::with_capacity(4 * nlink);
        for pose in &link_poses {
            let t = pose.translation();
            let q = *pose.rotation().as_quat();
            xpos.extend_from_slice(&[t.x, t.y, t.z]);
            xquat.extend_from_slice(&[q.w, q.x, q.y, q.z]);
        }
        let mut site_xpos = Vec::with_capacity(3 * sites.len());
        for site in sites {
            let wse3 = match site.body {
                None => site.local_pose,
                Some(li) => {
                    if li >= nlink {
                        return Err(RoboticsWorldError::Invalid("site body index out of range"));
                    }
                    link_poses[li]
                        .compose(site.local_pose)
                        .map_err(|_| RoboticsWorldError::Invalid("non-finite site world pose"))?
                }
            };
            let t = wse3.translation();
            site_xpos.extend_from_slice(&[t.x, t.y, t.z]);
        }

        // Run a non-mutating local prepare + solve (without overwriting `self.prepared`).
        let active_wind = self.fluid_has_active_wind();
        let mut awake_next = self.tree_awake.clone();
        for (tid, awake) in awake_next.iter_mut().enumerate() {
            if !*awake && (active_wind || tree_has_active_command(&self.model, tid, command)) {
                *awake = true;
            }
        }
        let batch = self.detect_contacts_fixpoint(
            dt_s,
            &link_poses,
            &link_twists,
            &[],
            &mut awake_next,
            false,
        )?;
        let local_prep = PreparedSubstep {
            dt_s,
            link_poses,
            link_twists,
            detected_contacts: batch.contacts,
            broadphase_pairs: batch.broadphase_pairs,
            contacts_culled: batch.contacts_culled,
            speculative_ccd_contacts: batch.speculative_ccd_contacts,
            tree_awake: awake_next,
            command: command.clone(),
            detected_meta: batch.meta,
            ccd_warmstarts: batch.ccd_warmstarts,
        };
        let solved_res = self.solve_prepared(&local_prep, &[], false);
        self.metric_ws.reset_constraint_warmstart();
        let solved = solved_res?;

        // Ensure fresh COM workspace (subtree_com + cdof/cinert for CRB mass_matrix_scale).
        com_pos_into(&self.model, base, &self.qpos, &mut self.com_ws)
            .map_err(RoboticsWorldError::ComFrame)?;
        let mut subtree_com = Vec::with_capacity(3 * nlink);
        for c in self.com_ws.subtree_com() {
            subtree_com.extend_from_slice(&[c.x, c.y, c.z]);
        }

        // Stage 3: Full dense mass matrix M(qpos) (including joint + tendon reflected armature).
        let mut mass = vec![0.0_f64; nv * nv];
        let mut has_tendon_armature = false;
        if nv > 0 {
            crba_into_masked(
                &self.model,
                &self.qpos,
                None,
                &mut self.art_ws,
                &mut self.imp_mass,
            )
            .map_err(RoboticsWorldError::Articulated)?;
            self.imp_mass
                .full_m_into(&mut mass)
                .map_err(RoboticsWorldError::Articulated)?;
            for (ti, tendon) in self.tendons.iter().enumerate() {
                let arm = tendon.spec().armature;
                if arm > 0.0 {
                    has_tendon_armature = true;
                    accumulate_armature_mass_dense(
                        nv,
                        arm,
                        self.tendon_ws[ti].sparse_colind(),
                        self.tendon_ws[ti].sparse_values(),
                        &mut mass,
                    )
                    .map_err(RoboticsWorldError::Tendon)?;
                }
            }
        }

        // Stage 4–6: exact force & acceleration vectors from metric_ws + M^{-1} qfrc_smooth.
        let qfrc_passive = self.metric_ws.qfrc_passive()[..nv].to_vec();
        let qfrc_actuator = self.metric_ws.qfrc_act()[..nv].to_vec();
        let qfrc_constraint = self.metric_ws.qfrc_constraint()[..nv].to_vec();
        let qacc = self.metric_ws.qacc()[..nv].to_vec();
        let mut dof_awake = vec![true; nv];
        for (li, link) in self.model.links().iter().enumerate() {
            let is_awake = self
                .model
                .tree_id(li)
                .is_none_or(|t| solved.awake_after[t]);
            if let Some(va) = self.model.dof_index(li) {
                for col in 0..link.joint().dof_count() {
                    dof_awake[va + col] = is_awake;
                }
            }
        }
        let mut qfrc_smooth = vec![0.0_f64; nv];
        for i in 0..nv {
            if dof_awake[i] {
                qfrc_smooth[i] = command.qfrc_applied[i] + qfrc_passive[i] + qfrc_actuator[i]
                    - solved.qfrc_bias[i];
            }
        }
        let mut qacc_smooth = vec![0.0_f64; nv];
        if nv > 0 {
            if has_tendon_armature {
                solve_spd_dense_masked(nv, &mass, &dof_awake, &qfrc_smooth, &mut qacc_smooth)?;
            } else {
                self.imp_factor
                    .factor_into(&self.imp_mass)
                    .map_err(RoboticsWorldError::Articulated)?;
                self.imp_factor
                    .solve_into_masked(&qfrc_smooth, &dof_awake, &mut qacc_smooth)
                    .map_err(RoboticsWorldError::Articulated)?;
            }
        }

        let scale = mass_matrix_scale(&self.model, &self.com_ws);
        let mass_rounding_bounds = match mass_rounding_atol(
            nv,
            &mass,
            &scale,
            &qacc_smooth,
            &qfrc_smooth,
            &qacc,
            &qfrc_constraint,
        ) {
            Some((m_atol, as_atol, a_atol)) => ExtraRoundingBounds {
                mass: m_atol,
                qacc_smooth: as_atol,
                qacc: a_atol,
                ..ExtraRoundingBounds::default()
            },
            None => ExtraRoundingBounds::default(),
        };

        Ok(WorldParitySnapshot {
            snapshot: ForwardSnapshot {
                xpos,
                xquat,
                site_xpos,
                subtree_com,
                ten_length: solved.tendon_lengths,
                actuator_length: actuator_lengths.to_vec(),
                mass,
                actuator_force: actuator_forces.to_vec(),
                qfrc_actuator,
                qfrc_bias: solved.qfrc_bias,
                qfrc_passive,
                qfrc_smooth,
                qacc_smooth,
                qfrc_constraint,
                qacc,
            },
            contacts: solved.parity_contacts,
            mass_rounding_bounds,
        })
    }

    /// Overwrite `(qpos, qvel)` directly in place (preserving sleep flags) during
    /// checkpoint-guarded finite-difference probing.
    pub(crate) fn set_qpos_qvel_in_place_for_fd(&mut self, qpos: &[f64], qvel: &[f64]) {
        self.qpos.copy_from_slice(qpos);
        self.qvel.copy_from_slice(qvel);
        self.qpos_next.copy_from_slice(qpos);
        self.qvel_next.copy_from_slice(qvel);
        self.prepared = None;
        self.prepared_contacts_stale = false;
    }

    pub(crate) fn set_qpos_qvel_qacc_in_place_for_fd(
        &mut self,
        qpos: &[f64],
        qvel: &[f64],
        qacc: &[f64],
    ) {
        self.set_qpos_qvel_in_place_for_fd(qpos, qvel);
        self.qacc_last.copy_from_slice(qacc);
    }

    fn build_local_prepared(
        &mut self,
        dt_s: f64,
        command: &WorldCommand,
    ) -> Result<PreparedSubstep, RoboticsWorldError> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(RoboticsWorldError::Invalid("dt_s must be finite and > 0"));
        }
        let nv = self.model.dof_count();
        if command.qfrc_applied.len() != nv
            || command.act_stiffness.len() != nv
            || command.act_displacement.len() != nv
            || command.act_damping.len() != nv
            || command.qfrc_act_other.len() != nv
        {
            return Err(RoboticsWorldError::Invalid("WorldCommand length mismatch"));
        }
        let base = BaseState::stationary(Se3::identity());
        let fk = forward_kinematics_into(
            &self.model,
            base,
            &self.qpos,
            &self.qvel,
            &mut self.art_ws,
        )
        .map_err(RoboticsWorldError::Articulated)?;
        let link_poses: Vec<Se3> = fk.world_from_link.to_vec();
        let link_twists: Vec<Twist> = fk.body_twist.to_vec();
        let active_wind = self.fluid_has_active_wind();
        let mut awake_next = self.tree_awake.clone();
        for (tid, awake) in awake_next.iter_mut().enumerate() {
            if !*awake && (active_wind || tree_has_active_command(&self.model, tid, command)) {
                *awake = true;
            }
        }
        let batch = self.detect_contacts_fixpoint(
            dt_s,
            &link_poses,
            &link_twists,
            &[],
            &mut awake_next,
            false,
        )?;
        Ok(PreparedSubstep {
            dt_s,
            link_poses,
            link_twists,
            detected_contacts: batch.contacts,
            broadphase_pairs: batch.broadphase_pairs,
            contacts_culled: batch.contacts_culled,
            speculative_ccd_contacts: batch.speculative_ccd_contacts,
            tree_awake: awake_next,
            command: command.clone(),
            detected_meta: batch.meta,
            ccd_warmstarts: batch.ccd_warmstarts,
        })
    }

    /// Evaluate contact-consistent discrete inverse dynamics at `(qpos, qvel, qacc_discrete)`
    /// without factoring `M_tilde`, running the forward solver, or mutating world state
    /// (mirroring MuJoCo `mj_inverse`).
    ///
    /// Computes `qfrc_inverse = M_tilde * qacc_discrete - efm_c - efm_ca + qfrc_bias
    /// - qfrc_passive - qfrc_act - J^T f(qacc_discrete)` (`0.0` on sleeping DoFs)
    /// across contacts, bilateral equalities, grasps, unilateral joint/ball/tendon
    /// limits, dry `frictionloss`, `body_gravcomp`/`act_gravcomp`, conveyors, and
    /// translated-cone `adhesion`.
    pub fn inverse_discrete(
        &mut self,
        dt_s: f64,
        command: &WorldCommand,
        qacc_discrete: &[f64],
    ) -> Result<WorldInverseResult, RoboticsWorldError> {
        if !self.config.integrator.supports_discrete_inverse() {
            return Err(RoboticsWorldError::DiscreteMetric(
                DiscreteMetricError::UnsupportedIntegrator {
                    integrator: self.config.integrator,
                },
            ));
        }
        let nv = self.model.dof_count();
        if qacc_discrete.len() != nv {
            return Err(RoboticsWorldError::Invalid(
                "qacc_discrete length must equal dof_count()",
            ));
        }
        if qacc_discrete.iter().any(|v| !v.is_finite()) {
            return Err(RoboticsWorldError::Invalid("qacc_discrete must be finite"));
        }
        let local_prep = self.build_local_prepared(dt_s, command)?;
        let res = self.solve_or_invert_prepared(
            &local_prep,
            &[],
            false,
            SolveOrInvert::Inverse(qacc_discrete),
        );
        self.metric_ws.reset_constraint_warmstart();
        match res? {
            SolveOrInvertOut::Inverse(inv) => Ok(inv),
            SolveOrInvertOut::Forward(_) => unreachable!("Inverse mode returns Inverse"),
        }
    }

    /// Run a non-mutating forward-vs-inverse algebraic self-check (`fwdinv`, matching
    /// MuJoCo `mj_fwdinv`): evaluates one local forward step to obtain
    /// `qacc_discrete = (qvel_next - qvel) / dt_s`, runs unfactored contact-consistent
    /// discrete inverse dynamics at `qacc_discrete`, and compares `qfrc_inverse` against
    /// `command.qfrc_applied` within `tolerance`.
    ///
    /// Note: Under associated `PrimalCoupledCones` (with `enable_primal_noslip == false`),
    /// `||qfrc_inverse - qfrc_applied||_inf` closes to solver tolerance (`<= 1e-11`) across
    /// arbitrary coupled multi-contact scenes. Under two-pass `DualScalarBox`, `check_fwdinv`
    /// closes to `<= 1e-11` whenever Pass-1 and Pass-2 normal forces agree (and honestly
    /// exposes any Pass-1/Pass-2 normal-redistribution splitting on multi-corner overturning
    /// contacts). Under non-associated `DualCoupledCones` (PGS) or `enable_primal_noslip == true`,
    /// sliding contacts deliberately exhibit the non-associated normal-dilation discrepancy
    /// against the associated primal law.
    pub fn check_fwdinv(
        &mut self,
        dt_s: f64,
        command: &WorldCommand,
        tolerance: f64,
    ) -> Result<WorldFwdInvAudit, RoboticsWorldError> {
        if !self.config.integrator.supports_discrete_inverse() {
            return Err(RoboticsWorldError::DiscreteMetric(
                DiscreteMetricError::UnsupportedIntegrator {
                    integrator: self.config.integrator,
                },
            ));
        }
        if !(tolerance.is_finite() && tolerance >= 0.0) {
            return Err(RoboticsWorldError::Invalid(
                "fwdinv tolerance must be finite and >= 0",
            ));
        }
        let nv = self.model.dof_count();
        let local_prep = self.build_local_prepared(dt_s, command)?;
        let solved = match self.solve_or_invert_prepared(
            &local_prep,
            &[],
            false,
            SolveOrInvert::Forward,
        ) {
            Ok(SolveOrInvertOut::Forward(s)) => s,
            Ok(SolveOrInvertOut::Inverse(_)) => unreachable!("Forward mode returns Forward"),
            Err(e) => {
                self.metric_ws.reset_constraint_warmstart();
                return Err(e);
            }
        };
        let mut qacc_discrete = vec![0.0_f64; nv];
        discrete_qacc_from_velocities(&self.qvel, &solved.qvel_next, dt_s, &mut qacc_discrete)
            .map_err(RoboticsWorldError::DiscreteMetric)?;
        let inv_res = self.solve_or_invert_prepared(
            &local_prep,
            &[],
            false,
            SolveOrInvert::Inverse(&qacc_discrete),
        );
        self.metric_ws.reset_constraint_warmstart();
        let inverse = match inv_res? {
            SolveOrInvertOut::Inverse(inv) => inv,
            SolveOrInvertOut::Forward(_) => unreachable!("Inverse mode returns Inverse"),
        };
        let receipt = check_fwdinv_vectors(&inverse.qfrc_inverse, &command.qfrc_applied, tolerance)
            .map_err(RoboticsWorldError::DiscreteMetric)?;
        Ok(WorldFwdInvAudit {
            qacc_discrete,
            inverse,
            receipt,
        })
    }

    /// Assemble exact analytical smooth velocity Jacobian
    /// `qDeriv = ∂(qfrc_actuator + qfrc_passive - [qfrc_bias]) / ∂qvel`
    /// (MuJoCo `mjd_smooth_vel`) at the world's current `(qpos, qvel)` without
    /// mutating committed state.
    ///
    /// Combines:
    /// - odd-polynomial passive joint damping (`-d/dv[v (b0 + b1|v| + b2 v²)]`),
    /// - passive tendon damping (`-dt_dldot * J_tᵀ J_t`),
    /// - actuator implicit damping (`-command.act_damping`) and caller-supplied
    ///   sparse `actuator_rows` (`df_dvel * Jᵀ J`),
    /// - optional analytical RNEA Coriolis/centrifugal velocity Jacobian
    ///   (`-∂qfrc_bias / ∂qvel` via `mjd_rne_vel` when `cfg.include_bias`), and
    /// - optional exact analytical aerodynamic/hydrodynamic fluid velocity Jacobian
    ///   (`J_fᵀ B_f J_f` via `FluidJacobianMode::{DragOnlyDissipative, Full}`).
    pub fn smooth_vel_jacobian(
        &mut self,
        command: &WorldCommand,
        actuator_rows: &[SparseVelDerivRow<'_>],
        cfg: SmoothVelJacobianConfig,
    ) -> Result<WorldSmoothVelJacobian, RoboticsWorldError> {
        let nv = self.model.dof_count();
        if command.act_damping.len() != nv {
            return Err(RoboticsWorldError::Invalid(
                "WorldCommand act_damping length mismatch",
            ));
        }
        let base = BaseState::stationary(Se3::identity());
        let fk = forward_kinematics_into(
            &self.model,
            base,
            &self.qpos,
            &self.qvel,
            &mut self.art_ws,
        )
        .map_err(RoboticsWorldError::Articulated)?;
        let link_poses = fk.world_from_link.to_vec();
        let link_twists = fk.body_twist.to_vec();

        if cfg.include_bias {
            com_pos_into(&self.model, base, &self.qpos, &mut self.com_ws)
                .map_err(RoboticsWorldError::ComFrame)?;
            com_vel_into(&self.model, base, &self.qvel, &mut self.com_ws)
                .map_err(RoboticsWorldError::ComFrame)?;
        }

        let use_passive_damp = cfg.include_passive && self.config.enable_passive_dampers;
        let use_actuation = cfg.include_actuation && self.config.enable_actuation;
        let mut tendon_dofs: Vec<Vec<usize>> = Vec::new();
        let mut tendon_jacs: Vec<Vec<f64>> = Vec::new();
        let mut tendon_df: Vec<f64> = Vec::new();
        if use_passive_damp && !self.tendons.is_empty() {
            let kin_ref = KinematicsRef {
                world_from_link: &link_poses,
                body_twist: &link_twists,
            };
            for (ti, tendon) in self.tendons.iter().enumerate() {
                let ev = evaluate_tendon_into(
                    &self.model,
                    base,
                    &kin_ref,
                    &self.qpos,
                    &self.qvel,
                    tendon,
                    self.tendon_plastic[ti],
                    &mut self.tendon_ws[ti],
                    None,
                )
                .map_err(RoboticsWorldError::Tendon)?;
                let cols = self.tendon_ws[ti].sparse_colind();
                let vals = self.tendon_ws[ti].sparse_values();
                if !cols.is_empty() && ev.force.dt_dldot != 0.0 {
                    tendon_dofs.push(cols.to_vec());
                    tendon_jacs.push(vals.to_vec());
                    tendon_df.push(-ev.force.dt_dldot);
                }
            }
        }
        let passive_rows: Vec<SparseVelDerivRow<'_>> = (0..tendon_dofs.len())
            .map(|i| SparseVelDerivRow {
                dof_indices: &tendon_dofs[i],
                jacobian: &tendon_jacs[i],
                df_dvel: tendon_df[i],
            })
            .collect();
        let mut act_damp_override: Option<Vec<f64>> = None;
        let mut act_rows_filtered: Option<Vec<SparseVelDerivRow<'_>>> = None;
        if use_actuation
            && self.joint_actuator_frc_ranges.iter().any(Option::is_some)
        {
            let gravity = Vec3::new(
                self.config.gravity_world[0],
                self.config.gravity_world[1],
                self.config.gravity_world[2],
            );
            let raw_gravcomp = evaluate_gravcomp(&self.model, base, &self.qpos, gravity)
                .map_err(RoboticsWorldError::Articulated)?;
            let mut saturated = vec![false; nv];
            let mut any_sat = false;
            for (li, link) in self.model.links().iter().enumerate() {
                let Some([lo, hi]) = self.joint_actuator_frc_ranges[li] else {
                    continue;
                };
                if !link.joint().is_scalar() {
                    continue;
                }
                let Some(va) = self.model.dof_index(li) else {
                    continue;
                };
                let mut f_curr = command.qfrc_act_other[va]
                    - command.act_stiffness[va] * command.act_displacement[va]
                    - command.act_damping[va] * self.qvel[va];
                if link.joint().act_gravcomp() {
                    f_curr += raw_gravcomp[va];
                }
                if f_curr <= lo || f_curr >= hi {
                    saturated[va] = true;
                    any_sat = true;
                }
            }
            if any_sat {
                let mut damp = command.act_damping.clone();
                for (d, &is_sat) in saturated.iter().enumerate() {
                    if is_sat {
                        damp[d] = 0.0;
                    }
                }
                act_damp_override = Some(damp);
                act_rows_filtered = Some(
                    actuator_rows
                        .iter()
                        .copied()
                        .filter(|row| {
                            !(row.dof_indices.len() == 1 && saturated[row.dof_indices[0]])
                        })
                        .collect(),
                );
            }
        }
        let active_act_rows: &[SparseVelDerivRow<'_>] = if !use_actuation {
            &[]
        } else if let Some(ref rows) = act_rows_filtered {
            rows.as_slice()
        } else {
            actuator_rows
        };
        let extra_dof_damping: &[f64] = if !use_actuation {
            &[]
        } else if let Some(ref damp) = act_damp_override {
            damp.as_slice()
        } else {
            &command.act_damping
        };

        let mut extra_patterns: Vec<&[usize]> =
            Vec::with_capacity(passive_rows.len() + active_act_rows.len());
        for row in &passive_rows {
            extra_patterns.push(row.dof_indices);
        }
        for row in active_act_rows {
            extra_patterns.push(row.dof_indices);
        }
        let pattern = VelocityJacobianPattern::from_model_with_couplings(
            &self.model,
            &extra_patterns,
        )
        .map_err(RoboticsWorldError::Derivative)?;
        let mut ws = SmoothVelWorkspace::new(&pattern);
        let mut sparse = SparseVelocityJacobian::new(&pattern);
        let tree_awake = self
            .config
            .enable_sleep
            .then_some(self.tree_awake.as_slice());
        let inputs = SmoothVelInputs {
            base,
            include_model_joint_damping: use_passive_damp,
            extra_dof_damping,
            extra_dof_damping_poly: &[],
            passive_rows: &passive_rows,
            actuator_rows: active_act_rows,
            include_bias: cfg.include_bias,
            tree_awake,
        };
        smooth_vel_jacobian_from_com_into(
            &self.model,
            &self.qvel,
            &inputs,
            &self.com_ws,
            &mut ws,
            &mut sparse,
        )
        .map_err(RoboticsWorldError::Derivative)?;

        let mut dense = sparse.to_dense();
        let mut fluid_receipt = FluidAccumulationReceipt::default();
        if cfg.include_passive
            && self.config.enable_passive_fluid
            && self.config.fluid_medium.is_active()
            && cfg.fluid_jacobian_mode != FluidJacobianMode::None
            && nv > 0
        {
            if self.fluid_ws.is_none() {
                self.fluid_ws = Some(
                    FluidWorkspace::for_model(&self.model).map_err(RoboticsWorldError::Fluid)?,
                );
            }
            let fluid_ws = self.fluid_ws.as_mut().expect("initialized above");
            let kin = Kinematics {
                world_from_link: link_poses,
                body_twist: link_twists,
            };
            let mut qfrc_fluid_scratch = vec![0.0_f64; nv];
            fluid_receipt = accumulate_fluid_forces_and_jacobians(
                &self.model,
                &self.qpos,
                &kin,
                &self.config.fluid_medium,
                &self.ellipsoid_fluid_geoms,
                self.config.enable_fluid_inertia_box_fallback,
                tree_awake,
                cfg.fluid_jacobian_mode,
                fluid_ws,
                &mut qfrc_fluid_scratch,
                Some(&mut dense),
            )
            .map_err(RoboticsWorldError::Fluid)?;
        }

        Ok(WorldSmoothVelJacobian {
            nv,
            dense,
            sparse,
            fluid_receipt,
        })
    }

    /// Compute the exact signed geometric surface distance and closest-point witness pair
    /// `fromto[6]` between two registered world geoms `(geom_a, geom_b)` up to cutoff
    /// `distmax >= 0` (MuJoCo `mj_geomDistance`, non-mutating).
    ///
    /// Solver contact margins are stripped so the returned value is pure geometric surface
    /// distance `[m]` (`< 0` penetrating, `0` touching, `> 0` separated).
    pub fn geom_distance(
        &mut self,
        geom_a: usize,
        geom_b: usize,
        distmax: f64,
    ) -> Result<GeomDistanceOutcome, RoboticsWorldError> {
        let ng = self.geoms.len();
        if geom_a >= ng || geom_b >= ng {
            return Err(RoboticsWorldError::Invalid(
                "geom_distance geom index out of range",
            ));
        }
        let base = BaseState::stationary(Se3::identity());
        let fk = forward_kinematics_into(
            &self.model,
            base,
            &self.qpos,
            &self.qvel,
            &mut self.art_ws,
        )
        .map_err(RoboticsWorldError::Articulated)?;
        let ga = &self.geoms[geom_a];
        let gb = &self.geoms[geom_b];
        let pose_a = resolve_geom_world_pose(ga, fk.world_from_link, &self.mocap_poses)?;
        let pose_b = resolve_geom_world_pose(gb, fk.world_from_link, &self.mocap_poses)?;
        let pa = PosedGeom {
            collider: ga.shape.as_geom_collider(),
            pose: se3_to_collider_pose(pose_a)?,
            margin: 0.0,
        };
        let pb = PosedGeom {
            collider: gb.shape.as_geom_collider(),
            pose: se3_to_collider_pose(pose_b)?,
            margin: 0.0,
        };
        dispatch_geom_distance(&pa, &pb, distmax, &self.config.dispatch, &mut self.narrow_scratch)
            .map_err(RoboticsWorldError::NarrowPhase)
    }

    /// Compute the minimum signed geometric surface distance and closest-point witness pair
    /// across all geoms attached to `link_a` (`None` = static world geoms) versus all geoms
    /// attached to `link_b` (`None` = static world geoms), up to cutoff `distmax >= 0`
    /// (MuJoCo `mj_objectDistance`, non-mutating).
    ///
    /// Returned `geom_a_index` and `geom_b_index` are mapped directly to [`RoboticsWorld`]
    /// geom IDs (as returned by [`Self::add_geom`]).
    pub fn link_distance(
        &mut self,
        link_a: Option<usize>,
        link_b: Option<usize>,
        distmax: f64,
    ) -> Result<ObjectDistanceOutcome, RoboticsWorldError> {
        let nlink = self.model.links().len();
        if link_a.is_some_and(|li| li >= nlink) || link_b.is_some_and(|li| li >= nlink) {
            return Err(RoboticsWorldError::Invalid(
                "link_distance link index out of range",
            ));
        }
        let base = BaseState::stationary(Se3::identity());
        let fk = forward_kinematics_into(
            &self.model,
            base,
            &self.qpos,
            &self.qvel,
            &mut self.art_ws,
        )
        .map_err(RoboticsWorldError::Articulated)?;
        let mut ids_a = Vec::new();
        let mut group_a = Vec::new();
        let mut ids_b = Vec::new();
        let mut group_b = Vec::new();
        for (gid, g) in self.geoms.iter().enumerate() {
            if !g.enabled {
                continue;
            }
            let need_a = g.link == link_a;
            let need_b = g.link == link_b;
            if !need_a && !need_b {
                continue;
            }
            let world_pose = resolve_geom_world_pose(g, fk.world_from_link, &self.mocap_poses)?;
            let posed = PosedGeom {
                collider: g.shape.as_geom_collider(),
                pose: se3_to_collider_pose(world_pose)?,
                margin: 0.0,
            };
            if need_a {
                ids_a.push(gid);
                group_a.push(posed);
            }
            if need_b {
                ids_b.push(gid);
                group_b.push(posed);
            }
        }
        let mut out = dispatch_object_distance(
            &group_a,
            &group_b,
            distmax,
            &self.config.dispatch,
            &mut self.narrow_scratch,
        )
        .map_err(RoboticsWorldError::NarrowPhase)?;
        out.geom_a_index = out.geom_a_index.map(|local| ids_a[local]);
        out.geom_b_index = out.geom_b_index.map(|local| ids_b[local]);
        Ok(out)
    }

    fn ensure_hull_ray_bvhs(&mut self) -> Result<(), RoboticsWorldError> {
        // Lazily cache exact TriangleBvh meshes for any WorldShape::Hull geoms.
        for (gid, g) in self.geoms.iter().enumerate() {
            if let WorldShape::Hull(ref hull) = g.shape
                && !self.hull_ray_bvhs.contains_key(&gid)
            {
                let tris: Vec<[usize; 3]> = hull
                    .triangles()
                    .iter()
                    .map(|t| [t[0] as usize, t[1] as usize, t[2] as usize])
                    .collect();
                let bvh = TriangleBvh::from_mesh(hull.vertices(), &tris)
                    .map_err(|_| RoboticsWorldError::Invalid("failed to build ray BVH for hull"))?;
                self.hull_ray_bvhs.insert(gid, Arc::new(bvh));
            }
        }
        Ok(())
    }

    fn prepare_ray_geoms(&mut self) -> Result<Vec<Se3>, RoboticsWorldError> {
        let base = BaseState::stationary(Se3::identity());
        let fk = forward_kinematics_into(
            &self.model,
            base,
            &self.qpos,
            &self.qvel,
            &mut self.art_ws,
        )
        .map_err(RoboticsWorldError::Articulated)?;
        let link_poses = fk.world_from_link.to_vec();
        self.ensure_hull_ray_bvhs()?;
        Ok(link_poses)
    }

    fn build_ray_geoms(
        &self,
        link_poses: &[Se3],
    ) -> Result<(Vec<RayGeom<'_>>, Vec<i32>), RoboticsWorldError> {
        let nlink = self.model.link_count();
        let mut ray_geoms: Vec<RayGeom<'_>> = Vec::with_capacity(self.geoms.len());
        let mut slot_to_gid: Vec<i32> = Vec::with_capacity(self.geoms.len());
        for (gid, g) in self.geoms.iter().enumerate() {
            if !g.enabled {
                continue;
            }
            let world_pose = self.geom_world_pose_with_links(gid, link_poses)?;
            let cpose = se3_to_collider_pose(world_pose)?;
            let rshape = match &g.shape {
                WorldShape::Primitive(s) => RayGeomShape::Primitive(*s),
                WorldShape::Hull(_) => RayGeomShape::Mesh(
                    self.hull_ray_bvhs
                        .get(&gid)
                        .expect("hull ray BVH populated above")
                        .as_ref(),
                ),
                WorldShape::HeightField(hf) => RayGeomShape::HeightField(hf.as_ref()),
                WorldShape::PrimitiveSdf(s) => RayGeomShape::Sdf(SdfGeometry::Primitive(*s)),
                WorldShape::ParametricSdf(p) => RayGeomShape::Sdf(SdfGeometry::Parametric(*p)),
                WorldShape::OctreeSdf(oct) => RayGeomShape::Sdf(SdfGeometry::Octree(oct.as_ref())),
                WorldShape::TriangleMesh(bvh) => RayGeomShape::Mesh(bvh.as_ref()),
            };
            let (body_id, is_static) = match (g.link, g.mocap_body) {
                (Some(li), _) => ((li + 1) as u32, false),
                (None, Some(mid)) => ((1 + nlink + mid) as u32, false),
                (None, None) => (0u32, true),
            };
            ray_geoms.push(RayGeom::from_shape(rshape, cpose).with_body(body_id, is_static));
            slot_to_gid.push(gid as i32);
        }
        Ok((ray_geoms, slot_to_gid))
    }

    /// Cast a batch of rays from shared world `origin_world` along `directions_world`
    /// against all registered world geoms using spherical-grid acceleration
    /// (MuJoCo `mj_multiRay`, non-mutating of simulation dynamics).
    ///
    /// Supports every [`WorldShape`] variant (`Primitive`, `Hull` via a lazily cached
    /// triangle BVH, `HeightField`, `PrimitiveSdf`, `ParametricSdf`, `OctreeSdf`, and
    /// `TriangleMesh`). Body IDs follow MuJoCo convention: `0` for static world fixtures,
    /// `(link_index + 1) as u32` for articulated links, and `(1 + nlinks + mocap_id) as u32`
    /// for kinematic mocap bodies (use `options.exclude_body` to skip self-intersections).
    pub fn multi_raycast(
        &mut self,
        origin_world: [f64; 3],
        directions_world: &[[f64; 3]],
        options: &MultiRayOptions,
        workspace: &mut MultiRayWorkspace,
        out: &mut MultiRayOutput,
    ) -> Result<(), RoboticsWorldError> {
        let link_poses = self.prepare_ray_geoms()?;
        let (ray_geoms, slot_to_gid) = self.build_ray_geoms(&link_poses)?;

        query_multi_ray(
            &ray_geoms,
            origin_world,
            directions_world,
            options,
            workspace,
            out,
        )
        .map_err(RoboticsWorldError::RayBatch)?;
        if slot_to_gid.len() != self.geoms.len() {
            for gid in out.geom_ids_mut() {
                if *gid >= 0 {
                    *gid = slot_to_gid[*gid as usize];
                }
            }
        }
        Ok(())
    }

    /// Cast a batch of general rays with distinct per-ray origins (e.g. orthographic cameras
    /// or multi-sensor rigs) using a single forward-kinematics + BVH preparation pass and
    /// per-ray conservative bounding-sphere culling.
    pub fn multi_raycast_per_origin(
        &mut self,
        origins_world: &[[f64; 3]],
        directions_world: &[[f64; 3]],
        options: &MultiRayOptions,
        workspace: &mut MultiRayWorkspace,
        out: &mut MultiRayOutput,
    ) -> Result<(), RoboticsWorldError> {
        let link_poses = self.prepare_ray_geoms()?;
        let (ray_geoms, slot_to_gid) = self.build_ray_geoms(&link_poses)?;

        query_multi_ray_per_origin(
            &ray_geoms,
            origins_world,
            directions_world,
            options,
            workspace,
            out,
        )
        .map_err(RoboticsWorldError::RayBatch)?;
        if slot_to_gid.len() != self.geoms.len() {
            for gid in out.geom_ids_mut() {
                if *gid >= 0 {
                    *gid = slot_to_gid[*gid as usize];
                }
            }
        }
        Ok(())
    }

    /// Cast a single ray from `origin_world` along `direction_world` up to `cutoff_m`
    /// (MuJoCo `mj_ray`, non-mutating), optionally excluding all geoms attached to
    /// `exclude_link` and toggling `include_static` world fixtures.
    pub fn raycast(
        &mut self,
        origin_world: [f64; 3],
        direction_world: [f64; 3],
        cutoff_m: f64,
        exclude_link: Option<usize>,
        include_static: bool,
    ) -> Result<Option<WorldRayHit>, RoboticsWorldError> {
        let mask = RayDataFieldMask::DIST | RayDataFieldMask::POINT | RayDataFieldMask::NORMAL;
        let opts = MultiRayOptions {
            include_static,
            exclude_body: exclude_link.map(|li| (li + 1) as u32),
            cutoff: cutoff_m,
            field_mask: mask,
            ..MultiRayOptions::DEFAULT
        };
        let mut ws = MultiRayWorkspace::with_capacity(self.geoms.len());
        let mut out = MultiRayOutput::with_capacity(1, mask);
        self.multi_raycast(origin_world, &[direction_world], &opts, &mut ws, &mut out)?;
        let gid_i32 = *out.geom_ids().first().unwrap_or(&-1);
        if gid_i32 < 0 {
            return Ok(None);
        }
        let geom_id = gid_i32 as usize;
        let distance_m = out.distance(0).unwrap_or(-1.0);
        if !(distance_m.is_finite() && distance_m >= 0.0) {
            return Ok(None);
        }
        let point_world = out.point(0).unwrap_or([0.0; 3]);
        let normal_world = out.normal(0).unwrap_or([0.0; 3]);
        let link_index = self.geoms.get(geom_id).and_then(|g| g.link);
        Ok(Some(WorldRayHit {
            geom_id,
            link_index,
            distance_m,
            point_world,
            normal_world,
        }))
    }

    /// Compute the current world pose `T_world_from_link` of articulated `link`
    /// (MuJoCo `xpos`/`xquat`, non-mutating).
    pub fn body_pose(&mut self, link: usize) -> Result<Se3, RoboticsWorldError> {
        if link >= self.model.link_count() {
            return Err(RoboticsWorldError::Invalid("body_pose link index out of range"));
        }
        let fk = forward_kinematics_into(
            &self.model,
            BaseState::stationary(Se3::identity()),
            &self.qpos,
            &self.qvel,
            &mut self.art_ws,
        )
        .map_err(RoboticsWorldError::Articulated)?;
        Ok(fk.world_from_link[link])
    }

    /// Compute the current world pose `T_world_from_geom` of registered `geom_id`
    /// (articulated, kinematic mocap, or static world; MuJoCo `geom_xpos`/`geom_xmat`).
    pub fn geom_pose(&mut self, geom_id: usize) -> Result<Se3, RoboticsWorldError> {
        if geom_id >= self.geoms.len() {
            return Err(RoboticsWorldError::Invalid("geom_pose geom_id out of range"));
        }
        let fk = forward_kinematics_into(
            &self.model,
            BaseState::stationary(Se3::identity()),
            &self.qpos,
            &self.qvel,
            &mut self.art_ws,
        )
        .map_err(RoboticsWorldError::Articulated)?;
        resolve_geom_world_pose(&self.geoms[geom_id], fk.world_from_link, &self.mocap_poses)
    }

    /// Assemble the world-frame 6D spatial Jacobian (`3×nv` linear + `3×nv` angular) for
    /// a world-space point `point_world` rigidly attached to `link` (MuJoCo `mj_jac`).
    pub fn point_jacobian(
        &mut self,
        link: usize,
        point_world: Vec3,
    ) -> Result<SpatialJacobian, RoboticsWorldError> {
        if link >= self.model.link_count() {
            return Err(RoboticsWorldError::Invalid(
                "point_jacobian link index out of range",
            ));
        }
        let base = BaseState::stationary(Se3::identity());
        com_pos_into(&self.model, base, &self.qpos, &mut self.com_ws)
            .map_err(RoboticsWorldError::ComFrame)?;
        let nv = self.model.dof_count();
        let mut jac_ang = vec![[0.0_f64; 3]; nv];
        let mut jac_lin = vec![[0.0_f64; 3]; nv];
        com_point_jacobian_world_into(&self.com_ws, link, point_world, &mut jac_ang, &mut jac_lin)
            .map_err(RoboticsWorldError::ComFrame)?;
        Ok(SpatialJacobian { jac_lin, jac_ang })
    }

    /// Assemble the 0-ULP translation-invariant world-frame 6D spatial Jacobian for a
    /// link-local point `point_in_link` attached to `link`.
    pub fn point_jacobian_local(
        &mut self,
        link: usize,
        point_in_link: Vec3,
    ) -> Result<SpatialJacobian, RoboticsWorldError> {
        if link >= self.model.link_count() {
            return Err(RoboticsWorldError::Invalid(
                "point_jacobian_local link index out of range",
            ));
        }
        let base = BaseState::stationary(Se3::identity());
        com_pos_into(&self.model, base, &self.qpos, &mut self.com_ws)
            .map_err(RoboticsWorldError::ComFrame)?;
        let nv = self.model.dof_count();
        let mut jac_ang = vec![[0.0_f64; 3]; nv];
        let mut jac_lin = vec![[0.0_f64; 3]; nv];
        com_point_jacobian_local_into(
            &self.com_ws,
            link,
            point_in_link,
            &mut jac_ang,
            &mut jac_lin,
        )
        .map_err(RoboticsWorldError::ComFrame)?;
        Ok(SpatialJacobian { jac_lin, jac_ang })
    }

    /// Assemble the exact time derivative `dJ/dt` of the world-frame 6D spatial Jacobian
    /// for a world-space point `point_world` attached to `link` (MuJoCo `mj_jacDot`,
    /// for operational-space WBC `x_ddot = J * qacc + J_dot * qvel`).
    pub fn point_jacobian_dot(
        &mut self,
        link: usize,
        point_world: Vec3,
    ) -> Result<SpatialJacobian, RoboticsWorldError> {
        if link >= self.model.link_count() {
            return Err(RoboticsWorldError::Invalid(
                "point_jacobian_dot link index out of range",
            ));
        }
        let base = BaseState::stationary(Se3::identity());
        com_pos_into(&self.model, base, &self.qpos, &mut self.com_ws)
            .map_err(RoboticsWorldError::ComFrame)?;
        com_vel_into(&self.model, base, &self.qvel, &mut self.com_ws)
            .map_err(RoboticsWorldError::ComFrame)?;
        let nv = self.model.dof_count();
        let mut jac_ang = vec![[0.0_f64; 3]; nv];
        let mut jac_lin = vec![[0.0_f64; 3]; nv];
        com_point_jacobian_dot_world_into(
            &self.com_ws,
            link,
            point_world,
            &mut jac_ang,
            &mut jac_lin,
        )
        .map_err(RoboticsWorldError::ComFrame)?;
        Ok(SpatialJacobian { jac_lin, jac_ang })
    }

    /// Assemble the exact time derivative `dJ/dt` of the 6D spatial Jacobian for a
    /// link-local point `point_in_link` attached to `link` (0-ULP translation invariant).
    pub fn point_jacobian_dot_local(
        &mut self,
        link: usize,
        point_in_link: Vec3,
    ) -> Result<SpatialJacobian, RoboticsWorldError> {
        if link >= self.model.link_count() {
            return Err(RoboticsWorldError::Invalid(
                "point_jacobian_dot_local link index out of range",
            ));
        }
        let base = BaseState::stationary(Se3::identity());
        com_pos_into(&self.model, base, &self.qpos, &mut self.com_ws)
            .map_err(RoboticsWorldError::ComFrame)?;
        com_vel_into(&self.model, base, &self.qvel, &mut self.com_ws)
            .map_err(RoboticsWorldError::ComFrame)?;
        let nv = self.model.dof_count();
        let mut jac_ang = vec![[0.0_f64; 3]; nv];
        let mut jac_lin = vec![[0.0_f64; 3]; nv];
        com_point_jacobian_dot_local_into(
            &self.com_ws,
            link,
            point_in_link,
            &mut jac_ang,
            &mut jac_lin,
        )
        .map_err(RoboticsWorldError::ComFrame)?;
        Ok(SpatialJacobian { jac_lin, jac_ang })
    }

    /// Assemble the world-frame 6D spatial Jacobian at the frame origin of `link`
    /// (MuJoCo `mj_jacBody`).
    pub fn body_jacobian(&mut self, link: usize) -> Result<SpatialJacobian, RoboticsWorldError> {
        self.point_jacobian_local(link, Vec3::new(0.0, 0.0, 0.0))
    }

    /// Assemble the world-frame 6D spatial Jacobian at the center of mass `xipos[link]`
    /// of `link` (MuJoCo `mj_jacBodyCom`).
    pub fn body_com_jacobian(&mut self, link: usize) -> Result<SpatialJacobian, RoboticsWorldError> {
        if link >= self.model.link_count() {
            return Err(RoboticsWorldError::Invalid(
                "body_com_jacobian link index out of range",
            ));
        }
        let base = BaseState::stationary(Se3::identity());
        com_pos_into(&self.model, base, &self.qpos, &mut self.com_ws)
            .map_err(RoboticsWorldError::ComFrame)?;
        let com_world = self.com_ws.xipos()[link];
        let nv = self.model.dof_count();
        let mut jac_ang = vec![[0.0_f64; 3]; nv];
        let mut jac_lin = vec![[0.0_f64; 3]; nv];
        com_point_jacobian_world_into(&self.com_ws, link, com_world, &mut jac_ang, &mut jac_lin)
            .map_err(RoboticsWorldError::ComFrame)?;
        Ok(SpatialJacobian { jac_lin, jac_ang })
    }

    /// Assemble the world-frame 6D spatial Jacobian at the origin of registered `geom_id`
    /// (MuJoCo `mj_jacGeom`; returns all-zero columns for static world and mocap geoms).
    pub fn geom_jacobian(&mut self, geom_id: usize) -> Result<SpatialJacobian, RoboticsWorldError> {
        let Some(g) = self.geoms.get(geom_id) else {
            return Err(RoboticsWorldError::Invalid("geom_jacobian geom_id out of range"));
        };
        match g.link {
            Some(li) => {
                let pt = g.local_pose.translation();
                self.point_jacobian_local(li, pt)
            }
            None => Ok(SpatialJacobian::zeros(self.model.dof_count())),
        }
    }

    /// Assemble the `3 × nv` world-frame subtree center-of-mass Jacobian `J_com`
    /// (`v_com[link] = J_com * qvel`, MuJoCo `mj_jacSubtreeCom`) in `O(nv)`.
    pub fn subtree_com_jacobian(
        &mut self,
        link: usize,
    ) -> Result<Vec<[f64; 3]>, RoboticsWorldError> {
        if link >= self.model.link_count() {
            return Err(RoboticsWorldError::Invalid(
                "subtree_com_jacobian link index out of range",
            ));
        }
        let base = BaseState::stationary(Se3::identity());
        com_pos_into(&self.model, base, &self.qpos, &mut self.com_ws)
            .map_err(RoboticsWorldError::ComFrame)?;
        com_crb_into(&mut self.com_ws).map_err(RoboticsWorldError::ComFrame)?;
        let mut out = vec![[0.0_f64; 3]; self.model.dof_count()];
        com_subtree_com_jacobian_into(&self.com_ws, link, &mut out)
            .map_err(RoboticsWorldError::ComFrame)?;
        Ok(out)
    }

    /// Assemble the `3 × nv` centroidal angular momentum matrix `H_G` about
    /// `subtree_com[link]` (`L_subtree = H_G * qvel`, MuJoCo `mj_angmomMat`) in `O(nv)`.
    pub fn subtree_angmom_matrix(
        &mut self,
        link: usize,
    ) -> Result<Vec<[f64; 3]>, RoboticsWorldError> {
        if link >= self.model.link_count() {
            return Err(RoboticsWorldError::Invalid(
                "subtree_angmom_matrix link index out of range",
            ));
        }
        let base = BaseState::stationary(Se3::identity());
        com_pos_into(&self.model, base, &self.qpos, &mut self.com_ws)
            .map_err(RoboticsWorldError::ComFrame)?;
        com_crb_into(&mut self.com_ws).map_err(RoboticsWorldError::ComFrame)?;
        let mut out = vec![[0.0_f64; 3]; self.model.dof_count()];
        com_subtree_angmom_matrix_into(&self.com_ws, link, &mut out)
            .map_err(RoboticsWorldError::ComFrame)?;
        Ok(out)
    }

    /// Evaluate subtree masses, centers of mass, linear velocities, and centroidal
    /// angular momenta about each subtree's own CoM (MuJoCo `mj_subtreeVel`).
    pub fn subtree_kinematics(&mut self) -> Result<SubtreeKinematics, RoboticsWorldError> {
        let base = BaseState::stationary(Se3::identity());
        com_pos_into(&self.model, base, &self.qpos, &mut self.com_ws)
            .map_err(RoboticsWorldError::ComFrame)?;
        com_vel_into(&self.model, base, &self.qvel, &mut self.com_ws)
            .map_err(RoboticsWorldError::ComFrame)?;
        com_subtree_momentum_into(&mut self.com_ws).map_err(RoboticsWorldError::ComFrame)?;

        let nlink = self.model.link_count();
        let mut mass_kg = Vec::with_capacity(nlink);
        let mut com_world = Vec::with_capacity(nlink);
        let mut linvel_world = Vec::with_capacity(nlink);
        let mut angmom_world = Vec::with_capacity(nlink);
        let masses = self.com_ws.subtree_mass();
        let coms = self.com_ws.subtree_com();
        let rel_coms = self.com_ws.rel_subtree_com();
        let moms = self.com_ws.subtree_momentum();

        for i in 0..nlink {
            let mut root = i;
            while let Some(p) = self.model.links()[root].parent() {
                root = p;
            }
            let m = masses[i];
            let c = coms[i];
            let mom = moms[i];
            let l_root = Vec3::new(mom[0], mom[1], mom[2]);
            let p_lin = Vec3::new(mom[3], mom[4], mom[5]);
            let shift = rel_coms[i] - rel_coms[root];
            let l_sub = l_root - shift.cross(p_lin);
            let v_lin = if m > 1.0e-12 {
                p_lin.scale(1.0 / m)
            } else {
                Vec3::new(0.0, 0.0, 0.0)
            };
            mass_kg.push(m);
            com_world.push([c.x, c.y, c.z]);
            linvel_world.push([v_lin.x, v_lin.y, v_lin.z]);
            angmom_world.push([l_sub.x, l_sub.y, l_sub.z]);
        }
        Ok(SubtreeKinematics {
            mass_kg,
            com_world,
            linvel_world,
            angmom_world,
        })
    }

    /// Accumulate generalized torques `qfrc_out += Jᵀ [torque_world; force_world]` for a
    /// world-frame wrench applied at `point_world` on `link` in `O(depth)` (MuJoCo `mj_applyFT`).
    pub fn apply_cartesian_wrench(
        &mut self,
        link: usize,
        force_world: Vec3,
        torque_world: Vec3,
        point_world: Vec3,
        qfrc_out: &mut [f64],
    ) -> Result<(), RoboticsWorldError> {
        if link >= self.model.link_count() {
            return Err(RoboticsWorldError::Invalid(
                "apply_cartesian_wrench link index out of range",
            ));
        }
        let base = BaseState::stationary(Se3::identity());
        com_pos_into(&self.model, base, &self.qpos, &mut self.com_ws)
            .map_err(RoboticsWorldError::ComFrame)?;
        com_apply_ft_into(
            &self.com_ws,
            link,
            force_world,
            torque_world,
            point_world,
            qfrc_out,
        )
        .map_err(RoboticsWorldError::ComFrame)?;
        Ok(())
    }

    /// Assemble the full row-major `nv × nv` symmetric positive-definite generalized mass
    /// matrix `M(q)` including link spatial inertias, joint armature, and reflected tendon
    /// armature `Σ a_t J_tᵀ J_t` (MuJoCo `mj_fullM`, non-mutating).
    pub fn full_mass_matrix(&mut self) -> Result<Vec<f64>, RoboticsWorldError> {
        let nv = self.model.dof_count();
        let mut mass = vec![0.0_f64; nv * nv];
        if nv == 0 {
            return Ok(mass);
        }
        crba_into_masked(&self.model, &self.qpos, None, &mut self.art_ws, &mut self.imp_mass)
            .map_err(RoboticsWorldError::Articulated)?;
        let pattern = self.metric_ws.pattern();
        let row_adr = pattern.row_adr();
        let row_nnz = pattern.row_nnz();
        let col_ind = pattern.col_ind();
        let vals = self.imp_mass.values();
        for row in 0..nv {
            let start = row_adr[row];
            let end = start + row_nnz[row];
            for k in start..end {
                let col = col_ind[k];
                let v = vals[k];
                mass[row * nv + col] = v;
                mass[col * nv + row] = v;
            }
        }
        let has_tendon_armature = self.tendons.iter().any(|t| t.spec().armature > 0.0);
        if has_tendon_armature {
            let base = BaseState::stationary(Se3::identity());
            let fk = forward_kinematics_into(
                &self.model,
                base,
                &self.qpos,
                &self.qvel,
                &mut self.art_ws,
            )
            .map_err(RoboticsWorldError::Articulated)?;
            let kin_ref = KinematicsRef {
                world_from_link: fk.world_from_link,
                body_twist: fk.body_twist,
            };
            for (ti, tendon) in self.tendons.iter().enumerate() {
                let arm = tendon.spec().armature;
                if arm > 0.0 {
                    let _ = evaluate_tendon_into(
                        &self.model,
                        base,
                        &kin_ref,
                        &self.qpos,
                        &self.qvel,
                        tendon,
                        self.tendon_plastic[ti],
                        &mut self.tendon_ws[ti],
                        None,
                    )
                    .map_err(RoboticsWorldError::Tendon)?;
                    accumulate_armature_mass_dense(
                        nv,
                        arm,
                        self.tendon_ws[ti].sparse_colind(),
                        self.tendon_ws[ti].sparse_values(),
                        &mut mass,
                    )
                    .map_err(RoboticsWorldError::Tendon)?;
                }
            }
        }
        Ok(mass)
    }

    /// Solve `M(q) x = rhs` for `x = M(q)⁻¹ rhs` using `O(n)` sparse tree LDLᵀ when no
    /// reflected tendon armature is present, or exact deterministic dense Cholesky when
    /// reflected tendon armature `Σ a_t J_tᵀ J_t` couples across branches (MuJoCo `mj_solveM`).
    pub fn solve_mass_matrix(&mut self, rhs: &[f64]) -> Result<Vec<f64>, RoboticsWorldError> {
        let nv = self.model.dof_count();
        if rhs.len() != nv {
            return Err(RoboticsWorldError::Invalid(
                "solve_mass_matrix rhs length mismatch",
            ));
        }
        if !rhs.iter().all(|v| v.is_finite()) {
            return Err(RoboticsWorldError::Invalid(
                "solve_mass_matrix rhs must be finite",
            ));
        }
        if nv == 0 {
            return Ok(Vec::new());
        }
        let has_tendon_armature = self.tendons.iter().any(|t| t.spec().armature > 0.0);
        let mut out = vec![0.0_f64; nv];
        if has_tendon_armature {
            let mass = self.full_mass_matrix()?;
            let all_active = vec![true; nv];
            solve_spd_dense_masked(nv, &mass, &all_active, rhs, &mut out)?;
        } else {
            crba_into_masked(&self.model, &self.qpos, None, &mut self.art_ws, &mut self.imp_mass)
                .map_err(RoboticsWorldError::Articulated)?;
            self.imp_factor
                .factor_into(&self.imp_mass)
                .map_err(RoboticsWorldError::Articulated)?;
            self.imp_factor
                .solve_into(rhs, &mut out)
                .map_err(RoboticsWorldError::Articulated)?;
        }
        Ok(out)
    }

    /// Evaluate the exact generalized bias force vector `qfrc_bias = C(q, v) v + g(q)`
    /// (including reflected spatial tendon armature Coriolis bias `Σ a_t J_tᵀ (Jdot_t v)`)
    /// via CoM-frame RNE (MuJoCo `qfrc_bias`, non-mutating).
    pub fn bias_forces(&mut self) -> Result<Vec<f64>, RoboticsWorldError> {
        let nv = self.model.dof_count();
        let mut bias = vec![0.0_f64; nv];
        if nv == 0 {
            return Ok(bias);
        }
        let base = BaseState::stationary(Se3::identity());
        let gravity = Vec3::new(
            self.config.gravity_world[0],
            self.config.gravity_world[1],
            self.config.gravity_world[2],
        );
        com_pos_into(&self.model, base, &self.qpos, &mut self.com_ws)
            .map_err(RoboticsWorldError::ComFrame)?;
        com_vel_into(&self.model, base, &self.qvel, &mut self.com_ws)
            .map_err(RoboticsWorldError::ComFrame)?;
        com_rne_into(
            &self.model,
            base,
            &self.qvel,
            None,
            gravity,
            None,
            &mut self.com_ws,
            &mut bias,
        )
        .map_err(RoboticsWorldError::ComFrame)?;
        let has_tendon_armature = self.tendons.iter().any(|t| t.spec().armature > 0.0);
        if has_tendon_armature {
            let fk = forward_kinematics_into(
                &self.model,
                base,
                &self.qpos,
                &self.qvel,
                &mut self.art_ws,
            )
            .map_err(RoboticsWorldError::Articulated)?;
            let kin_ref = KinematicsRef {
                world_from_link: fk.world_from_link,
                body_twist: fk.body_twist,
            };
            for (ti, tendon) in self.tendons.iter().enumerate() {
                let arm = tendon.spec().armature;
                if arm > 0.0 {
                    let ev = evaluate_tendon_into(
                        &self.model,
                        base,
                        &kin_ref,
                        &self.qpos,
                        &self.qvel,
                        tendon,
                        self.tendon_plastic[ti],
                        &mut self.tendon_ws[ti],
                        None,
                    )
                    .map_err(RoboticsWorldError::Tendon)?;
                    if ev.jdot_qvel != 0.0 {
                        accumulate_armature_coriolis_bias(
                            arm,
                            ev.jdot_qvel,
                            self.tendon_ws[ti].sparse_colind(),
                            self.tendon_ws[ti].sparse_values(),
                            &mut bias,
                        )
                        .map_err(RoboticsWorldError::Tendon)?;
                    }
                }
            }
        }
        Ok(bias)
    }

    /// Evaluate exact smooth inverse dynamics `τ = M(q) qacc + C(q, v) v + g(q)`
    /// (including link inertias, joint armature, and reflected tendon inertia + spatial
    /// Coriolis bias) via CoM-frame RNE (MuJoCo `mj_rne` with `flg_acc = 1`, for
    /// computed-torque / operational-space control; non-mutating).
    pub fn inverse_dynamics_rne(&mut self, qacc: &[f64]) -> Result<Vec<f64>, RoboticsWorldError> {
        let nv = self.model.dof_count();
        if qacc.len() != nv {
            return Err(RoboticsWorldError::Invalid(
                "inverse_dynamics_rne qacc length mismatch",
            ));
        }
        if !qacc.iter().all(|v| v.is_finite()) {
            return Err(RoboticsWorldError::Invalid(
                "inverse_dynamics_rne qacc must be finite",
            ));
        }
        let mut tau = vec![0.0_f64; nv];
        if nv == 0 {
            return Ok(tau);
        }
        let base = BaseState::stationary(Se3::identity());
        let gravity = Vec3::new(
            self.config.gravity_world[0],
            self.config.gravity_world[1],
            self.config.gravity_world[2],
        );
        com_pos_into(&self.model, base, &self.qpos, &mut self.com_ws)
            .map_err(RoboticsWorldError::ComFrame)?;
        com_vel_into(&self.model, base, &self.qvel, &mut self.com_ws)
            .map_err(RoboticsWorldError::ComFrame)?;
        com_rne_into(
            &self.model,
            base,
            &self.qvel,
            Some(qacc),
            gravity,
            None,
            &mut self.com_ws,
            &mut tau,
        )
        .map_err(RoboticsWorldError::ComFrame)?;
        let has_tendon_armature = self.tendons.iter().any(|t| t.spec().armature > 0.0);
        if has_tendon_armature {
            let fk = forward_kinematics_into(
                &self.model,
                base,
                &self.qpos,
                &self.qvel,
                &mut self.art_ws,
            )
            .map_err(RoboticsWorldError::Articulated)?;
            let kin_ref = KinematicsRef {
                world_from_link: fk.world_from_link,
                body_twist: fk.body_twist,
            };
            for (ti, tendon) in self.tendons.iter().enumerate() {
                let arm = tendon.spec().armature;
                if arm > 0.0 {
                    let ev = evaluate_tendon_into(
                        &self.model,
                        base,
                        &kin_ref,
                        &self.qpos,
                        &self.qvel,
                        tendon,
                        self.tendon_plastic[ti],
                        &mut self.tendon_ws[ti],
                        None,
                    )
                    .map_err(RoboticsWorldError::Tendon)?;
                    let cols = self.tendon_ws[ti].sparse_colind();
                    let vals = self.tendon_ws[ti].sparse_values();
                    let mut jt_a = 0.0_f64;
                    for (&c, &v) in cols.iter().zip(vals.iter()) {
                        jt_a += v * qacc[c];
                    }
                    let scalar = arm * (jt_a + ev.jdot_qvel);
                    for (&c, &v) in cols.iter().zip(vals.iter()) {
                        tau[c] += scalar * v;
                    }
                }
            }
        }
        Ok(tau)
    }

    /// Compute discrete-time finite-difference state-transition Jacobians
    /// `(A, B)` on the Lie tangent manifold `[dq (nv) | dv (nv)]` around the
    /// world's current `(qpos, qvel)` and `command` (treating `command.qfrc_applied`
    /// as the `nu = nv` control input), without mutating committed world state.
    ///
    /// Uses [`integrate_pos_into`] / [`differentiate_pos_into`] so `Ball` and `Free`
    /// unit quaternions are perturbed and differenced exactly on `SO(3)` / `SE(3)`.
    /// Always restores the world to its exact pre-call [`RoboticsWorldCheckpoint`],
    /// even if a perturbed probe returns an error.
    pub fn transition_fd(
        &mut self,
        dt_s: f64,
        command: &WorldCommand,
        config: TransitionFdConfig,
    ) -> Result<TransitionLinearization, RoboticsWorldError> {
        self.transition_fd_with_sensors(dt_s, command, config, None)
    }

    /// Compute discrete-time finite-difference Jacobians `(A, B)` and optional
    /// sensor output Jacobians `(C, D)` over `sensor_ctx` (`Some((scene, bindings))`
    /// when `config.include_sensors == true`) without mutating committed world state.
    #[allow(clippy::too_many_lines)]
    pub fn transition_fd_with_sensors(
        &mut self,
        dt_s: f64,
        command: &WorldCommand,
        config: TransitionFdConfig,
        sensor_ctx: Option<(&SensorScene, &[SensorBinding])>,
    ) -> Result<TransitionLinearization, RoboticsWorldError> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(RoboticsWorldError::Invalid("dt_s must be finite and > 0"));
        }
        if !(config.eps.is_finite() && config.eps > 0.0) {
            return Err(RoboticsWorldError::Invalid(
                "TransitionFdConfig::eps must be finite and > 0",
            ));
        }
        let nv = self.model.dof_count();
        if command.qfrc_applied.len() != nv
            || command.act_stiffness.len() != nv
            || command.act_displacement.len() != nv
            || command.act_damping.len() != nv
            || command.qfrc_act_other.len() != nv
        {
            return Err(RoboticsWorldError::Invalid("WorldCommand length mismatch"));
        }
        let active_sensors = if config.include_sensors {
            sensor_ctx
        } else {
            None
        };
        let ns = match active_sensors {
            Some((_, bindings)) => bindings
                .iter()
                .map(|b| b.offset + b.kind.dim())
                .max()
                .unwrap_or(0),
            None => 0,
        };

        let cp = self.checkpoint();
        let q0 = self.qpos.clone();
        let v0 = self.qvel.clone();
        let model = Arc::clone(&self.model);
        let nx = 2 * nv;
        let nu = nv;
        let eps = config.eps;

        let res = (|| -> Result<TransitionLinearization, RoboticsWorldError> {
            let mut eval_probe = |q_in: &[f64],
                                  v_in: &[f64],
                                  cmd_in: &WorldCommand|
             -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), RoboticsWorldError> {
                self.restore(&cp)?;
                self.set_qpos_qvel_in_place_for_fd(q_in, v_in);
                if !self.joint_drivetrains.is_empty() && self.config.enable_actuation {
                    self.step_drivetrains(dt_s, cmd_in)?;
                } else {
                    self.step(dt_s, cmd_in)?;
                }
                let qn = self.qpos.clone();
                let vn = self.qvel.clone();
                let mut sn = vec![0.0_f64; ns];
                if let Some((scene, bindings)) = active_sensors
                    && ns > 0
                {
                    for stage in [SensorStage::Pos, SensorStage::Vel, SensorStage::Acc] {
                        self.evaluate_sensors(scene, bindings, stage, &mut sn)?;
                    }
                }
                Ok((qn, vn, sn))
            };

            let (q_nom, v_nom, s_nom) = if config.centered {
                (Vec::new(), Vec::new(), Vec::new())
            } else {
                eval_probe(&q0, &v0, command)?
            };

            let mut a = vec![0.0_f64; nx * nx];
            let mut b = vec![0.0_f64; nx * nu];
            let mut c = active_sensors.map(|_| vec![0.0_f64; ns * nx]);
            let mut d = active_sensors.map(|_| vec![0.0_f64; ns * nu]);

            let mut dir = vec![0.0_f64; nv];
            let mut q_pert = vec![0.0_f64; q0.len()];
            let mut dq_col = vec![0.0_f64; nv];

            // Position tangent columns 0..nv.
            for col in 0..nv {
                dir.fill(0.0);
                dir[col] = 1.0;
                integrate_pos_into(&model, &q0, &dir, eps, &mut q_pert)
                    .map_err(RoboticsWorldError::Articulated)?;
                let (qp, vp, sp) = eval_probe(&q_pert, &v0, command)?;
                let (qm, vm, sm, denom) = if config.centered {
                    integrate_pos_into(&model, &q0, &dir, -eps, &mut q_pert)
                        .map_err(RoboticsWorldError::Articulated)?;
                    let (qm, vm, sm) = eval_probe(&q_pert, &v0, command)?;
                    (qm, vm, sm, 2.0 * eps)
                } else {
                    (q_nom.clone(), v_nom.clone(), s_nom.clone(), eps)
                };
                differentiate_pos_into(&model, &qm, &qp, denom, &mut dq_col)
                    .map_err(RoboticsWorldError::Articulated)?;
                let inv_d = 1.0 / denom;
                for row in 0..nv {
                    a[row * nx + col] = dq_col[row];
                    a[(nv + row) * nx + col] = (vp[row] - vm[row]) * inv_d;
                }
                if let Some(ref mut c_mat) = c {
                    for row in 0..ns {
                        c_mat[row * nx + col] = (sp[row] - sm[row]) * inv_d;
                    }
                }
            }

            // Velocity columns nv..2*nv.
            let mut v_pert = v0.clone();
            for col in 0..nv {
                v_pert.copy_from_slice(&v0);
                v_pert[col] += eps;
                let (qp, vp, sp) = eval_probe(&q0, &v_pert, command)?;
                let (qm, vm, sm, denom) = if config.centered {
                    v_pert.copy_from_slice(&v0);
                    v_pert[col] -= eps;
                    let (qm, vm, sm) = eval_probe(&q0, &v_pert, command)?;
                    (qm, vm, sm, 2.0 * eps)
                } else {
                    (q_nom.clone(), v_nom.clone(), s_nom.clone(), eps)
                };
                differentiate_pos_into(&model, &qm, &qp, denom, &mut dq_col)
                    .map_err(RoboticsWorldError::Articulated)?;
                let inv_d = 1.0 / denom;
                let xcol = nv + col;
                for row in 0..nv {
                    a[row * nx + xcol] = dq_col[row];
                    a[(nv + row) * nx + xcol] = (vp[row] - vm[row]) * inv_d;
                }
                if let Some(ref mut c_mat) = c {
                    for row in 0..ns {
                        c_mat[row * nx + xcol] = (sp[row] - sm[row]) * inv_d;
                    }
                }
            }

            // Control columns 0..nu (`qfrc_applied`).
            let mut cmd_pert = command.clone();
            for col in 0..nu {
                cmd_pert.qfrc_applied.copy_from_slice(&command.qfrc_applied);
                cmd_pert.qfrc_applied[col] += eps;
                let (qp, vp, sp) = eval_probe(&q0, &v0, &cmd_pert)?;
                let (qm, vm, sm, denom) = if config.centered {
                    cmd_pert.qfrc_applied.copy_from_slice(&command.qfrc_applied);
                    cmd_pert.qfrc_applied[col] -= eps;
                    let (qm, vm, sm) = eval_probe(&q0, &v0, &cmd_pert)?;
                    (qm, vm, sm, 2.0 * eps)
                } else {
                    (q_nom.clone(), v_nom.clone(), s_nom.clone(), eps)
                };
                differentiate_pos_into(&model, &qm, &qp, denom, &mut dq_col)
                    .map_err(RoboticsWorldError::Articulated)?;
                let inv_d = 1.0 / denom;
                for row in 0..nv {
                    b[row * nu + col] = dq_col[row];
                    b[(nv + row) * nu + col] = (vp[row] - vm[row]) * inv_d;
                }
                if let Some(ref mut d_mat) = d {
                    for row in 0..ns {
                        d_mat[row * nu + col] = (sp[row] - sm[row]) * inv_d;
                    }
                }
            }

            Ok(TransitionLinearization {
                nx,
                nv,
                na: 0,
                nu,
                ns,
                a,
                b,
                c,
                d,
                centered: config.centered,
                eps,
            })
        })();

        // Always restore committed world state (0-ULP clean even if a probe failed).
        let _ = self.restore(&cp);
        res
    }

    /// Compute finite-difference Jacobians `(DfDq, DfDv, DfDa)` of contact-consistent
    /// discrete inverse dynamics `qfrc_inverse(q, v, a)` on the Lie tangent manifold
    /// `R^n × SO(3)^k × SE(3)^m` around current `(qpos, qvel)` and `qacc_discrete`
    /// without mutating committed world state (matching MuJoCo `mjd_inverseFD`).
    pub fn inverse_fd(
        &mut self,
        dt_s: f64,
        command: &WorldCommand,
        qacc_discrete: &[f64],
        config: InverseFdConfig,
    ) -> Result<InverseDynamicsJacobians, RoboticsWorldError> {
        self.inverse_fd_with_sensors(dt_s, command, qacc_discrete, config, None)
    }

    /// Compute finite-difference Jacobians `(DfDq, DfDv, DfDa)` and optional sensor
    /// Jacobians `(DsDq, DsDv, DsDa)` over `sensor_ctx` (`Some((scene, bindings))` when
    /// `config.include_sensors == true`) without mutating committed world state.
    #[allow(clippy::too_many_lines)]
    pub fn inverse_fd_with_sensors(
        &mut self,
        dt_s: f64,
        command: &WorldCommand,
        qacc_discrete: &[f64],
        config: InverseFdConfig,
        sensor_ctx: Option<(&SensorScene, &[SensorBinding])>,
    ) -> Result<InverseDynamicsJacobians, RoboticsWorldError> {
        if !self.config.integrator.supports_discrete_inverse() {
            return Err(RoboticsWorldError::DiscreteMetric(
                DiscreteMetricError::UnsupportedIntegrator {
                    integrator: self.config.integrator,
                },
            ));
        }
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(RoboticsWorldError::Invalid("dt_s must be finite and > 0"));
        }
        if !(config.eps.is_finite() && config.eps > 0.0) {
            return Err(RoboticsWorldError::Invalid(
                "InverseFdConfig::eps must be finite and > 0",
            ));
        }
        let nv = self.model.dof_count();
        if qacc_discrete.len() != nv {
            return Err(RoboticsWorldError::Invalid(
                "qacc_discrete length must equal dof_count()",
            ));
        }
        if qacc_discrete.iter().any(|v| !v.is_finite()) {
            return Err(RoboticsWorldError::Invalid("qacc_discrete must be finite"));
        }
        if command.qfrc_applied.len() != nv
            || command.act_stiffness.len() != nv
            || command.act_displacement.len() != nv
            || command.act_damping.len() != nv
            || command.qfrc_act_other.len() != nv
        {
            return Err(RoboticsWorldError::Invalid("WorldCommand length mismatch"));
        }
        let active_sensors = if config.include_sensors {
            sensor_ctx
        } else {
            None
        };
        let ns = match active_sensors {
            Some((_, bindings)) => bindings
                .iter()
                .map(|b| b.offset + b.kind.dim())
                .max()
                .unwrap_or(0),
            None => 0,
        };

        let cp = self.checkpoint();
        let model = Arc::clone(&self.model);
        let q0 = self.qpos.clone();
        let v0 = self.qvel.clone();
        let a0 = qacc_discrete.to_vec();
        let eps = config.eps;

        let res = (|| -> Result<InverseDynamicsJacobians, RoboticsWorldError> {
            let mut eval_probe = |q_in: &[f64],
                                  v_in: &[f64],
                                  a_in: &[f64]|
             -> Result<(Vec<f64>, Vec<f64>), RoboticsWorldError> {
                self.set_qpos_qvel_qacc_in_place_for_fd(q_in, v_in, a_in);
                let inv = if !self.joint_drivetrains.is_empty() && self.config.enable_actuation {
                    let folded = self.fold_drivetrains_command(dt_s, command)?;
                    self.inverse_discrete(dt_s, &folded, a_in)?
                } else {
                    self.inverse_discrete(dt_s, command, a_in)?
                };
                let mut s_out = vec![0.0_f64; ns];
                if let Some((scene, bindings)) = active_sensors
                    && ns > 0
                {
                    let _ = self.evaluate_sensors(scene, bindings, SensorStage::Pos, &mut s_out)?;
                    let _ = self.evaluate_sensors(scene, bindings, SensorStage::Vel, &mut s_out)?;
                    let _ = self.evaluate_sensors(scene, bindings, SensorStage::Acc, &mut s_out)?;
                }
                Ok((inv.qfrc_inverse, s_out))
            };

            let (f_nom, s_nom) = if config.centered {
                (Vec::new(), Vec::new())
            } else {
                eval_probe(&q0, &v0, &a0)?
            };

            let mut df_dq = vec![0.0_f64; nv * nv];
            let mut df_dv = vec![0.0_f64; nv * nv];
            let mut df_da = vec![0.0_f64; nv * nv];
            let mut ds_dq = active_sensors.map(|_| vec![0.0_f64; ns * nv]);
            let mut ds_dv = active_sensors.map(|_| vec![0.0_f64; ns * nv]);
            let mut ds_da = active_sensors.map(|_| vec![0.0_f64; ns * nv]);

            let mut dir = vec![0.0_f64; nv];
            let mut q_pert = vec![0.0_f64; q0.len()];
            let mut v_pert = v0.clone();
            let mut a_pert = a0.clone();

            // Position tangent columns 0..nv.
            for col in 0..nv {
                dir.fill(0.0);
                dir[col] = 1.0;
                integrate_pos_into(&model, &q0, &dir, eps, &mut q_pert)
                    .map_err(RoboticsWorldError::Articulated)?;
                let (fp, sp) = eval_probe(&q_pert, &v0, &a0)?;
                let (fm, sm, denom) = if config.centered {
                    integrate_pos_into(&model, &q0, &dir, -eps, &mut q_pert)
                        .map_err(RoboticsWorldError::Articulated)?;
                    let (fm, sm) = eval_probe(&q_pert, &v0, &a0)?;
                    (fm, sm, 2.0 * eps)
                } else {
                    (f_nom.clone(), s_nom.clone(), eps)
                };
                let inv_d = 1.0 / denom;
                for row in 0..nv {
                    df_dq[row * nv + col] = (fp[row] - fm[row]) * inv_d;
                }
                if let Some(ref mut smat) = ds_dq {
                    for row in 0..ns {
                        smat[row * nv + col] = (sp[row] - sm[row]) * inv_d;
                    }
                }
            }

            // Velocity columns 0..nv.
            for col in 0..nv {
                v_pert.copy_from_slice(&v0);
                v_pert[col] += eps;
                let (fp, sp) = eval_probe(&q0, &v_pert, &a0)?;
                let (fm, sm, denom) = if config.centered {
                    v_pert.copy_from_slice(&v0);
                    v_pert[col] -= eps;
                    let (fm, sm) = eval_probe(&q0, &v_pert, &a0)?;
                    (fm, sm, 2.0 * eps)
                } else {
                    (f_nom.clone(), s_nom.clone(), eps)
                };
                let inv_d = 1.0 / denom;
                for row in 0..nv {
                    df_dv[row * nv + col] = (fp[row] - fm[row]) * inv_d;
                }
                if let Some(ref mut smat) = ds_dv {
                    for row in 0..ns {
                        smat[row * nv + col] = (sp[row] - sm[row]) * inv_d;
                    }
                }
            }

            // Acceleration columns 0..nv.
            for col in 0..nv {
                a_pert.copy_from_slice(&a0);
                a_pert[col] += eps;
                let (fp, sp) = eval_probe(&q0, &v0, &a_pert)?;
                let (fm, sm, denom) = if config.centered {
                    a_pert.copy_from_slice(&a0);
                    a_pert[col] -= eps;
                    let (fm, sm) = eval_probe(&q0, &v0, &a_pert)?;
                    (fm, sm, 2.0 * eps)
                } else {
                    (f_nom.clone(), s_nom.clone(), eps)
                };
                let inv_d = 1.0 / denom;
                for row in 0..nv {
                    df_da[row * nv + col] = (fp[row] - fm[row]) * inv_d;
                }
                if let Some(ref mut smat) = ds_da {
                    for row in 0..ns {
                        smat[row * nv + col] = (sp[row] - sm[row]) * inv_d;
                    }
                }
            }

            Ok(InverseDynamicsJacobians {
                nv,
                ns,
                df_dq,
                df_dv,
                df_da,
                ds_dq,
                ds_dv,
                ds_da,
                centered: config.centered,
                eps,
            })
        })();

        let _ = self.restore(&cp);
        res
    }

    fn solve_prepared(
        &mut self,
        prep: &PreparedSubstep,
        extra_contacts: &[ExternalContact],
        record_np_errors: bool,
    ) -> Result<SolvedSubstep, RoboticsWorldError> {
        match self.solve_or_invert_prepared(
            prep,
            extra_contacts,
            record_np_errors,
            SolveOrInvert::Forward,
        )? {
            SolveOrInvertOut::Forward(s) => Ok(s),
            SolveOrInvertOut::Inverse(_) => unreachable!("Forward mode returns Forward"),
        }
    }

    fn solve_or_invert_prepared(
        &mut self,
        prep: &PreparedSubstep,
        extra_contacts: &[ExternalContact],
        record_np_errors: bool,
        mode: SolveOrInvert<'_>,
    ) -> Result<SolveOrInvertOut, RoboticsWorldError> {
        let mut scratch = core::mem::take(&mut self.step_scratch);
        let res = self.solve_or_invert_prepared_with_scratch(
            prep,
            extra_contacts,
            record_np_errors,
            mode,
            &mut scratch,
        );
        self.step_scratch = scratch;
        res
    }

    #[allow(clippy::too_many_lines)]
    fn solve_or_invert_prepared_with_scratch(
        &mut self,
        prep: &PreparedSubstep,
        extra_contacts: &[ExternalContact],
        record_np_errors: bool,
        mode: SolveOrInvert<'_>,
        scratch: &mut WorldStepScratch,
    ) -> Result<SolveOrInvertOut, RoboticsWorldError> {
        let h = prep.dt_s;
        let nv = self.model.dof_count();
        let nlink = self.model.link_count();
        let base = BaseState::stationary(Se3::identity());
        let gravity = Vec3::new(
            self.config.gravity_world[0],
            self.config.gravity_world[1],
            self.config.gravity_world[2],
        );

        for c in extra_contacts {
            validate_external_contact(c, nlink)?;
        }
        let mut tree_awake = prep.tree_awake.clone();
        propagate_wake_fixpoint_all(
            &self.model,
            &prep.detected_contacts,
            extra_contacts,
            &self.grasps,
            &self.equalities,
            &self.tree_sleep_cycle,
            &self.actuator_tree_couplings,
            &mut tree_awake,
        );

        // Evaluate all registered fixed/spatial tendons at current kinematics so
        // cross-tree tendon couplings wake coupled trees before contact re-detection.
        // Skip evaluation when every dynamic tree referenced by a tendon is asleep (`N5`).
        let kin_ref = KinematicsRef {
            world_from_link: &prep.link_poses,
            body_twist: &prep.link_twists,
        };
        let mut tendon_evals: Vec<TendonEvalResult> = Vec::with_capacity(self.tendons.len());
        let mut tendon_lengths: Vec<f64> = Vec::with_capacity(self.tendons.len());
        let mut tendon_vels: Vec<f64> = Vec::with_capacity(self.tendons.len());
        let mut tendon_skipped: Vec<bool> = vec![false; self.tendons.len()];
        let mut next_plastic: Vec<f64> = self.tendon_plastic.clone();
        for (ti, tendon) in self.tendons.iter().enumerate() {
            let all_asleep = self.config.enable_sleep
                && !self.tendon_trees[ti].is_empty()
                && self.tendon_trees[ti].iter().all(|&t| !tree_awake[t]);
            if all_asleep && let Some(&cached) = self.last_tendon_evals.get(ti) {
                let mut ev = cached;
                ev.velocity = 0.0;
                tendon_lengths.push(ev.length);
                tendon_vels.push(0.0);
                tendon_evals.push(ev);
                tendon_skipped[ti] = true;
                continue;
            }
            let ev = evaluate_tendon_into(
                &self.model,
                base,
                &kin_ref,
                &self.qpos,
                &self.qvel,
                tendon,
                self.tendon_plastic[ti],
                &mut self.tendon_ws[ti],
                None,
            )
            .map_err(RoboticsWorldError::Tendon)?;
            if self.config.enable_passive_springs
                && let Some(plastic_spec) = tendon.spec().plastic
            {
                let _ = update_plastic_yield(
                    tendon.spec().spring,
                    plastic_spec,
                    ev.length,
                    &mut next_plastic[ti],
                );
            }
            tendon_lengths.push(ev.length);
            tendon_vels.push(ev.velocity);
            tendon_evals.push(ev);
        }
        if !self.tendons.is_empty() {
            let mut dof_tree_tmp = vec![0usize; nv];
            for (li, link) in self.model.links().iter().enumerate() {
                if let (Some(va), Some(tid)) = (self.model.dof_index(li), self.model.tree_id(li)) {
                    for col in 0..link.joint().dof_count() {
                        dof_tree_tmp[va + col] = tid;
                    }
                }
            }
            loop {
                let mut changed = false;
                for (ti, ws) in self.tendon_ws.iter().enumerate() {
                    if tendon_skipped[ti] {
                        let any_awake = self.tendon_trees[ti].iter().any(|&t| tree_awake[t]);
                        if any_awake {
                            for &t in &self.tendon_trees[ti] {
                                if !tree_awake[t] {
                                    tree_awake[t] = true;
                                    changed = true;
                                }
                            }
                        }
                        continue;
                    }
                    let cols = ws.sparse_colind();
                    if cols.len() <= 1 {
                        continue;
                    }
                    let any_awake = cols.iter().any(|&d| d < nv && tree_awake[dof_tree_tmp[d]]);
                    if any_awake {
                        for &d in cols {
                            if d < nv && !tree_awake[dof_tree_tmp[d]] {
                                tree_awake[dof_tree_tmp[d]] = true;
                                changed = true;
                            }
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
            propagate_wake_fixpoint_all(
                &self.model,
                &prep.detected_contacts,
                extra_contacts,
                &self.grasps,
                &self.equalities,
                &self.tree_sleep_cycle,
                &self.actuator_tree_couplings,
                &mut tree_awake,
            );
            // If a previously all-asleep tendon just woke during propagation, evaluate it now.
            for (ti, tendon) in self.tendons.iter().enumerate() {
                if tendon_skipped[ti] && self.tendon_trees[ti].iter().any(|&t| tree_awake[t]) {
                    let ev = evaluate_tendon_into(
                        &self.model,
                        base,
                        &kin_ref,
                        &self.qpos,
                        &self.qvel,
                        tendon,
                        self.tendon_plastic[ti],
                        &mut self.tendon_ws[ti],
                        None,
                    )
                    .map_err(RoboticsWorldError::Tendon)?;
                    if self.config.enable_passive_springs
                        && let Some(plastic_spec) = tendon.spec().plastic
                    {
                        let _ = update_plastic_yield(
                            tendon.spec().spring,
                            plastic_spec,
                            ev.length,
                            &mut next_plastic[ti],
                        );
                    }
                    tendon_lengths[ti] = ev.length;
                    tendon_vels[ti] = ev.velocity;
                    tendon_evals[ti] = ev;
                }
            }
        }

        let redetected = if self.config.enable_sleep
            && (self.prepared_contacts_stale || tree_awake != prep.tree_awake)
        {
            Some(self.detect_contacts_fixpoint_with_scratch(
                h,
                &prep.link_poses,
                &prep.link_twists,
                extra_contacts,
                &mut tree_awake,
                record_np_errors,
                scratch,
            )?)
        } else {
            None
        };
        let (
            detected_contacts,
            detected_meta,
            broadphase_pairs,
            contacts_culled,
            speculative_ccd_contacts,
        ): (&[ExternalContact], &[DetectedContactMeta], usize, usize, usize) = match &redetected {
            Some(b) => (
                b.contacts.as_slice(),
                b.meta.as_slice(),
                b.broadphase_pairs,
                b.contacts_culled,
                b.speculative_ccd_contacts,
            ),
            None => (
                prep.detected_contacts.as_slice(),
                prep.detected_meta.as_slice(),
                prep.broadphase_pairs,
                prep.contacts_culled,
                prep.speculative_ccd_contacts,
            ),
        };

        // RNEA bias (gravity + Coriolis + centrifugal + tendon armature Coriolis bias +
        // runtime LinkPointLoad gravitational wrenches).
        let zero_acc = vec![0.0; nv];
        let mut ext_wrenches = vec![Wrench::default(); nlink];
        for (li, load_opt) in self.link_loads.iter().enumerate() {
            if let Some(load) = load_opt
                && load.mass_kg > 0.0
                && self.model.tree_id(li).is_none_or(|tid| tree_awake[tid])
            {
                let f_w = gravity.scale(load.mass_kg);
                let f_b = prep.link_poses[li]
                    .rotation()
                    .inverse()
                    .rotate(f_w)
                    .map_err(|_| RoboticsWorldError::Invalid("non-finite link load wrench"))?;
                let r_b = Vec3::new(
                    load.offset_local_m[0],
                    load.offset_local_m[1],
                    load.offset_local_m[2],
                );
                ext_wrenches[li] = Wrench::new(r_b.cross(f_b), f_b);
            }
        }
        let mut qfrc_bias: Vec<f64> = inverse_dynamics_into(
            &self.model,
            base,
            &self.qpos,
            &self.qvel,
            &zero_acc,
            gravity,
            &ext_wrenches,
            &mut self.art_ws,
        )
        .map_err(RoboticsWorldError::Articulated)?
        .generalized_force
        .to_vec();

        // Per-body gravity compensation (`body_gravcomp`) split per DoF according to
        // `joint.act_gravcomp()` (matching MuJoCo `mj_gravcomp`: `act_gravcomp == true`
        // routes gravity compensation into `qfrc_actuator`, whereas `false` routes it into
        // `qfrc_passive`) + polynomial joint spring forces + nonlinear pull-only tendon
        // residuals (sleeping DoFs masked to 0).
        let raw_gravcomp = evaluate_gravcomp(&self.model, base, &self.qpos, gravity)
            .map_err(RoboticsWorldError::Articulated)?;
        let mut qfrc_passive_other = vec![0.0_f64; nv];
        let mut qfrc_act_other_eff = if self.config.enable_actuation {
            prep.command.qfrc_act_other.clone()
        } else {
            vec![0.0_f64; nv]
        };
        let mut act_stiff_buf = if self.config.enable_actuation {
            prep.command.act_stiffness.clone()
        } else {
            vec![0.0_f64; nv]
        };
        let mut act_damp_buf = if self.config.enable_actuation {
            prep.command.act_damping.clone()
        } else {
            vec![0.0_f64; nv]
        };
        let zero_act_vec = vec![0.0_f64; nv];
        let act_disp_eff: &[f64] = if self.config.enable_actuation {
            &prep.command.act_displacement
        } else {
            &zero_act_vec
        };

        // Passive linear + polynomial spring (`stiffness_poly`, plastic refs) and
        // linear + odd-polynomial damper (`damping_poly`) arrays from ArticulatedModel.
        let mut p_stiff = vec![0.0; nv];
        let mut p_disp = vec![0.0; nv];
        let mut p_damp = vec![0.0; nv];
        let mut dof_awake = vec![true; nv];
        let mut dof_tree = vec![0usize; nv];
        for (li, link) in self.model.links().iter().enumerate() {
            let Some(va) = self.model.dof_index(li) else {
                continue;
            };
            let tid = self.model.tree_id(li).unwrap_or(0);
            let is_awake = self.model.tree_id(li).is_none_or(|t| tree_awake[t]);
            let act_gc = link.joint().act_gravcomp();
            let dp = link.joint().dynamics();
            let k = if self.config.enable_passive_springs {
                dp.stiffness()
            } else {
                0.0
            };
            let spoly = if self.config.enable_passive_springs {
                dp.stiffness_poly()
            } else {
                [0.0, 0.0]
            };
            let linear_spring_only = spoly[0] == 0.0 && spoly[1] == 0.0;
            let b = if self.config.enable_passive_dampers {
                dp.damping()
            } else {
                0.0
            };
            let [b1, b2] = if self.config.enable_passive_dampers {
                dp.damping_poly()
            } else {
                [0.0, 0.0]
            };
            let explicit_euler_damp = self.config.integrator
                == ArticulatedIntegrator::ImplicitFast
                && !self.config.enable_euler_damp;
            for col in 0..link.joint().dof_count() {
                let d = va + col;
                let v = self.qvel[d];
                let b_poly = if b1 != 0.0 || b2 != 0.0 {
                    b1 * v.abs() + b2 * (v * v)
                } else {
                    0.0
                };
                if explicit_euler_damp {
                    p_damp[d] = 0.0;
                    if is_awake {
                        qfrc_passive_other[d] -= (b + b_poly) * v;
                    }
                } else {
                    p_damp[d] = b + b_poly;
                }
                p_stiff[d] = if linear_spring_only { k } else { 0.0 };
                dof_awake[d] = is_awake;
                dof_tree[d] = tid;
                if is_awake {
                    if act_gc {
                        if self.config.enable_actuation {
                            qfrc_act_other_eff[d] += raw_gravcomp[d];
                        }
                    } else if self.config.enable_passive_fluid {
                        qfrc_passive_other[d] += raw_gravcomp[d];
                    }
                } else {
                    qfrc_act_other_eff[d] = 0.0;
                }
            }
            if self.config.enable_actuation
                && is_awake
                && link.joint().is_scalar()
                && let Some([lo, hi]) = self.joint_actuator_frc_ranges[li]
            {
                let f_curr = qfrc_act_other_eff[va]
                    - act_stiff_buf[va] * act_disp_eff[va]
                    - act_damp_buf[va] * self.qvel[va];
                if f_curr <= lo || f_curr >= hi {
                    qfrc_act_other_eff[va] = f_curr.clamp(lo, hi);
                    act_stiff_buf[va] = 0.0;
                    act_damp_buf[va] = 0.0;
                }
            }
            if self.config.enable_passive_springs
                && dp.has_spring()
                && let Some(qa) = self.model.qpos_adr(li)
            {
                match link.joint().kind() {
                    JointKind::Fixed => {}
                    JointKind::Revolute | JointKind::Prismatic | JointKind::Helical => {
                        let q_ref = self
                            .joint_plastic
                            .scalar_spring_ref(li)
                            .unwrap_or_else(|| dp.spring_ref());
                        let x = self.qpos[qa] - q_ref;
                        if linear_spring_only {
                            p_disp[va] = x;
                        } else {
                            let k_eff = poly_spring_force_coeff(k, spoly, x);
                            let k_tan = poly_spring_tangent_stiffness(k, spoly, x);
                            p_stiff[va] = k_tan.max(0.0);
                            p_disp[va] = 0.0;
                            if is_awake {
                                qfrc_passive_other[va] += -k_eff * x;
                            }
                        }
                    }
                    JointKind::Ball => {
                        let q_ref = self
                            .joint_plastic
                            .ball_spring_ref_quat(li)
                            .unwrap_or_else(|| dp.spring_ref_quat());
                        let d = quat_spring_disp(&self.qpos[qa..qa + 4], q_ref)?;
                        if linear_spring_only {
                            p_disp[va] = d.x;
                            p_disp[va + 1] = d.y;
                            p_disp[va + 2] = d.z;
                        } else {
                            let r = det::sqrt(d.dot(d));
                            let k_eff = poly_spring_force_coeff(k, spoly, r);
                            let k_tan = poly_spring_tangent_stiffness(k, spoly, r)
                                .max(k_eff)
                                .max(0.0);
                            for c in 0..3 {
                                p_stiff[va + c] = k_tan;
                                p_disp[va + c] = 0.0;
                            }
                            if is_awake {
                                qfrc_passive_other[va] += -k_eff * d.x;
                                qfrc_passive_other[va + 1] += -k_eff * d.y;
                                qfrc_passive_other[va + 2] += -k_eff * d.z;
                            }
                        }
                    }
                    JointKind::Free => {
                        let t_ref = dp.spring_ref_translation();
                        let dt_vec = Vec3::new(
                            self.qpos[qa] - t_ref.x,
                            self.qpos[qa + 1] - t_ref.y,
                            self.qpos[qa + 2] - t_ref.z,
                        );
                        let d = quat_spring_disp(&self.qpos[qa + 3..qa + 7], dp.spring_ref_quat())?;
                        if linear_spring_only {
                            p_disp[va] = dt_vec.x;
                            p_disp[va + 1] = dt_vec.y;
                            p_disp[va + 2] = dt_vec.z;
                            p_disp[va + 3] = d.x;
                            p_disp[va + 4] = d.y;
                            p_disp[va + 5] = d.z;
                        } else {
                            let r_t = det::sqrt(dt_vec.dot(dt_vec));
                            let k_t = poly_spring_force_coeff(k, spoly, r_t);
                            let k_t_tan = poly_spring_tangent_stiffness(k, spoly, r_t)
                                .max(k_t)
                                .max(0.0);
                            let r_r = det::sqrt(d.dot(d));
                            let k_r = poly_spring_force_coeff(k, spoly, r_r);
                            let k_r_tan = poly_spring_tangent_stiffness(k, spoly, r_r)
                                .max(k_r)
                                .max(0.0);
                            for c in 0..3 {
                                p_stiff[va + c] = k_t_tan;
                                p_disp[va + c] = 0.0;
                                p_stiff[va + 3 + c] = k_r_tan;
                                p_disp[va + 3 + c] = 0.0;
                            }
                            if is_awake {
                                qfrc_passive_other[va] += -k_t * dt_vec.x;
                                qfrc_passive_other[va + 1] += -k_t * dt_vec.y;
                                qfrc_passive_other[va + 2] += -k_t * dt_vec.z;
                                qfrc_passive_other[va + 3] += -k_r * d.x;
                                qfrc_passive_other[va + 4] += -k_r * d.y;
                                qfrc_passive_other[va + 5] += -k_r * d.z;
                            }
                        }
                    }
                }
            }
        }
        let act_stiff_eff: &[f64] = &act_stiff_buf;
        let act_damp_eff: &[f64] = &act_damp_buf;

        let mut cross_couplings: Vec<CrossBranchCoupling<'_>> =
            Vec::with_capacity(self.tendons.len());
        let mut tendon_is_awake: Vec<bool> = vec![false; self.tendons.len()];
        for (ti, tendon) in self.tendons.iter().enumerate() {
            let cols = self.tendon_ws[ti].sparse_colind();
            let vals = self.tendon_ws[ti].sparse_values();
            let active_tree = cols.iter().any(|&d| d < nv && dof_awake[d]);
            tendon_is_awake[ti] = active_tree;
            if !active_tree || cols.is_empty() {
                continue;
            }
            let ev = &tendon_evals[ti];
            let tendon_armature = tendon.spec().armature;
            if tendon_armature > 0.0 && ev.jdot_qvel != 0.0 {
                accumulate_armature_coriolis_bias(
                    tendon_armature,
                    ev.jdot_qvel,
                    cols,
                    vals,
                    &mut qfrc_bias,
                )
                .map_err(RoboticsWorldError::Tendon)?;
            }
            let has_spring_or_damp = (self.config.enable_passive_springs
                && (ev.force.dt_dl > 0.0 || ev.force.frc_spring != 0.0))
                || (self.config.enable_passive_dampers
                    && (ev.force.dt_dldot > 0.0 || ev.force.frc_damper != 0.0))
                || (self.config.enable_passive_springs
                    && self.config.enable_passive_dampers
                    && ev.force.tension != 0.0);
            if has_spring_or_damp || tendon_armature > 0.0 {
                let mut coupling =
                    self.tendon_ws[ti].as_cross_branch_coupling_for_tendon(tendon, ev, false);
                if !self.config.enable_passive_springs {
                    coupling.stiffness = 0.0;
                }
                if !self.config.enable_passive_dampers {
                    coupling.damping = 0.0;
                }
                // For nonlinear pull-only damped cables, `CrossBranchCoupling` adds
                // `(-dt_dl * displacement - dt_dldot * Ldot)` to `qfrc_passive` and puts the
                // exact implicit tangent `(dt_dl, dt_dldot)` into `M_tilde`; add the exact
                // residual `(-tension) - (-dt_dl * displacement - dt_dldot * Ldot)` to
                // `qfrc_passive_other` so the explicit RHS equals exact `-tension` with zero
                // double-counting!
                if has_spring_or_damp
                    && matches!(tendon.spec().spring, TendonSpringLaw::PullOnlyDampedCable { .. })
                {
                    let linear_f = -coupling.stiffness * coupling.displacement
                        - coupling.damping * ev.velocity;
                    let exact_f = match (
                        self.config.enable_passive_springs,
                        self.config.enable_passive_dampers,
                    ) {
                        (true, true) => -ev.force.tension,
                        (true, false) => ev.force.frc_spring,
                        (false, true) => ev.force.frc_damper,
                        (false, false) => 0.0,
                    };
                    let residual = exact_f - linear_f;
                    if residual != 0.0 {
                        for (&d, &j) in cols.iter().zip(vals.iter()) {
                            if d < nv {
                                qfrc_passive_other[d] += j * residual;
                            }
                        }
                    }
                }
                if coupling.armature > 0.0 || coupling.stiffness != 0.0 || coupling.damping != 0.0 {
                    cross_couplings.push(coupling);
                }
            }
        }

        // Aerodynamic & hydrodynamic fluid forces (`InertiaBoxFluidBody` fallback +
        // per-geom `EllipsoidFluidGeom` drag, Lamb added-mass, Kutta-Joukowski & Magnus lift),
        // with optional implicit diagonal dissipative drag stabilization under
        // `DiscreteMetric` / `ImplicitFast`.
        let mut qfrc_fluid = vec![0.0_f64; nv];
        let mut fluid_diag_damp = vec![0.0_f64; nv];
        let mut fluid_receipt = FluidAccumulationReceipt::default();
        if self.config.enable_passive_fluid && self.config.fluid_medium.is_active() && nv > 0 {
            if self.fluid_ws.is_none() {
                self.fluid_ws = Some(
                    FluidWorkspace::for_model(&self.model).map_err(RoboticsWorldError::Fluid)?,
                );
            }
            let kin = Kinematics {
                world_from_link: prep.link_poses.clone(),
                body_twist: prep.link_twists.clone(),
            };
            let fluid_awake = self.config.enable_sleep.then_some(tree_awake.as_slice());
            let use_implicit_fluid = self.config.enable_implicit_fluid_damping
                && matches!(
                    self.config.integrator,
                    ArticulatedIntegrator::DiscreteMetric
                        | ArticulatedIntegrator::ImplicitFast
                        | ArticulatedIntegrator::ImplicitFull
                );
            let Self {
                model,
                qpos,
                qvel,
                config,
                ellipsoid_fluid_geoms,
                fluid_ws,
                fluid_vel_jac_buf,
                ..
            } = self;
            let fluid_ws = fluid_ws.as_mut().expect("initialized above");
            if use_implicit_fluid {
                let jac_len = nv * nv;
                if fluid_vel_jac_buf.len() != jac_len {
                    fluid_vel_jac_buf.resize(jac_len, 0.0);
                } else {
                    fluid_vel_jac_buf.fill(0.0);
                }
                fluid_receipt = accumulate_fluid_forces_and_jacobians(
                    model,
                    qpos,
                    &kin,
                    &config.fluid_medium,
                    ellipsoid_fluid_geoms,
                    config.enable_fluid_inertia_box_fallback,
                    fluid_awake,
                    FluidJacobianMode::DragOnlyDissipative,
                    fluid_ws,
                    &mut qfrc_fluid,
                    Some(fluid_vel_jac_buf.as_mut_slice()),
                )
                .map_err(RoboticsWorldError::Fluid)?;
                for d in 0..nv {
                    if dof_awake[d] {
                        let b_fluid = (-fluid_vel_jac_buf[d * nv + d]).max(0.0);
                        fluid_diag_damp[d] = b_fluid;
                        p_damp[d] += b_fluid;
                        // Offset by `+b_fluid * qvel[d]` so `qfrc_passive[d] = qfrc_passive_other[d]
                        // - p_damp[d] * qvel[d]` equals exact `qfrc_fluid[d]` with zero double-counting,
                        // while `M_eff` gains `+h * b_fluid` for unconditional viscous stability!
                        qfrc_passive_other[d] += qfrc_fluid[d] + b_fluid * qvel[d];
                    } else {
                        qfrc_fluid[d] = 0.0;
                    }
                }
            } else {
                fluid_receipt = accumulate_fluid_forces_and_jacobians(
                    model,
                    qpos,
                    &kin,
                    &config.fluid_medium,
                    ellipsoid_fluid_geoms,
                    config.enable_fluid_inertia_box_fallback,
                    fluid_awake,
                    FluidJacobianMode::None,
                    fluid_ws,
                    &mut qfrc_fluid,
                    None,
                )
                .map_err(RoboticsWorldError::Fluid)?;
                for d in 0..nv {
                    if dof_awake[d] {
                        qfrc_passive_other[d] += qfrc_fluid[d];
                    } else {
                        qfrc_fluid[d] = 0.0;
                    }
                }
            }
        }

        // Refresh subtree_com-rooted Jacobian workspace once per step.
        com_pos_into(&self.model, base, &self.qpos, &mut self.com_ws)
            .map_err(RoboticsWorldError::ComFrame)?;
        com_vel_into(&self.model, base, &self.qvel, &mut self.com_ws)
            .map_err(RoboticsWorldError::ComFrame)?;

        let awake_slice = tree_awake.iter().any(|&a| !a).then_some(tree_awake.as_slice());
        let awake_trees = tree_awake.iter().filter(|&&a| a).count();

        // Pre-factor M_eff = M(q) + h D + h^2 K once per step in O(nv_awake) for exact
        // MuJoCo mass-scaled `diagApprox = J M_eff^{-1} J^T`, or skip factorization
        // under `ImpedanceDiagMode::InvWeight0Approx`.
        let use_invweight0_diag = self.config.use_mass_scaled_impedance
            && self.config.impedance_diag_mode == ImpedanceDiagMode::InvWeight0Approx
            && nv > 0;
        let has_mass_factor = if self.config.use_mass_scaled_impedance
            && self.config.impedance_diag_mode == ImpedanceDiagMode::ExactTreeFactor
            && nv > 0
        {
            crba_into_masked(
                &self.model,
                &self.qpos,
                awake_slice,
                &mut self.art_ws,
                &mut self.imp_mass,
            )
            .map_err(RoboticsWorldError::Articulated)?;
            let pattern = self.metric_ws.pattern();
            let row_adr = pattern.row_adr();
            let row_nnz = pattern.row_nnz();
            let vals = self.imp_mass.values_mut();
            let include_k = self.config.integrator.includes_stiffness_metric();
            for d in 0..nv {
                if dof_awake[d] {
                    let diag_idx = row_adr[d] + row_nnz[d] - 1;
                    let damp_d = (p_damp[d] + act_damp_eff[d]).max(0.0);
                    let stiff_d = if include_k {
                        (p_stiff[d] + act_stiff_eff[d]).max(0.0)
                    } else {
                        0.0
                    };
                    vals[diag_idx] += h * damp_d + (h * h) * stiff_d;
                }
            }
            for coupling in &cross_couplings {
                let a_c = coupling.armature.max(0.0);
                let d_c = coupling.damping.max(0.0);
                let k_c = if include_k {
                    coupling.stiffness.max(0.0)
                } else {
                    0.0
                };
                for (&dof, &j) in coupling.dof_indices.iter().zip(coupling.jacobian) {
                    if dof < nv && dof_awake[dof] {
                        let diag_idx = row_adr[dof] + row_nnz[dof] - 1;
                        vals[diag_idx] += (a_c + h * d_c + (h * h) * k_c) * (j * j);
                    }
                }
            }
            self.imp_factor
                .factor_into_masked(&self.imp_mass, &dof_awake)
                .map_err(RoboticsWorldError::Articulated)?;
            true
        } else {
            false
        };
        // Carve cache-line-aligned step scratch (`diag_buf`) from the world's `DualArena<f64>`
        // (automatically reclaimed on every return path by RAII `StackMark`).
        let need_arena = nv.saturating_mul(2).saturating_add(16);
        if scratch.step_arena.capacity_elems() < need_arena
            && let Some(grown) = DualArena::try_new(need_arena.max(4096))
        {
            scratch.step_arena = grown;
        }
        let mut diag_buf_fallback = Vec::new();
        let mut diag_mark = scratch.step_arena.mark_stack();
        let mut diag_buf: &mut [f64] = match diag_mark.alloc_stack(nv) {
            Some(s) => {
                s.fill(0.0_f64);
                s
            }
            None => {
                diag_buf_fallback.resize(nv, 0.0_f64);
                &mut diag_buf_fallback
            }
        };

        let default_solref = self.config.effective_default_solref();
        let default_solimp = self.config.effective_default_solimp();
        let total_contacts = detected_contacts.len() + extra_contacts.len();

        // Build unified contact input list pairing detected metadata + synthesized external metadata.
        let mut unified_contacts: Vec<(ExternalContact, DetectedContactMeta)> =
            Vec::with_capacity(total_contacts);
        for (&c, &m) in detected_contacts.iter().zip(detected_meta.iter()) {
            unified_contacts.push((c, m));
        }
        for &c in extra_contacts {
            let mu = c.friction_mu;
            unified_contacts.push((
                c,
                DetectedContactMeta {
                    geom_a: None,
                    geom_b: None,
                    params: ResolvedContactParams {
                        condim: c.condim,
                        friction: [mu, mu, 0.005 * mu, 1.0e-4 * mu, 1.0e-4 * mu],
                        solref: default_solref,
                        solref_friction: None,
                        solimp: default_solimp,
                        margin_m: 0.0,
                        gap_m: 0.0,
                        includemargin_m: 0.0,
                        detection_reach_m: 0.0,
                        adhesion_n: 0.0,
                        from_explicit_pair: false,
                    },
                    speculative_ccd: false,
                },
            ));
        }

        // Discover independent constrained dynamic-tree islands (contacts + grasps + equalities
        // + tendons + multi-tree actuator transmission couplings).
        let island_edges = &mut scratch.island_edges;
        island_edges.clear();
        island_edges.reserve(
            total_contacts
                + self.grasps.len()
                + self.equalities.constraints().len()
                + self.tendons.len()
                + self.actuator_tree_couplings.len(),
        );
        for (c, _) in &unified_contacts {
            let ta = c.link_a.and_then(|l| self.model.tree_id(l));
            let tb = c.link_b.and_then(|l| self.model.tree_id(l));
            island_edges.push((ta, tb));
        }
        for g in &self.grasps {
            island_edges.push((self.model.tree_id(g.link_a), self.model.tree_id(g.link_b)));
        }
        for (eq, &active) in self
            .equalities
            .constraints()
            .iter()
            .zip(self.equalities.eq_active().iter())
        {
            if !active {
                continue;
            }
            let ts = equality_trees(&self.model, eq);
            if ts.len() == 1 {
                island_edges.push((None, Some(ts[0])));
            } else if ts.len() >= 2 {
                for &t in &ts[1..] {
                    island_edges.push((Some(ts[0]), Some(t)));
                }
            }
        }
        for (ti, ws) in self.tendon_ws.iter().enumerate() {
            if !tendon_is_awake[ti] {
                continue;
            }
            let cols = ws.sparse_colind();
            if cols.is_empty() {
                continue;
            }
            let t0 = dof_tree[cols[0]];
            let mut coupled = false;
            for &d in &cols[1..] {
                let td = dof_tree[d];
                if td != t0 {
                    island_edges.push((Some(t0), Some(td)));
                    coupled = true;
                }
            }
            if !coupled {
                island_edges.push((None, Some(t0)));
            }
        }
        for &(ta, tb) in &self.actuator_tree_couplings {
            if ta < tree_awake.len()
                && tb < tree_awake.len()
                && (tree_awake[ta] || tree_awake[tb])
            {
                island_edges.push((Some(ta), Some(tb)));
            }
        }
        let islands = discover_contact_islands(self.model.tree_count(), island_edges)
            .map_err(|_| RoboticsWorldError::Invalid("failed to build contact islands"))?;

        let dif_ang = &mut scratch.dif_ang;
        dif_ang.clear();
        dif_ang.resize(nv, [0.0; 3]);
        let dif_lin = &mut scratch.dif_lin;
        dif_lin.clear();
        dif_lin.resize(nv, [0.0; 3]);

        let mut qn = vec![0.0; self.qpos.len()];
        let mut vn = vec![0.0; nv];

        // Pre-assemble contact Jacobians and MuJoCo impedances once for both lanes & readback.
        struct PreparedContactRow {
            contact: ExternalContact,
            meta: DetectedContactMeta,
            dim: ContactDim,
            jac: Vec<f64>,
            imp: ImpedanceResult,
            friction_damping_b: f64,
            aref: [f64; 6],
            surface_vel: [f64; 3],
        }
        let mut prepared_contacts: Vec<PreparedContactRow> = Vec::with_capacity(total_contacts);
        for &(c, meta) in &unified_contacts {
            if !c.friction_mu.is_finite() || c.friction_mu < 0.0 || !c.distance.is_finite() {
                return Err(RoboticsWorldError::Invalid(
                    "contact friction_mu must be finite >= 0 and distance must be finite",
                ));
            }
            let dim = if meta.params.friction[0] <= 0.0 {
                ContactDim::Normal1
            } else {
                meta.params.condim
            };
            let d_usize = dim as usize;
            let pt = Vec3::new(c.position[0], c.position[1], c.position[2]);
            com_jac_dif_pair_world_into(
                &self.com_ws,
                c.link_a,
                pt,
                c.link_b,
                pt,
                (d_usize >= 4).then_some(dif_ang.as_mut_slice()),
                Some(dif_lin.as_mut_slice()),
            )
            .map_err(RoboticsWorldError::ComFrame)?;
            let jac = build_contact_jacobian(nv, d_usize, &c, &dif_ang, &dif_lin);
            let mut vn_rel = 0.0;
            for col in 0..nv {
                vn_rel += jac[col] * self.qvel[col];
            }
            let eff_dist = if meta.speculative_ccd {
                (c.distance - meta.params.includemargin_m).max(0.0)
            } else {
                c.distance - meta.params.includemargin_m
            };
            let contact_diag = if has_mass_factor {
                RowDiagSource::Exact(&self.imp_factor, &dof_awake)
            } else if use_invweight0_diag {
                RowDiagSource::Scalar(self.invweight0.contact_diag_approx(c.link_a, c.link_b)[0])
            } else {
                RowDiagSource::None
            };
            let imp = eval_row_impedance(
                meta.params.solref,
                meta.params.solimp,
                eff_dist,
                vn_rel,
                h,
                &jac[..nv],
                contact_diag,
                &mut diag_buf,
                self.config.refsafe_enabled,
                self.config.normal_compliance,
            )?;
            // Project optional per-geom moving surface velocities (`geom_b - geom_a`)
            // onto `[tangent1, tangent2, normal_spin]`, matching MuJoCo `surfacevel[3]`.
            let svel_a = meta
                .geom_a
                .and_then(|gid| self.geoms.get(gid))
                .map_or(GeomSurfaceVelocity::ZERO, |g| g.surface_vel);
            let svel_b = meta
                .geom_b
                .and_then(|gid| self.geoms.get(gid))
                .map_or(GeomSurfaceVelocity::ZERO, |g| g.surface_vel);
            let surface_vel = if d_usize >= 3 && (!svel_a.is_zero() || !svel_b.is_zero()) {
                let geom_world_frame = |gid_opt: Option<usize>| -> Result<([f64; 3], [[f64; 3]; 3]), RoboticsWorldError> {
                    let Some(gid) = gid_opt else {
                        return Ok(([0.0; 3], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]));
                    };
                    let wse3 = self.geom_world_pose_with_links(gid, &prep.link_poses)?;
                    let t = wse3.translation();
                    let rm = wse3.rotation().matrix().m;
                    Ok((
                        [t.x, t.y, t.z],
                        [
                            [rm[0], rm[1], rm[2]],
                            [rm[3], rm[4], rm[5]],
                            [rm[6], rm[7], rm[8]],
                        ],
                    ))
                };
                let (pos_a, rot_a) = geom_world_frame(meta.geom_a)?;
                let (pos_b, rot_b) = geom_world_frame(meta.geom_b)?;
                relative_contact_surface_velocity(
                    svel_a,
                    pos_a,
                    rot_a,
                    svel_b,
                    pos_b,
                    rot_b,
                    c.position,
                    [c.normal, c.tangent1, c.tangent2],
                )
                .map_err(|_| RoboticsWorldError::Invalid("non-finite contact surface velocity"))?
            } else {
                [0.0; 3]
            };
            let friction_damping_b = match meta.params.solref_friction {
                Some(sr_f) => make_friction_damping_b(
                    sr_f,
                    meta.params.solimp,
                    h,
                    self.config.refsafe_enabled,
                )
                .map_err(|_| {
                    RoboticsWorldError::Invalid("failed to compute pair solreffriction damping")
                })?,
                None => imp.damping_b,
            };
            let mut aref = [0.0_f64; 6];
            aref[0] = imp.aref_normal;
            for r in 1..d_usize {
                let mut vt = 0.0;
                for col in 0..nv {
                    vt += jac[r * nv + col] * self.qvel[col];
                }
                let v_surf = if r <= 3 { surface_vel[r - 1] } else { 0.0 };
                aref[r] = -friction_damping_b * (vt + v_surf);
            }
            prepared_contacts.push(PreparedContactRow {
                contact: c,
                meta,
                dim,
                jac,
                imp,
                friction_damping_b,
                aref,
                surface_vel,
            });
        }

        // Pre-assemble shared unilateral limit rows (scalar limits + Ball cone limits + tendon limits).
        #[derive(Clone, Copy)]
        enum UnilateralOwner {
            Joint {
                link: usize,
                violation_pos: f64,
                vel: f64,
            },
            Tendon {
                index: usize,
                violation_pos: f64,
                vel: f64,
            },
            JointSpeed,
        }
        struct PreparedUnilateralRow {
            jac: Vec<f64>,
            imp: ImpedanceResult,
            aref: f64,
            compliance: f64,
            owner: UnilateralOwner,
        }
        let dof_diag_source = if has_mass_factor {
            RowDiagSource::Exact(&self.imp_factor, &dof_awake)
        } else if use_invweight0_diag {
            RowDiagSource::DofWeights(&self.invweight0.dof_invweight0)
        } else {
            RowDiagSource::None
        };
        let mut unilateral_rows: Vec<PreparedUnilateralRow> = Vec::new();
        let lim_margin = self.config.limit_engage_margin;
        if self.config.enable_limits {
            for (li, link) in self.model.links().iter().enumerate() {
                if self.model.tree_id(li).is_some_and(|tid| !tree_awake[tid]) {
                    continue;
                }
                let (lim_sr, lim_si) =
                    self.joint_limit_impedances[li].resolve(default_solref, default_solimp);
                if link.joint().is_scalar() {
                    let (Some(limits), Some(qa), Some(va)) = (
                        link.joint().limits(),
                        self.model.qpos_adr(li),
                        self.model.dof_index(li),
                    ) else {
                        continue;
                    };
                    let (joint_margin, fallback_comp) = match link.joint().dynamics().limit_policy()
                    {
                        JointLimitPolicy::UnilateralConstraint {
                            margin, compliance, ..
                        } => (
                            margin,
                            if compliance > 0.0 {
                                compliance
                            } else {
                                self.config.limit_compliance
                            },
                        ),
                        _ => (0.0, self.config.limit_compliance),
                    };
                    let engage_margin = if joint_margin > 0.0 {
                        joint_margin
                    } else {
                        lim_margin
                    };
                    let q = self.qpos[qa];
                    let v = self.qvel[va];
                    let d_lo = q - limits.lower();
                    if d_lo < engage_margin {
                        let signed_dist = if joint_margin > 0.0 {
                            d_lo - joint_margin
                        } else {
                            d_lo
                        };
                        let mut jrow = vec![0.0; nv];
                        jrow[va] = 1.0;
                        let imp = eval_row_impedance(
                            lim_sr,
                            lim_si,
                            signed_dist,
                            v,
                            h,
                            &jrow,
                            dof_diag_source,
                            &mut diag_buf,
                            self.config.refsafe_enabled,
                            fallback_comp,
                        )?;
                        unilateral_rows.push(PreparedUnilateralRow {
                            jac: jrow,
                            imp,
                            aref: imp.aref_normal,
                            compliance: imp.compliance_r,
                            owner: UnilateralOwner::Joint {
                                link: li,
                                violation_pos: d_lo - engage_margin,
                                vel: v,
                            },
                        });
                    }
                    let d_hi = limits.upper() - q;
                    if d_hi < engage_margin {
                        let signed_dist = if joint_margin > 0.0 {
                            d_hi - joint_margin
                        } else {
                            d_hi
                        };
                        let mut jrow = vec![0.0; nv];
                        jrow[va] = -1.0;
                        let vn_lim = -v;
                        let imp = eval_row_impedance(
                            lim_sr,
                            lim_si,
                            signed_dist,
                            vn_lim,
                            h,
                            &jrow,
                            dof_diag_source,
                            &mut diag_buf,
                            self.config.refsafe_enabled,
                            fallback_comp,
                        )?;
                        unilateral_rows.push(PreparedUnilateralRow {
                            jac: jrow,
                            imp,
                            aref: imp.aref_normal,
                            compliance: imp.compliance_r,
                            owner: UnilateralOwner::Joint {
                                link: li,
                                violation_pos: d_hi - engage_margin,
                                vel: vn_lim,
                            },
                        });
                    }
                } else if link.joint().kind() == JointKind::Ball
                    && let Some(max_angle) = link.joint().effective_ball_cone_limit()
                    && let (Some(qa), Some(va)) =
                        (self.model.qpos_adr(li), self.model.dof_index(li))
                {
                    let (joint_margin, ball_comp) = match link.joint().dynamics().limit_policy()
                    {
                        JointLimitPolicy::UnilateralConstraint {
                            margin, compliance, ..
                        } => (
                            margin,
                            if compliance > 0.0 {
                                compliance
                            } else {
                                self.config.limit_compliance
                            },
                        ),
                        _ => (0.0, self.config.limit_compliance),
                    };
                    let ball_margin = if joint_margin > 0.0 {
                        joint_margin
                    } else {
                        lim_margin
                    };
                    let rot = So3::try_from_quat(Quat {
                        w: self.qpos[qa],
                        x: self.qpos[qa + 1],
                        y: self.qpos[qa + 2],
                        z: self.qpos[qa + 3],
                    })
                    .map_err(|_| RoboticsWorldError::Invalid("invalid ball joint quaternion"))?;
                    let theta = rot.log().angular;
                    let angle =
                        det::sqrt(theta.x * theta.x + theta.y * theta.y + theta.z * theta.z);
                    let dist = max_angle - angle;
                    if dist < ball_margin {
                        let signed_dist = if joint_margin > 0.0 {
                            dist - joint_margin
                        } else {
                            dist
                        };
                        let omega = Vec3::new(self.qvel[va], self.qvel[va + 1], self.qvel[va + 2]);
                        let axis_and_jdot = if angle > 1.0e-12 {
                            let hat = theta.scale(1.0 / angle);
                            let w_par = hat.dot(omega);
                            let w_perp_sq = (omega.dot(omega) - w_par * w_par).max(0.0);
                            let jdot = if angle > 1.0e-4 && angle < core::f64::consts::PI - 1.0e-4 {
                                let half = 0.5 * angle;
                                let (s_h, c_h) = det::sin_cos(half);
                                -0.5 * (c_h / s_h) * w_perp_sq
                            } else {
                                0.0
                            };
                            Some((hat, jdot))
                        } else {
                            let w_norm = det::sqrt(omega.dot(omega));
                            if max_angle <= 1.0e-12 && w_norm > 1.0e-12 {
                                Some((omega.scale(1.0 / w_norm), 0.0))
                            } else {
                                None
                            }
                        };
                        if let Some((hat, jdot_qvel)) = axis_and_jdot {
                            let mut jrow = vec![0.0; nv];
                            jrow[va] = -hat.x;
                            jrow[va + 1] = -hat.y;
                            jrow[va + 2] = -hat.z;
                            let vn_ball = -(hat.x * omega.x + hat.y * omega.y + hat.z * omega.z);
                            let imp = eval_row_impedance(
                                lim_sr,
                                lim_si,
                                signed_dist,
                                vn_ball,
                                h,
                                &jrow,
                                dof_diag_source,
                                &mut diag_buf,
                                self.config.refsafe_enabled,
                                ball_comp,
                            )?;
                            unilateral_rows.push(PreparedUnilateralRow {
                                jac: jrow,
                                imp,
                                aref: imp.aref_normal - jdot_qvel,
                                compliance: imp.compliance_r,
                                owner: UnilateralOwner::Joint {
                                    link: li,
                                    violation_pos: dist - ball_margin,
                                    vel: vn_ball,
                                },
                            });
                        }
                    }
                }
            }
            // Unilateral tendon length limit rows.
            for (ti, tendon) in self.tendons.iter().enumerate() {
                if !tendon_is_awake[ti] {
                    continue;
                }
                let Some(tlim) = tendon.spec().limits else {
                    continue;
                };
                let ev = &tendon_evals[ti];
                let cols = self.tendon_ws[ti].sparse_colind();
                let vals = self.tendon_ws[ti].sparse_values();
                if cols.is_empty() {
                    continue;
                }
                let (t_sr, t_si) =
                    self.tendon_limit_impedances[ti].resolve(default_solref, default_solimp);
                let t_margin = self.tendon_limit_margins[ti];
                let engage_margin = if t_margin > 0.0 { t_margin } else { lim_margin };
                let d_lo = ev.length - tlim.range[0];
                if d_lo < engage_margin {
                    let signed_dist = if t_margin > 0.0 {
                        d_lo - t_margin
                    } else {
                        d_lo
                    };
                    let mut jrow = vec![0.0; nv];
                    for (&c, &v) in cols.iter().zip(vals.iter()) {
                        jrow[c] = v;
                    }
                    let imp = eval_row_impedance(
                        t_sr,
                        t_si,
                        signed_dist,
                        ev.velocity,
                        h,
                        &jrow,
                        dof_diag_source,
                        &mut diag_buf,
                        self.config.refsafe_enabled,
                        self.config.limit_compliance,
                    )?;
                    unilateral_rows.push(PreparedUnilateralRow {
                        jac: jrow,
                        imp,
                        aref: imp.aref_normal - ev.jdot_qvel,
                        compliance: imp.compliance_r,
                        owner: UnilateralOwner::Tendon {
                            index: ti,
                            violation_pos: d_lo - engage_margin,
                            vel: ev.velocity,
                        },
                    });
                }
                let d_hi = tlim.range[1] - ev.length;
                if d_hi < engage_margin {
                    let signed_dist = if t_margin > 0.0 {
                        d_hi - t_margin
                    } else {
                        d_hi
                    };
                    let mut jrow = vec![0.0; nv];
                    for (&c, &v) in cols.iter().zip(vals.iter()) {
                        jrow[c] = -v;
                    }
                    let imp = eval_row_impedance(
                        t_sr,
                        t_si,
                        signed_dist,
                        -ev.velocity,
                        h,
                        &jrow,
                        dof_diag_source,
                        &mut diag_buf,
                        self.config.refsafe_enabled,
                        self.config.limit_compliance,
                    )?;
                    unilateral_rows.push(PreparedUnilateralRow {
                        jac: jrow,
                        imp,
                        aref: imp.aref_normal + ev.jdot_qvel,
                        compliance: imp.compliance_r,
                        owner: UnilateralOwner::Tendon {
                            index: ti,
                            violation_pos: d_hi - engage_margin,
                            vel: -ev.velocity,
                        },
                    });
                }
            }
        }

        // Runtime unilateral scalar joint speed-bound rows (`|qvel_next| <= vmax`,
        // enforced in the coupled constraint solver via `-vmax <= v + h * qacc <= +vmax`).
        if h > 0.0 && self.joint_speed_limits.iter().any(Option::is_some) {
            let speed_imp_spec =
                SolverImp::from_mj_array([0.999, 0.999, 1.0e-3, 0.5, 2.0]).unwrap_or(default_solimp);
            let inv_h = 1.0 / h;
            for (li, vmax_opt) in self.joint_speed_limits.iter().enumerate() {
                let Some(vmax) = *vmax_opt else {
                    continue;
                };
                if self.model.tree_id(li).is_some_and(|tid| !tree_awake[tid]) {
                    continue;
                }
                let Some(va) = self.model.dof_index(li) else {
                    continue;
                };
                let v = self.qvel[va];
                // Upper speed bound: `v + h * qacc <= vmax` <=> `-qacc >= (v - vmax) / h`.
                let mut j_hi = vec![0.0; nv];
                j_hi[va] = -1.0;
                let imp_hi = eval_row_impedance(
                    default_solref,
                    speed_imp_spec,
                    0.0,
                    0.0,
                    h,
                    &j_hi,
                    dof_diag_source,
                    &mut diag_buf,
                    self.config.refsafe_enabled,
                    self.config.limit_compliance,
                )?;
                unilateral_rows.push(PreparedUnilateralRow {
                    jac: j_hi,
                    imp: imp_hi,
                    aref: (v - vmax) * inv_h,
                    compliance: imp_hi.compliance_r,
                    owner: UnilateralOwner::JointSpeed,
                });
                // Lower speed bound: `v + h * qacc >= -vmax` <=> `+qacc >= -(v + vmax) / h`.
                let mut j_lo = vec![0.0; nv];
                j_lo[va] = 1.0;
                let imp_lo = eval_row_impedance(
                    default_solref,
                    speed_imp_spec,
                    0.0,
                    0.0,
                    h,
                    &j_lo,
                    dof_diag_source,
                    &mut diag_buf,
                    self.config.refsafe_enabled,
                    self.config.limit_compliance,
                )?;
                unilateral_rows.push(PreparedUnilateralRow {
                    jac: j_lo,
                    imp: imp_lo,
                    aref: -(v + vmax) * inv_h,
                    compliance: imp_lo.compliance_r,
                    owner: UnilateralOwner::JointSpeed,
                });
            }
        }

        // Pre-assemble dry joint + tendon `frictionloss` rows for awake trees.
        struct PreparedFrictionLossRow {
            jac: Vec<f64>,
            imp: ImpedanceResult,
            aref: f64,
            limit: f64,
        }
        let mut fl_rows: Vec<PreparedFrictionLossRow> = Vec::new();
        if self.config.enable_joint_frictionloss {
            for (li, link) in self.model.links().iter().enumerate() {
                if self.model.tree_id(li).is_some_and(|tid| !tree_awake[tid]) {
                    continue;
                }
                let floss = link.joint().dynamics().frictionloss();
                if floss > 0.0
                    && let Some(va) = self.model.dof_index(li)
                {
                    let (fl_sr, fl_si) =
                        self.joint_friction_impedances[li].resolve(default_solref, default_solimp);
                    for col in 0..link.joint().dof_count() {
                        let d = va + col;
                        let mut jrow = vec![0.0; nv];
                        jrow[d] = 1.0;
                        let imp = eval_row_impedance(
                            fl_sr,
                            fl_si,
                            0.0,
                            self.qvel[d],
                            h,
                            &jrow,
                            dof_diag_source,
                            &mut diag_buf,
                            self.config.refsafe_enabled,
                            self.config.normal_compliance,
                        )?;
                        fl_rows.push(PreparedFrictionLossRow {
                            jac: jrow,
                            imp,
                            aref: imp.aref_tangent(self.qvel[d]),
                            limit: floss,
                        });
                    }
                }
            }
            for (ti, tendon) in self.tendons.iter().enumerate() {
                if !tendon_is_awake[ti] || tendon.spec().frictionloss <= 0.0 {
                    continue;
                }
                let cols = self.tendon_ws[ti].sparse_colind();
                let vals = self.tendon_ws[ti].sparse_values();
                if cols.is_empty() {
                    continue;
                }
                let (tfl_sr, tfl_si) =
                    self.tendon_friction_impedances[ti].resolve(default_solref, default_solimp);
                let ev = &tendon_evals[ti];
                let mut jrow = vec![0.0; nv];
                for (&c, &v) in cols.iter().zip(vals.iter()) {
                    jrow[c] = v;
                }
                let imp = eval_row_impedance(
                    tfl_sr,
                    tfl_si,
                    0.0,
                    ev.velocity,
                    h,
                    &jrow,
                    dof_diag_source,
                    &mut diag_buf,
                    self.config.refsafe_enabled,
                    self.config.normal_compliance,
                )?;
                fl_rows.push(PreparedFrictionLossRow {
                    jac: jrow,
                    imp,
                    aref: imp.aref_tangent(ev.velocity) - ev.jdot_qvel,
                    limit: tendon.spec().frictionloss,
                });
            }
        }

        // Pre-assemble MuJoCo `EqualitySet` bilateral rows (`Connect`, `Weld`, `Distance`,
        // `JointPoly`, `BodyPointNoSlip`, `PfaffianRow`) for active awake constraints.
        struct PreparedEqualityRow {
            active_row: usize,
            jac: Vec<f64>,
            imp: ImpedanceResult,
            aref: f64,
            compliance: f64,
        }
        let mut prepared_eq_rows: Vec<PreparedEqualityRow> = Vec::new();
        let active_eq_rows = self.equalities.active_row_count();
        if self.config.enable_equalities && active_eq_rows > 0 {
            evaluate_equalities_with_workspace_into(
                &self.model,
                base,
                &self.qpos,
                &self.qvel,
                &self.equalities,
                &mut self.equality_ws,
                &mut self.eq_eval,
            )
            .map_err(RoboticsWorldError::Articulated)?;
            // Compute rotationally-invariant Euclidean residual norm `||cpos||` per
            // constraint (`Connect`: 3-norm, `Weld`: 6-norm, scalar: `|cpos|`), matching
            // MuJoCo `mj_makeImpedance` (`engine_core_constraint.c:2999-3005`).
            let mut eq_norm_sq = vec![0.0_f64; self.equalities.constraints().len()];
            for row_idx in 0..self.eq_eval.active_rows {
                let c_idx = self.eq_eval.row_constraint_index[row_idx];
                let cp = self.eq_eval.cpos[row_idx];
                eq_norm_sq[c_idx] += cp * cp;
            }
            for row_idx in 0..self.eq_eval.active_rows {
                let c_idx = self.eq_eval.row_constraint_index[row_idx];
                let jrow = self.eq_eval.jacobian_row(row_idx).to_vec();
                let row_awake = jrow.iter().enumerate().any(|(d, &v)| v != 0.0 && dof_awake[d]);
                if !row_awake {
                    continue;
                }
                let cpos = self.eq_eval.cpos[row_idx];
                let cvel = self.eq_eval.cvel[row_idx];
                let jdot_qvel = self.eq_eval.jdot_qvel[row_idx];
                let explicit_r = self.equality_compliances[c_idx];
                let fallback_r = explicit_r.unwrap_or(self.config.grasp_compliance);
                let (eq_sr, eq_si) =
                    self.equality_impedances[c_idx].resolve(default_solref, default_solimp);
                let c_norm = det::sqrt(eq_norm_sq[c_idx]);
                let imp = eval_row_impedance(
                    eq_sr,
                    eq_si,
                    -c_norm,
                    cvel,
                    h,
                    &jrow,
                    if explicit_r.is_none() {
                        dof_diag_source
                    } else {
                        RowDiagSource::None
                    },
                    &mut diag_buf,
                    self.config.refsafe_enabled,
                    fallback_r,
                )?;
                let aref = -jdot_qvel - imp.damping_b * cvel - imp.stiffness_k * imp.impedance_d * cpos;
                prepared_eq_rows.push(PreparedEqualityRow {
                    active_row: row_idx,
                    jac: jrow,
                    imp,
                    aref,
                    compliance: explicit_r.unwrap_or(imp.compliance_r),
                });
            }
        }

        let mut eq_multipliers = vec![0.0_f64; active_eq_rows];
        let mut joint_limit_pos = vec![0.0_f64; nlink];
        let mut joint_limit_vel = vec![0.0_f64; nlink];
        let mut joint_limit_frc = vec![0.0_f64; nlink];
        let mut tendon_limit_pos = vec![0.0_f64; self.tendons.len()];
        let mut tendon_limit_vel = vec![0.0_f64; self.tendons.len()];
        let mut tendon_limit_frc = vec![0.0_f64; self.tendons.len()];

        // Retry-pure persistent contact manifold cache query (minimal-rotation parallel
        // transport of tangential friction impulses + persistence lineage lookup).
        let (witness_queries, witness_t2_signs, manifold_query_receipt, manifold_force_seeds) =
            if self.config.enable_manifold_warmstart
                && matches!(mode, SolveOrInvert::Forward)
                && !prepared_contacts.is_empty()
            {
                let mut queries = Vec::with_capacity(prepared_contacts.len());
                let mut t2_signs = Vec::with_capacity(prepared_contacts.len());
                let mut tag_slots: BTreeMap<(u64, u64, u64), u16> = BTreeMap::new();
                for pc in &prepared_contacts {
                    let c = &pc.contact;
                    let geom_a_id = pc.meta.geom_a.map_or_else(
                        || (1u64 << 63) | c.link_a.map_or(u64::MAX >> 1, |l| l as u64),
                        |g| g as u64,
                    );
                    let geom_b_id = pc.meta.geom_b.map_or_else(
                        || (1u64 << 63) | c.link_b.map_or(u64::MAX >> 1, |l| l as u64),
                        |g| g as u64,
                    );
                    let pt = Vec3::new(c.position[0], c.position[1], c.position[2]);
                    let local_a = c
                        .link_a
                        .and_then(|la| prep.link_poses.get(la))
                        .and_then(|pose| pose.inverse().ok())
                        .and_then(|inv| inv.transform_point(pt).ok())
                        .map_or(c.position, |p| [p.x, p.y, p.z]);
                    let local_b = c
                        .link_b
                        .and_then(|lb| prep.link_poses.get(lb))
                        .and_then(|pose| pose.inverse().ok())
                        .and_then(|inv| inv.transform_point(pt).ok())
                        .map_or(c.position, |p| [p.x, p.y, p.z]);
                    let base48 = manifold_feature_hash(c.link_a, c.link_b, local_a, local_b, c.position);
                    let slot = tag_slots.entry((geom_a_id, geom_b_id, base48)).or_insert(0);
                    let feature_tag = (base48 << 16) | u64::from(*slot);
                    *slot = slot.saturating_add(1);
                    let frame_world = ContactFrame::from_normal_and_tangent_hint(c.normal, c.tangent1)
                        .or_else(|_| ContactFrame::from_normal_canonical(c.normal))
                        .unwrap_or(ContactFrame {
                            normal: [0.0, 0.0, 1.0],
                            tangent1: [1.0, 0.0, 0.0],
                            tangent2: [0.0, 1.0, 0.0],
                        });
                    let t2_dot = frame_world.tangent2[0] * c.tangent2[0]
                        + frame_world.tangent2[1] * c.tangent2[1]
                        + frame_world.tangent2[2] * c.tangent2[2];
                    let t2_sign = if t2_dot < 0.0 { -1.0 } else { 1.0 };
                    let friction = if pc.dim == ContactDim::Normal1 || pc.meta.params.friction[0] <= 0.0 {
                        FrictionBound::Circular { mu: 0.0 }
                    } else if (pc.meta.params.friction[0] - pc.meta.params.friction[1]).abs() == 0.0 {
                        FrictionBound::Circular {
                            mu: pc.meta.params.friction[0],
                        }
                    } else {
                        FrictionBound::Elliptic {
                            mu: [pc.meta.params.friction[0], pc.meta.params.friction[1]],
                        }
                    };
                    let eff_dist = if pc.meta.speculative_ccd {
                        (c.distance - pc.meta.params.includemargin_m).max(0.0)
                    } else {
                        c.distance - pc.meta.params.includemargin_m
                    };
                    queries.push(WitnessQuery {
                        key: ManifoldKey::new(geom_a_id, geom_b_id, feature_tag),
                        gap: eff_dist,
                        activation_tolerance: eff_dist.max(0.0),
                        local_point_a: local_a,
                        local_point_b: local_b,
                        frame_world,
                        friction,
                    });
                    t2_signs.push(t2_sign);
                }
                let q_rec = self
                    .manifold_cache
                    .query_seeds(&queries)
                    .unwrap_or_default();
                let mut f_seeds = Vec::with_capacity(queries.len());
                for (ci, pc) in prepared_contacts.iter().enumerate() {
                    let matched = matches!(
                        q_rec.match_kinds.get(ci).copied(),
                        Some(
                            ManifoldMatchKind::ExactStationary
                                | ManifoldMatchKind::ExactMigrated
                                | ManifoldMatchKind::ProximityMigrated
                        )
                    );
                    let seed_opt = if matched
                        && let Some(&imp) = q_rec.seeds.get(ci)
                        && imp[0] > 0.0
                    {
                        let f_n_phys = (imp[0] / h) - pc.meta.params.adhesion_n;
                        let f_t1 = imp[1] / h;
                        let f_t2 = (imp[2] / h) * t2_signs[ci];
                        if f_n_phys.is_finite() && f_t1.is_finite() && f_t2.is_finite() {
                            Some([f_n_phys, f_t1, f_t2])
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    f_seeds.push(seed_opt);
                }
                (queries, t2_signs, q_rec, f_seeds)
            } else {
                (
                    Vec::new(),
                    Vec::new(),
                    ManifoldQueryReceipt::default(),
                    Vec::new(),
                )
            };

        let (metric_receipt, primal_solution, pgs_receipt, island_step_receipt, mut contact_outcomes) =
            match self.config.solver_lane {
                RoboticsSolverLane::PrimalCoupledCones { encoding, .. }
                | RoboticsSolverLane::DualCoupledCones { encoding, .. } => {
                let mut primal_contacts =
                    Vec::with_capacity(prepared_contacts.len() + unilateral_rows.len());
                for pc in &prepared_contacts {
                    let mut fric = pc.meta.params.friction;
                    if pc.dim != ContactDim::Normal1 {
                        for f in fric.iter_mut().take(pc.dim.friction_dim()) {
                            *f = (*f).max(1.0e-9);
                        }
                    }
                    primal_contacts.push(PrimalContact {
                        dim: pc.dim,
                        encoding,
                        friction: fric,
                        normal_compliance: pc.imp.compliance_r,
                        impratio: self.config.impratio,
                        jacobian: pc.jac.clone(),
                        aref: pc.aref,
                        adhesion: pc.meta.params.adhesion_n,
                    });
                }

                let friction_loss_rows: Vec<FrictionLossRow> = fl_rows
                    .iter()
                    .map(|fl| FrictionLossRow {
                        jacobian: fl.jac.clone(),
                        aref: fl.aref,
                        compliance: fl.imp.compliance_r,
                        limit: fl.limit,
                    })
                    .collect();

                // Bilateral 6-DoF grasp welds + registered EqualitySet rows.
                let mut eq_rows = Vec::with_capacity(self.grasps.len() * 6 + prepared_eq_rows.len());
                for g in &self.grasps {
                    let pa_w = prep.link_poses[g.link_a]
                        .transform_point(g.local_point_a)
                        .map_err(|_| RoboticsWorldError::Invalid("non-finite grasp point"))?;
                    let pb_w = prep.link_poses[g.link_b]
                        .transform_point(g.local_point_b)
                        .map_err(|_| RoboticsWorldError::Invalid("non-finite grasp point"))?;
                    com_jac_dif_pair_world_into(
                        &self.com_ws,
                        Some(g.link_a),
                        pa_w,
                        Some(g.link_b),
                        pb_w,
                        Some(dif_ang.as_mut_slice()),
                        Some(dif_lin.as_mut_slice()),
                    )
                    .map_err(RoboticsWorldError::ComFrame)?;
                    let perr = [pb_w.x - pa_w.x, pb_w.y - pa_w.y, pb_w.z - pa_w.z];
                    for axis in 0..3 {
                        let mut jrow = vec![0.0; nv];
                        let mut vel = 0.0;
                        for col in 0..nv {
                            let v = dif_lin[col][axis];
                            jrow[col] = v;
                            vel += v * self.qvel[col];
                        }
                        let imp = eval_row_impedance(
                            default_solref,
                            default_solimp,
                            -perr[axis].abs(),
                            vel,
                            h,
                            &jrow,
                            RowDiagSource::None,
                            &mut diag_buf,
                            self.config.refsafe_enabled,
                            g.compliance,
                        )?;
                        eq_rows.push(EqualityRow {
                            jacobian: jrow,
                            aref: -imp.damping_b * vel - imp.stiffness_k * imp.impedance_d * perr[axis],
                            compliance: g.compliance,
                        });
                    }
                    let target_rb = prep.link_poses[g.link_a]
                        .rotation()
                        .compose(g.rel_rot_a_from_b)
                        .map_err(|_| {
                            RoboticsWorldError::Invalid("non-finite grasp target rotation")
                        })?;
                    let rot_err_local = target_rb
                        .inverse()
                        .compose(prep.link_poses[g.link_b].rotation())
                        .map_err(|_| {
                            RoboticsWorldError::Invalid("non-finite grasp rotation error")
                        })?
                        .log()
                        .angular;
                    let rot_err_w = target_rb
                        .rotate(rot_err_local)
                        .map_err(|_| RoboticsWorldError::Invalid("non-finite grasp rotation"))?;
                    let rerr = [rot_err_w.x, rot_err_w.y, rot_err_w.z];
                    for axis in 0..3 {
                        let mut jrow = vec![0.0; nv];
                        let mut vel = 0.0;
                        for col in 0..nv {
                            let v = dif_ang[col][axis];
                            jrow[col] = v;
                            vel += v * self.qvel[col];
                        }
                        let imp = eval_row_impedance(
                            default_solref,
                            default_solimp,
                            -rerr[axis].abs(),
                            vel,
                            h,
                            &jrow,
                            RowDiagSource::None,
                            &mut diag_buf,
                            self.config.refsafe_enabled,
                            g.compliance,
                        )?;
                        eq_rows.push(EqualityRow {
                            jacobian: jrow,
                            aref: -imp.damping_b * vel - imp.stiffness_k * imp.impedance_d * rerr[axis],
                            compliance: g.compliance,
                        });
                    }
                }
                let grasp_eq_offset = eq_rows.len();
                for eq in &prepared_eq_rows {
                    eq_rows.push(EqualityRow {
                        jacobian: eq.jac.clone(),
                        aref: eq.aref,
                        compliance: eq.compliance,
                    });
                }

                // Append unilateral joint, ball-cone, and tendon limit rows.
                for ul in &unilateral_rows {
                    primal_contacts.push(PrimalContact {
                        dim: ContactDim::Normal1,
                        encoding,
                        friction: [0.0; 5],
                        normal_compliance: ul.compliance,
                        impratio: 1.0,
                        jacobian: ul.jac.clone(),
                        aref: [ul.aref, 0.0, 0.0, 0.0, 0.0, 0.0],
                        adhesion: 0.0,
                    });
                }

                let is_unsym_implicit = self.config.integrator.uses_unsymmetric_lu();
                let metric_integrator = if is_unsym_implicit {
                    ArticulatedIntegrator::ImplicitFast
                } else {
                    self.config.integrator
                };
                let inputs = DiscreteMetricInputs {
                    timestep: h,
                    integrator: metric_integrator,
                    qfrc_applied: &prep.command.qfrc_applied,
                    qfrc_bias: &qfrc_bias,
                    qfrc_passive_other: &qfrc_passive_other,
                    qfrc_act_other: &qfrc_act_other_eff,
                    passive_stiffness: &p_stiff,
                    passive_displacement: &p_disp,
                    passive_damping: &p_damp,
                    act_stiffness: act_stiff_eff,
                    act_displacement: act_disp_eff,
                    act_damping: act_damp_eff,
                    cross_couplings: &cross_couplings,
                    constraints: &[],
                    tree_awake: awake_slice,
                    refsafe_enabled: self.config.refsafe_enabled,
                    constraint_tolerance: self.config.constraint_tolerance,
                };
                if let SolveOrInvert::Inverse(qacc_discrete) = mode {
                    let mut inv_ws = InverseDiscreteWorkspace::for_model(&self.model, 0);
                    let mut qfrc_inverse = vec![0.0_f64; nv];
                    let inv_rec = inverse_discrete_primal_step_into(
                        &self.model,
                        &self.qpos,
                        &self.qvel,
                        qacc_discrete,
                        &inputs,
                        &eq_rows,
                        &friction_loss_rows,
                        &primal_contacts,
                        &mut self.art_ws,
                        &mut self.metric_ws,
                        &mut inv_ws,
                        &mut qfrc_inverse,
                    )
                    .map_err(RoboticsWorldError::DiscreteMetric)?;
                    let qfrc_con = inv_ws.qfrc_constraint().to_vec();
                    if is_unsym_implicit && nv > 0 {
                        // Exact algebraic inverse under `ArticulatedIntegrator::ImplicitFull`:
                        //   (M - h * qDeriv) qacc = qfrc_applied + qfrc_passive + qfrc_act - qfrc_bias + qfrc_constraint
                        // => qfrc_inverse = (M - h * qDeriv) qacc + qfrc_bias - qfrc_passive - qfrc_act - qfrc_constraint
                        let mut extra_damp = vec![0.0_f64; nv];
                        let mut passive_rows: Vec<SparseVelDerivRow<'_>> =
                            Vec::with_capacity(cross_couplings.len());
                        for d in 0..nv {
                            extra_damp[d] = act_damp_eff[d] + fluid_diag_damp[d];
                        }
                        let mut qfrc_passive_total = vec![0.0_f64; nv];
                        for d in 0..nv {
                            qfrc_passive_total[d] = qfrc_passive_other[d]
                                - p_stiff[d] * p_disp[d]
                                - p_damp[d] * self.qvel[d];
                        }
                        let unsym_ws = self.unsym_ws.get_or_insert_with(|| {
                            UnsymImplicitWorkspace::from_pattern(
                                &self.model,
                                self.metric_ws.pattern(),
                            )
                        });
                        let unsym_pat = Arc::clone(unsym_ws.system_matrix().pattern());
                        for c in &cross_couplings {
                            let mut ldot = 0.0_f64;
                            for (&d, &j) in c.dof_indices.iter().zip(c.jacobian) {
                                if d < nv {
                                    ldot += j * self.qvel[d];
                                }
                            }
                            let f_t = -c.stiffness * c.displacement - c.damping * ldot;
                            for (&d, &j) in c.dof_indices.iter().zip(c.jacobian) {
                                if d < nv {
                                    qfrc_passive_total[d] += j * f_t;
                                }
                            }
                            if c.damping > 0.0 {
                                let in_tree_sparsity = c.dof_indices.iter().all(|&r| {
                                    r < nv
                                        && c.dof_indices.iter().all(|&col| {
                                            col < nv && unsym_pat.find_slot(r, col).is_some()
                                        })
                                });
                                if in_tree_sparsity {
                                    passive_rows.push(SparseVelDerivRow {
                                        dof_indices: c.dof_indices,
                                        jacobian: c.jacobian,
                                        df_dvel: -c.damping,
                                    });
                                } else {
                                    for (&d, &j) in c.dof_indices.iter().zip(c.jacobian) {
                                        if d < nv {
                                            extra_damp[d] += c.damping * j * j;
                                        }
                                    }
                                }
                            }
                        }
                        let mut lhs = vec![0.0_f64; nv];
                        unsymmetric_implicit_mul_vec_into(
                            &self.model,
                            base,
                            &self.qpos,
                            &self.qvel,
                            h,
                            qacc_discrete,
                            &extra_damp,
                            self.config.enable_passive_dampers,
                            &passive_rows,
                            &cross_couplings,
                            awake_slice,
                            &mut self.art_ws,
                            unsym_ws,
                            &mut lhs,
                        )
                        .map_err(RoboticsWorldError::DiscreteMetric)?;
                        for d in 0..nv {
                            let q_act = qfrc_act_other_eff[d]
                                - act_stiff_eff[d] * act_disp_eff[d]
                                - act_damp_eff[d] * self.qvel[d];
                            qfrc_inverse[d] = if dof_awake[d] {
                                lhs[d] + qfrc_bias[d] - qfrc_passive_total[d] - q_act - qfrc_con[d]
                            } else {
                                0.0
                            };
                        }
                    }
                    return Ok(SolveOrInvertOut::Inverse(WorldInverseResult {
                        qfrc_inverse,
                        qfrc_constraint: qfrc_con,
                        active_constraints: inv_rec.active_constraints,
                        gyro_patches_applied: inv_rec.gyro_patches_applied,
                    }));
                }
                let warmstart = (self.config.enable_primal_warmstart
                    && self.has_committed_step)
                    .then_some(self.qacc_last.as_slice());
                let (island_solver, manifold_seeds) = match self.config.solver_lane {
                    RoboticsSolverLane::PrimalCoupledCones { solver, .. } => {
                        (CoupledConeIslandSolver::Primal(solver), None)
                    }
                    RoboticsSolverLane::DualCoupledCones { solver, .. } => {
                        let seeds = (self.config.enable_manifold_warmstart
                            && !manifold_force_seeds.is_empty())
                        .then_some(manifold_force_seeds.as_slice());
                        (CoupledConeIslandSolver::DualPgs(solver), seeds)
                    }
                    RoboticsSolverLane::DualScalarBox => {
                        unreachable!("DualScalarBox handled by separate match arm")
                    }
                };
                let island_cfg = ParallelIslandConfig::with_threads(
                    self.config.island_solver_threads.max(1),
                );
                let gate = CancelGate::new_clock_free();
                let (rec, mut sol, pgs_rec, island_rec) = self.island_arena_pool.scope(|arena| {
                    let cx = Cx::new(
                        &gate,
                        arena,
                        StreamKey {
                            seed: 0,
                            kernel_id: 0x4953_4c41_4e44,
                            tile: 0,
                            iteration: 0,
                        },
                        Budget::unlimited(),
                        ExecMode::Deterministic,
                    );
                    step_discrete_metric_coupled_islands_into(
                        &self.model,
                        &self.qpos,
                        &self.qvel,
                        &inputs,
                        &eq_rows,
                        &friction_loss_rows,
                        &primal_contacts,
                        island_solver,
                        warmstart,
                        manifold_seeds,
                        self.config.enable_island_decomposition,
                        island_cfg,
                        self.config.enable_skip_qacc_smooth,
                        &cx,
                        &mut self.art_ws,
                        &mut self.metric_ws,
                        &mut qn,
                        &mut vn,
                    )
                })
                .map_err(RoboticsWorldError::DiscreteMetric)?;

                // MuJoCo `mjINT_IMPLICIT` (`ArticulatedIntegrator::ImplicitFull`):
                // solve exact unsymmetric tree-sparse LU `(M - h * qDeriv) qacc = qfrc_total`
                // capturing full asymmetric Coriolis, centrifugal, and gyroscopic velocity
                // couplings, then advance `(vn, qn)` before building contact outcomes.
                if is_unsym_implicit && nv > 0 {
                    let mut extra_damp = vec![0.0_f64; nv];
                    let mut qfrc_total = vec![0.0_f64; nv];
                    let mut passive_rows: Vec<SparseVelDerivRow<'_>> =
                        Vec::with_capacity(cross_couplings.len());
                    for d in 0..nv {
                        extra_damp[d] = act_damp_eff[d] + fluid_diag_damp[d];
                        let q_pass = qfrc_passive_other[d]
                            - p_stiff[d] * p_disp[d]
                            - p_damp[d] * self.qvel[d];
                        let q_act = qfrc_act_other_eff[d]
                            - act_stiff_eff[d] * act_disp_eff[d]
                            - act_damp_eff[d] * self.qvel[d];
                        let q_con = sol.qfrc_constraint.get(d).copied().unwrap_or(0.0);
                        qfrc_total[d] =
                            prep.command.qfrc_applied[d] + q_pass + q_act - qfrc_bias[d] + q_con;
                    }
                    let unsym_ws = self.unsym_ws.get_or_insert_with(|| {
                        UnsymImplicitWorkspace::from_pattern(
                            &self.model,
                            self.metric_ws.pattern(),
                        )
                    });
                    let unsym_pat = Arc::clone(unsym_ws.system_matrix().pattern());
                    for c in &cross_couplings {
                        let mut ldot = 0.0_f64;
                        for (&d, &j) in c.dof_indices.iter().zip(c.jacobian) {
                            if d < nv {
                                ldot += j * self.qvel[d];
                            }
                        }
                        let f_t = -c.stiffness * c.displacement - c.damping * ldot;
                        for (&d, &j) in c.dof_indices.iter().zip(c.jacobian) {
                            if d < nv {
                                qfrc_total[d] += j * f_t;
                            }
                        }
                        if c.damping > 0.0 {
                            let in_tree_sparsity = c.dof_indices.iter().all(|&r| {
                                r < nv
                                    && c.dof_indices.iter().all(|&col| {
                                        col < nv && unsym_pat.find_slot(r, col).is_some()
                                    })
                            });
                            if in_tree_sparsity {
                                passive_rows.push(SparseVelDerivRow {
                                    dof_indices: c.dof_indices,
                                    jacobian: c.jacobian,
                                    df_dvel: -c.damping,
                                });
                            } else {
                                for (&d, &j) in c.dof_indices.iter().zip(c.jacobian) {
                                    if d < nv {
                                        extra_damp[d] += c.damping * j * j;
                                    }
                                }
                            }
                        }
                    }
                    let mut qacc_unsym = vec![0.0_f64; nv];
                    solve_unsymmetric_implicit_acc_into(
                        &self.model,
                        base,
                        &self.qpos,
                        &self.qvel,
                        h,
                        &qfrc_total,
                        &extra_damp,
                        self.config.enable_passive_dampers,
                        &passive_rows,
                        &cross_couplings,
                        awake_slice,
                        &mut self.art_ws,
                        unsym_ws,
                        &mut qacc_unsym,
                    )
                    .map_err(RoboticsWorldError::DiscreteMetric)?;
                    for d in 0..nv {
                        vn[d] = if dof_awake[d] {
                            self.qvel[d] + h * qacc_unsym[d]
                        } else {
                            0.0
                        };
                    }
                    integrate_pos_into(&self.model, &self.qpos, &vn, h, &mut qn)
                        .map_err(RoboticsWorldError::Articulated)?;
                    sol.qacc = qacc_unsym;
                }

                let mut outcomes = Vec::with_capacity(prepared_contacts.len());
                for (ci, pc) in prepared_contacts.iter().enumerate() {
                    let cf = sol.contact_forces.get(ci).copied().unwrap_or([0.0; 6]);
                    let adh = pc.meta.params.adhesion_n;
                    let normal_force_n = if adh > 0.0 { cf[0] } else { cf[0].max(0.0) };
                    let cone_ref_fn = (cf[0] + adh).max(0.0);
                    let friction_force = [cf[1], cf[2], cf[3], cf[4], cf[5]];
                    outcomes.push(build_contact_outcome(
                        &pc.contact,
                        &pc.meta,
                        pc.dim,
                        &pc.jac,
                        nv,
                        &vn,
                        normal_force_n,
                        friction_force,
                        cone_ref_fn,
                        false,
                        pc.surface_vel,
                    ));
                }
                for (k, eq) in prepared_eq_rows.iter().enumerate() {
                    if let Some(&lam) = sol.efc_force.get(grasp_eq_offset + k)
                        && eq.active_row < eq_multipliers.len()
                    {
                        eq_multipliers[eq.active_row] = lam;
                    }
                }
                for (ui, ul) in unilateral_rows.iter().enumerate() {
                    let f_lim = sol
                        .contact_forces
                        .get(prepared_contacts.len() + ui)
                        .map_or(0.0, |cf| cf[0].max(0.0));
                    match ul.owner {
                        UnilateralOwner::Joint {
                            link,
                            violation_pos,
                            vel,
                        } => {
                            if f_lim >= joint_limit_frc[link] {
                                joint_limit_pos[link] = violation_pos;
                                joint_limit_vel[link] = vel;
                            }
                            joint_limit_frc[link] += f_lim;
                        }
                        UnilateralOwner::Tendon {
                            index,
                            violation_pos,
                            vel,
                        } => {
                            if f_lim >= tendon_limit_frc[index] {
                                tendon_limit_pos[index] = violation_pos;
                                tendon_limit_vel[index] = vel;
                            }
                            tendon_limit_frc[index] += f_lim;
                        }
                        UnilateralOwner::JointSpeed => {}
                    }
                }
                (rec, Some(sol), pgs_rec, island_rec, outcomes)
            }
            RoboticsSolverLane::DualScalarBox => {
                if self.config.integrator.uses_unsymmetric_lu() {
                    return Err(RoboticsWorldError::Invalid(
                        "ArticulatedIntegrator::ImplicitFull requires PrimalCoupledCones or DualCoupledCones",
                    ));
                }
                if !self.grasps.is_empty() {
                    return Err(RoboticsWorldError::Invalid(
                        "bilateral grasp welds require PrimalCoupledCones or DualCoupledCones",
                    ));
                }
                if prepared_contacts
                    .iter()
                    .any(|pc| pc.meta.params.adhesion_n > 0.0)
                {
                    return Err(RoboticsWorldError::Invalid(
                        "adhesive contacts (adhesion_n > 0) require PrimalCoupledCones or DualCoupledCones",
                    ));
                }
                struct OwnedRow {
                    dofs: Vec<usize>,
                    jac: Vec<f64>,
                    aref: f64,
                    lo: f64,
                    hi: f64,
                    r: f64,
                    k: f64,
                    b: f64,
                    d: f64,
                    tc: f64,
                    unilateral: bool,
                }
                let fallback_tc = self.config.contact_timeconst_s.max(2.0 * h);
                let row_tc = |imp: ImpedanceResult| {
                    if imp.effective_timeconst_s > 0.0 {
                        imp.effective_timeconst_s
                    } else {
                        fallback_tc
                    }
                };

                let mut owned_rows: Vec<OwnedRow> = Vec::with_capacity(
                    prepared_contacts.len() * 3
                        + unilateral_rows.len()
                        + fl_rows.len()
                        + prepared_eq_rows.len(),
                );
                let mut contact_normal_row: Vec<Option<usize>> =
                    vec![None; prepared_contacts.len()];

                // Pass 1: normal contact rows + joint/ball/tendon limits + frictionloss + equalities.
                for (ci, pc) in prepared_contacts.iter().enumerate() {
                    let (dofs, jac) = sparse_row_from_dense(&pc.jac[..nv]);
                    if !dofs.is_empty() {
                        contact_normal_row[ci] = Some(owned_rows.len());
                        owned_rows.push(OwnedRow {
                            dofs,
                            jac,
                            aref: pc.aref[0],
                            lo: 0.0,
                            hi: f64::INFINITY,
                            r: pc.imp.compliance_r,
                            k: pc.imp.stiffness_k,
                            b: pc.imp.damping_b,
                            d: pc.imp.impedance_d,
                            tc: row_tc(pc.imp),
                            unilateral: true,
                        });
                    }
                }
                let mut ul_dual_row: Vec<Option<usize>> = vec![None; unilateral_rows.len()];
                for (ui, ul) in unilateral_rows.iter().enumerate() {
                    let (dofs, jac) = sparse_row_from_dense(&ul.jac);
                    if !dofs.is_empty() {
                        ul_dual_row[ui] = Some(owned_rows.len());
                        owned_rows.push(OwnedRow {
                            dofs,
                            jac,
                            aref: ul.aref,
                            lo: 0.0,
                            hi: f64::INFINITY,
                            r: ul.compliance,
                            k: ul.imp.stiffness_k,
                            b: ul.imp.damping_b,
                            d: ul.imp.impedance_d,
                            tc: row_tc(ul.imp),
                            unilateral: true,
                        });
                    }
                }
                for fl in &fl_rows {
                    let (dofs, jac) = sparse_row_from_dense(&fl.jac);
                    if !dofs.is_empty() {
                        owned_rows.push(OwnedRow {
                            dofs,
                            jac,
                            aref: fl.aref,
                            lo: -fl.limit,
                            hi: fl.limit,
                            r: fl.imp.compliance_r,
                            k: fl.imp.stiffness_k,
                            b: fl.imp.damping_b,
                            d: fl.imp.impedance_d,
                            tc: row_tc(fl.imp),
                            unilateral: false,
                        });
                    }
                }
                let mut eq_dual_row: Vec<Option<usize>> = vec![None; prepared_eq_rows.len()];
                for (k, eq) in prepared_eq_rows.iter().enumerate() {
                    let (dofs, jac) = sparse_row_from_dense(&eq.jac);
                    if !dofs.is_empty() {
                        eq_dual_row[k] = Some(owned_rows.len());
                        owned_rows.push(OwnedRow {
                            dofs,
                            jac,
                            aref: eq.aref,
                            lo: f64::NEG_INFINITY,
                            hi: f64::INFINITY,
                            r: eq.compliance,
                            k: eq.imp.stiffness_k,
                            b: eq.imp.damping_b,
                            d: eq.imp.impedance_d,
                            tc: row_tc(eq.imp),
                            unilateral: false,
                        });
                    }
                }

                if let SolveOrInvert::Inverse(qacc_discrete) = mode {
                    let mut pass1_forces = vec![0.0_f64; owned_rows.len()];
                    let mut tmp_qfrc_c = vec![0.0_f64; nv];
                    {
                        let borrowed_p1: Vec<CompliantConstraintRow<'_>> = owned_rows
                            .iter()
                            .map(|row| CompliantConstraintRow {
                                dof_indices: &row.dofs,
                                jacobian: &row.jac,
                                reference_accel: row.aref,
                                force_lower: row.lo,
                                force_upper: row.hi,
                                stiffness: row.k,
                                damping: row.b,
                                impedance: row.d,
                                timeconst: row.tc,
                                resistance: row.r,
                                min_resistance: MIN_COMPLIANCE,
                                is_unilateral: row.unilateral,
                            })
                            .collect();
                        eval_compliant_constraint_forces_into(
                            h,
                            self.config.refsafe_enabled,
                            &borrowed_p1,
                            qacc_discrete,
                            &mut pass1_forces,
                            &mut tmp_qfrc_c,
                        )
                        .map_err(RoboticsWorldError::DiscreteMetric)?;
                    }
                    for (ci, pc) in prepared_contacts.iter().enumerate() {
                        let Some(nr) = contact_normal_row[ci] else {
                            continue;
                        };
                        let fn1 = pass1_forces[nr].max(0.0);
                        if fn1 <= 1.0e-12 || pc.dim == ContactDim::Normal1 {
                            continue;
                        }
                        let f0 = pc.meta.params.friction[0];
                        if f0 <= 0.0 {
                            continue;
                        }
                        let r1 = (pc.imp.compliance_r / self.config.impratio).max(MIN_COMPLIANCE);
                        for j in 0..pc.dim.friction_dim() {
                            let fj = pc.meta.params.friction[j];
                            if fj <= 0.0 {
                                continue;
                            }
                            let row_start = (j + 1) * nv;
                            let (dofs, jac) =
                                sparse_row_from_dense(&pc.jac[row_start..row_start + nv]);
                            if dofs.is_empty() {
                                continue;
                            }
                            let bound = fj * fn1;
                            let r_j = if j == 0 {
                                r1
                            } else {
                                let ratio = f0 / fj;
                                (r1 * ratio * ratio).max(MIN_COMPLIANCE)
                            };
                            owned_rows.push(OwnedRow {
                                dofs,
                                jac,
                                aref: pc.aref[j + 1],
                                lo: -bound,
                                hi: bound,
                                r: r_j,
                                k: pc.imp.stiffness_k,
                                b: pc.friction_damping_b,
                                d: pc.imp.impedance_d,
                                tc: row_tc(pc.imp),
                                unilateral: false,
                            });
                        }
                    }
                    self.metric_ws
                        .ensure_constraint_capacity(
                            owned_rows.len(),
                            self.config.max_constraint_rows,
                        )
                        .map_err(RoboticsWorldError::DiscreteMetric)?;
                    let borrowed: Vec<CompliantConstraintRow<'_>> = owned_rows
                        .iter()
                        .map(|row| CompliantConstraintRow {
                            dof_indices: &row.dofs,
                            jacobian: &row.jac,
                            reference_accel: row.aref,
                            force_lower: row.lo,
                            force_upper: row.hi,
                            stiffness: row.k,
                            damping: row.b,
                            impedance: row.d,
                            timeconst: row.tc,
                            resistance: row.r,
                            min_resistance: MIN_COMPLIANCE,
                            is_unilateral: row.unilateral,
                        })
                        .collect();
                    let inputs = DiscreteMetricInputs {
                        timestep: h,
                        integrator: if self.config.integrator.uses_unsymmetric_lu() {
                            ArticulatedIntegrator::ImplicitFast
                        } else {
                            self.config.integrator
                        },
                        qfrc_applied: &prep.command.qfrc_applied,
                        qfrc_bias: &qfrc_bias,
                        qfrc_passive_other: &qfrc_passive_other,
                        qfrc_act_other: &qfrc_act_other_eff,
                        passive_stiffness: &p_stiff,
                        passive_displacement: &p_disp,
                        passive_damping: &p_damp,
                        act_stiffness: act_stiff_eff,
                        act_displacement: act_disp_eff,
                        act_damping: act_damp_eff,
                        cross_couplings: &cross_couplings,
                        constraints: &borrowed,
                        tree_awake: awake_slice,
                        refsafe_enabled: self.config.refsafe_enabled,
                        constraint_tolerance: self.config.constraint_tolerance,
                    };
                    let mut inv_ws =
                        InverseDiscreteWorkspace::for_model(&self.model, owned_rows.len());
                    let mut qfrc_inverse = vec![0.0_f64; nv];
                    let inv_rec = inverse_discrete_step_into(
                        &self.model,
                        &self.qpos,
                        &self.qvel,
                        qacc_discrete,
                        &inputs,
                        &mut self.art_ws,
                        &mut self.metric_ws,
                        &mut inv_ws,
                        &mut qfrc_inverse,
                    )
                    .map_err(RoboticsWorldError::DiscreteMetric)?;
                    return Ok(SolveOrInvertOut::Inverse(WorldInverseResult {
                        qfrc_inverse,
                        qfrc_constraint: inv_ws.qfrc_constraint().to_vec(),
                        active_constraints: inv_rec.active_constraints,
                        gyro_patches_applied: inv_rec.gyro_patches_applied,
                    }));
                }

                let run_dual_pass = |rows: &[OwnedRow],
                                     art_ws: &mut ArticulatedWorkspace,
                                     metric_ws: &mut DiscreteMetricWorkspace,
                                     qn_out: &mut [f64],
                                     vn_out: &mut [f64]|
                 -> Result<DiscreteStepReceipt, RoboticsWorldError> {
                    metric_ws
                        .ensure_constraint_capacity(rows.len(), self.config.max_constraint_rows)
                        .map_err(RoboticsWorldError::DiscreteMetric)?;
                    let borrowed: Vec<CompliantConstraintRow<'_>> = rows
                        .iter()
                        .map(|row| CompliantConstraintRow {
                            dof_indices: &row.dofs,
                            jacobian: &row.jac,
                            reference_accel: row.aref,
                            force_lower: row.lo,
                            force_upper: row.hi,
                            stiffness: row.k,
                            damping: row.b,
                            impedance: row.d,
                            timeconst: row.tc,
                            resistance: row.r,
                            min_resistance: MIN_COMPLIANCE,
                            is_unilateral: row.unilateral,
                        })
                        .collect();
                    let inputs = DiscreteMetricInputs {
                        timestep: h,
                        integrator: if self.config.integrator.uses_unsymmetric_lu() {
                            ArticulatedIntegrator::ImplicitFast
                        } else {
                            self.config.integrator
                        },
                        qfrc_applied: &prep.command.qfrc_applied,
                        qfrc_bias: &qfrc_bias,
                        qfrc_passive_other: &qfrc_passive_other,
                        qfrc_act_other: &qfrc_act_other_eff,
                        passive_stiffness: &p_stiff,
                        passive_displacement: &p_disp,
                        passive_damping: &p_damp,
                        act_stiffness: act_stiff_eff,
                        act_displacement: act_disp_eff,
                        act_damping: act_damp_eff,
                        cross_couplings: &cross_couplings,
                        constraints: &borrowed,
                        tree_awake: awake_slice,
                        refsafe_enabled: self.config.refsafe_enabled,
                        constraint_tolerance: self.config.constraint_tolerance,
                    };
                    step_discrete_metric_into(
                        &self.model,
                        &self.qpos,
                        &self.qvel,
                        &inputs,
                        art_ws,
                        metric_ws,
                        qn_out,
                        vn_out,
                    )
                    .map_err(RoboticsWorldError::DiscreteMetric)
                };

                let mut rec = run_dual_pass(
                    &owned_rows,
                    &mut self.art_ws,
                    &mut self.metric_ws,
                    &mut qn,
                    &mut vn,
                )?;
                let pass1_forces = self.metric_ws.constraint_forces(owned_rows.len()).to_vec();

                // Pass 2: append bilateral Coulomb box-friction rows bounded by `[-mu_j * f_n, +mu_j * f_n]`
                // whenever any frictional contact carried positive normal reaction in Pass 1.
                let mut contact_fric_rows: Vec<[Option<usize>; 5]> =
                    vec![[None; 5]; prepared_contacts.len()];
                let mut contact_fn_bound: Vec<f64> = vec![0.0; prepared_contacts.len()];
                let mut added_friction_rows = false;
                for (ci, pc) in prepared_contacts.iter().enumerate() {
                    let Some(nr) = contact_normal_row[ci] else {
                        continue;
                    };
                    let fn1 = pass1_forces[nr].max(0.0);
                    contact_fn_bound[ci] = fn1;
                    if fn1 <= 1.0e-12 || pc.dim == ContactDim::Normal1 {
                        continue;
                    }
                    let f0 = pc.meta.params.friction[0];
                    if f0 <= 0.0 {
                        continue;
                    }
                    let r1 = (pc.imp.compliance_r / self.config.impratio).max(MIN_COMPLIANCE);
                    for j in 0..pc.dim.friction_dim() {
                        let fj = pc.meta.params.friction[j];
                        if fj <= 0.0 {
                            continue;
                        }
                        let row_start = (j + 1) * nv;
                        let (dofs, jac) = sparse_row_from_dense(&pc.jac[row_start..row_start + nv]);
                        if dofs.is_empty() {
                            continue;
                        }
                        let bound = fj * fn1;
                        let r_j = if j == 0 {
                            r1
                        } else {
                            let ratio = f0 / fj;
                            (r1 * ratio * ratio).max(MIN_COMPLIANCE)
                        };
                        contact_fric_rows[ci][j] = Some(owned_rows.len());
                        owned_rows.push(OwnedRow {
                            dofs,
                            jac,
                            aref: pc.aref[j + 1],
                            lo: -bound,
                            hi: bound,
                            r: r_j,
                            k: pc.imp.stiffness_k,
                            b: pc.friction_damping_b,
                            d: pc.imp.impedance_d,
                            tc: row_tc(pc.imp),
                            unilateral: false,
                        });
                        added_friction_rows = true;
                    }
                }

                let final_forces = if added_friction_rows {
                    self.metric_ws.reset_constraint_warmstart();
                    rec = run_dual_pass(
                        &owned_rows,
                        &mut self.art_ws,
                        &mut self.metric_ws,
                        &mut qn,
                        &mut vn,
                    )?;
                    self.metric_ws.constraint_forces(owned_rows.len()).to_vec()
                } else {
                    pass1_forces
                };

                let mut outcomes = Vec::with_capacity(prepared_contacts.len());
                for (ci, pc) in prepared_contacts.iter().enumerate() {
                    let fn_final = contact_normal_row[ci]
                        .map_or(0.0, |idx| final_forces[idx].max(0.0));
                    let mut ft = [0.0_f64; 5];
                    for j in 0..5 {
                        if let Some(idx) = contact_fric_rows[ci][j] {
                            ft[j] = final_forces[idx];
                        }
                    }
                    let fn_ref = contact_fn_bound[ci].max(fn_final);
                    outcomes.push(build_contact_outcome(
                        &pc.contact,
                        &pc.meta,
                        pc.dim,
                        &pc.jac,
                        nv,
                        &vn,
                        fn_final,
                        ft,
                        fn_ref,
                        true,
                        pc.surface_vel,
                    ));
                }
                for (k, eq) in prepared_eq_rows.iter().enumerate() {
                    if let Some(r) = eq_dual_row[k]
                        && eq.active_row < eq_multipliers.len()
                    {
                        eq_multipliers[eq.active_row] = final_forces[r];
                    }
                }
                for (ui, ul) in unilateral_rows.iter().enumerate() {
                    let f_lim = ul_dual_row[ui].map_or(0.0, |r| final_forces[r].max(0.0));
                    match ul.owner {
                        UnilateralOwner::Joint {
                            link,
                            violation_pos,
                            vel,
                        } => {
                            if f_lim >= joint_limit_frc[link] {
                                joint_limit_pos[link] = violation_pos;
                                joint_limit_vel[link] = vel;
                            }
                            joint_limit_frc[link] += f_lim;
                        }
                        UnilateralOwner::Tendon {
                            index,
                            violation_pos,
                            vel,
                        } => {
                            if f_lim >= tendon_limit_frc[index] {
                                tendon_limit_pos[index] = violation_pos;
                                tendon_limit_vel[index] = vel;
                            }
                            tendon_limit_frc[index] += f_lim;
                        }
                        UnilateralOwner::JointSpeed => {}
                    }
                }
                (rec, None, None, CoupledIslandStepReceipt::default(), outcomes)
            }
        };

        // Retry-pure post-solve manifold cache commit + contact persistence age readback
        // (shared across PrimalCoupledCones, DualCoupledCones, and DualScalarBox).
        let (next_manifold_cache, manifold_commit_receipt) = if self.config.enable_manifold_warmstart {
            let max_entries = self.config.manifold_cache_config.max_entries;
            let mut commit_queries: Vec<WitnessQuery> =
                Vec::with_capacity(witness_queries.len().min(max_entries));
            let mut commit_impulses: Vec<[f64; 3]> =
                Vec::with_capacity(witness_queries.len().min(max_entries));
            let mut active_pairs: BTreeSet<(u64, u64)> = BTreeSet::new();
            for (ci, (pc, outcome)) in prepared_contacts
                .iter()
                .zip(contact_outcomes.iter_mut())
                .enumerate()
            {
                let f_hat_n = (outcome.normal_force_n + pc.meta.params.adhesion_n).max(0.0);
                let kind = manifold_query_receipt
                    .match_kinds
                    .get(ci)
                    .copied()
                    .unwrap_or(ManifoldMatchKind::New);
                outcome.manifold_match = if f_hat_n > 0.0 {
                    kind
                } else {
                    ManifoldMatchKind::Separated
                };
                outcome.persistence_age_steps = if f_hat_n > 0.0 {
                    manifold_query_receipt
                        .matched_ages
                        .get(ci)
                        .copied()
                        .unwrap_or(0)
                        .saturating_add(1)
                } else {
                    0
                };
                if ci < witness_queries.len() && commit_queries.len() < max_entries {
                    let q = witness_queries[ci];
                    active_pairs.insert(q.key.geom_pair());
                    commit_queries.push(q);
                    commit_impulses.push([
                        f_hat_n * h,
                        outcome.friction_force[0] * h,
                        outcome.friction_force[1] * h * witness_t2_signs[ci],
                    ]);
                }
            }
            if self.config.enable_sleep && commit_queries.len() < max_entries {
                for entry in self.manifold_cache.entries() {
                    if commit_queries.len() >= max_entries {
                        break;
                    }
                    if active_pairs.contains(&entry.key.geom_pair()) {
                        continue;
                    }
                    let (Ok(ga), Ok(gb)) = (
                        usize::try_from(entry.key.geom_a),
                        usize::try_from(entry.key.geom_b),
                    ) else {
                        continue;
                    };
                    if ga >= self.geoms.len() || gb >= self.geoms.len() {
                        continue;
                    }
                    let link_a = self.geoms[ga].link;
                    let link_b = self.geoms[gb].link;
                    let a_awake = link_a
                        .and_then(|l| self.model.tree_id(l))
                        .is_some_and(|tid| tree_awake[tid]);
                    let b_awake = link_b
                        .and_then(|l| self.model.tree_id(l))
                        .is_some_and(|tid| tree_awake[tid]);
                    if !a_awake && !b_awake && (link_a.is_some() || link_b.is_some()) {
                        let pn = entry.impulse[0];
                        let pt_norm = det::hypot(entry.impulse[1], entry.impulse[2]);
                        let mu_keep = if pn > 0.0 {
                            ((pt_norm / pn) * 1.001).max(1.0)
                        } else {
                            0.0
                        };
                        commit_queries.push(WitnessQuery {
                            key: entry.key,
                            gap: 0.0,
                            activation_tolerance: 0.0,
                            local_point_a: entry.local_point_a,
                            local_point_b: entry.local_point_b,
                            frame_world: entry.frame_world,
                            friction: FrictionBound::Circular { mu: mu_keep },
                        });
                        commit_impulses.push(entry.impulse);
                    }
                }
            }
            match self
                .manifold_cache
                .commit_next(&commit_queries, &commit_impulses)
            {
                Ok(pair) => pair,
                Err(_) => (
                    ContactManifoldCache::new(self.config.manifold_cache_config)
                        .unwrap_or_default(),
                    ManifoldCommitReceipt::default(),
                ),
            }
        } else {
            for (pc, outcome) in prepared_contacts.iter().zip(contact_outcomes.iter_mut()) {
                let f_hat_n = (outcome.normal_force_n + pc.meta.params.adhesion_n).max(0.0);
                outcome.manifold_match = if f_hat_n > 0.0 {
                    ManifoldMatchKind::New
                } else {
                    ManifoldMatchKind::Separated
                };
                outcome.persistence_age_steps = 0;
            }
            (
                ContactManifoldCache::new(self.config.manifold_cache_config).unwrap_or_default(),
                ManifoldCommitReceipt::default(),
            )
        };

        // For scalar and Ball joints with strict range policies (`!is_unilateral()`),
        // compliant stops can overshoot the nominal bound by a few microradians
        // under sustained torque; project strictly onto the admissible range and
        // zero outward velocity so the next substep's FK validation never fails
        // with `ArticulatedError::JointLimitViolation`. Unilateral-policy joints
        // remain unclamped to preserve their exact compliant cushion dynamics.
        if self.config.enable_limits {
        for (li, link) in self.model.links().iter().enumerate() {
            if link.joint().dynamics().limit_policy().is_unilateral()
                || self.model.tree_id(li).is_some_and(|tid| !tree_awake[tid])
            {
                continue;
            }
            if link.joint().is_scalar() {
                if let (Some(lim), Some(qa), Some(va)) = (
                    link.joint().limits(),
                    self.model.qpos_adr(li),
                    self.model.dof_index(li),
                ) {
                    if qn[qa] < lim.lower() {
                        qn[qa] = lim.lower();
                        if vn[va] < 0.0 {
                            vn[va] = 0.0;
                        }
                    } else if qn[qa] > lim.upper() {
                        qn[qa] = lim.upper();
                        if vn[va] > 0.0 {
                            vn[va] = 0.0;
                        }
                    }
                }
            } else if link.joint().kind() == JointKind::Ball
                && let Some(max_angle) = link.joint().effective_ball_cone_limit()
                && let (Some(qa), Some(va)) = (self.model.qpos_adr(li), self.model.dof_index(li))
                && let Ok(rot) = So3::try_from_quat(Quat {
                    w: qn[qa],
                    x: qn[qa + 1],
                    y: qn[qa + 2],
                    z: qn[qa + 3],
                })
            {
                let theta = rot.log().angular;
                let angle = det::sqrt(theta.x * theta.x + theta.y * theta.y + theta.z * theta.z);
                if angle > max_angle {
                    let hat = theta.scale(1.0 / angle);
                    let clamped_angle = (max_angle - 1.0e-12).max(0.0);
                    let (s_h, c_h) = det::sin_cos(0.5 * clamped_angle);
                    qn[qa] = c_h;
                    qn[qa + 1] = hat.x * s_h;
                    qn[qa + 2] = hat.y * s_h;
                    qn[qa + 3] = hat.z * s_h;
                    let w_out = vn[va] * hat.x + vn[va + 1] * hat.y + vn[va + 2] * hat.z;
                    if w_out > 0.0 {
                        vn[va] -= w_out * hat.x;
                        vn[va + 1] -= w_out * hat.y;
                        vn[va + 2] -= w_out * hat.z;
                    }
                }
            }
        }
        }

        // Exact post-kick actuator generalized forces `qfrc_actuator` on awake DoFs
        // matching the implicit effective-metric step (`qfrc_act_other - kp_pos*(disp + h*v_{t+1})
        // - kp_neg*disp - kd_pos*v_{t+1} - kd_neg*v_t`).
        let mut qfrc_actuator = vec![0.0_f64; nv];
        for d in 0..nv {
            if !dof_awake[d] {
                continue;
            }
            let kp = act_stiff_eff[d];
            let kd = act_damp_eff[d];
            let disp = act_disp_eff[d];
            let spring_f = if kp >= 0.0 {
                -kp * (disp + h * vn[d])
            } else {
                -kp * disp
            };
            let damp_f = if kd >= 0.0 {
                -kd * vn[d]
            } else {
                -kd * self.qvel[d]
            };
            qfrc_actuator[d] = qfrc_act_other_eff[d] + spring_f + damp_f;
        }

        let mut parity_contacts = Vec::with_capacity(detected_contacts.len());
        for (&c, &m) in detected_contacts.iter().zip(detected_meta.iter()) {
            if let (Some(ga), Some(gb)) = (m.geom_a, m.geom_b) {
                parity_contacts.push(ParityContact {
                    geom_a: ga,
                    geom_b: gb,
                    dist_m: c.distance,
                    include_margin_m: m.params.includemargin_m,
                });
            }
        }

        let mut tendon_scalar_forces = Vec::with_capacity(self.tendons.len());
        for (ti, tendon) in self.tendons.iter().enumerate() {
            let ev = &tendon_evals[ti];
            let passive_f = if !tendon_is_awake[ti] {
                0.0
            } else if matches!(
                tendon.spec().spring,
                TendonSpringLaw::PullOnlyDampedCable { .. }
            ) {
                match (
                    self.config.enable_passive_springs,
                    self.config.enable_passive_dampers,
                ) {
                    (true, true) => -ev.force.tension,
                    (true, false) => ev.force.frc_spring,
                    (false, true) => ev.force.frc_damper,
                    (false, false) => 0.0,
                }
            } else {
                (if self.config.enable_passive_springs {
                    ev.force.frc_spring
                } else {
                    0.0
                }) + (if self.config.enable_passive_dampers {
                    ev.force.frc_damper
                } else {
                    0.0
                })
            };
            let lim_f = tendon_limit_frc.get(ti).copied().unwrap_or(0.0);
            let signed_lim_f = if lim_f > 0.0
                && let Some(lim) = tendon.spec().limits
            {
                let mid = 0.5 * (lim.range[0] + lim.range[1]);
                if ev.length >= mid { -lim_f } else { lim_f }
            } else {
                0.0
            };
            tendon_scalar_forces.push(passive_f + signed_lim_f);
        }

        drop(diag_mark);

        let report = WorldStepReport {
            time_s: self.time_s + h,
            contact_count: total_contacts,
            contacts_culled,
            speculative_ccd_contacts,
            island_count: islands.len(),
            broadphase_pairs,
            awake_trees,
            metric_receipt,
            primal_solution,
            pgs_receipt,
        };
        Ok(SolveOrInvertOut::Forward(SolvedSubstep {
            qpos_next: qn,
            qvel_next: vn,
            report,
            awake_after: tree_awake,
            outcomes: contact_outcomes,
            islands,
            tendon_lengths,
            tendon_vels,
            tendon_evals,
            tendon_scalar_forces,
            next_tendon_plastic: next_plastic,
            qfrc_actuator,
            eq_multipliers,
            joint_limit_pos,
            joint_limit_vel,
            joint_limit_frc,
            tendon_limit_pos,
            tendon_limit_vel,
            tendon_limit_frc,
            qfrc_fluid,
            fluid_receipt,
            qfrc_bias,
            parity_contacts,
            ccd_warmstarts: redetected
                .map(|b| b.ccd_warmstarts)
                .unwrap_or_else(|| prep.ccd_warmstarts.clone()),
            next_manifold_cache,
            manifold_query_receipt,
            manifold_commit_receipt,
            island_step_receipt,
        }))
    }
}

enum SolveOrInvert<'a> {
    Forward,
    Inverse(&'a [f64]),
}

enum SolveOrInvertOut {
    Forward(SolvedSubstep),
    Inverse(WorldInverseResult),
}

struct SolvedSubstep {
    qpos_next: Vec<f64>,
    qvel_next: Vec<f64>,
    report: WorldStepReport,
    awake_after: Vec<bool>,
    outcomes: Vec<ContactOutcome>,
    islands: Vec<ConstraintIsland>,
    tendon_lengths: Vec<f64>,
    tendon_vels: Vec<f64>,
    tendon_evals: Vec<TendonEvalResult>,
    tendon_scalar_forces: Vec<f64>,
    next_tendon_plastic: Vec<f64>,
    qfrc_actuator: Vec<f64>,
    eq_multipliers: Vec<f64>,
    joint_limit_pos: Vec<f64>,
    joint_limit_vel: Vec<f64>,
    joint_limit_frc: Vec<f64>,
    tendon_limit_pos: Vec<f64>,
    tendon_limit_vel: Vec<f64>,
    tendon_limit_frc: Vec<f64>,
    qfrc_fluid: Vec<f64>,
    fluid_receipt: FluidAccumulationReceipt,
    qfrc_bias: Vec<f64>,
    parity_contacts: Vec<ParityContact>,
    ccd_warmstarts: BTreeMap<(usize, usize), CcdWarmStart>,
    next_manifold_cache: ContactManifoldCache,
    manifold_query_receipt: ManifoldQueryReceipt,
    manifold_commit_receipt: ManifoldCommitReceipt,
    island_step_receipt: CoupledIslandStepReceipt,
}

/// Deterministic 48-bit FNV-1a spatial feature hash for persistent [`ManifoldKey`]
/// identity across steps (uses 1 cm body-local quantization on the dynamic body so
/// sliding contacts retain exact Pass-1 lineage while distinct corners stay separated).
fn manifold_feature_hash(
    link_a: Option<usize>,
    link_b: Option<usize>,
    local_a: [f64; 3],
    local_b: [f64; 3],
    world_pos: [f64; 3],
) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix_pt = |p: [f64; 3]| {
        for &c in &p {
            let q = (c * 100.0).round().clamp(-1.0e12, 1.0e12) as i64;
            h ^= q as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    match (link_a, link_b) {
        (Some(_), None) => mix_pt(local_a),
        (None, Some(_)) => mix_pt(local_b),
        (Some(_), Some(_)) => {
            mix_pt(local_a);
            mix_pt(local_b);
        }
        (None, None) => mix_pt(world_pos),
    }
    h & 0x0000_ffff_ffff_ffff
}

/// Deterministic 3×3 symmetric Jacobi eigendecomposition (zero FMA, zero heap allocs).
/// Returns `(eigenvalues, [e0, e1, e2])` with orthonormal right-handed eigenvectors.
fn sym3_eigen(m: [f64; 9]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut a = [
        [m[0], 0.5 * (m[1] + m[3]), 0.5 * (m[2] + m[6])],
        [0.5 * (m[1] + m[3]), m[4], 0.5 * (m[5] + m[7])],
        [0.5 * (m[2] + m[6]), 0.5 * (m[5] + m[7]), m[8]],
    ];
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
    for _ in 0..12 {
        let mut rotated = false;
        for (p, q) in PAIRS {
            let apq = a[p][q];
            let thresh = 1.0e-15 * (a[p][p].abs() + a[q][q].abs()).max(1.0e-30);
            if apq.abs() <= thresh {
                continue;
            }
            rotated = true;
            let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + det::sqrt(1.0 + tau * tau))
            } else {
                -1.0 / (-tau + det::sqrt(1.0 + tau * tau))
            };
            let c = 1.0 / det::sqrt(1.0 + t * t);
            let s = t * c;
            a[p][p] -= t * apq;
            a[q][q] += t * apq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;
            let r = 3 - p - q;
            let arp = a[r][p];
            let arq = a[r][q];
            a[r][p] = c * arp - s * arq;
            a[p][r] = a[r][p];
            a[r][q] = s * arp + c * arq;
            a[q][r] = a[r][q];
            for row in &mut v {
                let vip = row[p];
                let viq = row[q];
                row[p] = c * vip - s * viq;
                row[q] = s * vip + c * viq;
            }
        }
        if !rotated {
            break;
        }
    }
    (
        [a[0][0], a[1][1], a[2][2]],
        [
            [v[0][0], v[1][0], v[2][0]],
            [v[0][1], v[1][1], v[2][1]],
            [v[0][2], v[1][2], v[2][2]],
        ],
    )
}

fn collider_to_sensor_shape(shape: ColliderShape) -> GeomShape {
    match shape {
        ColliderShape::Plane => GeomShape::Plane,
        ColliderShape::Sphere { radius } => GeomShape::Sphere { radius },
        ColliderShape::Capsule {
            radius,
            half_length,
        } => GeomShape::Capsule {
            radius,
            half_length,
        },
        ColliderShape::Ellipsoid { radii } => GeomShape::Ellipsoid { radii },
        ColliderShape::Cylinder {
            radius,
            half_length,
        } => GeomShape::Cylinder {
            radius,
            half_length,
        },
        ColliderShape::Box { half_extents } => GeomShape::Box { half_extents },
    }
}

fn site_shape_to_geom_shape(shape: SiteShape) -> GeomShape {
    match shape {
        SiteShape::Point => GeomShape::Sphere { radius: 0.0 },
        SiteShape::Sphere { radius } => GeomShape::Sphere { radius },
        SiteShape::Box { half_extents } => GeomShape::Box { half_extents },
        SiteShape::Capsule {
            radius,
            half_length,
        } => GeomShape::Capsule {
            radius,
            half_length,
        },
        SiteShape::Cylinder {
            radius,
            half_length,
        } => GeomShape::Cylinder {
            radius,
            half_length,
        },
        SiteShape::Ellipsoid { radii } => GeomShape::Ellipsoid { radii },
        SiteShape::Mesh { .. } => GeomShape::FrameOnly,
    }
}

fn sensor_shape_to_collider_shape(shape: GeomShape) -> Option<ColliderShape> {
    let pos = |x: f64| x.is_finite() && x > 0.0;
    match shape {
        GeomShape::Plane => Some(ColliderShape::Plane),
        GeomShape::Sphere { radius } if pos(radius) => Some(ColliderShape::Sphere { radius }),
        GeomShape::Box { half_extents } if half_extents.iter().all(|&h| pos(h)) => {
            Some(ColliderShape::Box { half_extents })
        }
        GeomShape::Capsule {
            radius,
            half_length,
        } if pos(radius) && pos(half_length) => Some(ColliderShape::Capsule {
            radius,
            half_length,
        }),
        GeomShape::Cylinder {
            radius,
            half_length,
        } if pos(radius) && pos(half_length) => Some(ColliderShape::Cylinder {
            radius,
            half_length,
        }),
        GeomShape::Ellipsoid { radii } if radii.iter().all(|&r| pos(r)) => {
            Some(ColliderShape::Ellipsoid { radii })
        }
        _ => None,
    }
}

fn is_sensor_analytic_pair(a: GeomShape, b: GeomShape) -> bool {
    use GeomShape::{Box, Capsule, Cylinder, Ellipsoid, Plane, Sphere};
    matches!(
        (a, b),
        (
            Sphere { .. },
            Sphere { .. } | Plane | Box { .. } | Capsule { .. } | Cylinder { .. }
        ) | (
            Plane | Box { .. } | Capsule { .. } | Cylinder { .. },
            Sphere { .. }
        ) | (Capsule { .. }, Plane | Capsule { .. })
            | (Plane, Capsule { .. })
            | (Box { .. }, Plane)
            | (Plane, Box { .. })
            | (Cylinder { .. }, Plane)
            | (Plane, Cylinder { .. })
            | (Ellipsoid { .. }, Plane)
            | (Plane, Ellipsoid { .. })
    )
}

fn is_link_subtree_descendant(model: &ArticulatedModel, candidate: usize, root: usize) -> bool {
    let mut cur = Some(candidate);
    while let Some(b) = cur {
        if b == root {
            return true;
        }
        if b < root {
            return false;
        }
        cur = model.links()[b].parent();
    }
    false
}

fn collect_collision_target_leaves(
    model: &ArticulatedModel,
    scene: &SensorScene,
    target: CollisionTarget,
    out: &mut Vec<(u8, usize)>,
) {
    match target {
        CollisionTarget::Geom(id) => {
            if id < scene.geoms.len() {
                out.push((0, id));
            }
        }
        CollisionTarget::Site(id) => {
            if id < scene.sites.len() {
                out.push((1, id));
            }
        }
        CollisionTarget::Body(b) => {
            if b < model.link_count() {
                for (id, g) in scene.geoms.iter().enumerate() {
                    if g.body == Some(b) {
                        out.push((0, id));
                    }
                }
            }
        }
        CollisionTarget::XBody(root) => {
            if root < model.link_count() {
                for (id, g) in scene.geoms.iter().enumerate() {
                    if g.body
                        .is_some_and(|b| is_link_subtree_descendant(model, b, root))
                    {
                        out.push((0, id));
                    }
                }
            }
        }
        CollisionTarget::WorldGeoms => {
            for (id, g) in scene.geoms.iter().enumerate() {
                if g.body.is_none() {
                    out.push((0, id));
                }
            }
        }
    }
}

struct DetectedBatch {
    contacts: Vec<ExternalContact>,
    meta: Vec<DetectedContactMeta>,
    broadphase_pairs: usize,
    contacts_culled: usize,
    speculative_ccd_contacts: usize,
    ccd_warmstarts: BTreeMap<(usize, usize), CcdWarmStart>,
}

fn resolve_geom_world_pose(
    g: &WorldGeom,
    link_poses: &[Se3],
    mocap_poses: &[Se3],
) -> Result<Se3, RoboticsWorldError> {
    match (g.link, g.mocap_body) {
        (Some(li), _) => link_poses[li]
            .compose(g.local_pose)
            .map_err(|_| RoboticsWorldError::Invalid("non-finite geom world pose")),
        (None, Some(mid)) => mocap_poses[mid]
            .compose(g.local_pose)
            .map_err(|_| RoboticsWorldError::Invalid("non-finite mocap geom world pose")),
        (None, None) => Ok(g.local_pose),
    }
}

fn build_speculative_geom<'a>(
    gid: usize,
    geom: &WorldGeom,
    convex: ConvexGeom<'a>,
    pose: ColliderPose,
    linear_step: [f64; 3],
    angular_step: [f64; 3],
    model: &ArticulatedModel,
) -> SpeculativeGeom<'a> {
    match (geom.link, geom.mocap_body) {
        (None, None) => SpeculativeGeom::static_world(
            gid as u32,
            convex,
            pose,
            geom.contype,
            geom.conaffinity,
        ),
        (None, Some(mid)) => {
            let bid = (1 + model.link_count() + mid) as u32;
            SpeculativeGeom {
                geom_id: gid as u32,
                body_id: bid,
                weld_id: bid,
                parent_weld_id: 0,
                contype: geom.contype,
                conaffinity: geom.conaffinity,
                geom: convex,
                pose,
                linear_step,
                angular_step,
                margin: 0.0,
            }
        }
        (Some(li), _) => {
            let bid = (li + 1) as u32;
            let parent_weld = model.links()[li].parent().map_or(0, |p| (p + 1) as u32);
            SpeculativeGeom {
                geom_id: gid as u32,
                body_id: bid,
                weld_id: bid,
                parent_weld_id: parent_weld,
                contype: geom.contype,
                conaffinity: geom.conaffinity,
                geom: convex,
                pose,
                linear_step,
                angular_step,
                margin: 0.0,
            }
        }
    }
}

#[derive(Clone, Copy)]
enum RowDiagSource<'a> {
    None,
    Exact(&'a TreeSparseFactor, &'a [bool]),
    Scalar(f64),
    DofWeights(&'a [f64]),
}

#[allow(clippy::too_many_arguments)]
fn eval_row_impedance(
    solref: SolverRef,
    solimp: SolverImp,
    signed_dist: f64,
    normal_vel: f64,
    dt_s: f64,
    jac_row: &[f64],
    diag_source: RowDiagSource<'_>,
    diag_buf: &mut [f64],
    refsafe: bool,
    fallback_compliance: f64,
) -> Result<ImpedanceResult, RoboticsWorldError> {
    let diag_opt = match diag_source {
        RowDiagSource::None => None,
        RowDiagSource::Exact(fac, dof_awake) if !jac_row.is_empty() => {
            fac.solve_into_masked(jac_row, dof_awake, diag_buf)
                .map_err(RoboticsWorldError::Articulated)?;
            let mut diag = 0.0_f64;
            for (&j, &w) in jac_row.iter().zip(diag_buf.iter()) {
                diag += j * w;
            }
            (diag.is_finite() && diag > 1.0e-15).then_some(diag)
        }
        RowDiagSource::Exact(_, _) => None,
        RowDiagSource::Scalar(diag) => (diag.is_finite() && diag > 1.0e-15).then_some(diag),
        RowDiagSource::DofWeights(weights) if !jac_row.is_empty() => {
            joint_space_diag_approx(jac_row, weights)
                .ok()
                .filter(|&d| d.is_finite() && d > 1.0e-15)
        }
        RowDiagSource::DofWeights(_) => None,
    };

    if let Some(diag) = diag_opt {
        make_impedance(
            solref,
            solimp,
            signed_dist,
            normal_vel,
            dt_s,
            diag,
            refsafe,
            MIN_COMPLIANCE,
        )
        .map_err(|_| RoboticsWorldError::Invalid("failed to compute mass-scaled impedance"))
    } else {
        let mut res = make_impedance(
            solref,
            solimp,
            signed_dist,
            normal_vel,
            dt_s,
            1.0,
            refsafe,
            MIN_COMPLIANCE,
        )
        .map_err(|_| RoboticsWorldError::Invalid("failed to compute fallback impedance"))?;
        res.compliance_r = fallback_compliance.max(MIN_COMPLIANCE);
        Ok(res)
    }
}

fn build_contact_jacobian(
    nv: usize,
    d_usize: usize,
    c: &ExternalContact,
    dif_ang: &[[f64; 3]],
    dif_lin: &[[f64; 3]],
) -> Vec<f64> {
    let mut jac = vec![0.0; d_usize * nv];
    let axes = [c.normal, c.tangent1, c.tangent2];
    for r in 0..d_usize.min(3) {
        let ax = axes[r];
        for col in 0..nv {
            let dv = dif_lin[col];
            jac[r * nv + col] = dv[0] * ax[0] + dv[1] * ax[1] + dv[2] * ax[2];
        }
    }
    if d_usize >= 4 {
        for col in 0..nv {
            let dw = dif_ang[col];
            jac[3 * nv + col] = dw[0] * c.normal[0] + dw[1] * c.normal[1] + dw[2] * c.normal[2];
        }
    }
    if d_usize == 6 {
        for (r, ax) in [(4, c.tangent1), (5, c.tangent2)] {
            for col in 0..nv {
                let dw = dif_ang[col];
                jac[r * nv + col] = dw[0] * ax[0] + dw[1] * ax[1] + dw[2] * ax[2];
            }
        }
    }
    jac
}

fn sparse_row_from_dense(dense: &[f64]) -> (Vec<usize>, Vec<f64>) {
    let mut dofs = Vec::new();
    let mut jac = Vec::new();
    for (col, &val) in dense.iter().enumerate() {
        if val != 0.0 {
            dofs.push(col);
            jac.push(val);
        }
    }
    (dofs, jac)
}

#[allow(clippy::too_many_arguments)]
fn build_contact_outcome(
    c: &ExternalContact,
    meta: &DetectedContactMeta,
    dim: ContactDim,
    jac: &[f64],
    nv: usize,
    qvel_next: &[f64],
    normal_force_n: f64,
    friction_force: [f64; 5],
    cone_ref_fn: f64,
    box_cone: bool,
    surface_vel: [f64; 3],
) -> ContactOutcome {
    let d_usize = dim as usize;
    let mut v_post = [0.0_f64; 6];
    for r in 0..d_usize {
        let mut s = 0.0;
        let row = &jac[r * nv..(r + 1) * nv];
        for col in 0..nv {
            s += row[col] * qvel_next[col];
        }
        v_post[r] = s;
    }
    let mut v_slip = v_post;
    if d_usize >= 3 {
        v_slip[1] += surface_vel[0];
        v_slip[2] += surface_vel[1];
    }
    if d_usize >= 4 {
        v_slip[3] += surface_vel[2];
    }
    let slip_velocity_m_s = if d_usize >= 3 {
        [v_slip[1], v_slip[2]]
    } else {
        [0.0, 0.0]
    };
    let slip_speed_m_s = det::sqrt(
        slip_velocity_m_s[0] * slip_velocity_m_s[0] + slip_velocity_m_s[1] * slip_velocity_m_s[1],
    );
    let mut fric_dot_v = 0.0_f64;
    for j in 0..dim.friction_dim() {
        fric_dot_v += friction_force[j] * v_slip[j + 1];
    }
    let dissipated_power_w = (-fric_dot_v).max(0.0);

    let regime = if cone_ref_fn <= 1.0e-12 {
        ContactRegime::Separated
    } else if dim == ContactDim::Normal1 || meta.params.friction[0] <= 0.0 {
        if slip_speed_m_s > 1.0e-6 {
            ContactRegime::Slipping
        } else {
            ContactRegime::Sticking
        }
    } else {
        let denom = cone_ref_fn.max(1.0e-12);
        let cone_ratio = if box_cone {
            let mut max_r = 0.0_f64;
            for j in 0..dim.friction_dim() {
                let mu_j = meta.params.friction[j];
                if mu_j > 0.0 {
                    max_r = max_r.max(friction_force[j].abs() / (mu_j * denom));
                }
            }
            max_r
        } else {
            let mut sum2 = 0.0_f64;
            for j in 0..dim.friction_dim() {
                let mu_j = meta.params.friction[j];
                if mu_j > 0.0 {
                    let s = friction_force[j] / mu_j;
                    sum2 += s * s;
                }
            }
            det::sqrt(sum2) / denom
        };
        if cone_ratio >= 0.985 && slip_speed_m_s > 1.0e-6 {
            ContactRegime::Slipping
        } else {
            ContactRegime::Sticking
        }
    };

    ContactOutcome {
        link_a: c.link_a,
        link_b: c.link_b,
        geom_a: meta.geom_a,
        geom_b: meta.geom_b,
        position: c.position,
        normal: c.normal,
        tangent1: c.tangent1,
        tangent2: c.tangent2,
        distance_m: c.distance,
        condim: dim,
        friction: meta.params.friction,
        normal_force_n,
        friction_force,
        normal_velocity_m_s: v_post[0],
        slip_velocity_m_s,
        slip_speed_m_s,
        dissipated_power_w,
        regime,
        speculative_ccd: meta.speculative_ccd,
        persistence_age_steps: 0,
        manifold_match: ManifoldMatchKind::New,
    }
}

fn tree_has_active_command(
    model: &ArticulatedModel,
    tree_id: usize,
    command: &WorldCommand,
) -> bool {
    for (li, link) in model.links().iter().enumerate() {
        if model.tree_id(li) == Some(tree_id)
            && let Some(va) = model.dof_index(li)
            && (va..va + link.joint().dof_count()).any(|d| {
                command.qfrc_applied[d] != 0.0
                    || command.qfrc_act_other[d] != 0.0
                    || (command.act_stiffness[d] != 0.0 && command.act_displacement[d] != 0.0)
            })
        {
            return true;
        }
    }
    false
}

fn propagate_wake(
    model: &ArticulatedModel,
    link_a: Option<usize>,
    link_b: Option<usize>,
    tree_awake: &mut [bool],
) -> bool {
    let ta = link_a.and_then(|l| model.tree_id(l));
    let tb = link_b.and_then(|l| model.tree_id(l));
    if let (Some(a), Some(b)) = (ta, tb)
        && (tree_awake[a] != tree_awake[b])
    {
        tree_awake[a] = true;
        tree_awake[b] = true;
        return true;
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn propagate_wake_fixpoint_all(
    model: &ArticulatedModel,
    contacts_a: &[ExternalContact],
    contacts_b: &[ExternalContact],
    grasps: &[GraspWeld],
    equalities: &EqualitySet,
    tree_sleep_cycle: &[i32],
    actuator_tree_couplings: &[(usize, usize)],
    tree_awake: &mut [bool],
) {
    let ntree = tree_awake.len();
    loop {
        let mut changed = false;
        // Whole-island circular sleep cycle wake: waking any tree wakes its entire sleeping cycle.
        if tree_sleep_cycle.len() == ntree {
            for t in 0..ntree {
                if tree_awake[t] && tree_sleep_cycle[t] >= 0 {
                    let mut cur = tree_sleep_cycle[t] as usize;
                    for _ in 0..ntree {
                        if cur >= ntree {
                            break;
                        }
                        if !tree_awake[cur] {
                            tree_awake[cur] = true;
                            changed = true;
                        }
                        let nxt = tree_sleep_cycle[cur];
                        if nxt < 0 || nxt as usize == t {
                            break;
                        }
                        cur = nxt as usize;
                    }
                }
            }
        }
        for c in contacts_a {
            changed |= propagate_wake(model, c.link_a, c.link_b, tree_awake);
        }
        for c in contacts_b {
            changed |= propagate_wake(model, c.link_a, c.link_b, tree_awake);
        }
        for g in grasps {
            changed |= propagate_wake(model, Some(g.link_a), Some(g.link_b), tree_awake);
        }
        for &(ta, tb) in actuator_tree_couplings {
            if ta < ntree && tb < ntree && (tree_awake[ta] ^ tree_awake[tb]) {
                tree_awake[ta] = true;
                tree_awake[tb] = true;
                changed = true;
            }
        }
        for (eq, &active) in equalities
            .constraints()
            .iter()
            .zip(equalities.eq_active().iter())
        {
            if !active {
                continue;
            }
            let ts = equality_trees(model, eq);
            if ts.len() >= 2 && ts.iter().any(|&t| tree_awake[t]) {
                for &t in &ts {
                    if !tree_awake[t] {
                        tree_awake[t] = true;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
}

/// Compute MuJoCo-compatible per-DoF characteristic length weights `dof_length_m[d]` `[m]`
/// (`1.0` for translational DoFs, body/geom/anchor radius for rotational DoFs, falling back
/// to inertial gyration radius when a dynamic link has zero collision geoms).
fn compute_dof_lengths_m(
    model: &ArticulatedModel,
    geoms: &[WorldGeom],
    link_poses: &[Se3],
) -> Vec<f64> {
    let nv = model.dof_count();
    let nlink = model.link_count();
    let mut lengths = vec![1.0_f64; nv];
    if nv == 0 || link_poses.len() != nlink {
        return lengths;
    }
    let mut link_com_world = Vec::with_capacity(nlink);
    for (li, link) in model.links().iter().enumerate() {
        let pose = link_poses[li];
        let com_w = pose
            .transform_point(link.inertia().center_of_mass())
            .unwrap_or_else(|_| pose.translation());
        link_com_world.push(com_w);
    }

    for (li, link) in model.links().iter().enumerate() {
        let Some(va) = model.dof_index(li) else {
            continue;
        };
        let jkind = link.joint().kind();
        let ndof = link.joint().dof_count();
        let xipos = link_com_world[li];
        let mut rmax = 0.0_f64;

        // Distance from body CoM to this link's joint anchor and all direct child joint anchors.
        for (cj, clink) in model.links().iter().enumerate() {
            if cj == li || clink.parent() == Some(li) {
                let anchor = link_poses[cj].translation();
                let d = xipos - anchor;
                let dist = det::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
                if dist.is_finite() {
                    rmax = rmax.max(dist);
                }
            }
        }
        // Bounding radius + CoM offset of every enabled geom attached to `li`.
        for g in geoms {
            if g.enabled && g.link == Some(li) {
                let rbound = g.shape.bounding_radius();
                if rbound.is_finite() && rbound > 0.0 {
                    let gpos = link_poses[li]
                        .transform_point(g.local_pose.translation())
                        .unwrap_or_else(|_| link_poses[li].translation());
                    let d = xipos - gpos;
                    let dist = det::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
                    if dist.is_finite() {
                        rmax = rmax.max(rbound + dist);
                    }
                }
            }
        }
        let rot_len = if rmax > 0.0 {
            rmax.max(1.0e-5)
        } else {
            let inertia = link.inertia();
            let m = inertia.mass();
            let im = inertia.inertia_com().m;
            let tr = im[0] + im[4] + im[8];
            if m > 0.0 && tr > 0.0 {
                det::sqrt(tr / (3.0 * m)).max(1.0e-5)
            } else {
                1.0e-5
            }
        };

        for offset in 0..ndof {
            lengths[va + offset] = match jkind {
                JointKind::Prismatic => 1.0,
                JointKind::Free if offset < 3 => 1.0,
                JointKind::Free | JointKind::Revolute | JointKind::Ball => rot_len,
                JointKind::Helical => rot_len.max(1.0),
                JointKind::Fixed => 1.0,
            };
        }
    }
    lengths
}

fn equality_trees(model: &ArticulatedModel, eq: &EqualityConstraint) -> Vec<usize> {
    let mut trees = Vec::new();
    let mut push_link = |link: usize| {
        if let Some(tid) = model.tree_id(link)
            && !trees.contains(&tid)
        {
            trees.push(tid);
        }
    };
    match eq {
        EqualityConstraint::Connect { link_a, link_b, .. }
        | EqualityConstraint::Weld { link_a, link_b, .. }
        | EqualityConstraint::Distance { link_a, link_b, .. }
        | EqualityConstraint::JointPoly { link_a, link_b, .. } => {
            push_link(*link_a);
            if let Some(lb) = link_b {
                push_link(*lb);
            }
        }
        EqualityConstraint::TendonPoly {
            tendon_a,
            tendon_b,
            ..
        } => {
            for li in tendon_a.touched_links() {
                push_link(li);
            }
            if let Some(tb) = tendon_b {
                for li in tb.touched_links() {
                    push_link(li);
                }
            }
        }
        EqualityConstraint::BodyPointNoSlip { link, .. } => {
            push_link(*link);
        }
        EqualityConstraint::PfaffianRow { coefficients, .. } => {
            for (li, link) in model.links().iter().enumerate() {
                if let Some(va) = model.dof_index(li) {
                    let touches = (va..va + link.joint().dof_count())
                        .any(|d| coefficients.get(d).copied().unwrap_or(0.0) != 0.0);
                    if touches {
                        push_link(li);
                    }
                }
            }
        }
    }
    trees
}

fn build_sensor_contacts(outcomes: &[ContactOutcome]) -> Vec<SensorContact> {
    outcomes
        .iter()
        .enumerate()
        .map(|(idx, c)| SensorContact {
            contact_id: idx as u64,
            geom_a: c.geom_a,
            geom_b: c.geom_b,
            body_a: c.link_a,
            body_b: c.link_b,
            pos_world: c.position,
            normal_world: c.normal,
            tangent1_world: c.tangent1,
            dist: c.distance_m,
            force_local: [c.normal_force_n, c.friction_force[0], c.friction_force[1]],
            torque_local: [c.friction_force[2], c.friction_force[3], c.friction_force[4]],
            linvel_world: None,
            angvel_world: None,
            active: c.regime != ContactRegime::Separated || c.normal_force_n.abs() > 0.0,
        })
        .collect()
}

fn validate_external_contact(c: &ExternalContact, nlink: usize) -> Result<(), RoboticsWorldError> {
    if c.link_a.is_some_and(|l| l >= nlink) || c.link_b.is_some_and(|l| l >= nlink) {
        return Err(RoboticsWorldError::Invalid(
            "external contact link index out of range",
        ));
    }
    if !c.friction_mu.is_finite() || c.friction_mu < 0.0 || !c.distance.is_finite() {
        return Err(RoboticsWorldError::Invalid(
            "contact friction_mu must be finite >= 0 and distance must be finite",
        ));
    }
    if !c.position.iter().all(|v| v.is_finite())
        || !c.normal.iter().all(|v| v.is_finite())
        || !c.tangent1.iter().all(|v| v.is_finite())
        || !c.tangent2.iter().all(|v| v.is_finite())
    {
        return Err(RoboticsWorldError::Invalid(
            "contact position/frame vectors must be finite",
        ));
    }
    let n2 = c.normal[0] * c.normal[0] + c.normal[1] * c.normal[1] + c.normal[2] * c.normal[2];
    if !n2.is_finite() || n2 <= 1.0e-24 {
        return Err(RoboticsWorldError::Invalid(
            "contact normal must have nonzero norm",
        ));
    }
    Ok(())
}

fn quat_spring_disp(q_wxyz: &[f64], ref_q: Quat) -> Result<Vec3, RoboticsWorldError> {
    let cur = So3::try_from_quat(Quat {
        w: q_wxyz[0],
        x: q_wxyz[1],
        y: q_wxyz[2],
        z: q_wxyz[3],
    })
    .map_err(|_| RoboticsWorldError::Invalid("invalid joint spring quaternion"))?;
    let r = So3::try_from_quat(ref_q)
        .map_err(|_| RoboticsWorldError::Invalid("invalid joint spring_ref_quat"))?;
    let rel = r
        .inverse()
        .compose(cur)
        .map_err(|_| RoboticsWorldError::Invalid("non-finite joint spring rotation diff"))?;
    Ok(rel.log().angular)
}

fn se3_to_tactile_pose(se3: Se3) -> Result<TactileRigidPose, RoboticsWorldError> {
    let t = se3.translation();
    let rm = se3.rotation().matrix().m;
    if !(t.x.is_finite() && t.y.is_finite() && t.z.is_finite())
        || rm.iter().any(|v| !v.is_finite())
    {
        return Err(RoboticsWorldError::Invalid("non-finite SE(3) pose"));
    }
    Ok(TactileRigidPose {
        position: [t.x, t.y, t.z],
        rotation: [
            [rm[0], rm[1], rm[2]],
            [rm[3], rm[4], rm[5]],
            [rm[6], rm[7], rm[8]],
        ],
    })
}

#[allow(clippy::too_many_arguments)]
fn world_twist_for_local_frame(
    link_poses: &[Se3],
    link_twists: &[Twist],
    link: Option<usize>,
    mocap_body: Option<usize>,
    mocap_poses: &[Se3],
    mocap_twists: &[([f64; 3], [f64; 3])],
    local_pose: Se3,
    world_pose: &TactileRigidPose,
    surface_vel: GeomSurfaceVelocity,
) -> Result<TactileRigidTwist, RoboticsWorldError> {
    let (mut lin_w, mut ang_w) = match (link, mocap_body) {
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
                .map_err(|_| RoboticsWorldError::Invalid("non-finite tactile rigid twist"))?;
            let ww = rot
                .rotate(tw.angular)
                .map_err(|_| RoboticsWorldError::Invalid("non-finite tactile rigid twist"))?;
            ([vw.x, vw.y, vw.z], [ww.x, ww.y, ww.z])
        }
        (None, Some(mid)) => {
            let (m_lin, m_ang) = mocap_twists[mid];
            let r_arm = mocap_poses[mid]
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
        (None, None) => ([0.0_f64; 3], [0.0_f64; 3]),
    };
    if !surface_vel.is_zero() {
        let s_lin = world_pose.rotate_vec(surface_vel.linear_local);
        let s_ang = world_pose.rotate_vec(surface_vel.angular_local);
        for k in 0..3 {
            lin_w[k] += s_lin[k];
            ang_w[k] += s_ang[k];
        }
    }
    if lin_w.iter().chain(&ang_w).any(|v| !v.is_finite()) {
        return Err(RoboticsWorldError::Invalid(
            "non-finite tactile rigid twist",
        ));
    }
    Ok(TactileRigidTwist {
        origin: world_pose.position,
        linear: lin_w,
        angular: ang_w,
    })
}

fn world_shape_to_tactile_shape(shape: &WorldShape) -> TactileTargetShape<'_> {
    match shape {
        WorldShape::Primitive(s) | WorldShape::PrimitiveSdf(s) => match *s {
            ColliderShape::Plane => TactileTargetShape::Plane,
            ColliderShape::Sphere { radius } => TactileTargetShape::Sphere { radius },
            ColliderShape::Box { half_extents } => TactileTargetShape::Box { half_extents },
            ColliderShape::Capsule {
                radius,
                half_length,
            } => TactileTargetShape::Capsule {
                radius,
                half_length,
            },
            ColliderShape::Cylinder {
                radius,
                half_length,
            } => TactileTargetShape::Cylinder {
                radius,
                half_length,
            },
            ColliderShape::Ellipsoid { radii } => TactileTargetShape::Ellipsoid { radii },
        },
        WorldShape::OctreeSdf(oct) => TactileTargetShape::OctreeSdf(oct.as_ref()),
        WorldShape::ParametricSdf(sdf) => TactileTargetShape::ParametricSdf(*sdf),
        WorldShape::HeightField(hf) => TactileTargetShape::HeightFieldChart(hf.as_ref()),
        WorldShape::Hull(hull) => TactileTargetShape::ConvexHull(hull.as_ref()),
        WorldShape::TriangleMesh(_) => TactileTargetShape::MeshWithoutSdf,
    }
}

fn solve_spd_dense_masked(
    nv: usize,
    mass: &[f64],
    dof_awake: &[bool],
    rhs: &[f64],
    out: &mut [f64],
) -> Result<(), RoboticsWorldError> {
    let mut chol = vec![0.0_f64; nv * nv];
    for i in 0..nv {
        if !dof_awake[i] {
            chol[i * nv + i] = 1.0;
            continue;
        }
        for j in 0..=i {
            if !dof_awake[j] {
                continue;
            }
            let mut sum = mass[i * nv + j];
            for k in 0..j {
                if dof_awake[k] {
                    sum -= chol[i * nv + k] * chol[j * nv + k];
                }
            }
            if i == j {
                if !(sum.is_finite() && sum > 0.0) {
                    return Err(RoboticsWorldError::Invalid(
                        "non-positive-definite mass matrix with tendon armature",
                    ));
                }
                chol[i * nv + i] = det::sqrt(sum);
            } else {
                chol[i * nv + j] = sum / chol[j * nv + j];
            }
        }
    }
    let mut y = vec![0.0_f64; nv];
    for i in 0..nv {
        if !dof_awake[i] {
            y[i] = 0.0;
            continue;
        }
        let mut sum = rhs[i];
        for k in 0..i {
            if dof_awake[k] {
                sum -= chol[i * nv + k] * y[k];
            }
        }
        y[i] = sum / chol[i * nv + i];
    }
    for i in (0..nv).rev() {
        if !dof_awake[i] {
            out[i] = 0.0;
            continue;
        }
        let mut sum = y[i];
        for k in (i + 1)..nv {
            if dof_awake[k] {
                sum -= chol[k * nv + i] * out[k];
            }
        }
        out[i] = sum / chol[i * nv + i];
    }
    Ok(())
}

pub(crate) fn se3_to_collider_pose(se3: Se3) -> Result<ColliderPose, RoboticsWorldError> {
    let t = se3.translation();
    let q: Quat = *se3.rotation().as_quat();
    ColliderPose::from_quaternion([t.x, t.y, t.z], [q.w, q.x, q.y, q.z])
        .map_err(|_| RoboticsWorldError::Invalid("non-finite or degenerate collider pose"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_ga::Mat3;
    use fs_mbd::articulated::{JointDynamicsParams, JointModel, Link, SpatialInertia};

    fn iso_inertia(mass: f64, i: f64) -> SpatialInertia {
        SpatialInertia::new(
            mass,
            Vec3::new(0.0, 0.0, 0.0),
            Mat3 {
                m: [i, 0.0, 0.0, 0.0, i, 0.0, 0.0, 0.0, i],
            },
        )
        .expect("inertia")
    }

    #[test]
    fn cylinder_pan_rests_on_box_counter_with_zero_narrowphase_errors() {
        let model = Arc::new(
            ArticulatedModel::new(vec![Link::new(
                "pan",
                None,
                Se3::identity(),
                JointModel::free(),
                iso_inertia(1.2, 0.02),
            )])
            .expect("model"),
        );
        // Box counter top at z = 0.0; cylinder half_length = 0.04 rests at z = 0.04.
        let q0 = vec![0.0, 0.0, 0.042, 1.0, 0.0, 0.0, 0.0];
        let v0 = vec![0.0; 6];
        let mut world = RoboticsWorld::new(model, q0, v0, RoboticsWorldConfig::default())
            .expect("world");
        world
            .add_geom(WorldGeom::new(
                None,
                Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, -0.05)).expect("se3"),
                WorldShape::Primitive(ColliderShape::Box {
                    half_extents: [0.5, 0.5, 0.05],
                }),
                0.6,
            ))
            .expect("counter");
        world
            .add_geom(WorldGeom::new(
                Some(0),
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Cylinder {
                    radius: 0.12,
                    half_length: 0.04,
                }),
                0.6,
            ))
            .expect("pan");

        let cmd = WorldCommand::zero(6);
        for _ in 0..40 {
            world.step(0.002, &cmd).expect("step");
        }
        assert_eq!(world.narrowphase_error_count(), 0);
        assert!(
            (world.qpos()[2] - 0.04).abs() < 0.005,
            "cylinder pan must rest on counter (z=0.04), got {}",
            world.qpos()[2]
        );
    }

    #[test]
    fn split_peer_substep_preview_is_non_mutating_and_accepts_external_contact() {
        let model = Arc::new(
            ArticulatedModel::new(vec![Link::new(
                "box",
                None,
                Se3::identity(),
                JointModel::free(),
                iso_inertia(1.0, 0.1),
            )])
            .expect("model"),
        );
        let q0 = vec![0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0];
        let v0 = vec![0.0, 0.0, -1.0, 0.0, 0.0, 0.0];
        let mut world = RoboticsWorld::new(model, q0.clone(), v0.clone(), RoboticsWorldConfig::default())
            .expect("world");
        let cmd = WorldCommand::zero(6);

        assert!(matches!(
            world.finish_substep(&[]),
            Err(RoboticsWorldError::NoPreparedSubstep)
        ));
        world.prepare_substep(0.002, &cmd).expect("prepare");
        let (prev_q, prev_v, _) = world.preview_substep(&[]).expect("preview empty");
        // Live state untouched after preview!
        assert_eq!(world.qpos(), q0.as_slice());
        assert_eq!(world.qvel(), v0.as_slice());
        assert!(prev_v[2] < -1.0 && prev_q[2] < 0.5);

        // Now finish with an external horizontal floor contact at z = 0.5 pushing +z.
        let floor = ExternalContact {
            link_a: None,
            link_b: Some(0),
            position: [0.0, 0.0, 0.5],
            normal: [0.0, 0.0, 1.0],
            tangent1: [1.0, 0.0, 0.0],
            tangent2: [0.0, 1.0, 0.0],
            distance: -0.001,
            friction_mu: 0.5,
            condim: ContactDim::Slide3,
        };
        let rep = world.finish_substep(&[floor]).expect("finish");
        assert_eq!(rep.contact_count, 1);
        assert!(world.qvel()[2] > prev_v[2], "external contact arrested fall");
    }

    #[test]
    fn refuses_invalid_config_geom_and_preserves_prepared_substep_on_bad_contact() {
        let model = Arc::new(
            ArticulatedModel::new(vec![Link::new(
                "body",
                None,
                Se3::identity(),
                JointModel::free(),
                iso_inertia(1.0, 0.1),
            )])
            .expect("model"),
        );
        let q0 = vec![0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0];
        let v0 = vec![0.0; 6];

        let bad_margin_cfg = RoboticsWorldConfig {
            margin_min_m: 0.2,
            margin_max_m: 0.1,
            ..RoboticsWorldConfig::default()
        };
        assert!(RoboticsWorld::new(model.clone(), q0.clone(), v0.clone(), bad_margin_cfg).is_err());

        let mut bad_q = q0.clone();
        bad_q[0] = f64::NAN;
        assert!(
            RoboticsWorld::new(model.clone(), bad_q, v0.clone(), RoboticsWorldConfig::default())
                .is_err()
        );

        let mut world = RoboticsWorld::new(model, q0, v0, RoboticsWorldConfig::default())
            .expect("valid world");
        let bad_geom = WorldGeom::new(
            Some(0),
            Se3::identity(),
            WorldShape::Primitive(ColliderShape::Sphere { radius: 0.1 }),
            f64::NAN,
        );
        assert!(world.add_geom(bad_geom).is_err());

        let cmd = WorldCommand::zero(6);
        let prep = world.prepare_substep(0.002, &cmd).expect("prepare");
        assert_eq!(prep.broadphase_pairs, 0);

        let bad_contact = ExternalContact {
            link_a: None,
            link_b: Some(0),
            position: [0.0, 0.0, 0.5],
            normal: [0.0, 0.0, 1.0],
            tangent1: [1.0, 0.0, 0.0],
            tangent2: [0.0, 1.0, 0.0],
            distance: -0.001,
            friction_mu: f64::NAN,
            condim: ContactDim::Slide3,
        };
        assert!(world.finish_substep(&[bad_contact]).is_err());
        let oob_link_contact = ExternalContact {
            link_b: Some(99),
            friction_mu: 0.5,
            ..bad_contact
        };
        assert!(world.finish_substep(&[oob_link_contact]).is_err());
        let zero_normal_contact = ExternalContact {
            normal: [0.0; 3],
            friction_mu: 0.5,
            ..bad_contact
        };
        assert!(world.finish_substep(&[zero_normal_contact]).is_err());
        let rep = world
            .finish_substep(&[])
            .expect("prepared substep preserved after refused finish");
        assert_eq!(rep.broadphase_pairs, 0);

        let huge_rows_cfg = RoboticsWorldConfig {
            max_constraint_rows: usize::MAX,
            ..RoboticsWorldConfig::default()
        };
        assert!(
            RoboticsWorld::new(
                world.model().clone(),
                vec![0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0],
                vec![0.0; 6],
                huge_rows_cfg,
            )
            .is_err()
        );
    }

    #[test]
    fn dual_scalar_box_enforces_joint_limits_and_ball_spring_and_command_wake() {
        use fs_mbd::articulated::{JointDynamicsParams, JointLimits};

        // Revolute joint with upper limit 0.1 rad driven upward under DualScalarBox.
        let lim = JointLimits::new(-0.1, 0.1, 100.0, 100.0).expect("limits");
        let rev = JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), Some(lim)).expect("rev");
        let rev_model = Arc::new(
            ArticulatedModel::new(vec![Link::new(
                "arm",
                None,
                Se3::identity(),
                rev,
                iso_inertia(1.0, 0.1),
            )])
            .expect("rev model"),
        );
        let cfg = RoboticsWorldConfig {
            gravity_world: [0.0; 3],
            solver_lane: RoboticsSolverLane::DualScalarBox,
            enable_sleep: true,
            ..RoboticsWorldConfig::default()
        };
        let mut w = RoboticsWorld::new(rev_model, vec![0.08], vec![0.0], cfg).expect("w");
        w.set_tree_awake(0, false).expect("sleep");
        let mut cmd = WorldCommand::zero(1);
        cmd.qfrc_applied[0] = 2.0;
        for _ in 0..40 {
            w.step(0.005, &cmd).expect("step");
        }
        assert!(w.tree_awake()[0], "nonzero command must wake sleeping tree");
        assert!(
            w.qpos()[0] <= 0.1 && w.qpos()[0] > 0.09,
            "DualScalarBox must arrest strict-range revolute joint at upper stop 0.1 without JointLimitViolation, got {}",
            w.qpos()[0]
        );

        // Unilateral-policy revolute joint arrests softly near 0.1 without clamping.
        use fs_mbd::articulated::JointLimitPolicy;
        let uni_dyn = JointDynamicsParams::ZERO
            .with_limit_policy(JointLimitPolicy::unilateral(0.0, 0.0, 0.004).expect("pol"))
            .expect("set pol");
        let rev_uni = JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), Some(lim))
            .expect("rev_uni")
            .with_dynamics(uni_dyn)
            .expect("uni dyn");
        let uni_model = Arc::new(
            ArticulatedModel::new(vec![Link::new(
                "arm_uni",
                None,
                Se3::identity(),
                rev_uni,
                iso_inertia(1.0, 0.1),
            )])
            .expect("uni model"),
        );
        let mut wu = RoboticsWorld::new(uni_model, vec![0.08], vec![0.0], cfg).expect("wu");
        for _ in 0..40 {
            wu.step(0.005, &cmd).expect("uni step");
        }
        assert!(
            wu.qpos()[0] < 0.13 && wu.qpos()[0] > 0.09,
            "unilateral revolute stop must hold near 0.1, got {}",
            wu.qpos()[0]
        );

        // Ball joint with stiffness k = 20 displaced from identity must experience restoring torque.
        let ball_dyn = JointDynamicsParams::ZERO.with_stiffness(20.0).expect("k");
        let ball = JointModel::ball()
            .with_dynamics(ball_dyn)
            .expect("ball dyn");
        let ball_model = Arc::new(
            ArticulatedModel::new(vec![Link::new(
                "gimbal",
                None,
                Se3::identity(),
                ball,
                iso_inertia(1.0, 0.1),
            )])
            .expect("ball model"),
        );
        let half = 0.25_f64; // 0.5 rad about +z
        let q0 = vec![half.cos(), 0.0, 0.0, half.sin()];
        let mut bw = RoboticsWorld::new(
            ball_model,
            q0,
            vec![0.0; 3],
            RoboticsWorldConfig {
                gravity_world: [0.0; 3],
                ..RoboticsWorldConfig::default()
            },
        )
        .expect("bw");
        bw.step(0.005, &WorldCommand::zero(3)).expect("ball step");
        assert!(
            bw.qvel()[2] < -0.1,
            "Ball joint spring must pull angle back toward ref (qvel[2] < 0), got {}",
            bw.qvel()[2]
        );
    }

    #[test]
    fn transitive_wake_across_extra_and_detected_contacts_and_sleep_zeros_qacc() {
        // Three independent free bodies: A (tree 0, awake), B (tree 1, asleep), C (tree 2, asleep).
        // A overlaps B in `extra_contacts`; B overlaps C in `extra_contacts` -> C must wake transitively,
        // and when a quiet body goes to sleep its cached `qacc_last` and `qvel_next` must be zeroed.
        let model = Arc::new(
            ArticulatedModel::new(vec![
                Link::new("a", None, Se3::identity(), JointModel::free(), iso_inertia(1.0, 0.1)),
                Link::new("b", None, Se3::identity(), JointModel::free(), iso_inertia(1.0, 0.1)),
                Link::new("c", None, Se3::identity(), JointModel::free(), iso_inertia(1.0, 0.1)),
            ])
            .expect("3-tree model"),
        );
        let q0 = vec![
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, // A at origin
            0.15, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, // B overlapping A (r=0.1 each -> dist=-0.05)
            2.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, // C far away
        ];
        let v0 = vec![0.0; 18];
        let cfg = RoboticsWorldConfig {
            gravity_world: [0.0; 3],
            enable_sleep: true,
            sleep_steps_required: 2,
            ..RoboticsWorldConfig::default()
        };
        let mut world = RoboticsWorld::new(model, q0, v0, cfg).expect("world");
        world
            .add_geom(WorldGeom::new(
                Some(0),
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Sphere { radius: 0.1 }),
                0.5,
            ))
            .expect("geom A");
        world
            .add_geom(WorldGeom::new(
                Some(1),
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Sphere { radius: 0.1 }),
                0.5,
            ))
            .expect("geom B");
        world.set_tree_awake(1, false).expect("sleep B");
        world.set_tree_awake(2, false).expect("sleep C");

        // B-C contact arrives via extra_contacts, while A-B is detected in prepare_substep.
        // Previously running extra_contacts before detected_contacts missed C if A woke B
        // during detected_contacts (or vice versa in reverse order).
        let bc_extra = ExternalContact {
            link_a: Some(1),
            link_b: Some(2),
            position: [1.0, 0.0, 0.0],
            normal: [1.0, 0.0, 0.0],
            tangent1: [0.0, 1.0, 0.0],
            tangent2: [0.0, 0.0, 1.0],
            distance: -0.01,
            friction_mu: 0.5,
            condim: ContactDim::Slide3,
        };
        // Put A-B in extra_contacts and B-C in extra_contacts in reverse order (C-B before A-B),
        // plus rely on A-B detection: combined fixpoint must wake all 3 trees!
        let cmd = WorldCommand::zero(18);
        world.prepare_substep(0.005, &cmd).expect("prepare");
        let rep = world.finish_substep(&[bc_extra]).expect("finish");
        assert_eq!(rep.awake_trees, 3, "A->B (detected) + B->C (extra) must wake all 3 trees");
        assert!(world.tree_awake()[2], "tree C must wake transitively");

        // Now verify putting a previously accelerated tree to sleep zeroes qacc_last & qvel_next.
        let mut kick = WorldCommand::zero(18);
        kick.qfrc_applied[12] = 10.0; // kick C
        world.step(0.005, &kick).expect("kick C");
        assert!(world.qacc_last[12].abs() > 1.0, "kick produced nonzero qacc_last");
        world.qvel[12] = 0.0; // bring C to rest
        for _ in 0..3 {
            world.step(0.005, &cmd).expect("settle C");
        }
        assert!(!world.tree_awake()[2], "C must fall asleep after quiet steps");
        assert_eq!(world.qacc_last[12], 0.0, "sleeping tree must zero stale qacc_last");
        assert_eq!(world.qvel_next[12], 0.0, "sleeping tree must zero stale qvel_next");
    }

    #[test]
    fn wake_fixpoint_redetects_transitive_geom_and_static_floor_contacts() {
        // 1) Chain of three registered sphere geoms: A (awake) touches B (asleep),
        //    B (asleep) touches C (asleep). Pass-1 SAP skips (B, C) because both start
        //    asleep; prepare_substep must iterate broadphase/narrowphase until wake settles.
        let model = Arc::new(
            ArticulatedModel::new(vec![
                Link::new("a", None, Se3::identity(), JointModel::free(), iso_inertia(1.0, 0.1)),
                Link::new("b", None, Se3::identity(), JointModel::free(), iso_inertia(1.0, 0.1)),
                Link::new("c", None, Se3::identity(), JointModel::free(), iso_inertia(1.0, 0.1)),
            ])
            .expect("3-tree model"),
        );
        let q0 = vec![
            0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, // A
            0.15, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, // B overlapping A (r=0.1 each)
            0.30, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, // C overlapping B (r=0.1 each)
        ];
        let cfg = RoboticsWorldConfig {
            gravity_world: [0.0; 3],
            enable_sleep: true,
            ..RoboticsWorldConfig::default()
        };
        let mut world = RoboticsWorld::new(Arc::clone(&model), q0, vec![0.0; 18], cfg.clone())
            .expect("chain world");
        for li in 0..3 {
            world
                .add_geom(WorldGeom::new(
                    Some(li),
                    Se3::identity(),
                    WorldShape::Primitive(ColliderShape::Sphere { radius: 0.1 }),
                    0.5,
                ))
                .expect("sphere geom");
        }
        world.set_tree_awake(1, false).expect("sleep B");
        world.set_tree_awake(2, false).expect("sleep C");
        let cmd = WorldCommand::zero(18);
        let prep = world.prepare_substep(0.005, &cmd).expect("prepare chain");
        assert_eq!(
            prep.tree_awake,
            vec![true, true, true],
            "prepare_substep must transitively wake C across detected geom contacts"
        );
        assert_eq!(
            prep.detected_contacts.len(),
            2,
            "prepare_substep must re-run SAP/narrowphase so (B, C) is detected on the wake substep"
        );

        // 2) Sleeping body resting on static floor geom woken via extra_contacts during
        //    finish_substep must re-detect its (B, floor) contact on the same substep,
        //    and sleeping untouched tree C must keep qacc_last == 0.0.
        let q_floor = vec![
            0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0, // A awake far above
            0.0, 0.0, 0.08, 1.0, 0.0, 0.0, 0.0, // B asleep overlapping static sphere floor
            5.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0, // C asleep isolated
        ];
        let mut w2 = RoboticsWorld::new(model, q_floor, vec![0.0; 18], cfg).expect("floor world");
        w2.add_geom(WorldGeom::new(
            None,
            Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, -0.1)).expect("se3"),
            WorldShape::Primitive(ColliderShape::Sphere { radius: 0.1 }),
            0.5,
        ))
        .expect("static floor geom");
        w2.add_geom(WorldGeom::new(
            Some(1),
            Se3::identity(),
            WorldShape::Primitive(ColliderShape::Sphere { radius: 0.1 }),
            0.5,
        ))
        .expect("B geom");
        w2.qacc_last[12] = 9.5;
        w2.set_tree_awake(1, false).expect("sleep B");
        w2.set_tree_awake(2, false).expect("sleep C");
        let prep2 = w2.prepare_substep(0.005, &cmd).expect("prepare floor");
        assert_eq!(prep2.detected_contacts.len(), 0, "sleeping B skipped before extra contact");
        let ab_extra = ExternalContact {
            link_a: Some(0),
            link_b: Some(1),
            position: [0.0, 0.0, 0.18],
            normal: [0.0, 0.0, -1.0],
            tangent1: [1.0, 0.0, 0.0],
            tangent2: [0.0, 1.0, 0.0],
            distance: -0.005,
            friction_mu: 0.5,
            condim: ContactDim::Slide3,
        };
        let rep2 = w2.finish_substep(&[ab_extra]).expect("finish floor");
        assert_eq!(rep2.awake_trees, 2, "A and B awake; C stays asleep");
        assert_eq!(
            rep2.contact_count, 2,
            "finish_substep must include both ab_extra and re-detected (B, floor) contact"
        );
        assert_eq!(w2.qacc_last[12], 0.0, "still-sleeping tree C must clear stale qacc_last");

        // 3) Invalid mid-step preview preserves prepared substep instead of losing it.
        let mut w3 = w2;
        w3.prepare_substep(0.005, &cmd).expect("prepare w3");
        let mut bad = ab_extra;
        bad.link_b = Some(99);
        assert!(w3.preview_substep(&[bad]).is_err());
        assert!(w3.finish_substep(&[]).is_ok());

        // 4) Mid-step add_grasp waking sleeping B against sleeping C marks contacts stale
        //    so finish_substep still re-detects (B, floor).
        w3.qpos[9] = 0.08;
        w3.qvel.fill(0.0);
        w3.set_tree_awake(0, false).expect("sleep A");
        w3.set_tree_awake(1, false).expect("sleep B");
        w3.set_tree_awake(2, false).expect("sleep C");
        let prep4 = w3.prepare_substep(0.005, &cmd).expect("prepare w3 grasp");
        assert_eq!(prep4.detected_contacts.len(), 0);
        w3.add_grasp(1, 2, Vec3::new(0.0, 0.0, 0.0))
            .expect("add grasp");
        let rep4 = w3.finish_substep(&[]).expect("finish w3 grasp");
        assert_eq!(rep4.awake_trees, 2, "mid-step add_grasp wakes B and C");
        assert_eq!(
            rep4.contact_count, 1,
            "mid-step add_grasp waking sleeping B must re-detect (B, floor) contact"
        );
    }

    #[test]
    fn multi_robot_collision_prevents_pass_through_transfers_momentum_and_discovers_islands() {
        // Three independent articulated mobile robots (each: Free chassis + revolute arm link)
        // on a static floor with a static back wall behind Robot B.
        // Robot A drives straight into stationary Robot B; Robot C rests isolated at y = 3.0.
        let arm_joint = JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None).expect("rev");
        let arm_offset = Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, 0.25)).expect("se3");
        let model = Arc::new(
            ArticulatedModel::new(vec![
                Link::new("robot_a_base", None, Se3::identity(), JointModel::free(), iso_inertia(20.0, 0.8)),
                Link::new("robot_a_arm", Some(0), arm_offset, arm_joint, iso_inertia(3.0, 0.1)),
                Link::new("robot_b_base", None, Se3::identity(), JointModel::free(), iso_inertia(20.0, 0.8)),
                Link::new("robot_b_arm", Some(2), arm_offset, arm_joint, iso_inertia(3.0, 0.1)),
                Link::new("robot_c_base", None, Se3::identity(), JointModel::free(), iso_inertia(20.0, 0.8)),
                Link::new("robot_c_arm", Some(4), arm_offset, arm_joint, iso_inertia(3.0, 0.1)),
            ])
            .expect("3-robot model"),
        );
        // Each chassis is a 0.40m x 0.40m x 0.40m box (half_extent = 0.20m), resting on z = 0.
        let mut q0 = vec![0.0; model.qpos_count()];
        // Robot A at x = 0.0, z = 0.20
        q0[0] = 0.0;
        q0[2] = 0.20;
        q0[3] = 1.0;
        // Robot B at x = 0.46 (0.06m gap), z = 0.20
        let qb = model.qpos_adr(2).expect("qb");
        q0[qb] = 0.46;
        q0[qb + 2] = 0.20;
        q0[qb + 3] = 1.0;
        // Robot C isolated at y = 3.0, z = 0.20
        let qc = model.qpos_adr(4).expect("qc");
        q0[qc + 1] = 3.0;
        q0[qc + 2] = 0.20;
        q0[qc + 3] = 1.0;

        let mut v0 = vec![0.0; model.dof_count()];
        v0[0] = 1.8; // Robot A drives in +x toward Robot B

        let mut world = RoboticsWorld::new(model, q0, v0, RoboticsWorldConfig::default())
            .expect("multi-robot world");
        // Static floor plane (z = 0) + static wall at x = 0.86 (front face at x = 0.82).
        world
            .add_geom(WorldGeom::new(
                None,
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Plane),
                0.35,
            ))
            .expect("floor");
        world
            .add_geom(WorldGeom::new(
                None,
                Se3::from_parts(So3::identity(), Vec3::new(0.86, 0.0, 0.5)).expect("wall se3"),
                WorldShape::Primitive(ColliderShape::Box {
                    half_extents: [0.04, 2.0, 0.5],
                }),
                0.5,
            ))
            .expect("back wall");
        let chassis = WorldShape::Primitive(ColliderShape::Box {
            half_extents: [0.20, 0.20, 0.20],
        });
        let arm_shape = WorldShape::Primitive(ColliderShape::Capsule {
            radius: 0.05,
            half_length: 0.15,
        });
        for base_link in [0usize, 2, 4] {
            world
                .add_geom(WorldGeom::new(Some(base_link), Se3::identity(), chassis.clone(), 0.35))
                .expect("chassis geom");
            world
                .add_geom(WorldGeom::new(Some(base_link + 1), Se3::identity(), arm_shape.clone(), 0.35))
                .expect("arm geom");
        }

        let cmd = WorldCommand::zero(world.model().dof_count());
        let mut saw_robot_robot_force = false;
        let mut saw_two_islands_with_ab_coupled = false;
        let mut min_center_gap = f64::INFINITY;
        let mut max_xb = 0.0_f64;

        for _ in 0..90 {
            let rep = world.step(0.002, &cmd).expect("step");
            let xa = world.qpos()[0];
            let xb = world.qpos()[qb];
            min_center_gap = min_center_gap.min(xb - xa);
            max_xb = max_xb.max(xb);

            for c in world.last_contacts() {
                if ((c.link_a == Some(0) && c.link_b == Some(2))
                    || (c.link_a == Some(2) && c.link_b == Some(0)))
                    && c.normal_force_n > 10.0
                {
                    saw_robot_robot_force = true;
                }
            }
            if rep.island_count == 2
                && world
                    .last_islands()
                    .iter()
                    .any(|isl| isl.trees == vec![0, 1])
                && world.last_islands().iter().any(|isl| isl.trees == vec![2])
            {
                saw_two_islands_with_ab_coupled = true;
            }
        }

        assert_eq!(world.narrowphase_error_count(), 0);
        assert!(
            min_center_gap >= 0.390,
            "robots must NEVER pass through each other (min gap >= 0.390m for 0.40m boxes), got {min_center_gap}"
        );
        assert!(
            max_xb > 0.50,
            "Robot A impact must transfer real forward momentum to Robot B (x_B > 0.50m), got {max_xb}"
        );
        assert!(
            max_xb < 0.64,
            "Robot B must be stopped by static back wall (front face 0.82m -> center <= 0.62m), got {max_xb}"
        );
        assert!(
            saw_robot_robot_force,
            "last_contacts() must report real robot-robot normal collision force > 10 N"
        );
        assert!(
            saw_two_islands_with_ab_coupled,
            "discover_contact_islands must couple colliding Robots A+B into island [0, 1] separate from Robot C [2]"
        );
    }

    #[test]
    fn real_sticking_and_slipping_friction_in_both_primal_noslip_and_dual_scalar_box() {
        // 2.0 kg box resting on floor with mu = 0.50 -> Coulomb limit F_max = 0.50 * 2.0 * 9.81 = 9.81 N.
        let lanes = [
            (
                "primal_noslip",
                RoboticsSolverLane::PrimalCoupledCones {
                    encoding: ConeEncoding::Elliptic,
                    solver: PrimalSolverConfig::with_primal_noslip(25, 1.0e-10),
                },
                true,
            ),
            (
                "primal_default",
                RoboticsSolverLane::default(),
                false,
            ),
            (
                "dual_scalar_box",
                RoboticsSolverLane::DualScalarBox,
                false,
            ),
        ];

        for (label, lane, strict_noslip) in lanes {
            let model = Arc::new(
                ArticulatedModel::new(vec![Link::new(
                    "crate",
                    None,
                    Se3::identity(),
                    JointModel::free(),
                    iso_inertia(2.0, 0.05),
                )])
                .expect("model"),
            );
            let q0 = vec![0.0, 0.0, 0.10, 1.0, 0.0, 0.0, 0.0];
            let v0 = vec![0.0; 6];
            let cfg = RoboticsWorldConfig {
                solver_lane: lane,
                ..RoboticsWorldConfig::default()
            };
            let mut world = RoboticsWorld::new(model, q0, v0, cfg).expect("world");
            world
                .add_geom(WorldGeom::new(
                    None,
                    Se3::identity(),
                    WorldShape::Primitive(ColliderShape::Plane),
                    0.50,
                ))
                .expect("floor");
            world
                .add_geom(WorldGeom::new(
                    Some(0),
                    Se3::identity(),
                    WorldShape::Primitive(ColliderShape::Box {
                        half_extents: [0.10, 0.10, 0.10],
                    }),
                    0.50,
                ))
                .expect("box");

            // Settle onto floor under gravity.
            let zero_cmd = WorldCommand::zero(6);
            for _ in 0..30 {
                world.step(0.002, &zero_cmd).expect("settle");
            }
            let x_settled = world.qpos()[0];

            // Phase 1: Sub-threshold push F_x = 4.0 N < 9.81 N -> must STICK!
            let mut push_sub = WorldCommand::zero(6);
            push_sub.qfrc_applied[0] = 4.0;
            for _ in 0..60 {
                world.step(0.002, &push_sub).expect("sub push");
            }
            let drift = (world.qpos()[0] - x_settled).abs();
            let active_sub: Vec<&ContactOutcome> = world
                .last_contacts()
                .iter()
                .filter(|c| c.normal_force_n > 1.0e-6)
                .collect();
            assert!(!active_sub.is_empty(), "{label}: must have active floor contacts");
            let total_fn_sub: f64 = active_sub.iter().map(|c| c.normal_force_n).sum();
            assert!(
                (total_fn_sub - 19.62).abs() < 1.5,
                "{label}: total normal force should match weight 19.62 N, got {total_fn_sub}"
            );
            assert!(
                active_sub.iter().all(|c| c.regime == ContactRegime::Sticking),
                "{label}: sub-threshold push must stay in Sticking regime, got {:?}",
                active_sub.iter().map(|c| c.regime).collect::<Vec<_>>()
            );
            if strict_noslip {
                assert!(
                    drift < 1.0e-4 && world.qvel()[0].abs() < 1.0e-3,
                    "{label}: primalnoslip must hold true static stick (drift={drift}, vx={})",
                    world.qvel()[0]
                );
            } else {
                assert!(
                    drift < 0.015,
                    "{label}: sub-threshold friction must prevent free sliding (frictionless drift=0.0144m+ -> got {drift})"
                );
                assert!(
                    world.qvel()[0].abs() < 0.05,
                    "{label}: sub-threshold speed must remain tiny vs frictionless 0.24 m/s, got {}",
                    world.qvel()[0]
                );
            }

            // Phase 2: Super-threshold push F_x = 16.0 N > 9.81 N -> must SLIP at a = (16 - 9.81)/2 = 3.095 m/s^2!
            let mut push_super = WorldCommand::zero(6);
            push_super.qfrc_applied[0] = 16.0;
            for _ in 0..100 {
                world.step(0.002, &push_super).expect("super push");
            }
            let vx_slip = world.qvel()[0];
            // Analytic v(0.20s) = 3.095 * 0.20 = 0.619 m/s (vs frictionless 1.60 m/s!).
            assert!(
                vx_slip > 0.45 && vx_slip < 0.80,
                "{label}: slipping speed should match analytic ~0.62 m/s (not 0 and not frictionless 1.60 m/s), got {vx_slip}"
            );
            let active_slip: Vec<&ContactOutcome> = world
                .last_contacts()
                .iter()
                .filter(|c| c.normal_force_n > 1.0e-6)
                .collect();
            assert!(
                active_slip.iter().any(|c| c.regime == ContactRegime::Slipping),
                "{label}: super-threshold push must classify as Slipping"
            );
            let total_power: f64 = active_slip.iter().map(|c| c.dissipated_power_w).sum();
            assert!(
                total_power > 2.5,
                "{label}: slipping contact must report real frictional dissipation power (analytic ~6 W), got {total_power}"
            );

            // Phase 3: Release force -> kinetic friction (-mu*g = -4.905 m/s^2) arrests the sliding box!
            for _ in 0..100 {
                world.step(0.002, &zero_cmd).expect("coast");
            }
            assert!(
                world.qvel()[0].abs() < 0.02,
                "{label}: friction must bring coasting box to rest, got vx={}",
                world.qvel()[0]
            );
        }
    }

    #[test]
    fn fast_moving_robot_caught_by_speculative_ccd_without_tunneling_thin_wall() {
        let make_scene = |enable_ccd: bool, speed_x: f64, x0: f64, wall_solref: Option<SolverRef>| {
            let model = Arc::new(
                ArticulatedModel::new(vec![Link::new(
                    "fast_link",
                    None,
                    Se3::identity(),
                    JointModel::free(),
                    iso_inertia(1.0, 0.01),
                )])
                .expect("model"),
            );
            // Sphere radius 0.05m moving +x toward thin wall centered at x = 0.11m,
            // half_x = 0.01m (front face 0.10m, back face 0.12m). Tight discrete margin
            // 0.005m misses the sphere at t = 0 while `speed_x * dt` exceeds the wall thickness!
            let q0 = vec![x0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0];
            let v0 = vec![speed_x, 0.0, 0.0, 0.0, 0.0, 0.0];
            let cfg = RoboticsWorldConfig {
                gravity_world: [0.0; 3],
                margin_min_m: 0.001,
                margin_max_m: 0.005,
                enable_speculative_ccd: enable_ccd,
                default_solref: wall_solref,
                ..RoboticsWorldConfig::default()
            };
            let mut world = RoboticsWorld::new(model, q0, v0, cfg).expect("world");
            let mut wall = WorldGeom::new(
                None,
                Se3::from_parts(So3::identity(), Vec3::new(0.11, 0.0, 0.5)).expect("wall"),
                WorldShape::Primitive(ColliderShape::Box {
                    half_extents: [0.01, 1.0, 1.0],
                }),
                0.5,
            );
            if let Some(sr) = wall_solref {
                wall = wall.with_solref(sr);
            }
            world.add_geom(wall).expect("thin wall");
            let mut sphere = WorldGeom::new(
                Some(0),
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Sphere { radius: 0.05 }),
                0.5,
            );
            if let Some(sr) = wall_solref {
                sphere = sphere.with_solref(sr);
            }
            world.add_geom(sphere).expect("fast sphere");
            world
        };

        let cmd = WorldCommand::zero(6);

        // Case 1: Fast robot link (10 m/s, step travel 0.04m = 2x thin wall thickness) under
        // default 20ms soft contact impedance -> caught on step 1 and arrested on the near side.
        // Start at x0 = 0.03 (front 0.08, gap 0.02m > margin_max 0.005m).
        let mut w_ccd = make_scene(true, 10.0, 0.03, None);
        let rep1 = w_ccd.step(0.004, &cmd).expect("ccd step 1");
        assert!(
            rep1.speculative_ccd_contacts >= 1,
            "speculative CCD must fire when fast step exceeds discrete margin"
        );
        assert!(
            w_ccd.last_contacts().iter().any(|c| c.speculative_ccd),
            "ContactOutcome must tag speculative_ccd = true"
        );
        for _ in 0..19 {
            w_ccd.step(0.004, &cmd).expect("ccd follow-up");
        }
        assert!(
            w_ccd.qpos()[0] < 0.075,
            "speculative CCD must prevent tunneling through thin wall (wall at x=0.10..0.12), got x={}",
            w_ccd.qpos()[0]
        );

        // Control check with speculative CCD disabled: tunnels straight through the wall!
        let mut w_no_ccd = make_scene(false, 10.0, 0.03, None);
        let rep_no = w_no_ccd.step(0.004, &cmd).expect("no-ccd step 1");
        assert_eq!(rep_no.speculative_ccd_contacts, 0);
        for _ in 0..19 {
            w_no_ccd.step(0.004, &cmd).expect("no-ccd follow-up");
        }
        assert!(
            w_no_ccd.qpos()[0] > 0.15,
            "control without CCD must confirm thin wall is tunneled, got x={}",
            w_no_ccd.qpos()[0]
        );

        // Case 2: Ballistic 30 m/s impact (step travel 0.12m = 6x wall thickness) against a
        // stiff MuJoCo 2*dt wall (`solref = [0.008, 1.0]`) -> stops dead at wall front face!
        let stiff = Some(SolverRef::Standard {
            timeconst_s: 0.008,
            dampratio: 1.0,
        });
        let mut w_ballistic = make_scene(true, 30.0, 0.0, stiff);
        let rep_b = w_ballistic.step(0.004, &cmd).expect("ballistic step 1");
        assert!(rep_b.speculative_ccd_contacts >= 1);
        for _ in 0..14 {
            w_ballistic.step(0.004, &cmd).expect("ballistic follow-up");
        }
        assert!(
            w_ballistic.qpos()[0] < 0.065,
            "30 m/s ballistic impact on stiff thin wall must arrest on near face, got x={}",
            w_ballistic.qpos()[0]
        );
    }

    #[test]
    fn material_priority_pair_override_gap_and_condim6_rolling_resistance() {
        // 1) High-priority oil patch (mu = 0.05, priority = 1) overrides grippy robot sole (mu = 0.90, priority = 0).
        let model = Arc::new(
            ArticulatedModel::new(vec![Link::new(
                "slider",
                None,
                Se3::identity(),
                JointModel::free(),
                iso_inertia(1.0, 0.02),
            )])
            .expect("model"),
        );
        let q0 = vec![0.0, 0.0, 0.05, 1.0, 0.0, 0.0, 0.0];
        let mut world = RoboticsWorld::new(model, q0, vec![0.0; 6], RoboticsWorldConfig::default())
            .expect("world");
        world
            .add_geom(
                WorldGeom::new(None, Se3::identity(), WorldShape::Primitive(ColliderShape::Plane), 0.05)
                    .with_priority(1),
            )
            .expect("oil floor");
        world
            .add_geom(WorldGeom::new(
                Some(0),
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Box {
                    half_extents: [0.05, 0.05, 0.05],
                }),
                0.90,
            ))
            .expect("grippy sole");
        let mut push = WorldCommand::zero(6);
        push.qfrc_applied[0] = 3.0; // > 0.05 * 9.81 = 0.49 N, but < 0.90 * 9.81 = 8.83 N
        for _ in 0..50 {
            world.step(0.002, &push).expect("oil step");
        }
        assert!(
            world.qvel()[0] > 0.20,
            "priority=1 oil patch (mu=0.05) must override mu=0.90 sole and slip, got vx={}",
            world.qvel()[0]
        );

        // 2) Explicit `<pair>` override bypasses zero bitmasks AND honors non-forcing `gap_m`.
        let pair_model = Arc::new(
            ArticulatedModel::new(vec![
                Link::new("s0", None, Se3::identity(), JointModel::free(), iso_inertia(1.0, 0.01)),
                Link::new("s1", None, Se3::identity(), JointModel::free(), iso_inertia(1.0, 0.01)),
            ])
            .expect("pair model"),
        );
        // Two spheres r=0.10m placed 0.21m apart (dist = +0.01m).
        // Explicit pair sets margin=0.02, gap=0.02 -> includemargin = 0.0 (no force at dist=0.01m).
        let qp = vec![
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
            0.21, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
        ];
        let mut pw = RoboticsWorld::new(
            pair_model,
            qp,
            vec![0.0; 12],
            RoboticsWorldConfig {
                gravity_world: [0.0; 3],
                ..RoboticsWorldConfig::default()
            },
        )
        .expect("pw");
        let g0 = pw
            .add_geom(
                WorldGeom::new(
                    Some(0),
                    Se3::identity(),
                    WorldShape::Primitive(ColliderShape::Sphere { radius: 0.10 }),
                    0.5,
                )
                .with_bitmask(0, 0),
            )
            .expect("g0");
        let g1 = pw
            .add_geom(
                WorldGeom::new(
                    Some(1),
                    Se3::identity(),
                    WorldShape::Primitive(ColliderShape::Sphere { radius: 0.10 }),
                    0.5,
                )
                .with_bitmask(0, 0),
            )
            .expect("g1");
        pw.add_pair_override(
            g0,
            g1,
            ContactPairOverride::from_sliding_mu(0.4)
                .with_margin_m(0.02)
                .with_gap_m(0.02),
        )
        .expect("pair override");
        let rep_gap = pw.step(0.002, &WorldCommand::zero(12)).expect("gap step");
        assert_eq!(
            rep_gap.contact_count, 0,
            "dist=0.01m inside non-forcing gap (margin=0.02, gap=0.02 -> includemargin=0) must emit 0 active contacts"
        );
        // Now overlap them (0.19m apart -> dist = -0.01m): explicit `<pair>` collides despite (0,0) bitmasks!
        pw.qpos[7] = 0.19;
        let rep_hit = pw.step(0.002, &WorldCommand::zero(12)).expect("hit step");
        assert_eq!(
            rep_hit.contact_count, 1,
            "explicit <pair> override must collide overlapping spheres despite zero bitmasks"
        );
        assert!(pw.last_contacts()[0].normal_force_n > 1.0);

        // 3) condim = 6 rolling friction decelerates a pure-rolling sphere vs Slide3 coasting.
        let run_rolling = |condim: ContactDim| -> f64 {
            let m = Arc::new(
                ArticulatedModel::new(vec![Link::new(
                    "ball",
                    None,
                    Se3::identity(),
                    JointModel::free(),
                    iso_inertia(1.0, 0.004),
                )])
                .expect("ball"),
            );
            // Pure rolling at v_x = 1.0 m/s, r = 0.10 m => omega_y = +10.0 rad/s (zero slip at contact!).
            let q = vec![0.0, 0.0, 0.10, 1.0, 0.0, 0.0, 0.0];
            let v = vec![1.0, 0.0, 0.0, 0.0, 10.0, 0.0];
            let mut w = RoboticsWorld::new(m, q, v, RoboticsWorldConfig::default()).expect("w");
            w.add_geom(
                WorldGeom::new(None, Se3::identity(), WorldShape::Primitive(ColliderShape::Plane), 0.8)
                    .with_condim(condim)
                    .with_friction_tuple([0.8, 0.8, 0.05, 0.08, 0.08]),
            )
            .expect("floor");
            w.add_geom(
                WorldGeom::new(
                    Some(0),
                    Se3::identity(),
                    WorldShape::Primitive(ColliderShape::Sphere { radius: 0.10 }),
                    0.8,
                )
                .with_condim(condim)
                .with_friction_tuple([0.8, 0.8, 0.05, 0.08, 0.08]),
            )
            .expect("ball geom");
            let cmd = WorldCommand::zero(6);
            for _ in 0..80 {
                w.step(0.002, &cmd).expect("roll step");
            }
            w.qvel()[0]
        };
        let vx_slide3 = run_rolling(ContactDim::Slide3);
        let vx_roll6 = run_rolling(ContactDim::Roll6);
        assert!(
            vx_slide3 > 0.95 && vx_roll6 < vx_slide3 - 0.15,
            "condim=6 rolling resistance must slow pure-rolling sphere (roll6={vx_roll6} vs slide3={vx_slide3})"
        );
    }

    #[test]
    fn mass_scaled_diag_approx_stabilizes_1000x_mass_ratio_prop_on_heavy_robot() {
        // 100.0 kg heavy robot base resting on floor + 0.1 kg light cup stacked on top (1000:1 mass ratio!).
        let model = Arc::new(
            ArticulatedModel::new(vec![
                Link::new("heavy_robot", None, Se3::identity(), JointModel::free(), iso_inertia(100.0, 4.0)),
                Link::new("light_cup", None, Se3::identity(), JointModel::free(), iso_inertia(0.1, 0.0004)),
            ])
            .expect("1000x model"),
        );
        // Robot box half_z = 0.25 (z = 0.25, top at 0.50); cup box half_z = 0.05 (z = 0.55).
        let q0 = vec![
            0.0, 0.0, 0.25, 1.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.55, 1.0, 0.0, 0.0, 0.0,
        ];
        let mut world = RoboticsWorld::new(
            model,
            q0,
            vec![0.0; 12],
            RoboticsWorldConfig::default(),
        )
        .expect("1000x world");
        world
            .add_geom(WorldGeom::new(
                None,
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Plane),
                0.6,
            ))
            .expect("floor");
        world
            .add_geom(WorldGeom::new(
                Some(0),
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Box {
                    half_extents: [0.30, 0.30, 0.25],
                }),
                0.6,
            ))
            .expect("robot box");
        world
            .add_geom(WorldGeom::new(
                Some(1),
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Box {
                    half_extents: [0.05, 0.05, 0.05],
                }),
                0.6,
            ))
            .expect("cup box");

        let cmd = WorldCommand::zero(12);
        for _ in 0..100 {
            world.step(0.002, &cmd).expect("1000x step");
        }
        let z_robot = world.qpos()[2];
        let z_cup = world.qpos()[9];
        assert!(
            (z_robot - 0.25).abs() < 0.002,
            "100 kg robot must rest on floor without sinking (expected ~0.25m), got {z_robot}"
        );
        assert!(
            (z_cup - 0.55).abs() < 0.003 && world.qvel()[8].abs() < 0.05,
            "0.1 kg cup must rest stably atop 100 kg robot without bounce/explosion, got z={z_cup}, vz={}",
            world.qvel()[8]
        );
        let floor_fn: f64 = world
            .last_contacts()
            .iter()
            .filter(|c| c.link_a.is_none() && c.link_b == Some(0))
            .map(|c| c.normal_force_n)
            .sum();
        let cup_fn: f64 = world
            .last_contacts()
            .iter()
            .filter(|c| {
                (c.link_a == Some(0) && c.link_b == Some(1))
                    || (c.link_a == Some(1) && c.link_b == Some(0))
            })
            .map(|c| c.normal_force_n)
            .sum();
        assert!(
            (floor_fn - 100.1 * 9.81).abs() < 25.0,
            "floor reaction should match combined weight ~982 N, got {floor_fn}"
        );
        assert!(
            (cup_fn - 0.1 * 9.81).abs() < 0.15,
            "cup-robot reaction should match cup weight ~0.981 N, got {cup_fn}"
        );
    }

    #[test]
    fn dry_joint_frictionloss_holds_subthreshold_torque_and_yields_above_threshold() {
        use fs_mbd::articulated::JointDynamicsParams;

        let dyn_p = JointDynamicsParams::ZERO
            .with_frictionloss(5.0)
            .expect("floss");
        let rev = JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None)
            .expect("rev")
            .with_dynamics(dyn_p)
            .expect("with dyn");
        let model = Arc::new(
            ArticulatedModel::new(vec![Link::new(
                "joint",
                None,
                Se3::identity(),
                rev,
                iso_inertia(1.0, 0.1),
            )])
            .expect("model"),
        );

        let lanes = [
            RoboticsSolverLane::PrimalCoupledCones {
                encoding: ConeEncoding::Elliptic,
                solver: PrimalSolverConfig::with_primal_noslip(25, 1.0e-10),
            },
            RoboticsSolverLane::DualScalarBox,
        ];

        for lane in lanes {
            let cfg = RoboticsWorldConfig {
                gravity_world: [0.0; 3],
                solver_lane: lane,
                ..RoboticsWorldConfig::default()
            };
            let mut w = RoboticsWorld::new(Arc::clone(&model), vec![0.0], vec![0.0], cfg)
                .expect("w");

            // Sub-threshold torque 3.0 N·m < 5.0 N·m: must hold!
            let mut sub = WorldCommand::zero(1);
            sub.qfrc_applied[0] = 3.0;
            for _ in 0..40 {
                w.step(0.005, &sub).expect("sub step");
            }
            assert!(
                w.qvel()[0].abs() < 0.08,
                "frictionloss=5 N·m must arrest 3 N·m load (unconstrained would be 6.0 rad/s), got {}",
                w.qvel()[0]
            );

            // Super-threshold torque 8.0 N·m > 5.0 N·m: net 3.0 N·m accelerates at 30 rad/s^2 -> ~6 rad/s in 0.2s!
            let mut sup = WorldCommand::zero(1);
            sup.qfrc_applied[0] = 8.0;
            for _ in 0..40 {
                w.step(0.005, &sup).expect("sup step");
            }
            assert!(
                w.qvel()[0] > 4.5 && w.qvel()[0] < 7.5,
                "8 N·m torque against 5 N·m frictionloss must accelerate with net ~3 N·m (~6 rad/s), got {}",
                w.qvel()[0]
            );
        }
    }

    #[test]
    fn static_fixture_groups_cull_independently_without_starving_adjacent_walls() {
        let model = Arc::new(
            ArticulatedModel::new(vec![Link::new(
                "cube",
                None,
                Se3::identity(),
                JointModel::free(),
                iso_inertia(1.0, 0.05),
            )])
            .expect("model"),
        );
        // Cube half_extents = [0.1, 0.1, 0.1] nestled into a 3-surface corner:
        // floor at z = 0, wall X at x = 0, wall Y at y = 0 -> cube centered at (0.099, 0.099, 0.099).
        let q0 = vec![0.099, 0.099, 0.099, 1.0, 0.0, 0.0, 0.0];
        let cfg = RoboticsWorldConfig {
            gravity_world: [0.0; 3],
            max_contacts_per_pair: 4,
            ..RoboticsWorldConfig::default()
        };
        let mut w = RoboticsWorld::new(model, q0, vec![0.0; 6], cfg).expect("w");
        // Three separate static fixtures (ungrouped): floor, wall X, wall Y.
        let floor_g = w
            .add_geom(WorldGeom::new(
                None,
                Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, -0.05)).expect("se3"),
                WorldShape::Primitive(ColliderShape::Box {
                    half_extents: [1.0, 1.0, 0.05],
                }),
                0.5,
            ))
            .expect("floor");
        let wall_x_g = w
            .add_geom(WorldGeom::new(
                None,
                Se3::from_parts(So3::identity(), Vec3::new(-0.05, 0.0, 0.5)).expect("se3"),
                WorldShape::Primitive(ColliderShape::Box {
                    half_extents: [0.05, 1.0, 1.0],
                }),
                0.5,
            ))
            .expect("wall_x");
        let wall_y_g = w
            .add_geom(WorldGeom::new(
                None,
                Se3::from_parts(So3::identity(), Vec3::new(0.0, -0.05, 0.5)).expect("se3"),
                WorldShape::Primitive(ColliderShape::Box {
                    half_extents: [1.0, 0.05, 1.0],
                }),
                0.5,
            ))
            .expect("wall_y");
        // Plus two overlapping boxes sharing fixture_group = 7 on the floor to verify grouped culling.
        w.add_geom(
            WorldGeom::new(
                None,
                Se3::from_parts(So3::identity(), Vec3::new(0.05, 0.05, -0.05)).expect("se3"),
                WorldShape::Primitive(ColliderShape::Box {
                    half_extents: [0.5, 0.5, 0.05],
                }),
                0.5,
            )
            .with_fixture_group(7),
        )
        .expect("grp box 1");
        w.add_geom(
            WorldGeom::new(
                None,
                Se3::from_parts(So3::identity(), Vec3::new(0.15, 0.15, -0.05)).expect("se3"),
                WorldShape::Primitive(ColliderShape::Box {
                    half_extents: [0.5, 0.5, 0.05],
                }),
                0.5,
            )
            .with_fixture_group(7),
        )
        .expect("grp box 2");
        w.add_geom(WorldGeom::new(
            Some(0),
            Se3::identity(),
            WorldShape::Primitive(ColliderShape::Box {
                half_extents: [0.10, 0.10, 0.10],
            }),
            0.5,
        ))
        .expect("cube");

        let rep = w.step(0.002, &WorldCommand::zero(6)).expect("corner step");
        // Every ungrouped fixture (floor, wall_x, wall_y) must retain contacts!
        assert!(w.last_contacts().iter().any(|c| c.geom_a == Some(floor_g)));
        assert!(w.last_contacts().iter().any(|c| c.geom_a == Some(wall_x_g)));
        assert!(w.last_contacts().iter().any(|c| c.geom_a == Some(wall_y_g)));
        // Grouped fixture 7's two overlapping boxes (8 raw contacts) must be culled to <= 4!
        let grp_kept = w
            .last_contacts()
            .iter()
            .filter(|c| c.geom_a == Some(3) || c.geom_a == Some(4))
            .count();
        assert!(grp_kept <= 4, "grouped fixture must cap at max_contacts_per_pair=4, got {grp_kept}");
        assert!(
            rep.contacts_culled >= 4,
            "overlapping grouped fixture boxes must report culled contacts, got {}",
            rep.contacts_culled
        );
    }

    #[test]
    fn body_gravcomp_holds_cobot_arm_and_odd_poly_damping_brakes_fast_joint() {
        // Horizontal 1-DoF cobot arm: mass 2 kg with COM at x = +0.5 m.
        // Without gravcomp, gravity torque -m*g*0.5 = -9.81 N*m accelerates the arm downward.
        // With `with_gravcomp(1.0)`, `evaluate_gravcomp` cancels gravity exactly!
        let com_inertia = SpatialInertia::new(
            2.0,
            Vec3::new(0.5, 0.0, 0.0),
            Mat3 {
                m: [0.05, 0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 0.05],
            },
        )
        .expect("inertia");
        let make_arm = |gravcomp: f64| -> RoboticsWorld {
            let link = Link::new(
                "arm",
                None,
                Se3::identity(),
                JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None).expect("rev"),
                com_inertia,
            )
            .with_gravcomp(gravcomp)
            .expect("gravcomp");
            let model = Arc::new(ArticulatedModel::new(vec![link]).expect("model"));
            RoboticsWorld::new(model, vec![0.0], vec![0.0], RoboticsWorldConfig::default())
                .expect("world")
        };

        let mut uncomp = make_arm(0.0);
        let mut comp = make_arm(1.0);
        let cmd = WorldCommand::zero(1);
        for _ in 0..80 {
            uncomp.step(0.005, &cmd).expect("uncomp step");
            comp.step(0.005, &cmd).expect("comp step");
        }
        assert!(
            uncomp.qpos()[0].abs() > 0.5,
            "uncompensated arm must droop under gravity, got q={}",
            uncomp.qpos()[0]
        );
        assert!(
            comp.qpos()[0].abs() < 1.0e-11 && comp.qvel()[0].abs() < 1.0e-11,
            "100% gravcomp arm must hold motionless at zero torque, got q={}, v={}",
            comp.qpos()[0],
            comp.qvel()[0]
        );

        // Odd-polynomial damping (`b1 * |v| + b2 * v^2`) brakes fast spinning rotor without linear damping.
        let dp_poly = JointDynamicsParams::default()
            .with_damping_poly([0.25, 0.05])
            .expect("poly");
        let rotor = Link::new(
            "rotor",
            None,
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None)
                .expect("rev")
                .with_dynamics(dp_poly)
                .expect("dyn"),
            iso_inertia(1.0, 0.1),
        );
        let mut w_poly = RoboticsWorld::new(
            Arc::new(ArticulatedModel::new(vec![rotor]).expect("model")),
            vec![0.0],
            vec![10.0],
            RoboticsWorldConfig {
                gravity_world: [0.0; 3],
                ..RoboticsWorldConfig::default()
            },
        )
        .expect("w_poly");
        for _ in 0..40 {
            w_poly.step(0.005, &cmd).expect("poly step");
        }
        assert!(
            w_poly.qvel()[0] > 0.0 && w_poly.qvel()[0] < 2.5,
            "odd-poly damping must strongly decelerate 10 rad/s rotor without sign flip, got {}",
            w_poly.qvel()[0]
        );
    }

    #[test]
    fn ball_joint_cone_limit_arrests_spherical_shoulder_in_both_lanes() {
        let max_cone = 0.5_f64;
        for (unilateral, lane) in [
            (false, RoboticsSolverLane::default()),
            (false, RoboticsSolverLane::DualScalarBox),
            (true, RoboticsSolverLane::default()),
            (true, RoboticsSolverLane::DualScalarBox),
        ] {
            let mut dp = JointDynamicsParams::default()
                .with_ball_cone_limit(max_cone)
                .expect("ball cone");
            if unilateral {
                dp = dp
                    .with_limit_policy(JointLimitPolicy::UnilateralConstraint {
                        margin: 0.0,
                        compliance: 1.0e-5,
                        restitution: 0.0,
                    })
                    .expect("unilateral policy");
            }
            let link = Link::new(
                "shoulder",
                None,
                Se3::identity(),
                JointModel::ball().with_dynamics(dp).expect("dyn"),
                iso_inertia(1.0, 0.05),
            );
            let model = Arc::new(ArticulatedModel::new(vec![link]).expect("model"));
            let cfg = RoboticsWorldConfig {
                gravity_world: [0.0; 3],
                solver_lane: lane,
                ..RoboticsWorldConfig::default()
            };
            let mut w = RoboticsWorld::new(
                model,
                vec![1.0, 0.0, 0.0, 0.0],
                vec![0.0; 3],
                cfg,
            )
            .expect("w");

            // Apply sustained torque twisting about X+Y well past 0.5 rad cone.
            let mut cmd = WorldCommand::zero(3);
            cmd.qfrc_applied = vec![2.5, 1.5, 0.0];
            for _ in 0..160 {
                w.step(0.005, &cmd).expect("ball step");
            }
            let rot = So3::try_from_quat(Quat {
                w: w.qpos()[0],
                x: w.qpos()[1],
                y: w.qpos()[2],
                z: w.qpos()[3],
            })
            .expect("quat");
            let th = rot.log().angular;
            let angle = det::sqrt(th.x * th.x + th.y * th.y + th.z * th.z);
            if unilateral {
                assert!(
                    angle > 0.45 && angle < 0.65,
                    "unilateral ball cone limit ({max_cone} rad) must arrest shoulder in {lane:?}, got angle={angle}"
                );
            } else {
                assert!(
                    angle > 0.48 && angle <= max_cone + 1.0e-9,
                    "strict ball cone limit ({max_cone} rad) must hold shoulder <= {max_cone} in {lane:?}, got angle={angle}"
                );
            }
        }
    }

    #[test]
    fn equality_constraints_couple_parallel_jaw_gripper_and_toggle_active_in_both_lanes() {
        for lane in [
            RoboticsSolverLane::default(),
            RoboticsSolverLane::DualScalarBox,
        ] {
            // Two independent prismatic finger trees coupled by JointPoly: q_right = -q_left.
            let left = Link::new(
                "left_jaw",
                None,
                Se3::identity(),
                JointModel::prismatic(Vec3::new(1.0, 0.0, 0.0), None).expect("p"),
                iso_inertia(1.0, 0.05),
            );
            let right = Link::new(
                "right_jaw",
                None,
                Se3::identity(),
                JointModel::prismatic(Vec3::new(1.0, 0.0, 0.0), None).expect("p"),
                iso_inertia(1.0, 0.05),
            );
            let model = Arc::new(ArticulatedModel::new(vec![left, right]).expect("model"));
            let cfg = RoboticsWorldConfig {
                gravity_world: [0.0; 3],
                solver_lane: lane,
                ..RoboticsWorldConfig::default()
            };
            let mut w = RoboticsWorld::new(model, vec![0.0, 0.0], vec![0.0, 0.0], cfg).expect("w");
            let eq_idx = w
                .add_equality(EqualityConstraint::JointPoly {
                    link_a: 1,
                    link_b: Some(0),
                    coeffs: [0.0, -1.0, 0.0, 0.0, 0.0],
                    ref0: 0.0,
                    ref1: 0.0,
                })
                .expect("add_equality");
            assert_eq!(w.equality_count(), 1);

            // Drive ONLY the left jaw; equality constraint must pull right jaw equally opposite.
            let mut cmd = WorldCommand::zero(2);
            cmd.qfrc_applied[0] = 6.0;
            for _ in 0..80 {
                w.step(0.005, &cmd).expect("coupled step");
            }
            let ql = w.qpos()[0];
            let qr = w.qpos()[1];
            assert!(
                ql > 0.15 && (ql + qr).abs() < 0.015,
                "JointPoly must mirror right_jaw = -left_jaw in {lane:?}: ql={ql}, qr={qr}"
            );
            assert_eq!(
                w.last_islands().len(),
                1,
                "active cross-tree equality must merge both finger trees into 1 island"
            );

            // Deactivate equality constraint at runtime: left jaw accelerates freely, right stops coupling.
            w.set_equality_active(eq_idx, false).expect("deactivate");
            let vr_before = w.qvel()[1];
            cmd.qfrc_applied[0] = 10.0;
            for _ in 0..40 {
                w.step(0.005, &cmd).expect("decoupled step");
            }
            assert!(
                (w.qvel()[1] - vr_before).abs() < 1.0e-9,
                "deactivated equality must leave unactuated right jaw velocity unchanged in {lane:?}: before={vr_before}, after={}",
                w.qvel()[1]
            );
        }

        // Nonholonomic BodyPointNoSlip (skate/wheel lateral no-slip along local Y while free along X).
        let skate = Link::new(
            "skate",
            None,
            Se3::identity(),
            JointModel::free(),
            iso_inertia(2.0, 0.1),
        );
        let mut ws = RoboticsWorld::new(
            Arc::new(ArticulatedModel::new(vec![skate]).expect("model")),
            vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            vec![2.0, 3.0, 0.0, 0.0, 0.0, 0.0],
            RoboticsWorldConfig {
                gravity_world: [0.0; 3],
                ..RoboticsWorldConfig::default()
            },
        )
        .expect("ws");
        ws.add_equality(EqualityConstraint::BodyPointNoSlip {
            link: 0,
            point_local: Vec3::new(0.0, 0.0, 0.0),
            direction_local: Vec3::new(0.0, 1.0, 0.0),
            target_velocity: 0.0,
        })
        .expect("noslip");
        let z = WorldCommand::zero(6);
        for _ in 0..50 {
            ws.step(0.005, &z).expect("skate step");
        }
        assert!(
            ws.qvel()[0] > 1.95 && ws.qvel()[1].abs() < 0.05,
            "BodyPointNoSlip must arrest lateral vy while preserving forward vx=2.0: vx={}, vy={}",
            ws.qvel()[0],
            ws.qvel()[1]
        );
    }

    #[test]
    fn fixed_and_spatial_tendons_enforce_pull_only_cable_limits_and_frictionloss() {
        // 1. Spatial PullOnlyDampedCable from world (0,0,0) to a prismatic slider along +X.
        let slider = Link::new(
            "slider",
            None,
            Se3::identity(),
            JointModel::prismatic(Vec3::new(1.0, 0.0, 0.0), None).expect("p"),
            iso_inertia(1.0, 0.05),
        );
        let model = Arc::new(ArticulatedModel::new(vec![slider]).expect("model"));
        let cfg = RoboticsWorldConfig {
            gravity_world: [0.0; 3],
            ..RoboticsWorldConfig::default()
        };

        // Start slack at x = 0.3 m (rest_length = 0.5 m): cable must exert ZERO force!
        let mut w_slack = RoboticsWorld::new(Arc::clone(&model), vec![0.3], vec![0.0], cfg.clone())
            .expect("w_slack");
        let mut cable = TendonSpec::spatial(
            "tether",
            vec![
                SpatialPathItem::Site(SiteAttachment::world([0.0, 0.0, 0.0])),
                SpatialPathItem::Site(SiteAttachment::on_link(0, [0.0, 0.0, 0.0])),
            ],
        );
        cable.spring = TendonSpringLaw::PullOnlyDampedCable {
            rest_length: 0.5,
            stiffness: 200.0,
            damping: 8.0,
        };
        cable.limits = Some(TendonLimits { range: [0.0, 0.75] });
        w_slack.add_tendon(cable.clone()).expect("add cable");
        assert_eq!(w_slack.tendon_count(), 1);
        assert!((w_slack.last_tendon_lengths()[0] - 0.3).abs() < 1.0e-12);

        let zero_cmd = WorldCommand::zero(1);
        for _ in 0..40 {
            w_slack.step(0.005, &zero_cmd).expect("slack step");
        }
        assert!(
            (w_slack.qpos()[0] - 0.3).abs() < 1.0e-12,
            "slack pull-only cable must exert exact zero force, got x={}",
            w_slack.qpos()[0]
        );

        // Drive hard outward past max limit 0.75 m: tendon limit must arrest slider near 0.75 m!
        let mut pull_cmd = WorldCommand::zero(1);
        pull_cmd.qfrc_applied[0] = 120.0;
        for _ in 0..150 {
            w_slack.step(0.005, &pull_cmd).expect("pull step");
        }
        assert!(
            w_slack.qpos()[0] > 0.68 && w_slack.qpos()[0] < 0.80,
            "tendon upper limit 0.75 m must arrest 120 N outward pull, got x={}, L={}",
            w_slack.qpos()[0],
            w_slack.last_tendon_lengths()[0]
        );
        assert!(
            (w_slack.last_tendon_lengths()[0] - w_slack.qpos()[0]).abs() < 1.0e-10,
            "last_tendon_lengths must stay synced with post-step qpos"
        );

        // Release outward force: stretched cable must retract slider back toward rest_length = 0.5 m.
        for _ in 0..120 {
            w_slack.step(0.005, &zero_cmd).expect("retract step");
        }
        assert!(
            w_slack.qpos()[0] < 0.55,
            "pull-only cable must retract slider back toward rest length 0.5 m, got x={}",
            w_slack.qpos()[0]
        );

        // 2. Fixed tendon dry `frictionloss = 4.0 N` holds under 2.5 N and breaks away under 7.0 N.
        let mut w_fl =
            RoboticsWorld::new(Arc::clone(&model), vec![0.0], vec![0.0], cfg).expect("w_fl");
        let mut fl_spec = TendonSpec::fixed("brake_tendon", vec![(0, 1.0)]);
        fl_spec.frictionloss = 4.0;
        w_fl.add_tendon(fl_spec).expect("add fl tendon");

        let mut sub_cmd = WorldCommand::zero(1);
        sub_cmd.qfrc_applied[0] = 2.5;
        for _ in 0..40 {
            w_fl.step(0.005, &sub_cmd).expect("sub step");
        }
        assert!(
            w_fl.qvel()[0].abs() < 0.02,
            "tendon frictionloss=4 N must hold 2.5 N load, got v={}",
            w_fl.qvel()[0]
        );

        let mut sup_cmd = WorldCommand::zero(1);
        sup_cmd.qfrc_applied[0] = 7.0;
        for _ in 0..40 {
            w_fl.step(0.005, &sup_cmd).expect("sup step");
        }
        assert!(
            w_fl.qvel()[0] > 0.4,
            "7 N load must break away past 4 N tendon frictionloss, got v={}",
            w_fl.qvel()[0]
        );

        // 3. Live nonzero tendon armature: adds reflected inertia a * c^2 into M and Mtilde.
        let mut arm_spec = TendonSpec::fixed("pulley_armature", vec![(0, 2.0)]);
        arm_spec.armature = 1.5; // reflected inertia = 1.5 * 2^2 = 6.0 kg on m=1.0 -> M_eff=7.0 kg
        let mut w_arm = RoboticsWorld::new(
            Arc::clone(&model),
            vec![0.0],
            vec![0.0],
            RoboticsWorldConfig {
                gravity_world: [0.0, 0.0, 0.0],
                ..RoboticsWorldConfig::default()
            },
        )
        .expect("arm world");
        w_arm.add_tendon(arm_spec).expect("add tendon with armature");
        let mut arm_cmd = WorldCommand::zero(1);
        arm_cmd.qfrc_applied[0] = 14.0;
        w_arm.step(0.01, &arm_cmd).expect("step with tendon armature");
        // Exact analytical a = 14.0 / (1.0 + 1.5 * 4.0) = 2.0 m/s^2 -> v = 0.02 m/s.
        assert!(
            (w_arm.qvel()[0] - 0.02).abs() <= 1.0e-12,
            "reflected tendon armature acceleration mismatch: got v={}, expected 0.02",
            w_arm.qvel()[0]
        );
        let audit = w_arm
            .check_fwdinv(0.01, &arm_cmd, 1.0e-11)
            .expect("fwdinv with tendon armature");
        assert!(
            audit.receipt.passed,
            "fwdinv must pass with tendon armature: linf_abs={}",
            audit.receipt.linf_abs_err
        );
    }

    #[test]
    fn sensors_and_robotics_sensor_bank_read_live_contact_forces_and_tendon_positions() {
        use fs_mbd::sensors::{RoboticsSensorKind as MbdSensorKind, SiteShape, SiteSpec};
        use fs_scenario::sensor::robotics::{
            RoboticsSensorKind as ScenSensorKind, RoboticsSensorSpec, SensorHistoryInterp,
            SensorNoiseModel, SensorSamplingSpec,
        };

        // 2 kg box resting on static floor at z = 0 with a spatial tether to (0, 0, 1.0).
        let box_link = Link::new(
            "sensor_box",
            None,
            Se3::identity(),
            JointModel::free(),
            iso_inertia(2.0, 0.04),
        );
        let model = Arc::new(ArticulatedModel::new(vec![box_link]).expect("model"));
        let mut w = RoboticsWorld::new(
            model,
            vec![0.0, 0.0, 0.10, 1.0, 0.0, 0.0, 0.0],
            vec![0.0; 6],
            RoboticsWorldConfig::default(),
        )
        .expect("w");
        w.add_geom(WorldGeom::new(
            None,
            Se3::identity(),
            WorldShape::Primitive(ColliderShape::Plane),
            0.6,
        ))
        .expect("floor");
        w.add_geom(WorldGeom::new(
            Some(0),
            Se3::identity(),
            WorldShape::Primitive(ColliderShape::Box {
                half_extents: [0.10, 0.10, 0.10],
            }),
            0.6,
        ))
        .expect("box");
        let tether = TendonSpec::spatial(
            "overhead_tether",
            vec![
                SpatialPathItem::Site(SiteAttachment::world([0.0, 0.0, 1.0])),
                SpatialPathItem::Site(SiteAttachment::on_link(0, [0.0, 0.0, 0.0])),
            ],
        );
        w.add_tendon(tether).expect("tether");

        // Touch site enveloping the bottom face of the box (`body = Some(0)`).
        let scene = SensorScene {
            sites: vec![SiteSpec {
                body: Some(0),
                local_pose: Se3::identity(),
                shape: SiteShape::Box {
                    half_extents: [0.15, 0.15, 0.15],
                },
            }],
            ..SensorScene::default()
        };
        let bindings = vec![
            SensorBinding {
                offset: 0,
                kind: MbdSensorKind::TendonPos { tendon: 0 },
                cutoff: None,
            },
            SensorBinding {
                offset: 1,
                kind: MbdSensorKind::Touch { site: 0 },
                cutoff: None,
            },
        ];

        // Configure RoboticsSensorBank with a 10 ms delayed Touch channel and outer-only Gaussian noise.
        let bank_specs = vec![
            RoboticsSensorSpec::new(1, "tether_len", ScenSensorKind::TendonPos { tendon: 0 }),
            RoboticsSensorSpec::new(2, "foot_touch", ScenSensorKind::Touch { site: 0 })
                .with_sampling(SensorSamplingSpec {
                    capacity: 32,
                    delay_s: 0.010,
                    interval_s: 0.005,
                    phase_s: 0.0,
                    interp: SensorHistoryInterp::ZeroOrderHold,
                })
                .with_noise(
                    SensorNoiseModel::Gaussian {
                        std_dev: 0.5,
                        bias: 0.0,
                    },
                    "synthetic-test-only",
                ),
        ];
        let mut bank =
            RoboticsSensorBank::new(bank_specs, 0.0, &[w.last_tendon_lengths()[0], 0.0])
                .expect("bank");

        let zero_cmd = WorldCommand::zero(6);
        for _ in 0..80 {
            w.step(0.005, &zero_cmd).expect("settle step");
            w.record_sensor_bank(&scene, &bindings, &mut bank)
                .expect("record bank");
        }

        // Direct `evaluate_sensors` readback: TendonPos matches ~0.90 m, Touch reads box weight ~19.62 N.
        let mut direct = [0.0_f64; 2];
        w.evaluate_sensors(&scene, &bindings, SensorStage::Pos, &mut direct)
            .expect("pos stage");
        w.evaluate_sensors(&scene, &bindings, SensorStage::Acc, &mut direct)
            .expect("acc stage");
        let expected_weight = 2.0 * 9.81;
        assert!(
            (direct[0] - w.last_tendon_lengths()[0]).abs() < 1.0e-12
                && (direct[0] - 0.90).abs() < 0.02,
            "TendonPos sensor must match live tether length ~0.90 m, got {}",
            direct[0]
        );
        assert!(
            (direct[1] - expected_weight).abs() < 1.0,
            "Touch sensor must read live floor contact weight ~{expected_weight} N, got {}",
            direct[1]
        );

        // RoboticsSensorBank delayed noiseless readout must match settled values (noise purity!).
        let mut delayed = [0.0_f64; 2];
        bank.read_delayed(w.time_s(), &mut delayed)
            .expect("read_delayed");
        assert!(
            (delayed[0] - direct[0]).abs() < 1.0e-12,
            "instantaneous TendonPos channel must match raw readout"
        );
        assert!(
            (delayed[1] - expected_weight).abs() < 1.0,
            "delayed Touch channel in RoboticsSensorBank must hold ~{expected_weight} N, got {}",
            delayed[1]
        );
        assert!(
            bank.sample_count(1).expect("count") >= 80,
            "5 ms periodic Touch sensor must commit every 5 ms step"
        );
    }

    #[test]
    fn tendon_poly_equality_couples_two_robot_finger_trees_in_both_lanes() {
        for lane in [
            RoboticsSolverLane::default(),
            RoboticsSolverLane::DualScalarBox,
        ] {
            let f0 = Link::new(
                "finger_a",
                None,
                Se3::identity(),
                JointModel::prismatic(Vec3::new(1.0, 0.0, 0.0), None).expect("p"),
                iso_inertia(1.0, 0.05),
            );
            let f1 = Link::new(
                "finger_b",
                None,
                Se3::identity(),
                JointModel::prismatic(Vec3::new(1.0, 0.0, 0.0), None).expect("p"),
                iso_inertia(1.0, 0.05),
            );
            let model = Arc::new(ArticulatedModel::new(vec![f0, f1]).expect("model"));
            let cfg = RoboticsWorldConfig {
                gravity_world: [0.0; 3],
                solver_lane: lane,
                ..RoboticsWorldConfig::default()
            };
            let mut w = RoboticsWorld::new(model, vec![0.0, 0.0], vec![0.0, 0.0], cfg).expect("w");

            // TendonPoly: L_b = 0.5 * q1 coupled to L_a = 1.0 * q0 => 0.5*q1 = q0 => q1 = 2*q0.
            let eq_idx = w
                .add_equality(EqualityConstraint::TendonPoly {
                    tendon_a: Box::new(TendonSpec::fixed("t_b", vec![(1, 0.5)])),
                    tendon_b: Some(Box::new(TendonSpec::fixed("t_a", vec![(0, 1.0)]))),
                    coeffs: [0.0, 1.0, 0.0, 0.0, 0.0],
                    ref0: 0.0,
                    ref1: 0.0,
                })
                .expect("add TendonPoly");

            let mut cmd = WorldCommand::zero(2);
            cmd.qfrc_applied[0] = 6.0;
            for _ in 0..80 {
                w.step(0.005, &cmd).expect("step");
            }
            let q0 = w.qpos()[0];
            let q1 = w.qpos()[1];
            assert!(
                q0 > 0.08 && (0.5 * q1 - q0).abs() < 0.015,
                "TendonPoly must enforce 0.5*q1 = q0 in {lane:?}: q0={q0}, q1={q1}"
            );
            assert_eq!(
                w.last_islands().len(),
                1,
                "cross-tree TendonPoly must merge both trees into 1 island"
            );

            w.set_equality_active(eq_idx, false).expect("deactivate");
            let v1_before = w.qvel()[1];
            for _ in 0..30 {
                w.step(0.005, &cmd).expect("decoupled step");
            }
            assert!(
                (w.qvel()[1] - v1_before).abs() < 1.0e-9,
                "deactivated TendonPoly must leave unactuated finger_b velocity unchanged in {lane:?}"
            );
        }
    }

    #[test]
    fn polynomial_joint_stiffness_and_elastic_plastic_yield_wire_through_robotics_world() {
        // 1. Pure cubic hardening spring (k0 = 0, k2 = 200) drives exact initial torque -k2 * x^3.
        let cubic_joint = JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None)
            .expect("rev")
            .with_stiffness_poly([0.0, 200.0])
            .expect("stiffness_poly");
        let inertia_z = 0.5_f64;
        let model_poly = Arc::new(
            ArticulatedModel::new(vec![Link::new(
                "cubic_arm",
                None,
                Se3::identity(),
                cubic_joint,
                iso_inertia(1.0, inertia_z),
            )])
            .expect("model_poly"),
        );
        let cfg = RoboticsWorldConfig {
            gravity_world: [0.0; 3],
            ..RoboticsWorldConfig::default()
        };
        let x0 = 0.5_f64;
        let dt = 1.0e-4;
        let mut w_poly = RoboticsWorld::new(model_poly, vec![x0], vec![0.0], cfg).expect("w_poly");
        let cmd1 = WorldCommand::zero(1);
        w_poly.step(dt, &cmd1).expect("poly step");
        // Expected torque = -200 * 0.5^3 = -25 N*m -> a0 = -50 rad/s^2 (with tiny implicit tangent term).
        let a_obs = w_poly.qvel()[0] / dt;
        let a_expected = -200.0 * x0 * x0 * x0 / inertia_z;
        assert!(
            (a_obs - a_expected).abs() < 0.05 * a_expected.abs(),
            "cubic stiffness_poly accel mismatch: observed={a_obs}, expected={a_expected}"
        );
        assert!(w_poly.joint_plastic().is_empty());
        assert!(w_poly.last_joint_plastic_return().is_none());

        // 2. Elastic-plastic Revolute + Ball joints: preview stays rollback-pure, commit yields
        //    onto the yield surface and preserves permanent plastic offset after unloading.
        let plastic_rev = JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None)
            .expect("rev")
            .with_stiffness(100.0)
            .expect("k")
            .with_damping(2.0)
            .expect("d")
            .with_spring_yield(0.20)
            .expect("yield");
        let plastic_ball = JointModel::ball()
            .with_stiffness(80.0)
            .expect("k")
            .with_damping(1.5)
            .expect("d")
            .with_spring_yield(0.15)
            .expect("yield");
        let model_pl = Arc::new(
            ArticulatedModel::new(vec![
                Link::new(
                    "pl_rev",
                    None,
                    Se3::identity(),
                    plastic_rev,
                    iso_inertia(1.0, 0.2),
                ),
                Link::new(
                    "pl_ball",
                    None,
                    Se3::identity(),
                    plastic_ball,
                    iso_inertia(1.0, 0.2),
                ),
            ])
            .expect("model_pl"),
        );
        let q_ball_init = fs_ga::So3::exp(fs_ga::So3Tangent {
            angular: Vec3::new(0.40, 0.0, 0.0),
        })
        .expect("exp");
        let qb = *q_ball_init.as_quat();
        let mut w_pl = RoboticsWorld::new(
            model_pl,
            vec![0.50, qb.w, qb.x, qb.y, qb.z],
            vec![0.0, 0.0, 0.0, 0.0],
            cfg,
        )
        .expect("w_pl");
        assert_eq!(w_pl.joint_plastic().len(), 5); // 1 scalar + 4 quat

        // preview_substep MUST NOT mutate joint_plastic or last_joint_plastic_return.
        let jp_before = w_pl.joint_plastic().as_slice().to_vec();
        let cmd4 = WorldCommand::zero(4);
        let _prep = w_pl.prepare_substep(0.002, &cmd4).expect("prepare");
        let _preview = w_pl.preview_substep(&[]).expect("preview");
        assert_eq!(w_pl.joint_plastic().as_slice(), jp_before.as_slice());
        assert!(w_pl.last_joint_plastic_return().is_none());

        // finish_substep commits return mapping onto both scalar (0.20) and ball (0.15) yield surfaces.
        w_pl.finish_substep(&[]).expect("finish");
        let jp_rec = w_pl
            .last_joint_plastic_return()
            .expect("plastic return receipt recorded");
        assert_eq!(jp_rec.yielded_joints, 2);
        assert!(jp_rec.plastic_dissipated_j > 0.0);
        let rev_ref = w_pl.joint_plastic().scalar_spring_ref(0).expect("rev ref");
        assert!(
            rev_ref > 0.25 && (w_pl.qpos()[0] - rev_ref).abs() <= 0.20 + 1.0e-9,
            "revolute plastic ref must shift onto yield surface: q={}, ref={rev_ref}",
            w_pl.qpos()[0]
        );
        let ball_ref = w_pl.joint_plastic().ball_spring_ref_quat(1).expect("ball ref");
        assert!(
            ball_ref.x.abs() > 0.05,
            "ball plastic quaternion ref must rotate toward deformed pose: {ball_ref:?}"
        );

        // Atomic validation rejects wrong length / non-unit quaternion without mutating state.
        let snap = w_pl.joint_plastic().as_slice().to_vec();
        assert!(w_pl.set_joint_plastic_slice(&[0.0, 1.0]).is_err());
        assert!(w_pl.set_joint_plastic_slice(&[0.0, 0.0, 0.0, 0.0, 0.0]).is_err());
        assert_eq!(w_pl.joint_plastic().as_slice(), snap.as_slice());
        w_pl.set_joint_plastic_slice(&snap).expect("valid restore");
        assert!(w_pl.last_joint_plastic_return().is_none());
    }

    #[test]
    fn live_sensor_feeds_and_build_sensor_scene_work_across_both_solver_lanes() {
        use fs_mbd::articulated::JointLimits;
        use fs_mbd::sensors::{RoboticsSensorKind, SensorBinding, SiteShape, SiteSpec};

        for lane in [
            RoboticsSolverLane::default(),
            RoboticsSolverLane::DualScalarBox,
        ] {
            // Link 0: prismatic slider with upper limit 0.05 and a coupled tendon limit + equality.
            // Link 1: prismatic follower coupled to Link 0 via JointPoly equality.
            let j0 = JointModel::prismatic(
                Vec3::new(0.0, 0.0, 1.0),
                Some(JointLimits::new(-0.5, 0.05, 100.0, 500.0).expect("lim")),
            )
            .expect("p0");
            let j1 = JointModel::prismatic(Vec3::new(0.0, 0.0, 1.0), None).expect("p1");
            let model = Arc::new(
                ArticulatedModel::new(vec![
                    Link::new("slider_a", None, Se3::identity(), j0, iso_inertia(1.0, 0.05)),
                    Link::new("slider_b", None, Se3::identity(), j1, iso_inertia(1.0, 0.05)),
                ])
                .expect("model"),
            );
            let cfg = RoboticsWorldConfig {
                gravity_world: [0.0; 3],
                magnetic_world: [0.0, 2.0e-5, -4.0e-5],
                solver_lane: lane,
                ..RoboticsWorldConfig::default()
            };
            let mut w =
                RoboticsWorld::new(model, vec![0.050, 0.050], vec![0.0, 0.0], cfg).expect("w");

            // Register floor plane at z = -0.50 and sphere on link 0 -> build_sensor_scene maps both.
            let floor_gid = w
                .add_geom(WorldGeom::new(
                    None,
                    Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, -0.50)).expect("se3"),
                    WorldShape::Primitive(ColliderShape::Plane),
                    0.5,
                ))
                .expect("floor");
            let ball_gid = w
                .add_geom(WorldGeom::new(
                    Some(0),
                    Se3::identity(),
                    WorldShape::Primitive(ColliderShape::Sphere { radius: 0.05 }),
                    0.5,
                ))
                .expect("ball");

            // Equality coupling q1 = q0 + Tendon with upper limit 0.050 on link 1.
            let eq_idx = w
                .add_equality(EqualityConstraint::JointPoly {
                    link_a: 1,
                    link_b: Some(0),
                    coeffs: [0.0, 1.0, 0.0, 0.0, 0.0],
                    ref0: 0.0,
                    ref1: 0.0,
                })
                .expect("eq");
            let mut tspec = TendonSpec::fixed("t_lim", vec![(1, 1.0)]);
            tspec.limits = Some(TendonLimits {
                range: [-0.5, 0.050],
            });
            w.add_tendon(tspec).expect("tendon");

            // Drive both sliders upward (+Z) via actuator force + PD stiffness so link 0 presses
            // into its joint upper limit (0.050) and link 1 presses into the tendon upper limit
            // (0.050) while the JointPoly equality shares load across both trees.
            let mut cmd = WorldCommand::zero(2);
            cmd.qfrc_act_other[0] = 35.0;
            cmd.qfrc_act_other[1] = 15.0;
            cmd.act_stiffness[0] = 20.0;
            cmd.act_displacement[0] = -0.10; // target above current -> +2 N extra
            for _ in 0..8 {
                w.step(0.002, &cmd).expect("step");
            }

            assert!(w.last_qfrc_actuator()[0] > 30.0);
            assert_eq!(w.last_eq_multipliers().len(), 1);
            assert!(
                w.last_eq_multipliers()[0].abs() > 1.0e-3,
                "active JointPoly equality must carry nonzero multiplier in {lane:?}: {:?}",
                w.last_eq_multipliers()
            );
            assert!(
                w.last_joint_limit_forces()[0] > 0.0,
                "upper joint limit must carry positive reaction force in {lane:?}"
            );
            assert!(
                w.last_tendon_limit_forces()[0] > 0.0,
                "upper tendon limit must carry positive reaction force in {lane:?}"
            );

            // Build SensorScene straight from live RoboticsWorld geoms + one downward rangefinder site.
            // Site local +Z points along world -Z (180 deg about X) so rangefinder hits floor at z=-0.50.
            let site_down = SiteSpec {
                body: Some(0),
                local_pose: Se3::from_parts(
                    So3::exp(fs_ga::So3Tangent {
                        angular: Vec3::new(core::f64::consts::PI, 0.0, 0.0),
                    })
                    .expect("rot"),
                    Vec3::new(0.0, 0.0, 0.0),
                )
                .expect("site pose"),
                shape: SiteShape::Sphere { radius: 0.01 },
            };
            let (scene, gmap) = w.build_sensor_scene(vec![site_down], vec![]);
            assert_eq!(gmap.len(), 2);
            assert_eq!(gmap[floor_gid], Some(0));
            assert_eq!(gmap[ball_gid], Some(1));

            let bindings = [
                SensorBinding::new(RoboticsSensorKind::Rangefinder { site: 0 }, Some(5.0), 0),
                SensorBinding::new(RoboticsSensorKind::JointActFrc { link: 0 }, None, 1),
                SensorBinding::new(RoboticsSensorKind::JointLimitPos { link: 0 }, None, 2),
                SensorBinding::new(RoboticsSensorKind::JointLimitFrc { link: 0 }, None, 3),
                SensorBinding::new(RoboticsSensorKind::TendonLimitPos { tendon: 0 }, None, 4),
                SensorBinding::new(RoboticsSensorKind::TendonLimitFrc { tendon: 0 }, None, 5),
                SensorBinding::new(RoboticsSensorKind::Magnetometer { site: 0 }, None, 6),
                SensorBinding::new(RoboticsSensorKind::Force { site: 0 }, None, 9),
            ];
            let mut out = vec![0.0; 12];
            for stage in [SensorStage::Pos, SensorStage::Vel, SensorStage::Acc] {
                w.evaluate_sensors(&scene, &bindings, stage, &mut out)
                    .expect("eval stage");
            }
            let expected_rf = w.qpos()[0] - (-0.50);
            assert!(
                (out[0] - expected_rf).abs() < 1.0e-9,
                "Rangefinder against build_sensor_scene floor mismatch: got {}, expected {expected_rf}",
                out[0]
            );
            assert!(out[1] > 30.0, "JointActFrc must report live actuator force: {}", out[1]);
            assert!(out[2] < 0.0, "JointLimitPos must report active negative margin: {}", out[2]);
            assert!(out[3] > 0.0, "JointLimitFrc must report positive limit force: {}", out[3]);
            assert!(out[4] < 0.0, "TendonLimitPos must report active negative margin: {}", out[4]);
            assert!(out[5] > 0.0, "TendonLimitFrc must report positive limit force: {}", out[5]);
            // Site is rotated 180 deg around X -> (Bx, -By, -Bz) = (0, -2e-5, +4e-5).
            assert!((out[6] - 0.0).abs() < 1.0e-12);
            assert!((out[7] - (-2.0e-5)).abs() < 1.0e-12);
            assert!((out[8] - 4.0e-5).abs() < 1.0e-12);
            // Force sensor must be finite and reflect equality load cleanly.
            assert!(out[9].is_finite() && out[10].is_finite() && out[11].is_finite());

            // Toggling equality off between steps must NOT trigger stale multiplier length error.
            w.set_equality_active(eq_idx, false).expect("deactivate");
            assert!(w.last_eq_multipliers().is_empty());
            w.evaluate_sensors(&scene, &bindings, SensorStage::Pos, &mut out)
                .expect("pos after eq toggle");
            w.evaluate_sensors(&scene, &bindings, SensorStage::Vel, &mut out)
                .expect("vel after eq toggle");
            w.evaluate_sensors(&scene, &bindings, SensorStage::Acc, &mut out)
                .expect("acc after eq toggle");
        }
    }

    #[test]
    fn primal_warmstart_accelerates_resting_contact_stack_and_keeps_preview_rollback_pure() {
        let model = Arc::new(
            ArticulatedModel::new(vec![
                Link::new(
                    "lower",
                    None,
                    Se3::identity(),
                    JointModel::free(),
                    iso_inertia(2.0, 0.032),
                ),
                Link::new(
                    "upper",
                    None,
                    Se3::identity(),
                    JointModel::free(),
                    iso_inertia(1.5, 0.024),
                ),
            ])
            .expect("model"),
        );
        let radius = 0.20;
        let qpos0 = vec![
            0.0, 0.0, radius - 0.002, 1.0, 0.0, 0.0, 0.0, // lower sphere resting on floor
            0.0, 0.0, 3.0 * radius - 0.004, 1.0, 0.0, 0.0, 0.0, // upper sphere resting on lower
        ];
        let qvel0 = vec![
            0.15, 0.0, 0.0, 0.0, 0.0, 0.0, // gentle tangential slide
            0.05, -0.05, 0.0, 0.0, 0.0, 0.0,
        ];
        let build_world = |enable_primal_warmstart: bool| {
            let cfg = RoboticsWorldConfig {
                enable_primal_warmstart,
                solver_lane: RoboticsSolverLane::PrimalCoupledCones {
                    encoding: ConeEncoding::Elliptic,
                    solver: PrimalSolverConfig {
                        tolerance: 1.0e-12,
                        ..PrimalSolverConfig::default()
                    },
                },
                ..RoboticsWorldConfig::default()
            };
            let mut w =
                RoboticsWorld::new(Arc::clone(&model), qpos0.clone(), qvel0.clone(), cfg)
                    .expect("world");
            w.add_geom(WorldGeom::new(
                None,
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Plane),
                0.7,
            ))
            .expect("floor");
            for li in 0..2 {
                w.add_geom(WorldGeom::new(
                    Some(li),
                    Se3::identity(),
                    WorldShape::Primitive(ColliderShape::Sphere { radius }),
                    0.7,
                ))
                .expect("sphere");
            }
            w
        };

        let mut w_warm = build_world(true);
        let mut w_cold = build_world(false);
        let cmd = WorldCommand::zero(model.dof_count());
        let dt = 0.004;

        // Before step 0 is committed, preview_substep must not flip has_committed_step
        // and must match finish_substep bit-identically.
        w_warm.prepare_substep(dt, &cmd).expect("prep 0");
        let (q_prev, v_prev, rep_prev) = w_warm.preview_substep(&[]).expect("preview 0");
        assert!(!w_warm.has_committed_step);
        assert!(
            !rep_prev
                .primal_solution
                .as_ref()
                .expect("primal sol")
                .receipt
                .warmstart_accepted
        );
        let rep0 = w_warm.finish_substep(&[]).expect("finish 0");
        assert!(w_warm.has_committed_step);
        for (&a, &b) in q_prev.iter().zip(w_warm.qpos().iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (&a, &b) in v_prev.iter().zip(w_warm.qvel().iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        let rep0_cold = w_cold.step(dt, &cmd).expect("cold 0");
        assert_eq!(
            rep0.primal_solution.as_ref().unwrap().receipt.inner_iterations,
            rep0_cold.primal_solution.as_ref().unwrap().receipt.inner_iterations
        );

        let mut warm_iters = 0_usize;
        let mut cold_iters = 0_usize;
        let mut warm_accepts = 0_usize;
        for _ in 0..25 {
            let rw = w_warm.step(dt, &cmd).expect("warm step");
            let rc = w_cold.step(dt, &cmd).expect("cold step");
            let sw = rw.primal_solution.as_ref().expect("warm sol");
            let sc = rc.primal_solution.as_ref().expect("cold sol");
            assert!(sw.receipt.converged && sc.receipt.converged);
            assert!(!sc.receipt.warmstart_accepted);
            if sw.receipt.warmstart_accepted {
                warm_accepts += 1;
            }
            warm_iters += sw.receipt.inner_iterations;
            cold_iters += sc.receipt.inner_iterations;
        }
        assert!(
            warm_accepts >= 15,
            "expected cost-guarded warmstart acceptance on resting stack: {warm_accepts}/25"
        );
        assert!(
            warm_iters < cold_iters,
            "warmstart total iterations ({warm_iters}) should beat cold ({cold_iters})"
        );
        for (&a, &b) in w_warm.qpos().iter().zip(w_cold.qpos().iter()) {
            assert!((a - b).abs() <= 1.0e-8, "qpos drift warm vs cold: {a} vs {b}");
        }
        for (&a, &b) in w_warm.qvel().iter().zip(w_cold.qvel().iter()) {
            assert!((a - b).abs() <= 1.0e-7, "qvel drift warm vs cold: {a} vs {b}");
        }
        // Preview after committed steps must still match finish_substep 0-ULP bit-identically.
        w_warm.prepare_substep(dt, &cmd).expect("prep post");
        let (qp2, vp2, _) = w_warm.preview_substep(&[]).expect("preview post");
        let _ = w_warm.finish_substep(&[]).expect("finish post");
        for (&a, &b) in qp2.iter().zip(w_warm.qpos().iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (&a, &b) in vp2.iter().zip(w_warm.qvel().iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn checkpoint_restore_is_bit_exact_and_reset_state_is_atomic_across_contacts_plasticity_and_equalities() {
        let dp = JointDynamicsParams::default()
            .with_stiffness(20.0)
            .expect("stiff")
            .with_spring_yield(0.05)
            .expect("yield");
        let model = Arc::new(
            ArticulatedModel::new(vec![
                Link::new(
                    "ball",
                    None,
                    Se3::identity(),
                    JointModel::free(),
                    iso_inertia(1.5, 0.02),
                ),
                Link::new(
                    "arm",
                    None,
                    Se3::from_parts(So3::identity(), Vec3::new(1.0, 0.0, 0.5)).expect("se3"),
                    JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None)
                        .expect("rev")
                        .with_dynamics(dp)
                        .expect("dyn"),
                    iso_inertia(1.0, 0.05),
                ),
            ])
            .expect("model"),
        );
        let q0 = vec![0.0, 0.0, 0.12, 1.0, 0.0, 0.0, 0.0, 0.0];
        let v0 = vec![0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let mut w = RoboticsWorld::new(Arc::clone(&model), q0.clone(), v0.clone(), RoboticsWorldConfig::default())
            .expect("world");
        w.add_geom(WorldGeom::new(
            None,
            Se3::identity(),
            WorldShape::Primitive(ColliderShape::Plane),
            0.7,
        ))
        .expect("floor");
        w.add_geom(WorldGeom::new(
            Some(0),
            Se3::identity(),
            WorldShape::Primitive(ColliderShape::Sphere { radius: 0.10 }),
            0.7,
        ))
        .expect("sphere");
        let eq_idx = w
            .add_equality(EqualityConstraint::JointPoly {
                link_a: 1,
                link_b: None,
                coeffs: [0.0, 1.0, 0.0, 0.0, 0.0],
                ref0: 0.0,
                ref1: 0.0,
            })
            .expect("eq");
        w.set_equality_active(eq_idx, false).expect("eq off");

        let mut cmd = WorldCommand::zero(model.dof_count());
        cmd.qfrc_applied[6] = 6.0;
        for _ in 0..10 {
            w.step(0.004, &cmd).expect("warmup");
        }

        // Capture checkpoint after warmup (with active floor contact, warmstart qacc_last, and plastic yield).
        let cp = w.checkpoint();
        assert_eq!(cp.time_s().to_bits(), w.time_s().to_bits());
        assert!(w.joint_plastic().as_slice()[0].abs() > 0.0);

        // Toggle equality on and advance 20 steps -> record reference final state.
        w.set_equality_active(eq_idx, true).expect("eq on");
        for _ in 0..20 {
            w.step(0.004, &cmd).expect("run 1");
        }
        let ref_q: Vec<u64> = w.qpos().iter().copied().map(f64::to_bits).collect();
        let ref_v: Vec<u64> = w.qvel().iter().copied().map(f64::to_bits).collect();
        let ref_jp: Vec<u64> = w
            .joint_plastic()
            .as_slice()
            .iter()
            .copied()
            .map(f64::to_bits)
            .collect();
        let ref_eq: Vec<u64> = w
            .last_eq_multipliers()
            .iter()
            .copied()
            .map(f64::to_bits)
            .collect();

        // Restore checkpoint, repeat the exact same toggle + 20 steps -> must be 0-ULP bit-identical.
        w.restore(&cp).expect("restore");
        assert_eq!(w.time_s().to_bits(), cp.time_s().to_bits());
        assert!(w.last_eq_multipliers().is_empty());
        w.set_equality_active(eq_idx, true).expect("eq on replay");
        for _ in 0..20 {
            w.step(0.004, &cmd).expect("run 2");
        }
        let got_q: Vec<u64> = w.qpos().iter().copied().map(f64::to_bits).collect();
        let got_v: Vec<u64> = w.qvel().iter().copied().map(f64::to_bits).collect();
        let got_jp: Vec<u64> = w
            .joint_plastic()
            .as_slice()
            .iter()
            .copied()
            .map(f64::to_bits)
            .collect();
        let got_eq: Vec<u64> = w
            .last_eq_multipliers()
            .iter()
            .copied()
            .map(f64::to_bits)
            .collect();
        assert_eq!(got_q, ref_q, "checkpoint replay qpos must be 0-ULP identical");
        assert_eq!(got_v, ref_v, "checkpoint replay qvel must be 0-ULP identical");
        assert_eq!(got_jp, ref_jp, "checkpoint replay joint_plastic must be 0-ULP identical");
        assert_eq!(got_eq, ref_eq, "checkpoint replay eq multipliers must be 0-ULP identical");

        // Foreign-topology checkpoint must refuse atomically without mutating state
        // (both dimension mismatch and same-dimension different-joint-kind mismatch).
        let other_model = Arc::new(
            ArticulatedModel::new(vec![Link::new(
                "solo",
                None,
                Se3::identity(),
                JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None).expect("r"),
                iso_inertia(1.0, 0.01),
            )])
            .expect("other"),
        );
        let mut rev_world = RoboticsWorld::new(
            other_model,
            vec![0.0],
            vec![0.0],
            RoboticsWorldConfig::default(),
        )
        .expect("other w");
        let other_cp = rev_world.checkpoint();
        let before_t = w.time_s();
        assert!(w.restore(&other_cp).is_err());
        assert_eq!(w.time_s().to_bits(), before_t.to_bits());

        let slider_model = Arc::new(
            ArticulatedModel::new(vec![Link::new(
                "slider",
                None,
                Se3::identity(),
                JointModel::prismatic(Vec3::new(0.0, 0.0, 1.0), None).expect("p"),
                iso_inertia(1.0, 0.01),
            )])
            .expect("slider"),
        );
        let slider_cp = RoboticsWorld::new(
            slider_model,
            vec![0.0],
            vec![0.0],
            RoboticsWorldConfig::default(),
        )
        .expect("slider w")
        .checkpoint();
        assert!(
            rev_world.restore(&slider_cp).is_err(),
            "same-dimension revolute vs prismatic checkpoint must be refused by topology_hash"
        );

        // Atomic reset_state failure checks (NaN, wrong len, zero quaternion) must leave state intact.
        let mut zero_quat = q0.clone();
        zero_quat[3] = 0.0;
        assert!(w.reset_state(f64::NAN, &q0, &v0).is_err());
        assert!(w.reset_state(0.0, &q0[..3], &v0).is_err());
        assert!(w.reset_state(0.0, &zero_quat, &v0).is_err());
        assert_eq!(w.time_s().to_bits(), before_t.to_bits());

        // Valid reset_state normalizes unnormalized free quaternion, resets plasticity, clears warmstart.
        let mut unnorm = q0.clone();
        unnorm[3] = 2.0; // quat (2, 0, 0, 0) -> normalized to (1, 0, 0, 0)
        w.reset_state(0.0, &unnorm, &v0).expect("reset");
        assert_eq!(w.time_s(), 0.0);
        assert!((w.qpos()[3] - 1.0).abs() < 1.0e-15);
        assert_eq!(w.joint_plastic().as_slice()[0], 0.0);
        assert!(!w.has_committed_step);
        assert!(w.last_contacts().is_empty());
    }

    #[test]
    fn robotics_world_wires_parametric_bowl_sdf_adhesion_invweight0_and_inertia_normalized_perturb() {
        // 1. Hollow ParametricSdf::Bowl captures a falling free sphere cleanly inside its cavity!
        let ball_model = Arc::new(
            ArticulatedModel::new(vec![Link::new(
                "marble",
                None,
                Se3::identity(),
                JointModel::free(),
                iso_inertia(0.25, 0.001),
            )])
            .expect("ball model"),
        );
        let q_ball0 = vec![0.02, -0.01, 0.14, 1.0, 0.0, 0.0, 0.0];
        let v_ball0 = vec![0.0; 6];
        let mut bowl_world = RoboticsWorld::new(
            Arc::clone(&ball_model),
            q_ball0,
            v_ball0,
            RoboticsWorldConfig::default(),
        )
        .expect("bowl world");
        let bowl = ParametricSdf::Bowl {
            radius_m: 0.15,
            rim_height_m: 0.04,
            wall_half_thickness_m: 0.01,
        };
        bowl_world
            .add_geom(WorldGeom::new(
                None,
                Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, 0.15)).expect("se3"),
                WorldShape::ParametricSdf(bowl),
                0.5,
            ))
            .expect("add bowl");
        bowl_world
            .add_geom(WorldGeom::new(
                Some(0),
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Sphere { radius: 0.025 }),
                0.5,
            ))
            .expect("add marble");

        let zero_cmd = WorldCommand::zero(6);
        let mut saw_bowl_contact = false;
        for _ in 0..80 {
            let rep = bowl_world.step(0.004, &zero_cmd).expect("bowl step");
            if rep.contact_count > 0 {
                saw_bowl_contact = true;
            }
        }
        assert!(saw_bowl_contact, "marble must collide with ParametricSdf::Bowl cavity");
        // Bowl bottom inner surface is at z = 0.15 - 0.15 = 0.00 (center of 0.025 m sphere settles near z ~ 0.025, not falling to -inf!).
        assert!(
            bowl_world.qpos()[2] > 0.005 && bowl_world.qpos()[2] < 0.08,
            "marble fell through or escaped bowl: z = {}",
            bowl_world.qpos()[2]
        );
        // Live TactileTaxelSensor evaluates WorldShape::ParametricSdf(Bowl) directly (never skipped as MeshWithoutSdf)!
        let bowl_tactile = TactileTaxelSensor::new(crate::tactile::TactileTaxelDescriptor {
            name: "bowl_probe".to_owned(),
            sensor_geom_id: 99,
            sensor_body_id: 99,
            taxel_positions: vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.10]],
            taxel_normals: vec![[0.0, 0.0, 1.0]; 2],
            tangent_bases: None,
            slip_reduction: crate::tactile::SlipReduction::SignedDeepest,
        })
        .expect("bowl tactile sensor");
        let mut t_scratch = TactileScratch::with_capacity(4);
        let mut t_out = vec![0.0_f64; bowl_tactile.output_len()];
        let arena_pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
        let gate = fs_exec::CancelGate::new_clock_free();
        let t_rec = arena_pool.scope(|arena| {
            let cx = fs_exec::Cx::new(
                &gate,
                arena,
                fs_exec::StreamKey {
                    seed: 7,
                    kernel_id: 37,
                    tile: 0,
                    iteration: 0,
                },
                fs_exec::Budget::INFINITE,
                fs_exec::ExecMode::Deterministic,
            );
            bowl_world
                .evaluate_tactile_taxels(
                    &bowl_tactile,
                    None,
                    Se3::identity(),
                    TactileEvalConfig::default(),
                    &mut t_scratch,
                    &cx,
                    &mut t_out,
                )
                .expect("evaluate tactile on parametric bowl")
        });
        assert_eq!(t_rec.skipped_unsupported_count, 0);
        assert!(
            (t_out[0] - 0.01).abs() < 1.0e-12,
            "taxel at bowl bottom centerline z=0 must measure 0.01 m wall half-thickness, got {}",
            t_out[0]
        );
        assert_eq!(t_out[1], 0.0, "taxel in open bowl cavity must read zero");

        // 2. Adhesive suction contact (`adhesion_n = 25 N`) suspends a 1 kg hanging block against -9.81 N gravity
        //    under PrimalCoupledCones, reports `last_total_adhesion_pull_n() > 0` & `ContactRegime::Sticking`,
        //    and fails closed under DualScalarBox!
        let block_model = Arc::new(
            ArticulatedModel::new(vec![Link::new(
                "hanging_block",
                None,
                Se3::identity(),
                JointModel::free(),
                iso_inertia(1.0, 0.01),
            )])
            .expect("block model"),
        );
        // Ceiling plane at z = 0 with outward normal pointing DOWN? Standard Plane has normal +z;
        // invert gravity to +z so ceiling is z=0 plane below the block trying to pull it AWAY in +z!
        let q_hang0 = vec![0.0, 0.0, 0.0995, 1.0, 0.0, 0.0, 0.0];
        let v_hang0 = vec![0.0; 6];
        let sticky_mat = ContactMaterial::from_sliding_mu(0.6)
            .with_margin_m(0.005)
            .with_adhesion_n(25.0);

        let mut adh_world = RoboticsWorld::new(
            Arc::clone(&block_model),
            q_hang0.clone(),
            v_hang0.clone(),
            RoboticsWorldConfig {
                gravity_world: [0.0, 0.0, 9.81], // pulls block UP away from floor at z=0!
                ..RoboticsWorldConfig::default()
            },
        )
        .expect("adh world");
        adh_world
            .add_geom(
                WorldGeom::new(None, Se3::identity(), WorldShape::Primitive(ColliderShape::Plane), 0.6)
                    .with_material(sticky_mat),
            )
            .expect("sticky floor");
        adh_world
            .add_geom(
                WorldGeom::new(
                    Some(0),
                    Se3::identity(),
                    WorldShape::Primitive(ColliderShape::Box {
                        half_extents: [0.1, 0.1, 0.1],
                    }),
                    0.6,
                )
                .with_material(sticky_mat),
            )
            .expect("block geom");

        for _ in 0..15 {
            let _ = adh_world.step(0.005, &zero_cmd).expect("adhesive step");
        }
        assert!(
            adh_world.last_total_adhesion_pull_n() > 5.0,
            "expected active tensile adhesion pull against 9.81 N gravity, got {}",
            adh_world.last_total_adhesion_pull_n()
        );
        assert!(
            adh_world.qpos()[2] < 0.12,
            "adhesive contact must hold hanging block instead of letting gravity pull it away: z = {}",
            adh_world.qpos()[2]
        );
        assert!(
            adh_world
                .last_contacts()
                .iter()
                .any(|c| c.normal_force_n < -0.5 && c.regime == ContactRegime::Sticking),
            "adhesive contact outcome must report negative normal force and Sticking regime: {:?}",
            adh_world.last_contacts()
        );

        // DualScalarBox MUST fail closed on adhesion_n > 0.
        let mut dual_adh = RoboticsWorld::new(
            Arc::clone(&block_model),
            q_hang0,
            v_hang0,
            RoboticsWorldConfig {
                gravity_world: [0.0, 0.0, 9.81],
                solver_lane: RoboticsSolverLane::DualScalarBox,
                ..RoboticsWorldConfig::default()
            },
        )
        .expect("dual adh world");
        dual_adh
            .add_geom(
                WorldGeom::new(None, Se3::identity(), WorldShape::Primitive(ColliderShape::Plane), 0.6)
                    .with_material(sticky_mat),
            )
            .expect("floor");
        dual_adh
            .add_geom(
                WorldGeom::new(
                    Some(0),
                    Se3::identity(),
                    WorldShape::Primitive(ColliderShape::Box {
                        half_extents: [0.1, 0.1, 0.1],
                    }),
                    0.6,
                )
                .with_material(sticky_mat),
            )
            .expect("block");
        assert!(
            dual_adh.step(0.005, &zero_cmd).is_err(),
            "DualScalarBox must refuse adhesion_n > 0 loudly"
        );

        // 3. compute_invweight0 + inertia-normalized PerturbState: 1000× mass ratio (0.05 kg mug vs 50 kg block)
        //    yields identical initial drag acceleration `a = F / m` to machine precision!
        let test_perturb_accel = |mass_kg: f64| -> (f64, f64) {
            let m = Arc::new(
                ArticulatedModel::new(vec![Link::new(
                    "prop",
                    None,
                    Se3::identity(),
                    JointModel::free(),
                    iso_inertia(mass_kg, 0.01 * mass_kg),
                )])
                .expect("prop model"),
            );
            let mut w = RoboticsWorld::new(
                m,
                vec![0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0],
                vec![0.0; 6],
                RoboticsWorldConfig::default(),
            )
            .expect("prop world");
            let iw = w.compute_invweight0(None).expect("invweight0");
            let inv_m = iw.body_invweight0[0][0];
            let mut p = w
                .init_perturb(0, [0.0, 0.0, 0.0], PerturbMode::TRANSLATE)
                .expect("init perturb");
            p.move_translation([0.1, 0.0, 0.0]);
            let cfg = PerturbConfig::default();
            let mut qfrc = vec![0.0_f64; 6];
            let wrench = w
                .accumulate_perturb_qfrc(0, &p, &cfg, &mut qfrc)
                .expect("accumulate perturb");
            assert!((qfrc[0] - wrench.force_world_n[0]).abs() <= 1.0e-12);
            (inv_m, qfrc[0] / mass_kg)
        };
        let (inv_m_mug, accel_mug) = test_perturb_accel(0.05);
        let (inv_m_heavy, accel_heavy) = test_perturb_accel(50.0);
        assert!((inv_m_mug - 20.0).abs() <= 1.0e-12);
        assert!((inv_m_heavy - 0.02).abs() <= 1.0e-12);
        assert!(accel_mug > 1.0, "drag must produce positive pull acceleration");
        assert!(
            (accel_mug - accel_heavy).abs() <= 1.0e-10 * accel_mug.abs(),
            "inertia-normalized drag must give identical acceleration on 0.05 kg ({accel_mug}) vs 50 kg ({accel_heavy})"
        );
    }

    #[test]
    fn runtime_adhesion_toggle_invweight0_diag_approx_and_paused_child_drag_work_end_to_end() {
        // 1. Runtime adhesion toggle: engage suction (25 N) -> hold hanging 1 kg cube against
        //    +z gravity for 25 steps -> checkpoint -> release suction (0 N) -> cube drops away
        //    -> restore checkpoint -> suction holds again 0-ULP bit-identically!
        let cube_model = Arc::new(
            ArticulatedModel::new(vec![Link::new(
                "suction_cube",
                None,
                Se3::identity(),
                JointModel::free(),
                iso_inertia(1.0, 0.01),
            )])
            .expect("cube model"),
        );
        let mut cfg_adh = RoboticsWorldConfig::default();
        cfg_adh.gravity_world = [0.0, 0.0, 9.81]; // pulls away from z=0 plane in +z
        let mut w_adh = RoboticsWorld::new(
            Arc::clone(&cube_model),
            vec![0.0, 0.0, 0.0995, 1.0, 0.0, 0.0, 0.0],
            vec![0.0; 6],
            cfg_adh,
        )
        .expect("w_adh");
        w_adh
            .add_geom(WorldGeom::new(
                None,
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Plane),
                0.6,
            ))
            .expect("ceiling");
        let gid = w_adh
            .add_geom(
                WorldGeom::new(
                    Some(0),
                    Se3::identity(),
                    WorldShape::Primitive(ColliderShape::Box {
                        half_extents: [0.1, 0.1, 0.1],
                    }),
                    0.6,
                )
                .with_margin_m(0.005),
            )
            .expect("cube geom");
        assert_eq!(w_adh.geom_adhesion(gid), Some(0.0));
        assert_eq!(w_adh.set_link_adhesion(0, 25.0).expect("engage suction"), 1);
        assert_eq!(w_adh.geom_adhesion(gid), Some(25.0));

        let zcmd = WorldCommand::zero(6);
        for _ in 0..25 {
            w_adh.step(0.004, &zcmd).expect("hold step");
        }
        assert!(w_adh.last_total_adhesion_pull_n() > 8.0);
        assert!(w_adh.qpos()[2] < 0.105, "suction must hold cube near ceiling");

        let cp = w_adh.checkpoint();
        for _ in 0..10 {
            w_adh.step(0.004, &zcmd).expect("hold ref");
        }
        let held_ref_z = w_adh.qpos()[2].to_bits();

        // Release suction at runtime -> cube drops away under +9.81 m/s^2 gravity!
        w_adh.set_geom_adhesion(gid, 0.0).expect("release suction");
        for _ in 0..40 {
            w_adh.step(0.004, &zcmd).expect("drop step");
        }
        assert_eq!(w_adh.last_total_adhesion_pull_n(), 0.0);
        assert!(
            w_adh.qpos()[2] > 0.15,
            "released cube must fall away from ceiling, got z = {}",
            w_adh.qpos()[2]
        );

        // Restore checkpoint -> geom_adhesion restored to 25 N and replays 0-ULP identically!
        w_adh.restore(&cp).expect("restore suction cp");
        assert_eq!(w_adh.geom_adhesion(gid), Some(25.0));
        for _ in 0..10 {
            w_adh.step(0.004, &zcmd).expect("hold replay");
        }
        assert_eq!(w_adh.qpos()[2].to_bits(), held_ref_z);

        // 2. ImpedanceDiagMode::InvWeight0Approx matches ExactTreeFactor resting equilibrium closely
        //    while skipping per-step CRBA/LDL^T impedance factorization.
        let run_settle = |mode: ImpedanceDiagMode| -> f64 {
            let mut cfg = RoboticsWorldConfig::default();
            cfg.impedance_diag_mode = mode;
            let mut w = RoboticsWorld::new(
                Arc::clone(&cube_model),
                vec![0.0, 0.0, 0.12, 1.0, 0.0, 0.0, 0.0],
                vec![0.0; 6],
                cfg,
            )
            .expect("w");
            assert!((w.invweight0().body_invweight0[0][0] - 1.0).abs() < 1.0e-12);
            w.add_geom(WorldGeom::new(
                None,
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Plane),
                0.7,
            ))
            .expect("floor");
            w.add_geom(WorldGeom::new(
                Some(0),
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Sphere { radius: 0.1 }),
                0.7,
            ))
            .expect("sphere");
            let cmd = WorldCommand::zero(6);
            for _ in 0..80 {
                w.step(0.004, &cmd).expect("settle");
            }
            w.qpos()[2]
        };
        let z_exact = run_settle(ImpedanceDiagMode::ExactTreeFactor);
        let z_approx = run_settle(ImpedanceDiagMode::InvWeight0Approx);
        assert!(
            (z_exact - z_approx).abs() < 1.0e-4 && (z_approx - 0.1).abs() < 5.0e-3,
            "InvWeight0Approx ({z_approx}) must match ExactTreeFactor ({z_exact}) equilibrium"
        );

        // 3. Paused 3D child-drag rigidly moves ancestor Free root (including non-identity root offset)
        //    so child reaches exact target pose, and refuses fixed-base chains fail-closed.
        let arm_model = Arc::new(
            ArticulatedModel::new(vec![
                Link::new(
                    "torso",
                    None,
                    Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, 0.25)).expect("se3"),
                    JointModel::free(),
                    iso_inertia(5.0, 0.1),
                ),
                Link::new(
                    "hand",
                    Some(0),
                    Se3::from_parts(So3::identity(), Vec3::new(0.4, 0.0, 0.0)).expect("se3"),
                    JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).expect("rev"),
                    iso_inertia(0.8, 0.01),
                ),
                Link::new(
                    "fixed_post",
                    None,
                    Se3::identity(),
                    JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None).expect("rev2"),
                    iso_inertia(1.0, 0.02),
                ),
            ])
            .expect("arm model"),
        );
        let mut w_arm = RoboticsWorld::new(
            arm_model,
            vec![0.1, -0.2, 0.5, 1.0, 0.0, 0.0, 0.0, 0.4, 0.0],
            vec![0.0; 8],
            RoboticsWorldConfig::default(),
        )
        .expect("w_arm");
        let mut p_hand = w_arm
            .init_perturb(1, [0.0, 0.0, 0.0], PerturbMode::BOTH)
            .expect("init hand perturb");
        p_hand.move_translation([0.35, -0.15, 0.20]);
        let root_idx = w_arm
            .apply_paused_perturb_pose(1, &p_hand)
            .expect("paused child drag");
        assert_eq!(root_idx, 0);
        let hand_after = w_arm.selected_body_kinematics(1).expect("hand kin after");
        for axis in 0..3 {
            assert!(
                (hand_after.xipos[axis] - p_hand.ref_pos[axis]).abs() < 1.0e-12,
                "child axis {axis} mismatch: {} vs {}",
                hand_after.xipos[axis],
                p_hand.ref_pos[axis]
            );
        }
        // Fixed/revolute-root tree must be refused fail-closed.
        let p_post = w_arm
            .init_perturb(2, [0.0, 0.0, 0.0], PerturbMode::TRANSLATE)
            .expect("init post");
        assert!(w_arm.apply_paused_perturb_pose(2, &p_post).is_err());
    }

    #[test]
    fn dual_coupled_cones_sliding_adhesion_grasp_and_checkpoint_replay() {
        // 1. Fail-closed invalid PgsNesterovConfig at construction.
        let cube_model = Arc::new(
            ArticulatedModel::new(vec![Link::new(
                "cube",
                None,
                Se3::identity(),
                JointModel::free(),
                iso_inertia(1.0, 0.01),
            )])
            .expect("cube model"),
        );
        let bad_cfg = RoboticsWorldConfig {
            solver_lane: RoboticsSolverLane::DualCoupledCones {
                encoding: ConeEncoding::Elliptic,
                solver: PgsNesterovConfig {
                    max_iterations: 0,
                    ..PgsNesterovConfig::default()
                },
            },
            ..RoboticsWorldConfig::default()
        };
        assert!(RoboticsWorld::new(
            Arc::clone(&cube_model),
            vec![0.0, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0],
            vec![0.0; 6],
            bad_cfg,
        )
        .is_err());

        // 2. Fast sliding box on a floor under Elliptic DualCoupledCones:
        //    non-associated dual PGS resists slip via Coulomb friction without artificial
        //    normal-dilation pop-up, emits PgsNesterovReceipt, and replays 0-ULP via checkpoint.
        let mut cfg = RoboticsWorldConfig::default();
        cfg.solver_lane = RoboticsSolverLane::DualCoupledCones {
            encoding: ConeEncoding::Elliptic,
            solver: PgsNesterovConfig {
                max_iterations: 200,
                tolerance: 1.0e-12,
                ..PgsNesterovConfig::default()
            },
        };
        let mut w = RoboticsWorld::new(
            Arc::clone(&cube_model),
            vec![0.0, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0],
            vec![4.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            cfg,
        )
        .expect("dual pgs world");
        w.add_geom(WorldGeom::new(
            None,
            Se3::identity(),
            WorldShape::Primitive(ColliderShape::Plane),
            0.5,
        ))
        .expect("floor");
        w.add_geom(WorldGeom::new(
            Some(0),
            Se3::identity(),
            WorldShape::Primitive(ColliderShape::Box {
                half_extents: [0.1, 0.1, 0.1],
            }),
            0.5,
        ))
        .expect("box");
        let cmd = WorldCommand::zero(6);
        let mut last_rep = None;
        for _ in 0..40 {
            last_rep = Some(w.step(0.004, &cmd).expect("dual pgs step"));
        }
        let rep = last_rep.expect("rep");
        let pgs_rec = rep.pgs_receipt.expect("pgs_receipt must be populated");
        assert_eq!(w.last_pgs_receipt(), Some(pgs_rec));
        assert!(pgs_rec.converged);
        // Box slowed down under mu = 0.5 friction (~0.5 * 9.81 * 0.16s ~ 0.78 m/s loss -> vx ~ 3.22 m/s)
        // and stayed seated on the floor (z ~ 0.10, zero normal-dilation hop!).
        assert!(
            w.qvel()[0] < 3.45 && w.qvel()[0] > 2.95,
            "sliding vx should decelerate under Coulomb friction: vx = {}",
            w.qvel()[0]
        );
        assert!(
            (w.qpos()[2] - 0.1).abs() < 0.01,
            "non-associated dual PGS must stay seated without normal-dilation lift: z = {}",
            w.qpos()[2]
        );

        let cp = w.checkpoint();
        for _ in 0..10 {
            w.step(0.004, &cmd).expect("rollout a");
        }
        let ref_q: Vec<u64> = w.qpos().iter().copied().map(f64::to_bits).collect();
        let ref_pgs = w.last_pgs_receipt();
        w.restore(&cp).expect("restore");
        assert_eq!(w.last_pgs_receipt(), Some(pgs_rec));
        for _ in 0..10 {
            w.step(0.004, &cmd).expect("rollout b");
        }
        let got_q: Vec<u64> = w.qpos().iter().copied().map(f64::to_bits).collect();
        assert_eq!(got_q, ref_q, "DualCoupledCones checkpoint replay must be 0-ULP identical");
        assert_eq!(w.last_pgs_receipt(), ref_pgs);

        // 3. Translated-cone adhesion works directly in DualCoupledCones (hanging cube against ceiling).
        let mut adh_cfg = cfg;
        adh_cfg.gravity_world = [0.0, 0.0, 9.81];
        let mut w_adh = RoboticsWorld::new(
            Arc::clone(&cube_model),
            vec![0.0, 0.0, 0.0995, 1.0, 0.0, 0.0, 0.0],
            vec![0.0; 6],
            adh_cfg,
        )
        .expect("w_adh");
        w_adh
            .add_geom(WorldGeom::new(
                None,
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Plane),
                0.6,
            ))
            .expect("ceiling");
        let gid = w_adh
            .add_geom(
                WorldGeom::new(
                    Some(0),
                    Se3::identity(),
                    WorldShape::Primitive(ColliderShape::Box {
                        half_extents: [0.1, 0.1, 0.1],
                    }),
                    0.6,
                )
                .with_margin_m(0.005),
            )
            .expect("pad");
        w_adh.set_geom_adhesion(gid, 25.0).expect("engage suction");
        for _ in 0..25 {
            w_adh.step(0.004, &cmd).expect("adh step");
        }
        assert!(
            w_adh.last_total_adhesion_pull_n() > 8.0,
            "DualCoupledCones must exert tensile adhesion pull, got {}",
            w_adh.last_total_adhesion_pull_n()
        );
        assert!(w_adh.qpos()[2] < 0.105);
    }

    #[test]
    fn interactive_frame_pacing_scrub_branch_divergence_and_debug_scene_overlays() {
        use fs_mbd::articulated::JointLimits;

        // Multi-tree world: tree 0 = sliding box on floor, tree 1 = limited revolute arm + spatial tendon.
        let model = Arc::new(
            ArticulatedModel::new(vec![
                Link::new(
                    "slider",
                    None,
                    Se3::identity(),
                    JointModel::free(),
                    iso_inertia(1.0, 0.01),
                ),
                Link::new(
                    "hinge",
                    None,
                    Se3::from_parts(So3::identity(), Vec3::new(1.0, 0.0, 0.5)).expect("se3"),
                    JointModel::revolute(
                        Vec3::new(0.0, 1.0, 0.0),
                        Some(JointLimits::new(-0.5, 0.5, 50.0, 50.0).expect("lim")),
                    )
                    .expect("rev"),
                    iso_inertia(0.8, 0.02),
                ),
            ])
            .expect("model"),
        );
        let mut cfg = RoboticsWorldConfig::default();
        cfg.enable_sleep = true;
        cfg.sleep_steps_required = 5;
        let mut world = RoboticsWorld::new(
            model,
            vec![0.0, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0, 0.49],
            vec![2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            cfg,
        )
        .expect("world");
        world
            .add_geom(WorldGeom::new(
                None,
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Plane),
                0.5,
            ))
            .expect("floor");
        world
            .add_geom(WorldGeom::new(
                Some(0),
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Box {
                    half_extents: [0.1, 0.1, 0.1],
                }),
                0.5,
            ))
            .expect("box");
        let mut cable = TendonSpec::spatial(
            "cable",
            vec![
                SpatialPathItem::Site(SiteAttachment::world([1.0, 0.0, 0.9])),
                SpatialPathItem::Site(SiteAttachment::on_link(1, [0.2, 0.0, 0.0])),
            ],
        );
        cable.spring = TendonSpringLaw::TwoSided {
            rest_range: [0.3, 0.3],
            stiffness: 10.0,
            damping: 0.2,
        };
        cable.limits = Some(TendonLimits { range: [0.1, 0.8] });
        world.add_tendon(cable).expect("tendon");

        let slen = world.state_vector_len();
        let mut hist = SimHistory::with_capacity(slen, 64).expect("hist");
        let mut pacer = StepControl::new(0.004)
            .expect("pacer")
            .with_divergence_limit(Some(50.0))
            .expect("div lim");
        let cmd = WorldCommand::zero(7);

        // 1. Default 12 ms wall cap caps a 100 ms stalled frame to exactly 3 steps (3 * 4 ms = 12 ms).
        let f1 = world
            .step_interactive_frame(0.100, &mut pacer, &cmd, Some(&mut hist))
            .expect("frame 1");
        assert_eq!(f1.steps_executed, 3);
        assert_eq!(f1.history_len, 3);
        assert_eq!(f1.history_cursor, 2);
        assert!(!f1.paused);

        // Run a few more frames so tree 1 (hinge) sleeps while tree 0 slides on the floor.
        for _ in 0..4 {
            world
                .step_interactive_frame(0.012, &mut pacer, &cmd, Some(&mut hist))
                .expect("frame");
        }
        assert_eq!(hist.len(), 15);
        let tip_x = world.qpos()[0];

        // 2. Populate DebugScene: active contacts (with 3D friction cones!), island/sleep inertia boxes,
        //    joint-limit sphere, spatial tendon capsule, and pinhole camera frustum (12 lines).
        let cam = CameraSpec {
            body: None,
            local_pose: Se3::from_parts(So3::identity(), Vec3::new(0.0, -2.0, 1.0)).expect("cam"),
            resolution: [640, 480],
            fovy_deg: 60.0,
            intrinsic: None,
            sensor_size: None,
            principal: None,
            orthographic: false,
            projection: fs_mbd::sensors::SensorCameraProjection::Pinhole,
            distortion: [0.0; 8],
        };
        let mut dbg_scene = DebugScene::default();
        let opts = DebugOverlayOptions::default();
        world
            .populate_debug_scene_with_cameras(&mut dbg_scene, &opts, &[cam])
            .expect("populate debug scene");
        assert!(dbg_scene.count_by_category(DebugCategory::Contact) > 0);
        assert!(
            dbg_scene
                .primitives()
                .iter()
                .any(|p| matches!(p.kind, DebugPrimitiveKind::FrictionCone3d { .. })),
            "expected at least one 3D friction cone primitive"
        );
        assert_eq!(dbg_scene.count_by_category(DebugCategory::Inertia), 2);
        assert_eq!(dbg_scene.count_by_category(DebugCategory::JointLimit), 1);
        assert_eq!(dbg_scene.count_by_category(DebugCategory::Tendon), 1);
        assert_eq!(dbg_scene.count_by_category(DebugCategory::CameraFrustum), 12);

        // Capacity overflow on tiny DebugScene fails closed cleanly.
        let mut tiny = DebugScene::with_capacity(2);
        assert!(matches!(
            world.populate_debug_scene(&mut tiny, &opts),
            Err(RoboticsWorldError::DebugScene(
                DebugSceneError::CapacityExceeded { .. }
            ))
        ));

        // 3. Scrub back to frame 2 -> pauses pacer and restores earlier state; resume branches timeline!
        let frame2_x = hist.get(2).expect("f2").1[0];
        assert!(frame2_x < tip_x);
        assert!(
            world
                .scrub_history_to(&mut hist, 2, Some(&mut pacer))
                .expect("scrub")
        );
        assert!(pacer.is_paused());
        assert!((world.qpos()[0] - frame2_x).abs() < 1.0e-15);

        // Single-step while paused branches timeline from cursor 2 -> len becomes 4 (0,1,2,3).
        pacer.request_single_steps(1);
        let f_branch = world
            .step_interactive_frame(0.012, &mut pacer, &cmd, Some(&mut hist))
            .expect("branch step");
        assert_eq!(f_branch.steps_executed, 1);
        assert_eq!(f_branch.history_len, 4);
        assert_eq!(f_branch.history_cursor, 3);

        // 4. Automatic divergence latch pauses immediately when velocity exceeds threshold (50 m/s).
        pacer.resume();
        let mut huge_cmd = WorldCommand::zero(7);
        huge_cmd.qfrc_applied[0] = 2.0e5;
        let f_div = world
            .step_interactive_frame(0.012, &mut pacer, &huge_cmd, Some(&mut hist))
            .expect("div tick");
        assert!(matches!(
            f_div.divergence,
            Some(DivergenceReason::ThresholdExceeded { .. })
        ));
        assert!(f_div.paused);
        assert_eq!(f_div.steps_executed, 1);
        // Diverged frame is NOT pushed onto history so scrub-back stays clean.
        assert_eq!(f_div.history_len, 4);
    }

    #[test]
    fn conveyor_surface_velocity_captures_sleeping_box_spins_turntable_and_replays_0_ulp() {
        let model = Arc::new(
            ArticulatedModel::new(vec![Link::new(
                "crate",
                None,
                Se3::identity(),
                JointModel::free(),
                iso_inertia(1.0, 0.01),
            )])
            .expect("model"),
        );

        // 1. Box settles to sleep on stationary floor, then conveyor turns on at +1.2 m/s along +x
        //    -> wakes box, accelerates it via friction up to exact belt speed 1.2 m/s (zero slip, Sticking!).
        for lane in [
            RoboticsSolverLane::default(),
            RoboticsSolverLane::DualCoupledCones {
                encoding: ConeEncoding::Elliptic,
                solver: PgsNesterovConfig::default(),
            },
            RoboticsSolverLane::DualScalarBox,
        ] {
            let mut cfg = RoboticsWorldConfig::default();
            cfg.solver_lane = lane;
            cfg.enable_sleep = true;
            cfg.sleep_steps_required = 5;
            let mut w = RoboticsWorld::new(
                Arc::clone(&model),
                vec![0.0, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0],
                vec![0.0; 6],
                cfg,
            )
            .expect("world");
            let belt_gid = w
                .add_geom(WorldGeom::new(
                    None,
                    Se3::identity(),
                    WorldShape::Primitive(ColliderShape::Plane),
                    0.6,
                ))
                .expect("belt");
            w.add_geom(WorldGeom::new(
                Some(0),
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Box {
                    half_extents: [0.1, 0.1, 0.1],
                }),
                0.6,
            ))
            .expect("box");
            let cmd = WorldCommand::zero(6);
            for _ in 0..60 {
                w.step(0.004, &cmd).expect("settle");
            }
            assert!(!w.tree_awake()[0], "box should be asleep before belt starts");

            // Turn on conveyor belt at +1.2 m/s!
            w.set_geom_surface_velocity(belt_gid, GeomSurfaceVelocity::linear([1.2, 0.0, 0.0]))
                .expect("start belt");
            assert!(w.tree_awake()[0], "starting static conveyor must wake resting trees");

            let cp = w.checkpoint();
            for _ in 0..120 {
                w.step(0.004, &cmd).expect("ride belt");
            }
            assert!(
                (w.qvel()[0] - 1.2).abs() < 0.05,
                "lane={lane:?}: box must accelerate to belt speed 1.2 m/s, got vx={}",
                w.qvel()[0]
            );
            assert!(w.qpos()[0] > 0.35, "box must translate along belt: x={}", w.qpos()[0]);
            // Once captured at belt speed, relative slip speed is near zero and contacts are Sticking!
            assert!(!w.last_contacts().is_empty());
            for c in w.last_contacts() {
                assert!(
                    c.slip_speed_m_s < 0.05,
                    "lane={lane:?}: captured box should have near-zero relative slip, got {}",
                    c.slip_speed_m_s
                );
            }

            // Checkpoint restore replays conveyor speed 0-ULP identically on coupled-cone lanes.
            if !matches!(lane, RoboticsSolverLane::DualScalarBox) {
                let ref_x = w.qpos()[0].to_bits();
                w.set_geom_surface_velocity(belt_gid, GeomSurfaceVelocity::ZERO)
                    .expect("stop belt");
                w.restore(&cp).expect("restore belt cp");
                assert_eq!(
                    w.geom_surface_velocity(belt_gid),
                    Some(GeomSurfaceVelocity::linear([1.2, 0.0, 0.0]))
                );
                for _ in 0..120 {
                    w.step(0.004, &cmd).expect("replay belt");
                }
                assert_eq!(w.qpos()[0].to_bits(), ref_x);
            }
        }

        // 2. Spinning turntable (angular_local = [0, 0, +2.0] rad/s) with condim = 4 spins a centered box!
        let mut w_spin = RoboticsWorld::new(
            Arc::clone(&model),
            vec![0.0, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0],
            vec![0.0; 6],
            RoboticsWorldConfig::default(),
        )
        .expect("w_spin");
        w_spin
            .add_geom(
                WorldGeom::new(
                    None,
                    Se3::identity(),
                    WorldShape::Primitive(ColliderShape::Plane),
                    0.8,
                )
                .with_condim(ContactDim::Spin4)
                .with_surface_velocity(GeomSurfaceVelocity::angular([0.0, 0.0, 2.0])),
            )
            .expect("turntable");
        w_spin
            .add_geom(
                WorldGeom::new(
                    Some(0),
                    Se3::identity(),
                    WorldShape::Primitive(ColliderShape::Sphere { radius: 0.1 }),
                    0.8,
                )
                .with_condim(ContactDim::Spin4),
            )
            .expect("sphere");
        let cmd = WorldCommand::zero(6);
        for _ in 0..80 {
            w_spin.step(0.004, &cmd).expect("spin step");
        }
        assert!(
            w_spin.qvel()[5] > 0.1,
            "turntable spin surface velocity must spin condim=4 contact about +z: wz={}",
            w_spin.qvel()[5]
        );
        // Fail-closed non-finite surface velocity refused.
        assert!(
            w_spin
                .set_geom_surface_velocity(0, GeomSurfaceVelocity::linear([f64::NAN, 0.0, 0.0]))
                .is_err()
        );
    }

    #[test]
    fn tactile_taxel_octree_conveyor_slip_and_touch_grid_foveal_wrench_work_live() {
        use fs_alloc::{ArenaConfig, ArenaPool};
        use fs_exec::{Budget, CancelGate, ExecMode, StreamKey};
        use fs_query::sdf::octree_sdf::{OctreeSdf, OctreeSdfConfig};

        let model = Arc::new(
            ArticulatedModel::new(vec![Link::new(
                "finger_pad",
                None,
                Se3::identity(),
                JointModel::free(),
                iso_inertia(1.0, 0.01),
            )])
            .expect("model"),
        );
        // Box rests on z=0 plane at z=0.095 (0.005 m into z<=0 plane and overlapping an OctreeSdf cube).
        let mut w = RoboticsWorld::new(
            Arc::clone(&model),
            vec![0.0, 0.0, 0.095, 1.0, 0.0, 0.0, 0.0],
            vec![0.0; 6],
            RoboticsWorldConfig::default(),
        )
        .expect("world");
        // Geom 0: moving conveyor belt along +x at 1.2 m/s.
        w.add_geom(
            WorldGeom::new(
                None,
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Plane),
                0.7,
            )
            .with_surface_velocity(GeomSurfaceVelocity::linear([1.2, 0.0, 0.0])),
        )
        .expect("belt");
        // Geom 1: finger pad collision box on link 0.
        let pad_gid = w
            .add_geom(WorldGeom::new(
                Some(0),
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Box {
                    half_extents: [0.1, 0.1, 0.1],
                }),
                0.7,
            ))
            .expect("pad");
        // Geom 2: visual-only sibling geom on world overlapping the pad (must NOT trigger tactile depth!).
        let mut vis_geom = WorldGeom::new(
            None,
            Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, 0.095)).expect("vis pose"),
            WorldShape::Primitive(ColliderShape::Sphere { radius: 0.5 }),
            0.0,
        );
        vis_geom.contype = 0;
        vis_geom.conaffinity = 0;
        w.add_geom(vis_geom).expect("visual");
        // Geom 3: crack-free OctreeSdf static cube centered at (0, 0, -0.04) with half-extent 0.05
        // (top face at z = +0.01, indenting taxels at z = -0.005 by 0.015 m > plane's 0.005 m).
        let h = 0.05_f64;
        let verts = [
            [-h, -h, -h],
            [h, -h, -h],
            [h, h, -h],
            [-h, h, -h],
            [-h, -h, h],
            [h, -h, h],
            [h, h, h],
            [-h, h, h],
        ];
        let tris = [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [1, 2, 6],
            [1, 6, 5],
            [3, 0, 4],
            [3, 4, 7],
        ];
        let oct = Arc::new(
            OctreeSdf::from_triangle_mesh(&verts, &tris, OctreeSdfConfig::default())
                .expect("octree"),
        );
        w.add_geom(WorldGeom::new(
            None,
            Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, -0.04)).expect("oct pose"),
            WorldShape::OctreeSdf(oct),
            0.5,
        ))
        .expect("octree geom");

        // 3x3 tactile patch on bottom face of finger pad (plane_z = -0.1 in pad frame -> z = -0.005 world).
        let desc = TactileTaxelDescriptor::flat_grid_patch(
            "pad_skin",
            pad_gid as u32,
            RoboticsWorld::tactile_body_id(Some(0)),
            3,
            3,
            0.08,
            0.08,
            -0.1,
            true,
        )
        .expect("taxel desc");
        let taxel_sensor = TactileTaxelSensor::new(desc).expect("taxel sensor");
        let mut scratch = TactileScratch::new();
        let mut taxel_out = vec![0.0_f64; taxel_sensor.output_len()];
        let pool = ArenaPool::new(ArenaConfig::default());
        let gate = CancelGate::new_clock_free();
        let rec = pool.scope(|arena| {
            let cx = Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 1,
                    kernel_id: 1,
                    tile: 0,
                    iteration: 0,
                },
                Budget::unlimited(),
                ExecMode::Deterministic,
            );
            w.evaluate_tactile_taxels(
                &taxel_sensor,
                Some(0),
                Se3::identity(),
                TactileEvalConfig::default(),
                &mut scratch,
                &cx,
                &mut taxel_out,
            )
            .expect("eval taxels")
        });
        assert_eq!(rec.skipped_self_count, 1, "sensor's own pad geom must be self-skipped");
        assert_eq!(rec.evaluated_target_count, 2, "belt plane + OctreeSdf cube only (visual excluded)");
        assert_eq!(rec.active_taxel_count, 9);
        // Center taxel (idx 4, x=0,y=0,z=-0.005) is indented 0.015 m by the OctreeSdf cube;
        // corner taxel (idx 0, x=-0.08,y=-0.08,z=-0.005) is outside the cube and indented 0.005 m by belt!
        let depths = taxel_sensor.depth_channel(&taxel_out);
        let slip1 = taxel_sensor.slip_t1_channel(&taxel_out).expect("slip1");
        assert!((depths[4] - 0.015).abs() < 2.0e-3, "OctreeSdf center depth={}", depths[4]);
        assert!((depths[0] - 0.005).abs() < 1.0e-9, "conveyor corner depth={}", depths[0]);
        assert!(
            (slip1[0] - 1.2).abs() < 1.0e-9,
            "corner taxel on stationary finger must see +1.2 m/s conveyor slip, got {}",
            slip1[0]
        );

        // Now step gravity contact on a clean plane+box world and verify TouchGridSensor foveal wrench conservation!
        let mut wg = RoboticsWorld::new(
            Arc::clone(&model),
            vec![0.0, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0],
            vec![0.0; 6],
            RoboticsWorldConfig::default(),
        )
        .expect("touch grid world");
        wg.add_geom(WorldGeom::new(
            None,
            Se3::identity(),
            WorldShape::Primitive(ColliderShape::Plane),
            0.5,
        ))
        .expect("floor");
        wg.add_geom(WorldGeom::new(
            Some(0),
            Se3::identity(),
            WorldShape::Primitive(ColliderShape::Box {
                half_extents: [0.1, 0.1, 0.1],
            }),
            0.5,
        ))
        .expect("box");
        let cmd = WorldCommand::zero(6);
        for _ in 0..40 {
            wg.step(0.004, &cmd).expect("settle box");
        }
        let tg = TouchGridSensor::new(TouchGridDescriptor {
            name: "pad_grid".to_owned(),
            target: TouchGridTarget::Body(RoboticsWorld::tactile_body_id(Some(0))),
            n_az: 5,
            n_el: 5,
            fov_az_rad: core::f64::consts::PI,
            fov_el_rad: core::f64::consts::PI * 0.9,
            gamma: 1.5,
            channels: 3,
            deposition: TouchGridDeposition::Bilinear,
            wrench_frame: TouchGridWrenchFrame::SiteFrame,
        })
        .expect("touch grid");
        let mut tg_out = vec![0.0_f64; tg.output_len()];
        let tg_rec = wg
            .evaluate_touch_grid(&tg, Some(0), Se3::identity(), &mut tg_out)
            .expect("eval touch grid");
        assert!(tg_rec.matched_contact_count >= 1);
        assert_eq!(tg_rec.deposited_contact_count, tg_rec.matched_contact_count);
        assert_eq!(tg_rec.out_of_fov_count, 0);
        let ch0 = tg.channel_slice(&tg_out, 0).expect("ch0");
        let sum_fz: f64 = ch0.iter().sum();
        assert!(
            (sum_fz - 9.81).abs() < 0.25,
            "bilinear foveal TouchGrid normal force must conserve weight ~9.81 N, got {sum_fz}"
        );
        // Out-of-range owner_link fails closed.
        assert!(wg.evaluate_touch_grid(&tg, Some(99), Se3::identity(), &mut tg_out).is_err());
    }

    #[test]
    fn extract_forward_snapshot_populates_all_6_stages_without_mutating_world() {
        let model = Arc::new(
            ArticulatedModel::new(vec![Link::new(
                "crate",
                None,
                Se3::identity(),
                JointModel::free(),
                iso_inertia(2.0, 0.05),
            )])
            .expect("model"),
        );
        let mut w = RoboticsWorld::new(
            Arc::clone(&model),
            vec![0.0, 0.0, 0.095, 1.0, 0.0, 0.0, 0.0],
            vec![0.3, 0.0, -0.1, 0.0, 0.0, 0.0],
            RoboticsWorldConfig::default(),
        )
        .expect("world");
        w.add_geom(WorldGeom::new(
            None,
            Se3::identity(),
            WorldShape::Primitive(ColliderShape::Plane),
            0.6,
        ))
        .expect("floor");
        w.add_geom(WorldGeom::new(
            Some(0),
            Se3::identity(),
            WorldShape::Primitive(ColliderShape::Box {
                half_extents: [0.1, 0.1, 0.1],
            }),
            0.6,
        ))
        .expect("box");
        let cmd = WorldCommand::zero(6);
        let qpos_before = w.qpos().to_vec();
        let qvel_before = w.qvel().to_vec();
        let t_before = w.time_s();

        let snap = w
            .extract_forward_snapshot(0.004, &cmd, &[], &[], &[])
            .expect("snapshot");
        // Strictly non-mutating on committed state.
        assert_eq!(w.qpos(), qpos_before.as_slice());
        assert_eq!(w.qvel(), qvel_before.as_slice());
        assert_eq!(w.time_s(), t_before);

        // Verify Newton-Euler smooth identity M * qacc_smooth == qfrc_smooth and nonzero contact constraint!
        assert_eq!(snap.snapshot.xpos.len(), 3);
        assert_eq!(snap.snapshot.xquat.len(), 4);
        assert_eq!(snap.snapshot.subtree_com.len(), 3);
        assert_eq!(snap.snapshot.mass.len(), 36);
        assert!(!snap.contacts.is_empty(), "resting box must emit parity contacts");
        assert!(
            snap.snapshot.qfrc_constraint[2] > 5.0,
            "floor contact must exert positive +z constraint force, got {}",
            snap.snapshot.qfrc_constraint[2]
        );
        for i in 0..6 {
            let mut m_a = 0.0;
            for j in 0..6 {
                m_a += snap.snapshot.mass[i * 6 + j] * snap.snapshot.qacc_smooth[j];
            }
            assert!(
                (m_a - snap.snapshot.qfrc_smooth[i]).abs() < 1.0e-11,
                "M*qacc_smooth[{i}] must match qfrc_smooth[{i}]"
            );
        }

        // Self-comparison passes all 15 fields with zero normalized error; an f32-rounded
        // candidate also passes all 6 stages under Default tolerances + CRB rounding bounds!
        let mut f32_cand = snap.snapshot.clone();
        round_slice_f32(&mut f32_cand.xpos);
        round_slice_f32(&mut f32_cand.xquat);
        round_slice_f32(&mut f32_cand.subtree_com);
        round_slice_f32(&mut f32_cand.mass);
        round_slice_f32(&mut f32_cand.qfrc_bias);
        round_slice_f32(&mut f32_cand.qfrc_passive);
        round_slice_f32(&mut f32_cand.qfrc_smooth);
        round_slice_f32(&mut f32_cand.qacc_smooth);
        round_slice_f32(&mut f32_cand.qfrc_constraint);
        round_slice_f32(&mut f32_cand.qacc);
        let rep = compare_forward_stages(
            &snap.snapshot,
            &f32_cand,
            &ForwardTolerances::default(),
            &snap.mass_rounding_bounds,
        );
        assert!(
            rep.all_passed(),
            "f32-rounded snapshot must pass Level-1 parity: first_failing={:?}",
            rep.first_failing_stage
        );
        assert!(
            contact_mismatches(&snap.contacts, &snap.contacts, DEFAULT_CONTACT_DIST_TOLERANCE_M)
                .is_empty()
        );
    }

    #[test]
    fn transition_fd_matches_analytical_spring_damper_and_free_body_contact_jacobian() {
        // 1. 1-DoF damped spring-mass hinge: verify A and B against exact implicit-Euler formulas!
        //    m = I = 0.5, k = 10.0, b = 1.0, h = 0.01, g = 0:
        //    M_eff = I + h*b + h^2*k = 0.5 + 0.01 + 0.001 = 0.511
        //    v_{k+1} = v_k + h * (u - k*q_k - (b + h*k)*v_k) / M_eff
        //            => dv_{k+1}/dq_k = -h*k / M_eff
        //            => dv_{k+1}/dv_k = 1 - h*(b + h*k) / M_eff = I / M_eff
        //            => dv_{k+1}/du   = h / M_eff
        //    q_{k+1} = q_k + h * v_{k+1}
        let dyn_p = JointDynamicsParams::ZERO
            .with_stiffness(10.0)
            .expect("k")
            .with_damping(1.0)
            .expect("b");
        let jm = JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None)
            .expect("rev")
            .with_dynamics(dyn_p)
            .expect("dyn");
        let model1 = Arc::new(
            ArticulatedModel::new(vec![Link::new(
                "pend",
                None,
                Se3::identity(),
                jm,
                iso_inertia(1.0, 0.5),
            )])
            .expect("model1"),
        );
        let mut cfg1 = RoboticsWorldConfig::default();
        cfg1.gravity_world = [0.0, 0.0, 0.0];
        let mut w1 = RoboticsWorld::new(Arc::clone(&model1), vec![0.2], vec![-0.4], cfg1)
            .expect("w1");
        let mut cmd1 = WorldCommand::zero(1);
        cmd1.qfrc_applied[0] = 0.7;
        let q_before = w1.qpos().to_vec();
        let v_before = w1.qvel().to_vec();

        let h = 0.01_f64;
        let lin = w1
            .transition_fd(h, &cmd1, TransitionFdConfig::default())
            .expect("transition_fd");
        // Strictly non-mutating.
        assert_eq!(w1.qpos(), q_before.as_slice());
        assert_eq!(w1.qvel(), v_before.as_slice());
        assert_eq!((lin.nx, lin.nu, lin.ns), (2, 1, 0));

        let m_eff = 0.5 + h * 1.0 + h * h * 10.0;
        let dv_dq = -h * 10.0 / m_eff;
        let dv_dv = 0.5 / m_eff;
        let dv_du = h / m_eff;
        let dq_dq = 1.0 + h * dv_dq;
        let dq_dv = h * dv_dv;
        let dq_du = h * dv_du;
        assert!((lin.a_at(0, 0) - dq_dq).abs() < 1.0e-7, "A[0,0]={}", lin.a_at(0, 0));
        assert!((lin.a_at(0, 1) - dq_dv).abs() < 1.0e-7, "A[0,1]={}", lin.a_at(0, 1));
        assert!((lin.a_at(1, 0) - dv_dq).abs() < 1.0e-7, "A[1,0]={}", lin.a_at(1, 0));
        assert!((lin.a_at(1, 1) - dv_dv).abs() < 1.0e-7, "A[1,1]={}", lin.a_at(1, 1));
        assert!((lin.b_at(0, 0) - dq_du).abs() < 1.0e-7, "B[0,0]={}", lin.b_at(0, 0));
        assert!((lin.b_at(1, 0) - dv_du).abs() < 1.0e-7, "B[1,0]={}", lin.b_at(1, 0));

        // 2. 6-DoF Free body in contact with a plane: Lie SO(3) tangent columns finite + nonzero contact stiffness!
        let model6 = Arc::new(
            ArticulatedModel::new(vec![Link::new(
                "box",
                None,
                Se3::identity(),
                JointModel::free(),
                iso_inertia(1.0, 0.02),
            )])
            .expect("model6"),
        );
        let mut w6 = RoboticsWorld::new(
            Arc::clone(&model6),
            vec![0.0, 0.0, 0.098, 1.0, 0.0, 0.0, 0.0],
            vec![0.0; 6],
            RoboticsWorldConfig::default(),
        )
        .expect("w6");
        w6.add_geom(WorldGeom::new(
            None,
            Se3::identity(),
            WorldShape::Primitive(ColliderShape::Plane),
            0.5,
        ))
        .expect("floor");
        w6.add_geom(WorldGeom::new(
            Some(0),
            Se3::identity(),
            WorldShape::Primitive(ColliderShape::Box {
                half_extents: [0.1, 0.1, 0.1],
            }),
            0.5,
        ))
        .expect("box");
        let lin6 = w6
            .transition_fd(0.004, &WorldCommand::zero(6), TransitionFdConfig::default())
            .expect("lin6");
        assert_eq!((lin6.nx, lin6.nu), (12, 6));
        assert!(lin6.a.iter().chain(&lin6.b).all(|v| v.is_finite()));
        // Pushing the box deeper (-dz) increases upward contact velocity (+dv_z) => dv_z/dz < 0!
        assert!(
            lin6.a_at(6 + 2, 2) < -0.5,
            "contact stiffness dv_z/dz must be strongly negative, got {}",
            lin6.a_at(6 + 2, 2)
        );
    }

    #[test]
    fn act_gravcomp_splits_gravcomp_into_qfrc_actuator_across_all_solver_lanes() {
        for (lane, name) in [
            (
                RoboticsSolverLane::PrimalCoupledCones {
                    solver: PrimalSolverConfig::default(),
                    encoding: ConeEncoding::Elliptic,
                },
                "primal",
            ),
            (
                RoboticsSolverLane::DualCoupledCones {
                    solver: PgsNesterovConfig::default(),
                    encoding: ConeEncoding::Elliptic,
                },
                "dual_cones",
            ),
            (RoboticsSolverLane::DualScalarBox, "dual_box"),
        ] {
            for act_gc in [true, false] {
                let joint = JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None)
                    .expect("hinge")
                    .with_act_gravcomp(act_gc);
                let link = Link::new(
                    "arm",
                    None,
                    Se3::identity(),
                    joint,
                    SpatialInertia::new(
                        2.0,
                        Vec3::new(0.5, 0.0, 0.0),
                        Mat3 {
                            m: [0.05, 0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 0.05],
                        },
                    )
                    .expect("inertia"),
                )
                .with_gravcomp(1.0)
                .expect("gravcomp");
                let model = Arc::new(ArticulatedModel::new(vec![link]).expect("model"));
                let cfg = RoboticsWorldConfig {
                    solver_lane: lane,
                    ..RoboticsWorldConfig::default()
                };
                let mut w = RoboticsWorld::new(model, vec![0.0], vec![0.0], cfg).expect("world");
                let cmd = WorldCommand::zero(1);
                let expected = -2.0 * 9.81 * 0.5;
                let snap = w
                    .extract_forward_snapshot(0.004, &cmd, &[], &[], &[])
                    .expect("snapshot");
                w.step(0.004, &cmd).expect("step");
                assert!(
                    w.qpos()[0].abs() < 1.0e-11 && w.qvel()[0].abs() < 1.0e-11,
                    "{name}/act_gc={act_gc}: gravcomp must hold arm stationary"
                );
                if act_gc {
                    assert!(
                        (w.last_qfrc_actuator()[0] - expected).abs() < 1.0e-9,
                        "{name}: last_qfrc_actuator={} != {expected}",
                        w.last_qfrc_actuator()[0]
                    );
                    assert!((snap.snapshot.qfrc_actuator[0] - expected).abs() < 1.0e-9);
                    assert!(snap.snapshot.qfrc_passive[0].abs() < 1.0e-12);
                } else {
                    assert!(
                        w.last_qfrc_actuator()[0].abs() < 1.0e-12,
                        "{name}: last_qfrc_actuator must be 0, got {}",
                        w.last_qfrc_actuator()[0]
                    );
                    assert!(snap.snapshot.qfrc_actuator[0].abs() < 1.0e-12);
                    assert!((snap.snapshot.qfrc_passive[0] - expected).abs() < 1.0e-9);
                }
            }
        }
    }

    #[test]
    fn inverse_discrete_and_check_fwdinv_close_algebraically_across_primal_elliptic_pyramidal_and_dual_box() {
        // 1. Multi-body scene with:
        //    - Tree 0: free rigid box on a moving conveyor plane with friction + adhesion + external push
        //    - Tree 1: 1-DoF cobot hinge with body_gravcomp + act_gravcomp + dry frictionloss + spring/damper
        //    - Tree 2: sleeping free rigid box (verifying sleep-masked qfrc_inverse == 0!)
        //    - Tree 3: airborne spinning free rigid body (verifying standalone 6x6 gyro M_hat!)
        let box_inertia = iso_inertia(1.5, 0.025);
        let arm_inertia = SpatialInertia::new(
            2.0,
            Vec3::new(0.4, 0.0, 0.0),
            Mat3 {
                m: [0.04, 0.0, 0.0, 0.0, 0.04, 0.0, 0.0, 0.0, 0.04],
            },
        )
        .expect("arm inertia");
        let arm_joint = JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None)
            .expect("hinge")
            .with_act_gravcomp(true)
            .with_dynamics(
                JointDynamicsParams::ZERO
                    .with_stiffness(15.0)
                    .expect("k")
                    .with_damping(1.2)
                    .expect("b")
                    .with_frictionloss(0.8)
                    .expect("fl"),
            )
            .expect("arm dynamics");
        let links = vec![
            Link::new("slider", None, Se3::identity(), JointModel::free(), box_inertia),
            Link::new("arm", None, Se3::identity(), arm_joint, arm_inertia)
                .with_gravcomp(1.0)
                .expect("gc"),
            Link::new("sleeper", None, Se3::identity(), JointModel::free(), box_inertia),
            Link::new("spinner", None, Se3::identity(), JointModel::free(), box_inertia),
        ];
        let model = Arc::new(ArticulatedModel::new(links).expect("model"));
        let nv = model.dof_count(); // 6 + 1 + 6 + 6 = 19

        for (label, lane, adhesion, shape) in [
            (
                "primal_elliptic",
                RoboticsSolverLane::PrimalCoupledCones {
                    solver: PrimalSolverConfig {
                        tolerance: 1.0e-13,
                        ..PrimalSolverConfig::default()
                    },
                    encoding: ConeEncoding::Elliptic,
                },
                2.5,
                WorldShape::Primitive(ColliderShape::Box {
                    half_extents: [0.1, 0.1, 0.1],
                }),
            ),
            (
                "primal_pyramidal",
                RoboticsSolverLane::PrimalCoupledCones {
                    solver: PrimalSolverConfig {
                        tolerance: 1.0e-13,
                        ..PrimalSolverConfig::default()
                    },
                    encoding: ConeEncoding::Pyramidal,
                },
                2.5,
                WorldShape::Primitive(ColliderShape::Box {
                    half_extents: [0.1, 0.1, 0.1],
                }),
            ),
            (
                "dual_scalar_box",
                RoboticsSolverLane::DualScalarBox,
                0.0,
                WorldShape::Primitive(ColliderShape::Sphere { radius: 0.1 }),
            ),
        ] {
            let cfg = RoboticsWorldConfig {
                solver_lane: lane,
                enable_sleep: true,
                enable_joint_frictionloss: true,
                sleep_steps_required: 2,
                ..RoboticsWorldConfig::default()
            };
            // Slider slightly penetrating conveyor floor; arm tilted at 0.35 rad;
            // sleeper resting on a static high shelf at z=5 (settles & sleeps under gravity!);
            // spinner airborne at z=3 spinning rapidly (verifies standalone 6x6 gyro M_hat!).
            let qpos = vec![
                0.0, 0.0, 0.095, 1.0, 0.0, 0.0, 0.0, // slider (0..7)
                0.35, // arm (7)
                5.0, 0.0, 5.1, 1.0, 0.0, 0.0, 0.0, // sleeper (8..15)
                -5.0, 0.0, 3.0, 1.0, 0.0, 0.0, 0.0, // spinner (15..22)
            ];
            let qvel = vec![
                0.2, -0.1, -0.05, 0.1, 0.0, 0.05, // slider (0..6)
                0.4, // arm (6)
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, // sleeper (7..13)
                0.1, 0.2, -0.3, 4.0, -3.0, 2.5, // spinner (13..19)
            ];
            let mut w = RoboticsWorld::new(Arc::clone(&model), qpos.clone(), qvel.clone(), cfg)
                .expect("world");
            w.add_geom(
                WorldGeom::new(
                    None,
                    Se3::identity(),
                    WorldShape::Primitive(ColliderShape::Plane),
                    0.6,
                )
                .with_surface_velocity(GeomSurfaceVelocity::linear([0.5, 0.0, 0.0])),
            )
            .expect("floor");
            w.add_geom(
                WorldGeom::new(
                    Some(0),
                    Se3::identity(),
                    shape,
                    0.6,
                )
                .with_adhesion_n(adhesion),
            )
            .expect("slider geom");
            // Static shelf supporting tree 2 (sleeper) so it settles into sleep cleanly!
            w.add_geom(WorldGeom::new(
                None,
                Se3::from_parts(So3::identity(), Vec3::new(5.0, 0.0, 4.95)).expect("shelf pose"),
                WorldShape::Primitive(ColliderShape::Box {
                    half_extents: [0.5, 0.5, 0.05],
                }),
                0.6,
            ))
            .expect("shelf");
            w.add_geom(WorldGeom::new(
                Some(2),
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Box {
                    half_extents: [0.1, 0.1, 0.1],
                }),
                0.6,
            ))
            .expect("sleeper geom");
            // Settle sleeper tree (tree 2) cleanly into sleep while keeping other trees dynamic.
            for _ in 0..80 {
                w.step(0.004, &WorldCommand::zero(nv)).expect("settle");
            }
            assert!(
                !w.tree_awake()[2],
                "{label}: tree 2 must be asleep to verify sleep-masked inverse_discrete"
            );

            let mut cmd = WorldCommand::zero(nv);
            cmd.qfrc_applied[0] = 4.5;
            cmd.qfrc_applied[1] = -2.0;
            cmd.qfrc_applied[6] = 1.8;
            cmd.qfrc_applied[13] = 0.7;
            cmd.qfrc_act_other[6] = 2.2;

            let q_before = w.qpos().to_vec();
            let v_before = w.qvel().to_vec();
            let t_before = w.time_s();

            let audit = w.check_fwdinv(0.004, &cmd, 1.0e-9).expect("check_fwdinv");
            assert!(
                audit.receipt.passed,
                "{label}: fwdinv failed: linf_abs_err={} max_dof={} qfrc_inv={:?} qfrc_app={:?}",
                audit.receipt.linf_abs_err,
                audit.receipt.max_dof_index,
                audit.inverse.qfrc_inverse,
                cmd.qfrc_applied
            );
            // Sleeping tree 2 DoFs (7..13) must have exact 0.0 qfrc_inverse despite gravity bias!
            for d in 7..13 {
                assert_eq!(
                    audit.inverse.qfrc_inverse[d], 0.0,
                    "{label}: sleeping DoF {d} must report 0.0 inverse force"
                );
            }
            assert!(
                audit.inverse.active_constraints >= 2,
                "{label}: expected active contact + frictionloss constraints, got {}",
                audit.inverse.active_constraints
            );
            assert!(
                audit.inverse.gyro_patches_applied >= 1,
                "{label}: airborne spinning free body must apply 6x6 gyro patch"
            );
            // Strictly non-mutating.
            assert_eq!(w.qpos(), q_before.as_slice());
            assert_eq!(w.qvel(), v_before.as_slice());
            assert_eq!(w.time_s().to_bits(), t_before.to_bits());

            // Perturbing qacc_discrete must produce a clean non-zero inverse discrepancy!
            let mut bad_qacc = audit.qacc_discrete.clone();
            bad_qacc[6] += 2.0;
            let bad_inv = w.inverse_discrete(0.004, &cmd, &bad_qacc).expect("bad_inv");
            let bad_rec =
                check_fwdinv_vectors(&bad_inv.qfrc_inverse, &cmd.qfrc_applied, 1.0e-6)
                    .expect("bad check");
            assert!(!bad_rec.passed && bad_rec.linf_abs_err > 0.1);
        }
    }

    #[test]
    fn aerodynamic_and_hydrodynamic_fluid_models_drag_wind_magnus_lift_sleep_checkpoint_and_fwdinv() {
        // 1. Inertia-box drag + crosswind vs vacuum baseline.
        let sphere_inertia = iso_inertia(0.2, 0.002);
        let model = Arc::new(
            ArticulatedModel::new(vec![Link::new(
                "ball",
                None,
                Se3::identity(),
                JointModel::free(),
                sphere_inertia,
            )])
            .expect("model"),
        );
        let q0 = vec![0.0, 0.0, 10.0, 1.0, 0.0, 0.0, 0.0];
        let v0 = vec![0.0; 6];
        let cmd = WorldCommand::zero(6);

        let mut w_vac = RoboticsWorld::new(
            Arc::clone(&model),
            q0.clone(),
            v0.clone(),
            RoboticsWorldConfig::default(),
        )
        .expect("vac");
        let mut w_water = RoboticsWorld::new(
            Arc::clone(&model),
            q0.clone(),
            v0.clone(),
            RoboticsWorldConfig {
                fluid_medium: FluidMedium::water(Vec3::new(3.0, 0.0, 0.0)),
                ..RoboticsWorldConfig::default()
            },
        )
        .expect("water");
        for _ in 0..40 {
            w_vac.step(0.004, &cmd).expect("vac step");
            w_water.step(0.004, &cmd).expect("water step");
        }
        assert_eq!(w_vac.last_fluid_receipt().inertia_box_links_evaluated, 0);
        assert_eq!(w_water.last_fluid_receipt().inertia_box_links_evaluated, 1);
        assert!(
            w_water.qvel()[2] > w_vac.qvel()[2] + 0.3,
            "water drag must slow free-fall: water vz={} vs vac vz={}",
            w_water.qvel()[2],
            w_vac.qvel()[2]
        );
        assert!(
            w_water.qvel()[0] > 0.5,
            "water current +3 m/s along +x must push ball downwind: vx={}",
            w_water.qvel()[0]
        );

        // 2. Ellipsoid Magnus spin lift: ball moving +x while spinning around +z curves laterally!
        let mut w_mag = RoboticsWorld::new(
            Arc::clone(&model),
            q0.clone(),
            vec![12.0, 0.0, 0.0, 0.0, 0.0, 40.0],
            RoboticsWorldConfig {
                gravity_world: [0.0, 0.0, 0.0],
                fluid_medium: FluidMedium::air(Vec3::new(0.0, 0.0, 0.0)),
                ..RoboticsWorldConfig::default()
            },
        )
        .expect("magnus");
        w_mag
            .add_ellipsoid_fluid_geom(
                EllipsoidFluidGeom::new(
                    0,
                    Se3::identity(),
                    [0.11, 0.11, 0.11],
                    EllipsoidFluidCoeffs::mujoco_default(),
                )
                .expect("ellipsoid"),
            )
            .expect("add fluid geom");
        let cp = w_mag.checkpoint();
        for _ in 0..25 {
            w_mag.step(0.004, &cmd).expect("magnus step");
        }
        assert_eq!(w_mag.last_fluid_receipt().ellipsoid_geoms_evaluated, 1);
        assert_eq!(w_mag.last_fluid_receipt().inertia_box_links_evaluated, 0);
        assert!(
            w_mag.qvel()[1].abs() > 0.05,
            "Magnus spin lift must deflect spinning sphere laterally, got vy={}",
            w_mag.qvel()[1]
        );
        assert!(
            w_mag.last_qfrc_fluid()[0] < -0.1,
            "aerodynamic drag must oppose +x motion, got fx={}",
            w_mag.last_qfrc_fluid()[0]
        );

        // 3. check_fwdinv and ForwardSnapshot::qfrc_passive agree with active fluid forces!
        let audit = w_mag.check_fwdinv(0.004, &cmd, 1.0e-11).expect("fwdinv fluid");
        assert!(
            audit.receipt.passed,
            "fluid fwdinv failed: err={}",
            audit.receipt.linf_abs_err
        );
        let snap = w_mag
            .extract_forward_snapshot(0.004, &cmd, &[], &[], &[])
            .expect("fluid snap");
        assert!(snap.snapshot.qfrc_passive[0] < -0.1);

        // 4. 0-ULP checkpoint/restore replay including runtime set_fluid_medium!
        let q_end = w_mag.qpos().to_vec();
        w_mag
            .set_fluid_medium(FluidMedium::air(Vec3::new(0.0, 5.0, 0.0)))
            .expect("gust");
        w_mag.step(0.004, &cmd).expect("gust step");
        w_mag.restore(&cp).expect("restore");
        assert_eq!(w_mag.fluid_medium(), FluidMedium::air(Vec3::new(0.0, 0.0, 0.0)));
        for _ in 0..25 {
            w_mag.step(0.004, &cmd).expect("replay");
        }
        for (a, b) in w_mag.qpos().iter().zip(q_end.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // 5. Runtime wind gust wakes a sleeping body cleanly.
        let mut w_sleep = RoboticsWorld::new(
            Arc::clone(&model),
            vec![0.0, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0],
            vec![0.0; 6],
            RoboticsWorldConfig {
                enable_sleep: true,
                sleep_steps_required: 2,
                fluid_medium: FluidMedium::air(Vec3::new(0.0, 0.0, 0.0)),
                ..RoboticsWorldConfig::default()
            },
        )
        .expect("sleep world");
        w_sleep
            .add_geom(WorldGeom::new(
                None,
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Plane),
                0.8,
            ))
            .expect("floor");
        w_sleep
            .add_geom(WorldGeom::new(
                Some(0),
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Sphere { radius: 0.1 }),
                0.8,
            ))
            .expect("ball");
        for _ in 0..80 {
            w_sleep.step(0.004, &cmd).expect("settle in still air");
        }
        assert!(
            !w_sleep.tree_awake()[0],
            "body in still air (wind=0) must settle into sleep"
        );
        w_sleep
            .set_fluid_medium(FluidMedium::air(Vec3::new(15.0, 0.0, 0.0)))
            .expect("turn on wind");
        assert!(w_sleep.tree_awake()[0], "wind gust must wake sleeping body");
        for _ in 0..10 {
            w_sleep.step(0.004, &cmd).expect("wind push");
        }
        assert!(w_sleep.tree_awake()[0], "active wind keeps body awake");
        assert!(w_sleep.qvel()[0] > 0.01, "wind gust accelerates awakened body");
    }

    #[test]
    fn i5_step1_step2_hooks_and_preview_skip_match_monolithic_step_bit_for_bit() {
        // Build two identical 1-DoF damped pendulums + floor contact sphere to verify:
        // (1) step1 + step2 == step to 0 ULP,
        // (2) preview_skip(Velocity) reuses step1 kinematics/contacts & matches preview_substep 0-ULP,
        // (3) StepHooks closed-loop PD control + custom passive damping executes cleanly and
        //     remains atomic on hook refusal.
        let make_world = || {
            let link = Link::new(
                "arm",
                None,
                Se3::identity(),
                JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None).expect("rev"),
                SpatialInertia::new(
                    1.5,
                    Vec3::new(0.25, 0.0, 0.0),
                    Mat3 {
                        m: [0.02, 0.0, 0.0, 0.0, 0.08, 0.0, 0.0, 0.0, 0.08],
                    },
                )
                .expect("inertia"),
            );
            let model = Arc::new(ArticulatedModel::new(vec![link]).expect("model"));
            RoboticsWorld::new(model, vec![0.4], vec![-0.25], RoboticsWorldConfig::default())
                .expect("world")
        };

        let mut w_mono = make_world();
        let mut w_split = make_world();
        let mut w_hook = make_world();

        let mut cmd = WorldCommand::zero(1);
        cmd.qfrc_applied[0] = 2.2;
        cmd.act_damping[0] = 0.35;

        // 1. 0-ULP parity: step1 + step2 == monolithic step over 15 steps.
        for _ in 0..15 {
            let r_mono = w_mono.step(0.004, &cmd).expect("mono step");
            let prep = w_split.step1(0.004).expect("step1");
            assert_eq!(prep.link_poses.len(), 1);
            let r_split = w_split.step2(&cmd, &[]).expect("step2");
            assert_eq!(r_mono.time_s.to_bits(), r_split.time_s.to_bits());
            assert_eq!(w_mono.qpos()[0].to_bits(), w_split.qpos()[0].to_bits());
            assert_eq!(w_mono.qvel()[0].to_bits(), w_split.qvel()[0].to_bits());
        }

        // 2. preview_skip(Velocity) over a 3-control sweep matches fresh preview_skip(None) 0-ULP.
        w_split.step1(0.004).expect("cache step1 for sweep");
        for torque in [-3.0, 0.0, 4.5] {
            let mut c_try = WorldCommand::zero(1);
            c_try.qfrc_applied[0] = torque;
            let (q_fast, v_fast, _) = w_split
                .preview_skip(0.004, SkipStage::Velocity, &c_try, &[])
                .expect("skip velocity");
            let (q_full, v_full, _) = w_mono
                .preview_skip(0.004, SkipStage::None, &c_try, &[])
                .expect("skip none");
            assert_eq!(q_fast[0].to_bits(), q_full[0].to_bits());
            assert_eq!(v_fast[0].to_bits(), v_full[0].to_bits());
        }

        // 3. Closed-loop StepHooks (PD control in on_control + quadratic drag in on_passive).
        struct PdAndDragHooks {
            target_q: f64,
            kp: f64,
            kd: f64,
            drag: f64,
            calls: usize,
            fail_next: bool,
        }
        impl StepHooks for PdAndDragHooks {
            fn on_control(
                &mut self,
                world: &RoboticsWorld,
                prepared: &PreparedSubstep,
                command: &mut WorldCommand,
            ) -> Result<(), RoboticsWorldError> {
                if self.fail_next {
                    return Err(RoboticsWorldError::Invalid("intentional hook abort"));
                }
                assert_eq!(prepared.link_poses.len(), 1);
                let err = self.target_q - world.qpos()[0];
                let vel = world.qvel()[0];
                command.qfrc_applied[0] += self.kp * err - self.kd * vel;
                self.calls += 1;
                Ok(())
            }
            fn on_passive(
                &mut self,
                world: &RoboticsWorld,
                _prepared: &PreparedSubstep,
                qfrc_passive_extra: &mut [f64],
                _extra_contacts: &mut Vec<ExternalContact>,
            ) -> Result<(), RoboticsWorldError> {
                let v = world.qvel()[0];
                qfrc_passive_extra[0] -= self.drag * v * v.abs();
                Ok(())
            }
        }
        let mut hooks = PdAndDragHooks {
            target_q: 0.0,
            kp: 40.0,
            kd: 4.0,
            drag: 0.5,
            calls: 0,
            fail_next: false,
        };
        let zero = WorldCommand::zero(1);
        for _ in 0..80 {
            w_hook
                .step_with_hooks(0.004, &zero, &mut hooks)
                .expect("hook step");
        }
        assert_eq!(hooks.calls, 80);
        assert!(
            w_hook.qpos()[0].abs() < 0.25,
            "PD hook should pull arm toward target 0, got q={}",
            w_hook.qpos()[0]
        );

        // Hook abort must leave live state completely untouched.
        let q_before = w_hook.qpos()[0].to_bits();
        let t_before = w_hook.time_s().to_bits();
        hooks.fail_next = true;
        assert!(w_hook.step_with_hooks(0.004, &zero, &mut hooks).is_err());
        assert_eq!(w_hook.qpos()[0].to_bits(), q_before);
        assert_eq!(w_hook.time_s().to_bits(), t_before);
        assert!(w_hook.prepared_substep().is_none());
    }

    #[test]
    fn smooth_vel_jacobian_matches_central_fd_across_joints_tendons_fluid_and_bias() {
        // 2-link articulated pendulum with odd-polynomial damping + coupled damped tendon
        // PLUS a 6-DoF floating aerodynamic wing (ellipsoid fluid) in moving wind:
        // analytical `smooth_vel_jacobian` (`mjd_smooth_vel` + fluid velocity Jacobian)
        // must match central finite differences of `qfrc_smooth = qfrc_act + qfrc_passive - qfrc_bias`
        // across all 8 x 8 = 64 entries!
        let j1 = JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None)
            .expect("j1")
            .with_damping(0.4)
            .expect("d1")
            .with_damping_poly([0.2, 0.05])
            .expect("dp1");
        let j2 = JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None)
            .expect("j2")
            .with_damping(0.3)
            .expect("d2")
            .with_damping_poly([0.15, 0.03])
            .expect("dp2");
        let links = vec![
            Link::new(
                "upper",
                None,
                Se3::identity(),
                j1,
                SpatialInertia::new(
                    1.5,
                    Vec3::new(0.0, 0.0, -0.25),
                    Mat3 {
                        m: [0.06, 0.0, 0.0, 0.0, 0.06, 0.0, 0.0, 0.0, 0.02],
                    },
                )
                .expect("i1"),
            ),
            Link::new(
                "lower",
                Some(0),
                Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, -0.5)).expect("p2"),
                j2,
                SpatialInertia::new(
                    1.0,
                    Vec3::new(0.0, 0.0, -0.2),
                    Mat3 {
                        m: [0.03, 0.0, 0.0, 0.0, 0.03, 0.0, 0.0, 0.0, 0.01],
                    },
                )
                .expect("i2"),
            ),
            Link::new(
                "glider",
                None,
                Se3::identity(),
                JointModel::free(),
                iso_inertia(0.8, 0.025),
            ),
        ];
        let model = Arc::new(ArticulatedModel::new(links).expect("model"));
        let q0 = vec![0.4, -0.6, 0.0, 0.0, 3.0, 1.0, 0.0, 0.0, 0.0];
        let v0 = vec![1.2, -0.9, 4.0, -1.5, 0.8, 0.6, -1.1, 2.3];
        let cfg = RoboticsWorldConfig {
            gravity_world: [0.0, 0.0, -9.81],
            fluid_medium: FluidMedium::air(Vec3::new(3.0, -1.0, 0.5)),
            ..RoboticsWorldConfig::default()
        };
        let mut w = RoboticsWorld::new(model, q0.clone(), v0.clone(), cfg).expect("world");
        w.add_ellipsoid_fluid_geom(
            EllipsoidFluidGeom::new(
                2,
                Se3::identity(),
                [0.25, 0.55, 0.04],
                EllipsoidFluidCoeffs::mujoco_default(),
            )
            .expect("wing"),
        )
        .expect("add wing");
        let mut cable = TendonSpec::fixed("coupler", vec![(0, 1.0), (1, -0.5)]);
        cable.spring = TendonSpringLaw::TwoSided {
            stiffness: 0.0,
            damping: 1.8,
            rest_range: [0.0, 0.0],
        };
        w.add_tendon(cable).expect("tendon");

        let mut cmd = WorldCommand::zero(8);
        cmd.act_damping[0] = 0.7;
        cmd.act_damping[1] = 0.4;

        let jac = w
            .smooth_vel_jacobian(&cmd, &[], SmoothVelJacobianConfig::default())
            .expect("analytical qDeriv");
        assert_eq!(jac.nv, 8);
        assert_eq!(jac.fluid_receipt.ellipsoid_geoms_evaluated, 1);
        assert_eq!(jac.fluid_receipt.inertia_box_links_evaluated, 2);

        // Compare every entry against central finite differences of `qfrc_smooth` wrt `qvel`.
        let eps = 1.0e-6;
        let cp = w.checkpoint();
        let mut max_err = 0.0_f64;
        for col in 0..8 {
            let mut vp = v0.clone();
            vp[col] += eps;
            w.set_qpos_qvel_in_place_for_fd(&q0, &vp);
            let sp = w
                .extract_forward_snapshot(0.004, &cmd, &[], &[], &[])
                .expect("snap +")
                .snapshot
                .qfrc_smooth;

            let mut vm = v0.clone();
            vm[col] -= eps;
            w.set_qpos_qvel_in_place_for_fd(&q0, &vm);
            let sm = w
                .extract_forward_snapshot(0.004, &cmd, &[], &[], &[])
                .expect("snap -")
                .snapshot
                .qfrc_smooth;

            for row in 0..8 {
                let fd = (sp[row] - sm[row]) / (2.0 * eps);
                let ana = jac.at(row, col).expect("in bounds");
                let err = (ana - fd).abs();
                if err > max_err {
                    max_err = err;
                }
            }
        }
        w.restore(&cp).expect("restore");
        assert!(
            max_err < 1.0e-5,
            "analytical smooth_vel_jacobian must match central FD across joints+tendon+fluid+bias, max_err={max_err}"
        );

        // Verify `include_bias = false` differs from `include_bias = true` on coupled 2-link arm
        // and `FluidJacobianMode::None` drops fluid terms cleanly.
        let jac_fast = w
            .smooth_vel_jacobian(
                &cmd,
                &[],
                SmoothVelJacobianConfig {
                    include_bias: false,
                    fluid_jacobian_mode: FluidJacobianMode::None,
                    ..SmoothVelJacobianConfig::default()
                },
            )
            .expect("fast qDeriv");
        assert_eq!(jac_fast.fluid_receipt.ellipsoid_geoms_evaluated, 0);
        assert!(
            (jac.at(0, 1).unwrap() - jac_fast.at(0, 1).unwrap()).abs() > 1.0e-3,
            "RNEA Coriolis velocity coupling ∂bias[0]/∂v[1] must be nonzero on moving 2-link arm"
        );
        assert!(
            jac_fast.at(2, 2).unwrap().abs() < 1.0e-12 && jac.at(2, 2).unwrap() < -1.0e-2,
            "fluid velocity Jacobian must contribute strictly negative diagonal drag on glider"
        );
    }

    #[test]
    fn implicit_fluid_damping_stabilizes_stiff_viscous_micro_sphere_and_closes_fwdinv() {
        // Lightweight micro-sphere (m = 1e-4 kg, r = 0.05 m) in high-viscosity fluid
        // (viscosity = 50 Pa*s -> Stokes drag b ~ 47 N*s/m -> explicit dt limit ~ 4.2 us).
        // Stepping at dt = 0.01 s (~2,300x larger than explicit stability limit!):
        // explicit fluid drag explodes exponentially, whereas implicit dissipative fluid
        // damping remains unconditionally stable and closes check_fwdinv to < 1e-11!
        let inertia = iso_inertia(1.0e-4, 1.0e-7);
        let model = Arc::new(
            ArticulatedModel::new(vec![Link::new(
                "micro_bead",
                None,
                Se3::identity(),
                JointModel::free(),
                inertia,
            )])
            .expect("model"),
        );
        let q0 = vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0];
        let v0 = vec![0.0, 0.0, -1.0, 0.0, 0.0, 0.0];
        let cmd = WorldCommand::zero(6);
        let viscous = FluidMedium {
            density_kg_m3: 1000.0,
            viscosity_pa_s: 50.0,
            wind_world_m_s: Vec3::new(0.0, 0.0, 0.0),
        };
        let geom = EllipsoidFluidGeom::new(
            0,
            Se3::identity(),
            [0.05, 0.05, 0.05],
            EllipsoidFluidCoeffs::mujoco_default(),
        )
        .expect("ellipsoid");

        let mut w_exp = RoboticsWorld::new(
            Arc::clone(&model),
            q0.clone(),
            v0.clone(),
            RoboticsWorldConfig {
                fluid_medium: viscous,
                enable_implicit_fluid_damping: false,
                ..RoboticsWorldConfig::default()
            },
        )
        .expect("explicit fluid world");
        w_exp.add_ellipsoid_fluid_geom(geom).unwrap();

        let mut w_imp = RoboticsWorld::new(
            Arc::clone(&model),
            q0,
            v0,
            RoboticsWorldConfig {
                fluid_medium: viscous,
                enable_implicit_fluid_damping: true,
                ..RoboticsWorldConfig::default()
            },
        )
        .expect("implicit fluid world");
        w_imp.add_ellipsoid_fluid_geom(geom).unwrap();

        let dt = 0.01;
        for _ in 0..10 {
            let _ = w_exp.step(dt, &cmd);
            w_imp.step(dt, &cmd).expect("implicit viscous step must stay finite");
        }
        assert!(
            !w_exp.qvel()[2].is_finite() || w_exp.qvel()[2].abs() > 1.0e6,
            "explicit fluid drag must blow up at 2300x stability limit, got vz={}",
            w_exp.qvel()[2]
        );
        assert!(
            w_imp.qvel()[2].is_finite() && w_imp.qvel()[2] < 0.0 && w_imp.qvel()[2] > -0.1,
            "implicit fluid drag must settle smoothly near terminal velocity, got vz={}",
            w_imp.qvel()[2]
        );
        let audit = w_imp
            .check_fwdinv(dt, &cmd, 1.0e-10)
            .expect("fwdinv with implicit fluid damping");
        assert!(
            audit.receipt.passed,
            "implicit fluid fwdinv must close algebraically, err={}",
            audit.receipt.linf_abs_err
        );
    }

    #[test]
    fn geom_distance_and_link_distance_report_exact_clearance_penetration_and_world_geom_ids() {
        let body_a = Link::new(
            "body_a",
            None,
            Se3::identity(),
            JointModel::free(),
            iso_inertia(1.0, 0.02),
        );
        let body_b = Link::new(
            "body_b",
            None,
            Se3::identity(),
            JointModel::free(),
            iso_inertia(1.0, 0.02),
        );
        let model = Arc::new(ArticulatedModel::new(vec![body_a, body_b]).expect("model"));
        // body_a at (0, 0, 0.5), body_b at (0, 0, 1.35)
        let q0 = vec![
            0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.35, 1.0, 0.0, 0.0, 0.0,
        ];
        let v0 = vec![0.0; 12];
        let mut w =
            RoboticsWorld::new(model, q0, v0, RoboticsWorldConfig::default()).expect("world");

        // gid 0: floor plane z = 0 (world)
        let floor_gid = w
            .add_geom(WorldGeom::new(
                None,
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Plane),
                0.5,
            ))
            .expect("floor");
        // gid 1: body_a upper sphere (r=0.1, local z=+0.2 -> world z=0.7)
        let a_hi_gid = w
            .add_geom(WorldGeom::new(
                Some(0),
                Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, 0.2)).expect("a_hi pose"),
                WorldShape::Primitive(ColliderShape::Sphere { radius: 0.1 }),
                0.5,
            ))
            .expect("a_hi");
        // gid 2: body_a lower sphere (r=0.1, local z=-0.1 -> world z=0.4)
        let a_lo_gid = w
            .add_geom(WorldGeom::new(
                Some(0),
                Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, -0.1)).expect("a_lo pose"),
                WorldShape::Primitive(ColliderShape::Sphere { radius: 0.1 }),
                0.5,
            ))
            .expect("a_lo");
        // gid 3: body_b box (half_extents=0.15 -> bottom at z=1.20)
        let b_gid = w
            .add_geom(WorldGeom::new(
                Some(1),
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Box {
                    half_extents: [0.15, 0.15, 0.15],
                }),
                0.5,
            ))
            .expect("b_box");

        // 1. Separated pair: a_hi (top z=0.80) vs b_box (bottom z=1.20) -> d = 0.40 m.
        let d_ab = w.geom_distance(a_hi_gid, b_gid, 2.0).expect("d_ab");
        assert!(d_ab.within_cutoff);
        assert!(
            (d_ab.distance_m - 0.40).abs() <= 1.0e-12,
            "expected 0.40 m, got {}",
            d_ab.distance_m
        );
        assert!((d_ab.from_a[2] - 0.80).abs() <= 1.0e-12);
        assert!((d_ab.to_b[2] - 1.20).abs() <= 1.0e-12);
        // Swap symmetry.
        let d_ba = w.geom_distance(b_gid, a_hi_gid, 2.0).expect("d_ba");
        assert!((d_ba.distance_m - d_ab.distance_m).abs() <= 1.0e-12);
        assert!((d_ba.from_a[2] - d_ab.to_b[2]).abs() <= 1.0e-12);
        // Tight cutoff misses cleanly.
        let d_miss = w.geom_distance(a_hi_gid, b_gid, 0.25).expect("d_miss");
        assert!(!d_miss.within_cutoff);
        assert_eq!(d_miss.distance_m, 0.25);

        // 2. Multi-geom link_distance(body_a, world): picks lower sphere `a_lo_gid` (bottom z=0.30)
        //    vs `floor_gid` (z=0.0) and reports real world geom IDs!
        let d_aw = w.link_distance(Some(0), None, 2.0).expect("link_distance");
        assert!(d_aw.within_cutoff);
        assert!(
            (d_aw.distance_m - 0.30).abs() <= 1.0e-12,
            "expected 0.30 m, got {}",
            d_aw.distance_m
        );
        assert_eq!(d_aw.geom_a_index, Some(a_lo_gid));
        assert_eq!(d_aw.geom_b_index, Some(floor_gid));

        // 3. Penetrating overlap: move body_a down so a_lo (center z=-0.05, r=0.10) penetrates floor by 0.15 m.
        w.set_qpos_qvel_in_place_for_fd(
            &[
                0.0, 0.0, 0.05, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.35, 1.0, 0.0, 0.0, 0.0,
            ],
            &[0.0; 12],
        );
        let d_pen = w.link_distance(Some(0), None, 0.5).expect("d_pen");
        assert!(d_pen.within_cutoff);
        assert!(
            (d_pen.distance_m - (-0.15)).abs() <= 1.0e-12,
            "expected -0.15 m penetration, got {}",
            d_pen.distance_m
        );
        assert_eq!(d_pen.geom_a_index, Some(a_lo_gid));
        assert_eq!(d_pen.geom_b_index, Some(floor_gid));
    }

    #[test]
    fn narrowphase_ccd_warmstart_populates_and_replays_bit_identically_across_checkpoint_restore() {
        // Two convex hulls (octahedron-like box hulls) resting/sliding against each other so
        // general convex GJK/EPA + MultiCCD populates and reuses `CcdWarmStart` entries!
        let b0 = Link::new(
            "hull_a",
            None,
            Se3::identity(),
            JointModel::free(),
            iso_inertia(1.5, 0.03),
        );
        let b1 = Link::new(
            "hull_b",
            None,
            Se3::identity(),
            JointModel::free(),
            iso_inertia(1.5, 0.03),
        );
        let model = Arc::new(ArticulatedModel::new(vec![b0, b1]).expect("model"));
        let q0 = vec![
            0.0, 0.0, 0.12, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.34, 1.0, 0.0, 0.0, 0.0,
        ];
        let v0 = vec![0.0; 12];
        let mut w = RoboticsWorld::new(
            model,
            q0.clone(),
            v0.clone(),
            RoboticsWorldConfig::default(),
        )
        .expect("world");
        let hull = Arc::new(ConvexHull::box_hull([0.10, 0.10, 0.10]).expect("box hull"));
        w.add_geom(WorldGeom::new(
            None,
            Se3::identity(),
            WorldShape::Primitive(ColliderShape::Plane),
            0.6,
        ))
        .expect("floor");
        w.add_geom(WorldGeom::new(
            Some(0),
            Se3::identity(),
            WorldShape::Hull(Arc::clone(&hull)),
            0.6,
        ))
        .expect("h0");
        w.add_geom(WorldGeom::new(
            Some(1),
            Se3::identity(),
            WorldShape::Hull(Arc::clone(&hull)),
            0.6,
        ))
        .expect("h1");

        let cmd = WorldCommand::zero(12);
        assert_eq!(w.narrowphase_warmstart_count(), 0);
        for _ in 0..25 {
            w.step(0.004, &cmd).expect("step");
        }
        let ws_count = w.narrowphase_warmstart_count();
        assert!(
            ws_count >= 1,
            "stacked convex hulls must populate GJK/EPA CcdWarmStart cache, got {ws_count}"
        );

        // Non-mutating dry-runs must preserve warmstart count and checkpoint exactly.
        let cp = w.checkpoint();
        let _snap = w
            .extract_forward_snapshot(0.004, &cmd, &[], &[], &[])
            .expect("dry-run snapshot");
        assert_eq!(w.narrowphase_warmstart_count(), ws_count);

        for _ in 0..15 {
            w.step(0.004, &cmd).expect("branch A");
        }
        let q_a = w.qpos().to_vec();
        let v_a = w.qvel().to_vec();

        w.restore(&cp).expect("restore");
        assert_eq!(w.narrowphase_warmstart_count(), ws_count);
        for _ in 0..15 {
            w.step(0.004, &cmd).expect("branch B");
        }
        assert_eq!(w.qpos(), q_a.as_slice(), "0-ULP qpos replay with CcdWarmStart");
        assert_eq!(w.qvel(), v_a.as_slice(), "0-ULP qvel replay with CcdWarmStart");

        w.reset_state(0.0, &q0, &v0).expect("reset_state");
        assert_eq!(w.narrowphase_warmstart_count(), 0);
    }

    #[test]
    fn raycast_and_multi_raycast_hit_primitives_convex_hulls_and_respect_exclude_link() {
        let b0 = Link::new(
            "robot",
            None,
            Se3::identity(),
            JointModel::free(),
            iso_inertia(1.0, 0.02),
        );
        let model = Arc::new(ArticulatedModel::new(vec![b0]).expect("model"));
        // Robot link 0 at (0, 0, 1.0)
        let q0 = vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0];
        let v0 = vec![0.0; 6];
        let mut w =
            RoboticsWorld::new(model, q0, v0, RoboticsWorldConfig::default()).expect("world");

        let floor_gid = w
            .add_geom(WorldGeom::new(
                None,
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Plane),
                0.5,
            ))
            .expect("floor");
        let self_gid = w
            .add_geom(WorldGeom::new(
                Some(0),
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Sphere { radius: 0.15 }),
                0.5,
            ))
            .expect("self sphere");
        let hull = Arc::new(ConvexHull::box_hull([0.2, 0.2, 0.2]).expect("hull"));
        let hull_gid = w
            .add_geom(WorldGeom::new(
                None,
                Se3::from_parts(So3::identity(), Vec3::new(1.5, 0.0, 1.0)).expect("hull pose"),
                WorldShape::Hull(hull),
                0.5,
            ))
            .expect("target hull");

        // 1. Ray downward from link 0 center (0, 0, 1.0) excluding link 0 hits floor at d = 1.0 m!
        let hit_floor = w
            .raycast([0.0, 0.0, 1.0], [0.0, 0.0, -1.0], 10.0, Some(0), true)
            .expect("ray floor")
            .expect("must hit floor");
        assert_eq!(hit_floor.geom_id, floor_gid);
        assert_eq!(hit_floor.link_index, None);
        assert!((hit_floor.distance_m - 1.0).abs() <= 1.0e-12);
        assert!((hit_floor.normal_world[2] - 1.0).abs() <= 1.0e-12);

        // 2. Ray along +X from (0, 0, 1.0) excluding link 0 hits the static ConvexHull face at x = 1.3 m!
        let hit_hull = w
            .raycast([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], 10.0, Some(0), true)
            .expect("ray hull")
            .expect("must hit hull");
        assert_eq!(hit_hull.geom_id, hull_gid);
        assert!((hit_hull.distance_m - 1.3).abs() <= 1.0e-11);
        assert!((hit_hull.point_world[0] - 1.3).abs() <= 1.0e-11);

        // 3. Ray from (-1.0, 0, 1.0) along +X without exclude hits robot sphere at x = -0.15 (d = 0.85)!
        let hit_self = w
            .raycast([-1.0, 0.0, 1.0], [1.0, 0.0, 0.0], 10.0, None, true)
            .expect("ray self")
            .expect("must hit robot sphere");
        assert_eq!(hit_self.geom_id, self_gid);
        assert_eq!(hit_self.link_index, Some(0));
        assert!((hit_self.distance_m - 0.85).abs() <= 1.0e-12);

        // 4. Multi-ray fan simultaneously hits floor, hull, and misses sky (+Z).
        let mask = RayDataFieldMask::DIST;
        let opts = MultiRayOptions {
            exclude_body: Some(1),
            cutoff: 5.0,
            field_mask: mask,
            ..MultiRayOptions::DEFAULT
        };
        let mut ws = MultiRayWorkspace::with_capacity(4);
        let mut out = MultiRayOutput::with_capacity(3, mask);
        w.multi_raycast(
            [0.0, 0.0, 1.0],
            &[[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            &opts,
            &mut ws,
            &mut out,
        )
        .expect("multi_raycast");
        assert_eq!(out.geom_ids(), &[floor_gid as i32, hull_gid as i32, -1]);
        assert!((out.distance(0).unwrap() - 1.0).abs() <= 1.0e-12);
        assert!((out.distance(1).unwrap() - 1.3).abs() <= 1.0e-11);
    }

    #[test]
    fn inverse_fd_matches_effective_mass_smooth_vel_jacobian_gravity_and_contact() {
        // Two independent slide links coupled by a fixed tendon with armature + spring + damping,
        // plus a vertical 1-DoF slider with spring + damping in gravity that can press a floor!
        let dyn0 = JointDynamicsParams::ZERO
            .with_stiffness(12.0)
            .expect("k0")
            .with_damping(2.5)
            .expect("d0");
        let dyn1 = JointDynamicsParams::ZERO
            .with_stiffness(8.0)
            .expect("k1")
            .with_damping(1.5)
            .expect("d1");
        let l0 = Link::new(
            "s0",
            None,
            Se3::identity(),
            JointModel::prismatic(Vec3::new(1.0, 0.0, 0.0), None)
                .expect("s0")
                .with_dynamics(dyn0)
                .expect("dyn0"),
            iso_inertia(2.0, 0.05),
        );
        let l1 = Link::new(
            "s1",
            None,
            Se3::identity(),
            JointModel::prismatic(Vec3::new(0.0, 0.0, 1.0), None)
                .expect("s1")
                .with_dynamics(dyn1)
                .expect("dyn1"),
            iso_inertia(3.0, 0.05),
        );
        let model = Arc::new(ArticulatedModel::new(vec![l0, l1]).expect("model"));

        // q0 = [0.40, 0.20] -> tendon length L = 1.0*0.40 - 0.5*0.20 = +0.30 > 0 (strictly outside rest_range).
        let q0 = vec![0.40, 0.20];
        let v0 = vec![0.6, -0.4];
        let a0 = vec![1.2, -0.8];
        let h = 0.01;
        let mut w = RoboticsWorld::new(
            Arc::clone(&model),
            q0.clone(),
            v0.clone(),
            RoboticsWorldConfig {
                integrator: ArticulatedIntegrator::DiscreteMetric,
                gravity_world: [0.0, 0.0, -9.81],
                ..RoboticsWorldConfig::default()
            },
        )
        .expect("world");
        let mut ten = TendonSpec::fixed("coupler", vec![(0, 1.0), (1, -0.5)]);
        ten.armature = 1.6;
        ten.cross_tree_armature_policy =
            fs_mbd::articulated::tendon::CrossTreeArmaturePolicy::AllowAndFlag;
        ten.spring = TendonSpringLaw::TwoSided {
            rest_range: [0.0, 0.0],
            stiffness: 20.0,
            damping: 3.0,
        };
        w.add_tendon(ten).expect("add tendon");
        let cmd = WorldCommand::zero(2);

        // 1. Unconstrained exact analytical verification:
        //    M_tot = [[2 + 1.6*1, 1.6*(-0.5)], [1.6*(-0.5), 3 + 1.6*0.25]] = [[3.6, -0.8], [-0.8, 3.4]]
        //    D_tot = [[2.5 + 3*1, 3*(-0.5)], [3*(-0.5), 1.5 + 3*0.25]] = [[5.5, -1.5], [-1.5, 2.25]]
        //    K_tot = [[12 + 20*1, 20*(-0.5)], [20*(-0.5), 8 + 20*0.25]] = [[32.0, -10.0], [-10.0, 13.0]]
        //    Under DiscreteMetric:
        //      DfDa = M_tot + h*D_tot + h^2*K_tot
        //      DfDv = D_tot + h*K_tot (= -smooth_vel_jacobian + h*K_tot)
        //      DfDq = K_tot
        let jac = w
            .inverse_fd(h, &cmd, &a0, InverseFdConfig::default())
            .expect("inverse_fd");
        assert_eq!(w.qpos(), q0.as_slice(), "inverse_fd must not mutate qpos");
        assert_eq!(w.qvel(), v0.as_slice(), "inverse_fd must not mutate qvel");

        let sv = w
            .smooth_vel_jacobian(&cmd, &[], SmoothVelJacobianConfig::default())
            .expect("smooth_vel_jacobian");

        let m_tot = [[3.6, -0.8], [-0.8, 3.4]];
        let d_tot = [[5.5, -1.5], [-1.5, 2.25]];
        let k_tot = [[32.0, -10.0], [-10.0, 13.0]];
        for r in 0..2 {
            for c in 0..2 {
                let exp_da = m_tot[r][c] + h * d_tot[r][c] + h * h * k_tot[r][c];
                let exp_dv = -sv.at(r, c).unwrap() + h * k_tot[r][c];
                let exp_dq = k_tot[r][c];
                assert!(
                    (jac.df_da_at(r, c) - exp_da).abs() < 1.0e-7,
                    "DfDa[{r},{c}]={} != {exp_da}",
                    jac.df_da_at(r, c)
                );
                assert!(
                    (jac.df_dv_at(r, c) - exp_dv).abs() < 1.0e-6,
                    "DfDv[{r},{c}]={} != {exp_dv}",
                    jac.df_dv_at(r, c)
                );
                assert!(
                    (jac.df_dq_at(r, c) - exp_dq).abs() < 1.0e-6,
                    "DfDq[{r},{c}]={} != {exp_dq}",
                    jac.df_dq_at(r, c)
                );
            }
        }

        // 2. Add a floor plane & sphere on link 1 in active contact (z=0.08, r=0.10 -> 2 cm penetration):
        //    active contact constraint strictly increases DfDa[1, 1] and DfDq[1, 1]!
        w.add_geom(WorldGeom::new(
            None,
            Se3::identity(),
            WorldShape::Primitive(ColliderShape::Plane),
            0.5,
        ))
        .expect("floor");
        w.add_geom(WorldGeom::new(
            Some(1),
            Se3::identity(),
            WorldShape::Primitive(ColliderShape::Sphere { radius: 0.10 }),
            0.5,
        ))
        .expect("foot");
        w.set_qpos_qvel_in_place_for_fd(&[0.25, 0.08], &[0.0, -0.1]);
        let jac_con = w
            .inverse_fd(h, &cmd, &[0.0, -2.0], InverseFdConfig::default())
            .expect("contact inverse_fd");
        let free_da11 = m_tot[1][1] + h * d_tot[1][1] + h * h * k_tot[1][1];
        assert!(
            jac_con.df_da_at(1, 1) > free_da11 + 1.0,
            "active floor contact must add positive-definite compliance stiffness to DfDa[1,1]: got {} vs free {free_da11}",
            jac_con.df_da_at(1, 1)
        );
        assert!(
            jac_con.df_dq_at(1, 1) > k_tot[1][1] + 10.0,
            "active floor contact must add positive normal stiffness to DfDq[1,1]: got {} vs free {}",
            jac_con.df_dq_at(1, 1),
            k_tot[1][1]
        );
    }

    #[test]
    fn manifold_cache_tracks_persistence_accelerates_dual_pgs_evicts_on_liftoff_and_replays_0_ulp() {
        let model = Arc::new(
            ArticulatedModel::new(vec![Link::new(
                "sliding_box",
                None,
                Se3::identity(),
                JointModel::free(),
                iso_inertia(2.0, 0.04),
            )])
            .expect("box model"),
        );
        let make_world = |enable_manifold_warmstart: bool| {
            let mut w = RoboticsWorld::new(
                Arc::clone(&model),
                vec![0.0, 0.0, 0.098, 1.0, 0.0, 0.0, 0.0],
                vec![0.35, 0.0, 0.0, 0.0, 0.0, 0.0],
                RoboticsWorldConfig {
                    gravity_world: [0.0, 0.0, -9.81],
                    solver_lane: RoboticsSolverLane::DualCoupledCones {
                        encoding: ConeEncoding::Elliptic,
                        solver: PgsNesterovConfig {
                            max_iterations: 200,
                            tolerance: 1.0e-11,
                            ..PgsNesterovConfig::default()
                        },
                    },
                    enable_primal_warmstart: false,
                    enable_manifold_warmstart,
                    ..RoboticsWorldConfig::default()
                },
            )
            .expect("world");
            w.add_geom(WorldGeom::new(
                None,
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Plane),
                0.6,
            ))
            .expect("floor");
            w.add_geom(WorldGeom::new(
                Some(0),
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Box {
                    half_extents: [0.10, 0.10, 0.10],
                }),
                0.6,
            ))
            .expect("box");
            w
        };

        let mut w_warm = make_world(true);
        let mut w_cold = make_world(false);
        let h = 0.002;
        // Steady tangential push keeps all 4 box corners sliding/sticking across steps.
        let mut push_cmd = WorldCommand::zero(6);
        push_cmd.qfrc_applied[0] = 6.0;

        let mut warm_iters = 0usize;
        let mut cold_iters = 0usize;
        for step in 0..15 {
            let rep_w = w_warm.step(h, &push_cmd).expect("warm step");
            let rep_c = w_cold.step(h, &push_cmd).expect("cold step");
            warm_iters += rep_w.pgs_receipt.expect("pgs").iterations;
            cold_iters += rep_c.pgs_receipt.expect("pgs").iterations;
            let active_w: Vec<&ContactOutcome> = w_warm
                .last_contacts()
                .iter()
                .filter(|c| c.normal_force_n > 0.0)
                .collect();
            assert!(!active_w.is_empty(), "box must stay on floor at step {step}");
            if step == 0 {
                assert!(active_w.iter().all(|c| c.persistence_age_steps == 1));
                assert!(active_w.iter().all(|c| c.manifold_match == ManifoldMatchKind::New));
            } else {
                // Every persistent corner increments age monotonically across sliding steps.
                assert!(
                    active_w.iter().any(|c| c.persistence_age_steps >= (step as u64) + 1),
                    "expected persistent age >= {} at step {step}, got {:?}",
                    step + 1,
                    active_w
                        .iter()
                        .map(|c| (c.persistence_age_steps, c.manifold_match))
                        .collect::<Vec<_>>()
                );
            }
        }
        assert!(
            w_warm.manifold_cache_len() > 0,
            "manifold cache must retain active box corners"
        );
        assert_eq!(w_cold.manifold_cache_len(), 0);
        assert!(
            warm_iters < cold_iters,
            "parallel-transported manifold warmstart must strictly cut dual PGS iterations: warm={warm_iters} vs cold={cold_iters}"
        );
        assert!(
            (w_warm.qpos()[0] - w_cold.qpos()[0]).abs() < 1.0e-5,
            "warmstarted trajectory must match cold trajectory: warm={} cold={}",
            w_warm.qpos()[0],
            w_cold.qpos()[0]
        );

        // Non-mutating dry-run check: preview_substep and check_fwdinv must NOT mutate manifold_cache!
        let cache_before = w_warm.manifold_cache().clone();
        w_warm.prepare_substep(h, &push_cmd).expect("prepare");
        let _ = w_warm.preview_substep(&[]).expect("preview");
        assert_eq!(w_warm.manifold_cache(), &cache_before);
        let _ = w_warm.check_fwdinv(h, &push_cmd, 1.0e-5).expect("fwdinv");
        assert_eq!(w_warm.manifold_cache(), &cache_before);

        // 0-ULP checkpoint/restore replay across DualCoupledCones + ContactManifoldCache!
        let cp = w_warm.checkpoint();
        for _ in 0..5 {
            w_warm.step(h, &push_cmd).expect("branch A");
        }
        let q_a: Vec<u64> = w_warm.qpos().iter().map(|v| v.to_bits()).collect();
        let ages_a: Vec<u64> = w_warm
            .last_contacts()
            .iter()
            .map(|c| c.persistence_age_steps)
            .collect();
        w_warm.restore(&cp).expect("restore");
        for _ in 0..5 {
            w_warm.step(h, &push_cmd).expect("branch B");
        }
        let q_b: Vec<u64> = w_warm.qpos().iter().map(|v| v.to_bits()).collect();
        let ages_b: Vec<u64> = w_warm
            .last_contacts()
            .iter()
            .map(|c| c.persistence_age_steps)
            .collect();
        assert_eq!(q_a, q_b, "DualCoupledCones + ContactManifoldCache must replay 0-ULP");
        assert_eq!(ages_a, ages_b);

        // Lift off floor -> all witnesses cleanly evicted (zero sticky ghost impulse).
        w_warm
            .set_qpos_qvel_in_place_for_fd(&[0.0, 0.0, 0.50, 1.0, 0.0, 0.0, 0.0], &[0.0; 6]);
        w_warm
            .step(h, &WorldCommand::zero(6))
            .expect("airborne step");
        assert_eq!(
            w_warm.manifold_cache_len(),
            0,
            "airborne separation must evict all cached witnesses"
        );
        assert!(w_warm.last_manifold_commit_receipt().evicted_count > 0);
    }

    #[test]
    fn parallel_islands_matches_monolithic_is_0_ulp_across_threads_and_gates_skip_qacc_smooth() {
        // 4 independent kinematic trees: 3 dynamic boxes spaced apart on a floor + 1 unconstrained airborne body.
        let model = Arc::new(
            ArticulatedModel::new(vec![
                Link::new("box_0", None, Se3::identity(), JointModel::free(), iso_inertia(1.5, 0.03)),
                Link::new("box_1", None, Se3::identity(), JointModel::free(), iso_inertia(2.0, 0.04)),
                Link::new("box_2", None, Se3::identity(), JointModel::free(), iso_inertia(2.5, 0.05)),
                Link::new("flyer", None, Se3::identity(), JointModel::free(), iso_inertia(1.0, 0.02)),
            ])
            .expect("4-tree model"),
        );
        let q0 = vec![
            -1.0, 0.0, 0.098, 1.0, 0.0, 0.0, 0.0, // box_0 on floor
             0.0, 0.0, 0.098, 1.0, 0.0, 0.0, 0.0, // box_1 on floor
             1.0, 0.0, 0.098, 1.0, 0.0, 0.0, 0.0, // box_2 on floor
             0.0, 2.0, 2.500, 1.0, 0.0, 0.0, 0.0, // flyer airborne (unconstrained)
        ];
        let v0 = vec![
            0.30, 0.0, 0.0, 0.0, 0.0, 0.0, //
           -0.25, 0.1, 0.0, 0.0, 0.0, 0.0, //
            0.15,-0.2, 0.0, 0.0, 0.0, 0.0, //
            0.50, 0.2, 0.3, 0.1,-0.2, 0.4,
        ];
        let build_world = |lane: RoboticsSolverLane,
                           use_spheres: bool,
                           enable_island_decomposition: bool,
                           island_solver_threads: usize,
                           enable_skip_qacc_smooth: bool| {
            let mut w = RoboticsWorld::new(
                Arc::clone(&model),
                q0.clone(),
                v0.clone(),
                RoboticsWorldConfig {
                    gravity_world: [0.0, 0.0, -9.81],
                    solver_lane: lane,
                    enable_island_decomposition,
                    island_solver_threads,
                    enable_skip_qacc_smooth,
                    ..RoboticsWorldConfig::default()
                },
            )
            .expect("world");
            w.add_geom(WorldGeom::new(
                None,
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Plane),
                0.5,
            ))
            .expect("floor");
            for li in 0..4 {
                let shape = if use_spheres {
                    WorldShape::Primitive(ColliderShape::Sphere { radius: 0.10 })
                } else {
                    WorldShape::Primitive(ColliderShape::Box {
                        half_extents: [0.10, 0.10, 0.10],
                    })
                };
                w.add_geom(WorldGeom::new(Some(li), Se3::identity(), shape, 0.5))
                    .expect("geom");
            }
            w
        };

        let mut cmd = WorldCommand::zero(24);
        cmd.qfrc_applied[0] = 4.0;
        cmd.qfrc_applied[6] = -5.0;
        cmd.qfrc_applied[12] = 6.0;
        cmd.qfrc_applied[20] = 9.81; // counter gravity on airborne flyer
        let h = 0.002;

        // 1. Test:
        //    (a) PrimalCoupledCones on 4-corner multi-contact boxes (< 1e-9 vs monolithic),
        //    (b) DualCoupledCones on spheres (exact unique-contact < 1e-11 vs monolithic),
        //    (c) DualCoupledCones (Nesterov+shuffle) on 4-corner boxes (< 1e-4 vs monolithic, 0-ULP 1 vs 4 threads, exact fwdinv).
        for (lane, use_spheres, pos_tol) in [
            (
                RoboticsSolverLane::PrimalCoupledCones {
                    encoding: ConeEncoding::Elliptic,
                    solver: PrimalSolverConfig {
                        tolerance: 1.0e-12,
                        ..PrimalSolverConfig::default()
                    },
                },
                false,
                1.0e-9,
            ),
            (
                RoboticsSolverLane::DualCoupledCones {
                    encoding: ConeEncoding::Elliptic,
                    solver: PgsNesterovConfig {
                        max_iterations: 400,
                        tolerance: 1.0e-18,
                        enable_nesterov: false,
                        enable_shuffle: false,
                        ..PgsNesterovConfig::default()
                    },
                },
                true,
                1.0e-11,
            ),
            (
                RoboticsSolverLane::DualCoupledCones {
                    encoding: ConeEncoding::Elliptic,
                    solver: PgsNesterovConfig {
                        max_iterations: 400,
                        tolerance: 1.0e-14,
                        ..PgsNesterovConfig::default()
                    },
                },
                false,
                1.0e-4,
            ),
        ] {
            let mut w_mono = build_world(lane, use_spheres, false, 1, false);
            let mut w_isl1 = build_world(lane, use_spheres, true, 1, false);
            let mut w_isl4 = build_world(lane, use_spheres, true, 4, false);
            for _ in 0..6 {
                w_mono.step(h, &cmd).expect("mono step");
                w_isl1.step(h, &cmd).expect("isl1 step");
                w_isl4.step(h, &cmd).expect("isl4 step");
            }
            let r1 = w_isl1.last_island_step_receipt();
            let r4 = w_isl4.last_island_step_receipt();
            assert_eq!(r1.island_count, 3);
            assert_eq!(r1.unconstrained_awake_trees, 1);
            assert_eq!(r1.threads_used, 1);
            assert_eq!(r4.island_count, 3);
            assert_eq!(r4.unconstrained_awake_trees, 1);
            assert_eq!(r4.threads_used, 3);

            // 0-ULP bit-exactness across 1 vs 4 threads!
            assert_eq!(
                w_isl1.qpos().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                w_isl4.qpos().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "0-ULP qpos mismatch across 1 vs 4 island threads ({lane:?})"
            );
            assert_eq!(
                w_isl1.qvel().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                w_isl4.qvel().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "0-ULP qvel mismatch across 1 vs 4 island threads ({lane:?})"
            );
            // Physical equivalence against monolithic solve!
            for i in 0..w_mono.qpos().len() {
                assert!(
                    (w_mono.qpos()[i] - w_isl4.qpos()[i]).abs() < pos_tol,
                    "mono vs island qpos[{i}] mismatch ({lane:?}, spheres={use_spheres}): mono={} isl={}",
                    w_mono.qpos()[i],
                    w_isl4.qpos()[i]
                );
            }
            // Algebraic fwdinv parity on PrimalCoupledCones (associated-cone inverse oracle),
            // and dual cone feasibility + convergence on non-associated DualCoupledCones!
            match lane {
                RoboticsSolverLane::PrimalCoupledCones { .. } => {
                    let audit = w_isl4.check_fwdinv(h, &cmd, 1.0e-5).expect("fwdinv");
                    assert!(
                        audit.receipt.passed,
                        "fwdinv failed on primal island world: linf={}",
                        audit.receipt.linf_abs_err
                    );
                }
                RoboticsSolverLane::DualCoupledCones { .. } => {
                    let pgs = w_isl4.last_pgs_receipt().expect("pgs receipt");
                    assert!(pgs.converged, "dual island PGS must converge");
                }
                RoboticsSolverLane::DualScalarBox => {}
            }
        }

        // 2. Opt-in MuJoCo H3 `enable_skip_qacc_smooth` fires on ALL 3 constrained awake islands
        //    under PrimalCoupledCones even while the 4th tree is completely unconstrained!
        let primal_lane = RoboticsSolverLane::PrimalCoupledCones {
            encoding: ConeEncoding::Elliptic,
            solver: PrimalSolverConfig {
                tolerance: 1.0e-12,
                ..PrimalSolverConfig::default()
            },
        };
        let mut w_skip = build_world(primal_lane, false, true, 4, true);
        let mut w_noskip = build_world(primal_lane, false, true, 4, false);
        for step in 0..5 {
            w_skip.step(h, &cmd).expect("skip step");
            w_noskip.step(h, &cmd).expect("noskip step");
            if step >= 1 {
                let rec = w_skip.last_island_step_receipt();
                assert_eq!(rec.island_count, 3);
                assert_eq!(rec.unconstrained_awake_trees, 1);
                assert_eq!(rec.qacc_smooth_skipped_islands, 3);
                assert_eq!(rec.skip_reason, QaccSmoothSkipReason::Eligible);
            }
        }
        for i in 0..w_skip.qpos().len() {
            assert!(
                (w_skip.qpos()[i] - w_noskip.qpos()[i]).abs() < 1.0e-9,
                "skip_qacc_smooth qpos[{i}] drift: {} vs {}",
                w_skip.qpos()[i],
                w_noskip.qpos()[i]
            );
        }
    }

    #[test]
    fn parallel_narrowphase_is_0_ulp_bit_exact_across_1_vs_4_threads_with_hulls_and_warmstart() {
        let hull = Arc::new(
            ConvexHull::from_points(&[
                [-0.08, -0.08, -0.08],
                [0.08, -0.08, -0.08],
                [-0.08, 0.08, -0.08],
                [0.08, 0.08, -0.08],
                [-0.08, -0.08, 0.08],
                [0.08, -0.08, 0.08],
                [-0.08, 0.08, 0.08],
                [0.08, 0.08, 0.08],
            ])
            .expect("hull"),
        );
        let model = Arc::new(
            ArticulatedModel::new(vec![
                Link::new("b0", None, Se3::identity(), JointModel::free(), iso_inertia(1.5, 0.03)),
                Link::new("b1", None, Se3::identity(), JointModel::free(), iso_inertia(1.8, 0.03)),
                Link::new("b2", None, Se3::identity(), JointModel::free(), iso_inertia(2.0, 0.04)),
                Link::new("b3", None, Se3::identity(), JointModel::free(), iso_inertia(1.2, 0.02)),
                Link::new("b4", None, Se3::identity(), JointModel::free(), iso_inertia(1.6, 0.03)),
                Link::new("b5", None, Se3::identity(), JointModel::free(), iso_inertia(1.4, 0.02)),
            ])
            .expect("6-body model"),
        );
        let q0 = vec![
            -0.12, 0.0, 0.095, 1.0, 0.0, 0.0, 0.0, // b0 colliding with floor & approaching b1
             0.12, 0.0, 0.095, 1.0, 0.0, 0.0, 0.0, // b1 colliding with floor & b0
             0.80, 0.0, 0.078, 1.0, 0.0, 0.0, 0.0, // b2 hull on floor
             0.80, 0.0, 0.235, 1.0, 0.0, 0.0, 0.0, // b3 hull stacked on b2
            -0.80, 0.0, 0.095, 1.0, 0.0, 0.0, 0.0, // b4 capsule on floor
             0.00, 0.8, 0.095, 1.0, 0.0, 0.0, 0.0, // b5 sphere on floor
        ];
        let v0 = vec![
             0.8, 0.0, 0.0, 0.0, 0.0, 0.0, // b0 moves +X into b1
            -0.8, 0.0, 0.0, 0.0, 0.0, 0.0, // b1 moves -X into b0
             0.1, 0.0, 0.0, 0.0, 0.0, 0.0, // b2
            -0.1, 0.1, 0.0, 0.0, 0.0, 0.0, // b3
             0.3,-0.2, 0.0, 0.0, 0.0, 0.0, // b4
            -0.2, 0.3, 0.0, 0.0, 0.0, 0.0, // b5
        ];
        let build = |threads: usize| {
            let mut w = RoboticsWorld::new(
                Arc::clone(&model),
                q0.clone(),
                v0.clone(),
                RoboticsWorldConfig {
                    gravity_world: [0.0, 0.0, -9.81],
                    narrowphase_threads: threads,
                    island_solver_threads: threads,
                    enable_narrowphase_warmstart: true,
                    enable_manifold_warmstart: true,
                    ..RoboticsWorldConfig::default()
                },
            )
            .expect("world");
            w.add_geom(WorldGeom::new(
                None,
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Plane),
                0.5,
            ))
            .expect("floor");
            w.add_geom(WorldGeom::new(
                Some(0),
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Box {
                    half_extents: [0.10, 0.10, 0.10],
                }),
                0.5,
            ))
            .expect("b0");
            w.add_geom(WorldGeom::new(
                Some(1),
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Box {
                    half_extents: [0.10, 0.10, 0.10],
                }),
                0.5,
            ))
            .expect("b1");
            w.add_geom(WorldGeom::new(
                Some(2),
                Se3::identity(),
                WorldShape::Hull(Arc::clone(&hull)),
                0.5,
            ))
            .expect("b2");
            w.add_geom(WorldGeom::new(
                Some(3),
                Se3::identity(),
                WorldShape::Hull(Arc::clone(&hull)),
                0.5,
            ))
            .expect("b3");
            w.add_geom(WorldGeom::new(
                Some(4),
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Capsule {
                    radius: 0.05,
                    half_length: 0.05,
                }),
                0.5,
            ))
            .expect("b4");
            w.add_geom(WorldGeom::new(
                Some(5),
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Sphere { radius: 0.10 }),
                0.5,
            ))
            .expect("b5");
            w
        };

        let mut w1 = build(1);
        let mut w4 = build(4);
        let cmd = WorldCommand::zero(36);
        for step in 0..20 {
            let r1 = w1.step(0.003, &cmd).expect("step 1");
            let r4 = w4.step(0.003, &cmd).expect("step 4");
            assert_eq!(r1.contact_count, r4.contact_count, "step {step} contact_count");
            assert_eq!(r1.contacts_culled, r4.contacts_culled, "step {step} culled");
            assert_eq!(
                w1.narrowphase_warmstart_count(),
                w4.narrowphase_warmstart_count(),
                "step {step} ccd_warmstarts"
            );
            assert_eq!(
                w1.manifold_cache_len(),
                w4.manifold_cache_len(),
                "step {step} manifold_cache"
            );
            assert_eq!(
                w1.qpos().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                w4.qpos().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "0-ULP qpos mismatch across 1 vs 4 narrowphase+island threads at step {step}"
            );
            assert_eq!(
                w1.qvel().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                w4.qvel().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "0-ULP qvel mismatch across 1 vs 4 narrowphase+island threads at step {step}"
            );
        }
        assert!(w4.narrowphase_warmstart_count() > 0);
        assert!(w4.manifold_cache_len() > 0);
        // Boxes b0 and b1 collided head-on and did NOT pass through each other!
        assert!(w4.qpos()[0] < w4.qpos()[7] - 0.18);
    }

    #[test]
    fn unsymmetric_implicit_full_tree_lu_matches_fd_and_fwdinv_with_coriolis_and_contact() {
        // 2-DOF spatial gimbal + off-axis rotor arm (strong asymmetric Coriolis/gyroscopic
        // cross-joint coupling ∂bias/∂v != (∂bias/∂v)^T) + sleeping sibling free box!
        let j0 = JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None)
            .expect("j0")
            .with_dynamics(JointDynamicsParams::ZERO.with_damping(0.35).expect("b0"))
            .expect("j0 dyn");
        let l0 = Link::new(
            "gimbal_yaw",
            None,
            Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, 0.8)).expect("se3_0"),
            j0,
            SpatialInertia::new(
                1.5,
                Vec3::new(0.18, 0.0, 0.0),
                Mat3 {
                    m: [0.03, 0.0, 0.0, 0.0, 0.06, 0.0, 0.0, 0.0, 0.08],
                },
            )
            .expect("i0"),
        );

        let j1 = JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None)
            .expect("j1")
            .with_dynamics(JointDynamicsParams::ZERO.with_damping(0.25).expect("b1"))
            .expect("j1 dyn");
        let l1 = Link::new(
            "gimbal_pitch",
            Some(0),
            Se3::from_parts(So3::identity(), Vec3::new(0.30, 0.0, 0.0)).expect("se3_1"),
            j1,
            SpatialInertia::new(
                2.0,
                Vec3::new(0.22, 0.05, -0.04),
                Mat3 {
                    m: [0.04, 0.0, 0.0, 0.0, 0.09, 0.0, 0.0, 0.0, 0.12],
                },
            )
            .expect("i1"),
        );

        // Tree 1: sibling free box resting on ground (verifies sleep + contact under ImplicitFull).
        let l2 = Link::new(
            "sibling_box",
            None,
            Se3::identity(),
            JointModel::free(),
            iso_inertia(1.0, 0.01),
        );

        let model = Arc::new(
            ArticulatedModel::new(vec![l0, l1, l2]).expect("gimbal + sibling model"),
        );
        // Fast-spinning initial velocities on tree 0 (strong Coriolis/gyro) & settled tree 1.
        let q0 = vec![0.4, -0.5, 2.0, 0.0, 0.10, 1.0, 0.0, 0.0, 0.0];
        let v0 = vec![18.0, -14.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let cfg = RoboticsWorldConfig {
            integrator: ArticulatedIntegrator::ImplicitFull,
            enable_sleep: true,
            ..RoboticsWorldConfig::default()
        };
        let mut world = RoboticsWorld::new(Arc::clone(&model), q0.clone(), v0.clone(), cfg)
            .expect("build ImplicitFull world");
        world
            .add_geom(WorldGeom::new(
                None,
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Plane),
                0.6,
            ))
            .expect("floor");
        world
            .add_geom(WorldGeom::new(
                Some(2),
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Box {
                    half_extents: [0.1, 0.1, 0.1],
                }),
                0.6,
            ))
            .expect("box");

        let dt = 0.01;
        let mut cmd = WorldCommand::zero(8);
        cmd.qfrc_applied[0] = 2.5;
        cmd.qfrc_applied[1] = -1.8;
        cmd.act_damping[0] = 0.4;
        cmd.act_damping[1] = 0.2;

        // 1. Compare tree-sparse LU acceleration against central-FD `(M - h * qDeriv_fd) a = f`!
        let nv = 8usize;
        let m_dense = world.full_mass_matrix().expect("mass");
        let bias0 = world.bias_forces().expect("bias0");
        // Verify off-diagonal asymmetry of ∂bias/∂v on the 2x2 gimbal block.
        let eps = 1.0e-7;
        let mut dbias_dv = [[0.0_f64; 2]; 2];
        for col in 0..2 {
            let mut vp = v0.clone();
            let mut vm = v0.clone();
            vp[col] += eps;
            vm[col] -= eps;
            world.reset_state(0.0, &q0, &vp).unwrap();
            let bp = world.bias_forces().unwrap();
            world.reset_state(0.0, &q0, &vm).unwrap();
            let bm = world.bias_forces().unwrap();
            for row in 0..2 {
                dbias_dv[row][col] = (bp[row] - bm[row]) / (2.0 * eps);
            }
        }
        assert!(
            (dbias_dv[0][1] - dbias_dv[1][0]).abs() > 0.1,
            "gimbal must exhibit strong asymmetric Coriolis/gyro velocity coupling: {dbias_dv:?}"
        );

        world.reset_state(0.0, &q0, &v0).unwrap();
        // Run exact fwdinv audit under ImplicitFull BEFORE stepping!
        let audit = world
            .check_fwdinv(dt, &cmd, 1.0e-8)
            .expect("check_fwdinv ImplicitFull");
        assert!(
            audit.receipt.passed && audit.receipt.linf_abs_err < 1.0e-10,
            "ImplicitFull fwdinv residual must vanish to machine precision: {:?}",
            audit.receipt
        );

        // Step once and verify exact `(M - h * qDeriv_fd) * qacc == f` on the 2-DOF gimbal block!
        let _rep = world.step(dt, &cmd).expect("step ImplicitFull");
        let a_lu = [
            (world.qvel()[0] - v0[0]) / dt,
            (world.qvel()[1] - v0[1]) / dt,
        ];
        let damp = [0.35 + 0.4, 0.25 + 0.2];
        let rhs = [
            cmd.qfrc_applied[0] - damp[0] * v0[0] - bias0[0],
            cmd.qfrc_applied[1] - damp[1] * v0[1] - bias0[1],
        ];
        for row in 0..2 {
            let mut lhs = 0.0;
            for col in 0..2 {
                let d_entry = if row == col { -damp[row] } else { 0.0 } - dbias_dv[row][col];
                let a_entry = m_dense[row * nv + col] - dt * d_entry;
                lhs += a_entry * a_lu[col];
            }
            assert!(
                (lhs - rhs[row]).abs() < 1.0e-6,
                "row {row}: TreeSparseLuFactor (M - h*qDeriv)*a = {lhs} must match RHS = {} (err={})",
                rhs[row],
                (lhs - rhs[row]).abs()
            );
        }

        // Verify ImplicitFull vs symmetric ImplicitFast actually differs due to asymmetric ∂bias/∂v!
        let mut world_fast = RoboticsWorld::new(
            Arc::clone(&model),
            q0.clone(),
            v0.clone(),
            RoboticsWorldConfig {
                integrator: ArticulatedIntegrator::ImplicitFast,
                enable_sleep: true,
                ..RoboticsWorldConfig::default()
            },
        )
        .unwrap();
        world_fast.step(dt, &cmd).unwrap();
        let diff = (world.qvel()[0] - world_fast.qvel()[0]).abs()
            + (world.qvel()[1] - world_fast.qvel()[1]).abs();
        assert!(
            diff > 1.0e-3,
            "ImplicitFull must capture off-diagonal Coriolis/gyro velocity coupling omitted by ImplicitFast (diff={diff})"
        );

        // Multi-step stability with floor contact on sibling free box.
        for _ in 0..40 {
            world.step(dt, &cmd).expect("multi-step ImplicitFull");
        }
        assert!(world.qpos().iter().all(|v| v.is_finite()));
        assert!(world.qvel().iter().all(|v| v.is_finite()));
        assert!(
            world.qpos()[4] > 0.08,
            "sibling box must rest cleanly on floor under ImplicitFull"
        );

        // Fresh-eyes regression: branched 2-finger tree (same tree ID 0, sibling branches!)
        // coupled by a damped tendon with armature must run cleanly under ImplicitFull
        // (lumping off-branch couplings onto the diagonal without OutOfSparsity) and
        // close check_fwdinv to machine precision!
        let palm = Link::new(
            "palm",
            None,
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).expect("palm"),
            iso_inertia(1.0, 0.02),
        );
        let finger_l = Link::new(
            "finger_l",
            Some(0),
            Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.08, 0.0)).expect("fl"),
            JointModel::revolute(Vec3::new(1.0, 0.0, 0.0), None).expect("flj"),
            iso_inertia(0.4, 0.005),
        );
        let finger_r = Link::new(
            "finger_r",
            Some(0),
            Se3::from_parts(So3::identity(), Vec3::new(0.0, -0.08, 0.0)).expect("fr"),
            JointModel::revolute(Vec3::new(1.0, 0.0, 0.0), None).expect("frj"),
            iso_inertia(0.4, 0.005),
        );
        let gripper = Arc::new(ArticulatedModel::new(vec![palm, finger_l, finger_r]).expect("grip"));
        let mut gworld = RoboticsWorld::new(
            Arc::clone(&gripper),
            vec![0.1, 0.25, -0.2],
            vec![1.5, -2.0, 2.5],
            RoboticsWorldConfig {
                integrator: ArticulatedIntegrator::ImplicitFull,
                ..RoboticsWorldConfig::default()
            },
        )
        .expect("gworld");
        let mut diff_tendon = TendonSpec::fixed("diff_fingers", vec![(1, 1.0), (2, -1.0)]);
        diff_tendon.spring = TendonSpringLaw::TwoSided {
            rest_range: [0.0, 0.0],
            stiffness: 12.0,
            damping: 0.8,
        };
        diff_tendon.armature = 0.05;
        gworld.add_tendon(diff_tendon).expect("add cross-branch tendon");
        let gcmd = WorldCommand::zero(3);
        let gaud = gworld
            .check_fwdinv(0.005, &gcmd, 1.0e-8)
            .expect("branched tendon ImplicitFull fwdinv");
        assert!(
            gaud.receipt.passed && gaud.receipt.linf_abs_err < 1.0e-10,
            "branched tendon ImplicitFull fwdinv failed: {:?}",
            gaud.receipt
        );
        gworld
            .step(0.005, &gcmd)
            .expect("branched tendon ImplicitFull step");
        assert!(gworld.qvel().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn wave106_hull_mesh_bowl_tall_heightfield_dynamics_and_tactile_hull_heightfield() {
        use fs_geom::heightfield::{HeightFieldChart, HeightFieldExtent};
        use fs_query::hull::ConvexHull;
        use fs_query::sdf::octree_sdf::TriangleBvh;
        use crate::tactile::{
            SlipReduction, TactileEvalConfig, TactileScratch, TactileTaxelDescriptor,
            TactileTaxelSensor,
        };

        // 1. Dynamic ConvexHull cube dropped onto a large 2-triangle TriangleMesh floor:
        //    must land cleanly at z ~= 0.10 m with ZERO pass-through!
        let floor_verts = vec![
            [-2.0, -2.0, 0.0],
            [2.0, -2.0, 0.0],
            [2.0, 2.0, 0.0],
            [-2.0, 2.0, 0.0],
        ];
        let floor_tris = vec![[0usize, 1, 2], [0, 2, 3]];
        let floor_bvh = Arc::new(TriangleBvh::from_mesh(&floor_verts, &floor_tris).expect("floor"));
        let box_hull = Arc::new(ConvexHull::box_hull([0.10, 0.10, 0.10]).expect("hull"));

        let link = Link::new(
            "cube",
            None,
            Se3::identity(),
            JointModel::free(),
            iso_inertia(1.0, 0.01),
        );
        let model = Arc::new(ArticulatedModel::new(vec![link]).expect("model"));
        let mut q0 = vec![0.0; 7];
        q0[2] = 0.22; // start 0.12 m above floor
        q0[3] = 1.0; // identity quaternion w=1
        let mut world = RoboticsWorld::new(
            Arc::clone(&model),
            q0,
            vec![0.0; 6],
            RoboticsWorldConfig::default(),
        )
        .expect("world");
        world
            .add_geom(WorldGeom::new(
                None,
                Se3::identity(),
                WorldShape::TriangleMesh(floor_bvh),
                0.7,
            ))
            .expect("floor geom");
        world
            .add_geom(WorldGeom::new(
                Some(0),
                Se3::identity(),
                WorldShape::Hull(Arc::clone(&box_hull)),
                0.7,
            ))
            .expect("hull geom");

        let cmd = WorldCommand::zero(6);
        let mut saw_contact = false;
        for _ in 0..160 {
            let rep = world.step(0.004, &cmd).expect("step mesh-hull");
            if rep.contact_count > 0 {
                saw_contact = true;
            }
        }
        let z_rest = world.qpos()[2];
        assert!(saw_contact, "ConvexHull cube must contact TriangleMesh floor");
        assert!(
            z_rest > 0.085 && z_rest < 0.125,
            "ConvexHull cube fell through or bounced off TriangleMesh floor: z={z_rest}"
        );

        // 2. Dynamic ConvexHull cube dropped into a ParametricSdf::Bowl:
        //    must settle inside the bowl cavity (inner bottom at z = -0.28) with zero pass-through!
        let mut q_bowl = vec![0.0; 7];
        q_bowl[2] = -0.05;
        q_bowl[3] = 1.0;
        let mut bworld = RoboticsWorld::new(
            Arc::clone(&model),
            q_bowl,
            vec![0.0; 6],
            RoboticsWorldConfig::default(),
        )
        .expect("bowl world");
        bworld
            .add_geom(WorldGeom::new(
                None,
                Se3::identity(),
                WorldShape::ParametricSdf(ParametricSdf::Bowl {
                    radius_m: 0.30,
                    wall_half_thickness_m: 0.02,
                    rim_height_m: 0.0,
                }),
                0.6,
            ))
            .expect("bowl geom");
        let small_hull = Arc::new(ConvexHull::box_hull([0.07, 0.07, 0.07]).expect("small hull"));
        bworld
            .add_geom(WorldGeom::new(
                Some(0),
                Se3::identity(),
                WorldShape::Hull(Arc::clone(&small_hull)),
                0.6,
            ))
            .expect("small hull geom");
        let mut bowl_contacts = 0usize;
        for _ in 0..180 {
            let rep = bworld.step(0.004, &cmd).expect("step hull-bowl");
            bowl_contacts += rep.contact_count;
        }
        let z_bowl = bworld.qpos()[2];
        assert!(bowl_contacts > 0, "ConvexHull cube must contact ParametricSdf::Bowl");
        // Cube corners touch inner radius 0.28: z_center ~= -(sqrt(0.28^2 - 2*0.07^2) - 0.07) ~= -0.192 m.
        assert!(
            z_bowl > -0.24 && z_bowl < -0.12,
            "ConvexHull cube fell through ParametricSdf::Bowl: z={z_bowl}"
        );

        // 3. Dynamic ParametricSdf::Torus dropped onto a TALL HeightField plateau at z = 2.0 m
        //    (max_elevation_m = 2.0 > 1.0, proving BOTH HeightField-Sdf narrowphase AND the
        //    SAP broadphase HeightField max_elevation_m fix!).
        let tall_hf = Arc::new(
            HeightFieldChart::new(
                5,
                5,
                HeightFieldExtent {
                    size_x_m: 2.0,
                    size_y_m: 2.0,
                    elev_scale_m: 1.0,
                    base_thickness_m: 0.5,
                },
                vec![2.0; 25],
            )
            .expect("tall 2m hf"),
        );
        let mut q_torus = vec![0.0; 7];
        q_torus[2] = 2.16; // start 0.11 m above 2.0 m plateau (minor_r = 0.05)
        q_torus[3] = 1.0;
        let mut tworld = RoboticsWorld::new(
            Arc::clone(&model),
            q_torus,
            vec![0.0; 6],
            RoboticsWorldConfig::default(),
        )
        .expect("torus world");
        tworld
            .add_geom(WorldGeom::new(
                None,
                Se3::identity(),
                WorldShape::HeightField(Arc::clone(&tall_hf)),
                0.7,
            ))
            .expect("tall hf geom");
        tworld
            .add_geom(WorldGeom::new(
                Some(0),
                Se3::identity(),
                WorldShape::ParametricSdf(ParametricSdf::Torus {
                    major_radius_m: 0.20,
                    minor_radius_m: 0.05,
                }),
                0.7,
            ))
            .expect("torus geom");
        let mut torus_contacts = 0usize;
        for _ in 0..160 {
            let rep = tworld.step(0.004, &cmd).expect("step hf-torus");
            torus_contacts += rep.contact_count;
        }
        let z_torus = tworld.qpos()[2];
        assert!(
            torus_contacts > 0,
            "ParametricSdf::Torus must contact 2.0m HeightField plateau"
        );
        assert!(
            z_torus > 2.035 && z_torus < 2.08,
            "Torus fell through tall HeightField plateau: z={z_torus}"
        );

        // 4. TactileTaxelSensor directly senses BOTH WorldShape::Hull and WorldShape::HeightField
        //    (never skipped as unsupported!).
        let sensor = TactileTaxelSensor::new(TactileTaxelDescriptor {
            name: "finger_skin".to_owned(),
            sensor_geom_id: 99,
            sensor_body_id: 99,
            taxel_positions: vec![[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
            taxel_normals: vec![[0.0, 0.0, 1.0]; 2],
            tangent_bases: None,
            slip_reduction: SlipReduction::SignedDeepest,
        })
        .expect("tactile sensor");
        let mut tac_world = RoboticsWorld::new(
            Arc::clone(&model),
            vec![0.0, 0.0, 10.0, 1.0, 0.0, 0.0, 0.0],
            vec![0.0; 6],
            RoboticsWorldConfig::default(),
        )
        .expect("tac world");
        // Static Hull box centered at (0, 0, 1.92) with half_extents 0.10 -> top face at z = 2.02
        // (taxel 0 at z = 1.995 is indented 0.025 m by Hull, while taxel 1 at (0.5, 0, 1.995) is indented 0.005 m by 2.0m HF!).
        tac_world
            .add_geom(WorldGeom::new(
                None,
                Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, 1.92)).expect("hull pose"),
                WorldShape::Hull(box_hull),
                0.5,
            ))
            .expect("tac hull");
        tac_world
            .add_geom(WorldGeom::new(
                None,
                Se3::identity(),
                WorldShape::HeightField(tall_hf),
                0.5,
            ))
            .expect("tac hf");
        let mut tac_scratch = TactileScratch::with_capacity(4);
        let mut depths = [0.0; 2];
        let arena_pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
        let gate = fs_exec::CancelGate::new_clock_free();
        let t_rec = arena_pool.scope(|arena| {
            let cx = fs_exec::Cx::new(
                &gate,
                arena,
                fs_exec::StreamKey {
                    seed: 106,
                    kernel_id: 106,
                    tile: 0,
                    iteration: 0,
                },
                fs_exec::Budget::INFINITE,
                fs_exec::ExecMode::Deterministic,
            );
            tac_world
                .evaluate_tactile_taxels(
                    &sensor,
                    None,
                    Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, 1.995)).expect("skin pose"),
                    TactileEvalConfig::default(),
                    &mut tac_scratch,
                    &cx,
                    &mut depths,
                )
                .expect("eval tactile hull+hf")
        });
        assert_eq!(t_rec.skipped_unsupported_count, 0);
        assert_eq!(t_rec.evaluated_target_count, 2);
        assert!(
            (depths[0] - 0.025).abs() < 1.0e-12,
            "expected Hull tactile depth 0.025 m, got {}",
            depths[0]
        );
        assert!(
            (depths[1] - 0.005).abs() < 1.0e-12,
            "expected HeightField tactile depth 0.005 m, got {}",
            depths[1]
        );
    }

    #[test]
    fn wave108_robotics_world_sensors_cover_box_box_hull_heightfield_sdf_and_rangefinder() {
        // Dynamic link 0 (prismatic Z) carries a Box (gid 0) and a downward -Z Rangefinder site.
        // Static world carries:
        //   gid 1: Box at z = 0.0 (half_extents [0.2, 0.2, 0.1]) -> top at z = 0.1
        //   gid 2: ConvexHull cube at (2.0, 0.0, 0.0) (half_extents 0.15) -> top at z = 0.15
        //   gid 3: HeightField flat plateau at z = 0.50 over [-1, 1] x [-1, 1] centered at (4.0, 0.0, 0.0)
        //   gid 4: ParametricSdf::Bowl centered at (6.0, 0.0, 0.0)
        let inertia = iso_inertia(1.0, 0.05);
        let link0 = Link::new(
            "probe",
            None,
            Se3::identity(),
            JointModel::prismatic(Vec3::new(0.0, 0.0, 1.0), None).expect("prismatic"),
            inertia,
        );
        let model = Arc::new(ArticulatedModel::new(vec![link0]).expect("model"));
        let mut world =
            RoboticsWorld::new(model, vec![1.0], vec![0.0], RoboticsWorldConfig::default())
                .expect("world");

        // Dynamic Box at link 0 origin (half_extents 0.1 -> bottom at qpos[0] - 0.1).
        let gid_dyn_box = world
            .add_geom(WorldGeom::new(
                Some(0),
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Box {
                    half_extents: [0.1, 0.1, 0.1],
                }),
                0.5,
            ))
            .expect("dyn box");
        // Static Box at (0, 0, 0) -> top at z = 0.1.
        let gid_stat_box = world
            .add_geom(WorldGeom::new(
                None,
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Box {
                    half_extents: [0.2, 0.2, 0.1],
                }),
                0.5,
            ))
            .expect("stat box");
        // Static ConvexHull cube at (0, 0, -2.0) -> top at z = -1.85.
        let hull_verts = vec![
            [-0.15, -0.15, -0.15],
            [0.15, -0.15, -0.15],
            [0.15, 0.15, -0.15],
            [-0.15, 0.15, -0.15],
            [-0.15, -0.15, 0.15],
            [0.15, -0.15, 0.15],
            [0.15, 0.15, 0.15],
            [-0.15, 0.15, 0.15],
        ];
        let hull =
            Arc::new(ConvexHull::from_points_capped(&hull_verts, Some(64), 1.0e-9).expect("hull"));
        let gid_hull = world
            .add_geom(WorldGeom::new(
                None,
                Se3::from_parts(So3::identity(), Vec3::new(3.0, 0.0, 0.0)).expect("hull pose"),
                WorldShape::Hull(hull),
                0.5,
            ))
            .expect("hull geom");
        // Static HeightField at (6.0, 0.0, 0.0) with flat top at z = 0.50.
        let hf = Arc::new(
            HeightFieldChart::new(
                3,
                3,
                fs_geom::heightfield::HeightFieldExtent {
                    size_x_m: 1.0,
                    size_y_m: 1.0,
                    elev_scale_m: 1.0,
                    base_thickness_m: 0.5,
                },
                vec![0.50; 9],
            )
            .expect("hf"),
        );
        let gid_hf = world
            .add_geom(WorldGeom::new(
                None,
                Se3::from_parts(So3::identity(), Vec3::new(6.0, 0.0, 0.0)).expect("hf pose"),
                WorldShape::HeightField(hf),
                0.5,
            ))
            .expect("hf geom");

        // Dynamic box is at z = 1.0:
        // - Box-to-Box vertical clearance = (1.0 - 0.1) - 0.1 = 0.80 m (previously failed without override!).
        // - Downward rangefinder at (6.0, 0.0, 1.0) on link 0 hits HeightField at z = 0.50 => dist = 0.50 m!
        // - Downward rangefinder at (3.0, 0.0, 1.0) on link 0 hits Hull top at z = 0.15 => dist = 0.85 m!
        world.reset_state(0.0, &[1.0], &[0.0]).expect("reset_state");

        let rot_down =
            So3::try_from_quat(Quat::from_axis_angle(Vec3::new(1.0, 0.0, 0.0), std::f64::consts::PI))
                .expect("rot_down");
        let site_rf_hf = SiteSpec {
            body: Some(0),
            local_pose: Se3::from_parts(rot_down, Vec3::new(6.0, 0.0, 0.0)).expect("site hf"),
            shape: SiteShape::Point,
        };
        let site_rf_hull = SiteSpec {
            body: Some(0),
            local_pose: Se3::from_parts(rot_down, Vec3::new(3.0, 0.0, 0.0)).expect("site hull"),
            shape: SiteShape::Point,
        };
        let site_pt_above_hf = SiteSpec {
            body: Some(0),
            local_pose: Se3::from_parts(So3::identity(), Vec3::new(6.0, 0.0, 0.0)).expect("pt hf"),
            shape: SiteShape::Point,
        };

        let (scene, gmap) =
            world.build_sensor_scene(vec![site_rf_hf, site_rf_hull, site_pt_above_hf], vec![]);
        // All 4 geoms (including Hull and HeightField as FrameOnly) map 1:1!
        assert_eq!(gmap, vec![Some(0), Some(1), Some(2), Some(3)]);
        assert_eq!(scene.geoms[gid_hull].shape, GeomShape::FrameOnly);
        assert_eq!(scene.geoms[gid_hf].shape, GeomShape::FrameOnly);

        let bindings = vec![
            // [0]: Box-Box GeomDist (0.80 m)
            SensorBinding::new(
                RoboticsSensorKind::GeomDist {
                    target1: CollisionTarget::Geom(gid_dyn_box),
                    target2: CollisionTarget::Geom(gid_stat_box),
                },
                Some(5.0),
                0,
            ),
            // [1..4]: Box-Box GeomNormal (pointing -Z from dyn box at z=1.0 to stat box at z=0.0)
            SensorBinding::new(
                RoboticsSensorKind::GeomNormal {
                    target1: CollisionTarget::Geom(gid_dyn_box),
                    target2: CollisionTarget::Geom(gid_stat_box),
                },
                Some(5.0),
                1,
            ),
            // [4]: Rangefinder hitting HeightField at dist = 0.50 m
            SensorBinding::new(RoboticsSensorKind::Rangefinder { site: 0 }, Some(5.0), 4),
            // [5]: Rangefinder hitting ConvexHull at dist = 0.85 m
            SensorBinding::new(RoboticsSensorKind::Rangefinder { site: 1 }, Some(5.0), 5),
            // [6]: Point site at (6, 0, 1.0) vs HeightField top at z = 0.50 -> dist = 0.50 m
            SensorBinding::new(
                RoboticsSensorKind::GeomDist {
                    target1: CollisionTarget::Site(2),
                    target2: CollisionTarget::Geom(gid_hf),
                },
                Some(5.0),
                6,
            ),
            // [7]: Box-Box GeomDist with tight cutoff 0.25 m (must cap cleanly without error!)
            SensorBinding::new(
                RoboticsSensorKind::GeomDist {
                    target1: CollisionTarget::Geom(gid_dyn_box),
                    target2: CollisionTarget::Geom(gid_stat_box),
                },
                Some(0.25),
                7,
            ),
            // [8..11]: FramePos of FrameOnly Hull geom at (3.0, 0.0, 0.0)
            SensorBinding::new(
                RoboticsSensorKind::FramePos {
                    target: fs_mbd::sensors::FrameRef::Geom(gid_hull),
                    ref_frame: None,
                },
                None,
                8,
            ),
        ];

        let mut out = [0.0; 11];
        world
            .evaluate_sensors(&scene, &bindings, SensorStage::Pos, &mut out)
            .expect("evaluate_sensors Wave 108");

        assert!(
            (out[0] - 0.80).abs() < 1.0e-9,
            "Box-Box GeomDist expected 0.80 m, got {}",
            out[0]
        );
        assert!(
            out[1].abs() < 1.0e-9 && out[2].abs() < 1.0e-9 && (out[3] + 1.0).abs() < 1.0e-9,
            "Box-Box GeomNormal expected [0, 0, -1], got [{}, {}, {}]",
            out[1],
            out[2],
            out[3]
        );
        assert!(
            (out[4] - 0.50).abs() < 1.0e-9,
            "Rangefinder->HeightField expected 0.50 m, got {}",
            out[4]
        );
        assert!(
            (out[5] - 0.85).abs() < 1.0e-9,
            "Rangefinder->ConvexHull expected 0.85 m, got {}",
            out[5]
        );
        assert!(
            (out[6] - 0.50).abs() < 1.0e-6,
            "PointSite->HeightField GeomDist expected 0.50 m, got {}",
            out[6]
        );
        assert!(
            (out[7] - 0.25).abs() < 1.0e-12,
            "Cutoff-clamped Box-Box GeomDist expected 0.25 m, got {}",
            out[7]
        );
        assert!(
            (out[8] - 3.0).abs() < 1.0e-12 && out[9].abs() < 1.0e-12 && out[10].abs() < 1.0e-12,
            "FrameOnly Hull FramePos expected [3, 0, 0], got [{}, {}, {}]",
            out[8],
            out[9],
            out[10]
        );
    }

    #[test]
    fn wave109_live_robotics_world_harmonic_qdd_roller_screw_and_checkpoint_replay() {
        // 4 independent scalar-joint robots in one RoboticsWorld under -9.81 m/s² gravity:
        //   Link 0: Horizontal pendulum arm (1.5 kg, CoM at x=0.35 m) on Optimus Harmonic Drive (N=100)
        //   Link 1: Horizontal pendulum arm (1.5 kg, CoM at x=0.35 m) on Unitree G1 QDD Planetary (N=9)
        //   Link 2: Horizontal knee limb (2.5 kg, CoM at x=0.30 m) on Optimus Roller Screw + Triangle Crank
        //   Link 3: Vertical 20 kg load on a self-locking lead screw (eta_back = 0)
        let arm_inertia = SpatialInertia::new(
            1.5,
            Vec3::new(0.35, 0.0, 0.0),
            Mat3 {
                m: [0.02, 0.0, 0.0, 0.0, 0.06, 0.0, 0.0, 0.0, 0.06],
            },
        )
        .expect("arm inertia");
        let knee_inertia = SpatialInertia::new(
            2.5,
            Vec3::new(0.30, 0.0, 0.0),
            Mat3 {
                m: [0.03, 0.0, 0.0, 0.0, 0.09, 0.0, 0.0, 0.0, 0.09],
            },
        )
        .expect("knee inertia");
        let lift_inertia = iso_inertia(20.0, 0.2);

        let link0 = Link::new(
            "optimus_shoulder",
            None,
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None).expect("rev0"),
            arm_inertia,
        );
        let link1 = Link::new(
            "unitree_qdd_arm",
            None,
            Se3::from_parts(So3::identity(), Vec3::new(2.0, 0.0, 0.0)).expect("p1"),
            JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None).expect("rev1"),
            arm_inertia,
        );
        let link2 = Link::new(
            "optimus_knee",
            None,
            Se3::from_parts(So3::identity(), Vec3::new(4.0, 0.0, 0.0)).expect("p2"),
            JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None).expect("rev2"),
            knee_inertia,
        );
        let link3 = Link::new(
            "self_locking_lift",
            None,
            Se3::from_parts(So3::identity(), Vec3::new(6.0, 0.0, 0.0)).expect("p3"),
            JointModel::prismatic(Vec3::new(0.0, 0.0, 1.0), None).expect("pris3"),
            lift_inertia,
        );
        let model = Arc::new(ArticulatedModel::new(vec![link0, link1, link2, link3]).expect("model"));
        let mut world = RoboticsWorld::new(
            model,
            vec![0.0; 4],
            vec![0.0; 4],
            RoboticsWorldConfig::default(),
        )
        .expect("world");

        let mut lock_screw = DrivetrainSpec::optimus_linear_knee_roller_screw_class();
        lock_screw.transmission = TransmissionKind::RollerOrBallScrew {
            lead_m_per_rev: 0.001,
            pitch_diameter_m: 0.014,
            thread_friction_mu: 0.14,
            preload_force_n: 0.0,
            axial_stiffness_n_per_m: 5.0e6,
            axial_damping_ns_per_m: 1_000.0,
            axial_backlash_half_m: 0.0,
            linkage: LinkageKinematics::Direct,
            peak_force_n: Some(10_000.0),
        };

        let id_hd = world
            .add_joint_drivetrain(0, DrivetrainSpec::optimus_rotary_shoulder_class())
            .expect("add hd");
        let id_qdd = world
            .add_joint_drivetrain(1, DrivetrainSpec::unitree_g1_qdd_knee_class())
            .expect("add qdd");
        let id_knee = world
            .add_joint_drivetrain(2, DrivetrainSpec::optimus_linear_knee_roller_screw_class())
            .expect("add knee");
        let id_lock = world
            .add_joint_drivetrain(3, lock_screw)
            .expect("add lock");
        assert_eq!((id_hd, id_qdd, id_knee, id_lock), (0, 1, 2, 3));
        assert_eq!(world.drivetrain_count(), 4);

        let zero_cmd = WorldCommand::zero(4);
        let dt = 0.002;

        // Phase 1: Unpowered backdriving under gravity for 0.16 s (80 steps at 500 Hz).
        // - Link 3 (self-locking screw holding 20 kg = 196.2 N): locks dead still (< 0.2 mm sag)!
        // - Link 1 (Unitree QDD): freely backdrives far faster than Link 0 (Harmonic Drive)!
        let off_cmds = [DrivetrainCommand::MotorCurrentA(0.0); 4];
        for _ in 0..80 {
            world
                .step_with_drivetrains(dt, &zero_cmd, &off_cmds)
                .expect("unpowered drivetrain step");
        }
        let q_hd_drop = world.qpos()[0].abs();
        let q_qdd_drop = world.qpos()[1].abs();
        let z_lock_sag = world.qpos()[3].abs();
        assert!(
            z_lock_sag < 5.0e-4,
            "self-locking screw must hold 20 kg mass against gravity at zero power, sag={z_lock_sag} m"
        );
        assert!(
            world.last_drivetrain_receipt(id_lock).unwrap().is_sticking,
            "self-locking screw rotor must remain stuck under gravity"
        );
        assert!(
            q_qdd_drop > 0.08 && q_qdd_drop > 4.0 * q_hd_drop,
            "Unitree QDD ({q_qdd_drop:.4} rad) must backdrive far more freely than Harmonic Drive ({q_hd_drop:.4} rad)"
        );

        // Phase 2: Reset and run active closed-loop tracking against gravity!
        //   - Harmonic Drive (Optimus shoulder): MotorEncoderPd lifting arm to q = -0.35 rad (upward against gravity!)
        //   - Unitree G1 QDD: JointPd lifting arm to q = -0.35 rad
        //   - Optimus Roller Screw + Crank-Slider Knee: MotorEncoderPd lifting knee to q = -0.30 rad
        //   - Self-locking lift: powered lifting to z = +0.02 m
        world
            .reset_state(0.0, &[0.0; 4], &[0.0; 4])
            .expect("reset drivetrains");
        let active_cmds = [
            DrivetrainCommand::MotorEncoderPd {
                target_q: -0.35,
                target_qd: 0.0,
                kp_joint: 180.0,
                kd_joint: 18.0,
                ff_torque: 0.0,
            },
            DrivetrainCommand::JointPd {
                target_q: -0.35,
                target_qd: 0.0,
                kp: 120.0,
                kd: 12.0,
                ff_torque: 0.0,
            },
            DrivetrainCommand::MotorEncoderPd {
                target_q: -0.30,
                target_qd: 0.0,
                kp_joint: 220.0,
                kd_joint: 25.0,
                ff_torque: 0.0,
            },
            DrivetrainCommand::JointPd {
                target_q: 0.01,
                target_qd: 0.0,
                kp: 250_000.0,
                kd: 5_000.0,
                ff_torque: 2_000.0, // overcomes 13.8% lead-screw efficiency on 196.2 N load (~1420 N equiv)
            },
        ];

        for _ in 0..80 {
            world
                .step_with_drivetrains(dt, &zero_cmd, &active_cmds)
                .expect("active pre-cp step");
        }
        // Capture checkpoint mid-trajectory and verify 0-ULP bit-exact replay!
        let cp = world.checkpoint();
        for _ in 0..120 {
            world
                .step_with_drivetrains(dt, &zero_cmd, &active_cmds)
                .expect("active post-cp run 1");
        }
        let q_run1 = world.qpos().to_vec();
        let v_run1 = world.qvel().to_vec();
        let dt_states_run1: Vec<DrivetrainState> = (0..4)
            .map(|i| world.drivetrain_state(i).unwrap())
            .collect();

        // All 4 actuators actively lifted their loads cleanly against gravity!
        assert!(q_run1[0] < -0.20, "Optimus harmonic shoulder must lift arm: q={}", q_run1[0]);
        assert!(q_run1[1] < -0.20, "Unitree QDD must lift arm: q={}", q_run1[1]);
        assert!(q_run1[2] < -0.15, "Optimus roller-screw crank knee must lift limb: q={}", q_run1[2]);
        assert!(q_run1[3] > 0.002, "Self-locking screw under active power must lift 20 kg mass: z={}", q_run1[3]);
        for i in 0..4 {
            let rec = world.last_drivetrain_receipt(i).unwrap();
            assert!(rec.total_dissipated_j() >= 0.0 && rec.total_dissipated_j().is_finite());
        }

        // Restore checkpoint and replay 120 steps -> 0-ULP bit-identical across qpos, qvel, AND all DrivetrainStates!
        world.restore(&cp).expect("restore drivetrain checkpoint");
        for _ in 0..120 {
            world
                .step_with_drivetrains(dt, &zero_cmd, &active_cmds)
                .expect("active post-cp run 2");
        }
        for i in 0..4 {
            assert_eq!(world.qpos()[i].to_bits(), q_run1[i].to_bits());
            assert_eq!(world.qvel()[i].to_bits(), v_run1[i].to_bits());
            let st2 = world.drivetrain_state(i).unwrap();
            assert_eq!(st2.motor_pos_rad.to_bits(), dt_states_run1[i].motor_pos_rad.to_bits());
            assert_eq!(st2.motor_vel_rad_s.to_bits(), dt_states_run1[i].motor_vel_rad_s.to_bits());
            assert_eq!(st2.motor_current_a.to_bits(), dt_states_run1[i].motor_current_a.to_bits());
            assert_eq!(st2.hysteresis_z.to_bits(), dt_states_run1[i].hysteresis_z.to_bits());
            assert_eq!(st2.winding_temp_k.to_bits(), dt_states_run1[i].winding_temp_k.to_bits());
        }
    }

    #[test]
    fn wave110_unitree_g1_29dof_full_drivetrain_antagonistic_tendon_and_topology_hash() {
        use fs_mbd::robot_models::unitree_g1_29dof;

        // 1. Full 29-DoF Unitree G1 humanoid equipped with 29 real electromechanical drivetrains
        //    matched to each joint's actual G1 torque class (QDD legs, harmonic waist, compact QDD
        //    shoulders/elbows, and 5 N·m wrist actuators) stepping closed-loop under gravity!
        let g1_catalog = unitree_g1_29dof().expect("unitree_g1_29dof");
        let joint_torque_limits: Vec<f64> = g1_catalog
            .joints()
            .iter()
            .map(|j| j.effort_newton_metres)
            .collect();
        let g1_model = Arc::new(g1_catalog.into_model());
        let nq = g1_model.qpos_count();
        let nv = g1_model.dof_count();
        assert_eq!((nq, nv), (29, 29));
        let mut g1_world = RoboticsWorld::new(
            Arc::clone(&g1_model),
            vec![0.0; nq],
            vec![0.0; nv],
            RoboticsWorldConfig::default(),
        )
        .expect("g1 world");
        for li in 1..g1_model.link_count() {
            let effort = joint_torque_limits.get(li - 1).copied().unwrap_or(25.0);
            let spec = if effort >= 80.0 {
                DrivetrainSpec::unitree_g1_qdd_knee_class()
            } else if li >= 13 && li <= 15 {
                DrivetrainSpec::optimus_rotary_shoulder_class()
            } else if effort >= 20.0 {
                DrivetrainSpec::unitree_go2_qdd_hip_class()
            } else {
                // Compact zero-backlash preloaded G1 wrist servo (~5 N·m class).
                let mut wrist = DrivetrainSpec::unitree_go2_qdd_hip_class();
                wrist.motor.rotor_inertia_kg_m2 = 1.5e-5;
                wrist.motor.peak_current_a = 12.0;
                wrist.motor.continuous_current_a = 5.0;
                if let TransmissionKind::PlanetaryQdd {
                    ref mut backlash_half_rad,
                    ref mut peak_torque_nm,
                    ..
                } = wrist.transmission
                {
                    *backlash_half_rad = 0.0;
                    *peak_torque_nm = Some(effort.max(5.0));
                }
                wrist
            };
            g1_world.add_joint_drivetrain(li, spec).expect("attach g1 drivetrain");
        }
        assert_eq!(g1_world.drivetrain_count(), 29);

        let mut cmds = Vec::with_capacity(29);
        for d in 0..29 {
            let effort = joint_torque_limits.get(d).copied().unwrap_or(25.0);
            let target_q = match d {
                3 | 9 => 0.35,   // left/right knee flexion
                15 | 22 => -0.4, // left/right shoulder pitch raise
                _ => 0.0,
            };
            // Effort-tiered PD gains matching real Unitree G1 leg/ankle/waist/arm/wrist inertias.
            let (kp, kd) = if effort >= 100.0 {
                (120.0, 8.0)
            } else if effort >= 70.0 {
                (60.0, 5.0)
            } else if effort >= 20.0 {
                (20.0, 2.0)
            } else {
                (2.0, 0.25)
            };
            cmds.push(DrivetrainCommand::JointPd {
                target_q,
                target_qd: 0.0,
                kp,
                kd,
                ff_torque: 0.0,
            });
        }
        let zero_cmd = WorldCommand::zero(nv);
        // Step at Unitree G1's real 1 kHz low-level actuator control rate (`dt = 0.001 s`).
        for _ in 0..100 {
            g1_world
                .step_with_drivetrains(0.001, &zero_cmd, &cmds)
                .expect("g1 29-DoF drivetrain step");
        }
        let cp = g1_world.checkpoint();
        for _ in 0..80 {
            g1_world
                .step_with_drivetrains(0.001, &zero_cmd, &cmds)
                .expect("g1 run 1");
        }
        let q1 = g1_world.qpos().to_vec();
        assert!(q1.iter().all(|v| v.is_finite()));
        assert!(
            q1[3] > 0.15 && q1[9] > 0.15 && q1[15] < -0.15 && q1[22] < -0.15,
            "Unitree G1 29-DoF joints must track knee bend & shoulder raise: l_knee={}, r_knee={}, l_sh={}, r_sh={}",
            q1[3],
            q1[9],
            q1[15],
            q1[22]
        );
        // 0-ULP checkpoint/restore replay across all 29 joints & 29 drivetrains!
        g1_world.restore(&cp).expect("restore g1");
        for _ in 0..80 {
            g1_world
                .step_with_drivetrains(0.001, &zero_cmd, &cmds)
                .expect("g1 run 2");
        }
        for d in 0..29 {
            assert_eq!(g1_world.qpos()[d].to_bits(), q1[d].to_bits());
        }

        // 2. Antagonistic flexor + extensor Capstan tendons attached to the SAME revolute finger joint!
        let finger_link = Link::new(
            "index_finger",
            None,
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None).expect("finger rev"),
            iso_inertia(0.04, 2.0e-4),
        );
        let finger_model = Arc::new(ArticulatedModel::new(vec![finger_link]).expect("finger model"));
        let mut fworld = RoboticsWorld::new(
            finger_model,
            vec![0.0],
            vec![0.0],
            RoboticsWorldConfig {
                gravity_world: [0.0; 3],
                ..RoboticsWorldConfig::default()
            },
        )
        .expect("fworld");
        let id_flex = fworld
            .add_joint_drivetrain(0, DrivetrainSpec::optimus_hand_tendon_class())
            .expect("attach flexor");
        let id_ext = fworld
            .add_joint_drivetrain(0, DrivetrainSpec::optimus_hand_tendon_extensor_class())
            .expect("attach extensor");
        assert_eq!((id_flex, id_ext), (0, 1));

        let fzero = WorldCommand::zero(1);
        for _ in 0..40 {
            fworld
                .step_with_drivetrains(
                    0.002,
                    &fzero,
                    &[
                        DrivetrainCommand::MotorCurrentA(1.5),
                        DrivetrainCommand::MotorCurrentA(0.0),
                    ],
                )
                .expect("flexor pull");
        }
        let q_flexed = fworld.qpos()[0];
        assert!(q_flexed > 0.05, "flexor tendon must flex finger +q, got {q_flexed}");

        fworld.reset_state(0.0, &[0.0], &[0.0]).expect("reset finger");
        for _ in 0..40 {
            fworld
                .step_with_drivetrains(
                    0.002,
                    &fzero,
                    &[
                        DrivetrainCommand::MotorCurrentA(0.0),
                        DrivetrainCommand::MotorCurrentA(1.5),
                    ],
                )
                .expect("extensor pull");
        }
        let q_extended = fworld.qpos()[0];
        assert!(
            q_extended < -0.05,
            "extensor tendon must extend finger -q, got {q_extended}"
        );

        // 3. Cross-link drivetrain checkpoint refusal via topology_hash!
        let l0 = Link::new(
            "j0",
            None,
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None).unwrap(),
            iso_inertia(1.0, 0.02),
        );
        let l1 = Link::new(
            "j1",
            None,
            Se3::from_parts(So3::identity(), Vec3::new(1.0, 0.0, 0.0)).unwrap(),
            JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None).unwrap(),
            iso_inertia(1.0, 0.02),
        );
        let pair_model = Arc::new(ArticulatedModel::new(vec![l0, l1]).unwrap());
        let mut wa = RoboticsWorld::new(
            Arc::clone(&pair_model),
            vec![0.0, 0.0],
            vec![0.0, 0.0],
            RoboticsWorldConfig::default(),
        )
        .unwrap();
        let mut wb = RoboticsWorld::new(
            pair_model,
            vec![0.0, 0.0],
            vec![0.0, 0.0],
            RoboticsWorldConfig::default(),
        )
        .unwrap();
        wa.add_joint_drivetrain(0, DrivetrainSpec::unitree_go2_qdd_hip_class())
            .unwrap();
        wb.add_joint_drivetrain(1, DrivetrainSpec::unitree_go2_qdd_hip_class())
            .unwrap();
        let cpa = wa.checkpoint();
        assert!(
            wb.restore(&cpa).is_err(),
            "checkpoint from drivetrain on link 0 must be refused by world with drivetrain on link 1"
        );
    }

    #[test]
    fn wave112_shared_dc_bus_pack_sag_regen_sharing_and_checkpoint_replay() {
        // Two independent Unitree G1 QDD knees sharing one 48 V battery pack vs an infinite bus:
        //   1. Heavy dual-joint sprint surge visibly sags the shared DC bus voltage below OCV
        //      and clips high-speed motoring compared with the uncoupled infinite-bus baseline.
        //   2. One joint rapidly decelerating / backdriven regenerates electrical energy into the
        //      shared bus (raising bus voltage & charging pack / firing brake chopper).
        //   3. Checkpoint/restore + SimHistory state-vector scrub replay 0-ULP bit-identically,
        //      and cross-topology checkpoint (bus vs no-bus) is cleanly refused!
        let make_two_knee_world = || {
            let l0 = Link::new(
                "left_knee",
                None,
                Se3::identity(),
                JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None).unwrap(),
                iso_inertia(1.8, 0.04),
            );
            let l1 = Link::new(
                "right_knee",
                None,
                Se3::from_parts(So3::identity(), Vec3::new(0.4, 0.0, 0.0)).unwrap(),
                JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None).unwrap(),
                iso_inertia(1.8, 0.04),
            );
            let model = Arc::new(ArticulatedModel::new(vec![l0, l1]).unwrap());
            let mut w = RoboticsWorld::new(
                model,
                vec![0.0, 0.0],
                vec![0.0, 0.0],
                RoboticsWorldConfig {
                    gravity_world: [0.0; 3],
                    ..RoboticsWorldConfig::default()
                },
            )
            .unwrap();
            let qdd = DrivetrainSpec::unitree_g1_qdd_knee_class();
            w.add_joint_drivetrain(0, qdd).unwrap();
            w.add_joint_drivetrain(1, qdd).unwrap();
            w
        };

        let mut w_inf = make_two_knee_world();
        let mut w_bus = make_two_knee_world();
        let mut pack = SharedDcBusSpec::unitree_g1_48v_pack();
        // Slightly elevated pack impedance (cold / aged pack) so voltage sag & speed limit are stark.
        pack.internal_resistance_ohm = 0.14;
        w_bus.set_shared_dc_bus(pack, 0.40).expect("attach shared bus");
        assert_eq!(w_bus.state_vector_len(), w_inf.state_vector_len() + 2);
        // Cross-topology checkpoint refusal (shared bus vs no shared bus):
        let cp_no_bus = w_inf.checkpoint();
        assert!(w_bus.restore(&cp_no_bus).is_err());

        let zero = WorldCommand::zero(2);
        let surge = [
            DrivetrainCommand::MotorCurrentA(55.0),
            DrivetrainCommand::MotorCurrentA(55.0),
        ];
        let dt = 0.002;
        let v_oc0 = pack.open_circuit_voltage_v(0.40);
        let mut min_v_bus = v_oc0;
        let mut cp_mid = None;
        let mut snap_mid = vec![0.0_f64; w_bus.state_vector_len()];
        let mut t_mid = 0.0;
        for step_idx in 0..80 {
            if step_idx == 40 {
                cp_mid = Some(w_bus.checkpoint());
                t_mid = w_bus.time_s();
                w_bus.pack_state_vector_into(&mut snap_mid).unwrap();
            }
            w_inf.step_with_drivetrains(dt, &zero, &surge).unwrap();
            w_bus.step_with_drivetrains(dt, &zero, &surge).unwrap();
            let rec = w_bus.last_shared_dc_bus_receipt().unwrap();
            min_v_bus = min_v_bus.min(rec.bus_voltage_v);
            assert!(
                rec.energy_balance_residual_j().abs() < 1.0e-10,
                "shared bus first-law residual too large: {:.3e}",
                rec.energy_balance_residual_j()
            );
        }
        let bus_end = w_bus.shared_dc_bus_state().unwrap();
        let q_bus_end = w_bus.qpos().to_vec();
        let qd_bus_end = w_bus.qvel().to_vec();
        assert!(
            min_v_bus < v_oc0 - 2.0,
            "dual-knee surge must visibly sag shared bus below OCV ({v_oc0}), min={min_v_bus}"
        );
        assert!(
            bus_end.soc_fraction < 0.40,
            "pack SoC must deplete under motoring surge, got {}",
            bus_end.soc_fraction
        );
        assert!(
            w_bus.qvel()[0] < w_inf.qvel()[0] - 0.5,
            "sagged 40%-SoC shared pack must limit peak knee velocity vs 48V stiff bus: bus={}, inf={}",
            w_bus.qvel()[0],
            w_inf.qvel()[0]
        );

        // 0-ULP checkpoint/restore replay:
        w_bus.restore(cp_mid.as_ref().unwrap()).unwrap();
        for _ in 40..80 {
            w_bus.step_with_drivetrains(dt, &zero, &surge).unwrap();
        }
        assert_eq!(w_bus.qpos(), q_bus_end.as_slice());
        assert_eq!(w_bus.qvel(), qd_bus_end.as_slice());
        assert_eq!(w_bus.shared_dc_bus_state().unwrap(), bus_end);

        // 0-ULP SimHistory state-vector scrub replay:
        w_bus.restore_state_vector(t_mid, &snap_mid).unwrap();
        for _ in 40..80 {
            w_bus.step_with_drivetrains(dt, &zero, &surge).unwrap();
        }
        assert_eq!(w_bus.qpos(), q_bus_end.as_slice());
        assert_eq!(w_bus.shared_dc_bus_state().unwrap(), bus_end);

        // Regenerative braking: hard braking current on both fast-spinning knees returns net
        // electrical power into the shared DC bus, lifting V_bus above OCV and recharging SoC!
        let soc_before_regen = w_bus.shared_dc_bus_state().unwrap().soc_fraction;
        let v_oc_before_regen = pack.open_circuit_voltage_v(soc_before_regen);
        let brake = [
            DrivetrainCommand::MotorCurrentA(-35.0),
            DrivetrainCommand::MotorCurrentA(-35.0),
        ];
        w_bus.step_with_drivetrains(dt, &zero, &brake).unwrap();
        let rec_regen = w_bus.last_shared_dc_bus_receipt().unwrap();
        assert!(
            rec_regen.load_energy_j < 0.0
                && rec_regen.bus_voltage_v > v_oc_before_regen
                && w_bus.shared_dc_bus_state().unwrap().soc_fraction > soc_before_regen,
            "regenerative braking must raise shared V_bus ({}) above OCV ({v_oc_before_regen}) and recharge pack (E_load={})",
            rec_regen.bus_voltage_v,
            rec_regen.load_energy_j
        );
        assert!(rec_regen.energy_balance_residual_j().abs() < 1.0e-10);
    }

    #[test]
    fn wave113_dead_battery_bms_brownout_energy_closure_and_hook_drivetrains() {
        // 1. Dead battery (`SoC == 0.0`) must NOT fabricate free motoring torque: an arm
        //    commanded to lift drops freely under gravity (`motor_em_torque_nm == 0`), while
        //    overspeed backdriving still regenerates electrical energy into the pack/chopper!
        let make_arm = || {
            let link = Link::new(
                "arm",
                None,
                Se3::identity(),
                JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None).unwrap(),
                SpatialInertia::new(
                    2.0,
                    Vec3::new(0.25, 0.0, 0.0),
                    Mat3 {
                        m: [0.02, 0.0, 0.0, 0.0, 0.15, 0.0, 0.0, 0.0, 0.15],
                    },
                )
                .unwrap(),
            );
            let model = Arc::new(ArticulatedModel::new(vec![link]).unwrap());
            let mut w = RoboticsWorld::new(
                model,
                vec![0.0],
                vec![0.0],
                RoboticsWorldConfig::default(),
            )
            .unwrap();
            w.add_joint_drivetrain(0, DrivetrainSpec::unitree_g1_qdd_knee_class())
                .unwrap();
            w
        };

        let mut w_dead = make_arm();
        let pack = SharedDcBusSpec::unitree_g1_48v_pack();
        w_dead.set_shared_dc_bus(pack, 0.0).expect("dead pack");
        let zero1 = WorldCommand::zero(1);
        for _ in 0..20 {
            w_dead
                .step_with_drivetrains(0.002, &zero1, &[DrivetrainCommand::MotorCurrentA(-40.0)])
                .unwrap();
            let dt_rec = w_dead.last_drivetrain_receipt(0).unwrap();
            let bus_rec = w_dead.last_shared_dc_bus_receipt().unwrap();
            assert!(
                bus_rec.brownout_limited,
                "dead pack under motoring demand must flag brownout_limited"
            );
            assert!(
                dt_rec.electrical_input_j <= 1.0e-10 && dt_rec.motor_em_torque_nm.abs() < 1.0e-10,
                "dead battery must deliver ZERO free motoring torque/energy: tau={}, e={}",
                dt_rec.motor_em_torque_nm,
                dt_rec.electrical_input_j
            );
        }
        assert!(
            w_dead.qpos()[0] > 0.01,
            "unpowered dead-battery arm must drop downward (+y pitch) under gravity, q={}",
            w_dead.qpos()[0]
        );

        // 2. BMS discharge-current ceiling (`max_discharge_current_a = 30 A`): two surging QDD
        //    knees must throttle so sum(drivetrain.electrical_input_j) matches bus.load_energy_j!
        let l0 = Link::new(
            "k0",
            None,
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None).unwrap(),
            iso_inertia(1.5, 0.04),
        );
        let l1 = Link::new(
            "k1",
            None,
            Se3::from_parts(So3::identity(), Vec3::new(0.4, 0.0, 0.0)).unwrap(),
            JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None).unwrap(),
            iso_inertia(1.5, 0.04),
        );
        let pair_model = Arc::new(ArticulatedModel::new(vec![l0, l1]).unwrap());
        let mut w_cap = RoboticsWorld::new(
            Arc::clone(&pair_model),
            vec![0.0, 0.0],
            vec![10.0, 10.0],
            RoboticsWorldConfig {
                gravity_world: [0.0; 3],
                ..RoboticsWorldConfig::default()
            },
        )
        .unwrap();
        let mut w_free = RoboticsWorld::new(
            pair_model,
            vec![0.0, 0.0],
            vec![10.0, 10.0],
            RoboticsWorldConfig {
                gravity_world: [0.0; 3],
                ..RoboticsWorldConfig::default()
            },
        )
        .unwrap();
        let qdd = DrivetrainSpec::unitree_g1_qdd_knee_class();
        for w in [&mut w_cap, &mut w_free] {
            w.add_joint_drivetrain(0, qdd).unwrap();
            w.add_joint_drivetrain(1, qdd).unwrap();
        }
        let mut pack_cap = SharedDcBusSpec::unitree_g1_48v_pack();
        pack_cap.max_discharge_current_a = 30.0;
        let mut pack_free = SharedDcBusSpec::unitree_g1_48v_pack();
        pack_free.max_discharge_current_a = 200.0;
        w_cap.set_shared_dc_bus(pack_cap, 0.80).unwrap();
        w_free.set_shared_dc_bus(pack_free, 0.80).unwrap();

        let zero2 = WorldCommand::zero(2);
        let surge2 = [
            DrivetrainCommand::MotorCurrentA(55.0),
            DrivetrainCommand::MotorCurrentA(55.0),
        ];
        for _ in 0..10 {
            w_cap.step_with_drivetrains(0.002, &zero2, &surge2).unwrap();
            w_free.step_with_drivetrains(0.002, &zero2, &surge2).unwrap();
            let bus_cap = w_cap.last_shared_dc_bus_receipt().unwrap();
            let sum_e = w_cap.last_drivetrain_receipt(0).unwrap().electrical_input_j
                + w_cap.last_drivetrain_receipt(1).unwrap().electrical_input_j;
            assert!(bus_cap.brownout_limited);
            assert!(
                (sum_e - bus_cap.load_energy_j).abs() <= 1.0e-3 * bus_cap.load_energy_j.max(1.0),
                "BMS brownout must close pack-to-motor energy: motors={sum_e:.6}, bus={:.6}",
                bus_cap.load_energy_j
            );
            assert!(bus_cap.energy_balance_residual_j().abs() < 1.0e-10);
        }
        assert!(
            w_cap.qvel()[0] < w_free.qvel()[0] - 0.5,
            "30 A BMS cap ({}) must accelerate slower than 200 A BMS ({})",
            w_cap.qvel()[0],
            w_free.qvel()[0]
        );

        // 3. `fold_drivetrains_command` + `check_fwdinv` algebraic closure with attached drivetrain!
        let mut w_chk = make_arm();
        w_chk
            .set_drivetrain_command(
                0,
                DrivetrainCommand::MotorEncoderPd {
                    target_q: -0.3,
                    target_qd: 0.0,
                    kp_joint: 180.0,
                    kd_joint: 15.0,
                    ff_torque: 0.0,
                },
            )
            .unwrap();
        let folded = w_chk.fold_drivetrains_command(0.002, &zero1).unwrap();
        assert!(folded.act_damping[0] > 0.0);
        let audit = w_chk.check_fwdinv(0.002, &folded, 1.0e-9).unwrap();
        assert!(
            audit.receipt.passed,
            "fwdinv with Schur-folded drivetrain command must close: linf_err={:.3e}",
            audit.receipt.linf_abs_err
        );
    }

    #[test]
    fn static_world_bvh_matches_bruteforce_0_ulp_and_geom_enabled_toggles_cleanly() {
        let model = Arc::new(
            ArticulatedModel::new(vec![Link::new(
                "ball",
                None,
                Se3::identity(),
                JointModel::free(),
                iso_inertia(1.0, 0.02),
            )])
            .expect("model"),
        );
        let q0 = vec![0.0, 0.0, 0.14, 1.0, 0.0, 0.0, 0.0];
        let v0 = vec![0.0; 6];
        let mut world_ref = RoboticsWorld::new(
            Arc::clone(&model),
            q0.clone(),
            v0.clone(),
            RoboticsWorldConfig::default(),
        )
        .expect("ref world");
        let mut world_bvh = RoboticsWorld::new(
            Arc::clone(&model),
            q0,
            v0,
            RoboticsWorldConfig::default(),
        )
        .expect("bvh world");

        let floor_geom = WorldGeom::new(
            None,
            Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, -0.05)).expect("se3"),
            WorldShape::Primitive(ColliderShape::Box {
                half_extents: [1.0, 1.0, 0.05],
            }),
            0.5,
        );
        let sphere_geom = WorldGeom::new(
            Some(0),
            Se3::identity(),
            WorldShape::Primitive(ColliderShape::Sphere { radius: 0.1 }),
            0.5,
        );
        let _ref_floor = world_ref.add_geom(floor_geom.clone()).expect("ref floor");
        let _ref_ball = world_ref.add_geom(sphere_geom.clone()).expect("ref ball");

        let bvh_floor = world_bvh.add_geom(floor_geom).expect("bvh floor");
        let _bvh_ball = world_bvh.add_geom(sphere_geom).expect("bvh ball");
        // Populate 200 distant static fixture boxes (>= STATIC_WORLD_BVH_MIN_GEOMS) so
        // the cached SAH BodyBvh midphase activates and prunes them in O(log G_static).
        for i in 0..200 {
            let x = 10.0 + (i % 20) as f64 * 0.5;
            let y = (i / 20) as f64 * 0.5;
            world_bvh
                .add_geom(WorldGeom::new(
                    None,
                    Se3::from_parts(So3::identity(), Vec3::new(x, y, 0.5)).expect("se3"),
                    WorldShape::Primitive(ColliderShape::Box {
                        half_extents: [0.1, 0.1, 0.1],
                    }),
                    0.5,
                ))
                .expect("fixture");
        }

        let cmd = WorldCommand::zero(6);
        for _ in 0..40 {
            world_ref.step(0.005, &cmd).expect("ref step");
            world_bvh.step(0.005, &cmd).expect("bvh step");
        }
        assert!(
            world_bvh.static_world_bvh_node_count() > 0,
            "201 static geoms must build the cached static-world SAH BodyBvh"
        );
        assert_eq!(world_ref.static_world_bvh_node_count(), 0);
        for d in 0..7 {
            assert_eq!(
                world_bvh.qpos()[d].to_bits(),
                world_ref.qpos()[d].to_bits(),
                "static BVH qpos[{d}] must match brute-force 0-ULP"
            );
        }
        for d in 0..6 {
            assert_eq!(
                world_bvh.qvel()[d].to_bits(),
                world_ref.qvel()[d].to_bits(),
                "static BVH qvel[{d}] must match brute-force 0-ULP"
            );
        }

        // Raycast hits the enabled floor with stable geom ID `bvh_floor`.
        let hit_on = world_bvh
            .raycast([0.5, 0.0, 0.5], [0.0, 0.0, -1.0], 5.0, None, true)
            .expect("raycast enabled");
        assert_eq!(hit_on.map(|h| h.geom_id), Some(bvh_floor));

        // Disabling the floor preserves geom IDs, suppresses raycast & collision, and checkpoints 0-ULP.
        world_bvh
            .set_geom_enabled(bvh_floor, false)
            .expect("disable floor");
        assert_eq!(world_bvh.is_geom_enabled(bvh_floor), Some(false));
        let hit_off = world_bvh
            .raycast([0.5, 0.0, 0.5], [0.0, 0.0, -1.0], 5.0, None, true)
            .expect("raycast disabled");
        assert!(hit_off.is_none(), "disabled floor must not intercept raycast");
        let cp = world_bvh.checkpoint();
        for _ in 0..20 {
            world_bvh.step(0.005, &cmd).expect("fall step 1");
        }
        let z_fell = world_bvh.qpos()[2];
        let q_after_fall = world_bvh.qpos().to_vec();
        assert!(
            z_fell < 0.06,
            "ball must fall past disabled floor z=0.1, got z={z_fell}"
        );

        // Checkpoint/restore replays the disabled-geom trajectory 0-ULP!
        world_bvh.restore(&cp).expect("restore");
        assert_eq!(world_bvh.is_geom_enabled(bvh_floor), Some(false));
        for _ in 0..20 {
            world_bvh.step(0.005, &cmd).expect("fall step 2");
        }
        for d in 0..7 {
            assert_eq!(world_bvh.qpos()[d].to_bits(), q_after_fall[d].to_bits());
        }

        // Re-enabling restores raycast hit at the exact same geom ID `bvh_floor`.
        world_bvh
            .set_geom_enabled(bvh_floor, true)
            .expect("reenable floor");
        let hit_back = world_bvh
            .raycast([0.5, 0.0, 0.5], [0.0, 0.0, -1.0], 5.0, None, true)
            .expect("raycast reenabled");
        assert_eq!(hit_back.map(|h| h.geom_id), Some(bvh_floor));
    }

    #[test]
    fn link_point_load_adds_exact_gravity_torque_and_checkpoints_0_ulp() {
        // Horizontal 1-link revolute arm rotating about +Y; gravity is -9.81 along Z.
        // A point load of `m = 2.0 kg` at local `+X = 0.5 m` creates body-frame torque
        // `r × (m g) = (0.5, 0, 0) × (0, 0, -2*9.81) = (0, +9.81, 0)` about +Y, so the
        // inverse-dynamics holding torque shifts by exact `-9.81 N·m`!
        let model = Arc::new(
            ArticulatedModel::new(vec![Link::new(
                "arm",
                None,
                Se3::identity(),
                JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None).expect("rev"),
                SpatialInertia::new(
                    1.0,
                    Vec3::new(0.25, 0.0, 0.0),
                    Mat3 {
                        m: [0.05, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.1],
                    },
                )
                .expect("inertia"),
            )])
            .expect("model"),
        );
        let mut world = RoboticsWorld::new(
            model,
            vec![0.0],
            vec![0.0],
            RoboticsWorldConfig::default(),
        )
        .expect("world");
        let cmd = WorldCommand::zero(1);
        let inv_empty = world.inverse_discrete(0.005, &cmd, &[0.0]).expect("inv empty");
        let load = LinkPointLoad::new(2.0, [0.5, 0.0, 0.0]);
        world.set_link_load(0, Some(load)).expect("set load");
        assert_eq!(world.link_load(0), Some(load));
        let inv_loaded = world.inverse_discrete(0.005, &cmd, &[0.0]).expect("inv loaded");

        let delta_tau = inv_loaded.qfrc_inverse[0] - inv_empty.qfrc_inverse[0];
        let expected_delta = -2.0 * 9.81 * 0.5;
        assert!(
            (delta_tau - expected_delta).abs() < 1.0e-10,
            "LinkPointLoad must shift static gravity holding torque by exact {expected_delta} N·m, got {delta_tau}"
        );

        let cp = world.checkpoint();
        for _ in 0..25 {
            world.step(0.005, &cmd).expect("loaded step 1");
        }
        let q1 = world.qpos()[0];
        let v1 = world.qvel()[0];
        assert!(
            q1 > 0.15,
            "loaded horizontal arm must swing downward (+Y rotation) under gravity, got q={q1}"
        );

        world.restore(&cp).expect("restore load cp");
        assert_eq!(world.link_load(0), Some(load));
        for _ in 0..25 {
            world.step(0.005, &cmd).expect("loaded step 2");
        }
        assert_eq!(world.qpos()[0].to_bits(), q1.to_bits());
        assert_eq!(world.qvel()[0].to_bits(), v1.to_bits());
    }

    #[test]
    fn joint_speed_limit_caps_velocity_in_primal_and_dual_and_checkpoints_0_ulp() {
        let model = Arc::new(
            ArticulatedModel::new(vec![Link::new(
                "rotor",
                None,
                Se3::identity(),
                JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).expect("rev"),
                iso_inertia(1.0, 0.1),
            )])
            .expect("model"),
        );
        let lanes = [
            RoboticsSolverLane::PrimalCoupledCones {
                encoding: fs_contact::primal_proximal::ConeEncoding::Elliptic,
                solver: fs_contact::primal_proximal::PrimalSolverConfig::default(),
            },
            RoboticsSolverLane::DualCoupledCones {
                encoding: fs_contact::primal_proximal::ConeEncoding::Elliptic,
                solver: PgsNesterovConfig::default(),
            },
        ];
        for lane in lanes {
            let mut world = RoboticsWorld::new(
                Arc::clone(&model),
                vec![0.0],
                vec![0.0],
                RoboticsWorldConfig {
                    gravity_world: [0.0; 3],
                    solver_lane: lane,
                    ..RoboticsWorldConfig::default()
                },
            )
            .expect("world");
            world
                .set_joint_speed_limit(0, Some(1.5))
                .expect("set speed limit");
            assert_eq!(world.joint_speed_limit(0), Some(1.5));

            let mut cmd_pos = WorldCommand::zero(1);
            cmd_pos.qfrc_applied[0] = 20.0;
            let cp = world.checkpoint();
            for _ in 0..30 {
                world.step(0.005, &cmd_pos).expect("pos speed step");
                assert!(
                    world.qvel()[0] <= 1.505,
                    "positive joint speed must stay bounded <= 1.5 rad/s, got {}",
                    world.qvel()[0]
                );
            }
            let q_pos = world.qpos()[0];
            let v_pos = world.qvel()[0];
            assert!(
                v_pos > 1.45,
                "joint under strong positive torque must saturate near +1.5 rad/s, got {v_pos}"
            );

            // Reverse torque must clamp symmetrically at -1.5 rad/s.
            let mut cmd_neg = WorldCommand::zero(1);
            cmd_neg.qfrc_applied[0] = -20.0;
            for _ in 0..50 {
                world.step(0.005, &cmd_neg).expect("neg speed step");
                assert!(
                    world.qvel()[0] >= -1.505,
                    "negative joint speed must stay bounded >= -1.5 rad/s, got {}",
                    world.qvel()[0]
                );
            }
            assert!(
                world.qvel()[0] < -1.45,
                "joint under strong negative torque must saturate near -1.5 rad/s, got {}",
                world.qvel()[0]
            );

            // Checkpoint/restore replays 0-ULP and preserves the runtime speed limit.
            world.restore(&cp).expect("restore speed cp");
            assert_eq!(world.joint_speed_limit(0), Some(1.5));
            for _ in 0..30 {
                world.step(0.005, &cmd_pos).expect("replay speed step");
            }
            assert_eq!(world.qpos()[0].to_bits(), q_pos.to_bits());
            assert_eq!(world.qvel()[0].to_bits(), v_pos.to_bits());

            // Clearing the speed limit lets velocity exceed 3.0 rad/s under the same torque.
            world
                .set_joint_speed_limit(0, None)
                .expect("clear speed limit");
            for _ in 0..20 {
                world.step(0.005, &cmd_pos).expect("unlimited step");
            }
            assert!(
                world.qvel()[0] > 3.0,
                "clearing speed limit must allow unbounded acceleration, got {}",
                world.qvel()[0]
            );
        }
    }

    #[test]
    fn mujoco4_series_and_o_margin_override_preserve_gap_adhesion() {
        // Sphere sitting 0.012 m above a static floor in zero gravity with
        // `margin_m = 0.01`, `gap_m = 0.02`, `adhesion_n = 25.0`.
        // Under MuJoCo 4.1.0+ `AdditiveMuJoCo4` + `SolMixRule::Series` + global
        // `contact_margin_override_m = Some(0.0)`:
        //   margin_eff = 0.0, gap_eff = 0.02, detection_reach_m = 0.02 > 0.012,
        //   includemargin_m = 0.0 -> contact is detected in the gap zone and pulls
        //   the sphere downward by adhesion without phantom air friction!
        let model = Arc::new(
            ArticulatedModel::new(vec![Link::new(
                "puck",
                None,
                Se3::identity(),
                JointModel::free(),
                iso_inertia(1.0, 0.02),
            )])
            .expect("model"),
        );
        let cfg = RoboticsWorldConfig {
            gravity_world: [0.0; 3],
            contact_mix_convention: ContactMixConvention::AdditiveMuJoCo4,
            contact_sol_mix: SolMixRule::Series,
            friction_mix: FrictionMix::Min,
            contact_margin_override_m: Some(0.0),
            ..RoboticsWorldConfig::default()
        };
        let mut world = RoboticsWorld::new(
            model,
            vec![0.0, 0.0, 0.112, 1.0, 0.0, 0.0, 0.0],
            vec![0.0; 6],
            cfg,
        )
        .expect("world");
        let floor_mat = ContactMaterial {
            margin_m: 0.01,
            gap_m: 0.0,
            adhesion_n: 0.0,
            ..ContactMaterial::default()
        };
        let puck_mat = ContactMaterial {
            margin_m: 0.01,
            gap_m: 0.02,
            adhesion_n: 25.0,
            ..ContactMaterial::default()
        };
        world
            .add_geom(
                WorldGeom::new(
                    None,
                    Se3::identity(),
                    WorldShape::Primitive(ColliderShape::Plane),
                    0.5,
                )
                .with_material(floor_mat),
            )
            .expect("floor");
        world
            .add_geom(
                WorldGeom::new(
                    Some(0),
                    Se3::identity(),
                    WorldShape::Primitive(ColliderShape::Sphere { radius: 0.1 }),
                    0.5,
                )
                .with_material(puck_mat),
            )
            .expect("puck");

        let report = world.step(0.005, &WorldCommand::zero(6)).expect("step");
        assert_eq!(
            report.contact_count, 1,
            "o_margin=0.0 must preserve gap_m=0.02 detection reach so gap-zone adhesive contact activates"
        );
        assert!(
            world.last_total_adhesion_pull_n() > 1.0,
            "gap-zone adhesive contact must pull sphere toward floor, pull={}",
            world.last_total_adhesion_pull_n()
        );
        assert!(
            world.qvel()[2] < -1.0e-3,
            "adhesion across the 0.012 m gap must accelerate sphere downward, vz={}",
            world.qvel()[2]
        );
    }

    #[test]
    fn wave_r3_2_sleep_island_b97209e_tendon_wrenches_and_dual_arena() {
        // 1. Two independent free bodies (tree 0 and tree 1) coupled by a stretched spatial
        //    tendon + an explicit actuator tree coupling: verify island merge, dof_length_m
        //    geom scaling, whole-island sleep/wake cycle, b97209e zeroing, DualArena usage,
        //    and Force sensor readback populated via `inputs.tendon_wrenches`.
        let model = Arc::new(
            ArticulatedModel::new(vec![
                Link::new("a", None, Se3::identity(), JointModel::free(), iso_inertia(2.0, 0.2)),
                Link::new("b", None, Se3::identity(), JointModel::free(), iso_inertia(2.0, 0.2)),
            ])
            .expect("2-tree model"),
        );
        let q0 = vec![
            0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, // body a
            2.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, // body b
        ];
        let v0 = vec![0.0; 12];
        let cfg = RoboticsWorldConfig {
            gravity_world: [0.0; 3],
            enable_sleep: true,
            sleep_vel_tol: 1.0e-2,
            sleep_steps_required: 2,
            solver_lane: RoboticsSolverLane::default(),
            ..RoboticsWorldConfig::default()
        };
        let mut world = RoboticsWorld::new(model, q0, v0, cfg).expect("world");
        world
            .add_geom(WorldGeom::new(
                Some(0),
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Sphere { radius: 0.4 }),
                0.5,
            ))
            .expect("geom a");
        world
            .add_geom(WorldGeom::new(
                Some(1),
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Sphere { radius: 0.4 }),
                0.5,
            ))
            .expect("geom b");

        // Translational DoFs have dof_length == 1.0; rotational DoFs match sphere radius 0.4 m.
        assert!((world.dof_lengths_m()[0] - 1.0).abs() < 1.0e-12);
        assert!((world.dof_lengths_m()[3] - 0.4).abs() < 1.0e-12);
        assert!((world.dof_lengths_m()[9] - 0.4).abs() < 1.0e-12);

        // Attach a spatial tendon from body a -> body b with rest length 1.0 (stretched by 1.0 m, k = 10 N/m).
        let mut ten = TendonSpec::spatial(
            "tether",
            vec![
                SpatialPathItem::Site(SiteAttachment {
                    link: Some(0),
                    local_pos: [0.0; 3],
                }),
                SpatialPathItem::Site(SiteAttachment {
                    link: Some(1),
                    local_pos: [0.0; 3],
                }),
            ],
        );
        ten.spring = TendonSpringLaw::TwoSided {
            stiffness: 10.0,
            damping: 0.0,
            rest_range: [1.0, 1.0],
        };
        world.add_tendon(ten).expect("add spatial tendon");
        world.add_actuator_tree_coupling(0, 1).expect("actuator coupling");

        let rep = world.step(0.002, &WorldCommand::zero(12)).expect("step 1");
        assert_eq!(rep.island_count, 1, "coupled trees must merge into 1 island");
        assert!(
            world.step_arena_peak_bytes() > 0,
            "DualArena<f64> must serve step scratch buffers"
        );
        assert!(
            world.last_tendon_scalar_forces()[0] < -9.0,
            "stretched spatial tendon must carry ~-10 N scalar tension, got {}",
            world.last_tendon_scalar_forces()[0]
        );

        // Evaluate a Force sensor attached to free-floating body 0: because body 0 has no
        // parent joint constraint, Newton's 2nd law requires `cfrc_int = I*a - cfrc_ext ≈ 0`.
        // Without `inputs.tendon_wrenches`, this falsely reads ~10 N of phantom joint force!
        let sensor_scene = SensorScene {
            sites: vec![SiteSpec {
                body: Some(0),
                local_pose: Se3::identity(),
                shape: SiteShape::Sphere { radius: 0.01 },
            }],
            geoms: Vec::new(),
            cameras: Vec::new(),
        };
        let bindings = [SensorBinding::new(
            RoboticsSensorKind::Force { site: 0 },
            None,
            0,
        )];
        let mut s_out = [0.0_f64; 3];
        world
            .evaluate_sensors(&sensor_scene, &bindings, SensorStage::Acc, &mut s_out)
            .expect("eval Force sensor");
        let f_mag = det::sqrt(s_out[0] * s_out[0] + s_out[1] * s_out[1] + s_out[2] * s_out[2]);
        assert!(
            f_mag < 1.0e-2,
            "Free-body Force sensor must cancel ~10 N tendon acceleration via inputs.tendon_wrenches, got {s_out:?}"
        );

        // Also check a hinge-anchored link pulled radially by a stretched 10 N spatial tendon:
        // with zero torque about z (`qacc == 0`), the parent-joint Force sensor MUST read exact 10 N!
        {
            let fixed_model = Arc::new(
                ArticulatedModel::new(vec![Link::new(
                    "anchored",
                    None,
                    Se3::identity(),
                    JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).expect("rev"),
                    iso_inertia(1.0, 0.2),
                )])
                .expect("hinged model"),
            );
            let mut fixed_world = RoboticsWorld::new(
                fixed_model,
                vec![0.0],
                vec![0.0],
                RoboticsWorldConfig {
                    gravity_world: [0.0; 3],
                    ..RoboticsWorldConfig::default()
                },
            )
            .expect("hinged world");
            let mut fixed_ten = TendonSpec::spatial(
                "anchor_pull",
                vec![
                    SpatialPathItem::Site(SiteAttachment {
                        link: Some(0),
                        local_pos: [0.0; 3],
                    }),
                    SpatialPathItem::Site(SiteAttachment {
                        link: None,
                        local_pos: [2.0, 0.0, 0.0],
                    }),
                ],
            );
            fixed_ten.spring = TendonSpringLaw::TwoSided {
                stiffness: 10.0,
                damping: 0.0,
                rest_range: [1.0, 1.0],
            };
            fixed_world.add_tendon(fixed_ten).expect("add fixed tendon");
            fixed_world
                .step(0.002, &WorldCommand::zero(1))
                .expect("step hinged");
            let mut f_anchor = [0.0_f64; 3];
            fixed_world
                .evaluate_sensors(&sensor_scene, &bindings, SensorStage::Acc, &mut f_anchor)
                .expect("eval anchored Force sensor");
            let f_anchor_mag = det::sqrt(
                f_anchor[0] * f_anchor[0] + f_anchor[1] * f_anchor[1] + f_anchor[2] * f_anchor[2],
            );
            assert!(
                (f_anchor_mag - 10.0).abs() < 1.0e-6,
                "Hinged-link Force sensor must observe exact 10 N spatial tendon pull, got {f_anchor:?}"
            );
        }

        // 2. Whole-island sleep gating + circular sleep cycle + b97209e zeroing + whole-island wake:
        // Move bodies to rest length (no net force), give body 1 fast spin -> body 0 MUST NOT sleep
        // while its island partner body 1 is awake and moving!
        let q_rest = vec![
            0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, // body a
            1.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, // body b (exact rest length 1.0)
        ];
        let mut v_spin = vec![0.0; 12];
        v_spin[9] = 0.2; // 0.4 * 0.2 = 0.08 m/s > sleep_vel_tol (0.01 m/s)
        world.reset_state(0.0, &q_rest, &v_spin).expect("reset spin");
        for _ in 0..4 {
            world.step(0.002, &WorldCommand::zero(12)).expect("step spin");
        }
        assert!(
            world.tree_awake()[0] && world.tree_awake()[1],
            "whole-island gating must prevent body 0 from sleeping while coupled body 1 is spinning"
        );

        // Now zero both velocities -> after `sleep_steps_required` (2) quiet steps, BOTH trees
        // sleep together in a 2-node circular cycle (`0 -> 1 -> 0`) with b97209e zeroing!
        world
            .reset_state(0.0, &q_rest, &[0.0; 12])
            .expect("reset quiet");
        for _ in 0..3 {
            world.step(0.002, &WorldCommand::zero(12)).expect("step quiet");
        }
        assert!(
            !world.tree_awake()[0] && !world.tree_awake()[1],
            "both trees in quiet island must sleep together: {:?}",
            world.tree_awake()
        );
        assert_eq!(
            world.tree_sleep_cycle(),
            &[1, 0],
            "sleeping 2-tree island must form circular cycle 0 -> 1 -> 0"
        );
        assert!(world.qvel().iter().all(|&v| v == 0.0));
        assert!(world.qacc_last.iter().all(|&a| a == 0.0));

        // Poke ONLY tree 0 -> circular cycle wake MUST wake BOTH tree 0 and tree 1 atomically!
        let mut poke = WorldCommand::zero(12);
        poke.qfrc_applied[0] = 5.0;
        world.step(0.002, &poke).expect("poke step");
        assert!(
            world.tree_awake()[0] && world.tree_awake()[1],
            "waking tree 0 must atomically wake its entire sleeping island cycle"
        );
        assert_eq!(world.tree_sleep_cycle(), &[-1, -1]);
    }

    #[test]
    fn wave_r3_2_set_const_4group_mutators_match_fresh_world() {
        let make_world = |mass: f64, inertia_diag: f64, arm: f64, damp: f64, radius: f64| {
            let dyn_p = JointDynamicsParams::ZERO
                .with_armature(arm)
                .expect("arm")
                .with_damping(damp)
                .expect("damp");
            let j0 = JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None)
                .expect("rev")
                .with_dynamics(dyn_p)
                .expect("dyn");
            let model = Arc::new(
                ArticulatedModel::new(vec![
                    Link::new(
                        "arm",
                        None,
                        Se3::identity(),
                        j0,
                        SpatialInertia::new(
                            mass,
                            Vec3::new(0.25, 0.0, 0.0),
                            Mat3 {
                                m: [
                                    inertia_diag, 0.0, 0.0, 0.0, inertia_diag, 0.0, 0.0, 0.0,
                                    inertia_diag,
                                ],
                            },
                        )
                        .expect("inertia"),
                    ),
                    Link::new(
                        "free_box",
                        None,
                        Se3::identity(),
                        JointModel::free(),
                        iso_inertia(mass, inertia_diag),
                    ),
                ])
                .expect("model"),
            );
            let q0 = vec![0.3, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0];
            let v0 = vec![0.1, 0.0, 0.0, 0.0, 0.2, -0.1, 0.05];
            let cfg = RoboticsWorldConfig {
                gravity_world: [0.0, 0.0, -9.81],
                fluid_medium: FluidMedium::air(Vec3::new(0.0, 0.0, 0.0)),
                enable_passive_fluid: true,
                solver_lane: RoboticsSolverLane::default(),
                ..RoboticsWorldConfig::default()
            };
            let mut w = RoboticsWorld::new(model, q0, v0, cfg).expect("world");
            w.add_geom(WorldGeom::new(
                Some(0),
                Se3::from_parts(So3::identity(), Vec3::new(0.25, 0.0, 0.0)).expect("tf"),
                WorldShape::Primitive(ColliderShape::Sphere { radius }),
                0.5,
            ))
            .expect("arm geom");
            w.add_geom(WorldGeom::new(
                Some(1),
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Sphere { radius }),
                0.5,
            ))
            .expect("box geom");
            w
        };

        // World A starts at nominal params, then mutates via deferred O4 mutators + single set_const.
        let mut w_mut = make_world(1.0, 0.05, 0.01, 0.1, 0.15);
        let mut mask = SetConstGroupMask::NONE;
        mask |= w_mut
            .scale_link_mass_inertia_deferred(0, 2.5, 3.0)
            .expect("scale arm");
        mask |= w_mut
            .scale_link_mass_inertia_deferred(1, 2.5, 3.0)
            .expect("scale box");
        mask |= w_mut
            .set_link_joint_armature_damping_deferred(0, Some(0.08), Some(0.45))
            .expect("arm/damp");
        mask |= w_mut.scale_geom_size_deferred(0, 2.0).expect("scale g0");
        mask |= w_mut.scale_geom_size_deferred(1, 2.0).expect("scale g1");
        w_mut.set_const(mask).expect("set_const");

        // World B is freshly built from scratch with the exact target parameters.
        let mut w_ref = make_world(2.5, 0.15, 0.08, 0.45, 0.30);

        for (a, b) in w_mut
            .dof_lengths_m()
            .iter()
            .zip(w_ref.dof_lengths_m().iter())
        {
            assert!(
                (a - b).abs() <= 1.0e-12,
                "dof_length_m mismatch after set_const: {a} vs {b}"
            );
        }
        for (a, b) in w_mut
            .invweight0()
            .dof_invweight0
            .iter()
            .zip(w_ref.invweight0().dof_invweight0.iter())
        {
            assert!(
                (a - b).abs() <= 1.0e-12,
                "dof_invweight0 mismatch after set_const: {a} vs {b}"
            );
        }

        // Run 25 coupled steps with fluid + gravity + actuation -> must match to < 1e-12!
        let mut cmd = WorldCommand::zero(7);
        cmd.qfrc_applied[0] = 1.5;
        for _ in 0..25 {
            w_mut.step(0.004, &cmd).expect("mut step");
            w_ref.step(0.004, &cmd).expect("ref step");
        }
        for (i, (&a, &b)) in w_mut.qpos().iter().zip(w_ref.qpos().iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1.0e-12,
                "qpos[{i}] mismatch after mutate+set_const vs fresh world: {a} vs {b}"
            );
        }
        for (i, (&a, &b)) in w_mut.qvel().iter().zip(w_ref.qvel().iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1.0e-12,
                "qvel[{i}] mismatch after mutate+set_const vs fresh world: {a} vs {b}"
            );
        }
    }
}
