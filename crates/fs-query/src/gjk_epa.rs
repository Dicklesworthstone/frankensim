//! Shrunk-core Montanari (ToG 2017) signed-volume GJK and caller-scratch
//! zero-allocation EPA modeled on MuJoCo 4.1.1 (`engine_collision_gjk.c`).
//!
//! Key guarantees:
//! - `#![forbid(unsafe_code)]`, zero `.mul_add` (cross-ISA deterministic `f64`).
//! - Sphere/capsule radii and half pair-margins are stripped during the fast
//!   GJK pass so separated and shallow contacts skip EPA completely and inflate
//!   exact surface witnesses.
//! - Discrete polytope pairs (`Box`, `ConvexHull`, `HFieldPrism`, and shrunk
//!   `Sphere`/`Capsule` cores at zero margin) use `epsilon = 0.0` Frank-Wolfe
//!   duality gap for exact finite termination.
//! - [`GjkEpaScratch`] stores EPA polytope vertices (`5 + N`), faces (`6 * N`)
//!   with packed `3 × 10-bit` vertex indices (`kmax <= 1000`), horizon edges,
//!   an explicit iterative DFS stack, and reusable MultiCCD polygon clipping
//!   buffers — zero heap allocations on warm calls.
//! - Normal convention matches [`crate::primitives`]: `normal` points from
//!   shape 1 toward shape 2; `distance` is signed (negative = penetration).
#![forbid(unsafe_code)]

use crate::hull::ConvexHull;
use crate::primitives::{
    ColliderPose, ColliderShape, MIN_VAL, PosedPrimitive, PrimitiveError, add, add_scaled, cross,
    dot, neg, scale, sub,
};
use core::fmt;
use fs_evidence::NumericalKind;

/// Maximum supported EPA iteration count (`5 + 1000 = 1005 <= 1023`, fitting
/// in packed `3 × 10-bit` face vertex indices).
pub const MAX_EPA_ITERATIONS: usize = 1000;

/// Default GJK/EPA iteration budget.
pub const DEFAULT_CCD_ITERATIONS: usize = 128;

/// Default GJK/EPA convergence tolerance `[m]`.
pub const DEFAULT_CCD_TOLERANCE: f64 = 1.0e-12;

/// Default MultiCCD polygon buffer vertex capacity in [`GjkEpaScratch`].
pub const DEFAULT_POLYGON_CAPACITY: usize = 64;

const MIN_VAL2: f64 = MIN_VAL * MIN_VAL;
const MAX_LIMIT: f64 = 1.0e30;
const VERT_MASK: u32 = 0x3FF;
const SIN_120: f64 = 0.866_025_403_784_438_6;
const COS_120: f64 = -0.5;
const AXIAL_TILT_TIEBREAK: f64 = 1.0e-3;

/// Pack three 10-bit EPA polytope vertex indices (`< 1024`) into one `u32`.
#[inline]
#[must_use]
pub const fn pack_face_verts(v0: u16, v1: u16, v2: u16) -> u32 {
    (v0 as u32 & VERT_MASK) | ((v1 as u32 & VERT_MASK) << 10) | ((v2 as u32 & VERT_MASK) << 20)
}

/// Unpack three 10-bit EPA polytope vertex indices from a packed `u32`.
#[inline]
#[must_use]
pub const fn unpack_face_verts(packed: u32) -> [usize; 3] {
    [
        (packed & VERT_MASK) as usize,
        ((packed >> 10) & VERT_MASK) as usize,
        ((packed >> 20) & VERT_MASK) as usize,
    ]
}

/// Typed 10-variant status of an EPA run (1-to-1 with active MuJoCo 4.1.1
/// `mjEPAStatus` outcomes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EpaStatus {
    /// EPA was skipped (separated/shrunk-core/touching) or detected no overlap.
    NoContact,
    /// EPA produced a valid closest face on the expanding polytope.
    Success,
    /// Initial 1-simplex hexahedron remained non-convex after tilt recovery.
    P2NonConvex,
    /// Origin lay directly on a face of the 1-simplex hexahedron.
    P2OriginOnFace,
    /// Initial 2-simplex triangle had a degenerate normal.
    P3BadNormal,
    /// Positive normal probe `v4` fell inside the initial 2-simplex.
    P3InvalidV4,
    /// Negative normal probe `v5` fell inside the initial 2-simplex.
    P3InvalidV5,
    /// Initial 2-simplex hexahedron/tetrahedron failed to enclose the origin.
    P3MissingOrigin,
    /// Origin lay on the plane/face of the initial 2-simplex expansion.
    P3OriginOnFace,
    /// Initial 3-simplex tetrahedron failed to enclose the origin.
    P4MissingOrigin,
}

/// Typed refusal for GJK/EPA queries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GjkEpaError {
    /// Underlying primitive shape or pose validation refused.
    Geometry(PrimitiveError),
    /// Invalid solver configuration (zero or oversized iterations, bad tolerance/cutoff).
    InvalidConfig {
        /// Short machine-stable reason.
        reason: &'static str,
    },
    /// Caller-supplied [`GjkEpaScratch`] was allocated for fewer iterations than requested.
    ScratchTooSmall {
        /// Iterations requested by [`CcdConfig`].
        needed_iterations: usize,
        /// Iterations supported by the supplied scratch.
        capacity_iterations: usize,
    },
    /// An unbounded plane was passed directly to bounded GJK/EPA; route via
    /// [`crate::multiccd::plane_convex_contacts`].
    UnboundedPlane,
    /// A heightfield prism had non-finite vertices or degenerate geometry.
    InvalidPrism {
        /// Short machine-stable reason.
        reason: &'static str,
    },
}

impl fmt::Display for GjkEpaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Geometry(e) => write!(f, "geometry refused: {e}"),
            Self::InvalidConfig { reason } => write!(f, "invalid GJK/EPA config: {reason}"),
            Self::ScratchTooSmall {
                needed_iterations,
                capacity_iterations,
            } => write!(
                f,
                "GjkEpaScratch holds {capacity_iterations} iterations, need {needed_iterations} \
                 (construct with GjkEpaScratch::for_config(&config) or GjkEpaScratch::default() \
                 for DEFAULT_CCD_ITERATIONS={DEFAULT_CCD_ITERATIONS})"
            ),
            Self::UnboundedPlane => {
                f.write_str("unbounded plane requires plane_convex_contacts, not raw GJK/EPA")
            }
            Self::InvalidPrism { reason } => write!(f, "invalid heightfield prism: {reason}"),
        }
    }
}

impl core::error::Error for GjkEpaError {}

impl From<PrimitiveError> for GjkEpaError {
    fn from(value: PrimitiveError) -> Self {
        Self::Geometry(value)
    }
}

/// Supported convex collider geometries in local coordinates.
#[derive(Clone, Copy, Debug)]
pub enum ConvexGeom<'a> {
    /// Infinite plane `z = 0`, solid for `z <= 0`, outward normal `+z`.
    Plane,
    /// Sphere centered at the local origin.
    Sphere {
        /// Positive radius `[m]`.
        radius: f64,
    },
    /// Capsule along local `z` (`|z| <= half_length` swept by `radius`).
    Capsule {
        /// Positive radius `[m]`.
        radius: f64,
        /// Positive half segment length `[m]`.
        half_length: f64,
    },
    /// Axis-aligned ellipsoid with positive semi-axes.
    Ellipsoid {
        /// Semi-axis lengths `[rx, ry, rz]` `[m]`.
        radii: [f64; 3],
    },
    /// Solid cylinder along local `z`.
    Cylinder {
        /// Positive radius `[m]`.
        radius: f64,
        /// Positive half barrel length `[m]`.
        half_length: f64,
    },
    /// Box with positive local half extents.
    Box {
        /// Half extents `[hx, hy, hz]` `[m]`.
        half_extents: [f64; 3],
    },
    /// Validated 3D convex polytope hull with [`crate::hull::HullEdgeBlocks4`].
    Hull(&'a ConvexHull),
    /// Six-vertex triangular heightfield prism (`vertices[0..3]` top triangle
    /// CCW viewed from `+z`, `vertices[3..6]` matching bottom triangle).
    HFieldPrism {
        /// Six local vertices `[top0, top1, top2, bot0, bot1, bot2]`.
        vertices: [[f64; 3]; 6],
    },
}

impl<'a> ConvexGeom<'a> {
    /// Convert an analytic [`ColliderShape`] into [`ConvexGeom`].
    #[must_use]
    pub const fn from_shape(shape: ColliderShape) -> Self {
        match shape {
            ColliderShape::Plane => Self::Plane,
            ColliderShape::Sphere { radius } => Self::Sphere { radius },
            ColliderShape::Capsule {
                radius,
                half_length,
            } => Self::Capsule {
                radius,
                half_length,
            },
            ColliderShape::Ellipsoid { radii } => Self::Ellipsoid { radii },
            ColliderShape::Cylinder {
                radius,
                half_length,
            } => Self::Cylinder {
                radius,
                half_length,
            },
            ColliderShape::Box { half_extents } => Self::Box { half_extents },
        }
    }

    /// Validate local shape parameters.
    ///
    /// # Errors
    /// Returns [`GjkEpaError::Geometry`] or [`GjkEpaError::InvalidPrism`].
    pub fn validate(&self) -> Result<(), GjkEpaError> {
        match *self {
            Self::Plane => Ok(()),
            Self::Sphere { radius } => Ok(ColliderShape::Sphere { radius }.validate()?),
            Self::Capsule {
                radius,
                half_length,
            } => Ok(ColliderShape::Capsule {
                radius,
                half_length,
            }
            .validate()?),
            Self::Ellipsoid { radii } => Ok(ColliderShape::Ellipsoid { radii }.validate()?),
            Self::Cylinder {
                radius,
                half_length,
            } => Ok(ColliderShape::Cylinder {
                radius,
                half_length,
            }
            .validate()?),
            Self::Box { half_extents } => Ok(ColliderShape::Box { half_extents }.validate()?),
            Self::Hull(_) => Ok(()),
            Self::HFieldPrism { vertices } => {
                for v in &vertices {
                    if !(v[0].is_finite() && v[1].is_finite() && v[2].is_finite()) {
                        return Err(GjkEpaError::InvalidPrism {
                            reason: "prism vertex must be finite",
                        });
                    }
                }
                let e1 = sub(vertices[1], vertices[0]);
                let e2 = sub(vertices[2], vertices[0]);
                let top_n = cross(e1, e2);
                if dot(top_n, top_n) <= MIN_VAL2 {
                    return Err(GjkEpaError::InvalidPrism {
                        reason: "prism top triangle is degenerate",
                    });
                }
                if top_n[2] <= 0.0 {
                    return Err(GjkEpaError::InvalidPrism {
                        reason: "prism top triangle must be CCW viewed from +z",
                    });
                }
                for k in 0..3 {
                    if vertices[3 + k][2] >= vertices[k][2] {
                        return Err(GjkEpaError::InvalidPrism {
                            reason: "prism bottom vertices must lie strictly below top vertices",
                        });
                    }
                }
                Ok(())
            }
        }
    }

    /// Whether the geometry has a finite discrete set of extreme points.
    #[must_use]
    pub const fn is_discrete(&self, shrunk: bool) -> bool {
        match self {
            Self::Box { .. } | Self::Hull(_) | Self::HFieldPrism { .. } => true,
            Self::Sphere { .. } | Self::Capsule { .. } => shrunk,
            Self::Plane | Self::Ellipsoid { .. } | Self::Cylinder { .. } => false,
        }
    }

    /// Intrinsic spherical sweep radius stripped during shrunk-core GJK.
    #[must_use]
    pub const fn core_radius(&self) -> f64 {
        match *self {
            Self::Sphere { radius } | Self::Capsule { radius, .. } => radius,
            _ => 0.0,
        }
    }
}

/// A posed convex geometry with an optional per-object inflation margin.
#[derive(Clone, Copy, Debug)]
pub struct PosedConvex<'a> {
    /// Local geometry.
    pub geom: ConvexGeom<'a>,
    /// Rigid `SO(3)` world pose (`world = R * local + p`).
    pub pose: ColliderPose,
    /// Nonnegative per-object margin `[m]` (`0.5 * margin` stripped per shape
    /// during shrunk-core GJK when active; default `0.0`).
    pub margin: f64,
}

impl<'a> PosedConvex<'a> {
    /// Construct a posed convex object with zero per-object margin.
    #[must_use]
    pub const fn new(geom: ConvexGeom<'a>, pose: ColliderPose) -> Self {
        Self {
            geom,
            pose,
            margin: 0.0,
        }
    }

    /// Construct a posed convex object with an explicit per-object margin.
    #[must_use]
    pub const fn with_margin(geom: ConvexGeom<'a>, pose: ColliderPose, margin: f64) -> Self {
        Self { geom, pose, margin }
    }

    /// Construct from a [`PosedPrimitive`].
    #[must_use]
    pub fn from_primitive(primitive: &PosedPrimitive, margin: f64) -> Self {
        Self {
            geom: ConvexGeom::from_shape(*primitive.shape()),
            pose: *primitive.pose(),
            margin,
        }
    }

    /// Validate pose, shape, and margin.
    ///
    /// # Errors
    /// Returns [`GjkEpaError`].
    pub fn validate(&self) -> Result<(), GjkEpaError> {
        self.pose.validate()?;
        self.geom.validate()?;
        if !self.margin.is_finite() || self.margin < 0.0 {
            return Err(GjkEpaError::InvalidConfig {
                reason: "object margin must be finite and nonnegative",
            });
        }
        Ok(())
    }

    /// An interior reference point in world coordinates for GJK initialization.
    #[must_use]
    pub fn center_world(&self) -> [f64; 3] {
        let local = match self.geom {
            ConvexGeom::Hull(h) => h.center(),
            ConvexGeom::HFieldPrism { vertices } => {
                let mut sum = [0.0; 3];
                for &v in &vertices {
                    sum = add(sum, v);
                }
                scale(sum, 1.0 / 6.0)
            }
            _ => [0.0; 3],
        };
        self.pose.transform_point(local)
    }

    /// Evaluate the world-space support point and discrete vertex ID (`-1` for
    /// smooth/continuous shapes) along `dir_world`.
    ///
    /// When `shrunk` is `true`, `Sphere` collapses to its center point and
    /// `Capsule` collapses to its axis segment; `margin` is not applied here.
    pub fn support_world(
        &self,
        dir_world: [f64; 3],
        shrunk: bool,
        mut warm_vert: Option<&mut Option<u32>>,
    ) -> ([f64; 3], i32) {
        let local_dir = self.pose.inverse_transform_vector(dir_world);
        let (local_pt, vid) = match self.geom {
            ConvexGeom::Plane => ([0.0; 3], -1),
            ConvexGeom::Sphere { radius } => {
                if shrunk {
                    ([0.0; 3], 0)
                } else {
                    let pt = ColliderShape::Sphere { radius }
                        .support_local(local_dir)
                        .unwrap_or([radius, 0.0, 0.0]);
                    (pt, -1)
                }
            }
            ConvexGeom::Capsule {
                radius,
                half_length,
            } => {
                if shrunk {
                    if local_dir[2] >= 0.0 {
                        ([0.0, 0.0, half_length], 1)
                    } else {
                        ([0.0, 0.0, -half_length], 0)
                    }
                } else {
                    let pt = ColliderShape::Capsule {
                        radius,
                        half_length,
                    }
                    .support_local(local_dir)
                    .unwrap_or([radius, 0.0, half_length]);
                    (pt, -1)
                }
            }
            ConvexGeom::Ellipsoid { radii } => {
                let pt = ColliderShape::Ellipsoid { radii }
                    .support_local(local_dir)
                    .unwrap_or([radii[0], 0.0, 0.0]);
                (pt, -1)
            }
            ConvexGeom::Cylinder {
                radius,
                half_length,
            } => {
                let pt = ColliderShape::Cylinder {
                    radius,
                    half_length,
                }
                .support_local(local_dir)
                .unwrap_or([radius, 0.0, half_length]);
                (pt, -1)
            }
            ConvexGeom::Box { half_extents } => {
                let bx = if local_dir[0] >= 0.0 { 1 } else { 0 };
                let by = if local_dir[1] >= 0.0 { 2 } else { 0 };
                let bz = if local_dir[2] >= 0.0 { 4 } else { 0 };
                let pt = [
                    if bx != 0 {
                        half_extents[0]
                    } else {
                        -half_extents[0]
                    },
                    if by != 0 {
                        half_extents[1]
                    } else {
                        -half_extents[1]
                    },
                    if bz != 0 {
                        half_extents[2]
                    } else {
                        -half_extents[2]
                    },
                ];
                (pt, bx | by | bz)
            }
            ConvexGeom::Hull(hull) => {
                let seed = warm_vert.as_deref().copied().flatten();
                let (idx, pt) = hull.hillclimb_support(local_dir, seed);
                if let Some(slot) = warm_vert.as_deref_mut() {
                    *slot = Some(idx);
                }
                (pt, idx as i32)
            }
            ConvexGeom::HFieldPrism { vertices } => {
                let mut best = 0usize;
                let mut best_d = dot(local_dir, vertices[0]);
                for (i, &v) in vertices.iter().enumerate().skip(1) {
                    let d = dot(local_dir, v);
                    if d > best_d {
                        best_d = d;
                        best = i;
                    }
                }
                (vertices[best], best as i32)
            }
        };
        (self.pose.transform_point(local_pt), vid)
    }
}

/// Configuration for [`ccd_query`] and [`gjk_distance`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CcdConfig {
    /// Maximum GJK and EPA iterations (`1..=MAX_EPA_ITERATIONS`).
    pub max_iterations: usize,
    /// Convergence tolerance `[m]` (`> 0`, finite).
    pub tolerance: f64,
    /// Upper surface-distance cutoff `[m]` (`>= 0`; may be `f64::INFINITY` to
    /// always compute exact separation distance, or `0.0` for boolean overlap
    /// + penetration only).
    pub dist_cutoff: f64,
    /// Whether to run EPA when the pair overlaps (deeply, outside shrunk core).
    pub run_epa: bool,
}

impl Default for CcdConfig {
    fn default() -> Self {
        Self {
            max_iterations: DEFAULT_CCD_ITERATIONS,
            tolerance: DEFAULT_CCD_TOLERANCE,
            dist_cutoff: f64::INFINITY,
            run_epa: true,
        }
    }
}

impl CcdConfig {
    /// Validate configuration parameters.
    ///
    /// # Errors
    /// Returns [`GjkEpaError::InvalidConfig`].
    pub fn validate(&self) -> Result<(), GjkEpaError> {
        if self.max_iterations == 0 || self.max_iterations > MAX_EPA_ITERATIONS {
            return Err(GjkEpaError::InvalidConfig {
                reason: "max_iterations must be in 1..=1000",
            });
        }
        if !self.tolerance.is_finite() || self.tolerance <= 0.0 {
            return Err(GjkEpaError::InvalidConfig {
                reason: "tolerance must be finite and positive",
            });
        }
        if self.dist_cutoff.is_nan() || self.dist_cutoff < 0.0 {
            return Err(GjkEpaError::InvalidConfig {
                reason: "dist_cutoff must be nonnegative (or +infinity)",
            });
        }
        Ok(())
    }
}

/// Optional warm-start state persisted across frames by the caller.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CcdWarmStart {
    /// Previous world witness on shape 1.
    pub x1: [f64; 3],
    /// Previous world witness on shape 2.
    pub x2: [f64; 3],
    /// Cached hull vertex index on shape 1.
    pub vert_index1: Option<u32>,
    /// Cached hull vertex index on shape 2.
    pub vert_index2: Option<u32>,
    /// Whether `(x1, x2)` holds a valid previous witness pair.
    pub valid: bool,
}

/// Final 1..=4 support witness vertices from GJK or the closest EPA face.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimplexWitness {
    /// Number of valid witness vertices (`0..=4`).
    pub count: usize,
    /// World support points on shape 1.
    pub vert1: [[f64; 3]; 4],
    /// World support points on shape 2.
    pub vert2: [[f64; 3]; 4],
    /// Discrete vertex indices on shape 1 (`-1` if smooth/continuous).
    pub index1: [i32; 4],
    /// Discrete vertex indices on shape 2 (`-1` if smooth/continuous).
    pub index2: [i32; 4],
}

impl Default for SimplexWitness {
    fn default() -> Self {
        Self {
            count: 0,
            vert1: [[0.0; 3]; 4],
            vert2: [[0.0; 3]; 4],
            index1: [-1; 4],
            index2: [-1; 4],
        }
    }
}

/// Result of a shrunk-core GJK/EPA query.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CcdResult {
    /// `true` when the true surfaces are strictly separated (`distance > 0`)
    /// or exited early past `dist_cutoff`.
    pub separated: bool,
    /// `true` when GJK exited early because the separation lower bound exceeded
    /// `dist_cutoff`.
    pub cutoff_exceeded: bool,
    /// Signed surface distance `[m]` (positive = separated, negative = penetrating).
    pub distance: f64,
    /// Unit contact normal pointing **from shape 1 toward shape 2**.
    pub normal: [f64; 3],
    /// Witness point on shape 1's surface in world coordinates.
    pub x1: [f64; 3],
    /// Witness point on shape 2's surface in world coordinates.
    pub x2: [f64; 3],
    /// Dual lower bound on signed distance `[m]`.
    pub lower_bound: f64,
    /// Dual upper bound on signed distance `[m]`.
    pub upper_bound: f64,
    /// Nonnegative dual gap `upper_bound - lower_bound` `[m]`.
    pub dual_gap: f64,
    /// `true` when GJK/EPA met its duality-gap termination criterion.
    pub converged: bool,
    /// Authority tag (`NumericalKind::Estimate` for nominal floating-point
    /// GJK/EPA; use `fs_query::convex_separation` for outward-rounded bounds).
    pub authority: NumericalKind,
    /// Number of GJK iterations executed.
    pub gjk_iterations: usize,
    /// Number of EPA iterations executed (`0` if EPA was skipped).
    pub epa_iterations: usize,
    /// `true` when the answer came from the shrunk-core pass without running EPA.
    pub used_shrunk_core: bool,
    /// Status of the EPA run ([`EpaStatus::NoContact`] if skipped).
    pub epa_status: EpaStatus,
    /// Support witnesses for downstream MultiCCD patch generation.
    pub simplex: SimplexWitness,
}

#[derive(Clone, Copy, Debug, Default)]
struct EpaVertex {
    vert: [f64; 3],
    vert1: [f64; 3],
    vert2: [f64; 3],
    index1: i32,
    index2: i32,
}

#[derive(Clone, Copy, Debug, Default)]
struct EpaFace {
    verts: u32,
    adj: [u32; 3],
    /// Origin projection on face, oriented outward from polytope.
    v: [f64; 3],
    /// Signed squared norm of `v`; negative when the origin lies outside this face.
    dist2: f64,
    map_index: i32, // >=0: slot in map, -1: not in map, -2: deleted
}

/// Caller-owned reusable scratch for zero-allocation EPA and MultiCCD clipping.
#[derive(Clone, Debug)]
pub struct GjkEpaScratch {
    capacity_iterations: usize,
    verts: Vec<EpaVertex>,
    nverts: usize,
    faces: Vec<EpaFace>,
    nfaces: usize,
    map: Vec<u32>,
    nmap: usize,
    center: [f64; 3],
    horizon_faces: Vec<u32>,
    horizon_edges: Vec<u8>,
    nhorizon: usize,
    dfs_stack: Vec<(u32, u8, u8)>,
    // MultiCCD reusable clipping buffers (shared so warm patch clipping is zero-alloc).
    pub(crate) poly_a: Vec<[f64; 3]>,
    pub(crate) poly_b: Vec<[f64; 3]>,
    pub(crate) plane_n: Vec<[f64; 3]>,
    pub(crate) plane_d: Vec<f64>,
    polygon_capacity: usize,
}

impl Default for GjkEpaScratch {
    /// Allocate scratch sized for [`DEFAULT_CCD_ITERATIONS`] and
    /// [`DEFAULT_POLYGON_CAPACITY`], matching [`CcdConfig::default`].
    fn default() -> Self {
        Self::new(DEFAULT_CCD_ITERATIONS)
    }
}

impl GjkEpaScratch {
    /// Allocate scratch sized for up to `max_iterations` EPA steps (clamped to
    /// `1..=MAX_EPA_ITERATIONS`) and [`DEFAULT_POLYGON_CAPACITY`] polygon vertices.
    ///
    /// Prefer [`Self::for_config`] or [`Self::default`] (`DEFAULT_CCD_ITERATIONS = 128`)
    /// so EPA queries never fail with [`GjkEpaError::ScratchTooSmall`] against a default
    /// [`CcdConfig`].
    #[must_use]
    pub fn new(max_iterations: usize) -> Self {
        Self::with_polygon_capacity(max_iterations, DEFAULT_POLYGON_CAPACITY)
    }

    /// Allocate scratch matched directly to `config.max_iterations`.
    #[must_use]
    pub fn for_config(config: &CcdConfig) -> Self {
        Self::new(config.max_iterations)
    }

    /// Allocate scratch matched to `config.max_iterations` and `max_polygon_verts`.
    #[must_use]
    pub fn for_config_with_polygon(config: &CcdConfig, max_polygon_verts: usize) -> Self {
        Self::with_polygon_capacity(config.max_iterations, max_polygon_verts)
    }

    /// Grow backing buffers once if current capacity is below `max_iterations`
    /// (clamped to `1..=MAX_EPA_ITERATIONS`). No-op (zero allocation) once large enough.
    pub fn ensure_capacity(&mut self, max_iterations: usize) {
        let needed = max_iterations.clamp(1, MAX_EPA_ITERATIONS);
        if self.capacity_iterations < needed {
            *self = Self::with_polygon_capacity(needed, self.polygon_capacity);
        }
    }

    /// Allocate scratch with explicit EPA iteration and MultiCCD polygon capacities.
    #[must_use]
    pub fn with_polygon_capacity(max_iterations: usize, max_polygon_verts: usize) -> Self {
        let cap = max_iterations.clamp(1, MAX_EPA_ITERATIONS);
        let max_verts = 5 + cap;
        let max_faces = 6 * cap;
        let max_horizon = 64 + cap;
        let poly_cap = max_polygon_verts.max(16);
        Self {
            capacity_iterations: cap,
            verts: vec![EpaVertex::default(); max_verts],
            nverts: 0,
            faces: vec![EpaFace::default(); max_faces],
            nfaces: 0,
            map: vec![0u32; max_faces],
            nmap: 0,
            center: [0.0; 3],
            horizon_faces: vec![0u32; max_horizon],
            horizon_edges: vec![0u8; max_horizon],
            nhorizon: 0,
            dfs_stack: vec![(0u32, 0u8, 0u8); max_faces],
            poly_a: vec![[0.0; 3]; 2 * poly_cap + 8],
            poly_b: vec![[0.0; 3]; 2 * poly_cap + 8],
            plane_n: vec![[0.0; 3]; poly_cap + 4],
            plane_d: vec![0.0; poly_cap + 4],
            polygon_capacity: poly_cap,
        }
    }

    /// Maximum EPA iterations supported without reallocation.
    #[must_use]
    pub const fn capacity_iterations(&self) -> usize {
        self.capacity_iterations
    }

    /// Maximum incident/reference polygon vertex count for MultiCCD clipping.
    #[must_use]
    pub const fn polygon_capacity(&self) -> usize {
        self.polygon_capacity
    }

    /// Snapshot `(buffer_address, capacity)` of every backing `Vec` so callers
    /// and tests can confirm zero reallocations across warm queries without
    /// requiring `unsafe` global allocator hooks.
    #[must_use]
    pub fn allocation_fingerprint(&self) -> [(usize, usize); 11] {
        [
            (self.verts.as_ptr() as usize, self.verts.capacity()),
            (self.faces.as_ptr() as usize, self.faces.capacity()),
            (self.map.as_ptr() as usize, self.map.capacity()),
            (
                self.horizon_faces.as_ptr() as usize,
                self.horizon_faces.capacity(),
            ),
            (
                self.horizon_edges.as_ptr() as usize,
                self.horizon_edges.capacity(),
            ),
            (self.dfs_stack.as_ptr() as usize, self.dfs_stack.capacity()),
            (self.poly_a.as_ptr() as usize, self.poly_a.capacity()),
            (self.poly_b.as_ptr() as usize, self.poly_b.capacity()),
            (self.plane_n.as_ptr() as usize, self.plane_n.capacity()),
            (self.plane_d.as_ptr() as usize, self.plane_d.capacity()),
            (self.capacity_iterations, self.polygon_capacity),
        ]
    }

    fn reset_polytope(&mut self) {
        self.nverts = 0;
        self.nfaces = 0;
        self.nmap = 0;
        self.nhorizon = 0;
        self.center = [0.0; 3];
    }

    #[inline]
    fn insert_simplex_vertex(&mut self, simplex: &SimplexWitness, slot: usize) -> usize {
        let idx = self.nverts;
        self.nverts += 1;
        let v1 = simplex.vert1[slot];
        let v2 = simplex.vert2[slot];
        self.verts[idx] = EpaVertex {
            vert: sub(v1, v2),
            vert1: v1,
            vert2: v2,
            index1: simplex.index1[slot],
            index2: simplex.index2[slot],
        };
        idx
    }

    #[inline]
    fn epa_support(
        &mut self,
        obj1: &PosedConvex<'_>,
        obj2: &PosedConvex<'_>,
        dir: [f64; 3],
        dnorm: f64,
        warm1: &mut Option<u32>,
        warm2: &mut Option<u32>,
    ) -> usize {
        let unit_dir = if dnorm > MIN_VAL {
            scale(dir, 1.0 / dnorm)
        } else {
            [1.0, 0.0, 0.0]
        };
        let (v1, i1) = obj1.support_world(unit_dir, false, Some(warm1));
        let (v2, i2) = obj2.support_world(neg(unit_dir), false, Some(warm2));
        let idx = self.nverts;
        self.nverts += 1;
        self.verts[idx] = EpaVertex {
            vert: sub(v1, v2),
            vert1: v1,
            vert2: v2,
            index1: i1,
            index2: i2,
        };
        idx
    }

    #[inline]
    fn attach_face(
        &mut self,
        v1: usize,
        v2: usize,
        v3: usize,
        adj0: usize,
        adj1: usize,
        adj2: usize,
    ) -> f64 {
        let fi = self.nfaces;
        self.nfaces += 1;
        let p1 = self.verts[v1].vert;
        let p2 = self.verts[v2].vert;
        let p3 = self.verts[v3].vert;
        let packed = pack_face_verts(v1 as u16, v2 as u16, v3 as u16);
        let Some(mut proj) = project_origin_plane(p3, p2, p1) else {
            self.faces[fi] = EpaFace {
                verts: packed,
                adj: [adj0 as u32, adj1 as u32, adj2 as u32],
                v: [0.0; 3],
                dist2: 0.0,
                map_index: -1,
            };
            return 0.0;
        };
        let dist2 = dot(proj, proj);
        let outward = sub(p1, self.center);
        let signed_dist2 = if dot(proj, outward) < 0.0 {
            proj = neg(proj);
            -dist2
        } else {
            dist2
        };
        self.faces[fi] = EpaFace {
            verts: packed,
            adj: [adj0 as u32, adj1 as u32, adj2 as u32],
            v: proj,
            dist2: signed_dist2,
            map_index: -1,
        };
        dist2
    }

    #[inline]
    fn delete_face(&mut self, face_idx: usize) {
        let mi = self.faces[face_idx].map_index;
        if mi >= 0 {
            self.nmap -= 1;
            let last_face = self.map[self.nmap];
            self.map[mi as usize] = last_face;
            self.faces[last_face as usize].map_index = mi;
        }
        self.faces[face_idx].map_index = -2;
    }

    #[inline]
    fn push_map(&mut self, face_idx: usize) {
        let slot = self.nmap;
        self.nmap += 1;
        self.map[slot] = face_idx as u32;
        self.faces[face_idx].map_index = slot as i32;
    }

    #[inline]
    fn add_horizon_edge(&mut self, face_idx: u32, edge: u8) -> bool {
        let slot = self.nhorizon;
        self.nhorizon += 1;
        if slot < self.horizon_faces.len() {
            self.horizon_faces[slot] = face_idx;
            self.horizon_edges[slot] = edge;
            true
        } else {
            false
        }
    }

    /// Iterative CCW horizon walk matching MuJoCo's recursive `horizon`/`horizonRec`
    /// visit order with scale-aware visibility tolerance `max(tol * sqrt(dist2), MIN_VAL)`.
    fn build_horizon(&mut self, start_face: usize, w: [f64; 3], vis_scale_tol: f64) -> bool {
        self.nhorizon = 0;
        self.delete_face(start_face);
        let start_verts = unpack_face_verts(self.faces[start_face].verts);
        let start_adj = self.faces[start_face].adj;
        let mut ok = true;

        for edge_i in 0..3 {
            let adj_idx = start_adj[edge_i] as usize;
            if self.faces[adj_idx].map_index <= -2 {
                continue;
            }
            let shared_v = start_verts[(edge_i + 1) % 3];
            let adj_edge = get_face_edge(&self.faces[adj_idx], shared_v);
            if !is_face_visible(&self.faces[adj_idx], w, vis_scale_tol) {
                if !self.add_horizon_edge(adj_idx as u32, adj_edge) {
                    ok = false;
                }
                continue;
            }
            self.delete_face(adj_idx);
            let mut sp = 0usize;
            self.dfs_stack[sp] = (adj_idx as u32, adj_edge, 1u8);
            sp += 1;
            while sp > 0 {
                let (cur_u32, entry_e, step) = self.dfs_stack[sp - 1];
                if step >= 3 {
                    sp -= 1;
                    continue;
                }
                self.dfs_stack[sp - 1].2 = step + 1;
                let cur = cur_u32 as usize;
                let e = ((entry_e + step) % 3) as usize;
                let next_idx = self.faces[cur].adj[e] as usize;
                if self.faces[next_idx].map_index <= -2 {
                    continue;
                }
                let cur_verts = unpack_face_verts(self.faces[cur].verts);
                let next_shared = cur_verts[(e + 1) % 3];
                let next_edge = get_face_edge(&self.faces[next_idx], next_shared);
                if is_face_visible(&self.faces[next_idx], w, vis_scale_tol) {
                    self.delete_face(next_idx);
                    if sp < self.dfs_stack.len() {
                        self.dfs_stack[sp] = (next_idx as u32, next_edge, 1u8);
                        sp += 1;
                    } else {
                        ok = false;
                    }
                } else if !self.add_horizon_edge(next_idx as u32, next_edge) {
                    ok = false;
                }
            }
        }
        ok
    }
}

#[inline]
fn is_face_visible(face: &EpaFace, w: [f64; 3], vis_scale_tol: f64) -> bool {
    let diff = dot(face.v, w) - face.dist2;
    if diff <= MIN_VAL {
        return false;
    }
    let abs_dist2 = face.dist2.abs();
    let tol = if abs_dist2 > 1.0 {
        (vis_scale_tol * abs_dist2.sqrt()).max(MIN_VAL)
    } else {
        vis_scale_tol.max(MIN_VAL)
    };
    diff > tol
}

#[inline]
fn get_face_edge(face: &EpaFace, vertex: usize) -> u8 {
    let verts = unpack_face_verts(face.verts);
    if verts[0] == vertex {
        0
    } else if verts[1] == vertex {
        1
    } else {
        2
    }
}

/// Run warm-started shrunk-core GJK distance query (no EPA, zero allocation).
///
/// # Errors
/// Refuses invalid shapes, poses, config, or unbounded planes.
pub fn gjk_distance(
    obj1: &PosedConvex<'_>,
    obj2: &PosedConvex<'_>,
    config: &CcdConfig,
    mut warm_start: Option<&mut CcdWarmStart>,
) -> Result<CcdResult, GjkEpaError> {
    obj1.validate()?;
    obj2.validate()?;
    config.validate()?;
    if matches!(obj1.geom, ConvexGeom::Plane) || matches!(obj2.geom, ConvexGeom::Plane) {
        return Err(GjkEpaError::UnboundedPlane);
    }

    let r1 = obj1.geom.core_radius();
    let r2 = obj2.geom.core_radius();
    let shrink_m1 = 0.5 * obj1.margin;
    let shrink_m2 = 0.5 * obj2.margin;
    let use_shrink = r1 > 0.0 || r2 > 0.0 || shrink_m1 > 0.0 || shrink_m2 > 0.0;
    let mut w1 = warm_start.as_deref().and_then(|w| w.vert_index1);
    let mut w2 = warm_start.as_deref().and_then(|w| w.vert_index2);
    let (init_x1, init_x2) = initial_guess(obj1, obj2, warm_start.as_deref());

    let core_cutoff = if config.dist_cutoff.is_finite() {
        config.dist_cutoff + r1 + r2 + shrink_m1 + shrink_m2
    } else {
        f64::INFINITY
    };
    let out = run_gjk_core(
        obj1,
        obj2,
        init_x1,
        init_x2,
        use_shrink,
        core_cutoff,
        config.tolerance,
        config.max_iterations,
        &mut w1,
        &mut w2,
    );
    let effective_cutoff = if config.dist_cutoff.is_finite() {
        config.dist_cutoff + shrink_m1 + shrink_m2
    } else {
        f64::INFINITY
    };
    let result = if use_shrink && (out.dist > config.tolerance || out.cutoff_exceeded) {
        inflate_shrunk_result(&out, r1, r2, effective_cutoff, true)
    } else if use_shrink {
        // Core overlaps: distance <= 0.
        let mut r = build_gjk_result(&out);
        r.distance = 0.0;
        r.separated = false;
        r.lower_bound = -(r1 + r2);
        r.upper_bound = 0.0;
        r.dual_gap = r1 + r2;
        r.converged = false;
        r
    } else {
        build_gjk_result(&out)
    };

    if let Some(ws) = warm_start.as_deref_mut() {
        ws.x1 = result.x1;
        ws.x2 = result.x2;
        ws.vert_index1 = w1;
        ws.vert_index2 = w2;
        ws.valid = !result.cutoff_exceeded;
    }
    Ok(result)
}

/// Run full shrunk-core Montanari GJK + zero-allocation caller-scratch EPA.
///
/// Separated and shallow contacts whose shrunk cores stay separated by more
/// than `config.tolerance` skip EPA completely (`epa_iterations == 0`,
/// `used_shrunk_core == true`) and inflate exact witness points.
///
/// # Errors
/// Refuses invalid shapes, poses, config, undersized scratch, or unbounded planes.
pub fn ccd_query(
    obj1: &PosedConvex<'_>,
    obj2: &PosedConvex<'_>,
    config: &CcdConfig,
    scratch: &mut GjkEpaScratch,
    mut warm_start: Option<&mut CcdWarmStart>,
) -> Result<CcdResult, GjkEpaError> {
    obj1.validate()?;
    obj2.validate()?;
    config.validate()?;
    if config.run_epa && scratch.capacity_iterations < config.max_iterations {
        return Err(GjkEpaError::ScratchTooSmall {
            needed_iterations: config.max_iterations,
            capacity_iterations: scratch.capacity_iterations,
        });
    }
    if matches!(obj1.geom, ConvexGeom::Plane) || matches!(obj2.geom, ConvexGeom::Plane) {
        return Err(GjkEpaError::UnboundedPlane);
    }

    let r1 = obj1.geom.core_radius();
    let r2 = obj2.geom.core_radius();
    let shrink_m1 = 0.5 * obj1.margin;
    let shrink_m2 = 0.5 * obj2.margin;
    let use_shrink = r1 > 0.0 || r2 > 0.0 || shrink_m1 > 0.0 || shrink_m2 > 0.0;
    let mut w1 = warm_start.as_deref().and_then(|w| w.vert_index1);
    let mut w2 = warm_start.as_deref().and_then(|w| w.vert_index2);
    let (init_x1, init_x2) = initial_guess(obj1, obj2, warm_start.as_deref());

    if use_shrink {
        let core_cutoff = if config.dist_cutoff.is_finite() {
            config.dist_cutoff + r1 + r2 + shrink_m1 + shrink_m2
        } else {
            f64::INFINITY
        };
        let core_out = run_gjk_core(
            obj1,
            obj2,
            init_x1,
            init_x2,
            true,
            core_cutoff,
            config.tolerance,
            config.max_iterations,
            &mut w1,
            &mut w2,
        );
        if core_out.cutoff_exceeded || core_out.dist > config.tolerance {
            let effective_cutoff = if config.dist_cutoff.is_finite() {
                config.dist_cutoff + shrink_m1 + shrink_m2
            } else {
                f64::INFINITY
            };
            let res = inflate_shrunk_result(&core_out, r1, r2, effective_cutoff, true);
            if let Some(ws) = warm_start.as_deref_mut() {
                ws.x1 = core_out.x1;
                ws.x2 = core_out.x2;
                ws.vert_index1 = w1;
                ws.vert_index2 = w2;
                ws.valid = !res.cutoff_exceeded;
            }
            return Ok(res);
        }
        // Core overlapped (deep penetration): fall through to full unshrunk GJK + EPA.
    }

    let (full_x1, full_x2) = if use_shrink {
        (obj1.center_world(), obj2.center_world())
    } else {
        (init_x1, init_x2)
    };
    let gjk_out = run_gjk_core(
        obj1,
        obj2,
        full_x1,
        full_x2,
        false,
        config.dist_cutoff,
        config.tolerance,
        config.max_iterations,
        &mut w1,
        &mut w2,
    );
    let mut result = build_gjk_result(&gjk_out);

    if config.run_epa
        && !gjk_out.cutoff_exceeded
        && !gjk_out.separated
        && gjk_out.dist <= config.tolerance
        && gjk_out.simplex.count > 1
    {
        let mut simplex = gjk_out.simplex;
        let epa_out = run_epa_internal(
            obj1,
            obj2,
            &mut simplex,
            config.tolerance,
            config.max_iterations,
            scratch,
            &mut w1,
            &mut w2,
        );
        result.epa_iterations = epa_out.iterations;
        result.epa_status = epa_out.status;
        if epa_out.has_face {
            result.separated = false;
            result.distance = -epa_out.depth;
            result.normal = epa_out.normal;
            result.x1 = epa_out.x1;
            result.x2 = epa_out.x2;
            result.lower_bound = -epa_out.depth_upper;
            result.upper_bound = -epa_out.depth_lower;
            result.dual_gap = (epa_out.depth_upper - epa_out.depth_lower).max(0.0);
            result.converged = epa_out.converged;
            result.authority = NumericalKind::Estimate;
            result.simplex = epa_out.face_simplex;
        } else if epa_out.status == EpaStatus::NoContact && gjk_out.dist > 0.0 {
            result.separated = true;
            result.distance = gjk_out.dist;
        }
    }

    if let Some(ws) = warm_start.as_deref_mut() {
        ws.x1 = result.x1;
        ws.x2 = result.x2;
        ws.vert_index1 = w1;
        ws.vert_index2 = w2;
        ws.valid = !result.cutoff_exceeded;
    }
    Ok(result)
}

/// Run EPA directly starting from a caller-provided initial simplex (`2..=4`
/// vertices) for deterministic degeneracy testing.
///
/// # Errors
/// Refuses invalid shapes, poses, config, undersized scratch, unbounded plane,
/// or a simplex count outside `2..=4`.
pub fn epa_from_simplex(
    obj1: &PosedConvex<'_>,
    obj2: &PosedConvex<'_>,
    initial_simplex: &SimplexWitness,
    config: &CcdConfig,
    scratch: &mut GjkEpaScratch,
) -> Result<CcdResult, GjkEpaError> {
    obj1.validate()?;
    obj2.validate()?;
    config.validate()?;
    if matches!(obj1.geom, ConvexGeom::Plane) || matches!(obj2.geom, ConvexGeom::Plane) {
        return Err(GjkEpaError::UnboundedPlane);
    }
    if scratch.capacity_iterations < config.max_iterations {
        return Err(GjkEpaError::ScratchTooSmall {
            needed_iterations: config.max_iterations,
            capacity_iterations: scratch.capacity_iterations,
        });
    }
    if !(2..=4).contains(&initial_simplex.count) {
        return Err(GjkEpaError::InvalidConfig {
            reason: "initial_simplex.count must be in 2..=4",
        });
    }
    let mut simplex = *initial_simplex;
    let mut w1 = None;
    let mut w2 = None;
    let epa_out = run_epa_internal(
        obj1,
        obj2,
        &mut simplex,
        config.tolerance,
        config.max_iterations,
        scratch,
        &mut w1,
        &mut w2,
    );
    Ok(CcdResult {
        separated: !epa_out.has_face && epa_out.status == EpaStatus::NoContact,
        cutoff_exceeded: false,
        distance: if epa_out.has_face {
            -epa_out.depth
        } else {
            0.0
        },
        normal: epa_out.normal,
        x1: epa_out.x1,
        x2: epa_out.x2,
        lower_bound: if epa_out.has_face {
            -epa_out.depth_upper
        } else {
            0.0
        },
        upper_bound: if epa_out.has_face {
            -epa_out.depth_lower
        } else {
            0.0
        },
        dual_gap: if epa_out.has_face {
            (epa_out.depth_upper - epa_out.depth_lower).max(0.0)
        } else {
            0.0
        },
        converged: epa_out.converged,
        authority: NumericalKind::Estimate,
        gjk_iterations: 0,
        epa_iterations: epa_out.iterations,
        used_shrunk_core: false,
        epa_status: epa_out.status,
        simplex: epa_out.face_simplex,
    })
}

fn initial_guess(
    obj1: &PosedConvex<'_>,
    obj2: &PosedConvex<'_>,
    warm: Option<&CcdWarmStart>,
) -> ([f64; 3], [f64; 3]) {
    if let Some(ws) = warm
        && ws.valid
        && ws.x1.iter().all(|c| c.is_finite())
        && ws.x2.iter().all(|c| c.is_finite())
    {
        return (ws.x1, ws.x2);
    }
    (obj1.center_world(), obj2.center_world())
}

struct GjkRaw {
    separated: bool,
    cutoff_exceeded: bool,
    dist: f64,
    lower: f64,
    converged: bool,
    x1: [f64; 3],
    x2: [f64; 3],
    fallback_normal: [f64; 3],
    iterations: usize,
    simplex: SimplexWitness,
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn run_gjk_core(
    obj1: &PosedConvex<'_>,
    obj2: &PosedConvex<'_>,
    init_x1: [f64; 3],
    init_x2: [f64; 3],
    shrunk: bool,
    dist_cutoff: f64,
    tolerance: f64,
    max_iterations: usize,
    warm1: &mut Option<u32>,
    warm2: &mut Option<u32>,
) -> GjkRaw {
    let get_dist = dist_cutoff > 0.0;
    let discrete = obj1.geom.is_discrete(shrunk)
        && obj2.geom.is_discrete(shrunk)
        && (shrunk || (obj1.margin == 0.0 && obj2.margin == 0.0));
    // MuJoCo 4.1.1: epsilon = 0.0 for discrete polytope pairs (exact finite termination).
    let epsilon = if discrete {
        0.0
    } else {
        0.5 * tolerance * tolerance
    };
    let min_norm = if discrete || get_dist {
        MIN_VAL
    } else {
        tolerance
    };

    let mut x_k = sub(init_x1, init_x2);
    let mut x_norm = dot(x_k, x_k).sqrt();
    if x_norm < MIN_VAL {
        x_k = [1.0, 0.0, 0.0];
        x_norm = 1.0;
    }
    let mut fallback_normal = scale(x_k, -1.0 / x_norm);

    let mut simp = [[0.0; 3]; 4];
    let mut s1 = [[0.0; 3]; 4];
    let mut s2 = [[0.0; 3]; 4];
    let mut i1 = [-1i32; 4];
    let mut i2 = [-1i32; 4];
    let mut lambda = [0.0; 4];
    let mut n = 0usize;
    let mut separated = false;
    let mut converged = false;
    let mut best_lower = 0.0_f64;
    let mut k = 0usize;

    while k < max_iterations {
        let dir1 = scale(x_k, -1.0 / x_norm);
        let dir2 = scale(x_k, 1.0 / x_norm);
        let (p1, id1) = obj1.support_world(dir1, shrunk, Some(warm1));
        let (p2, id2) = obj2.support_world(dir2, shrunk, Some(warm2));
        let s_k = sub(p1, p2);

        let lower_dot = dot(x_k, s_k);
        if lower_dot > 0.0 {
            separated = true;
            let lb = lower_dot / x_norm;
            if lb > best_lower {
                best_lower = lb;
            }
            if !get_dist || (dist_cutoff.is_finite() && lower_dot >= dist_cutoff * x_norm) {
                return GjkRaw {
                    separated: true,
                    cutoff_exceeded: true,
                    dist: f64::INFINITY,
                    lower: best_lower,
                    converged: true,
                    x1: init_x1,
                    x2: init_x2,
                    fallback_normal: dir1,
                    iterations: k + 1,
                    simplex: SimplexWitness::default(),
                };
            }
        }

        if n == 0 {
            simp[0] = s_k;
            s1[0] = p1;
            s2[0] = p2;
            i1[0] = id1;
            i2[0] = id2;
            lambda[0] = 1.0;
            n = 1;
            x_k = s_k;
            x_norm = dot(s_k, s_k).sqrt();
            if x_norm < MIN_VAL {
                converged = true;
                k += 1;
                break;
            }
            fallback_normal = scale(x_k, -1.0 / x_norm);
            k += 1;
            continue;
        }

        // Exact discrete duplicate-vertex termination check.
        if discrete && id1 >= 0 && id2 >= 0 {
            let mut dup = false;
            for j in 0..n {
                if i1[j] == id1 && i2[j] == id2 {
                    dup = true;
                    break;
                }
            }
            if dup {
                converged = true;
                best_lower = x_norm;
                k += 1;
                break;
            }
        }

        // Frank-Wolfe duality gap: <x_k, x_k - s_k>.
        let diff = sub(x_k, s_k);
        let gap = dot(x_k, diff);
        let x_norm2 = x_norm * x_norm;
        if gap <= epsilon || (!discrete && gap <= 4.0 * f64::EPSILON * x_norm2) {
            converged = true;
            k += 1;
            break;
        }

        simp[n] = s_k;
        s1[n] = p1;
        s2[n] = p2;
        i1[n] = id1;
        i2[n] = id2;
        let m = n + 1;

        let mut next_lambda = [0.0; 4];
        let mut p_out = [0.0; 3];
        let p_dim = subdistance(&mut next_lambda, &mut p_out, m, &simp);

        let mut next_n = 0usize;
        for i in 0..m {
            if next_lambda[i] == 0.0 {
                continue;
            }
            if next_n != i {
                simp[next_n] = simp[i];
                s1[next_n] = s1[i];
                s2[next_n] = s2[i];
                i1[next_n] = i1[i];
                i2[next_n] = i2[i];
            }
            lambda[next_n] = next_lambda[i];
            next_n += 1;
        }
        if next_n == 0 {
            n = 1;
            lambda[0] = 1.0;
            k += 1;
            break;
        }
        n = next_n;

        if n == 4 {
            x_norm = 0.0;
            separated = false;
            converged = true;
            k += 1;
            break;
        }

        let mut x_next = lincomb(&lambda, n, &simp);
        let mut x_next_norm = dot(x_next, x_next).sqrt();
        if p_dim > 0 {
            let p_norm = dot(p_out, p_out).sqrt();
            if p_norm < x_next_norm {
                x_next = p_out;
                x_next_norm = p_norm;
            }
        }
        if x_next_norm < min_norm {
            x_k = x_next;
            x_norm = x_next_norm;
            separated = false;
            converged = true;
            k += 1;
            break;
        }
        if discrete && x_next_norm >= x_norm {
            converged = true;
            k += 1;
            break;
        }
        x_k = x_next;
        x_norm = x_next_norm;
        fallback_normal = scale(x_k, -1.0 / x_norm);
        k += 1;
    }

    let x1 = lincomb(&lambda, n, &s1);
    let x2 = lincomb(&lambda, n, &s2);
    let final_dist = if n == 4 || x_norm < min_norm {
        0.0
    } else {
        let d_vec = sub(x1, x2);
        dot(d_vec, d_vec).sqrt()
    };
    if final_dist > 0.0 {
        best_lower = best_lower.min(final_dist);
    } else {
        best_lower = 0.0;
    }
    let witness_count = n.min(4);
    GjkRaw {
        separated: separated && final_dist > 0.0,
        cutoff_exceeded: false,
        dist: final_dist,
        lower: if discrete && converged {
            final_dist
        } else {
            best_lower
        },
        converged,
        x1,
        x2,
        fallback_normal,
        iterations: k,
        simplex: SimplexWitness {
            count: witness_count,
            vert1: s1,
            vert2: s2,
            index1: i1,
            index2: i2,
        },
    }
}

fn build_gjk_result(raw: &GjkRaw) -> CcdResult {
    let diff = sub(raw.x2, raw.x1);
    let len = dot(diff, diff).sqrt();
    let normal = if len > MIN_VAL {
        scale(diff, 1.0 / len)
    } else {
        raw.fallback_normal
    };
    let upper = raw.dist;
    let lower = raw.lower;
    CcdResult {
        separated: raw.separated,
        cutoff_exceeded: raw.cutoff_exceeded,
        distance: raw.dist,
        normal,
        x1: raw.x1,
        x2: raw.x2,
        lower_bound: lower,
        upper_bound: upper,
        dual_gap: if upper.is_finite() && lower.is_finite() {
            (upper - lower).max(0.0)
        } else {
            0.0
        },
        converged: raw.converged,
        authority: NumericalKind::Estimate,
        gjk_iterations: raw.iterations,
        epa_iterations: 0,
        used_shrunk_core: false,
        epa_status: EpaStatus::NoContact,
        simplex: raw.simplex,
    }
}

fn inflate_shrunk_result(
    core: &GjkRaw,
    r1: f64,
    r2: f64,
    dist_cutoff: f64,
    used_shrunk_core: bool,
) -> CcdResult {
    let r_sum = r1 + r2;
    if core.cutoff_exceeded {
        return CcdResult {
            separated: true,
            cutoff_exceeded: true,
            distance: f64::INFINITY,
            normal: core.fallback_normal,
            x1: core.x1,
            x2: core.x2,
            lower_bound: core.lower - r_sum,
            upper_bound: f64::INFINITY,
            dual_gap: 0.0,
            converged: true,
            authority: NumericalKind::Estimate,
            gjk_iterations: core.iterations,
            epa_iterations: 0,
            used_shrunk_core,
            epa_status: EpaStatus::NoContact,
            simplex: SimplexWitness::default(),
        };
    }
    let diff = sub(core.x2, core.x1);
    let len = dot(diff, diff).sqrt();
    let normal = if len > MIN_VAL {
        scale(diff, 1.0 / len)
    } else {
        core.fallback_normal
    };
    let x1 = add_scaled(core.x1, normal, r1);
    let x2 = add_scaled(core.x2, normal, -r2);
    let dist = core.dist - r_sum;
    let cutoff_exceeded = dist_cutoff.is_finite() && dist > dist_cutoff;
    let lower = core.lower - r_sum;
    let upper = dist;
    CcdResult {
        separated: dist > 0.0,
        cutoff_exceeded,
        distance: if cutoff_exceeded { f64::INFINITY } else { dist },
        normal,
        x1,
        x2,
        lower_bound: lower,
        upper_bound: if cutoff_exceeded {
            f64::INFINITY
        } else {
            upper
        },
        dual_gap: if cutoff_exceeded {
            0.0
        } else {
            (upper - lower).max(0.0)
        },
        converged: core.converged,
        authority: NumericalKind::Estimate,
        gjk_iterations: core.iterations,
        epa_iterations: 0,
        used_shrunk_core,
        epa_status: EpaStatus::NoContact,
        simplex: core.simplex,
    }
}

// ---------------------------------------------------------------------------
// Montanari et al. (ToG 2017) signed-volume simplex distance subalgorithms.
// ---------------------------------------------------------------------------

#[inline]
fn det3(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    dot(a, cross(b, c))
}

#[inline]
fn same_sign2(a: f64, b: f64) -> bool {
    (a > 0.0 && b > 0.0) || (a < 0.0 && b < 0.0)
}

#[inline]
fn lincomb(coef: &[f64], n: usize, verts: &[[f64; 3]]) -> [f64; 3] {
    let mut out = [0.0; 3];
    for i in 0..n {
        out[0] += coef[i] * verts[i][0];
        out[1] += coef[i] * verts[i][1];
        out[2] += coef[i] * verts[i][2];
    }
    out
}

fn project_origin_line(v1: [f64; 3], v2: [f64; 3]) -> Option<[f64; 3]> {
    // res = diff × ((vmin × diff) / ⟨diff, diff⟩), using the endpoint closer
    // to the origin to avoid catastrophic cancellation and overflow far from 0.
    let diff = sub(v2, v1);
    let dd = dot(diff, diff);
    if dd < MIN_VAL2 {
        return None;
    }
    let vmin = if dot(v1, v1) <= dot(v2, v2) { v1 } else { v2 };
    let temp = scale(cross(vmin, diff), 1.0 / dd);
    Some(cross(diff, temp))
}

fn project_origin_plane(v1: [f64; 3], v2: [f64; 3], v3: [f64; 3]) -> Option<[f64; 3]> {
    // Pick the triangle vertex closest to the origin to minimize cancellation in ⟨n, v⟩.
    let d1 = dot(v1, v1);
    let d2 = dot(v2, v2);
    let d3 = dot(v3, v3);
    let vmin = if d1 <= d2 && d1 <= d3 {
        v1
    } else if d2 <= d3 {
        v2
    } else {
        v3
    };

    let d21 = sub(v1, v2);
    let d23 = sub(v3, v2);
    let n = cross(d21, d23);
    let nv = dot(n, vmin);
    let nn = dot(n, n);
    if nn == 0.0 {
        return None;
    }
    if nv != 0.0 && nn > MIN_VAL {
        return Some(scale(n, nv / nn));
    }
    let d12 = sub(v2, v1);
    let d13 = sub(v3, v1);
    let n = cross(d12, d13);
    let nv = dot(n, vmin);
    let nn = dot(n, n);
    if nn == 0.0 {
        return None;
    }
    if nv != 0.0 && nn > MIN_VAL {
        return Some(scale(n, nv / nn));
    }
    let d31 = sub(v1, v3);
    let d32 = sub(v2, v3);
    let n = cross(d31, d32);
    let nv = dot(n, vmin);
    let nn = dot(n, n);
    if nn == 0.0 {
        return None;
    }
    Some(scale(n, nv / nn))
}

fn subdistance(
    lambda: &mut [f64; 4],
    p_out: &mut [f64; 3],
    n: usize,
    simplex: &[[f64; 3]; 4],
) -> usize {
    *lambda = [0.0; 4];
    match n {
        4 => s3d(
            lambda, p_out, simplex[0], simplex[1], simplex[2], simplex[3],
        ),
        3 => {
            let mut l2 = [0.0; 3];
            let dim = s2d(&mut l2, p_out, simplex[0], simplex[1], simplex[2]);
            lambda[0] = l2[0];
            lambda[1] = l2[1];
            lambda[2] = l2[2];
            dim
        }
        2 => {
            let mut l1 = [0.0; 2];
            let dim = s1d(&mut l1, p_out, simplex[0], simplex[1]);
            lambda[0] = l1[0];
            lambda[1] = l1[1];
            dim
        }
        _ => {
            lambda[0] = 1.0;
            0
        }
    }
}

fn s1d(lambda: &mut [f64; 2], p_out: &mut [f64; 3], s1: [f64; 3], s2: [f64; 3]) -> usize {
    let Some(p_o) = project_origin_line(s1, s2) else {
        *lambda = [0.0, 1.0];
        return 0;
    };
    // Select axis with largest shadow for optimal conditioning.
    let mut mu_max = s1[0] - s2[0];
    let mut index = 0usize;
    let mu1 = s1[1] - s2[1];
    if mu1.abs() >= mu_max.abs() {
        mu_max = mu1;
        index = 1;
    }
    let mu2 = s1[2] - s2[2];
    if mu2.abs() >= mu_max.abs() {
        mu_max = mu2;
        index = 2;
    }
    let c1 = p_o[index] - s2[index];
    let c2 = s1[index] - p_o[index];
    let comp1 = same_sign2(mu_max, c1);
    let comp2 = same_sign2(mu_max, c2);
    if comp1 && comp2 {
        lambda[0] = c1 / mu_max;
        lambda[1] = c2 / mu_max;
        *p_out = p_o;
        return 2;
    }
    if comp1 {
        *lambda = [1.0, 0.0];
    } else {
        *lambda = [0.0, 1.0];
    }
    0
}

fn s2d(
    lambda: &mut [f64; 3],
    p_out: &mut [f64; 3],
    s1: [f64; 3],
    s2: [f64; 3],
    s3: [f64; 3],
) -> usize {
    let mut comp1 = false;
    let mut comp2 = false;
    let mut comp3 = false;

    if let Some(p_o) = project_origin_plane(s1, s2, s3) {
        let d21 = sub(s2, s1);
        let d31 = sub(s3, s1);
        let m14 = d21[1] * d31[2] - d21[2] * d31[1];
        let m24 = d21[0] * d31[2] - d21[2] * d31[0];
        let m34 = d21[0] * d31[1] - d21[1] * d31[0];
        let (mu1, mu2, mu3) = (m14.abs(), m24.abs(), m34.abs());
        // Drop the axis corresponding to the largest projected area minor.
        let (m_max, ax, ay) = if mu1 >= mu2 && mu1 >= mu3 {
            (m14, 1usize, 2usize)
        } else if mu2 >= mu3 {
            (m24, 0usize, 2usize)
        } else {
            (m34, 0usize, 1usize)
        };
        let d1 = [s1[ax] - p_o[ax], s1[ay] - p_o[ay]];
        let d2 = [s2[ax] - p_o[ax], s2[ay] - p_o[ay]];
        let d3 = [s3[ax] - p_o[ax], s3[ay] - p_o[ay]];
        let c31 = d2[0] * d3[1] - d3[0] * d2[1];
        let c32 = d3[0] * d1[1] - d1[0] * d3[1];
        let c33 = d1[0] * d2[1] - d2[0] * d1[1];
        comp1 = same_sign2(m_max, c31);
        comp2 = same_sign2(m_max, c32);
        comp3 = same_sign2(m_max, c33);
        if comp1 && comp2 && comp3 {
            let m_det = c31 + c32 + c33;
            lambda[0] = c31 / m_det;
            lambda[1] = c32 / m_det;
            lambda[2] = c33 / m_det;
            *p_out = p_o;
            return 3;
        }
    }

    let mut dmin = MAX_LIMIT;
    let mut best_dim = 0usize;
    let mut best_p = [0.0; 3];
    let edges = [
        (comp1, s2, s3, 1usize, 2usize),
        (comp2, s1, s3, 0usize, 2usize),
        (comp3, s1, s2, 0usize, 1usize),
    ];
    for (skip, a, b, ia, ib) in edges {
        if skip {
            continue;
        }
        let mut l1 = [0.0; 2];
        let mut p1 = [0.0; 3];
        let dim = s1d(&mut l1, &mut p1, a, b);
        let x = add(scale(a, l1[0]), scale(b, l1[1]));
        let d = dot(x, x);
        if d < dmin {
            dmin = d;
            *lambda = [0.0; 3];
            lambda[ia] = l1[0];
            lambda[ib] = l1[1];
            best_dim = dim;
            if dim > 0 {
                best_p = p1;
            }
        }
    }
    if best_dim > 0 {
        *p_out = best_p;
    }
    best_dim
}

fn s3d(
    lambda: &mut [f64; 4],
    p_out: &mut [f64; 3],
    s1: [f64; 3],
    s2: [f64; 3],
    s3: [f64; 3],
    s4: [f64; 3],
) -> usize {
    let c41 = -det3(s2, s3, s4);
    let c42 = det3(s1, s3, s4);
    let c43 = -det3(s1, s2, s4);
    let c44 = det3(s1, s2, s3);
    let m_det = c41 + c42 + c43 + c44;
    let comp1 = same_sign2(m_det, c41);
    let comp2 = same_sign2(m_det, c42);
    let comp3 = same_sign2(m_det, c43);
    let comp4 = same_sign2(m_det, c44);
    if comp1 && comp2 && comp3 && comp4 {
        lambda[0] = c41 / m_det;
        lambda[1] = c42 / m_det;
        lambda[2] = c43 / m_det;
        lambda[3] = c44 / m_det;
        return 0;
    }

    let mut dmin = MAX_LIMIT;
    let mut best_dim = 0usize;
    let mut best_p = [0.0; 3];
    let tris = [
        (comp1, s2, s3, s4, [1usize, 2, 3]),
        (comp2, s1, s3, s4, [0usize, 2, 3]),
        (comp3, s1, s2, s4, [0usize, 1, 3]),
        (comp4, s1, s2, s3, [0usize, 1, 2]),
    ];
    for (skip, a, b, c, idx) in tris {
        if skip {
            continue;
        }
        let mut l2 = [0.0; 3];
        let mut p2 = [0.0; 3];
        let dim = s2d(&mut l2, &mut p2, a, b, c);
        let x = add(add(scale(a, l2[0]), scale(b, l2[1])), scale(c, l2[2]));
        let d = dot(x, x);
        if d < dmin {
            dmin = d;
            *lambda = [0.0; 4];
            lambda[idx[0]] = l2[0];
            lambda[idx[1]] = l2[1];
            lambda[idx[2]] = l2[2];
            best_dim = dim;
            if dim > 0 {
                best_p = p2;
            }
        }
    }
    if best_dim > 0 {
        *p_out = best_p;
    }
    best_dim
}

// ---------------------------------------------------------------------------
// EPA initial polytope degeneracy recovery (`polytope2`, `polytope3`, `polytope4`)
// and expansion loop.
// ---------------------------------------------------------------------------

struct EpaRaw {
    status: EpaStatus,
    has_face: bool,
    depth: f64,
    depth_lower: f64,
    depth_upper: f64,
    converged: bool,
    normal: [f64; 3],
    x1: [f64; 3],
    x2: [f64; 3],
    iterations: usize,
    face_simplex: SimplexWitness,
}

impl EpaRaw {
    fn failed(status: EpaStatus, iterations: usize) -> Self {
        Self {
            status,
            has_face: false,
            depth: 0.0,
            depth_lower: 0.0,
            depth_upper: 0.0,
            converged: false,
            normal: [1.0, 0.0, 0.0],
            x1: [0.0; 3],
            x2: [0.0; 3],
            iterations,
            face_simplex: SimplexWitness::default(),
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn run_epa_internal(
    obj1: &PosedConvex<'_>,
    obj2: &PosedConvex<'_>,
    simplex: &mut SimplexWitness,
    tolerance: f64,
    max_iterations: usize,
    pt: &mut GjkEpaScratch,
    warm1: &mut Option<u32>,
    warm2: &mut Option<u32>,
) -> EpaRaw {
    pt.reset_polytope();
    let init_status = match simplex.count {
        2 => polytope2(pt, simplex, obj1, obj2, tolerance, warm1, warm2),
        3 => polytope3(pt, simplex, obj1, obj2, tolerance, true, warm1, warm2),
        _ => polytope4(pt, simplex, obj1, obj2, tolerance, warm1, warm2),
    };
    if init_status != EpaStatus::Success {
        return EpaRaw::failed(init_status, 0);
    }

    let discrete = obj1.geom.is_discrete(false)
        && obj2.geom.is_discrete(false)
        && obj1.margin == 0.0
        && obj2.margin == 0.0;
    let epa_tol = if discrete { MIN_VAL } else { tolerance };
    let vis_scale_tol = MIN_VAL;
    let kmax = max_iterations
        .min(MAX_EPA_ITERATIONS)
        .min(pt.capacity_iterations);

    let mut upper = MAX_LIMIT;
    let mut upper2 = MAX_LIMIT;
    let mut best_upper = MAX_LIMIT;
    let mut best_face: Option<usize> = None;
    let mut final_face: Option<usize> = None;
    let mut best_lower = 0.0_f64;
    let mut converged = false;
    let sqrt_max = MAX_LIMIT.sqrt();
    let mut k = 0usize;

    while k < kmax {
        let mut lower2 = MAX_LIMIT;
        let mut cur_face: Option<usize> = None;
        for m_i in 0..pt.nmap {
            let fi = pt.map[m_i] as usize;
            let d2 = pt.faces[fi].dist2;
            if d2 < lower2 {
                lower2 = d2;
                cur_face = Some(fi);
            }
        }
        let Some(fi) = cur_face else {
            final_face = best_face;
            break;
        };
        if lower2 > upper2 {
            final_face = best_face;
            break;
        }
        final_face = Some(fi);
        if lower2 == 0.0 {
            break;
        }

        let vnorm = lower2.abs().sqrt();
        let lower = if lower2 >= 0.0 { vnorm } else { -vnorm };
        let face_v = pt.faces[fi].v;
        if pt.nverts >= pt.verts.len() {
            break;
        }
        let wi = pt.epa_support(obj1, obj2, face_v, vnorm, warm1, warm2);
        let w = pt.verts[wi];
        let upper_k = dot(face_v, w.vert) / vnorm;
        if upper_k < upper {
            upper = upper_k;
            if upper > 0.0 {
                let upper_max = upper + MIN_VAL * (1.0 + upper);
                upper2 = if upper_max < sqrt_max {
                    upper_max * upper_max
                } else {
                    MAX_LIMIT
                };
            }
        }
        if lower >= 0.0 && (best_face.is_none() || upper_k < best_upper) {
            best_upper = upper_k;
            best_face = Some(fi);
            best_lower = lower;
        }
        if upper <= 0.0 {
            return EpaRaw::failed(EpaStatus::NoContact, k + 1);
        }
        if lower >= 0.0 && upper_k - lower < epa_tol {
            converged = true;
            k += 1;
            break;
        }

        if discrete && w.index1 >= 0 && w.index2 >= 0 {
            let mut repeated = false;
            for i in 0..wi {
                if pt.verts[i].index1 == w.index1 && pt.verts[i].index2 == w.index2 {
                    repeated = true;
                    break;
                }
            }
            if repeated {
                converged = true;
                k += 1;
                break;
            }
        }

        if !pt.build_horizon(fi, w.vert, vis_scale_tol) {
            return EpaRaw::failed(EpaStatus::NoContact, k + 1);
        }
        let nedges = pt.nhorizon;
        if nedges < 3 {
            return EpaRaw::failed(EpaStatus::NoContact, k + 1);
        }
        let base_face = pt.nfaces;
        if nedges > pt.faces.len() - base_face {
            break;
        }

        // Allow small numerical slack on lower2 so rounding in project_origin_plane
        // does not drop valid candidate faces near the current lower bound.
        let lower_min = lower - MIN_VAL * (1.0 + vnorm);
        let lower2_min = if lower_min > 0.0 {
            lower_min * lower_min
        } else {
            0.0
        };

        let mut degenerate = false;
        for i in 0..nedges {
            let cur = base_face + i;
            let prev = if i == 0 {
                base_face + nedges - 1
            } else {
                cur - 1
            };
            let next = base_face + (i + 1) % nedges;
            let h_idx = pt.horizon_faces[i] as usize;
            let h_edge = pt.horizon_edges[i] as usize;
            let h_verts = unpack_face_verts(pt.faces[h_idx].verts);
            let v1 = h_verts[h_edge];
            let v2 = h_verts[(h_edge + 1) % 3];
            pt.faces[h_idx].adj[h_edge] = cur as u32;
            let dist2 = pt.attach_face(wi, v2, v1, prev, h_idx, next);
            if dist2 == 0.0 {
                degenerate = true;
                break;
            }
            let new_dist2 = pt.faces[cur].dist2;
            if new_dist2 <= upper2 && (lower2 < 0.0 || new_dist2 >= lower2_min) {
                pt.push_map(cur);
            }
        }
        pt.nhorizon = 0;
        k += 1;
        if degenerate || pt.nmap == 0 {
            final_face = best_face;
            break;
        }
    }

    let Some(fi) = final_face.filter(|&i| pt.faces[i].dist2 >= 0.0) else {
        return EpaRaw::failed(EpaStatus::NoContact, k);
    };
    let face = pt.faces[fi];
    let depth = face.dist2.sqrt();
    let normal = if depth > MIN_VAL {
        scale(face.v, 1.0 / depth)
    } else {
        [1.0, 0.0, 0.0]
    };
    let [i0, i1, i2] = unpack_face_verts(face.verts);
    let v0 = pt.verts[i0];
    let v1 = pt.verts[i1];
    let v2 = pt.verts[i2];
    let lam = tri_affine_coord(v0.vert, v1.vert, v2.vert, face.v);
    let x1 = add(
        add(scale(v0.vert1, lam[0]), scale(v1.vert1, lam[1])),
        scale(v2.vert1, lam[2]),
    );
    let x2 = add(
        add(scale(v0.vert2, lam[0]), scale(v1.vert2, lam[1])),
        scale(v2.vert2, lam[2]),
    );
    let mut face_simplex = SimplexWitness {
        count: 3,
        ..SimplexWitness::default()
    };
    face_simplex.vert1[0] = v0.vert1;
    face_simplex.vert1[1] = v1.vert1;
    face_simplex.vert1[2] = v2.vert1;
    face_simplex.vert2[0] = v0.vert2;
    face_simplex.vert2[1] = v1.vert2;
    face_simplex.vert2[2] = v2.vert2;
    face_simplex.index1[0] = v0.index1;
    face_simplex.index1[1] = v1.index1;
    face_simplex.index1[2] = v2.index1;
    face_simplex.index2[0] = v0.index2;
    face_simplex.index2[1] = v1.index2;
    face_simplex.index2[2] = v2.index2;

    let final_lower = best_lower.max(depth);
    let final_upper = if upper < MAX_LIMIT {
        upper.max(final_lower)
    } else {
        final_lower
    };
    EpaRaw {
        status: EpaStatus::Success,
        has_face: true,
        depth,
        depth_lower: final_lower,
        depth_upper: final_upper,
        converged,
        normal,
        x1,
        x2,
        iterations: k,
        face_simplex,
    }
}

fn replace_simplex2(pt: &mut GjkEpaScratch, simplex: &mut SimplexWitness, a: usize, b: usize) {
    let va = pt.verts[a];
    let vb = pt.verts[b];
    simplex.count = 2;
    simplex.vert1[0] = va.vert1;
    simplex.vert1[1] = vb.vert1;
    simplex.vert2[0] = va.vert2;
    simplex.vert2[1] = vb.vert2;
    simplex.index1[0] = va.index1;
    simplex.index1[1] = vb.index1;
    simplex.index2[0] = va.index2;
    simplex.index2[1] = vb.index2;
    pt.reset_polytope();
}

fn replace_simplex3(
    pt: &mut GjkEpaScratch,
    simplex: &mut SimplexWitness,
    a: usize,
    b: usize,
    c: usize,
) {
    let va = pt.verts[a];
    let vb = pt.verts[b];
    let vc = pt.verts[c];
    simplex.count = 3;
    simplex.vert1[0] = va.vert1;
    simplex.vert1[1] = vb.vert1;
    simplex.vert1[2] = vc.vert1;
    simplex.vert2[0] = va.vert2;
    simplex.vert2[1] = vb.vert2;
    simplex.vert2[2] = vc.vert2;
    simplex.index1[0] = va.index1;
    simplex.index1[1] = vb.index1;
    simplex.index1[2] = vc.index1;
    simplex.index2[0] = va.index2;
    simplex.index2[1] = vb.index2;
    simplex.index2[2] = vc.index2;
    pt.reset_polytope();
}

fn replace_best_simplex3(
    pt: &mut GjkEpaScratch,
    simplex: &mut SimplexWitness,
    v1i: usize,
    v2i: usize,
    vai: usize,
    vbi: usize,
) {
    let v1 = pt.verts[v1i].vert;
    let v2 = pt.verts[v2i].vert;
    let va = pt.verts[vai].vert;
    let vb = pt.verts[vbi].vert;
    let n1 = cross(sub(va, v1), sub(vb, v1));
    let n2 = cross(sub(vb, v2), sub(va, v2));
    let nn1 = dot(n1, n1);
    let nn2 = dot(n2, n2);
    if nn1 < MIN_VAL && nn2 >= MIN_VAL {
        replace_simplex3(pt, simplex, v2i, vbi, vai);
        return;
    }
    if nn2 < MIN_VAL && nn1 >= MIN_VAL {
        replace_simplex3(pt, simplex, v1i, vai, vbi);
        return;
    }
    let mut l1 = [0.0; 3];
    let mut l2 = [0.0; 3];
    let mut po = [0.0; 3];
    s2d(&mut l1, &mut po, v1, va, vb);
    let p1 = add(add(scale(v1, l1[0]), scale(va, l1[1])), scale(vb, l1[2]));
    s2d(&mut l2, &mut po, v2, vb, va);
    let p2 = add(add(scale(v2, l2[0]), scale(vb, l2[1])), scale(va, l2[2]));
    if dot(p2, p2) < dot(p1, p1) {
        replace_simplex3(pt, simplex, v2i, vbi, vai);
    } else {
        replace_simplex3(pt, simplex, v1i, vai, vbi);
    }
}

fn rotmat_120(axis: [f64; 3]) -> [[f64; 3]; 3] {
    let n = dot(axis, axis).sqrt();
    let (u1, u2, u3) = if n > MIN_VAL {
        (axis[0] / n, axis[1] / n, axis[2] / n)
    } else {
        (1.0, 0.0, 0.0)
    };
    let omc = 1.0 - COS_120;
    [
        [
            COS_120 + u1 * u1 * omc,
            u1 * u2 * omc - u3 * SIN_120,
            u1 * u3 * omc + u2 * SIN_120,
        ],
        [
            u2 * u1 * omc + u3 * SIN_120,
            COS_120 + u2 * u2 * omc,
            u2 * u3 * omc - u1 * SIN_120,
        ],
        [
            u1 * u3 * omc - u2 * SIN_120,
            u2 * u3 * omc + u1 * SIN_120,
            COS_120 + u3 * u3 * omc,
        ],
    ]
}

#[inline]
fn mat3_vec(r: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [dot(r[0], v), dot(r[1], v), dot(r[2], v)]
}

fn ray_triangle(
    v1: [f64; 3],
    v2: [f64; 3],
    v3: [f64; 3],
    v4: [f64; 3],
    v5: [f64; 3],
    tol: f64,
) -> (i32, [f64; 3]) {
    let d12 = sub(v2, v1);
    let d13 = sub(v3, v1);
    let d14 = sub(v4, v1);
    let d15 = sub(v5, v1);
    let det = [
        det3(d13, d14, d12),
        det3(d14, d15, d12),
        det3(d15, d13, d12),
    ];
    if det[0] >= tol && det[1] >= tol && det[2] >= tol {
        (1, det)
    } else if det[0] <= -tol && det[1] <= -tol && det[2] <= -tol {
        (-1, det)
    } else {
        (0, det)
    }
}

fn same_side(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3], p3: [f64; 3]) -> bool {
    let n = cross(sub(p1, p0), sub(p2, p0));
    let d1 = dot(n, sub(p3, p0));
    let d2 = dot(n, neg(p0));
    same_sign2(d1, d2)
}

fn test_tetra(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3], p3: [f64; 3]) -> bool {
    same_side(p0, p1, p2, p3)
        && same_side(p1, p2, p3, p0)
        && same_side(p2, p3, p0, p1)
        && same_side(p3, p0, p1, p2)
}

fn tri_affine_coord(v1: [f64; 3], v2: [f64; 3], v3: [f64; 3], p: [f64; 3]) -> [f64; 3] {
    let n = cross(sub(v2, v1), sub(v3, v1));
    let (nx, ny, nz) = (n[0].abs(), n[1].abs(), n[2].abs());
    let (ax, ay) = if nx >= ny && nx >= nz {
        (1usize, 2usize)
    } else if ny >= nz {
        (0usize, 2usize)
    } else {
        (0usize, 1usize)
    };
    let d1 = [v1[ax] - p[ax], v1[ay] - p[ay]];
    let d2 = [v2[ax] - p[ax], v2[ay] - p[ay]];
    let d3 = [v3[ax] - p[ax], v3[ay] - p[ay]];
    let c31 = d2[0] * d3[1] - d3[0] * d2[1];
    let c32 = d3[0] * d1[1] - d1[0] * d3[1];
    let c33 = d1[0] * d2[1] - d2[0] * d1[1];
    let m_det = c31 + c32 + c33;
    if m_det.abs() <= MIN_VAL2 {
        return [1.0 / 3.0; 3];
    }
    [c31 / m_det, c32 / m_det, c33 / m_det]
}

fn tri_point_intersect(v1: [f64; 3], v2: [f64; 3], v3: [f64; 3], p: [f64; 3]) -> bool {
    let lam = tri_affine_coord(v1, v2, v3, p);
    if lam[0] < 0.0 || lam[1] < 0.0 || lam[2] < 0.0 {
        return false;
    }
    let pr = add(add(scale(v1, lam[0]), scale(v2, lam[1])), scale(v3, lam[2]));
    let d = sub(pr, p);
    dot(d, d).sqrt() < MIN_VAL
}

fn origin_on_edge(v1: [f64; 3], v2: [f64; 3]) -> bool {
    let Some(po) = project_origin_line(v1, v2) else {
        return false;
    };
    if dot(po, po) >= MIN_VAL2 {
        return false;
    }
    let e = sub(v2, v1);
    let t = -dot(v1, e) / dot(e, e);
    (0.0..=1.0).contains(&t)
}

fn recover_hexa(idx: &mut [usize; 5], det: [f64; 3]) -> bool {
    let [i1, i2, i3, i4, i5] = *idx;
    if det[0] > 0.0 && det[1] < -MIN_VAL && det[2] < -MIN_VAL {
        *idx = [i3, i5, i4, i1, i2];
        return true;
    }
    if det[1] > 0.0 && det[2] < -MIN_VAL && det[0] < -MIN_VAL {
        *idx = [i1, i5, i4, i2, i3];
        return true;
    }
    if det[2] > 0.0 && det[0] < -MIN_VAL && det[1] < -MIN_VAL {
        *idx = [i2, i5, i4, i3, i1];
        return true;
    }
    if det[0] <= det[1] && det[0] <= det[2] {
        idx[0] = i1;
        idx[1] = i2;
    } else if det[1] <= det[0] && det[1] <= det[2] {
        idx[0] = i2;
        idx[1] = i3;
    } else {
        idx[0] = i3;
        idx[1] = i1;
    }
    false
}

/// Build an initial hexahedron from a 1-simplex (`2` vertices) using 120-degree
/// probes and `±1e-3` axial tilt tie-break recovery.
#[allow(clippy::too_many_lines)]
fn polytope2(
    pt: &mut GjkEpaScratch,
    simplex: &mut SimplexWitness,
    obj1: &PosedConvex<'_>,
    obj2: &PosedConvex<'_>,
    tolerance: f64,
    warm1: &mut Option<u32>,
    warm2: &mut Option<u32>,
) -> EpaStatus {
    let v1i = pt.insert_simplex_vertex(simplex, 0);
    let v2i = pt.insert_simplex_vertex(simplex, 1);
    let v1 = pt.verts[v1i].vert;
    let v2 = pt.verts[v2i].vert;
    let diff = sub(v2, v1);
    let diff2 = dot(diff, diff);
    if diff2 < MIN_VAL2 {
        return EpaStatus::P2OriginOnFace;
    }

    // Smallest magnitude axis maximizes cross product length.
    let mut min_abs = diff[0].abs();
    let mut min_axis = 0usize;
    for axis in 1..3 {
        if diff[axis].abs() < min_abs {
            min_abs = diff[axis].abs();
            min_axis = axis;
        }
    }
    let mut e = [0.0; 3];
    e[min_axis] = 1.0;
    let d1 = cross(e, diff);
    let r = rotmat_120(diff);
    let d2 = mat3_vec(r, d1);
    let d3 = mat3_vec(r, d2);

    let v3i = pt.epa_support(obj1, obj2, d1, dot(d1, d1).sqrt(), warm1, warm2);
    let v4i = pt.epa_support(obj1, obj2, d2, dot(d2, d2).sqrt(), warm1, warm2);
    let v5i = pt.epa_support(obj1, obj2, d3, dot(d3, d3).sqrt(), warm1, warm2);

    let tol = MIN_VAL * diff2 * diff2.sqrt();
    let (hit, det) = ray_triangle(
        v1,
        v2,
        pt.verts[v3i].vert,
        pt.verts[v4i].vert,
        pt.verts[v5i].vert,
        tol,
    );
    if hit == 0 && pt.nverts < pt.verts.len() {
        let (vai, vbi, vci) = if det[0] <= det[1] && det[0] <= det[2] {
            (v3i, v4i, v5i)
        } else if det[1] <= det[0] && det[1] <= det[2] {
            (v4i, v5i, v3i)
        } else {
            (v5i, v3i, v4i)
        };
        let va = pt.verts[vai].vert;
        let vb = pt.verts[vbi].vert;
        let vc = pt.verts[vci].vert;
        let edge = sub(vb, va);
        let d1c = sub(vc, v1);
        let mut d4 = cross(edge, diff);
        let sign = if dot(d1c, diff) >= 0.5 * diff2 {
            AXIAL_TILT_TIEBREAK
        } else {
            -AXIAL_TILT_TIEBREAK
        };
        d4 = add_scaled(d4, diff, sign * dot(edge, edge).sqrt());
        let v6i = pt.epa_support(obj1, obj2, d4, dot(d4, d4).sqrt(), warm1, warm2);
        pt.nverts -= 1;
        let v6 = pt.verts[v6i];
        if ray_triangle(v1, v2, v6.vert, vb, vc, tol).0 != 0 {
            pt.verts[vai] = v6;
        } else if ray_triangle(v1, v2, va, v6.vert, vc, tol).0 != 0 {
            pt.verts[vbi] = v6;
        } else if ray_triangle(v1, v2, va, vb, v6.vert, tol).0 != 0 {
            pt.verts[vci] = v6;
        }
    }

    let v3 = pt.verts[v3i].vert;
    let v4 = pt.verts[v4i].vert;
    let v5 = pt.verts[v5i].vert;
    for k in 0..3 {
        pt.center[k] = 0.2 * (v1[k] + v2[k] + v3[k] + v4[k] + v5[k]);
    }

    let face_defs = [
        (v1i, v3i, v4i, 1, 3, 2, v3i, v4i),
        (v1i, v5i, v3i, 2, 4, 0, v5i, v3i),
        (v1i, v4i, v5i, 0, 5, 1, v4i, v5i),
        (v2i, v4i, v3i, 5, 0, 4, v3i, v4i),
        (v2i, v3i, v5i, 3, 1, 5, v5i, v3i),
        (v2i, v5i, v4i, 4, 2, 3, v4i, v5i),
    ];
    for (a, b, c, adj0, adj1, adj2, fa, fb) in face_defs {
        if pt.attach_face(a, b, c, adj0, adj1, adj2) < MIN_VAL2 {
            replace_best_simplex3(pt, simplex, v1i, v2i, fa, fb);
            return polytope3(pt, simplex, obj1, obj2, tolerance, false, warm1, warm2);
        }
    }

    if ray_triangle(v1, v2, v3, v4, v5, 0.0).0 == 0 {
        for i in 0..6 {
            if pt.faces[i].dist2.abs() < MIN_VAL2 {
                let (vai, vbi) = match i % 3 {
                    0 => (v3i, v4i),
                    1 => (v5i, v3i),
                    _ => (v4i, v5i),
                };
                replace_best_simplex3(pt, simplex, v1i, v2i, vai, vbi);
                return polytope3(pt, simplex, obj1, obj2, tolerance, false, warm1, warm2);
            }
        }
        return EpaStatus::P2NonConvex;
    }

    for i in 0..6 {
        pt.push_map(i);
    }
    EpaStatus::Success
}

/// Build an initial hexahedron (or recovered tetrahedron) from a 2-simplex.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn polytope3(
    pt: &mut GjkEpaScratch,
    simplex: &mut SimplexWitness,
    obj1: &PosedConvex<'_>,
    obj2: &PosedConvex<'_>,
    tolerance: f64,
    allow_p2: bool,
    warm1: &mut Option<u32>,
    warm2: &mut Option<u32>,
) -> EpaStatus {
    let v1i = pt.insert_simplex_vertex(simplex, 0);
    let v2i = pt.insert_simplex_vertex(simplex, 1);
    let v3i = pt.insert_simplex_vertex(simplex, 2);
    let orig_v1 = pt.verts[v1i].vert;
    let orig_v2 = pt.verts[v2i].vert;
    let orig_v3 = pt.verts[v3i].vert;

    let n = cross(sub(orig_v2, orig_v1), sub(orig_v3, orig_v1));
    let n_norm = dot(n, n).sqrt();
    if n_norm < MIN_VAL {
        return EpaStatus::P3BadNormal;
    }
    let n_neg = neg(n);
    let v5i = pt.epa_support(obj1, obj2, n_neg, n_norm, warm1, warm2);
    let v4i = pt.epa_support(obj1, obj2, n, n_norm, warm1, warm2);
    let mut v1 = orig_v1;
    let mut v2 = orig_v2;
    let mut v3 = orig_v3;
    let mut v4 = pt.verts[v4i].vert;
    let mut v5 = pt.verts[v5i].vert;

    if tri_point_intersect(v1, v2, v3, v4) {
        return EpaStatus::P3InvalidV4;
    }
    if tri_point_intersect(v1, v2, v3, v5) {
        return EpaStatus::P3InvalidV5;
    }
    if dot(n, sub(v4, v1)) < MIN_VAL * n_norm || dot(n_neg, sub(v5, v1)) < MIN_VAL * n_norm {
        return EpaStatus::P3OriginOnFace;
    }

    let mut idx = [v1i, v2i, v3i, v4i, v5i];
    let (hit, det) = ray_triangle(v4, v5, v1, v2, v3, 0.0);
    let is_hexa = if hit == 0 {
        let recovered = recover_hexa(&mut idx, det);
        v1 = pt.verts[idx[0]].vert;
        v2 = pt.verts[idx[1]].vert;
        v3 = pt.verts[idx[2]].vert;
        v4 = pt.verts[idx[3]].vert;
        v5 = pt.verts[idx[4]].vert;
        recovered
    } else {
        true
    };

    let (dist0, dist1, dist2, dist3, dist4, dist5) = if is_hexa {
        for k in 0..3 {
            pt.center[k] = 0.2 * (v1[k] + v2[k] + v3[k] + v4[k] + v5[k]);
        }
        (
            pt.attach_face(idx[3], idx[0], idx[1], 1, 3, 2),
            pt.attach_face(idx[3], idx[2], idx[0], 2, 4, 0),
            pt.attach_face(idx[3], idx[1], idx[2], 0, 5, 1),
            pt.attach_face(idx[4], idx[1], idx[0], 5, 0, 4),
            pt.attach_face(idx[4], idx[0], idx[2], 3, 1, 5),
            pt.attach_face(idx[4], idx[2], idx[1], 4, 2, 3),
        )
    } else {
        pt.center = scale(add(add(v1, v2), add(v4, v5)), 0.25);
        (
            pt.attach_face(idx[0], idx[1], idx[3], 1, 3, 2),
            pt.attach_face(idx[0], idx[4], idx[1], 2, 3, 0),
            pt.attach_face(idx[0], idx[3], idx[4], 0, 3, 1),
            pt.attach_face(idx[4], idx[3], idx[1], 2, 0, 1),
            MAX_LIMIT,
            MAX_LIMIT,
        )
    };

    if dist0 < MIN_VAL2
        || dist1 < MIN_VAL2
        || dist2 < MIN_VAL2
        || dist3 < MIN_VAL2
        || dist4 < MIN_VAL2
        || dist5 < MIN_VAL2
    {
        if allow_p2 {
            if origin_on_edge(orig_v1, orig_v2) {
                replace_simplex2(pt, simplex, v1i, v2i);
                return polytope2(pt, simplex, obj1, obj2, tolerance, warm1, warm2);
            }
            if origin_on_edge(orig_v2, orig_v3) {
                replace_simplex2(pt, simplex, v2i, v3i);
                return polytope2(pt, simplex, obj1, obj2, tolerance, warm1, warm2);
            }
            if origin_on_edge(orig_v3, orig_v1) {
                replace_simplex2(pt, simplex, v3i, v1i);
                return polytope2(pt, simplex, obj1, obj2, tolerance, warm1, warm2);
            }
        }
        return EpaStatus::P3OriginOnFace;
    }

    let tol2 = tolerance * tolerance;
    let missing = if is_hexa {
        (!same_side(v4, v1, v2, v3) && dist0 >= tol2)
            || (!same_side(v4, v3, v1, v2) && dist1 >= tol2)
            || (!same_side(v4, v2, v3, v1) && dist2 >= tol2)
            || (!same_side(v5, v2, v1, v3) && dist3 >= tol2)
            || (!same_side(v5, v1, v3, v2) && dist4 >= tol2)
            || (!same_side(v5, v3, v2, v1) && dist5 >= tol2)
    } else {
        (!same_side(v1, v2, v4, v5) && dist0 >= tol2)
            || (!same_side(v1, v5, v2, v4) && dist1 >= tol2)
            || (!same_side(v1, v4, v5, v2) && dist2 >= tol2)
            || (!same_side(v5, v4, v2, v1) && dist3 >= tol2)
    };
    if missing {
        return EpaStatus::P3MissingOrigin;
    }

    let nf = pt.nfaces;
    for i in 0..nf {
        pt.push_map(i);
    }
    EpaStatus::Success
}

fn origin_on_triangle(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> bool {
    const ON_TRI_DIST2: f64 = 1.0e-24;
    let mut lam = [0.0; 3];
    let mut po = [0.0; 3];
    s2d(&mut lam, &mut po, a, b, c);
    let closest = add(add(scale(a, lam[0]), scale(b, lam[1])), scale(c, lam[2]));
    dot(closest, closest) <= ON_TRI_DIST2
}

/// Build an initial tetrahedron from a 3-simplex (`4` vertices), falling back
/// to [`polytope3`] only when the origin actually lies on a closed face triangle.
///
/// If a face's supporting plane contains the origin strictly *outside* that
/// triangle (and no other face triangle contains the origin), convexity implies
/// the origin lies strictly outside the tetrahedron, so this returns
/// [`EpaStatus::P4MissingOrigin`].
fn polytope4(
    pt: &mut GjkEpaScratch,
    simplex: &mut SimplexWitness,
    obj1: &PosedConvex<'_>,
    obj2: &PosedConvex<'_>,
    tolerance: f64,
    warm1: &mut Option<u32>,
    warm2: &mut Option<u32>,
) -> EpaStatus {
    let v1 = pt.insert_simplex_vertex(simplex, 0);
    let v2 = pt.insert_simplex_vertex(simplex, 1);
    let v3 = pt.insert_simplex_vertex(simplex, 2);
    let v4 = pt.insert_simplex_vertex(simplex, 3);
    let p1 = pt.verts[v1].vert;
    let p2 = pt.verts[v2].vert;
    let p3 = pt.verts[v3].vert;
    let p4 = pt.verts[v4].vert;
    pt.center = scale(add(add(p1, p2), add(p3, p4)), 0.25);

    let dist0 = pt.attach_face(v1, v2, v3, 1, 3, 2);
    let dist1 = pt.attach_face(v1, v4, v2, 2, 3, 0);
    let dist2 = pt.attach_face(v1, v3, v4, 0, 3, 1);
    let dist3 = pt.attach_face(v4, v3, v2, 2, 0, 1);

    let faces = [
        (dist0, v1, v2, v3, p1, p2, p3),
        (dist1, v1, v4, v2, p1, p4, p2),
        (dist2, v1, v3, v4, p1, p3, p4),
        (dist3, v4, v3, v2, p4, p3, p2),
    ];
    if faces.iter().any(|f| f.0 < MIN_VAL2) {
        for (dist, a, b, c, pa, pb, pc) in faces {
            if dist < MIN_VAL2 && origin_on_triangle(pa, pb, pc) {
                replace_simplex3(pt, simplex, a, b, c);
                return polytope3(pt, simplex, obj1, obj2, tolerance, true, warm1, warm2);
            }
        }
        return EpaStatus::P4MissingOrigin;
    }

    if !test_tetra(p1, p2, p3, p4) {
        return EpaStatus::P4MissingOrigin;
    }

    for i in 0..4 {
        pt.push_map(i);
    }
    EpaStatus::Success
}

// ===========================================================================
// Post-EPA smooth analytic contact normal refinement (`mjc_fixNormal`) and
// 6-seed Riemannian S^2 directed Hausdorff enclosure (`mjc_hausdorff`).
// ===========================================================================

#[inline]
fn normalize3_checked(v: [f64; 3]) -> Option<[f64; 3]> {
    let n2 = dot(v, v);
    if !(n2.is_finite() && n2 > MIN_VAL2) {
        return None;
    }
    let inv = 1.0 / n2.sqrt();
    Some([v[0] * inv, v[1] * inv, v[2] * inv])
}

/// Compute outward surface normal on an ellipsoid for a local point inside
/// (`x^T S^{-2} x <= 1`) via ray-projection SQP (MuJoCo `mjc_ellipsoidInside`).
fn ellipsoid_inside_normal(pos: [f64; 3], radii: [f64; 3], initial_nrm: [f64; 3]) -> Option<[f64; 3]> {
    const MAX_ITER: usize = 30;
    const TOL: f64 = 1.0e-12;

    let s2_inv = [
        1.0 / (radii[0] * radii[0]),
        1.0 / (radii[1] * radii[1]),
        1.0 / (radii[2] * radii[2]),
    ];
    let c = pos[0] * pos[0] * s2_inv[0]
        + pos[1] * pos[1] * s2_inv[1]
        + pos[2] * pos[2] * s2_inv[2]
        - 1.0;
    if !(c <= 0.0 && c.is_finite()) {
        return None;
    }

    let mut nrm = normalize3_checked(initial_nrm)?;
    for iter in 0..MAX_ITER {
        let a = nrm[0] * nrm[0] * s2_inv[0]
            + nrm[1] * nrm[1] * s2_inv[1]
            + nrm[2] * nrm[2] * s2_inv[2];
        let b = pos[0] * nrm[0] * s2_inv[0]
            + pos[1] * nrm[1] * s2_inv[1]
            + pos[2] * nrm[2] * s2_inv[2];
        let det = b * b - a * c;
        if !(det >= MIN_VAL && a >= MIN_VAL && det.is_finite()) {
            return if iter > 0 { Some(nrm) } else { None };
        }
        let x = (-b + det.sqrt()) / a;
        if !(x >= 0.0 && x.is_finite()) {
            return if iter > 0 { Some(nrm) } else { None };
        }
        let pnt = add_scaled(pos, nrm, x);
        let raw_new = [pnt[0] * s2_inv[0], pnt[1] * s2_inv[1], pnt[2] * s2_inv[2]];
        let new_nrm = match normalize3_checked(raw_new) {
            Some(v) => v,
            None => return if iter > 0 { Some(nrm) } else { None },
        };
        let diff = sub(nrm, new_nrm);
        let change = dot(diff, diff).sqrt();
        nrm = new_nrm;
        if change < TOL {
            break;
        }
    }
    Some(nrm)
}

/// Compute outward surface normal on an ellipsoid for a local point outside
/// (`x^T S^{-2} x > 1`) via exact diagonal QCQP Newton iteration
/// (MuJoCo `mjc_ellipsoidOutside`).
fn ellipsoid_outside_normal(pos: [f64; 3], radii: [f64; 3]) -> Option<[f64; 3]> {
    const MAX_ITER: usize = 30;
    const TOL: f64 = 1.0e-12;

    let s2 = [
        radii[0] * radii[0],
        radii[1] * radii[1],
        radii[2] * radii[2],
    ];
    let ps2 = [
        pos[0] * pos[0] * s2[0],
        pos[1] * pos[1] * s2[1],
        pos[2] * pos[2] * s2[2],
    ];

    let mut la = 0.0_f64;
    for _ in 0..MAX_ITER {
        let r0 = 1.0 / (s2[0] + la);
        let r1 = 1.0 / (s2[1] + la);
        let r2 = 1.0 / (s2[2] + la);
        let val = ps2[0] * r0 * r0 + ps2[1] * r1 * r1 + ps2[2] * r2 * r2 - 1.0;
        if !(val.is_finite()) || val < TOL {
            break;
        }
        let deriv = -2.0 * (ps2[0] * r0 * r0 * r0 + ps2[1] * r1 * r1 * r1 + ps2[2] * r2 * r2 * r2);
        if !(deriv < -MIN_VAL && deriv.is_finite()) {
            break;
        }
        let delta = -val / deriv;
        if !(delta >= TOL && delta.is_finite()) {
            break;
        }
        la += delta;
    }

    normalize3_checked([
        pos[0] / (s2[0] + la),
        pos[1] / (s2[1] + la),
        pos[2] / (s2[2] + la),
    ])
}

/// Compute exact smooth outward world-space normal for a single smooth primitive
/// (`Sphere`, `Capsule`, `Ellipsoid`, or `Cylinder` barrel with 95% / 4x guard),
/// or `None` when the geom is polygonal or near a cylinder endcap.
fn smooth_geom_outward_normal_world(
    obj: &PosedConvex<'_>,
    contact_pos_world: [f64; 3],
    initial_outward_world: [f64; 3],
) -> Option<[f64; 3]> {
    let pos_local = obj.pose.inverse_transform_point(contact_pos_world);
    let nrm_local_init = obj.pose.inverse_transform_vector(initial_outward_world);

    let local_out = match obj.geom {
        ConvexGeom::Sphere { .. } => normalize3_checked(pos_local)?,
        ConvexGeom::Capsule { half_length, .. } => {
            let dz = if pos_local[2] < -half_length {
                pos_local[2] + half_length
            } else if pos_local[2] > half_length {
                pos_local[2] - half_length
            } else {
                0.0
            };
            normalize3_checked([pos_local[0], pos_local[1], dz])?
        }
        ConvexGeom::Ellipsoid { radii } => {
            if radii[0] < MIN_VAL || radii[1] < MIN_VAL || radii[2] < MIN_VAL {
                return None;
            }
            let elliptic_sq = pos_local[0] * pos_local[0] / (radii[0] * radii[0])
                + pos_local[1] * pos_local[1] / (radii[1] * radii[1])
                + pos_local[2] * pos_local[2] / (radii[2] * radii[2]);
            if elliptic_sq <= 1.0 {
                ellipsoid_inside_normal(pos_local, radii, nrm_local_init)?
            } else {
                ellipsoid_outside_normal(pos_local, radii)?
            }
        }
        ConvexGeom::Cylinder {
            radius,
            half_length,
        } => {
            // MuJoCo 95% / 4x barrel guard: skip near flat endcaps so cap contacts
            // preserve exact flat cap normals.
            if pos_local[2].abs() > 0.95 * half_length {
                return None;
            }
            let dist_flat = (half_length - pos_local[2].abs()).abs();
            let rho = (pos_local[0] * pos_local[0] + pos_local[1] * pos_local[1]).sqrt();
            let dist_round = (radius - rho).abs();
            if dist_flat < 0.25 * dist_round {
                return None;
            }
            normalize3_checked([pos_local[0], pos_local[1], 0.0])?
        }
        ConvexGeom::Plane
        | ConvexGeom::Box { .. }
        | ConvexGeom::Hull(_)
        | ConvexGeom::HFieldPrism { .. } => return None,
    };

    Some(obj.pose.transform_vector(local_out))
}

/// Refine a post-EPA convex contact normal (`a -> b`) using exact analytic
/// smooth surface normals on `Sphere`, `Capsule`, `Ellipsoid`, and `Cylinder`
/// barrels (MuJoCo `mjc_fixNormal`, `engine_collision_convex.c:1428-1571`).
///
/// Eliminates polytope facet jitter when rolling wheels, capsules, cylinders,
/// or ellipsoids contact arbitrary meshes or each other. If neither geom is a
/// qualifying smooth surface (or if the smooth normals cancel out), returns
/// `initial_normal` normalized (or unchanged if degenerate).
#[must_use]
pub fn fix_convex_contact_normal(
    a: &PosedConvex<'_>,
    b: &PosedConvex<'_>,
    contact_pos_world: [f64; 3],
    initial_normal: [f64; 3],
) -> [f64; 3] {
    let fallback = normalize3_checked(initial_normal).unwrap_or(initial_normal);
    let n_a = smooth_geom_outward_normal_world(a, contact_pos_world, fallback);
    let n_b = smooth_geom_outward_normal_world(b, contact_pos_world, neg(fallback));

    match (n_a, n_b) {
        (Some(na), Some(nb)) => normalize3_checked(sub(na, nb)).unwrap_or(fallback),
        (Some(na), None) => na,
        (None, Some(nb)) => neg(nb),
        (None, None) => fallback,
    }
}

/// Configuration for 6-seed Riemannian `S^2` directed Hausdorff distance
/// estimation between two compact convex shapes (MuJoCo `mjc_hausdorff`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HausdorffConfig {
    /// Maximum Riemannian ascent iterations across all 6 seeds.
    pub max_iterations: usize,
    /// Initial tangent step size on the unit sphere `S^2` `[rad]`.
    pub initial_step_size: f64,
    /// Scale-invariant angular gradient & step convergence tolerance.
    pub tolerance: f64,
}

impl Default for HausdorffConfig {
    fn default() -> Self {
        Self {
            max_iterations: 64,
            initial_step_size: 1.0,
            tolerance: 1.0e-9,
        }
    }
}

/// Result of [`directed_hausdorff_convex`] estimating
/// `d_H(inner -> outer) = max_{||u||=1} (h_inner(u) - h_outer(u))`.
///
/// By support-function duality, `inner` is enclosed in `outer` if and only if
/// `d_H(inner -> outer) <= 0`. Because every evaluated direction `u in S^2`
/// provides a rigorous lower bound on the supremum, `lower_bound_m > 0`
/// certifies that `inner` is **not** enclosed in `outer` with the concrete
/// separating witness `(witness_direction_world, support_inner_world, support_outer_world)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HausdorffResult {
    /// Best lower bound `max_u (h_inner(u) - h_outer(u))` `[m]`.
    pub lower_bound_m: f64,
    /// Unit world direction `u*` achieving `lower_bound_m`.
    pub witness_direction_world: [f64; 3],
    /// Support point of `inner` (including its `margin`) along `witness_direction_world`.
    pub support_inner_world: [f64; 3],
    /// Support point of `outer` (including its `margin`) along `witness_direction_world`.
    pub support_outer_world: [f64; 3],
    /// `true` iff `lower_bound_m > 0.0` (certified non-enclosure).
    pub is_strictly_outside: bool,
    /// Number of ascent iterations executed before all seeds converged or hit budget.
    pub iterations: usize,
}

/// Compute a 6-seed Riemannian `S^2` lower bound on the directed Hausdorff
/// distance `max_{||u||=1} (h_inner(u) - h_outer(u))` between two compact
/// convex geometries (MuJoCo `mjc_hausdorff`, `engine_collision_convex.c:1647-1737`).
///
/// Seeds start from `outer`'s `±x, ±y, ±z` world axes and step along the
/// projected spherical subgradient with halving and subgradient averaging on
/// ridge overshoots. Zero heap allocations.
///
/// # Errors
/// Refuses unbounded `ConvexGeom::Plane`, invalid geometries/poses, or invalid
/// [`HausdorffConfig`] parameters.
pub fn directed_hausdorff_convex(
    inner: &PosedConvex<'_>,
    outer: &PosedConvex<'_>,
    config: HausdorffConfig,
) -> Result<HausdorffResult, GjkEpaError> {
    inner.validate()?;
    outer.validate()?;
    if matches!(inner.geom, ConvexGeom::Plane) || matches!(outer.geom, ConvexGeom::Plane) {
        return Err(GjkEpaError::UnboundedPlane);
    }
    if config.max_iterations == 0 {
        return Err(GjkEpaError::InvalidConfig {
            reason: "hausdorff max_iterations must be > 0",
        });
    }
    if !(config.initial_step_size.is_finite() && config.initial_step_size > 0.0) {
        return Err(GjkEpaError::InvalidConfig {
            reason: "hausdorff initial_step_size must be finite and positive",
        });
    }
    if !(config.tolerance.is_finite() && config.tolerance > 0.0) {
        return Err(GjkEpaError::InvalidConfig {
            reason: "hausdorff tolerance must be finite and positive",
        });
    }

    let r = &outer.pose.rotation;
    let mut x_k = [[0.0_f64; 3]; 6];
    let mut best_x = [[0.0_f64; 3]; 6];
    let mut best_grad = [[0.0_f64; 3]; 6];
    let mut best_val = [f64::NEG_INFINITY; 6];
    let mut best_s1 = [[0.0_f64; 3]; 6];
    let mut best_s2 = [[0.0_f64; 3]; 6];
    let mut step = [config.initial_step_size; 6];
    let mut active = [true; 6];

    // Seed with outer's six local ±axis directions in world space.
    for s in 0..6 {
        let axis = s / 2;
        let sgn = if s % 2 == 1 { -1.0 } else { 1.0 };
        let dir = [sgn * r[0][axis], sgn * r[1][axis], sgn * r[2][axis]];
        x_k[s] = normalize3_checked(dir).unwrap_or([1.0, 0.0, 0.0]);
        best_x[s] = x_k[s];
    }

    let mut iters_run = 0usize;
    for k in 0..config.max_iterations {
        iters_run = k + 1;
        let mut any_active = false;
        for s in 0..6 {
            if !active[s] {
                continue;
            }
            let u = x_k[s];
            let (raw_s1, _) = inner.support_world(u, false, None);
            let (raw_s2, _) = outer.support_world(u, false, None);
            let s1 = if inner.margin > 0.0 {
                add_scaled(raw_s1, u, inner.margin)
            } else {
                raw_s1
            };
            let s2 = if outer.margin > 0.0 {
                add_scaled(raw_s2, u, outer.margin)
            } else {
                raw_s2
            };
            let vert = sub(s1, s2);
            let val = dot(vert, u);

            // Tangent gradient on S^2: grad = vert - (vert · u) * u.
            let grad = sub(vert, scale(u, val));
            let grad_norm = dot(grad, grad).sqrt();

            if val > best_val[s] {
                best_val[s] = val;
                best_x[s] = u;
                best_s1[s] = s1;
                best_s2[s] = s2;

                if grad_norm <= MIN_VAL || grad_norm <= config.tolerance * val.abs() {
                    active[s] = false;
                    continue;
                }
                best_grad[s] = scale(grad, 1.0 / grad_norm);
            } else {
                // Overshot a ridge/peak: halve step and average tangent subgradients.
                step[s] *= 0.5;
                if step[s] < config.tolerance {
                    active[s] = false;
                    continue;
                }
                if grad_norm > MIN_VAL {
                    best_grad[s] = add_scaled(best_grad[s], grad, 1.0 / grad_norm);
                }
                let proj = dot(best_grad[s], best_x[s]);
                best_grad[s] = add_scaled(best_grad[s], best_x[s], -proj);
                let avg_norm = dot(best_grad[s], best_grad[s]).sqrt();
                if avg_norm <= config.tolerance {
                    active[s] = false;
                    continue;
                }
                best_grad[s] = scale(best_grad[s], 1.0 / avg_norm);
            }

            let next_raw = add_scaled(best_x[s], best_grad[s], step[s]);
            match normalize3_checked(next_raw) {
                Some(next_u) => {
                    x_k[s] = next_u;
                    any_active = true;
                }
                None => {
                    active[s] = false;
                }
            }
        }
        if !any_active {
            break;
        }
    }

    let mut best_seed = 0usize;
    for s in 1..6 {
        if best_val[s] > best_val[best_seed] {
            best_seed = s;
        }
    }

    Ok(HausdorffResult {
        lower_bound_m: best_val[best_seed],
        witness_direction_world: best_x[best_seed],
        support_inner_world: best_s1[best_seed],
        support_outer_world: best_s2[best_seed],
        is_strictly_outside: best_val[best_seed] > 0.0,
        iterations: iters_run,
    })
}

#[cfg(test)]
mod polish_tests {
    use super::*;

    #[test]
    fn fix_convex_contact_normal_refines_smooth_shapes_and_preserves_cylinder_endcaps() {
        // 1. Ellipsoid vs Box: noisy EPA normal refined to exact ellipsoid outward normal.
        let ell = PosedConvex::new(
            ConvexGeom::Ellipsoid {
                radii: [0.3, 0.2, 0.1],
            },
            ColliderPose::IDENTITY,
        );
        let box_b = PosedConvex::new(
            ConvexGeom::Box {
                half_extents: [0.5, 0.5, 0.5],
            },
            ColliderPose::from_translation([0.8, 0.0, 0.0]),
        );
        // Point strictly on ellipsoid surface: (0.3*cos(a), 0.2*sin(a), 0), slightly perturbed inside.
        let ang = 0.6_f64;
        let p_surface = [0.3 * ang.cos(), 0.2 * ang.sin(), 0.0];
        let true_n = normalize3_checked([
            p_surface[0] / (0.3 * 0.3),
            p_surface[1] / (0.2 * 0.2),
            0.0,
        ])
        .unwrap();
        let noisy_epa = normalize3_checked([true_n[0] + 0.15, true_n[1] - 0.12, 0.08]).unwrap();

        // Slightly inside ellipsoid strictly along -true_n (within radius of curvature
        // b^2/a = 0.133 m -> exact closest surface point is p_surface, normal = true_n).
        let p_in = add_scaled(p_surface, true_n, -0.01);
        let fixed_in = fix_convex_contact_normal(&ell, &box_b, p_in, noisy_epa);
        assert!(
            dot(fixed_in, true_n) > 0.99999999,
            "inside ellipsoid normal mismatch: fixed={fixed_in:?}, true={true_n:?}"
        );

        // Slightly outside ellipsoid (x^T S^-2 x > 1) -> ellipsoid_outside_normal.
        let p_out = add_scaled(p_surface, true_n, 0.02);
        let fixed_out = fix_convex_contact_normal(&ell, &box_b, p_out, noisy_epa);
        assert!(
            dot(fixed_out, true_n) > 0.99999999,
            "outside ellipsoid normal mismatch: fixed={fixed_out:?}, true={true_n:?}"
        );

        // 2. Cylinder barrel vs endcap 95% / 4x guard.
        let cyl = PosedConvex::new(
            ConvexGeom::Cylinder {
                radius: 0.1,
                half_length: 0.4,
            },
            ColliderPose::IDENTITY,
        );
        let noisy_barrel = normalize3_checked([0.92, 0.3, 0.25]).unwrap();
        let barrel_pos = [0.1, 0.0, 0.1]; // |z| = 0.1 < 0.95*0.4 and much closer to round wall
        let fixed_barrel = fix_convex_contact_normal(&cyl, &box_b, barrel_pos, noisy_barrel);
        assert!((fixed_barrel[0] - 1.0).abs() < 1e-12 && fixed_barrel[2].abs() < 1e-12);

        // Near top endcap (|z| = 0.39 > 0.95*0.4 = 0.38): MUST preserve flat cap normal!
        let cap_normal = [0.0, 0.0, 1.0];
        let fixed_cap = fix_convex_contact_normal(&cyl, &box_b, [0.05, 0.0, 0.39], cap_normal);
        assert!((fixed_cap[2] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn directed_hausdorff_convex_detects_enclosure_and_protrusion_accurately() {
        // Inner sphere of radius 0.25 inside outer box of half-extents 0.30 -> enclosed (<= 0).
        let sphere = PosedConvex::new(
            ConvexGeom::Sphere { radius: 0.25 },
            ColliderPose::IDENTITY,
        );
        let outer_box = PosedConvex::new(
            ConvexGeom::Box {
                half_extents: [0.30, 0.30, 0.30],
            },
            ColliderPose::IDENTITY,
        );
        let res_in = directed_hausdorff_convex(&sphere, &outer_box, HausdorffConfig::default())
            .expect("hausdorff enclosed");
        assert!(!res_in.is_strictly_outside);
        // Exact max_u (0.25 - 0.30 * (|ux|+|uy|+|uz|)) = 0.25 - 0.30 = -0.05 along ±axes!
        assert!(
            (res_in.lower_bound_m - (-0.05)).abs() < 1e-9,
            "expected -0.05, got {}",
            res_in.lower_bound_m
        );

        // Shift sphere by [0.08, 0.0, 0.0]: protrudes by 0.25 + 0.08 - 0.30 = +0.03 along +x!
        let shifted = PosedConvex::new(
            ConvexGeom::Sphere { radius: 0.25 },
            ColliderPose::from_translation([0.08, 0.0, 0.0]),
        );
        let res_out = directed_hausdorff_convex(&shifted, &outer_box, HausdorffConfig::default())
            .expect("hausdorff protruding");
        assert!(res_out.is_strictly_outside);
        assert!(
            (res_out.lower_bound_m - 0.03).abs() < 1e-9,
            "expected +0.03, got {}",
            res_out.lower_bound_m
        );
        assert!(res_out.witness_direction_world[0] > 0.999999);

        // Rotated inner cube (half-extent 0.22, diagonal corner at 0.22*sqrt(3) = 0.38105)
        // inside outer sphere of radius 0.35 -> corner protrudes by 0.22*sqrt(3) - 0.35!
        // Note: all 6 axis seeds start at 0.22 - 0.35 = -0.13 < 0, so ONLY Riemannian
        // ascent on S^2 discovers the diagonal corner protrusion!
        let inner_box = PosedConvex::new(
            ConvexGeom::Box {
                half_extents: [0.22, 0.22, 0.22],
            },
            ColliderPose::IDENTITY,
        );
        let outer_sphere = PosedConvex::new(
            ConvexGeom::Sphere { radius: 0.35 },
            ColliderPose::IDENTITY,
        );
        let res_diag =
            directed_hausdorff_convex(&inner_box, &outer_sphere, HausdorffConfig::default())
                .expect("hausdorff diagonal corner");
        let expected_protrusion = 0.22 * 3.0_f64.sqrt() - 0.35;
        assert!(res_diag.is_strictly_outside);
        assert!(
            (res_diag.lower_bound_m - expected_protrusion).abs() < 1e-6,
            "expected {expected_protrusion}, got {}",
            res_diag.lower_bound_m
        );

        // Unbounded plane must fail closed.
        let plane = PosedConvex::new(ConvexGeom::Plane, ColliderPose::IDENTITY);
        assert!(matches!(
            directed_hausdorff_convex(&sphere, &plane, HausdorffConfig::default()),
            Err(GjkEpaError::UnboundedPlane)
        ));
    }

    #[test]
    fn project_origin_line_and_plane_avoid_far_endpoint_cancellation() {
        // Line y = 1e-5, z = 0 from x = 0 to x = 1e6: closest point to origin is (0, 1e-5, 0).
        // Old `v2 - (dot(v2, diff)/dd)*diff` subtracted ~1e6 from ~1e6, losing 11+ digits!
        let p_line = project_origin_line([0.0, 1e-5, 0.0], [1e6, 1e-5, 0.0])
            .expect("line projection succeeds");
        assert!(p_line[0].abs() < 1e-12, "x cancellation error: {}", p_line[0]);
        assert!((p_line[1] - 1e-5).abs() < 1e-16, "y error: {}", p_line[1]);
        assert!(p_line[2].abs() < 1e-16);

        // Plane z = 1e-5 with one vertex near origin and two far away at 1e6.
        let p_plane = project_origin_plane(
            [0.0, 0.0, 1e-5],
            [1e6, 0.0, 1e-5],
            [0.0, 1e6, 1e-5],
        )
        .expect("plane projection succeeds");
        assert!(p_plane[0].abs() < 1e-16);
        assert!(p_plane[1].abs() < 1e-16);
        assert!((p_plane[2] - 1e-5).abs() < 1e-16, "z error: {}", p_plane[2]);
    }

    #[test]
    fn epa_shallow_penetration_far_from_origin_recovers_exact_depth() {
        let mut scratch = GjkEpaScratch::new(DEFAULT_CCD_ITERATIONS);
        let box_a = PosedConvex::new(
            ConvexGeom::Box {
                half_extents: [0.5, 0.5, 0.5],
            },
            ColliderPose::from_translation([10_000.0, -5_000.0, 0.0]),
        );
        let box_b = PosedConvex::new(
            ConvexGeom::Box {
                half_extents: [0.5, 0.5, 0.5],
            },
            ColliderPose::from_translation([10_000.0, -5_000.0, 1.0 - 1e-5]),
        );
        let res = gjk_epa_ccd_with_scratch(
            &box_a,
            &box_b,
            CcdConfig::default(),
            &mut scratch,
        );
        assert!(
            res.distance < 0.0 && (res.distance - (-1e-5)).abs() < 1e-10,
            "expected -1e-5, got {} (epa_status={:?})",
            res.distance,
            res.epa_status
        );
        assert!(res.normal_a_to_b[2].abs() > 0.999_999);
    }
}
