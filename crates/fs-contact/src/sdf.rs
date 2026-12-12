//! SDF-vs-SDF/primitive (`mjc_SDF`) and mesh-vs-SDF (`mjc_MeshSDF`) narrowphase
//! contact detection (bead `frankensim-mujoco-robotics-k6d9k.41`).
//!
//! # Algorithms & MuJoCo 4.1.1 Bug Fixes
//!
//! - **[`collide_sdf`] / [`collide_sdf_into`] (`mjc_SDF`):**
//!   Intersects the margin-expanded AABBs of two [`PosedSdf`] charts (`a`, `b`),
//!   seeds deterministic 3D `Halton(2, 3, 5)` points (`sdf_init_points`), runs
//!   Armijo backtracking gradient descent (`alpha_init = 2.0`, `rho = 0.5`,
//!   `c = 0.1`, `alpha_min = 1e-4`) on [`CompositeSdfOp::Collision`] for
//!   `sdf_iterations`, performs 1 refinement step on
//!   [`CompositeSdfOp::Intersection`] to reject inexact-SDF false positives,
//!   computes unit normals from [`CompositeSdfOp::Midsurface`] pointing from `a`
//!   toward `b`, and deduplicates near-identical contacts within
//!   `dedup_distance.max(SDF_MIN_VAL)`.
//! - **[`collide_mesh_sdf`] / [`collide_mesh_sdf_into`] (`mjc_MeshSDF`):**
//!   Traverses a [`TriangleBvh`] iteratively with bounding-sphere pruning
//!   `sdf(center) <= r + margin + gap` and MuJoCo's tighter tetrahedron
//!   circumsphere test, then optimizes deterministic `Halton(2, 3)` barycentric
//!   seeds per surviving triangle using Frank-Wolfe (`step = 2 / (k + 2)`).
//! - **Fix #1 (live deterministic greedy FPS; MuJoCo `engine_collision_sdf.c:582`):**
//!   MuJoCo capped its pre-contact buffer at `max_contacts`, rendering `selectFPS`
//!   unreachable. Here we buffer into a bounded scratch pool of capacity
//!   `>= 4 * max_contacts_per_pair` with streaming greedy farthest-point sampling
//!   compaction (seeded at the deepest contact, deterministic smallest-index
//!   tie-break) whenever full, plus a final FPS pass when
//!   `candidates.len() > max_contacts_per_pair`.
//! - **Fix #2 (additive `margin + gap` admission; MuJoCo `engine_collision_sdf.c:857`):**
//!   MuJoCo dropped `margin` in `mjc_MeshSDF` and accepted only `depth < 0`. Here
//!   `detect_threshold = config.margin + config.gap` is threaded uniformly through
//!   AABB expansion, BVH circumsphere pruning, tetrahedron circumsphere pruning,
//!   and candidate acceptance (`distance <= margin + gap`), and every emitted
//!   contact stamps `includemargin = config.margin`.
//! - **Evidence authority:**
//!   Optimized SDF contact points carry [`SdfContactAuthority::Estimate`]. Strictly
//!   positive separation certificates carry [`SdfContactAuthority::Verified`] **only**
//!   when derived from a rigorous lower-bound theorem (1-Lipschitz ball containment
//!   or exact convex separating plane, outward-rounded by `2^-37 * scale_m`) over
//!   exact exterior distance charts (`Plane`, `Sphere`, `Capsule`, `Cylinder`,
//!   `Box`); `Ellipsoid` (IQ approximation) and `Octree` never claim `Verified`.
//! - **Warm zero-allocation:**
//!   The `_into` entry points accept a caller-owned [`SdfContactScratch`] and
//!   `&mut Vec<SdfContact>` and perform zero heap allocations once warmed.
//!
//! All arithmetic is ordinary IEEE-754 `f64` with zero `.mul_add` / FMA and
//! `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use core::f64::consts::FRAC_1_SQRT_2;
use core::fmt;

use fs_evidence::NumericalKind;
use fs_geom::heightfield::{
    HeightFieldChart, SubgridBounds, TriangleId, closest_point_on_triangle,
};
use fs_query::hull::ConvexHull;
use fs_query::primitives::{
    ColliderPose, ColliderShape, ContactPoint, PosedPrimitive, PrimitiveError, make_contact_frame,
};
use fs_math::det;
use fs_query::sdf::octree_sdf::TriangleBvh;
use fs_query::sdf::{
    CompositeSdf, CompositeSdfOp, ParametricSdf, PosedSdf, SDF_MIN_VAL, SdfGeometry, halton,
    normalize_or_unit_x,
};

/// Default number of 3D Halton(2, 3, 5) initial seeds for [`collide_sdf`].
pub const DEFAULT_SDF_INIT_POINTS: usize = 40;

/// Default gradient-descent / Frank-Wolfe iterations per seed.
pub const DEFAULT_SDF_ITERATIONS: usize = 15;

/// Default 2D Halton(2, 3) barycentric seeds per surviving triangle in [`collide_mesh_sdf`].
pub const DEFAULT_MESH_INIT_POINTS_PER_TRIANGLE: usize = 4;

/// Default maximum emitted contacts per pair.
pub const DEFAULT_MAX_CONTACTS_PER_PAIR: usize = 16;

/// Minimum candidate buffer multiplier relative to `max_contacts_per_pair` so
/// greedy FPS has live spatial headroom (fixes MuJoCo 4.1.1 dead `selectFPS`).
pub const MIN_CANDIDATE_BUFFER_MULTIPLIER: usize = 4;

/// Default deduplication radius \[m\] (floored at [`SDF_MIN_VAL`]).
///
/// When left at this default, [`scale_relative_dedup_radius`] scales the merge radius
/// automatically to `max(SDF_MIN_VAL, 1e-3 * min(r1, r2))` across micro-to-macro scales (`Q3`).
pub const DEFAULT_DEDUP_DISTANCE: f64 = 1.0e-6;

/// Relative scale factor `1e-3 * min(r1, r2)` used for scale-relative SDF contact deduplication (`Q3`).
pub const SCALE_RELATIVE_DEDUP_FACTOR: f64 = 1.0e-3;

/// Oriented boundary face triples of a 4-vertex tetrahedron matching MuJoCo `d8c0eae` (`kTetFaces`).
pub const TET_FLEX_FACES: [[usize; 3]; 4] = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]];

/// Compute the effective SDF contact deduplication radius \[m\] (`Q3`).
///
/// - If the caller explicitly overrode `config_dedup` away from [`DEFAULT_DEDUP_DISTANCE`],
///   honors `config_dedup.max(SDF_MIN_VAL)`.
/// - Otherwise scales automatically to `max(SDF_MIN_VAL, 1e-3 * min(radius_a, radius_b))`
///   over all finite positive bounding radii (falling back to `DEFAULT_DEDUP_DISTANCE` if
///   both bodies are unbounded).
#[inline]
#[must_use]
pub fn scale_relative_dedup_radius(config_dedup: f64, radius_a: f64, radius_b: f64) -> f64 {
    if (config_dedup - DEFAULT_DEDUP_DISTANCE).abs() > 0.0 {
        return config_dedup.max(SDF_MIN_VAL);
    }
    let ra = if radius_a.is_finite() && radius_a > 0.0 {
        Some(radius_a)
    } else {
        None
    };
    let rb = if radius_b.is_finite() && radius_b > 0.0 {
        Some(radius_b)
    } else {
        None
    };
    let min_r = match (ra, rb) {
        (Some(a), Some(b)) => a.min(b),
        (Some(a), None) => a,
        (None, Some(b)) => b,
        (None, None) => return config_dedup.max(SDF_MIN_VAL),
    };
    (SCALE_RELATIVE_DEDUP_FACTOR * min_r).max(SDF_MIN_VAL)
}

#[inline]
fn posed_sdf_bounding_radius(sdf: &PosedSdf<'_>) -> f64 {
    let Some((lo, hi)) = sdf.aabb_in_frame(&ColliderPose::from_translation([0.0; 3])) else {
        return f64::INFINITY;
    };
    let dx = hi[0] - lo[0];
    let dy = hi[1] - lo[1];
    let dz = hi[2] - lo[2];
    if !(dx.is_finite() && dy.is_finite() && dz.is_finite()) {
        return f64::INFINITY;
    }
    0.5 * det::sqrt(dx * dx + dy * dy + dz * dz)
}

/// Default MuJoCo Armijo initial step scale (`alpha = 2.0`).
pub const DEFAULT_ARMIJO_ALPHA_INIT: f64 = 2.0;

/// Default MuJoCo Armijo backtracking ratio (`rho = 0.5`).
pub const DEFAULT_ARMIJO_RHO: f64 = 0.5;

/// Default MuJoCo Armijo sufficient-decrease coefficient (`c = 0.1`).
pub const DEFAULT_ARMIJO_C: f64 = 0.1;

/// Default MuJoCo Armijo minimum step scale (`alpha_min = 1e-4`).
pub const DEFAULT_ARMIJO_ALPHA_MIN: f64 = 1.0e-4;

/// MuJoCo `kDistanceScl` for tetrahedron fourth-vertex offset in `triangle_intersect`.
const TET_DISTANCE_SCALE: f64 = 10.0;

/// MuJoCo `kMinHeight` threshold below which `triangle_intersect` falls back to
/// centroid-to-farthest-vertex circumradius pruning.
const TET_MIN_HEIGHT: f64 = 0.1;

/// Outward floating-point slack factor `2^-37` for verified separation lower bounds.
const SEPARATION_SLACK_FACTOR: f64 = 1.0 / 137_438_953_472.0;

// ---------------------------------------------------------------------------
// Deterministic 3D vector helpers (zero `.mul_add`, zero `unsafe`).
// ---------------------------------------------------------------------------

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn add_scaled3(a: [f64; 3], b: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s]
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
fn dist2(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = sub3(a, b);
    dot3(d, d)
}

#[inline]
fn is_finite3(a: [f64; 3]) -> bool {
    a[0].is_finite() && a[1].is_finite() && a[2].is_finite()
}

// ---------------------------------------------------------------------------
// Public data types & errors
// ---------------------------------------------------------------------------

/// Evidence authority level attached to SDF narrowphase outputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SdfContactAuthority {
    /// Iterative / approximate SDF result (never promoted to a rigorous enclosure).
    Estimate,
    /// Rigorous outward-rounded lower bound proven on exact exterior distance charts.
    Verified,
}

impl SdfContactAuthority {
    /// Map to `fs_evidence::NumericalKind` (`Verified -> Enclosure`, `Estimate -> Estimate`).
    #[must_use]
    pub const fn to_numerical_kind(self) -> NumericalKind {
        match self {
            Self::Estimate => NumericalKind::Estimate,
            Self::Verified => NumericalKind::Enclosure,
        }
    }
}

/// One contact point emitted by [`collide_sdf`] or [`collide_mesh_sdf`].
///
/// Follows the `fs-query::primitives::ContactPoint` convention:
/// `normal` points from shape A (first argument) toward shape B (second argument),
/// `distance` is signed (`< 0` = penetration), and `[normal, tangent1, tangent2]`
/// forms a right-handed orthonormal frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfContact {
    /// World-space contact midpoint between the two surfaces along `normal` \[m\].
    pub position: [f64; 3],
    /// Unit contact normal pointing from shape A toward shape B.
    pub normal: [f64; 3],
    /// First unit tangent (aligned with `tangent_hint_world` when valid).
    pub tangent1: [f64; 3],
    /// Second unit tangent (`normal x tangent1`).
    pub tangent2: [f64; 3],
    /// Signed surface separation along `normal` \[m\] (`< 0` penetration).
    pub distance: f64,
    /// Inclusion margin stamped from `config.margin` \[m\].
    pub includemargin: f64,
    /// Evidence authority (`Estimate` for SDF-optimized contacts).
    pub authority: SdfContactAuthority,
}

impl SdfContact {
    /// Convert to the shared [`ContactPoint`] record.
    #[must_use]
    pub const fn to_contact_point(self) -> ContactPoint {
        ContactPoint {
            position: self.position,
            normal: self.normal,
            tangent1: self.tangent1,
            tangent2: self.tangent2,
            distance: self.distance,
        }
    }
}

/// Separation witness certificate returned when two SDF geometries are proven
/// (or estimated) to be strictly separated (`lower_bound_m > 0`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfSeparationCertificate {
    /// Positive separation distance bound \[m\].
    pub lower_bound_m: f64,
    /// [`SdfContactAuthority::Verified`] iff derived rigorously on exact charts;
    /// [`SdfContactAuthority::Estimate`] otherwise.
    pub authority: SdfContactAuthority,
}

/// Configuration for [`collide_sdf`] and [`collide_mesh_sdf`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfCollisionConfig {
    /// Number of 3D `Halton(2, 3, 5)` initial seeds in [`collide_sdf`] (`>= 1`).
    pub sdf_init_points: usize,
    /// Number of Armijo GD or Frank-Wolfe iterations per seed (`>= 1`).
    pub sdf_iterations: usize,
    /// Number of 2D `Halton(2, 3)` barycentric seeds per surviving triangle in
    /// [`collide_mesh_sdf`] (`>= 1`).
    pub mesh_init_points_per_triangle: usize,
    /// Maximum contacts emitted for the pair (`>= 1`).
    pub max_contacts_per_pair: usize,
    /// Bounded candidate pool capacity before greedy FPS compaction. Always
    /// enforced to be `>= 4 * max_contacts_per_pair`.
    pub candidate_buffer_capacity: usize,
    /// Contact inclusion margin \[m\] (`>= 0`); stamped onto `SdfContact::includemargin`.
    pub margin: f64,
    /// Additional speculative detection gap \[m\] (`>= 0`); total admission
    /// threshold is `margin + gap`.
    pub gap: f64,
    /// Spatial merge tolerance for duplicate candidates \[m\] (floored at [`SDF_MIN_VAL`]).
    pub dedup_distance: f64,
    /// Optional world-space preferred direction for `tangent1`.
    pub tangent_hint_world: Option<[f64; 3]>,
    /// Initial Armijo backtracking step multiplier (default `2.0`).
    pub armijo_alpha_init: f64,
    /// Armijo step shrink factor in `(0, 1)` (default `0.5`).
    pub armijo_rho: f64,
    /// Armijo sufficient-decrease slope factor in `(0, 1)` (default `0.1`).
    pub armijo_c: f64,
    /// Minimum Armijo backtracking step multiplier `> 0` (default `1e-4`).
    pub armijo_alpha_min: f64,
}

impl Default for SdfCollisionConfig {
    fn default() -> Self {
        Self {
            sdf_init_points: DEFAULT_SDF_INIT_POINTS,
            sdf_iterations: DEFAULT_SDF_ITERATIONS,
            mesh_init_points_per_triangle: DEFAULT_MESH_INIT_POINTS_PER_TRIANGLE,
            max_contacts_per_pair: DEFAULT_MAX_CONTACTS_PER_PAIR,
            candidate_buffer_capacity: MIN_CANDIDATE_BUFFER_MULTIPLIER
                * DEFAULT_MAX_CONTACTS_PER_PAIR,
            margin: 0.0,
            gap: 0.0,
            dedup_distance: DEFAULT_DEDUP_DISTANCE,
            tangent_hint_world: None,
            armijo_alpha_init: DEFAULT_ARMIJO_ALPHA_INIT,
            armijo_rho: DEFAULT_ARMIJO_RHO,
            armijo_c: DEFAULT_ARMIJO_C,
            armijo_alpha_min: DEFAULT_ARMIJO_ALPHA_MIN,
        }
    }
}

impl SdfCollisionConfig {
    /// Additive detection threshold `margin + gap` \[m\].
    #[inline]
    #[must_use]
    pub fn detect_threshold(&self) -> f64 {
        self.margin + self.gap
    }

    /// Effective bounded candidate pool size (`>= 4 * max_contacts_per_pair`).
    #[inline]
    #[must_use]
    pub fn effective_candidate_capacity(&self) -> usize {
        self.candidate_buffer_capacity.max(
            self.max_contacts_per_pair
                .saturating_mul(MIN_CANDIDATE_BUFFER_MULTIPLIER),
        )
    }

    /// Validate all configuration parameters.
    pub fn validate(&self) -> Result<(), SdfCollisionError> {
        if self.sdf_init_points == 0 {
            return Err(SdfCollisionError::InvalidConfig {
                reason: "sdf_init_points must be >= 1",
            });
        }
        if self.sdf_iterations == 0 {
            return Err(SdfCollisionError::InvalidConfig {
                reason: "sdf_iterations must be >= 1",
            });
        }
        if self.mesh_init_points_per_triangle == 0 {
            return Err(SdfCollisionError::InvalidConfig {
                reason: "mesh_init_points_per_triangle must be >= 1",
            });
        }
        if self.max_contacts_per_pair == 0 {
            return Err(SdfCollisionError::InvalidConfig {
                reason: "max_contacts_per_pair must be >= 1",
            });
        }
        if !(self.margin.is_finite() && self.margin >= 0.0) {
            return Err(SdfCollisionError::InvalidConfig {
                reason: "margin must be finite and >= 0.0",
            });
        }
        if !(self.gap.is_finite() && self.gap >= 0.0) {
            return Err(SdfCollisionError::InvalidConfig {
                reason: "gap must be finite and >= 0.0",
            });
        }
        if !(self.margin + self.gap).is_finite() {
            return Err(SdfCollisionError::InvalidConfig {
                reason: "margin + gap overflowed f64",
            });
        }
        if !(self.dedup_distance.is_finite() && self.dedup_distance >= 0.0) {
            return Err(SdfCollisionError::InvalidConfig {
                reason: "dedup_distance must be finite and >= 0.0",
            });
        }
        if let Some(hint) = self.tangent_hint_world
            && !is_finite3(hint)
        {
            return Err(SdfCollisionError::InvalidConfig {
                reason: "tangent_hint_world must be finite",
            });
        }
        if !(self.armijo_alpha_init.is_finite() && self.armijo_alpha_init > 0.0) {
            return Err(SdfCollisionError::InvalidConfig {
                reason: "armijo_alpha_init must be finite and > 0.0",
            });
        }
        if !(self.armijo_rho.is_finite() && self.armijo_rho > 0.0 && self.armijo_rho < 1.0) {
            return Err(SdfCollisionError::InvalidConfig {
                reason: "armijo_rho must lie strictly in (0.0, 1.0)",
            });
        }
        if !(self.armijo_c.is_finite() && self.armijo_c > 0.0 && self.armijo_c < 1.0) {
            return Err(SdfCollisionError::InvalidConfig {
                reason: "armijo_c must lie strictly in (0.0, 1.0)",
            });
        }
        if !(self.armijo_alpha_min.is_finite() && self.armijo_alpha_min > 0.0) {
            return Err(SdfCollisionError::InvalidConfig {
                reason: "armijo_alpha_min must be finite and > 0.0",
            });
        }
        Ok(())
    }
}

/// Typed refusal returned by [`collide_sdf`] / [`collide_mesh_sdf`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SdfCollisionError {
    /// Pose or shape admission failed.
    Geometry(PrimitiveError),
    /// A configuration parameter failed validation.
    InvalidConfig {
        /// Violated constraint description.
        reason: &'static str,
    },
    /// Two infinite planes have no bounded contact region.
    TwoUnboundedPlanes,
}

impl From<PrimitiveError> for SdfCollisionError {
    fn from(value: PrimitiveError) -> Self {
        Self::Geometry(value)
    }
}

impl fmt::Display for SdfCollisionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Geometry(err) => write!(f, "SDF collision geometry refused: {err}"),
            Self::InvalidConfig { reason } => write!(f, "invalid SDF collision config: {reason}"),
            Self::TwoUnboundedPlanes => {
                write!(
                    f,
                    "SDF collision refused: two unbounded planes have no contact model"
                )
            }
        }
    }
}

impl core::error::Error for SdfCollisionError {}

/// Diagnostic and provenance receipt returned by [`collide_sdf_into`] and
/// [`collide_mesh_sdf_into`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfCollisionReceipt {
    /// Total admitted candidates pushed prior to FPS compaction/reduction.
    pub raw_candidates_seen: usize,
    /// Number of times greedy farthest-point sampling ran (streaming + final).
    pub fps_invocations: usize,
    /// `true` if greedy FPS reduced the candidate count at least once.
    pub fps_reduced: bool,
    /// Final number of contacts written to `out`.
    pub emitted_contacts: usize,
    /// Number of BVH nodes popped (`0` for [`collide_sdf_into`]).
    pub bvh_nodes_visited: usize,
    /// Number of triangles reaching the tetrahedron test (`0` for [`collide_sdf_into`]).
    pub triangles_tested: usize,
    /// Number of triangles pruned by the tetrahedron circumsphere test.
    pub triangles_culled_tetrahedron: usize,
    /// Effective detection threshold `margin + gap` \[m\].
    pub detect_threshold: f64,
    /// Inclusion margin stamped on emitted contacts (`margin`) \[m\].
    pub includemargin: f64,
    /// Authority of emitted contacts (`Estimate` whenever contacts exist;
    /// mirrors `separation.authority` when `emitted_contacts == 0`).
    pub authority: SdfContactAuthority,
    /// Separation certificate when positive separation was proven or estimated.
    pub separation: Option<SdfSeparationCertificate>,
}

/// Snapshot of buffer heap pointers and capacities in [`SdfContactScratch`],
/// allowing safe zero-`unsafe` verification that warm calls do not reallocate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SdfScratchSnapshot {
    candidates_pos: (*const [f64; 3], usize),
    candidates_dist: (*const f64, usize),
    compact_pos: (*const [f64; 3], usize),
    compact_dist: (*const f64, usize),
    selected_indices: (*const usize, usize),
    fps_used: (*const bool, usize),
    fps_min_d2: (*const f64, usize),
    bvh_stack: (*const usize, usize),
}

/// Reusable caller-owned scratch workspace for zero-allocation warm calls to
/// [`collide_sdf_into`] and [`collide_mesh_sdf_into`].
#[derive(Clone, Debug, Default)]
pub struct SdfContactScratch {
    candidates_pos: Vec<[f64; 3]>,
    candidates_dist: Vec<f64>,
    compact_pos: Vec<[f64; 3]>,
    compact_dist: Vec<f64>,
    selected_indices: Vec<usize>,
    fps_used: Vec<bool>,
    fps_min_d2: Vec<f64>,
    bvh_stack: Vec<usize>,
}

impl SdfContactScratch {
    /// Pre-allocate scratch buffers for the given contact ceiling, candidate
    /// pool capacity, and BVH traversal stack depth.
    #[must_use]
    pub fn with_capacity(
        max_contacts_per_pair: usize,
        candidate_capacity: usize,
        bvh_stack_capacity: usize,
    ) -> Self {
        let cap = candidate_capacity
            .max(max_contacts_per_pair.saturating_mul(MIN_CANDIDATE_BUFFER_MULTIPLIER))
            .max(1);
        let retain = max_contacts_per_pair.saturating_mul(2).min(cap).max(1);
        Self {
            candidates_pos: Vec::with_capacity(cap),
            candidates_dist: Vec::with_capacity(cap),
            compact_pos: Vec::with_capacity(retain),
            compact_dist: Vec::with_capacity(retain),
            selected_indices: Vec::with_capacity(retain),
            fps_used: Vec::with_capacity(cap),
            fps_min_d2: Vec::with_capacity(cap),
            bvh_stack: Vec::with_capacity(bvh_stack_capacity),
        }
    }

    /// Capture current buffer base pointers and capacities (safe, zero `unsafe`).
    #[must_use]
    pub fn snapshot(&self) -> SdfScratchSnapshot {
        SdfScratchSnapshot {
            candidates_pos: (self.candidates_pos.as_ptr(), self.candidates_pos.capacity()),
            candidates_dist: (
                self.candidates_dist.as_ptr(),
                self.candidates_dist.capacity(),
            ),
            compact_pos: (self.compact_pos.as_ptr(), self.compact_pos.capacity()),
            compact_dist: (self.compact_dist.as_ptr(), self.compact_dist.capacity()),
            selected_indices: (
                self.selected_indices.as_ptr(),
                self.selected_indices.capacity(),
            ),
            fps_used: (self.fps_used.as_ptr(), self.fps_used.capacity()),
            fps_min_d2: (self.fps_min_d2.as_ptr(), self.fps_min_d2.capacity()),
            bvh_stack: (self.bvh_stack.as_ptr(), self.bvh_stack.capacity()),
        }
    }

    fn prepare(&mut self, max_contacts: usize, candidate_cap: usize, bvh_stack_cap: usize) {
        self.candidates_pos.clear();
        self.candidates_dist.clear();
        self.compact_pos.clear();
        self.compact_dist.clear();
        self.selected_indices.clear();
        self.fps_used.clear();
        self.fps_min_d2.clear();
        self.bvh_stack.clear();

        if self.candidates_pos.capacity() < candidate_cap {
            self.candidates_pos
                .reserve(candidate_cap - self.candidates_pos.len());
        }
        if self.candidates_dist.capacity() < candidate_cap {
            self.candidates_dist
                .reserve(candidate_cap - self.candidates_dist.len());
        }
        let retain = max_contacts.saturating_mul(2).min(candidate_cap).max(1);
        if self.compact_pos.capacity() < retain {
            self.compact_pos.reserve(retain - self.compact_pos.len());
        }
        if self.compact_dist.capacity() < retain {
            self.compact_dist.reserve(retain - self.compact_dist.len());
        }
        if self.selected_indices.capacity() < retain {
            self.selected_indices
                .reserve(retain - self.selected_indices.len());
        }
        if self.fps_used.capacity() < candidate_cap {
            self.fps_used.reserve(candidate_cap - self.fps_used.len());
        }
        if self.fps_min_d2.capacity() < candidate_cap {
            self.fps_min_d2
                .reserve(candidate_cap - self.fps_min_d2.len());
        }
        if self.bvh_stack.capacity() < bvh_stack_cap {
            self.bvh_stack.reserve(bvh_stack_cap - self.bvh_stack.len());
        }
    }

    /// Deduplicates `pos` against buffered candidates within `dedup_r2` (keeping
    /// the deeper one), appends if novel, and compacts via live deterministic
    /// greedy FPS whenever the bounded pool hits `candidate_cap`.
    fn push_candidate(
        &mut self,
        pos: [f64; 3],
        dist: f64,
        dedup_r2: f64,
        candidate_cap: usize,
        retain_on_compact: usize,
        raw_seen: &mut usize,
        fps_invocations: &mut usize,
    ) {
        for (i, existing) in self.candidates_pos.iter_mut().enumerate() {
            if dist2(*existing, pos) <= dedup_r2 {
                if dist < self.candidates_dist[i] {
                    *existing = pos;
                    self.candidates_dist[i] = dist;
                }
                return;
            }
        }
        *raw_seen += 1;
        if self.candidates_pos.len() >= candidate_cap {
            self.compact_fps(retain_on_compact);
            *fps_invocations += 1;
        }
        self.candidates_pos.push(pos);
        self.candidates_dist.push(dist);
    }

    /// Deterministic greedy farthest-point sampling (seeded at deepest contact,
    /// deterministic smallest-index tie-break) keeping `target` candidates.
    fn run_fps_indices(&mut self, target: usize) {
        let n = self.candidates_pos.len();
        self.selected_indices.clear();
        if n == 0 || target == 0 {
            return;
        }
        if n <= target {
            for i in 0..n {
                self.selected_indices.push(i);
            }
            return;
        }

        self.fps_used.clear();
        self.fps_used.resize(n, false);
        self.fps_min_d2.clear();
        self.fps_min_d2.resize(n, f64::INFINITY);

        // Seed 0: deepest contact (minimum signed distance; smallest index breaks ties).
        let mut first = 0usize;
        let mut best_dist = self.candidates_dist[0];
        for i in 1..n {
            if self.candidates_dist[i] < best_dist {
                best_dist = self.candidates_dist[i];
                first = i;
            }
        }
        self.fps_used[first] = true;
        self.selected_indices.push(first);
        let p_first = self.candidates_pos[first];
        for i in 0..n {
            if !self.fps_used[i] {
                self.fps_min_d2[i] = dist2(self.candidates_pos[i], p_first);
            }
        }

        // Subsequent picks: maximize min squared distance to the already-selected set.
        // Exact tie breaks toward deeper signed distance, then smallest index.
        while self.selected_indices.len() < target {
            let mut pick = usize::MAX;
            let mut max_d2 = -1.0f64;
            let mut pick_dist = f64::INFINITY;
            for i in 0..n {
                if self.fps_used[i] {
                    continue;
                }
                let d2 = self.fps_min_d2[i];
                let cd = self.candidates_dist[i];
                if d2 > max_d2 || (d2 == max_d2 && cd < pick_dist) {
                    max_d2 = d2;
                    pick_dist = cd;
                    pick = i;
                }
            }
            if pick == usize::MAX {
                break;
            }
            self.fps_used[pick] = true;
            self.selected_indices.push(pick);
            let p_pick = self.candidates_pos[pick];
            for i in 0..n {
                if !self.fps_used[i] {
                    let d2 = dist2(self.candidates_pos[i], p_pick);
                    if d2 < self.fps_min_d2[i] {
                        self.fps_min_d2[i] = d2;
                    }
                }
            }
        }
    }

    fn compact_fps(&mut self, target: usize) {
        self.run_fps_indices(target);
        self.compact_pos.clear();
        self.compact_dist.clear();
        for &idx in &self.selected_indices {
            self.compact_pos.push(self.candidates_pos[idx]);
            self.compact_dist.push(self.candidates_dist[idx]);
        }
        self.candidates_pos.clear();
        self.candidates_dist.clear();
        self.candidates_pos.extend_from_slice(&self.compact_pos);
        self.candidates_dist.extend_from_slice(&self.compact_dist);
    }
}

// ---------------------------------------------------------------------------
// Public narrowphase entry points
// ---------------------------------------------------------------------------

/// Convenience allocating wrapper around [`collide_sdf_into`] (`mjc_SDF`).
pub fn collide_sdf(
    a: &PosedSdf<'_>,
    b: &PosedSdf<'_>,
    config: &SdfCollisionConfig,
) -> Result<(Vec<SdfContact>, SdfCollisionReceipt), SdfCollisionError> {
    config.validate()?;
    let mut scratch = SdfContactScratch::with_capacity(
        config.max_contacts_per_pair,
        config.effective_candidate_capacity(),
        0,
    );
    let mut out = Vec::with_capacity(config.max_contacts_per_pair);
    let receipt = collide_sdf_into(a, b, config, &mut scratch, &mut out)?;
    Ok((out, receipt))
}

/// General SDF-vs-SDF / SDF-vs-primitive narrowphase (`mjc_SDF`) with caller
/// scratch buffers for zero heap allocations on warm calls.
///
/// Emitted contact normals point from `a` toward `b`.
pub fn collide_sdf_into(
    a: &PosedSdf<'_>,
    b: &PosedSdf<'_>,
    config: &SdfCollisionConfig,
    scratch: &mut SdfContactScratch,
    out: &mut Vec<SdfContact>,
) -> Result<SdfCollisionReceipt, SdfCollisionError> {
    config.validate()?;
    a.geometry().validate()?;
    a.pose().validate()?;
    b.geometry().validate()?;
    b.pose().validate()?;

    let a_is_plane = matches!(a.geometry(), SdfGeometry::Primitive(ColliderShape::Plane));
    let b_is_plane = matches!(b.geometry(), SdfGeometry::Primitive(ColliderShape::Plane));
    if a_is_plane && b_is_plane {
        return Err(SdfCollisionError::TwoUnboundedPlanes);
    }

    let detect_threshold = config.detect_threshold();
    let candidate_cap = config.effective_candidate_capacity();
    let retain_on_compact = config
        .max_contacts_per_pair
        .saturating_mul(2)
        .min(candidate_cap.saturating_sub(1).max(1))
        .max(1);

    scratch.prepare(config.max_contacts_per_pair, candidate_cap, 0);
    out.clear();
    if out.capacity() < config.max_contacts_per_pair {
        out.reserve(config.max_contacts_per_pair - out.len());
    }

    let comp = CompositeSdf::new(*a, *b);
    let mut raw_seen = 0usize;
    let mut fps_invocations = 0usize;
    let mut best_observed_dist = f64::INFINITY;
    let mut best_normal_hint: Option<[f64; 3]> = None;

    if let Some((box_lo, box_hi)) = search_box_in_first_frame(a, b, detect_threshold) {
        let span = sub3(box_hi, box_lo);
        let dedup_r = scale_relative_dedup_radius(
            config.dedup_distance,
            posed_sdf_bounding_radius(a),
            posed_sdf_bounding_radius(b),
        );
        let dedup_r2 = dedup_r * dedup_r;

        // Tolerance on max(A, B) after the 1 Intersection refinement step:
        // exact <= 0 when detect_threshold == 0 (rejects inexact false positives),
        // and <= 0.75 * detect_threshold when speculative margin + gap > 0.
        let intersection_cap = if detect_threshold > 0.0 {
            0.75 * detect_threshold
        } else {
            0.0
        };

        for seed in 1..=config.sdf_init_points {
            let mut x = [
                box_lo[0] + halton(seed, 2) * span[0],
                box_lo[1] + halton(seed, 3) * span[1],
                box_lo[2] + halton(seed, 5) * span[2],
            ];

            // Phase 1: Armijo backtracking gradient descent on Collision = A + B + |max(A, B)|.
            let obj = step_gradient(
                &comp,
                CompositeSdfOp::Collision,
                &mut x,
                config.sdf_iterations,
                config,
            );
            if !obj.is_finite() {
                continue;
            }

            // Phase 2: 1 refinement step on Intersection = max(A, B) to reject false positives.
            let inter = step_gradient(&comp, CompositeSdfOp::Intersection, &mut x, 1, config);
            if !inter.is_finite() {
                continue;
            }

            let (da_smooth, db_smooth) = comp.pair_distances(x);
            let (da_exact, db_exact) = comp.pair_distances_exact_box(x);
            let full_dist = da_exact + db_exact;

            if full_dist < best_observed_dist {
                best_observed_dist = full_dist;
                best_normal_hint = Some(comp.midsurface_normal_world_exact_box(x));
            }

            // Reject non-admissible points & inexact-SDF false positives.
            if da_smooth.max(db_smooth) > intersection_cap {
                continue;
            }
            if da_exact.max(db_exact) > intersection_cap {
                continue;
            }
            if full_dist > detect_threshold {
                continue;
            }

            scratch.push_candidate(
                x,
                full_dist,
                dedup_r2,
                candidate_cap,
                retain_on_compact,
                &mut raw_seen,
                &mut fps_invocations,
            );
        }
    }

    if scratch.candidates_pos.len() > config.max_contacts_per_pair {
        scratch.run_fps_indices(config.max_contacts_per_pair);
        fps_invocations += 1;
    } else {
        scratch.run_fps_indices(scratch.candidates_pos.len());
    }

    for &idx in &scratch.selected_indices {
        let x_local = scratch.candidates_pos[idx];
        let (da_exact, db_exact) = comp.pair_distances_exact_box(x_local);
        let distance = da_exact + db_exact;
        let normal_world = comp.midsurface_normal_world_exact_box(x_local);
        let [normal, tangent1, tangent2] =
            build_frame_safe(normal_world, config.tangent_hint_world);
        // Project x onto the exact midpoint between witness_1 (on A) and witness_2 (on B).
        let x_world = a.pose().transform_point(x_local);
        let position = add_scaled3(x_world, normal, 0.5 * (db_exact - da_exact));
        out.push(SdfContact {
            position,
            normal,
            tangent1,
            tangent2,
            distance,
            includemargin: config.margin,
            authority: SdfContactAuthority::Estimate,
        });
    }

    // Sort emitted contacts deterministically: deepest first, then world position total_cmp.
    out.sort_by(|lhs, rhs| {
        lhs.distance
            .total_cmp(&rhs.distance)
            .then_with(|| lhs.position[0].total_cmp(&rhs.position[0]))
            .then_with(|| lhs.position[1].total_cmp(&rhs.position[1]))
            .then_with(|| lhs.position[2].total_cmp(&rhs.position[2]))
    });

    let separation = compute_separation_certificate(a, b, best_normal_hint, best_observed_dist);
    let authority = if !out.is_empty() {
        SdfContactAuthority::Estimate
    } else if let Some(cert) = separation {
        cert.authority
    } else {
        SdfContactAuthority::Estimate
    };

    Ok(SdfCollisionReceipt {
        raw_candidates_seen: raw_seen,
        fps_invocations,
        fps_reduced: fps_invocations > 0,
        emitted_contacts: out.len(),
        bvh_nodes_visited: 0,
        triangles_tested: 0,
        triangles_culled_tetrahedron: 0,
        detect_threshold,
        includemargin: config.margin,
        authority,
        separation,
    })
}

/// Convenience allocating wrapper around [`collide_mesh_sdf_into`] (`mjc_MeshSDF`).
pub fn collide_mesh_sdf(
    mesh: &TriangleBvh,
    mesh_pose: &ColliderPose,
    sdf: &PosedSdf<'_>,
    config: &SdfCollisionConfig,
) -> Result<(Vec<SdfContact>, SdfCollisionReceipt), SdfCollisionError> {
    config.validate()?;
    let mut scratch = SdfContactScratch::with_capacity(
        config.max_contacts_per_pair,
        config.effective_candidate_capacity(),
        mesh.nodes().len().min(128),
    );
    let mut out = Vec::with_capacity(config.max_contacts_per_pair);
    let receipt = collide_mesh_sdf_into(mesh, mesh_pose, sdf, config, &mut scratch, &mut out)?;
    Ok((out, receipt))
}

/// Triangle-mesh BVH vs SDF narrowphase (`mjc_MeshSDF`) with caller scratch
/// buffers for zero heap allocations on warm calls.
///
/// Treats the triangle mesh as shape A and `sdf` as shape B, so emitted contact
/// normals point from the mesh toward the SDF (`-normalize(grad_sdf)` in world
/// coordinates). Fixes both MuJoCo 4.1.1 bugs: live deterministic greedy FPS
/// over a bounded candidate buffer (`>= 4 * max_contacts_per_pair`) and uniform
/// additive `margin + gap` admission through BVH circumsphere pruning,
/// tetrahedron circumsphere pruning, and candidate acceptance.
pub fn collide_mesh_sdf_into(
    mesh: &TriangleBvh,
    mesh_pose: &ColliderPose,
    sdf: &PosedSdf<'_>,
    config: &SdfCollisionConfig,
    scratch: &mut SdfContactScratch,
    out: &mut Vec<SdfContact>,
) -> Result<SdfCollisionReceipt, SdfCollisionError> {
    config.validate()?;
    mesh_pose.validate()?;
    sdf.geometry().validate()?;
    sdf.pose().validate()?;

    let detect_threshold = config.detect_threshold();
    let candidate_cap = config.effective_candidate_capacity();
    let retain_on_compact = config
        .max_contacts_per_pair
        .saturating_mul(2)
        .min(candidate_cap.saturating_sub(1).max(1))
        .max(1);
    let bvh_stack_cap = mesh.nodes().len().min(128).max(1);

    scratch.prepare(config.max_contacts_per_pair, candidate_cap, bvh_stack_cap);
    out.clear();
    if out.capacity() < config.max_contacts_per_pair {
        out.reserve(config.max_contacts_per_pair - out.len());
    }

    let sdf_from_mesh = sdf.pose().inverse().compose(mesh_pose);
    let nodes = mesh.nodes();
    let verts = mesh.vertices();
    let tris = mesh.triangles();
    let ordered = mesh.ordered_triangles();
    let mesh_r = nodes.first().map_or(f64::INFINITY, |n| n.radius);
    let dedup_r = scale_relative_dedup_radius(
        config.dedup_distance,
        mesh_r,
        posed_sdf_bounding_radius(sdf),
    );
    let dedup_r2 = dedup_r * dedup_r;

    let mut bvh_nodes_visited = 0usize;
    let mut triangles_tested = 0usize;
    let mut triangles_culled_tetrahedron = 0usize;
    let mut raw_seen = 0usize;
    let mut fps_invocations = 0usize;
    let mut best_mesh_dist = f64::INFINITY;

    if !nodes.is_empty() {
        scratch.bvh_stack.push(0);
    }

    while let Some(node_idx) = scratch.bvh_stack.pop() {
        bvh_nodes_visited += 1;
        let node = nodes[node_idx];

        // Circumsphere pruning with additive margin + gap (fixes MuJoCo bug #2).
        let center_in_sdf = sdf_from_mesh.transform_point(node.center);
        let d_center = sdf.geometry().distance_local(center_in_sdf);
        if d_center > node.radius + detect_threshold {
            let lb_node = d_center - node.radius;
            if lb_node < best_mesh_dist {
                best_mesh_dist = lb_node;
            }
            continue;
        }

        if node.is_leaf() {
            for &ti in &ordered[node.start..node.start + node.count] {
                triangles_tested += 1;
                let [i0, i1, i2] = tris[ti];
                let tri_in_sdf = [
                    sdf_from_mesh.transform_point(verts[i0]),
                    sdf_from_mesh.transform_point(verts[i1]),
                    sdf_from_mesh.transform_point(verts[i2]),
                ];

                if !triangle_intersect_sdf(tri_in_sdf, sdf.geometry(), detect_threshold) {
                    triangles_culled_tetrahedron += 1;
                    continue;
                }

                sample_triangle_against_sdf(
                    tri_in_sdf,
                    sdf.geometry(),
                    config,
                    detect_threshold,
                    dedup_r2,
                    candidate_cap,
                    retain_on_compact,
                    scratch,
                    &mut raw_seen,
                    &mut fps_invocations,
                    &mut best_mesh_dist,
                );
            }
        } else {
            // Push right then left so traversal visits left before right deterministically.
            scratch.bvh_stack.push(node.right);
            scratch.bvh_stack.push(node.left);
        }
    }

    finalize_surface_contacts(
        scratch,
        config,
        sdf.pose(),
        |x_in_sdf| sdf.geometry().gradient_local_exact_box(x_in_sdf),
        &mut fps_invocations,
        out,
    );

    // Rigorous separation lower bound if the SDF is an exact exterior distance chart
    // and the root mesh bounding sphere clears it strictly.
    let separation = if !nodes.is_empty() && sdf.geometry().is_exact_exterior_distance() {
        let root = nodes[0];
        let c_in_sdf = sdf_from_mesh.transform_point(root.center);
        let d_root = sdf.geometry().distance_local(c_in_sdf);
        let scale_m = c_in_sdf[0]
            .abs()
            .max(c_in_sdf[1].abs())
            .max(c_in_sdf[2].abs())
            + root.radius
            + 1.0;
        let slack = (scale_m * SEPARATION_SLACK_FACTOR).next_up();
        let lb = d_root - root.radius - slack;
        if lb > 0.0 {
            Some(SdfSeparationCertificate {
                lower_bound_m: lb,
                authority: SdfContactAuthority::Verified,
            })
        } else if out.is_empty() && best_mesh_dist.is_finite() && best_mesh_dist > 0.0 {
            Some(SdfSeparationCertificate {
                lower_bound_m: best_mesh_dist,
                authority: SdfContactAuthority::Estimate,
            })
        } else {
            None
        }
    } else if out.is_empty() && best_mesh_dist.is_finite() && best_mesh_dist > 0.0 {
        Some(SdfSeparationCertificate {
            lower_bound_m: best_mesh_dist,
            authority: SdfContactAuthority::Estimate,
        })
    } else {
        None
    };

    let authority = if !out.is_empty() {
        SdfContactAuthority::Estimate
    } else if let Some(cert) = separation {
        cert.authority
    } else {
        SdfContactAuthority::Estimate
    };

    Ok(SdfCollisionReceipt {
        raw_candidates_seen: raw_seen,
        fps_invocations,
        fps_reduced: fps_invocations > 0,
        emitted_contacts: out.len(),
        bvh_nodes_visited,
        triangles_tested,
        triangles_culled_tetrahedron,
        detect_threshold,
        includemargin: config.margin,
        authority,
        separation,
    })
}

/// Exact 1-Lipschitz Euclidean signed distance (`< 0` interior, `> 0` exterior)
/// and outward unit gradient for a [`ConvexHull`] in hull-local coordinates.
///
/// Inside or on the boundary of the hull, the exact signed distance equals the
/// maximum signed half-space distance across all outward-oriented hull
/// triangles (`<= 0`) with the corresponding face normal. Strictly outside, the
/// exact distance equals the minimum Euclidean distance over all hull triangles
/// via [`closest_point_on_triangle`].
#[must_use]
pub fn hull_signed_distance_and_gradient(hull: &ConvexHull, local_p: [f64; 3]) -> (f64, [f64; 3]) {
    let verts = hull.vertices();
    let tris = hull.triangles();
    let mut max_plane_d = f64::NEG_INFINITY;
    let mut best_plane_n = [1.0, 0.0, 0.0];

    for &[i0, i1, i2] in tris {
        let v0 = verts[i0 as usize];
        let v1 = verts[i1 as usize];
        let v2 = verts[i2 as usize];
        let (n_tri, nlen) = normalize_or_unit_x(cross3(sub3(v1, v0), sub3(v2, v0)));
        if nlen < SDF_MIN_VAL {
            continue;
        }
        let plane_d = dot3(n_tri, sub3(local_p, v0));
        if plane_d > max_plane_d {
            max_plane_d = plane_d;
            best_plane_n = n_tri;
        }
    }

    if max_plane_d <= 0.0 {
        return (max_plane_d, best_plane_n);
    }

    let mut best_d2 = f64::INFINITY;
    let mut best_q = verts[0];
    for &[i0, i1, i2] in tris {
        let (q, _, _) = closest_point_on_triangle(
            local_p,
            verts[i0 as usize],
            verts[i1 as usize],
            verts[i2 as usize],
        );
        let d2 = dist2(local_p, q);
        if d2 < best_d2 {
            best_d2 = d2;
            best_q = q;
        }
    }

    let dist = best_d2.sqrt();
    let (grad, glen) = normalize_or_unit_x(sub3(local_p, best_q));
    let outward = if glen >= SDF_MIN_VAL {
        grad
    } else {
        best_plane_n
    };
    (dist, outward)
}

/// Convenience allocating wrapper around [`collide_hull_sdf_into`].
pub fn collide_hull_sdf(
    hull: &ConvexHull,
    hull_pose: &ColliderPose,
    sdf: &PosedSdf<'_>,
    config: &SdfCollisionConfig,
) -> Result<(Vec<SdfContact>, SdfCollisionReceipt), SdfCollisionError> {
    config.validate()?;
    let mut scratch = SdfContactScratch::with_capacity(
        config.max_contacts_per_pair,
        config.effective_candidate_capacity(),
        0,
    );
    let mut out = Vec::with_capacity(config.max_contacts_per_pair);
    let receipt = collide_hull_sdf_into(hull, hull_pose, sdf, config, &mut scratch, &mut out)?;
    Ok((out, receipt))
}

/// Convex-hull polytope (shape A) vs SDF (shape B) narrowphase with caller
/// scratch buffers for zero heap allocations on warm calls.
///
/// Emitted contact normals point from `hull` (A) toward `sdf` (B). Evaluates
/// all hull vertices directly (preserving exact flat-face resting corners and
/// sharp edge contacts) and traverses hull triangles with tetrahedron
/// circumsphere pruning, SDF anchor projections, and Halton-seeded Frank-Wolfe.
pub fn collide_hull_sdf_into(
    hull: &ConvexHull,
    hull_pose: &ColliderPose,
    sdf: &PosedSdf<'_>,
    config: &SdfCollisionConfig,
    scratch: &mut SdfContactScratch,
    out: &mut Vec<SdfContact>,
) -> Result<SdfCollisionReceipt, SdfCollisionError> {
    config.validate()?;
    hull_pose.validate()?;
    sdf.geometry().validate()?;
    sdf.pose().validate()?;

    let detect_threshold = config.detect_threshold();
    let candidate_cap = config.effective_candidate_capacity();
    let retain_on_compact = config
        .max_contacts_per_pair
        .saturating_mul(2)
        .min(candidate_cap.saturating_sub(1).max(1))
        .max(1);

    scratch.prepare(config.max_contacts_per_pair, candidate_cap, 0);
    out.clear();
    if out.capacity() < config.max_contacts_per_pair {
        out.reserve(config.max_contacts_per_pair - out.len());
    }

    let sdf_from_hull = sdf.pose().inverse().compose(hull_pose);
    let dedup_r = config.dedup_distance.max(SDF_MIN_VAL);
    let dedup_r2 = dedup_r * dedup_r;

    let mut triangles_tested = 0usize;
    let mut triangles_culled_tetrahedron = 0usize;
    let mut raw_seen = 0usize;
    let mut fps_invocations = 0usize;
    let mut best_dist = f64::INFINITY;

    // `ConvexHull::bounding_radius()` is the radius about the hull local origin `[0, 0, 0]`.
    // For exact 1-Lipschitz exterior SDF charts, origin bounding-sphere pruning is rigorous;
    // for non-exact charts (`Ellipsoid`, `Bolt`/`Nut`/`InvoluteGear`, `Octree`), prune only via
    // exact conservative AABB disjointness in the hull frame so steep threads/teeth never false-cull.
    let origin_in_sdf = sdf_from_hull.position;
    let r_hull = hull.bounding_radius();
    let d_origin = sdf.geometry().distance_local(origin_in_sdf);
    let pruned_by_bounds = if sdf.geometry().is_exact_exterior_distance() {
        if d_origin > r_hull + detect_threshold {
            let lb = d_origin - r_hull;
            if lb < best_dist {
                best_dist = lb;
            }
            true
        } else {
            false
        }
    } else if let Some((sdf_lo, sdf_hi)) = sdf.aabb_in_frame(hull_pose) {
        let mut h_lo = [f64::INFINITY; 3];
        let mut h_hi = [f64::NEG_INFINITY; 3];
        for &v in hull.vertices() {
            for k in 0..3 {
                h_lo[k] = h_lo[k].min(v[k]);
                h_hi[k] = h_hi[k].max(v[k]);
            }
        }
        let dx = (sdf_lo[0] - h_hi[0]).max(h_lo[0] - sdf_hi[0]).max(0.0);
        let dy = (sdf_lo[1] - h_hi[1]).max(h_lo[1] - sdf_hi[1]).max(0.0);
        let dz = (sdf_lo[2] - h_hi[2]).max(h_lo[2] - sdf_hi[2]).max(0.0);
        let box_gap = (dx * dx + dy * dy + dz * dz).sqrt();
        if box_gap > detect_threshold {
            if box_gap < best_dist {
                best_dist = box_gap;
            }
            true
        } else {
            false
        }
    } else {
        false
    };
    if !pruned_by_bounds {
        let verts = hull.vertices();
        for &v in verts {
            let p_in_sdf = sdf_from_hull.transform_point(v);
            let depth = sdf.geometry().distance_local_exact_box(p_in_sdf);
            if depth < best_dist {
                best_dist = depth;
            }
            if depth <= detect_threshold {
                scratch.push_candidate(
                    p_in_sdf,
                    depth,
                    dedup_r2,
                    candidate_cap,
                    retain_on_compact,
                    &mut raw_seen,
                    &mut fps_invocations,
                );
            }
        }

        for &[i0, i1, i2] in hull.triangles() {
            triangles_tested += 1;
            let tri_in_sdf = [
                sdf_from_hull.transform_point(verts[i0 as usize]),
                sdf_from_hull.transform_point(verts[i1 as usize]),
                sdf_from_hull.transform_point(verts[i2 as usize]),
            ];
            if !triangle_intersect_sdf(tri_in_sdf, sdf.geometry(), detect_threshold) {
                triangles_culled_tetrahedron += 1;
                continue;
            }
            sample_triangle_against_sdf(
                tri_in_sdf,
                sdf.geometry(),
                config,
                detect_threshold,
                dedup_r2,
                candidate_cap,
                retain_on_compact,
                scratch,
                &mut raw_seen,
                &mut fps_invocations,
                &mut best_dist,
            );
        }
    }

    finalize_surface_contacts(
        scratch,
        config,
        sdf.pose(),
        |x_in_sdf| sdf.geometry().gradient_local_exact_box(x_in_sdf),
        &mut fps_invocations,
        out,
    );

    let separation = if sdf.geometry().is_exact_exterior_distance() {
        let scale_m = origin_in_sdf[0]
            .abs()
            .max(origin_in_sdf[1].abs())
            .max(origin_in_sdf[2].abs())
            + r_hull
            + 1.0;
        let slack = (scale_m * SEPARATION_SLACK_FACTOR).next_up();
        let lb = d_origin - r_hull - slack;
        if lb > 0.0 {
            Some(SdfSeparationCertificate {
                lower_bound_m: lb,
                authority: SdfContactAuthority::Verified,
            })
        } else if out.is_empty() && best_dist.is_finite() && best_dist > 0.0 {
            Some(SdfSeparationCertificate {
                lower_bound_m: best_dist,
                authority: SdfContactAuthority::Estimate,
            })
        } else {
            None
        }
    } else if out.is_empty() && best_dist.is_finite() && best_dist > 0.0 {
        Some(SdfSeparationCertificate {
            lower_bound_m: best_dist,
            authority: SdfContactAuthority::Estimate,
        })
    } else {
        None
    };

    let authority = if !out.is_empty() {
        SdfContactAuthority::Estimate
    } else if let Some(cert) = separation {
        cert.authority
    } else {
        SdfContactAuthority::Estimate
    };

    Ok(SdfCollisionReceipt {
        raw_candidates_seen: raw_seen,
        fps_invocations,
        fps_reduced: fps_invocations > 0,
        emitted_contacts: out.len(),
        bvh_nodes_visited: 0,
        triangles_tested,
        triangles_culled_tetrahedron,
        detect_threshold,
        includemargin: config.margin,
        authority,
        separation,
    })
}

/// Convenience allocating wrapper around [`collide_mesh_hull_into`].
pub fn collide_mesh_hull(
    mesh: &TriangleBvh,
    mesh_pose: &ColliderPose,
    hull: &ConvexHull,
    hull_pose: &ColliderPose,
    config: &SdfCollisionConfig,
) -> Result<(Vec<SdfContact>, SdfCollisionReceipt), SdfCollisionError> {
    config.validate()?;
    let mut scratch = SdfContactScratch::with_capacity(
        config.max_contacts_per_pair,
        config.effective_candidate_capacity(),
        mesh.nodes().len().min(128),
    );
    let mut out = Vec::with_capacity(config.max_contacts_per_pair);
    let receipt = collide_mesh_hull_into(
        mesh,
        mesh_pose,
        hull,
        hull_pose,
        config,
        &mut scratch,
        &mut out,
    )?;
    Ok((out, receipt))
}

/// Triangle-mesh BVH (shape A) vs [`ConvexHull`] (shape B) narrowphase with
/// caller scratch buffers for zero heap allocations on warm calls.
///
/// Uses [`hull_signed_distance_and_gradient`] (exact 1-Lipschitz Euclidean SDF
/// of `hull`) with BVH circumsphere pruning, tetrahedron circumsphere pruning,
/// Halton-seeded Frank-Wolfe, and hull-vertex triangle projection + flat-face
/// inset so convex hulls rest stably on large concave mesh triangles without
/// pass-through or single-point tipping. Normals point from `mesh` (A) toward
/// `hull` (B).
pub fn collide_mesh_hull_into(
    mesh: &TriangleBvh,
    mesh_pose: &ColliderPose,
    hull: &ConvexHull,
    hull_pose: &ColliderPose,
    config: &SdfCollisionConfig,
    scratch: &mut SdfContactScratch,
    out: &mut Vec<SdfContact>,
) -> Result<SdfCollisionReceipt, SdfCollisionError> {
    config.validate()?;
    mesh_pose.validate()?;
    hull_pose.validate()?;

    let detect_threshold = config.detect_threshold();
    let candidate_cap = config.effective_candidate_capacity();
    let retain_on_compact = config
        .max_contacts_per_pair
        .saturating_mul(2)
        .min(candidate_cap.saturating_sub(1).max(1))
        .max(1);
    let bvh_stack_cap = mesh.nodes().len().min(128).max(1);

    scratch.prepare(config.max_contacts_per_pair, candidate_cap, bvh_stack_cap);
    out.clear();
    if out.capacity() < config.max_contacts_per_pair {
        out.reserve(config.max_contacts_per_pair - out.len());
    }

    let hull_from_mesh = hull_pose.inverse().compose(mesh_pose);
    let nodes = mesh.nodes();
    let verts = mesh.vertices();
    let tris = mesh.triangles();
    let ordered = mesh.ordered_triangles();
    let mesh_r = nodes.first().map_or(f64::INFINITY, |n| n.radius);
    let dedup_r = scale_relative_dedup_radius(config.dedup_distance, mesh_r, f64::INFINITY);
    let dedup_r2 = dedup_r * dedup_r;

    let mut bvh_nodes_visited = 0usize;
    let mut triangles_tested = 0usize;
    let mut triangles_culled_tetrahedron = 0usize;
    let mut raw_seen = 0usize;
    let mut fps_invocations = 0usize;
    let mut best_mesh_dist = f64::INFINITY;

    if !nodes.is_empty() {
        scratch.bvh_stack.push(0);
    }

    while let Some(node_idx) = scratch.bvh_stack.pop() {
        bvh_nodes_visited += 1;
        let node = nodes[node_idx];

        let center_in_hull = hull_from_mesh.transform_point(node.center);
        let (d_center, _) = hull_signed_distance_and_gradient(hull, center_in_hull);
        if d_center > node.radius + detect_threshold {
            let lb_node = d_center - node.radius;
            if lb_node < best_mesh_dist {
                best_mesh_dist = lb_node;
            }
            continue;
        }

        if node.is_leaf() {
            for &ti in &ordered[node.start..node.start + node.count] {
                triangles_tested += 1;
                let [i0, i1, i2] = tris[ti];
                let tri_in_hull = [
                    hull_from_mesh.transform_point(verts[i0]),
                    hull_from_mesh.transform_point(verts[i1]),
                    hull_from_mesh.transform_point(verts[i2]),
                ];

                if !triangle_intersect_dist_fn(
                    tri_in_hull,
                    |p| hull_signed_distance_and_gradient(hull, p).0,
                    detect_threshold,
                ) {
                    triangles_culled_tetrahedron += 1;
                    continue;
                }

                let mut best_tri_d = f64::INFINITY;
                let mut best_tri_x = tri_in_hull[0];
                let eval_pt = |x: [f64; 3],
                               scratch: &mut SdfContactScratch,
                               raw_seen: &mut usize,
                               fps_invocations: &mut usize,
                               best_mesh_dist: &mut f64,
                               best_tri_d: &mut f64,
                               best_tri_x: &mut [f64; 3]| {
                    let (depth, _) = hull_signed_distance_and_gradient(hull, x);
                    if depth < *best_mesh_dist {
                        *best_mesh_dist = depth;
                    }
                    if depth < *best_tri_d {
                        *best_tri_d = depth;
                        *best_tri_x = x;
                    }
                    if depth <= detect_threshold {
                        scratch.push_candidate(
                            x,
                            depth,
                            dedup_r2,
                            candidate_cap,
                            retain_on_compact,
                            raw_seen,
                            fps_invocations,
                        );
                    }
                };

                // 1. Triangle vertices directly.
                for &v in &tri_in_hull {
                    eval_pt(
                        v,
                        scratch,
                        &mut raw_seen,
                        &mut fps_invocations,
                        &mut best_mesh_dist,
                        &mut best_tri_d,
                        &mut best_tri_x,
                    );
                }

                // 2. Projection of hull interior centroid onto triangle (direct + Frank-Wolfe).
                let (q_c, _, _) = closest_point_on_triangle(
                    hull.center(),
                    tri_in_hull[0],
                    tri_in_hull[1],
                    tri_in_hull[2],
                );
                eval_pt(
                    q_c,
                    scratch,
                    &mut raw_seen,
                    &mut fps_invocations,
                    &mut best_mesh_dist,
                    &mut best_tri_d,
                    &mut best_tri_x,
                );
                let mut x_c_fw = q_c;
                step_frank_wolfe_fn(
                    tri_in_hull,
                    |p| hull_signed_distance_and_gradient(hull, p).1,
                    &mut x_c_fw,
                    config.sdf_iterations,
                );
                eval_pt(
                    x_c_fw,
                    scratch,
                    &mut raw_seen,
                    &mut fps_invocations,
                    &mut best_mesh_dist,
                    &mut best_tri_d,
                    &mut best_tri_x,
                );

                // 3. Halton-seeded Frank-Wolfe over the triangle (captures edge-edge minima).
                for seed in 1..=config.mesh_init_points_per_triangle {
                    let mut u = halton(seed, 2);
                    let mut v = halton(seed, 3);
                    if u + v > 1.0 {
                        u = 1.0 - u;
                        v = 1.0 - v;
                    }
                    let w = 1.0 - u - v;
                    let mut x = add3(
                        add3(scale3(tri_in_hull[0], w), scale3(tri_in_hull[1], u)),
                        scale3(tri_in_hull[2], v),
                    );
                    step_frank_wolfe_fn(
                        tri_in_hull,
                        |p| hull_signed_distance_and_gradient(hull, p).1,
                        &mut x,
                        config.sdf_iterations,
                    );
                    eval_pt(
                        x,
                        scratch,
                        &mut raw_seen,
                        &mut fps_invocations,
                        &mut best_mesh_dist,
                        &mut best_tri_d,
                        &mut best_tri_x,
                    );
                }

                // 4. Project every hull vertex onto the triangle (exact separated witness +
                //    flat-face inset manifold when penetrating/touching; suppresses phantom
                //    zero-depth side-wall normals on flat faces).
                for &hv in hull.vertices() {
                    let (q_v, _, _) = closest_point_on_triangle(
                        hv,
                        tri_in_hull[0],
                        tri_in_hull[1],
                        tri_in_hull[2],
                    );
                    let (d_v, _) = hull_signed_distance_and_gradient(hull, q_v);
                    let mut chosen_x = q_v;
                    let mut chosen_d = d_v;
                    if best_tri_d <= 0.0 {
                        let delta = sub3(best_tri_x, q_v);
                        let len = dot3(delta, delta).sqrt();
                        if len > SDF_MIN_VAL {
                            let inset = (1.5 * (-best_tri_d)).max(1.0e-5 * len);
                            let t1 = (inset / len).min(0.45);
                            let q1 = add_scaled3(q_v, delta, t1);
                            let (d1, _) = hull_signed_distance_and_gradient(hull, q1);
                            if d1 <= chosen_d + 1.0e-12 {
                                chosen_x = q1;
                                chosen_d = d1;
                            }
                            if chosen_d > best_tri_d + 1.0e-6 {
                                let t2 = (0.5 * (t1 + 1.0)).min(0.65);
                                let q2 = add_scaled3(q_v, delta, t2);
                                let (d2, _) = hull_signed_distance_and_gradient(hull, q2);
                                if d2 < chosen_d - 1.0e-9 {
                                    chosen_x = q2;
                                }
                            }
                        }
                    }
                    eval_pt(
                        chosen_x,
                        scratch,
                        &mut raw_seen,
                        &mut fps_invocations,
                        &mut best_mesh_dist,
                        &mut best_tri_d,
                        &mut best_tri_x,
                    );
                }
            }
        } else {
            scratch.bvh_stack.push(node.right);
            scratch.bvh_stack.push(node.left);
        }
    }

    finalize_surface_contacts(
        scratch,
        config,
        hull_pose,
        |x_in_hull| hull_signed_distance_and_gradient(hull, x_in_hull).1,
        &mut fps_invocations,
        out,
    );

    let separation = if !nodes.is_empty() {
        let root = nodes[0];
        let c_in_hull = hull_from_mesh.transform_point(root.center);
        let (d_root, _) = hull_signed_distance_and_gradient(hull, c_in_hull);
        let scale_m = c_in_hull[0]
            .abs()
            .max(c_in_hull[1].abs())
            .max(c_in_hull[2].abs())
            + root.radius
            + 1.0;
        let slack = (scale_m * SEPARATION_SLACK_FACTOR).next_up();
        let lb = d_root - root.radius - slack;
        if lb > 0.0 {
            Some(SdfSeparationCertificate {
                lower_bound_m: lb,
                authority: SdfContactAuthority::Verified,
            })
        } else if out.is_empty() && best_mesh_dist.is_finite() && best_mesh_dist > 0.0 {
            Some(SdfSeparationCertificate {
                lower_bound_m: best_mesh_dist,
                authority: SdfContactAuthority::Estimate,
            })
        } else {
            None
        }
    } else if out.is_empty() && best_mesh_dist.is_finite() && best_mesh_dist > 0.0 {
        Some(SdfSeparationCertificate {
            lower_bound_m: best_mesh_dist,
            authority: SdfContactAuthority::Estimate,
        })
    } else {
        None
    };

    let authority = if !out.is_empty() {
        SdfContactAuthority::Estimate
    } else if let Some(cert) = separation {
        cert.authority
    } else {
        SdfContactAuthority::Estimate
    };

    Ok(SdfCollisionReceipt {
        raw_candidates_seen: raw_seen,
        fps_invocations,
        fps_reduced: fps_invocations > 0,
        emitted_contacts: out.len(),
        bvh_nodes_visited,
        triangles_tested,
        triangles_culled_tetrahedron,
        detect_threshold,
        includemargin: config.margin,
        authority,
        separation,
    })
}

/// Convenience allocating wrapper around [`collide_heightfield_sdf_into`].
pub fn collide_heightfield_sdf(
    chart: &HeightFieldChart,
    hf_pose: &ColliderPose,
    sdf: &PosedSdf<'_>,
    config: &SdfCollisionConfig,
) -> Result<(Vec<SdfContact>, SdfCollisionReceipt), SdfCollisionError> {
    config.validate()?;
    let mut scratch = SdfContactScratch::with_capacity(
        config.max_contacts_per_pair,
        config.effective_candidate_capacity(),
        0,
    );
    let mut out = Vec::with_capacity(config.max_contacts_per_pair);
    let receipt =
        collide_heightfield_sdf_into(chart, hf_pose, sdf, config, &mut scratch, &mut out)?;
    Ok((out, receipt))
}

/// Heightfield terrain chart (shape A) vs SDF (shape B) narrowphase with
/// caller scratch buffers for zero heap allocations on warm calls.
///
/// Extracts the tight overlapping heightfield subgrid from `sdf.aabb_in_frame`,
/// prunes empty subtrees with the 2x2 min/max elevation pyramid and 2-bit
/// `zmin` mask, applies tetrahedron circumsphere culling, and emits smooth
/// SDF-gradient normals pointing from `chart` (A) toward `sdf` (B) (free of
/// internal-edge ghost catches).
pub fn collide_heightfield_sdf_into(
    chart: &HeightFieldChart,
    hf_pose: &ColliderPose,
    sdf: &PosedSdf<'_>,
    config: &SdfCollisionConfig,
    scratch: &mut SdfContactScratch,
    out: &mut Vec<SdfContact>,
) -> Result<SdfCollisionReceipt, SdfCollisionError> {
    config.validate()?;
    hf_pose.validate()?;
    sdf.geometry().validate()?;
    sdf.pose().validate()?;

    let detect_threshold = config.detect_threshold();
    let candidate_cap = config.effective_candidate_capacity();
    let retain_on_compact = config
        .max_contacts_per_pair
        .saturating_mul(2)
        .min(candidate_cap.saturating_sub(1).max(1))
        .max(1);

    scratch.prepare(config.max_contacts_per_pair, candidate_cap, 0);
    out.clear();
    if out.capacity() < config.max_contacts_per_pair {
        out.reserve(config.max_contacts_per_pair - out.len());
    }

    let sdf_from_hf = sdf.pose().inverse().compose(hf_pose);
    let dedup_r = scale_relative_dedup_radius(
        config.dedup_distance,
        f64::INFINITY,
        posed_sdf_bounding_radius(sdf),
    );
    let dedup_r2 = dedup_r * dedup_r;

    let mut bvh_nodes_visited = 0usize;
    let mut triangles_tested = 0usize;
    let mut triangles_culled_tetrahedron = 0usize;
    let mut raw_seen = 0usize;
    let mut fps_invocations = 0usize;
    let mut best_dist = f64::INFINITY;

    let full_sg = SubgridBounds {
        rmin: 0,
        rmax: chart.ncell_rows(),
        cmin: 0,
        cmax: chart.ncell_cols(),
    };

    let subgrid_and_zmin: Option<(SubgridBounds, f64)> = match sdf.aabb_in_frame(hf_pose) {
        Some((lo, hi)) => {
            let lo_exp = [
                lo[0] - detect_threshold,
                lo[1] - detect_threshold,
                lo[2] - detect_threshold,
            ];
            let hi_exp = [
                hi[0] + detect_threshold,
                hi[1] + detect_threshold,
                hi[2] + detect_threshold,
            ];
            if is_finite3(lo_exp) && is_finite3(hi_exp) {
                match chart.aabb_to_subgrid(lo_exp, hi_exp) {
                    Ok(Some(sg)) => Some((sg, lo_exp[2])),
                    Ok(None) => {
                        // Record exact vertical/horizontal AABB separation lower bound when disjoint.
                        let aabb = chart.local_aabb();
                        let dx = (lo[0] - aabb.max.x).max(aabb.min.x - hi[0]).max(0.0);
                        let dy = (lo[1] - aabb.max.y).max(aabb.min.y - hi[1]).max(0.0);
                        let dz = (lo[2] - aabb.max.z).max(aabb.min.z - hi[2]).max(0.0);
                        let box_gap = (dx * dx + dy * dy + dz * dz).sqrt();
                        if box_gap > 0.0 && box_gap < best_dist {
                            best_dist = box_gap;
                        }
                        None
                    }
                    Err(_) => Some((full_sg, f64::NEG_INFINITY)),
                }
            } else {
                Some((full_sg, f64::NEG_INFINITY))
            }
        }
        None => {
            // Unbounded SDF (Plane): fast-cull via the 8 corners of the bounded heightfield AABB.
            let aabb = chart.local_aabb();
            let xs = [aabb.min.x, aabb.max.x];
            let ys = [aabb.min.y, aabb.max.y];
            let zs = [aabb.min.z, aabb.max.z];
            let mut min_corner_d = f64::INFINITY;
            for &x in &xs {
                for &y in &ys {
                    for &z in &zs {
                        let p_in_sdf = sdf_from_hf.transform_point([x, y, z]);
                        let d = sdf.geometry().distance_local(p_in_sdf);
                        if d < min_corner_d {
                            min_corner_d = d;
                        }
                    }
                }
            }
            if min_corner_d > detect_threshold {
                if min_corner_d < best_dist {
                    best_dist = min_corner_d;
                }
                None
            } else {
                Some((full_sg, f64::NEG_INFINITY))
            }
        }
    };

    if let Some((sg, zmin)) = subgrid_and_zmin {
        let mut test_cell = |row: usize, col: usize| {
            let mask = if zmin.is_finite() {
                chart.cell_zmin_mask(row, col, zmin)
            } else {
                0b11
            };
            for tri_idx in 0..2_u8 {
                if (mask & (1 << tri_idx)) == 0 {
                    continue;
                }
                let Some(local_tri) = chart.triangle_vertices(TriangleId::new(row, col, tri_idx))
                else {
                    continue;
                };
                triangles_tested += 1;
                let tri_in_sdf = [
                    sdf_from_hf.transform_point(local_tri[0]),
                    sdf_from_hf.transform_point(local_tri[1]),
                    sdf_from_hf.transform_point(local_tri[2]),
                ];
                if !triangle_intersect_sdf(tri_in_sdf, sdf.geometry(), detect_threshold) {
                    triangles_culled_tetrahedron += 1;
                    continue;
                }
                sample_triangle_against_sdf(
                    tri_in_sdf,
                    sdf.geometry(),
                    config,
                    detect_threshold,
                    dedup_r2,
                    candidate_cap,
                    retain_on_compact,
                    scratch,
                    &mut raw_seen,
                    &mut fps_invocations,
                    &mut best_dist,
                );
            }
        };

        if sg.cell_count() <= 16 || chart.pyramid_levels() <= 1 || !zmin.is_finite() {
            for r in sg.rmin..sg.rmax {
                for c in sg.cmin..sg.cmax {
                    test_cell(r, c);
                }
            }
        } else {
            let mut stack = [(0_usize, 0_usize, 0_usize); 256];
            let mut sp = 0_usize;
            stack[sp] = (chart.pyramid_levels() - 1, 0, 0);
            sp += 1;
            while sp > 0 {
                sp -= 1;
                bvh_nodes_visited += 1;
                let (lvl, n_row, n_col) = stack[sp];
                let Some(span) = chart.pyramid_node_span(lvl, n_row, n_col) else {
                    continue;
                };
                if span.rmax <= sg.rmin
                    || span.rmin >= sg.rmax
                    || span.cmax <= sg.cmin
                    || span.cmin >= sg.cmax
                {
                    continue;
                }
                if let Some((_, node_max_z)) = chart.pyramid_node_bounds(lvl, n_row, n_col)
                    && node_max_z < zmin
                {
                    continue;
                }
                if lvl == 0 {
                    test_cell(n_row, n_col);
                } else {
                    let child_lvl = lvl - 1;
                    let Some((c_rows, c_cols)) = chart.pyramid_level_dims(child_lvl) else {
                        continue;
                    };
                    // Push children in reverse order so traversal is canonical row-major.
                    for dr in (0..2).rev() {
                        let cr = n_row * 2 + dr;
                        if cr >= c_rows {
                            continue;
                        }
                        for dc in (0..2).rev() {
                            let cc = n_col * 2 + dc;
                            if cc >= c_cols {
                                continue;
                            }
                            if sp < stack.len() {
                                stack[sp] = (child_lvl, cr, cc);
                                sp += 1;
                            }
                        }
                    }
                }
            }
        }
    }

    finalize_surface_contacts(
        scratch,
        config,
        sdf.pose(),
        |x_in_sdf| sdf.geometry().gradient_local_exact_box(x_in_sdf),
        &mut fps_invocations,
        out,
    );

    let separation = if out.is_empty() && sdf.geometry().is_exact_exterior_distance() {
        let aabb = chart.local_aabb();
        let c_local = [
            0.5 * (aabb.min.x + aabb.max.x),
            0.5 * (aabb.min.y + aabb.max.y),
            0.5 * (aabb.min.z + aabb.max.z),
        ];
        let h_local = [
            0.5 * (aabb.max.x - aabb.min.x),
            0.5 * (aabb.max.y - aabb.min.y),
            0.5 * (aabb.max.z - aabb.min.z),
        ];
        let r_hf = dot3(h_local, h_local).sqrt();
        let c_in_sdf = sdf_from_hf.transform_point(c_local);
        let d_center = sdf.geometry().distance_local(c_in_sdf);
        let scale_m = c_in_sdf[0]
            .abs()
            .max(c_in_sdf[1].abs())
            .max(c_in_sdf[2].abs())
            + r_hf
            + 1.0;
        let slack = (scale_m * SEPARATION_SLACK_FACTOR).next_up();
        let lb = d_center - r_hf - slack;
        if lb > 0.0 {
            Some(SdfSeparationCertificate {
                lower_bound_m: lb,
                authority: SdfContactAuthority::Verified,
            })
        } else if best_dist.is_finite() && best_dist > 0.0 {
            Some(SdfSeparationCertificate {
                lower_bound_m: best_dist,
                authority: SdfContactAuthority::Estimate,
            })
        } else {
            None
        }
    } else if out.is_empty() && best_dist.is_finite() && best_dist > 0.0 {
        Some(SdfSeparationCertificate {
            lower_bound_m: best_dist,
            authority: SdfContactAuthority::Estimate,
        })
    } else {
        None
    };

    let authority = if !out.is_empty() {
        SdfContactAuthority::Estimate
    } else if let Some(cert) = separation {
        cert.authority
    } else {
        SdfContactAuthority::Estimate
    };

    Ok(SdfCollisionReceipt {
        raw_candidates_seen: raw_seen,
        fps_invocations,
        fps_reduced: fps_invocations > 0,
        emitted_contacts: out.len(),
        bvh_nodes_visited,
        triangles_tested,
        triangles_culled_tetrahedron,
        detect_threshold,
        includemargin: config.margin,
        authority,
        separation,
    })
}

// ---------------------------------------------------------------------------
// Shared surface-vs-SDF/Hull sampling & contact finalization helpers
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn sample_triangle_against_sdf(
    tri_in_sdf: [[f64; 3]; 3],
    sdf: &SdfGeometry<'_>,
    config: &SdfCollisionConfig,
    detect_threshold: f64,
    dedup_r2: f64,
    candidate_cap: usize,
    retain_on_compact: usize,
    scratch: &mut SdfContactScratch,
    raw_seen: &mut usize,
    fps_invocations: &mut usize,
    best_dist: &mut f64,
) {
    let mut best_tri_d = f64::INFINITY;
    let mut best_tri_x = tri_in_sdf[0];

    let eval_pt = |x: [f64; 3],
                   scratch: &mut SdfContactScratch,
                   raw_seen: &mut usize,
                   fps_invocations: &mut usize,
                   best_dist: &mut f64,
                   best_tri_d: &mut f64,
                   best_tri_x: &mut [f64; 3]| {
        let depth = sdf.distance_local_exact_box(x);
        if depth < *best_dist {
            *best_dist = depth;
        }
        if depth < *best_tri_d {
            *best_tri_d = depth;
            *best_tri_x = x;
        }
        if depth <= detect_threshold {
            scratch.push_candidate(
                x,
                depth,
                dedup_r2,
                candidate_cap,
                retain_on_compact,
                raw_seen,
                fps_invocations,
            );
        }
    };

    // 1. Triangle vertices directly (prevents flat-face collapse onto tri[0]).
    for &v in &tri_in_sdf {
        eval_pt(
            v,
            scratch,
            raw_seen,
            fps_invocations,
            best_dist,
            &mut best_tri_d,
            &mut best_tri_x,
        );
    }

    // 2. Exact projection of bounded SDF center onto triangle (direct + FW copy).
    //    Runs BEFORE Halton FW so flat-face depth ties anchor `best_tri_x` at the
    //    exact footprint center rather than an arbitrary Halton edge iterate.
    if let Some((c_sdf, _)) = sdf.local_bounding_sphere() {
        let (q_c, _, _) =
            closest_point_on_triangle(c_sdf, tri_in_sdf[0], tri_in_sdf[1], tri_in_sdf[2]);
        eval_pt(
            q_c,
            scratch,
            raw_seen,
            fps_invocations,
            best_dist,
            &mut best_tri_d,
            &mut best_tri_x,
        );
        let mut x_c_fw = q_c;
        step_frank_wolfe(tri_in_sdf, sdf, &mut x_c_fw, config.sdf_iterations);
        eval_pt(
            x_c_fw,
            scratch,
            raw_seen,
            fps_invocations,
            best_dist,
            &mut best_tri_d,
            &mut best_tri_x,
        );
    }

    // 3. Halton-seeded Frank-Wolfe over the triangle simplex.
    for seed in 1..=config.mesh_init_points_per_triangle {
        let mut u = halton(seed, 2);
        let mut v = halton(seed, 3);
        if u + v > 1.0 {
            u = 1.0 - u;
            v = 1.0 - v;
        }
        let w = 1.0 - u - v;
        let mut x = add3(
            add3(scale3(tri_in_sdf[0], w), scale3(tri_in_sdf[1], u)),
            scale3(tri_in_sdf[2], v),
        );
        step_frank_wolfe(tri_in_sdf, sdf, &mut x, config.sdf_iterations);
        eval_pt(
            x,
            scratch,
            raw_seen,
            fps_invocations,
            best_dist,
            &mut best_tri_d,
            &mut best_tri_x,
        );
    }

    // 4. Characteristic primitive / parametric witness anchors projected onto the
    //    triangle (with flat-face inset for Box/Cylinder resting on large triangles,
    //    suppressing phantom zero-depth side-wall normals on flat resting faces).
    let eval_anchor = |anchor: [f64; 3],
                       apply_flat_inset: bool,
                       scratch: &mut SdfContactScratch,
                       raw_seen: &mut usize,
                       fps_invocations: &mut usize,
                       best_dist: &mut f64,
                       best_tri_d: &mut f64,
                       best_tri_x: &mut [f64; 3]| {
        let (q_a, _, _) =
            closest_point_on_triangle(anchor, tri_in_sdf[0], tri_in_sdf[1], tri_in_sdf[2]);
        let d_a = sdf.distance_local_exact_box(q_a);
        let mut chosen_x = q_a;
        let mut chosen_d = d_a;
        if apply_flat_inset && *best_tri_d <= 0.0 {
            let delta = sub3(*best_tri_x, q_a);
            let len = dot3(delta, delta).sqrt();
            if len > SDF_MIN_VAL {
                let inset = (1.5 * (-*best_tri_d)).max(1.0e-5 * len);
                let t1 = (inset / len).min(0.45);
                let q1 = add_scaled3(q_a, delta, t1);
                let d1 = sdf.distance_local_exact_box(q1);
                if d1 <= chosen_d + 1.0e-12 {
                    chosen_x = q1;
                    chosen_d = d1;
                }
                if chosen_d > *best_tri_d + 1.0e-6 {
                    let t2 = (0.5 * (t1 + 1.0)).min(0.65);
                    let q2 = add_scaled3(q_a, delta, t2);
                    let d2 = sdf.distance_local_exact_box(q2);
                    if d2 < chosen_d - 1.0e-9 {
                        chosen_x = q2;
                    }
                }
            }
        }
        eval_pt(
            chosen_x,
            scratch,
            raw_seen,
            fps_invocations,
            best_dist,
            best_tri_d,
            best_tri_x,
        );
    };

    match sdf {
        SdfGeometry::Primitive(ColliderShape::Capsule { half_length, .. }) => {
            for z in [-*half_length, *half_length] {
                eval_anchor(
                    [0.0, 0.0, z],
                    false,
                    scratch,
                    raw_seen,
                    fps_invocations,
                    best_dist,
                    &mut best_tri_d,
                    &mut best_tri_x,
                );
            }
        }
        SdfGeometry::Primitive(ColliderShape::Box {
            half_extents: [hx, hy, hz],
        }) => {
            for sx in [-*hx, *hx] {
                for sy in [-*hy, *hy] {
                    for sz in [-*hz, *hz] {
                        eval_anchor(
                            [sx, sy, sz],
                            true,
                            scratch,
                            raw_seen,
                            fps_invocations,
                            best_dist,
                            &mut best_tri_d,
                            &mut best_tri_x,
                        );
                    }
                }
            }
        }
        SdfGeometry::Primitive(ColliderShape::Cylinder {
            radius,
            half_length,
        }) => {
            let r = *radius;
            let hl = *half_length;
            let anchors = [
                [0.0, 0.0, -hl],
                [0.0, 0.0, hl],
                [r, 0.0, -hl],
                [-r, 0.0, -hl],
                [0.0, r, -hl],
                [0.0, -r, -hl],
                [r, 0.0, hl],
                [-r, 0.0, hl],
                [0.0, r, hl],
                [0.0, -r, hl],
            ];
            for anchor in anchors {
                eval_anchor(
                    anchor,
                    true,
                    scratch,
                    raw_seen,
                    fps_invocations,
                    best_dist,
                    &mut best_tri_d,
                    &mut best_tri_x,
                );
            }
        }
        SdfGeometry::Primitive(ColliderShape::Ellipsoid {
            radii: [rx, ry, rz],
        }) => {
            let anchors = [
                [*rx, 0.0, 0.0],
                [-*rx, 0.0, 0.0],
                [0.0, *ry, 0.0],
                [0.0, -*ry, 0.0],
                [0.0, 0.0, *rz],
                [0.0, 0.0, -*rz],
            ];
            for anchor in anchors {
                eval_anchor(
                    anchor,
                    false,
                    scratch,
                    raw_seen,
                    fps_invocations,
                    best_dist,
                    &mut best_tri_d,
                    &mut best_tri_x,
                );
            }
        }
        SdfGeometry::Parametric(ParametricSdf::Torus { major_radius_m, .. }) => {
            let r = *major_radius_m;
            let d = r * FRAC_1_SQRT_2;
            let anchors = [
                [r, 0.0, 0.0],
                [-r, 0.0, 0.0],
                [0.0, r, 0.0],
                [0.0, -r, 0.0],
                [d, d, 0.0],
                [-d, d, 0.0],
                [d, -d, 0.0],
                [-d, -d, 0.0],
            ];
            for anchor in anchors {
                eval_anchor(
                    anchor,
                    false,
                    scratch,
                    raw_seen,
                    fps_invocations,
                    best_dist,
                    &mut best_tri_d,
                    &mut best_tri_x,
                );
            }
        }
        SdfGeometry::Parametric(ParametricSdf::Bowl {
            radius_m,
            rim_height_m,
            ..
        }) => {
            let w = (radius_m * radius_m - rim_height_m * rim_height_m)
                .max(0.0)
                .sqrt();
            let anchors = [
                [0.0, 0.0, -*radius_m],
                [w, 0.0, *rim_height_m],
                [-w, 0.0, *rim_height_m],
                [0.0, w, *rim_height_m],
                [0.0, -w, *rim_height_m],
            ];
            for anchor in anchors {
                eval_anchor(
                    anchor,
                    false,
                    scratch,
                    raw_seen,
                    fps_invocations,
                    best_dist,
                    &mut best_tri_d,
                    &mut best_tri_x,
                );
            }
        }
        _ => {}
    }
}

fn finalize_surface_contacts(
    scratch: &mut SdfContactScratch,
    config: &SdfCollisionConfig,
    b_pose: &ColliderPose,
    grad_b_local: impl Fn([f64; 3]) -> [f64; 3],
    fps_invocations: &mut usize,
    out: &mut Vec<SdfContact>,
) {
    if scratch.candidates_pos.len() > config.max_contacts_per_pair {
        scratch.run_fps_indices(config.max_contacts_per_pair);
        *fps_invocations += 1;
    } else {
        scratch.run_fps_indices(scratch.candidates_pos.len());
    }

    for &idx in &scratch.selected_indices {
        let x_in_b = scratch.candidates_pos[idx];
        let distance = scratch.candidates_dist[idx];
        let grad_local = grad_b_local(x_in_b);
        // Outward gradient of B points from B toward A; negate so normal points from A toward B.
        let (outward_b, _) = normalize_or_unit_x(grad_local);
        let n_world = b_pose.transform_vector([-outward_b[0], -outward_b[1], -outward_b[2]]);
        let [normal, tangent1, tangent2] = build_frame_safe(n_world, config.tangent_hint_world);
        let x_world = b_pose.transform_point(x_in_b);
        // x_world sits on surface A; midpoint along normal toward B is +0.5*distance.
        let position = add_scaled3(x_world, normal, 0.5 * distance);
        out.push(SdfContact {
            position,
            normal,
            tangent1,
            tangent2,
            distance,
            includemargin: config.margin,
            authority: SdfContactAuthority::Estimate,
        });
    }

    out.sort_by(|lhs, rhs| {
        lhs.distance
            .total_cmp(&rhs.distance)
            .then_with(|| lhs.position[0].total_cmp(&rhs.position[0]))
            .then_with(|| lhs.position[1].total_cmp(&rhs.position[1]))
            .then_with(|| lhs.position[2].total_cmp(&rhs.position[2]))
    });
}

// ---------------------------------------------------------------------------
// Internal optimization, pruning, and certificate helpers
// ---------------------------------------------------------------------------

/// Armijo backtracking gradient descent matching MuJoCo `stepGradient`.
fn step_gradient(
    comp: &CompositeSdf<'_>,
    op: CompositeSdfOp,
    x: &mut [f64; 3],
    niter: usize,
    config: &SdfCollisionConfig,
) -> f64 {
    let mut dist = f64::INFINITY;
    for _ in 0..niter {
        let grad = comp.gradient(op, *x);
        if !is_finite3(grad) {
            return f64::INFINITY;
        }
        let g2 = dot3(grad, grad);
        let x0 = *x;
        let dist0 = comp.distance(op, x0);
        if !dist0.is_finite() {
            return f64::INFINITY;
        }
        if g2 <= SDF_MIN_VAL * SDF_MIN_VAL {
            return dist0;
        }

        let mut alpha = config.armijo_alpha_init;
        let mut wolfe = -config.armijo_c * alpha * g2;
        loop {
            alpha *= config.armijo_rho;
            wolfe *= config.armijo_rho;
            *x = add_scaled3(x0, grad, -alpha);
            dist = comp.distance(op, *x);
            if !(alpha > config.armijo_alpha_min && dist - dist0 > wolfe) {
                break;
            }
        }
        if !(dist <= dist0) {
            *x = x0;
            return dist0;
        }
    }
    dist
}

/// Frank-Wolfe optimization over a triangle simplex (`step = 2 / (k + 2)`),
/// matching MuJoCo `stepFrankWolfe`.
fn step_frank_wolfe(tri: [[f64; 3]; 3], sdf: &SdfGeometry<'_>, x: &mut [f64; 3], niter: usize) {
    step_frank_wolfe_fn(tri, |p| sdf.gradient_local(p), x, niter);
}

fn step_frank_wolfe_fn(
    tri: [[f64; 3]; 3],
    grad_fn: impl Fn([f64; 3]) -> [f64; 3],
    x: &mut [f64; 3],
    niter: usize,
) {
    for step in 0..niter {
        let grad = grad_fn(*x);
        if !is_finite3(grad) {
            return;
        }
        let mut best_val = dot3(tri[0], grad);
        let mut best_corner = tri[0];
        for corner in &tri[1..] {
            let val = dot3(*corner, grad);
            if val < best_val {
                best_val = val;
                best_corner = *corner;
            }
        }
        let gamma = 2.0 / ((step as f64) + 2.0);
        *x = add_scaled3(*x, sub3(best_corner, *x), gamma);
    }
}

/// MuJoCo's tighter tetrahedron circumsphere pruning (`triangleIntersect`),
/// fixed to include additive `detect_threshold = margin + gap`.
fn triangle_intersect_sdf(
    tri: [[f64; 3]; 3],
    sdf: &SdfGeometry<'_>,
    detect_threshold: f64,
) -> bool {
    triangle_intersect_dist_fn(tri, |p| sdf.distance_local(p), detect_threshold)
}

fn triangle_intersect_dist_fn(
    tri: [[f64; 3]; 3],
    dist_fn: impl Fn([f64; 3]) -> f64,
    detect_threshold: f64,
) -> bool {
    let centroid = scale3(add3(add3(tri[0], tri[1]), tri[2]), 1.0 / 3.0);
    let dist_at_centroid = dist_fn(centroid);
    let h = -dist_at_centroid / TET_DISTANCE_SCALE;

    if h.abs() < TET_MIN_HEIGHT {
        return dist_at_centroid <= max_vert_dist(tri, centroid) + detect_threshold;
    }

    let e0 = sub3(tri[1], tri[0]);
    let e1 = sub3(tri[2], tri[0]);
    let (normal, nlen) = normalize_or_unit_x(cross3(e0, e1));
    if nlen < SDF_MIN_VAL {
        return dist_at_centroid <= max_vert_dist(tri, centroid) + detect_threshold;
    }

    let p = add_scaled3(centroid, normal, -h);
    let v0 = sub3(tri[0], p);
    let v1 = sub3(tri[1], p);
    let v2 = sub3(tri[2], p);
    let c0 = cross3(v1, v2);
    let c1 = cross3(v2, v0);
    let c2 = cross3(v0, v1);

    let denom = 2.0 * dot3(v0, c0);
    if denom.abs() < SDF_MIN_VAL {
        return dist_at_centroid <= max_vert_dist(tri, centroid) + detect_threshold;
    }

    let rel_center = scale3(
        add3(
            add3(scale3(c0, dot3(v0, v0)), scale3(c1, dot3(v1, v1))),
            scale3(c2, dot3(v2, v2)),
        ),
        1.0 / denom,
    );
    let r = dot3(rel_center, rel_center).sqrt();
    let center = add3(rel_center, p);
    dist_fn(center) <= r + detect_threshold
}

#[inline]
fn max_vert_dist(tri: [[f64; 3]; 3], p: [f64; 3]) -> f64 {
    let d0 = dist2(tri[0], p);
    let d1 = dist2(tri[1], p);
    let d2 = dist2(tri[2], p);
    d0.max(d1).max(d2).sqrt()
}

/// Computes the margin-expanded AABB intersection search region in `a`'s local frame.
fn search_box_in_first_frame(
    a: &PosedSdf<'_>,
    b: &PosedSdf<'_>,
    detect_threshold: f64,
) -> Option<([f64; 3], [f64; 3])> {
    let pad = detect_threshold + 1.0e-9;
    match (a.geometry().local_aabb(), b.aabb_in_frame(a.pose())) {
        (Some((alo, ahi)), Some((blo, bhi))) => {
            let lo = [
                (alo[0] - pad).max(blo[0] - pad),
                (alo[1] - pad).max(blo[1] - pad),
                (alo[2] - pad).max(blo[2] - pad),
            ];
            let hi = [
                (ahi[0] + pad).min(bhi[0] + pad),
                (ahi[1] + pad).min(bhi[1] + pad),
                (ahi[2] + pad).min(bhi[2] + pad),
            ];
            if lo[0] > hi[0] || lo[1] > hi[1] || lo[2] > hi[2] {
                None
            } else {
                Some((lo, hi))
            }
        }
        // `a` is an unbounded Plane (`z <= 0` solid); project `b`'s AABB onto the plane band.
        (None, Some((blo, bhi))) => {
            if blo[2] > detect_threshold + 1.0e-9 {
                return None;
            }
            let z_lo = blo[2].min(0.0) - pad;
            let z_hi = bhi[2].min(pad);
            Some(([blo[0], blo[1], z_lo], [bhi[0], bhi[1], z_hi.max(z_lo)]))
        }
        // `b` is an unbounded Plane; fast-reject using `a`'s AABB in `b`'s frame.
        (Some((alo, ahi)), None) => {
            let (a_in_b_lo, _) = a.aabb_in_frame(b.pose())?;
            if a_in_b_lo[2] > detect_threshold + 1.0e-9 {
                return None;
            }
            Some((
                [alo[0] - pad, alo[1] - pad, alo[2] - pad],
                [ahi[0] + pad, ahi[1] + pad, ahi[2] + pad],
            ))
        }
        (None, None) => None,
    }
}

#[inline]
pub(crate) fn build_frame_safe(normal: [f64; 3], hint: Option<[f64; 3]>) -> [[f64; 3]; 3] {
    make_contact_frame(normal, hint)
        .or_else(|_| make_contact_frame([1.0, 0.0, 0.0], hint))
        .unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
}

/// Computes a separation certificate between `a` and `b`.
///
/// Emits [`SdfContactAuthority::Verified`] **only** when both shapes are exact
/// exterior Euclidean distance charts (`Plane`, `Sphere`, `Capsule`, `Cylinder`,
/// `Box`) and an outward-rounded rigorous lower bound (ball containment or
/// exact convex separating plane) is strictly positive.
fn compute_separation_certificate(
    a: &PosedSdf<'_>,
    b: &PosedSdf<'_>,
    normal_hint: Option<[f64; 3]>,
    best_observed_dist: f64,
) -> Option<SdfSeparationCertificate> {
    if a.geometry().is_exact_exterior_distance() && b.geometry().is_exact_exterior_distance() {
        let mut best_lb = f64::NEG_INFINITY;

        // Theorem 1: 1-Lipschitz ball containment (`phi_A(c_B) - r_B` and symmetric).
        if let Some((cb_local, rb)) = b.geometry().local_bounding_sphere() {
            let cb_w = b.pose().transform_point(cb_local);
            let da = a.distance_world(cb_w);
            let scale_m = cb_w[0].abs().max(cb_w[1].abs()).max(cb_w[2].abs()) + rb + 1.0;
            let slack = (scale_m * SEPARATION_SLACK_FACTOR).next_up();
            let lb = da - rb - slack;
            if lb > best_lb {
                best_lb = lb;
            }
        }
        if let Some((ca_local, ra)) = a.geometry().local_bounding_sphere() {
            let ca_w = a.pose().transform_point(ca_local);
            let db = b.distance_world(ca_w);
            let scale_m = ca_w[0].abs().max(ca_w[1].abs()).max(ca_w[2].abs()) + ra + 1.0;
            let slack = (scale_m * SEPARATION_SLACK_FACTOR).next_up();
            let lb = db - ra - slack;
            if lb > best_lb {
                best_lb = lb;
            }
        }

        // Theorem 2: Exact convex separating plane via support maps.
        if let (SdfGeometry::Primitive(sa), SdfGeometry::Primitive(sb)) =
            (a.geometry(), b.geometry())
            && let (Ok(pa), Ok(pb)) = (
                PosedPrimitive::new(*sa, *a.pose()),
                PosedPrimitive::new(*sb, *b.pose()),
            )
        {
            match (sa, sb) {
                (ColliderShape::Plane, _) => {
                    let n = a.pose().axis(2);
                    if let Some(sup_b) = pb.support_world([-n[0], -n[1], -n[2]]) {
                        let gap = dot3(sub3(sup_b, a.pose().position), n);
                        let scale_m = sup_b[0]
                            .abs()
                            .max(sup_b[1].abs())
                            .max(sup_b[2].abs())
                            .max(a.pose().position[0].abs())
                            .max(a.pose().position[1].abs())
                            .max(a.pose().position[2].abs())
                            + 1.0;
                        let lb = gap - (scale_m * SEPARATION_SLACK_FACTOR).next_up();
                        if lb > best_lb {
                            best_lb = lb;
                        }
                    }
                }
                (_, ColliderShape::Plane) => {
                    let n = b.pose().axis(2);
                    if let Some(sup_a) = pa.support_world([-n[0], -n[1], -n[2]]) {
                        let gap = dot3(sub3(sup_a, b.pose().position), n);
                        let scale_m = sup_a[0]
                            .abs()
                            .max(sup_a[1].abs())
                            .max(sup_a[2].abs())
                            .max(b.pose().position[0].abs())
                            .max(b.pose().position[1].abs())
                            .max(b.pose().position[2].abs())
                            + 1.0;
                        let lb = gap - (scale_m * SEPARATION_SLACK_FACTOR).next_up();
                        if lb > best_lb {
                            best_lb = lb;
                        }
                    }
                }
                _ => {
                    let mut dirs = [[0.0; 3]; 8];
                    let mut ndirs = 0usize;
                    let c_diff = sub3(b.pose().position, a.pose().position);
                    let (uc, clen) = normalize_or_unit_x(c_diff);
                    if clen >= SDF_MIN_VAL {
                        dirs[ndirs] = uc;
                        ndirs += 1;
                    }
                    if let Some(h) = normal_hint {
                        let (uh, hlen) = normalize_or_unit_x(h);
                        if hlen >= SDF_MIN_VAL {
                            dirs[ndirs] = uh;
                            ndirs += 1;
                        }
                    }
                    for k in 0..3 {
                        dirs[ndirs] = a.pose().axis(k);
                        ndirs += 1;
                        dirs[ndirs] = b.pose().axis(k);
                        ndirs += 1;
                    }
                    for &raw_dir in &dirs[..ndirs] {
                        let (dir, _) = normalize_or_unit_x(raw_dir);
                        for sign in [1.0, -1.0] {
                            let n = scale3(dir, sign);
                            if let (Some(sup_a), Some(sup_b)) =
                                (pa.support_world(n), pb.support_world([-n[0], -n[1], -n[2]]))
                            {
                                let gap = dot3(sub3(sup_b, sup_a), n);
                                let scale_m = sup_a[0]
                                    .abs()
                                    .max(sup_a[1].abs())
                                    .max(sup_a[2].abs())
                                    .max(sup_b[0].abs())
                                    .max(sup_b[1].abs())
                                    .max(sup_b[2].abs())
                                    + 1.0;
                                let lb = gap - (scale_m * SEPARATION_SLACK_FACTOR).next_up();
                                if lb > best_lb {
                                    best_lb = lb;
                                }
                            }
                        }
                    }
                }
            }
        }

        if best_lb > 0.0 {
            return Some(SdfSeparationCertificate {
                lower_bound_m: best_lb,
                authority: SdfContactAuthority::Verified,
            });
        }
    }

    if best_observed_dist.is_finite() && best_observed_dist > 0.0 {
        Some(SdfSeparationCertificate {
            lower_bound_m: best_observed_dist,
            authority: SdfContactAuthority::Estimate,
        })
    } else {
        None
    }
}

/// Collide a 3D tetrahedral deformable flex (`dim == 3`) against a posed signed distance
/// field (`MuJoCo d8c0eae`, `mjc_SDF` 3D flex-vs-SDF), iterating the 4 oriented boundary
/// faces (`TET_FLEX_FACES`) of every tetrahedron with Frank--Wolfe triangle-SDF optimization,
/// scale-relative deduplication, and farthest-point sampling (FPS).
///
/// `flex_vertices` are world-frame coordinates `[m]`, `flex_radius_m >= 0` is the optional
/// flex collision radius subtracted from signed distances, and emitted contacts follow the
/// shared `SdfContact` convention (`normal` from flex toward SDF).
pub fn collide_tet_flex_sdf_into(
    flex_vertices: &[[f64; 3]],
    tets: &[[usize; 4]],
    flex_radius_m: f64,
    sdf: &PosedSdf<'_>,
    config: &SdfCollisionConfig,
    scratch: &mut SdfContactScratch,
    out: &mut Vec<SdfContact>,
) -> Result<SdfCollisionReceipt, SdfCollisionError> {
    config.validate()?;
    sdf.geometry().validate()?;
    sdf.pose().validate()?;
    if !flex_radius_m.is_finite() || flex_radius_m < 0.0 {
        return Err(SdfCollisionError::InvalidConfig {
            reason: "flex_radius_m must be finite and >= 0.0",
        });
    }
    for v in flex_vertices {
        if !is_finite3(*v) {
            return Err(SdfCollisionError::InvalidConfig {
                reason: "flex_vertices must contain finite coordinates",
            });
        }
    }

    let detect_threshold = config.detect_threshold();
    let inflated_threshold = detect_threshold + flex_radius_m;
    let candidate_cap = config.effective_candidate_capacity();
    let retain_on_compact = config
        .max_contacts_per_pair
        .saturating_mul(2)
        .min(candidate_cap.saturating_sub(1).max(1))
        .max(1);

    scratch.prepare(config.max_contacts_per_pair, candidate_cap, 0);
    out.clear();
    if out.capacity() < config.max_contacts_per_pair {
        out.reserve(config.max_contacts_per_pair - out.len());
    }

    if flex_vertices.is_empty() || tets.is_empty() {
        return Ok(SdfCollisionReceipt {
            raw_candidates_seen: 0,
            fps_invocations: 0,
            fps_reduced: false,
            emitted_contacts: 0,
            bvh_nodes_visited: 0,
            triangles_tested: 0,
            triangles_culled_tetrahedron: 0,
            detect_threshold,
            includemargin: config.margin,
            authority: SdfContactAuthority::Estimate,
            separation: None,
        });
    }

    // Compute world-frame flex bounding radius for scale-relative deduplication.
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in flex_vertices {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let flex_r = 0.5
        * det::sqrt(
            (hi[0] - lo[0]) * (hi[0] - lo[0])
                + (hi[1] - lo[1]) * (hi[1] - lo[1])
                + (hi[2] - lo[2]) * (hi[2] - lo[2]),
        );
    let dedup_r = scale_relative_dedup_radius(
        config.dedup_distance,
        flex_r,
        posed_sdf_bounding_radius(sdf),
    );
    let dedup_r2 = dedup_r * dedup_r;

    let sdf_from_world = sdf.pose().inverse();
    let mut triangles_tested = 0usize;
    let mut triangles_culled_tetrahedron = 0usize;
    let mut raw_seen = 0usize;
    let mut fps_invocations = 0usize;
    let mut best_dist = f64::INFINITY;

    for &tet in tets {
        for &v in &tet {
            if v >= flex_vertices.len() {
                return Err(SdfCollisionError::InvalidConfig {
                    reason: "tet vertex index out of bounds of flex_vertices",
                });
            }
        }
        let tv = [
            sdf_from_world.transform_point(flex_vertices[tet[0]]),
            sdf_from_world.transform_point(flex_vertices[tet[1]]),
            sdf_from_world.transform_point(flex_vertices[tet[2]]),
            sdf_from_world.transform_point(flex_vertices[tet[3]]),
        ];
        for face in TET_FLEX_FACES {
            triangles_tested += 1;
            let tri_in_sdf = [tv[face[0]], tv[face[1]], tv[face[2]]];
            if !triangle_intersect_sdf(tri_in_sdf, sdf.geometry(), inflated_threshold) {
                triangles_culled_tetrahedron += 1;
                continue;
            }
            sample_triangle_against_sdf(
                tri_in_sdf,
                sdf.geometry(),
                config,
                inflated_threshold,
                dedup_r2,
                candidate_cap,
                retain_on_compact,
                scratch,
                &mut raw_seen,
                &mut fps_invocations,
                &mut best_dist,
            );
        }
    }

    finalize_surface_contacts(
        scratch,
        config,
        sdf.pose(),
        |x_in_sdf| sdf.geometry().gradient_local_exact_box(x_in_sdf),
        &mut fps_invocations,
        out,
    );
    if flex_radius_m > 0.0 {
        for c in out.iter_mut() {
            c.distance -= flex_radius_m;
            c.position = add3(c.position, scale3(c.normal, 0.5 * flex_radius_m));
        }
    }

    let adjusted_best = best_dist - flex_radius_m;
    let separation = if out.is_empty() && adjusted_best.is_finite() && adjusted_best > 0.0 {
        Some(SdfSeparationCertificate {
            lower_bound_m: adjusted_best,
            authority: SdfContactAuthority::Estimate,
        })
    } else {
        None
    };
    Ok(SdfCollisionReceipt {
        raw_candidates_seen: raw_seen,
        fps_invocations,
        fps_reduced: fps_invocations > 0,
        emitted_contacts: out.len(),
        bvh_nodes_visited: 0,
        triangles_tested,
        triangles_culled_tetrahedron,
        detect_threshold,
        includemargin: config.margin,
        authority: SdfContactAuthority::Estimate,
        separation,
    })
}

/// Convenience allocating wrapper around [`collide_tet_flex_sdf_into`] (`d8c0eae`).
pub fn collide_tet_flex_sdf(
    flex_vertices: &[[f64; 3]],
    tets: &[[usize; 4]],
    flex_radius_m: f64,
    sdf: &PosedSdf<'_>,
    config: &SdfCollisionConfig,
) -> Result<(Vec<SdfContact>, SdfCollisionReceipt), SdfCollisionError> {
    let mut scratch = SdfContactScratch::default();
    let mut contacts = Vec::new();
    let receipt = collide_tet_flex_sdf_into(
        flex_vertices,
        tets,
        flex_radius_m,
        sdf,
        config,
        &mut scratch,
        &mut contacts,
    )?;
    Ok((contacts, receipt))
}

#[cfg(test)]
mod q3_sdf_tests {
    use super::*;
    use fs_query::primitives::ColliderShape;

    #[test]
    fn q3_scale_relative_dedup_micro_macro_and_tet_flex_sdf_bowl() {
        // 1. Scale-relative dedup: 1 mm micro vs 10 m macro scales cleanly by 10,000x,
        //    while explicit caller overrides are honored verbatim.
        let r_micro = scale_relative_dedup_radius(DEFAULT_DEDUP_DISTANCE, 1.0e-3, 2.0e-3);
        let r_macro = scale_relative_dedup_radius(DEFAULT_DEDUP_DISTANCE, 10.0, 25.0);
        assert!((r_micro - 1.0e-6).abs() < 1.0e-15);
        assert!((r_macro - 1.0e-2).abs() < 1.0e-15);
        assert!((r_macro / r_micro - 1.0e4).abs() < 1.0e-9);
        assert!(
            (scale_relative_dedup_radius(2.5e-5, 10.0, 25.0) - 2.5e-5).abs() < 1.0e-15,
            "explicit caller dedup_distance override must be honored"
        );

        // 2. 3D tetrahedral flex block penetrating a spherical SDF bowl (`d8c0eae`):
        //    must emit valid penetration contacts across tet faces with outward normals!
        let verts = [
            [-0.02, -0.02, 0.09],
            [0.02, -0.02, 0.09],
            [-0.02, 0.02, 0.09],
            [0.02, 0.02, 0.09],
            [-0.02, -0.02, 0.13],
            [0.02, -0.02, 0.13],
            [-0.02, 0.02, 0.13],
            [0.02, 0.02, 0.13],
        ];
        // 5-tet decomposition of the cube.
        let tets = [
            [0, 3, 6, 5],
            [1, 0, 5, 3],
            [2, 0, 3, 6],
            [4, 0, 6, 5],
            [7, 3, 5, 6],
        ];
        let sphere_sdf = SdfGeometry::Primitive(ColliderShape::Sphere { radius: 0.10 });
        let posed = PosedSdf::new(sphere_sdf, ColliderPose::from_translation([0.0; 3])).unwrap();
        let cfg = SdfCollisionConfig::default();
        let (contacts, receipt) =
            collide_tet_flex_sdf(&verts, &tets, 0.002, &posed, &cfg).expect("tet flex vs sdf");
        assert_eq!(receipt.triangles_tested, tets.len() * 4);
        assert!(
            !contacts.is_empty(),
            "penetrating 3D tet block must emit contacts against SDF sphere"
        );
        // Bottom face at z = 0.09 with sphere radius 0.10 + flex_radius 0.002 => ~12 mm penetration.
        let min_d = contacts.iter().map(|c| c.distance).fold(f64::INFINITY, f64::min);
        assert!(
            min_d < -0.008 && min_d > -0.020,
            "expected ~-0.012 m penetration, got {min_d}"
        );
    }
}
