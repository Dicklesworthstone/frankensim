//! Static per-body/per-scene BVH and dual-BVH 6-axis OBB midphase traversal
//! (MuJoCo 4.1.1 `mj_collideTree`, `engine_collision_driver.c:1642-1956`).
//!
//! Features:
//! - Single-geom bypass when both bodies have at most one collidable geom.
//! - Separate list for unbounded `Plane` geoms so a floor never bloats a
//!   body's finite-geom bounding hierarchy to infinity.
//! - Lazy cached relative inertial frame (`R = R1^T R2`, `|R|`, `t1`, `t2`)
//!   for 6-axis OBB SAT (3 face normals each) with relative ULP slack so flush
//!   zero-margin rotated contacts are never falsely pruned.
//! - Per-node aggregated `(contype, conaffinity)` bitmask pruning and
//!   per-node `max_margin`.
//! - Expansion of the internal node with larger half-surface area `xy + yz + zx`.
//! - Deterministic output sorting by `(group, kind, obj1, obj2, sub1, sub2)`
//!   with zero warm heap allocations when reusing [`MidPhaseWorkspace`].

#![forbid(unsafe_code)]

use core::cmp::Ordering;

use fs_query::primitives::ColliderPose;

use super::filter::{PairOverride, bitmask_allows, is_collidable_mask, is_geom_pair_in_slice};
use super::sap::{AAMM_EPS_F64, BroadPhaseBudgetExceeded, SapGeomShape, aamm_slack_f64};

/// Number of SAH histogram bins evaluated per axis during top-down BVH builds.
const SAH_BINS: usize = 12;

/// Center + half-extent bounding box in a body's local frame (or world frame).
///
/// Mirrors MuJoCo's `aabb[6] = [cx, cy, cz, hx, hy, hz]` layout. An infinite
/// half-extent marks an unbounded dimension (such as a `Plane`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeomLocalBounds {
    /// Box center `[cx, cy, cz]`.
    pub center: [f64; 3],
    /// Box half-extents `[hx, hy, hz]` (nonnegative, or `+inf` if unbounded).
    pub half_extents: [f64; 3],
}

impl GeomLocalBounds {
    /// Fully unbounded bounding box used for infinite planes.
    pub const INFINITE: Self = Self {
        center: [0.0; 3],
        half_extents: [f64::INFINITY; 3],
    };

    /// Construct from closed `[min, max]` endpoints.
    #[inline]
    #[must_use]
    pub fn from_min_max(min: [f64; 3], max: [f64; 3]) -> Self {
        Self {
            center: [
                0.5 * (min[0] + max[0]),
                0.5 * (min[1] + max[1]),
                0.5 * (min[2] + max[2]),
            ],
            half_extents: [
                (0.5 * (max[0] - min[0])).max(0.0),
                (0.5 * (max[1] - min[1])).max(0.0),
                (0.5 * (max[2] - min[2])).max(0.0),
            ],
        }
    }

    /// Lower corner `center - half_extents`.
    #[inline]
    #[must_use]
    pub fn min(&self) -> [f64; 3] {
        [
            self.center[0] - self.half_extents[0],
            self.center[1] - self.half_extents[1],
            self.center[2] - self.half_extents[2],
        ]
    }

    /// Upper corner `center + half_extents`.
    #[inline]
    #[must_use]
    pub fn max(&self) -> [f64; 3] {
        [
            self.center[0] + self.half_extents[0],
            self.center[1] + self.half_extents[1],
            self.center[2] + self.half_extents[2],
        ]
    }

    /// Compute tightened (sphere ∩ OBB + ULP slack) bounds for a geom expressed
    /// in its owning body's local frame.
    #[must_use]
    pub fn from_shape_in_body_frame(shape: &SapGeomShape, local_pose: &ColliderPose) -> Self {
        let Some((local_center, local_half)) = shape.local_center_and_half_extents() else {
            return Self::INFINITE;
        };
        let Some(r_bound) = shape.bounding_radius() else {
            return Self::INFINITE;
        };
        let pos = local_pose.position;
        let rot = local_pose.rotation;
        let centered = local_center[0] == 0.0 && local_center[1] == 0.0 && local_center[2] == 0.0;

        let (mut lo, mut hi) = if centered
            && local_half[0] >= r_bound
            && local_half[1] >= r_bound
            && local_half[2] >= r_bound
        {
            (
                [pos[0] - r_bound, pos[1] - r_bound, pos[2] - r_bound],
                [pos[0] + r_bound, pos[1] + r_bound, pos[2] + r_bound],
            )
        } else {
            let box_center = if centered {
                pos
            } else {
                [
                    pos[0]
                        + rot[0][0] * local_center[0]
                        + rot[0][1] * local_center[1]
                        + rot[0][2] * local_center[2],
                    pos[1]
                        + rot[1][0] * local_center[0]
                        + rot[1][1] * local_center[1]
                        + rot[1][2] * local_center[2],
                    pos[2]
                        + rot[2][0] * local_center[0]
                        + rot[2][1] * local_center[1]
                        + rot[2][2] * local_center[2],
                ]
            };
            let mut lo = [0.0; 3];
            let mut hi = [0.0; 3];
            for j in 0..3 {
                let half_obb = rot[j][0].abs() * local_half[0]
                    + rot[j][1].abs() * local_half[1]
                    + rot[j][2].abs() * local_half[2];
                let a = (pos[j] - r_bound).max(box_center[j] - half_obb);
                let b = (pos[j] + r_bound).min(box_center[j] + half_obb);
                if a <= b {
                    lo[j] = a;
                    hi[j] = b;
                } else {
                    let mid = 0.5 * (a + b);
                    lo[j] = mid;
                    hi[j] = mid;
                }
            }
            (lo, hi)
        };

        for j in 0..3 {
            let tol = aamm_slack_f64(lo[j], hi[j]);
            lo[j] -= tol;
            hi[j] += tol;
        }
        Self::from_min_max(lo, hi)
    }

    /// Compute the geom's unrotated local bounds `(center, half_extents)` in the
    /// geom's own frame.
    #[inline]
    #[must_use]
    pub fn from_shape_local(shape: &SapGeomShape) -> Self {
        match shape.local_center_and_half_extents() {
            Some((center, half_extents)) => Self {
                center,
                half_extents,
            },
            None => Self::INFINITE,
        }
    }

    /// Bitmask of infinite half-extent axes (`bit k` set iff `half_extents[k]` is `+inf`).
    #[inline]
    #[must_use]
    pub fn inf_mask(&self) -> u8 {
        let mut mask = 0u8;
        if self.half_extents[0].is_infinite() {
            mask |= 1;
        }
        if self.half_extents[1].is_infinite() {
            mask |= 2;
        }
        if self.half_extents[2].is_infinite() {
            mask |= 4;
        }
        mask
    }

    /// True if any dimension is infinite.
    #[inline]
    #[must_use]
    pub fn is_infinite(&self) -> bool {
        self.inf_mask() != 0
    }

    /// True if centers are finite and half-extents are nonnegative (finite or `+inf`).
    #[inline]
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.center.iter().all(|v| v.is_finite())
            && self
                .half_extents
                .iter()
                .all(|&h| !h.is_nan() && h >= 0.0 && h != f64::NEG_INFINITY)
    }

    /// Half-surface area `xy + yz + zx` (matching MuJoCo `mj_collideTree`).
    #[inline]
    #[must_use]
    pub fn half_surface_area(&self) -> f64 {
        if self.is_infinite() {
            return f64::INFINITY;
        }
        let [x, y, z] = self.half_extents;
        x * y + y * z + z * x
    }

    /// Enclosing union of two bounding boxes.
    #[inline]
    #[must_use]
    pub fn union(&self, other: &Self) -> Self {
        let mut lo = [0.0; 3];
        let mut hi = [0.0; 3];
        let mut out_center = [0.0; 3];
        let mut out_half = [0.0; 3];
        for k in 0..3 {
            if self.half_extents[k].is_infinite() || other.half_extents[k].is_infinite() {
                out_center[k] = 0.0;
                out_half[k] = f64::INFINITY;
            } else {
                lo[k] = (self.center[k] - self.half_extents[k])
                    .min(other.center[k] - other.half_extents[k]);
                hi[k] = (self.center[k] + self.half_extents[k])
                    .max(other.center[k] + other.half_extents[k]);
                out_center[k] = 0.5 * (lo[k] + hi[k]);
                out_half[k] = (0.5 * (hi[k] - lo[k])).max(0.0);
            }
        }
        Self {
            center: out_center,
            half_extents: out_half,
        }
    }

    /// Construct tight bounds enclosing `points`, expanded outward on all 3 axes by
    /// nonnegative `pad_m` (`None` if `points` is empty, `pad_m` is invalid, or any
    /// coordinate is non-finite).
    #[must_use]
    pub fn from_points(points: &[[f64; 3]], pad_m: f64) -> Option<Self> {
        if points.is_empty() || !pad_m.is_finite() || pad_m < 0.0 {
            return None;
        }
        let p0 = points[0];
        if !(p0[0].is_finite() && p0[1].is_finite() && p0[2].is_finite()) {
            return None;
        }
        let mut lo = p0;
        let mut hi = p0;
        for p in &points[1..] {
            if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
                return None;
            }
            for k in 0..3 {
                if p[k] < lo[k] {
                    lo[k] = p[k];
                }
                if p[k] > hi[k] {
                    hi[k] = p[k];
                }
            }
        }
        for k in 0..3 {
            lo[k] -= pad_m;
            hi[k] += pad_m;
        }
        Some(Self::from_min_max(lo, hi))
    }

    /// Closed-interval AABB overlap test expanded by nonnegative `padding_m`.
    ///
    /// Infinite axes always overlap. Non-finite finite centers return `false`.
    #[inline]
    #[must_use]
    pub fn overlaps(&self, other: &Self, padding_m: f64) -> bool {
        let pad = if padding_m > 0.0 { padding_m } else { 0.0 };
        for k in 0..3 {
            if self.half_extents[k].is_infinite() || other.half_extents[k].is_infinite() {
                continue;
            }
            let dist = (self.center[k] - other.center[k]).abs();
            let limit = self.half_extents[k] + other.half_extents[k] + pad;
            if !(dist <= limit) {
                return false;
            }
        }
        true
    }
}

/// Geom descriptor consumed by [`BodyBvh`] construction and dual-BVH midphase.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MidPhaseGeom {
    /// Stable caller geom identifier.
    pub geom_id: u32,
    /// Analytic or bounded geom shape.
    pub shape: SapGeomShape,
    /// Pose relative to the owning body's local/inertial frame (used to build [`BodyBvh`]).
    pub local_pose: ColliderPose,
    /// Current pose in world coordinates (used during leaf tests and SAP AAMM).
    pub world_pose: ColliderPose,
    /// True when the geom shares its owning body's rotation matrix (`local_pose.rotation == I`),
    /// allowing leaf OBB checks to reuse the cached body-pair [`ObbRelativeFrame`].
    pub matches_body_rotation: bool,
    /// Collision type bitmask.
    pub contype: u32,
    /// Collision affinity bitmask.
    pub conaffinity: u32,
    /// Contact inclusion margin \[m\] (finite, `>= 0`).
    pub margin: f64,
    /// Contact gap \[m\] (finite, `>= 0`).
    pub gap: f64,
}

impl MidPhaseGeom {
    /// Construct a geom attached rigidly at `local_pose` on a body at `body_pose`.
    #[must_use]
    pub fn from_body_and_local(
        geom_id: u32,
        shape: SapGeomShape,
        body_pose: &ColliderPose,
        local_pose: ColliderPose,
        contype: u32,
        conaffinity: u32,
        margin: f64,
        gap: f64,
    ) -> Self {
        let world_pose = compose_pose(body_pose, &local_pose);
        let matches_body_rotation = is_identity_rot(&local_pose.rotation);
        Self {
            geom_id,
            shape,
            local_pose,
            world_pose,
            matches_body_rotation,
            contype,
            conaffinity,
            margin,
            gap,
        }
    }

    /// Update `world_pose` from a new body world pose (zero allocation).
    #[inline]
    pub fn sync_world_pose(&mut self, body_pose: &ColliderPose) {
        self.world_pose = compose_pose(body_pose, &self.local_pose);
    }

    /// Combined `margin + gap`.
    #[inline]
    #[must_use]
    pub fn combined_margin(&self) -> f64 {
        self.margin + self.gap
    }
}

#[inline]
fn compose_pose(parent: &ColliderPose, local: &ColliderPose) -> ColliderPose {
    let rp = parent.rotation;
    let rl = local.rotation;
    let p = parent.position;
    let l = local.position;
    let position = [
        p[0] + rp[0][0] * l[0] + rp[0][1] * l[1] + rp[0][2] * l[2],
        p[1] + rp[1][0] * l[0] + rp[1][1] * l[1] + rp[1][2] * l[2],
        p[2] + rp[2][0] * l[0] + rp[2][1] * l[1] + rp[2][2] * l[2],
    ];
    let mut rotation = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            rotation[i][j] = rp[i][0] * rl[0][j] + rp[i][1] * rl[1][j] + rp[i][2] * rl[2][j];
        }
    }
    ColliderPose { position, rotation }
}

#[inline]
fn is_identity_rot(r: &[[f64; 3]; 3]) -> bool {
    const TOL: f64 = 1.0e-14;
    (r[0][0] - 1.0).abs() <= TOL
        && r[0][1].abs() <= TOL
        && r[0][2].abs() <= TOL
        && r[1][0].abs() <= TOL
        && (r[1][1] - 1.0).abs() <= TOL
        && r[1][2].abs() <= TOL
        && r[2][0].abs() <= TOL
        && r[2][1].abs() <= TOL
        && (r[2][2] - 1.0).abs() <= TOL
}

/// Refusal while constructing, refitting, or querying a [`BodyBvh`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BvhError {
    /// A geom had invalid shape parameters, pose, margin, or bounds.
    InvalidGeom {
        /// Index in the supplied geom slice.
        index: usize,
        /// Human-readable reason.
        reason: &'static str,
    },
    /// Too many geoms to index with `u32`.
    TooManyGeoms {
        /// Supplied geom count.
        count: usize,
    },
    /// Dynamic BVH refit leaf slot exceeded the supplied element or bounds slice length.
    RefitOutOfBounds {
        /// Leaf slot stored in the BVH.
        leaf_slot: usize,
        /// Length of the supplied slice.
        len: usize,
    },
    /// Dynamic element refit referenced a vertex index beyond `vertices.len()`.
    InvalidVertexIndex {
        /// Element index.
        element: usize,
        /// Out-of-range vertex index.
        vertex: usize,
        /// Length of the supplied vertex slice.
        vertex_count: usize,
    },
    /// Non-finite or negative padding supplied to refit or overlap query.
    InvalidPadding {
        /// Offending padding `[m]`.
        pad_m: f64,
    },
}

impl core::fmt::Display for BvhError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidGeom { index, reason } => {
                write!(f, "BVH geom {index} refused: {reason}")
            }
            Self::TooManyGeoms { count } => {
                write!(f, "{count} geoms exceed u32 BVH indexing limit")
            }
            Self::RefitOutOfBounds { leaf_slot, len } => {
                write!(
                    f,
                    "BVH refit leaf slot {leaf_slot} out of bounds for slice length {len}"
                )
            }
            Self::InvalidVertexIndex {
                element,
                vertex,
                vertex_count,
            } => {
                write!(
                    f,
                    "BVH element {element} references vertex {vertex} >= {vertex_count}"
                )
            }
            Self::InvalidPadding { pad_m } => {
                write!(f, "BVH padding must be finite and nonnegative, got {pad_m}")
            }
        }
    }
}

impl core::error::Error for BvhError {}

/// One node in a static binary [`BodyBvh`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyBvhNode {
    /// Bounding box in the body's local frame.
    pub bounds: GeomLocalBounds,
    /// Left child index, or [`Self::NONE`] for a leaf.
    pub left: u32,
    /// Right child index, or [`Self::NONE`] for a leaf.
    pub right: u32,
    /// Index into the owning body's geom slice when `is_leaf()`, else [`Self::NONE`].
    pub leaf_geom: u32,
    /// Bitwise OR of `contype` across all leaves in this subtree.
    pub contype: u32,
    /// Bitwise OR of `conaffinity` across all leaves in this subtree.
    pub conaffinity: u32,
    /// Maximum `margin + gap` across all leaves in this subtree.
    pub max_margin: f64,
}

impl BodyBvhNode {
    /// Sentinel value for absent child or internal-node leaf index.
    pub const NONE: u32 = u32::MAX;

    /// Returns `true` iff this node is a leaf.
    #[inline]
    #[must_use]
    pub const fn is_leaf(&self) -> bool {
        self.left == Self::NONE && self.right == Self::NONE
    }
}

#[derive(Clone, Copy)]
struct BuildLeaf {
    geom_slot: u32,
    geom_id: u32,
    bounds: GeomLocalBounds,
    contype: u32,
    conaffinity: u32,
    margin: f64,
}

/// Static binary BVH enclosing one composite rigid body's collidable geoms in
/// its local/inertial frame.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BodyBvh {
    nodes: Vec<BodyBvhNode>,
    unbounded_leaves: Vec<u32>,
    collidable_count: usize,
    single_geom: Option<u32>,
    max_depth: usize,
    root_contype: u32,
    root_conaffinity: u32,
}

impl BodyBvh {
    /// Empty BVH containing no collidable geoms.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            nodes: Vec::new(),
            unbounded_leaves: Vec::new(),
            collidable_count: 0,
            single_geom: None,
            max_depth: 0,
            root_contype: 0,
            root_conaffinity: 0,
        }
    }

    /// Build a static BVH for a body's geoms using each geom's `local_pose`.
    ///
    /// Non-collidable geoms (`contype == 0 && conaffinity == 0`) are excluded
    /// from the dynamic hierarchy. Unbounded `Plane` geoms are separated into
    /// [`Self::unbounded_leaves`] so finite subtrees stay tight.
    pub fn build(geoms: &[MidPhaseGeom]) -> Result<Self, BvhError> {
        if geoms.len() >= u32::MAX as usize {
            return Err(BvhError::TooManyGeoms { count: geoms.len() });
        }
        let mut leaves = Vec::with_capacity(geoms.len());
        let mut unbounded_leaves = Vec::new();
        let mut root_contype = 0u32;
        let mut root_conaffinity = 0u32;
        let mut last_collidable: Option<u32> = None;
        let mut collidable_count = 0usize;

        for (idx, g) in geoms.iter().enumerate() {
            if let Err(reason) = g.shape.validate() {
                return Err(BvhError::InvalidGeom { index: idx, reason });
            }
            if !g.margin.is_finite() || g.margin < 0.0 {
                return Err(BvhError::InvalidGeom {
                    index: idx,
                    reason: "margin must be finite and nonnegative",
                });
            }
            if !g.gap.is_finite() || g.gap < 0.0 {
                return Err(BvhError::InvalidGeom {
                    index: idx,
                    reason: "gap must be finite and nonnegative",
                });
            }
            if !pose_is_finite(&g.local_pose) {
                return Err(BvhError::InvalidGeom {
                    index: idx,
                    reason: "local_pose must be finite",
                });
            }
            if !is_collidable_mask(g.contype, g.conaffinity) {
                continue;
            }
            let slot = idx as u32;
            collidable_count += 1;
            last_collidable = Some(slot);
            root_contype |= g.contype;
            root_conaffinity |= g.conaffinity;

            if g.shape.is_plane() {
                unbounded_leaves.push(slot);
            } else {
                let bounds = GeomLocalBounds::from_shape_in_body_frame(&g.shape, &g.local_pose);
                leaves.push(BuildLeaf {
                    geom_slot: slot,
                    geom_id: g.geom_id,
                    bounds,
                    contype: g.contype,
                    conaffinity: g.conaffinity,
                    margin: g.margin + g.gap,
                });
            }
        }

        // Canonicalize unbounded leaf order by geom_id for permutation determinism.
        unbounded_leaves.sort_unstable_by_key(|&slot| geoms[slot as usize].geom_id);

        let mut nodes = if leaves.is_empty() {
            Vec::new()
        } else {
            Vec::with_capacity(2 * leaves.len() - 1)
        };
        let max_depth = if leaves.is_empty() {
            0
        } else {
            let mut max_d = 0usize;
            build_recursive(&mut leaves, &mut nodes, 0, &mut max_d);
            max_d
        };

        let single_geom = if collidable_count == 1 {
            last_collidable
        } else {
            None
        };

        Ok(Self {
            nodes,
            unbounded_leaves,
            collidable_count,
            single_geom,
            max_depth,
            root_contype,
            root_conaffinity,
        })
    }

    /// Build a BVH directly from precomputed `(geom_id, local_bounds, contype, conaffinity, margin)` tuples.
    pub fn build_from_bounds(
        entries: &[(u32, GeomLocalBounds, u32, u32, f64)],
    ) -> Result<Self, BvhError> {
        if entries.len() >= u32::MAX as usize {
            return Err(BvhError::TooManyGeoms {
                count: entries.len(),
            });
        }
        let mut leaves = Vec::with_capacity(entries.len());
        let mut unbounded_leaves = Vec::new();
        let mut root_contype = 0u32;
        let mut root_conaffinity = 0u32;
        let mut last_collidable = None;
        let mut collidable_count = 0usize;

        for (idx, &(geom_id, bounds, contype, conaffinity, margin)) in entries.iter().enumerate() {
            if !bounds.is_valid() {
                return Err(BvhError::InvalidGeom {
                    index: idx,
                    reason: "bounds must have finite center and nonnegative half-extents",
                });
            }
            if !margin.is_finite() || margin < 0.0 {
                return Err(BvhError::InvalidGeom {
                    index: idx,
                    reason: "margin must be finite and nonnegative",
                });
            }
            if !is_collidable_mask(contype, conaffinity) {
                continue;
            }
            let slot = idx as u32;
            collidable_count += 1;
            last_collidable = Some(slot);
            root_contype |= contype;
            root_conaffinity |= conaffinity;
            if bounds.is_infinite() {
                unbounded_leaves.push(slot);
            } else {
                leaves.push(BuildLeaf {
                    geom_slot: slot,
                    geom_id,
                    bounds,
                    contype,
                    conaffinity,
                    margin,
                });
            }
        }
        unbounded_leaves.sort_unstable_by_key(|&slot| entries[slot as usize].0);
        let mut nodes = if leaves.is_empty() {
            Vec::new()
        } else {
            Vec::with_capacity(2 * leaves.len() - 1)
        };
        let max_depth = if leaves.is_empty() {
            0
        } else {
            let mut max_d = 0usize;
            build_recursive(&mut leaves, &mut nodes, 0, &mut max_d);
            max_d
        };
        Ok(Self {
            nodes,
            unbounded_leaves,
            collidable_count,
            single_geom: if collidable_count == 1 {
                last_collidable
            } else {
                None
            },
            max_depth,
            root_contype,
            root_conaffinity,
        })
    }

    /// Flat array of BVH nodes (`nodes[0]` is the root when non-empty).
    #[inline]
    #[must_use]
    pub fn nodes(&self) -> &[BodyBvhNode] {
        &self.nodes
    }

    /// Indices (into the owning body's geom slice) of collidable unbounded `Plane` geoms.
    #[inline]
    #[must_use]
    pub fn unbounded_leaves(&self) -> &[u32] {
        &self.unbounded_leaves
    }

    /// Total number of collidable geoms (finite + unbounded).
    #[inline]
    #[must_use]
    pub const fn collidable_count(&self) -> usize {
        self.collidable_count
    }

    /// If this body has exactly one collidable geom, returns its slice index
    /// so midphase can bypass tree traversal.
    #[inline]
    #[must_use]
    pub const fn single_collidable_geom(&self) -> Option<u32> {
        self.single_geom
    }

    /// Maximum edge depth from root (`0` for empty or single-leaf trees).
    #[inline]
    #[must_use]
    pub const fn max_depth(&self) -> usize {
        self.max_depth
    }

    /// True if the body has zero collidable geoms.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.collidable_count == 0
    }

    /// Bitwise OR of `contype` across all collidable geoms on this body.
    #[inline]
    #[must_use]
    pub const fn root_contype(&self) -> u32 {
        self.root_contype
    }

    /// Bitwise OR of `conaffinity` across all collidable geoms on this body.
    #[inline]
    #[must_use]
    pub const fn root_conaffinity(&self) -> u32 {
        self.root_conaffinity
    }

    /// Build a BVH directly over fixed-arity deformable mesh elements (1D rod segments `K = 2`,
    /// 2D shell triangles `K = 3`, or 3D tetrahedra `K = 4`) padded by `pad_m >= 0`.
    ///
    /// Leaf slot `e` corresponds directly to `elements[e]`, enabling zero-allocation
    /// in-place [`Self::refit_from_fixed_elements`] updates as vertices deform.
    ///
    /// # Errors
    /// Refuses `K == 0`, invalid `pad_m`, out-of-range vertex indices, or non-finite vertices.
    pub fn build_from_fixed_elements<const K: usize>(
        vertices: &[[f64; 3]],
        elements: &[[usize; K]],
        pad_m: f64,
        contype: u32,
        conaffinity: u32,
    ) -> Result<Self, BvhError> {
        if K == 0 {
            return Err(BvhError::InvalidGeom {
                index: 0,
                reason: "element arity K must be >= 1",
            });
        }
        if !pad_m.is_finite() || pad_m < 0.0 {
            return Err(BvhError::InvalidPadding { pad_m });
        }
        if elements.len() >= u32::MAX as usize {
            return Err(BvhError::TooManyGeoms {
                count: elements.len(),
            });
        }
        let mut entries = Vec::with_capacity(elements.len());
        for (e, elem) in elements.iter().enumerate() {
            let bounds = fixed_element_bounds(e, vertices, elem, pad_m)?;
            entries.push((e as u32, bounds, contype, conaffinity, 0.0));
        }
        Self::build_from_bounds(&entries)
    }

    /// Zero-allocation reverse-DFS-preorder bottom-up dynamic BVH refit from updated
    /// per-slot bounding boxes (MuJoCo `updateDynamicBVH`, `engine_core_smooth.c:605-646`).
    ///
    /// Because [`Self::build`] and [`Self::build_from_bounds`] emit nodes in strict DFS
    /// preorder (`left > i` and `right > i` for every internal node `i`), a single backward
    /// pass over `nodes` updates all leaves and internal unions in `O(N)` time with zero
    /// scratch stack and zero heap allocations. Atomic on failure: validates all referenced
    /// leaves before modifying any node.
    ///
    /// # Errors
    /// Refuses out-of-bounds leaf slots or invalid/infinite leaf bounds.
    pub fn refit_from_bounds(&mut self, leaf_bounds: &[GeomLocalBounds]) -> Result<(), BvhError> {
        for node in &self.nodes {
            if node.is_leaf() {
                let slot = node.leaf_geom as usize;
                let Some(b) = leaf_bounds.get(slot) else {
                    return Err(BvhError::RefitOutOfBounds {
                        leaf_slot: slot,
                        len: leaf_bounds.len(),
                    });
                };
                if !b.is_valid() || b.is_infinite() {
                    return Err(BvhError::InvalidGeom {
                        index: slot,
                        reason: "dynamic BVH leaf bounds must be finite and valid",
                    });
                }
            }
        }
        for i in (0..self.nodes.len()).rev() {
            if self.nodes[i].is_leaf() {
                let slot = self.nodes[i].leaf_geom as usize;
                self.nodes[i].bounds = leaf_bounds[slot];
            } else {
                let l = self.nodes[i].left as usize;
                let r = self.nodes[i].right as usize;
                debug_assert!(l > i && r > i, "BodyBvh must preserve strict DFS preorder");
                let merged = self.nodes[l].bounds.union(&self.nodes[r].bounds);
                self.nodes[i].bounds = merged;
            }
        }
        Ok(())
    }

    /// Zero-allocation reverse-DFS-preorder bottom-up dynamic BVH refit directly from
    /// deformed mesh vertex positions and fixed-arity elements (`K = 2, 3, 4`) padded by `pad_m`
    /// (MuJoCo `flexElemAABB` + `updateDynamicBVH`).
    ///
    /// Atomic on failure: validates `pad_m`, element slots, vertex indices, and finiteness
    /// before mutating any BVH node.
    ///
    /// # Errors
    /// Refuses `K == 0`, invalid `pad_m`, out-of-range element or vertex indices, or non-finite vertices.
    pub fn refit_from_fixed_elements<const K: usize>(
        &mut self,
        vertices: &[[f64; 3]],
        elements: &[[usize; K]],
        pad_m: f64,
    ) -> Result<(), BvhError> {
        if K == 0 {
            return Err(BvhError::InvalidGeom {
                index: 0,
                reason: "element arity K must be >= 1",
            });
        }
        if !pad_m.is_finite() || pad_m < 0.0 {
            return Err(BvhError::InvalidPadding { pad_m });
        }
        for node in &self.nodes {
            if node.is_leaf() {
                let slot = node.leaf_geom as usize;
                let Some(elem) = elements.get(slot) else {
                    return Err(BvhError::RefitOutOfBounds {
                        leaf_slot: slot,
                        len: elements.len(),
                    });
                };
                let _ = fixed_element_bounds(slot, vertices, elem, pad_m)?;
            }
        }
        for i in (0..self.nodes.len()).rev() {
            if self.nodes[i].is_leaf() {
                let slot = self.nodes[i].leaf_geom as usize;
                // Already validated above.
                self.nodes[i].bounds =
                    fixed_element_bounds(slot, vertices, &elements[slot], pad_m)?;
            } else {
                let l = self.nodes[i].left as usize;
                let r = self.nodes[i].right as usize;
                debug_assert!(l > i && r > i, "BodyBvh must preserve strict DFS preorder");
                let merged = self.nodes[l].bounds.union(&self.nodes[r].bounds);
                self.nodes[i].bounds = merged;
            }
        }
        Ok(())
    }

    /// Query all collidable leaf slots whose bounding box overlaps `query` expanded by
    /// `padding_m`, using caller-supplied `stack` scratch for zero warm heap allocations.
    ///
    /// Results are cleared and sorted deterministically ascending. Unbounded plane leaves
    /// are included unconditionally.
    ///
    /// # Errors
    /// Refuses invalid `query` bounds or invalid `padding_m`.
    pub fn query_aabb_overlaps_with_scratch(
        &self,
        query: &GeomLocalBounds,
        padding_m: f64,
        stack: &mut Vec<u32>,
        out: &mut Vec<u32>,
    ) -> Result<(), BvhError> {
        if !query.is_valid() {
            return Err(BvhError::InvalidGeom {
                index: 0,
                reason: "query bounds must be valid",
            });
        }
        if !padding_m.is_finite() || padding_m < 0.0 {
            return Err(BvhError::InvalidPadding { pad_m: padding_m });
        }
        out.clear();
        out.extend_from_slice(&self.unbounded_leaves);
        if self.nodes.is_empty() {
            out.sort_unstable();
            return Ok(());
        }
        stack.clear();
        stack.push(0);
        while let Some(idx) = stack.pop() {
            let node = &self.nodes[idx as usize];
            if !node.bounds.overlaps(query, padding_m + node.max_margin) {
                continue;
            }
            if node.is_leaf() {
                out.push(node.leaf_geom);
            } else {
                if node.right != BodyBvhNode::NONE {
                    stack.push(node.right);
                }
                if node.left != BodyBvhNode::NONE {
                    stack.push(node.left);
                }
            }
        }
        out.sort_unstable();
        Ok(())
    }

    /// Convenience wrapper around [`Self::query_aabb_overlaps_with_scratch`].
    pub fn query_aabb_overlaps(
        &self,
        query: &GeomLocalBounds,
        padding_m: f64,
        out: &mut Vec<u32>,
    ) -> Result<(), BvhError> {
        let mut stack = Vec::with_capacity(self.max_depth + 4);
        self.query_aabb_overlaps_with_scratch(query, padding_m, &mut stack, out)
    }

    /// MuJoCo-style 3-way BVH self-collision midphase (`(left, left)`, `(right, right)`,
    /// `(left, right)`) over finite leaves, reusing `stack` scratch for zero warm allocations.
    ///
    /// Emits every unordered overlapping finite leaf pair `(lo, hi)` with `lo < hi` that
    /// satisfies `(contype, conaffinity)` bitmask compatibility and `!should_skip(lo, hi)`
    /// (for instance, skipping topologically adjacent mesh elements sharing a vertex or
    /// all-pinned element pairs). Every pair is visited at most once and sorted canonically
    /// ascending in `out`.
    ///
    /// # Errors
    /// Refuses non-finite or negative `padding_m`.
    pub fn query_self_overlaps_with_scratch(
        &self,
        padding_m: f64,
        mut should_skip: impl FnMut(u32, u32) -> bool,
        stack: &mut Vec<(u32, u32)>,
        out: &mut Vec<(u32, u32)>,
    ) -> Result<(), BvhError> {
        if !padding_m.is_finite() || padding_m < 0.0 {
            return Err(BvhError::InvalidPadding { pad_m: padding_m });
        }
        out.clear();
        if self.nodes.len() < 3 {
            return Ok(());
        }
        stack.clear();
        stack.push((0, 0));
        while let Some((ia, ib)) = stack.pop() {
            if ia == ib {
                let node = &self.nodes[ia as usize];
                if node.is_leaf() {
                    continue;
                }
                if !bitmask_allows(node.contype, node.conaffinity, node.contype, node.conaffinity) {
                    continue;
                }
                let l = node.left;
                let r = node.right;
                if r != BodyBvhNode::NONE {
                    stack.push((r, r));
                }
                if l != BodyBvhNode::NONE {
                    stack.push((l, l));
                }
                if l != BodyBvhNode::NONE && r != BodyBvhNode::NONE {
                    stack.push((l, r));
                }
                continue;
            }
            let na = &self.nodes[ia as usize];
            let nb = &self.nodes[ib as usize];
            if !bitmask_allows(na.contype, na.conaffinity, nb.contype, nb.conaffinity) {
                continue;
            }
            if !na
                .bounds
                .overlaps(&nb.bounds, padding_m + na.max_margin + nb.max_margin)
            {
                continue;
            }
            match (na.is_leaf(), nb.is_leaf()) {
                (true, true) => {
                    let sa = na.leaf_geom;
                    let sb = nb.leaf_geom;
                    if sa != sb {
                        let (lo, hi) = if sa < sb { (sa, sb) } else { (sb, sa) };
                        if !should_skip(lo, hi) {
                            out.push((lo, hi));
                        }
                    }
                }
                (true, false) => {
                    if nb.right != BodyBvhNode::NONE {
                        stack.push((ia, nb.right));
                    }
                    if nb.left != BodyBvhNode::NONE {
                        stack.push((ia, nb.left));
                    }
                }
                (false, true) => {
                    if na.right != BodyBvhNode::NONE {
                        stack.push((na.right, ib));
                    }
                    if na.left != BodyBvhNode::NONE {
                        stack.push((na.left, ib));
                    }
                }
                (false, false) => {
                    if na.bounds.half_surface_area() >= nb.bounds.half_surface_area() {
                        if na.right != BodyBvhNode::NONE {
                            stack.push((na.right, ib));
                        }
                        if na.left != BodyBvhNode::NONE {
                            stack.push((na.left, ib));
                        }
                    } else {
                        if nb.right != BodyBvhNode::NONE {
                            stack.push((ia, nb.right));
                        }
                        if nb.left != BodyBvhNode::NONE {
                            stack.push((ia, nb.left));
                        }
                    }
                }
            }
        }
        out.sort_unstable();
        Ok(())
    }

    /// Convenience wrapper around [`Self::query_self_overlaps_with_scratch`].
    pub fn query_self_overlaps(
        &self,
        padding_m: f64,
        should_skip: impl FnMut(u32, u32) -> bool,
        out: &mut Vec<(u32, u32)>,
    ) -> Result<(), BvhError> {
        let mut stack = Vec::with_capacity(2 * self.max_depth + 8);
        self.query_self_overlaps_with_scratch(padding_m, should_skip, &mut stack, out)
    }
}

fn fixed_element_bounds<const K: usize>(
    elem_idx: usize,
    vertices: &[[f64; 3]],
    elem: &[usize; K],
    pad_m: f64,
) -> Result<GeomLocalBounds, BvhError> {
    let v0_idx = elem[0];
    let Some(&p0) = vertices.get(v0_idx) else {
        return Err(BvhError::InvalidVertexIndex {
            element: elem_idx,
            vertex: v0_idx,
            vertex_count: vertices.len(),
        });
    };
    if !(p0[0].is_finite() && p0[1].is_finite() && p0[2].is_finite()) {
        return Err(BvhError::InvalidGeom {
            index: elem_idx,
            reason: "element vertex coordinate must be finite",
        });
    }
    let mut lo = p0;
    let mut hi = p0;
    for &vi in &elem[1..] {
        let Some(&p) = vertices.get(vi) else {
            return Err(BvhError::InvalidVertexIndex {
                element: elem_idx,
                vertex: vi,
                vertex_count: vertices.len(),
            });
        };
        if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
            return Err(BvhError::InvalidGeom {
                index: elem_idx,
                reason: "element vertex coordinate must be finite",
            });
        }
        for k in 0..3 {
            if p[k] < lo[k] {
                lo[k] = p[k];
            }
            if p[k] > hi[k] {
                hi[k] = p[k];
            }
        }
    }
    for k in 0..3 {
        lo[k] -= pad_m;
        hi[k] += pad_m;
    }
    Ok(GeomLocalBounds::from_min_max(lo, hi))
}

fn build_recursive(
    leaves: &mut [BuildLeaf],
    nodes: &mut Vec<BodyBvhNode>,
    depth: usize,
    max_depth: &mut usize,
) -> u32 {
    if depth > *max_depth {
        *max_depth = depth;
    }
    let node_idx = nodes.len() as u32;
    if leaves.len() == 1 {
        let leaf = leaves[0];
        nodes.push(BodyBvhNode {
            bounds: leaf.bounds,
            left: BodyBvhNode::NONE,
            right: BodyBvhNode::NONE,
            leaf_geom: leaf.geom_slot,
            contype: leaf.contype,
            conaffinity: leaf.conaffinity,
            max_margin: leaf.margin,
        });
        return node_idx;
    }

    let mut total_bounds = leaves[0].bounds;
    let mut c_min = leaves[0].bounds.center;
    let mut c_max = leaves[0].bounds.center;
    let mut contype = 0u32;
    let mut conaffinity = 0u32;
    let mut max_margin = 0.0_f64;
    for leaf in leaves.iter() {
        total_bounds = total_bounds.union(&leaf.bounds);
        contype |= leaf.contype;
        conaffinity |= leaf.conaffinity;
        if leaf.margin > max_margin {
            max_margin = leaf.margin;
        }
        for k in 0..3 {
            c_min[k] = c_min[k].min(leaf.bounds.center[k]);
            c_max[k] = c_max[k].max(leaf.bounds.center[k]);
        }
    }

    // Reserve placeholder so preorder layout puts children near parents.
    nodes.push(BodyBvhNode {
        bounds: total_bounds,
        left: BodyBvhNode::NONE,
        right: BodyBvhNode::NONE,
        leaf_geom: BodyBvhNode::NONE,
        contype,
        conaffinity,
        max_margin,
    });

    let mid = partition_leaves(leaves, c_min, c_max);
    let (left_slice, right_slice) = leaves.split_at_mut(mid);
    let left_idx = build_recursive(left_slice, nodes, depth + 1, max_depth);
    let right_idx = build_recursive(right_slice, nodes, depth + 1, max_depth);
    nodes[node_idx as usize].left = left_idx;
    nodes[node_idx as usize].right = right_idx;
    node_idx
}

fn partition_leaves(leaves: &mut [BuildLeaf], c_min: [f64; 3], c_max: [f64; 3]) -> usize {
    let n = leaves.len();
    let ext = [
        c_max[0] - c_min[0],
        c_max[1] - c_min[1],
        c_max[2] - c_min[2],
    ];

    if n > 8 {
        let mut best_cost = f64::INFINITY;
        let mut best_axis = None;
        let mut best_split_coord = 0.0_f64;

        for axis in 0..3 {
            let span = ext[axis];
            if !(span > 0.0) || !span.is_finite() {
                continue;
            }
            let scale = (SAH_BINS as f64) / span;
            let mut bin_count = [0usize; SAH_BINS];
            let mut bin_bounds: [Option<GeomLocalBounds>; SAH_BINS] = [None; SAH_BINS];

            for leaf in leaves.iter() {
                let raw = ((leaf.bounds.center[axis] - c_min[axis]) * scale) as usize;
                let b = raw.min(SAH_BINS - 1);
                bin_count[b] += 1;
                bin_bounds[b] = Some(match bin_bounds[b] {
                    Some(prev) => prev.union(&leaf.bounds),
                    None => leaf.bounds,
                });
            }

            let mut left_area = [0.0_f64; SAH_BINS - 1];
            let mut left_cnt = [0usize; SAH_BINS - 1];
            let mut acc_bounds: Option<GeomLocalBounds> = None;
            let mut acc_cnt = 0usize;
            for i in 0..(SAH_BINS - 1) {
                acc_cnt += bin_count[i];
                if let Some(bb) = bin_bounds[i] {
                    acc_bounds = Some(match acc_bounds {
                        Some(prev) => prev.union(&bb),
                        None => bb,
                    });
                }
                left_cnt[i] = acc_cnt;
                left_area[i] = acc_bounds.map_or(0.0, |b| b.half_surface_area());
            }

            let mut right_bounds: Option<GeomLocalBounds> = None;
            let mut right_cnt = 0usize;
            for i in (1..SAH_BINS).rev() {
                right_cnt += bin_count[i];
                if let Some(bb) = bin_bounds[i] {
                    right_bounds = Some(match right_bounds {
                        Some(prev) => prev.union(&bb),
                        None => bb,
                    });
                }
                let lc = left_cnt[i - 1];
                if lc == 0 || right_cnt == 0 {
                    continue;
                }
                let r_area = right_bounds.map_or(0.0, |b| b.half_surface_area());
                let cost = (lc as f64) * left_area[i - 1] + (right_cnt as f64) * r_area;
                if cost < best_cost {
                    best_cost = cost;
                    best_axis = Some(axis);
                    best_split_coord = c_min[axis] + (i as f64) * (span / (SAH_BINS as f64));
                }
            }
        }

        if let Some(axis) = best_axis {
            // Canonical sort before partitioning ensures permutation invariance.
            leaves.sort_unstable_by(|a, b| {
                a.bounds.center[axis]
                    .total_cmp(&b.bounds.center[axis])
                    .then_with(|| a.geom_id.cmp(&b.geom_id))
            });
            let split = leaves.partition_point(|l| l.bounds.center[axis] < best_split_coord);
            if split > 0 && split < n {
                return split;
            }
        }
    }

    // Longest-axis median fallback (or deterministic geom_id split if centroids coincide).
    let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
        0
    } else if ext[1] >= ext[2] {
        1
    } else {
        2
    };
    leaves.sort_unstable_by(|a, b| {
        a.bounds.center[axis]
            .total_cmp(&b.bounds.center[axis])
            .then_with(|| a.geom_id.cmp(&b.geom_id))
    });
    n / 2
}

#[inline]
fn pose_is_finite(pose: &ColliderPose) -> bool {
    pose.position.iter().all(|v| v.is_finite())
        && pose
            .rotation
            .iter()
            .all(|row| row.iter().all(|v| v.is_finite()))
}

/// Precomputed relative transform between two oriented bounding box frames
/// (matching MuJoCo `mjOBBFrame`, `engine_collision_driver.c:1345-1404`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObbRelativeFrame {
    /// Relative rotation `R = R1^T * R2`.
    pub r: [[f64; 3]; 3],
    /// Entrywise absolute value `|R|`.
    pub abs_r: [[f64; 3]; 3],
    /// `t1 = R1^T * (p2 - p1)`.
    pub t1: [f64; 3],
    /// `t2 = R2^T * (p2 - p1)`.
    pub t2: [f64; 3],
}

impl ObbRelativeFrame {
    /// Compute the relative OBB frame between `pose1` and `pose2` (`None` = world identity).
    #[must_use]
    pub fn between(pose1: Option<&ColliderPose>, pose2: Option<&ColliderPose>) -> Self {
        let mut r = [[0.0; 3]; 3];
        match (pose1, pose2) {
            (Some(p1), Some(p2)) => {
                let r1 = p1.rotation;
                let r2 = p2.rotation;
                for i in 0..3 {
                    for j in 0..3 {
                        r[i][j] = r1[0][i] * r2[0][j] + r1[1][i] * r2[1][j] + r1[2][i] * r2[2][j];
                    }
                }
            }
            (Some(p1), None) => {
                let r1 = p1.rotation;
                for i in 0..3 {
                    for j in 0..3 {
                        r[i][j] = r1[j][i];
                    }
                }
            }
            (None, Some(p2)) => {
                r = p2.rotation;
            }
            (None, None) => {
                r = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            }
        }
        let abs_r = [
            [r[0][0].abs(), r[0][1].abs(), r[0][2].abs()],
            [r[1][0].abs(), r[1][1].abs(), r[1][2].abs()],
            [r[2][0].abs(), r[2][1].abs(), r[2][2].abs()],
        ];
        let p1 = pose1.map_or([0.0; 3], |p| p.position);
        let p2 = pose2.map_or([0.0; 3], |p| p.position);
        let dp = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
        let t1 = match pose1 {
            Some(p) => mul_transpose_vec(&p.rotation, dp),
            None => dp,
        };
        let t2 = match pose2 {
            Some(p) => mul_transpose_vec(&p.rotation, dp),
            None => dp,
        };
        Self { r, abs_r, t1, t2 }
    }
}

#[inline]
fn mul_transpose_vec(r: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        r[0][0] * v[0] + r[1][0] * v[1] + r[2][0] * v[2],
        r[0][1] * v[0] + r[1][1] * v[1] + r[2][1] * v[2],
        r[0][2] * v[0] + r[1][2] * v[1] + r[2][2] * v[2],
    ]
}

#[inline]
fn sep_obb_axes_1(
    r: &[[f64; 3]; 3],
    abs_r: &[[f64; 3]; 3],
    t1: [f64; 3],
    b1: &GeomLocalBounds,
    b2: &GeomLocalBounds,
    margin: f64,
) -> bool {
    let c1 = b1.center;
    let s1 = b1.half_extents;
    let c2 = b2.center;
    let s2 = b2.half_extents;
    for i in 0..3 {
        if s1[i].is_infinite() {
            continue;
        }
        let rc2 = r[i][0] * c2[0] + r[i][1] * c2[1] + r[i][2] * c2[2];
        let dist = ((t1[i] + rc2) - c1[i]).abs();
        let rs2 = abs_r[i][0] * s2[0] + abs_r[i][1] * s2[1] + abs_r[i][2] * s2[2];
        let lhs = s1[i] + rs2 + margin;
        let tol = AAMM_EPS_F64 * (1.0 + lhs.abs().max(dist));
        if lhs + tol < dist {
            return true;
        }
    }
    false
}

#[inline]
fn sep_obb_axes_2(
    r: &[[f64; 3]; 3],
    abs_r: &[[f64; 3]; 3],
    t2: [f64; 3],
    b1: &GeomLocalBounds,
    b2: &GeomLocalBounds,
    margin: f64,
) -> bool {
    let c1 = b1.center;
    let s1 = b1.half_extents;
    let c2 = b2.center;
    let s2 = b2.half_extents;
    for i in 0..3 {
        if s2[i].is_infinite() {
            continue;
        }
        let rtc1 = r[0][i] * c1[0] + r[1][i] * c1[1] + r[2][i] * c1[2];
        let dist = ((t2[i] - rtc1) + c2[i]).abs();
        let rs1 = abs_r[0][i] * s1[0] + abs_r[1][i] * s1[1] + abs_r[2][i] * s1[2];
        let lhs = s2[i] + rs1 + margin;
        let tol = AAMM_EPS_F64 * (1.0 + lhs.abs().max(dist));
        if lhs + tol < dist {
            return true;
        }
    }
    false
}

/// 6-axis OBB SAT test (3 face normals from each box) using a precomputed
/// [`ObbRelativeFrame`]. Returns `true` if overlapping (or flush within ULP slack),
/// `false` if strictly separated.
#[inline]
#[must_use]
pub fn collide_obb_frame(
    b1: &GeomLocalBounds,
    b2: &GeomLocalBounds,
    margin: f64,
    frame: &ObbRelativeFrame,
) -> bool {
    let mask1 = b1.inf_mask();
    let mask2 = b2.inf_mask();
    if mask1 == 7 || mask2 == 7 || (mask1 != 0 && mask2 != 0) {
        return true;
    }
    if mask2 == 0 && sep_obb_axes_1(&frame.r, &frame.abs_r, frame.t1, b1, b2, margin) {
        return false;
    }
    if mask1 == 0 && sep_obb_axes_2(&frame.r, &frame.abs_r, frame.t2, b1, b2, margin) {
        return false;
    }
    true
}

/// 6-axis OBB SAT leaf test between two posed bounding boxes.
///
/// Reuses `cached_frame.r` / `cached_frame.abs_r` when supplied (when both
/// leaf geoms share their parent bodies' rotation matrices).
#[inline]
#[must_use]
pub fn collide_obb_leaf(
    b1: &GeomLocalBounds,
    b2: &GeomLocalBounds,
    pose1: &ColliderPose,
    pose2: &ColliderPose,
    margin: f64,
    cached_frame: Option<&ObbRelativeFrame>,
) -> bool {
    let mask1 = b1.inf_mask();
    let mask2 = b2.inf_mask();
    if mask1 == 7 || mask2 == 7 || (mask1 != 0 && mask2 != 0) {
        return true;
    }
    let (r, abs_r) = if let Some(f) = cached_frame {
        (f.r, f.abs_r)
    } else {
        let mut r = [[0.0; 3]; 3];
        let r1 = pose1.rotation;
        let r2 = pose2.rotation;
        for i in 0..3 {
            for j in 0..3 {
                r[i][j] = r1[0][i] * r2[0][j] + r1[1][i] * r2[1][j] + r1[2][i] * r2[2][j];
            }
        }
        let abs_r = [
            [r[0][0].abs(), r[0][1].abs(), r[0][2].abs()],
            [r[1][0].abs(), r[1][1].abs(), r[1][2].abs()],
            [r[2][0].abs(), r[2][1].abs(), r[2][2].abs()],
        ];
        (r, abs_r)
    };

    let dp = [
        pose2.position[0] - pose1.position[0],
        pose2.position[1] - pose1.position[1],
        pose2.position[2] - pose1.position[2],
    ];
    if mask2 == 0 {
        let t1 = mul_transpose_vec(&pose1.rotation, dp);
        if sep_obb_axes_1(&r, &abs_r, t1, b1, b2, margin) {
            return false;
        }
    }
    if mask1 == 0 {
        let t2 = mul_transpose_vec(&pose2.rotation, dp);
        if sep_obb_axes_2(&r, &abs_r, t2, b1, b2, margin) {
            return false;
        }
    }
    true
}

/// 6-axis SAT test between a posed OBB (`b1`, `pose1`) and a world-aligned AABB (`world_aabb`).
#[inline]
#[must_use]
pub fn collide_obb_aabb(
    b1: &GeomLocalBounds,
    pose1: &ColliderPose,
    world_aabb: &GeomLocalBounds,
    margin: f64,
) -> bool {
    let mask1 = b1.inf_mask();
    let mask2 = world_aabb.inf_mask();
    if mask1 == 7 || mask2 == 7 || (mask1 != 0 && mask2 != 0) {
        return true;
    }
    let rot = pose1.rotation;
    let pos = pose1.position;
    if mask2 == 0 {
        let dp = [
            world_aabb.center[0] - pos[0],
            world_aabb.center[1] - pos[1],
            world_aabb.center[2] - pos[2],
        ];
        for i in 0..3 {
            if b1.half_extents[i].is_infinite() {
                continue;
            }
            let m0 = rot[0][i];
            let m1 = rot[1][i];
            let m2 = rot[2][i];
            let dist = ((m0 * dp[0] + m1 * dp[1] + m2 * dp[2]) - b1.center[i]).abs();
            let rs2 = m0.abs() * world_aabb.half_extents[0]
                + m1.abs() * world_aabb.half_extents[1]
                + m2.abs() * world_aabb.half_extents[2];
            let lhs = b1.half_extents[i] + rs2 + margin;
            let tol = AAMM_EPS_F64 * (1.0 + lhs.abs().max(dist));
            if lhs + tol < dist {
                return false;
            }
        }
    }
    if mask1 == 0 {
        for i in 0..3 {
            if world_aabb.half_extents[i].is_infinite() {
                continue;
            }
            let row = rot[i];
            let wc1 =
                pos[i] + row[0] * b1.center[0] + row[1] * b1.center[1] + row[2] * b1.center[2];
            let rs1 = row[0].abs() * b1.half_extents[0]
                + row[1].abs() * b1.half_extents[1]
                + row[2].abs() * b1.half_extents[2];
            let dist = (world_aabb.center[i] - wc1).abs();
            let lhs = world_aabb.half_extents[i] + rs1 + margin;
            let tol = AAMM_EPS_F64 * (1.0 + lhs.abs().max(dist));
            if lhs + tol < dist {
                return false;
            }
        }
    }
    true
}

/// Conservative bounding-sphere / half-space pre-filter between two posed geoms
/// (with ULP slack so zero-margin flush contacts never suffer false pruning).
///
/// Returns `false` for two infinite `Plane` geoms (no contact model).
#[inline]
#[must_use]
pub fn leaf_sphere_overlap(g1: &MidPhaseGeom, g2: &MidPhaseGeom, bound: f64) -> bool {
    match (g1.shape.bounding_radius(), g2.shape.bounding_radius()) {
        (None, None) => false, // plane-plane has no contact model
        (None, Some(r2)) => plane_sphere_overlap(&g1.world_pose, g2.world_pose.position, r2, bound),
        (Some(r1), None) => plane_sphere_overlap(&g2.world_pose, g1.world_pose.position, r1, bound),
        (Some(r1), Some(r2)) => {
            let dx = g2.world_pose.position[0] - g1.world_pose.position[0];
            let dy = g2.world_pose.position[1] - g1.world_pose.position[1];
            let dz = g2.world_pose.position[2] - g1.world_pose.position[2];
            let sum = r1 + r2 + bound;
            let scale = sum.abs().max(dx.abs()).max(dy.abs()).max(dz.abs());
            let reach = sum + AAMM_EPS_F64 * (1.0 + scale);
            if reach < 0.0 {
                return false;
            }
            !(dx * dx + dy * dy + dz * dz > reach * reach)
        }
    }
}

/// Half-space signed distance test for a `Plane` (`local z <= 0` solid, outward
/// normal = column 2 of `plane_pose.rotation`) against a bounding sphere.
#[inline]
#[must_use]
fn plane_sphere_overlap(
    plane_pose: &ColliderPose,
    sphere_pos: [f64; 3],
    radius: f64,
    bound: f64,
) -> bool {
    let n = [
        plane_pose.rotation[0][2],
        plane_pose.rotation[1][2],
        plane_pose.rotation[2][2],
    ];
    let dx = sphere_pos[0] - plane_pose.position[0];
    let dy = sphere_pos[1] - plane_pose.position[1];
    let dz = sphere_pos[2] - plane_pose.position[2];
    let sd = n[0] * dx + n[1] * dy + n[2] * dz;
    let limit = radius + bound;
    let scale = limit.abs().max(dx.abs()).max(dy.abs()).max(dz.abs());
    let tol = AAMM_EPS_F64 * (1.0 + scale);
    !(sd > limit + tol)
}

/// Conservative plane-vs-OBB test (solid half-space below local `z = 0`).
#[inline]
#[must_use]
fn plane_obb_overlap(
    plane_pose: &ColliderPose,
    other_bounds: &GeomLocalBounds,
    other_pose: &ColliderPose,
    bound: f64,
) -> bool {
    if other_bounds.is_infinite() {
        return false;
    }
    let n = [
        plane_pose.rotation[0][2],
        plane_pose.rotation[1][2],
        plane_pose.rotation[2][2],
    ];
    let rot = other_pose.rotation;
    let c = other_bounds.center;
    let wc = [
        other_pose.position[0] + rot[0][0] * c[0] + rot[0][1] * c[1] + rot[0][2] * c[2],
        other_pose.position[1] + rot[1][0] * c[0] + rot[1][1] * c[1] + rot[1][2] * c[2],
        other_pose.position[2] + rot[2][0] * c[0] + rot[2][1] * c[1] + rot[2][2] * c[2],
    ];
    let dx = wc[0] - plane_pose.position[0];
    let dy = wc[1] - plane_pose.position[1];
    let dz = wc[2] - plane_pose.position[2];
    let sd = n[0] * dx + n[1] * dy + n[2] * dz;
    let h = other_bounds.half_extents;
    let proj_extent = (n[0] * rot[0][0] + n[1] * rot[1][0] + n[2] * rot[2][0]).abs() * h[0]
        + (n[0] * rot[0][1] + n[1] * rot[1][1] + n[2] * rot[2][1]).abs() * h[1]
        + (n[0] * rot[0][2] + n[1] * rot[1][2] + n[2] * rot[2][2]).abs() * h[2];
    let limit = proj_extent + bound;
    let scale = limit.abs().max(dx.abs()).max(dy.abs()).max(dz.abs());
    let tol = AAMM_EPS_F64 * (1.0 + scale);
    !(sd > limit + tol)
}

/// Pair category rank matching MuJoCo `mjtCPair` ordering for deterministic sort.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MidPhasePairKind {
    /// Rigid geom against rigid geom.
    GeomGeom = 0,
    /// Rigid geom against deformable flex body.
    GeomFlex = 1,
    /// Rigid geom against sub-element (e.g., heightfield triangle or flex element).
    GeomElem = 2,
    /// Element against element.
    ElemElem = 3,
}

/// One deterministically ordered candidate pair emitted by midphase or full detection.
///
/// Ordered lexicographically by `(group, kind, obj1, obj2, sub1, sub2)` (matching
/// MuJoCo `pairCompare`, `engine_collision_driver.c:685-719`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MidPhasePair {
    /// Filter group (`-1` for ungrouped rigid geom-geom pairs).
    pub group: i32,
    /// Candidate pair category.
    pub kind: MidPhasePairKind,
    /// Canonical first object identifier (`min(geom_1, geom_2)` for `GeomGeom`).
    pub obj1: u32,
    /// Canonical second object identifier (`max(geom_1, geom_2)` for `GeomGeom`).
    pub obj2: u32,
    /// Sub-geometry index on `obj1` (`-1` if none).
    pub sub1: i32,
    /// Sub-geometry index on `obj2` (`-1` if none).
    pub sub2: i32,
    /// Explicit `<pair>` table index when emitted by a [`PairOverride`], else `None`.
    pub explicit_pair_index: Option<u32>,
}

impl MidPhasePair {
    /// Construct a canonical ungrouped rigid geom-geom pair (`obj1 <= obj2`).
    #[inline]
    #[must_use]
    pub const fn geom_geom(geom_1: u32, geom_2: u32, explicit_pair_index: Option<u32>) -> Self {
        let (obj1, obj2) = if geom_1 <= geom_2 {
            (geom_1, geom_2)
        } else {
            (geom_2, geom_1)
        };
        Self {
            group: -1,
            kind: MidPhasePairKind::GeomGeom,
            obj1,
            obj2,
            sub1: -1,
            sub2: -1,
            explicit_pair_index,
        }
    }

    /// Canonical sort key `(group, kind, obj1, obj2, sub1, sub2)`.
    #[inline]
    #[must_use]
    pub const fn sort_key(&self) -> (i32, MidPhasePairKind, u32, u32, i32, i32) {
        (
            self.group, self.kind, self.obj1, self.obj2, self.sub1, self.sub2,
        )
    }
}

impl Ord for MidPhasePair {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.sort_key()
            .cmp(&other.sort_key())
            .then_with(|| self.explicit_pair_index.cmp(&other.explicit_pair_index))
    }
}

impl PartialOrd for MidPhasePair {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Reusable DFS stack buffer for zero-allocation dual-BVH midphase traversal.
#[derive(Clone, Debug, Default)]
pub struct MidPhaseWorkspace {
    stack: Vec<(u32, u32)>,
}

impl MidPhaseWorkspace {
    /// Create an empty workspace.
    #[must_use]
    pub const fn new() -> Self {
        Self { stack: Vec::new() }
    }

    /// Pre-reserve stack capacity for traversing trees up to `max_depth_sum` combined depth.
    pub fn reserve_depth(&mut self, max_depth_sum: usize) {
        let needed = max_depth_sum.saturating_add(2);
        if self.stack.capacity() < needed {
            self.stack.reserve(needed - self.stack.capacity());
        }
    }

    /// Return `(pointer_address, capacity)` for allocation-stability checks.
    #[inline]
    #[must_use]
    pub fn buffer_signature(&self) -> (usize, usize) {
        (self.stack.as_ptr() as usize, self.stack.capacity())
    }
}

/// Diagnostic counters reported by [`collide_body_trees_into`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MidPhaseStats {
    /// True when both bodies had at most one collidable geom and tree traversal was bypassed.
    pub bypassed_to_single_geom: bool,
    /// Number of node pairs popped during dual-BVH traversal.
    pub nodes_visited: usize,
    /// Number of leaf-geom pairs evaluated.
    pub leaf_pairs_tested: usize,
    /// Number of internal or leaf pairs pruned by 6-axis OBB SAT (or plane-OBB).
    pub obb_pruned: usize,
    /// Number of internal or leaf pairs pruned by bitmask checks.
    pub bitmask_pruned: usize,
    /// Number of leaf pairs pruned by bounding-sphere / plane-sphere tests.
    pub sphere_pruned: usize,
}

/// Typed refusal returned by [`collide_body_trees_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MidPhaseError {
    /// Candidate output exceeded `max_pairs`.
    BudgetExceeded(BroadPhaseBudgetExceeded),
    /// A [`BodyBvh`] leaf index was out of range for the supplied geom slice.
    InvalidGeomIndex {
        /// `1` for the first body, `2` for the second body.
        side: u8,
        /// Out-of-bounds leaf slot stored in the BVH.
        index: usize,
        /// Length of the supplied geom slice.
        len: usize,
    },
}

impl core::fmt::Display for MidPhaseError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::BudgetExceeded(e) => write!(f, "{e}"),
            Self::InvalidGeomIndex { side, index, len } => {
                write!(
                    f,
                    "BVH body {side} leaf geom index {index} out of bounds for slice of len {len}"
                )
            }
        }
    }
}

impl core::error::Error for MidPhaseError {}

/// Inputs describing one composite rigid body during dual-BVH traversal.
#[derive(Clone, Copy, Debug)]
pub struct BodyTreeRef<'a> {
    /// Static local-frame BVH for this body.
    pub bvh: &'a BodyBvh,
    /// Geom slice matching the indices stored in `bvh`.
    pub geoms: &'a [MidPhaseGeom],
    /// Current body inertial/local frame pose in world coordinates.
    pub pose: &'a ColliderPose,
}

/// Test a single dynamic leaf pair and push into `out` if it survives filters.
#[inline]
#[allow(clippy::too_many_arguments)]
fn test_and_push_leaf_pair(
    g1: &MidPhaseGeom,
    g2: &MidPhaseGeom,
    merged_explicit: &[PairOverride],
    cached_frame: Option<&ObbRelativeFrame>,
    max_pairs: usize,
    stats: &mut MidPhaseStats,
    out: &mut Vec<MidPhasePair>,
) -> Result<(), MidPhaseError> {
    stats.leaf_pairs_tested += 1;

    // Suppress dynamic duplicates of explicit `<pair>` entries on this body pair.
    if is_geom_pair_in_slice(merged_explicit, g1.geom_id, g2.geom_id) {
        return Ok(());
    }

    // Geom-level one-way bitmask filter.
    if !bitmask_allows(g1.contype, g1.conaffinity, g2.contype, g2.conaffinity) {
        stats.bitmask_pruned += 1;
        return Ok(());
    }

    // Plane-plane has no contact model.
    let p1 = g1.shape.is_plane();
    let p2 = g2.shape.is_plane();
    if p1 && p2 {
        return Ok(());
    }

    let bound = g1.combined_margin() + g2.combined_margin();
    if !leaf_sphere_overlap(g1, g2, bound) {
        stats.sphere_pruned += 1;
        return Ok(());
    }

    // Bounding sphere is strictly tighter than OBB for sphere-sphere and plane-sphere
    // (MuJoCo `engine_collision_driver.c:1773-1777`).
    let s1 = matches!(g1.shape, SapGeomShape::Sphere { .. });
    let s2 = matches!(g2.shape, SapGeomShape::Sphere { .. });
    let skip_obb = (s1 && s2) || (p1 && s2) || (p2 && s1);
    let hit = if skip_obb {
        true
    } else if p1 {
        let b2 = GeomLocalBounds::from_shape_local(&g2.shape);
        plane_obb_overlap(&g1.world_pose, &b2, &g2.world_pose, bound)
    } else if p2 {
        let b1 = GeomLocalBounds::from_shape_local(&g1.shape);
        plane_obb_overlap(&g2.world_pose, &b1, &g1.world_pose, bound)
    } else {
        let b1 = GeomLocalBounds::from_shape_local(&g1.shape);
        let b2 = GeomLocalBounds::from_shape_local(&g2.shape);
        let reuse = if g1.matches_body_rotation && g2.matches_body_rotation {
            cached_frame
        } else {
            None
        };
        collide_obb_leaf(&b1, &b2, &g1.world_pose, &g2.world_pose, bound, reuse)
    };

    if !hit {
        stats.obb_pruned += 1;
        return Ok(());
    }

    if out.len() >= max_pairs {
        return Err(MidPhaseError::BudgetExceeded(BroadPhaseBudgetExceeded {
            max_pairs,
            observed_at_least: max_pairs.saturating_add(1),
        }));
    }
    out.push(MidPhasePair::geom_geom(g1.geom_id, g2.geom_id, None));
    Ok(())
}

/// Sort newly emitted midphase pairs deterministically by
/// `(group, kind, obj1, obj2, sub1, sub2)` with zero heap allocation.
#[inline]
pub fn sort_midphase_pairs(slice: &mut [MidPhasePair]) {
    let n = slice.len();
    if n <= 1 {
        return;
    }
    if n <= 8 {
        for i in 1..n {
            let tmp = slice[i];
            let mut j = i;
            while j > 0 && slice[j - 1] > tmp {
                slice[j] = slice[j - 1];
                j -= 1;
            }
            slice[j] = tmp;
        }
    } else {
        slice.sort_unstable();
    }
}

/// Traverse two composite bodies' static BVHs using dual-BVH 6-axis OBB SAT,
/// appending deterministically sorted candidate geom pairs to `out`.
///
/// - When both bodies have `<= 1` collidable geom, tree traversal is bypassed.
/// - On [`MidPhaseError::BudgetExceeded`], `out` is rolled back to its entry
///   length so a truncated partial batch is never exposed.
/// - Zero heap allocations once `workspace` and `out` have sufficient capacity.
pub fn collide_body_trees_into(
    body1: BodyTreeRef<'_>,
    body2: BodyTreeRef<'_>,
    merged_explicit: &[PairOverride],
    max_pairs: usize,
    workspace: &mut MidPhaseWorkspace,
    out: &mut Vec<MidPhasePair>,
) -> Result<MidPhaseStats, MidPhaseError> {
    let mut stats = MidPhaseStats::default();
    if body1.bvh.is_empty() || body2.bvh.is_empty() {
        stats.bypassed_to_single_geom = true;
        return Ok(stats);
    }

    if !bitmask_allows(
        body1.bvh.root_contype(),
        body1.bvh.root_conaffinity(),
        body2.bvh.root_contype(),
        body2.bvh.root_conaffinity(),
    ) {
        stats.bitmask_pruned += 1;
        return Ok(stats);
    }

    let start_len = out.len();
    let res = collide_body_trees_inner(
        body1,
        body2,
        merged_explicit,
        max_pairs,
        workspace,
        &mut stats,
        out,
    );
    if let Err(err) = res {
        out.truncate(start_len);
        return Err(err);
    }
    sort_midphase_pairs(&mut out[start_len..]);
    Ok(stats)
}

fn collide_body_trees_inner(
    body1: BodyTreeRef<'_>,
    body2: BodyTreeRef<'_>,
    merged_explicit: &[PairOverride],
    max_pairs: usize,
    workspace: &mut MidPhaseWorkspace,
    stats: &mut MidPhaseStats,
    out: &mut Vec<MidPhasePair>,
) -> Result<(), MidPhaseError> {
    // Bypass dual-BVH traversal when both bodies have a single collidable geom.
    if let (Some(slot1), Some(slot2)) = (
        body1.bvh.single_collidable_geom(),
        body2.bvh.single_collidable_geom(),
    ) {
        stats.bypassed_to_single_geom = true;
        let g1 = body1
            .geoms
            .get(slot1 as usize)
            .ok_or(MidPhaseError::InvalidGeomIndex {
                side: 1,
                index: slot1 as usize,
                len: body1.geoms.len(),
            })?;
        let g2 = body2
            .geoms
            .get(slot2 as usize)
            .ok_or(MidPhaseError::InvalidGeomIndex {
                side: 2,
                index: slot2 as usize,
                len: body2.geoms.len(),
            })?;
        return test_and_push_leaf_pair(g1, g2, merged_explicit, None, max_pairs, stats, out);
    }

    // Lazily initialized relative body inertial frame (shared across all internal OBB tests).
    let mut cached_frame: Option<ObbRelativeFrame> = None;

    // 1) Dual-BVH traversal over bounded hierarchies.
    let nodes1 = body1.bvh.nodes();
    let nodes2 = body2.bvh.nodes();
    if !nodes1.is_empty() && !nodes2.is_empty() {
        workspace.stack.clear();
        workspace.stack.push((0, 0));

        while let Some((idx1, idx2)) = workspace.stack.pop() {
            stats.nodes_visited += 1;
            let n1 = &nodes1[idx1 as usize];
            let n2 = &nodes2[idx2 as usize];

            // Subtree aggregate bitmask prune (exact generalization of MuJoCo filterGeomBody).
            if !bitmask_allows(n1.contype, n1.conaffinity, n2.contype, n2.conaffinity) {
                stats.bitmask_pruned += 1;
                continue;
            }

            let leaf1 = n1.is_leaf();
            let leaf2 = n2.is_leaf();
            if leaf1 && leaf2 {
                let g1 = body1.geoms.get(n1.leaf_geom as usize).ok_or(
                    MidPhaseError::InvalidGeomIndex {
                        side: 1,
                        index: n1.leaf_geom as usize,
                        len: body1.geoms.len(),
                    },
                )?;
                let g2 = body2.geoms.get(n2.leaf_geom as usize).ok_or(
                    MidPhaseError::InvalidGeomIndex {
                        side: 2,
                        index: n2.leaf_geom as usize,
                        len: body2.geoms.len(),
                    },
                )?;
                test_and_push_leaf_pair(
                    g1,
                    g2,
                    merged_explicit,
                    cached_frame.as_ref(),
                    max_pairs,
                    stats,
                    out,
                )?;
                continue;
            }

            // 6-axis OBB SAT at intermediate levels using cached body-pair inertial frame.
            if !n1.bounds.is_infinite() && !n2.bounds.is_infinite() {
                let frame = cached_frame.get_or_insert_with(|| {
                    ObbRelativeFrame::between(Some(body1.pose), Some(body2.pose))
                });
                let mid_margin = n1.max_margin + n2.max_margin;
                if !collide_obb_frame(&n1.bounds, &n2.bounds, mid_margin, frame) {
                    stats.obb_pruned += 1;
                    continue;
                }
            }

            // Expand the non-leaf node with larger half-surface area `xy + yz + zx`.
            let expand1 = if !leaf1 && leaf2 {
                true
            } else if leaf1 && !leaf2 {
                false
            } else {
                n1.bounds.half_surface_area() > n2.bounds.half_surface_area()
            };

            if expand1 {
                if n1.left != BodyBvhNode::NONE {
                    workspace.stack.push((n1.left, idx2));
                }
                if n1.right != BodyBvhNode::NONE {
                    workspace.stack.push((n1.right, idx2));
                }
            } else {
                if n2.left != BodyBvhNode::NONE {
                    workspace.stack.push((idx1, n2.left));
                }
                if n2.right != BodyBvhNode::NONE {
                    workspace.stack.push((idx1, n2.right));
                }
            }
        }
    }

    // 2) Unbounded `Plane` leaves on body1 against bounded tree of body2.
    if !body1.bvh.unbounded_leaves().is_empty() && !nodes2.is_empty() {
        for &slot1 in body1.bvh.unbounded_leaves() {
            let g1 = body1
                .geoms
                .get(slot1 as usize)
                .ok_or(MidPhaseError::InvalidGeomIndex {
                    side: 1,
                    index: slot1 as usize,
                    len: body1.geoms.len(),
                })?;
            collide_plane_against_tree(
                g1,
                body2,
                2,
                merged_explicit,
                max_pairs,
                workspace,
                stats,
                out,
            )?;
        }
    }

    // 3) Unbounded `Plane` leaves on body2 against bounded tree of body1.
    if !body2.bvh.unbounded_leaves().is_empty() && !nodes1.is_empty() {
        for &slot2 in body2.bvh.unbounded_leaves() {
            let g2 = body2
                .geoms
                .get(slot2 as usize)
                .ok_or(MidPhaseError::InvalidGeomIndex {
                    side: 2,
                    index: slot2 as usize,
                    len: body2.geoms.len(),
                })?;
            collide_plane_against_tree(
                g2,
                body1,
                1,
                merged_explicit,
                max_pairs,
                workspace,
                stats,
                out,
            )?;
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn collide_plane_against_tree(
    plane_geom: &MidPhaseGeom,
    other: BodyTreeRef<'_>,
    other_side: u8,
    merged_explicit: &[PairOverride],
    max_pairs: usize,
    workspace: &mut MidPhaseWorkspace,
    stats: &mut MidPhaseStats,
    out: &mut Vec<MidPhasePair>,
) -> Result<(), MidPhaseError> {
    let nodes = other.bvh.nodes();
    if nodes.is_empty() {
        return Ok(());
    }
    workspace.stack.clear();
    workspace.stack.push((0, 0));
    let plane_margin = plane_geom.combined_margin();

    while let Some((node_idx, _)) = workspace.stack.pop() {
        stats.nodes_visited += 1;
        let node = &nodes[node_idx as usize];
        if !bitmask_allows(
            plane_geom.contype,
            plane_geom.conaffinity,
            node.contype,
            node.conaffinity,
        ) {
            stats.bitmask_pruned += 1;
            continue;
        }
        if node.is_leaf() {
            let g_other = other.geoms.get(node.leaf_geom as usize).ok_or(
                MidPhaseError::InvalidGeomIndex {
                    side: other_side,
                    index: node.leaf_geom as usize,
                    len: other.geoms.len(),
                },
            )?;
            test_and_push_leaf_pair(
                plane_geom,
                g_other,
                merged_explicit,
                None,
                max_pairs,
                stats,
                out,
            )?;
            continue;
        }
        if !plane_obb_overlap(
            &plane_geom.world_pose,
            &node.bounds,
            other.pose,
            plane_margin + node.max_margin,
        ) {
            stats.obb_pruned += 1;
            continue;
        }
        if node.left != BodyBvhNode::NONE {
            workspace.stack.push((node.left, 0));
        }
        if node.right != BodyBvhNode::NONE {
            workspace.stack.push((node.right, 0));
        }
    }
    Ok(())
}

/// Convenience allocating wrapper around [`collide_body_trees_into`].
pub fn collide_body_trees(
    body1: BodyTreeRef<'_>,
    body2: BodyTreeRef<'_>,
    merged_explicit: &[PairOverride],
    max_pairs: usize,
) -> Result<(Vec<MidPhasePair>, MidPhaseStats), MidPhaseError> {
    let mut workspace = MidPhaseWorkspace::new();
    workspace.reserve_depth(body1.bvh.max_depth() + body2.bvh.max_depth());
    let mut out = Vec::new();
    let stats = collide_body_trees_into(
        body1,
        body2,
        merged_explicit,
        max_pairs,
        &mut workspace,
        &mut out,
    )?;
    Ok((out, stats))
}
