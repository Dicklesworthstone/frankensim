//! Crack-free `C^0` angle-weighted-pseudonormal octree SDF and internal triangle BVH
//! (bead `frankensim-mujoco-robotics-k6d9k.41`).
//!
//! # Algorithm
//!
//! Follows MuJoCo 4.1.1 (`user_objects.cc` `mjCOctree::ComputeSdfCoeffs` and
//! `engine_collision_sdf.c` `oct_distance` / `oct_gradient`) with exact
//! Bærentzen–Aanæs (2005) pseudonormal signs and crack-free `C^0` hanging-node
//! interpolation:
//!
//! 1. **AABB padding:** pads the input triangle mesh AABB symmetrically about
//!    its center by [`OctreeSdfConfig::aabb_padding_factor`] (default `1.1x`),
//!    clamping degenerate axes to [`OCTREE_SDF_MIN_HALF_EXTENT`].
//! 2. **Triangle BVH & pseudonormals:** builds a deterministic binary longest-axis
//!    BVH over non-degenerate triangles, plus angle-weighted vertex pseudonormals
//!    (`atan2(||e1 x e2||, dot(e1, e2))`) and equal-weighted undirected-edge
//!    pseudonormals (via [`BTreeMap`], zero hash randomness).
//! 3. **Triangle-box overlap subdivision:** refines cells overlapping any triangle
//!    using the exact 13-axis Akenine–Möller separating-axis test up to
//!    [`OctreeSdfConfig::max_depth`].
//! 4. **Optional 2:1 balancing & BFS hanging-node averaging:** evaluates canonical
//!    shared integer-grid corners `(vx, vy, vz)` strictly from coarsest level
//!    `0` to finest level `max_depth`. Every corner incident to a coarser leaf is
//!    classified as hanging and assigned the exact parent face/edge trilinear
//!    average from already-evaluated coarser corners, guaranteeing crack-free
//!    `C^0` continuity across every octree level transition.
//! 5. **Evaluation:** trilinear distance and exact analytic trilinear gradient
//!    inside the root AABB; clamped `box_projection` (`sdf(clamped) + box_dist`)
//!    and central finite-difference gradient outside.
//!
//! All arithmetic is ordinary IEEE-754 `f64` with zero `.mul_add` / FMA for
//! cross-ISA bit-exact determinism, and `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use core::cmp::Ordering;
use core::fmt;
use std::collections::BTreeMap;

/// Default maximum octree subdivision depth (`2^5 = 32` finest cells per axis).
pub const OCTREE_SDF_DEFAULT_MAX_DEPTH: u8 = 5;

/// Hard ceiling on octree subdivision depth (`2^8 = 256` finest cells per axis)
/// to guard memory and `u32` grid indexing.
pub const OCTREE_SDF_MAX_ALLOWED_DEPTH: u8 = 8;

/// Default symmetric padding factor applied to the input mesh AABB (`1.1x`).
pub const OCTREE_SDF_DEFAULT_PADDING_FACTOR: f64 = 1.1;

/// Default maximum total octree nodes allocated during construction.
pub const OCTREE_SDF_DEFAULT_MAX_NODES: usize = 65_536;

/// Default central finite-difference step for exterior `box_projection` gradients \[m\].
pub const OCTREE_SDF_DEFAULT_EXTERIOR_FD_EPS: f64 = 1.0e-8;

/// Minimum half-extent per axis so flat meshes retain a valid 3D root box \[m\].
pub const OCTREE_SDF_MIN_HALF_EXTENT: f64 = 1.0e-6;

/// Minimum squared cross-product norm to treat a triangle as non-degenerate.
const DEGENERATE_AREA2_EPS: f64 = 1.0e-30;

/// Dimensionless barycentric boundary tolerance for snapping to an edge/vertex
/// pseudonormal right on a triangle seam.
const BARY_SNAP_EPS: f64 = 1.0e-12;

/// Maximum BVH depth (bounds the fixed-size iterative traversal stack).
const MAX_BVH_DEPTH: usize = 60;

/// Sentinel child index used for leaf nodes.
const NO_CHILD: usize = usize::MAX;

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
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
fn normalize_or_zero(a: [f64; 3]) -> [f64; 3] {
    let len = norm3(a);
    if len > 1.0e-15 {
        let inv = 1.0 / len;
        scale3(a, inv)
    } else {
        [0.0, 0.0, 0.0]
    }
}

#[inline]
fn is_finite3(a: [f64; 3]) -> bool {
    a[0].is_finite() && a[1].is_finite() && a[2].is_finite()
}

#[inline]
fn min3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2])]
}

#[inline]
fn max3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2])]
}

#[inline]
fn corner_angle(e1: [f64; 3], e2: [f64; 3]) -> f64 {
    norm3(cross3(e1, e2)).atan2(dot3(e1, e2))
}

#[inline]
fn point_aabb_dist2(p: [f64; 3], lo: [f64; 3], hi: [f64; 3]) -> f64 {
    let dx = if p[0] < lo[0] {
        lo[0] - p[0]
    } else if p[0] > hi[0] {
        p[0] - hi[0]
    } else {
        0.0
    };
    let dy = if p[1] < lo[1] {
        lo[1] - p[1]
    } else if p[1] > hi[1] {
        p[1] - hi[1]
    } else {
        0.0
    };
    let dz = if p[2] < lo[2] {
        lo[2] - p[2]
    } else if p[2] > hi[2] {
        p[2] - hi[2]
    } else {
        0.0
    };
    dx * dx + dy * dy + dz * dz
}

// ---------------------------------------------------------------------------
// Configuration & errors
// ---------------------------------------------------------------------------

/// Build parameters for [`OctreeSdf::from_triangle_mesh`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OctreeSdfConfig {
    /// Maximum subdivision depth (`0..=OCTREE_SDF_MAX_ALLOWED_DEPTH`).
    pub max_depth: u8,
    /// Symmetric scale factor applied to the mesh AABB half-extents (`>= 1.0`,
    /// default `1.1`).
    pub aabb_padding_factor: f64,
    /// Hard budget on total octree nodes allocated (`>= 1`).
    pub max_nodes: usize,
    /// When `true` (default), enforces 2:1 depth balancing across face- and
    /// edge-adjacent leaves before assigning hanging-node averages.
    pub balance_2_to_1: bool,
    /// Central finite-difference step used for gradients outside the root AABB \[m\].
    pub exterior_fd_eps: f64,
}

impl Default for OctreeSdfConfig {
    fn default() -> Self {
        Self {
            max_depth: OCTREE_SDF_DEFAULT_MAX_DEPTH,
            aabb_padding_factor: OCTREE_SDF_DEFAULT_PADDING_FACTOR,
            max_nodes: OCTREE_SDF_DEFAULT_MAX_NODES,
            balance_2_to_1: true,
            exterior_fd_eps: OCTREE_SDF_DEFAULT_EXTERIOR_FD_EPS,
        }
    }
}

impl OctreeSdfConfig {
    /// Validate configuration parameters before building.
    pub fn validate(&self) -> Result<(), OctreeSdfError> {
        if self.max_depth > OCTREE_SDF_MAX_ALLOWED_DEPTH {
            return Err(OctreeSdfError::InvalidConfig {
                reason: "max_depth exceeds OCTREE_SDF_MAX_ALLOWED_DEPTH (8)",
            });
        }
        if !(self.aabb_padding_factor.is_finite() && self.aabb_padding_factor >= 1.0) {
            return Err(OctreeSdfError::InvalidConfig {
                reason: "aabb_padding_factor must be finite and >= 1.0",
            });
        }
        if self.max_nodes == 0 {
            return Err(OctreeSdfError::InvalidConfig {
                reason: "max_nodes must be >= 1",
            });
        }
        if !(self.exterior_fd_eps.is_finite() && self.exterior_fd_eps > 0.0) {
            return Err(OctreeSdfError::InvalidConfig {
                reason: "exterior_fd_eps must be finite and > 0.0",
            });
        }
        Ok(())
    }
}

/// Typed refusal returned when constructing a [`TriangleBvh`] or [`OctreeSdf`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OctreeSdfError {
    /// Input vertex or triangle slice is empty.
    EmptyMesh,
    /// A vertex contains a `NaN` or infinite coordinate.
    NonFiniteVertex {
        /// Offending vertex index.
        index: usize,
    },
    /// A triangle references a vertex index out of bounds.
    VertexIndexOutOfBounds {
        /// Offending triangle index.
        triangle: usize,
        /// Corner slot (`0`, `1`, or `2`).
        corner: usize,
        /// Referenced vertex index.
        index: usize,
        /// Total available vertices.
        vertex_count: usize,
    },
    /// Every supplied triangle has zero area (or repeated vertices).
    AllTrianglesDegenerate,
    /// An [`OctreeSdfConfig`] parameter failed validation.
    InvalidConfig {
        /// Description of the violated parameter constraint.
        reason: &'static str,
    },
    /// Subdivision or 2:1 balancing exceeded [`OctreeSdfConfig::max_nodes`].
    NodeBudgetExceeded {
        /// Configured node limit.
        max_nodes: usize,
    },
}

impl fmt::Display for OctreeSdfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyMesh => write!(f, "octree SDF refused empty triangle mesh"),
            Self::NonFiniteVertex { index } => {
                write!(f, "octree SDF refused non-finite vertex at index {index}")
            }
            Self::VertexIndexOutOfBounds {
                triangle,
                corner,
                index,
                vertex_count,
            } => write!(
                f,
                "triangle {triangle} corner {corner} references vertex {index} >= {vertex_count}"
            ),
            Self::AllTrianglesDegenerate => {
                write!(
                    f,
                    "octree SDF refused mesh where all triangles have zero area"
                )
            }
            Self::InvalidConfig { reason } => {
                write!(f, "invalid octree SDF config: {reason}")
            }
            Self::NodeBudgetExceeded { max_nodes } => {
                write!(
                    f,
                    "octree SDF node budget exceeded (max_nodes = {max_nodes})"
                )
            }
        }
    }
}

impl core::error::Error for OctreeSdfError {}

/// Voronoi feature of a triangle attaining the closest point to a query.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClosestFeature {
    /// Closest point is vertex `0`, `1`, or `2` of the triangle.
    Vertex(u8),
    /// Closest point lies on edge `0` (`v0-v1`), `1` (`v1-v2`), or `2` (`v2-v0`).
    Edge(u8),
    /// Closest point lies in the strict interior of the triangle face.
    Face,
}

/// Closest-point record returned by [`TriangleBvh::closest_triangle`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClosestTriangleHit {
    /// Index into the original `triangles` slice.
    pub triangle_index: usize,
    /// Closest point on that triangle \[m\].
    pub closest_point: [f64; 3],
    /// Squared Euclidean distance from the query point to `closest_point` \[m²\].
    pub squared_distance: f64,
    /// Voronoi feature determining which Bærentzen–Aanæs pseudonormal is used.
    pub feature: ClosestFeature,
}

// ---------------------------------------------------------------------------
// Exact closest point on triangle (Ericson §5.1.5) & 13-axis triangle-box SAT
// ---------------------------------------------------------------------------

/// Computes the closest point on triangle `(a, b, c)` to `p` and classifies the
/// Voronoi feature for Bærentzen–Aanæs pseudonormal lookup.
#[must_use]
pub fn closest_point_on_triangle(
    p: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> ([f64; 3], ClosestFeature) {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, ClosestFeature::Vertex(0));
    }

    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, ClosestFeature::Vertex(1));
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denom = d1 - d3;
        let v = if denom > 0.0 {
            (d1 / denom).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let q = add3(a, scale3(ab, v));
        let feat = if v <= BARY_SNAP_EPS {
            ClosestFeature::Vertex(0)
        } else if v >= 1.0 - BARY_SNAP_EPS {
            ClosestFeature::Vertex(1)
        } else {
            ClosestFeature::Edge(0)
        };
        return (q, feat);
    }

    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, ClosestFeature::Vertex(2));
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denom = d2 - d6;
        let w = if denom > 0.0 {
            (d2 / denom).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let q = add3(a, scale3(ac, w));
        let feat = if w <= BARY_SNAP_EPS {
            ClosestFeature::Vertex(0)
        } else if w >= 1.0 - BARY_SNAP_EPS {
            ClosestFeature::Vertex(2)
        } else {
            ClosestFeature::Edge(2)
        };
        return (q, feat);
    }

    let va = d3 * d6 - d5 * d4;
    let d4_m_d3 = d4 - d3;
    let d5_m_d6 = d5 - d6;
    if va <= 0.0 && d4_m_d3 >= 0.0 && d5_m_d6 >= 0.0 {
        let denom = d4_m_d3 + d5_m_d6;
        let w = if denom > 0.0 {
            (d4_m_d3 / denom).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let q = add3(b, scale3(sub3(c, b), w));
        let feat = if w <= BARY_SNAP_EPS {
            ClosestFeature::Vertex(1)
        } else if w >= 1.0 - BARY_SNAP_EPS {
            ClosestFeature::Vertex(2)
        } else {
            ClosestFeature::Edge(1)
        };
        return (q, feat);
    }

    let sum = va + vb + vc;
    if sum <= 0.0 {
        return (a, ClosestFeature::Vertex(0));
    }
    let inv = 1.0 / sum;
    let u = va * inv;
    let v = vb * inv;
    let w = vc * inv;
    let q = add3(add3(scale3(a, u), scale3(b, v)), scale3(c, w));
    let feat = classify_barycentric(u, v, w);
    (q, feat)
}

#[inline]
fn classify_barycentric(u: f64, v: f64, w: f64) -> ClosestFeature {
    let u0 = u <= BARY_SNAP_EPS;
    let v0 = v <= BARY_SNAP_EPS;
    let w0 = w <= BARY_SNAP_EPS;
    match (u0, v0, w0) {
        (false, true, true) => ClosestFeature::Vertex(0),
        (true, false, true) => ClosestFeature::Vertex(1),
        (true, true, false) => ClosestFeature::Vertex(2),
        (false, false, true) => ClosestFeature::Edge(0),
        (true, false, false) => ClosestFeature::Edge(1),
        (false, true, false) => ClosestFeature::Edge(2),
        _ => ClosestFeature::Face,
    }
}

/// Exact 13-axis Akenine–Möller triangle-AABB overlap test with conservative
/// boundary rounding margin so boundary-touching triangles are kept.
#[must_use]
pub fn triangle_overlaps_aabb(
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
    box_center: [f64; 3],
    box_half: [f64; 3],
) -> bool {
    let v0 = sub3(a, box_center);
    let v1 = sub3(b, box_center);
    let v2 = sub3(c, box_center);

    let scale = box_half[0].max(box_half[1]).max(box_half[2]).max(1.0);
    let eps = 1.0e-13 * scale;

    // 3 box face-normal axes.
    for k in 0..3 {
        let lo = v0[k].min(v1[k]).min(v2[k]);
        let hi = v0[k].max(v1[k]).max(v2[k]);
        if lo > box_half[k] + eps || hi < -box_half[k] - eps {
            return false;
        }
    }

    let e0 = sub3(v1, v0);
    let e1 = sub3(v2, v1);
    let e2 = sub3(v0, v2);

    // 1 triangle face-normal axis.
    let n = cross3(e0, e1);
    let n_scale = n[0].abs() + n[1].abs() + n[2].abs();
    if n_scale > 0.0 {
        let r = box_half[0] * n[0].abs() + box_half[1] * n[1].abs() + box_half[2] * n[2].abs();
        let d = dot3(n, v0);
        if d.abs() > r + eps * n_scale {
            return false;
        }
    }

    // 9 cross-product axes (edge_i x card_j).
    let edges = [e0, e1, e2];
    for e in edges {
        let fe0 = e[0].abs();
        let fe1 = e[1].abs();
        let fe2 = e[2].abs();

        // axis = (0, -e[2], e[1]) = e x (1, 0, 0)
        {
            let p0 = -e[2] * v0[1] + e[1] * v0[2];
            let p1 = -e[2] * v1[1] + e[1] * v1[2];
            let p2 = -e[2] * v2[1] + e[1] * v2[2];
            let r = fe2 * box_half[1] + fe1 * box_half[2];
            let tol = eps * (fe2 + fe1);
            if p0.min(p1).min(p2) > r + tol || p0.max(p1).max(p2) < -r - tol {
                return false;
            }
        }
        // axis = (e[2], 0, -e[0]) = e x (0, 1, 0)
        {
            let p0 = e[2] * v0[0] - e[0] * v0[2];
            let p1 = e[2] * v1[0] - e[0] * v1[2];
            let p2 = e[2] * v2[0] - e[0] * v2[2];
            let r = fe2 * box_half[0] + fe0 * box_half[2];
            let tol = eps * (fe2 + fe0);
            if p0.min(p1).min(p2) > r + tol || p0.max(p1).max(p2) < -r - tol {
                return false;
            }
        }
        // axis = (-e[1], e[0], 0) = e x (0, 0, 1)
        {
            let p0 = -e[1] * v0[0] + e[0] * v0[1];
            let p1 = -e[1] * v1[0] + e[0] * v1[1];
            let p2 = -e[1] * v2[0] + e[0] * v2[1];
            let r = fe1 * box_half[0] + fe0 * box_half[1];
            let tol = eps * (fe1 + fe0);
            if p0.min(p1).min(p2) > r + tol || p0.max(p1).max(p2) < -r - tol {
                return false;
            }
        }
    }

    true
}

// ---------------------------------------------------------------------------
// Deterministic Triangle BVH with Bærentzen–Aanæs pseudonormals
// ---------------------------------------------------------------------------

/// One node of [`TriangleBvh`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TriangleBvhNode {
    /// Minimum corner of the node AABB \[m\].
    pub aabb_min: [f64; 3],
    /// Maximum corner of the node AABB \[m\].
    pub aabb_max: [f64; 3],
    /// Bounding-sphere center (AABB midpoint) \[m\].
    pub center: [f64; 3],
    /// Tight vertex bounding-sphere radius about `center` \[m\].
    pub radius: f64,
    /// Left child index, or `usize::MAX` for a leaf.
    pub left: usize,
    /// Right child index, or `usize::MAX` for a leaf.
    pub right: usize,
    /// Start index into [`TriangleBvh::ordered_triangles`] for a leaf.
    pub start: usize,
    /// Triangle count in this leaf (`0` for an internal node).
    pub count: usize,
}

impl TriangleBvhNode {
    /// Returns `true` if this node is a leaf.
    #[inline]
    #[must_use]
    pub const fn is_leaf(&self) -> bool {
        self.left == NO_CHILD
    }
}

/// Deterministic binary BVH over a triangle mesh, storing precomputed
/// Bærentzen–Aanæs angle-weighted vertex and equal-weighted edge pseudonormals.
///
/// Reused both by [`OctreeSdf`] construction and by `fs-contact` mesh-vs-SDF
/// narrowphase traversal (`mjc_MeshSDF`).
#[derive(Clone, Debug)]
pub struct TriangleBvh {
    vertices: Vec<[f64; 3]>,
    triangles: Vec<[usize; 3]>,
    ordered_triangles: Vec<usize>,
    nodes: Vec<TriangleBvhNode>,
    face_normals: Vec<[f64; 3]>,
    vertex_pseudonormals: Vec<[f64; 3]>,
    triangle_edge_pseudonormals: Vec<[[f64; 3]; 3]>,
    mesh_min: [f64; 3],
    mesh_max: [f64; 3],
}

impl TriangleBvh {
    /// Build a deterministic BVH (leaf threshold `1`) and compute angle-weighted
    /// vertex and equal-weighted edge pseudonormals.
    pub fn from_mesh(
        vertices: &[[f64; 3]],
        triangles: &[[usize; 3]],
    ) -> Result<Self, OctreeSdfError> {
        Self::from_mesh_with_leaf_size(vertices, triangles, 1)
    }

    /// Build a deterministic BVH with an explicit leaf triangle threshold (`>= 1`).
    pub fn from_mesh_with_leaf_size(
        vertices: &[[f64; 3]],
        triangles: &[[usize; 3]],
        max_leaf_triangles: usize,
    ) -> Result<Self, OctreeSdfError> {
        if vertices.is_empty() || triangles.is_empty() {
            return Err(OctreeSdfError::EmptyMesh);
        }
        if max_leaf_triangles == 0 {
            return Err(OctreeSdfError::InvalidConfig {
                reason: "max_leaf_triangles must be >= 1",
            });
        }
        for (index, &v) in vertices.iter().enumerate() {
            if !is_finite3(v) {
                return Err(OctreeSdfError::NonFiniteVertex { index });
            }
        }
        let vcount = vertices.len();
        for (triangle, tri) in triangles.iter().enumerate() {
            for (corner, &index) in tri.iter().enumerate() {
                if index >= vcount {
                    return Err(OctreeSdfError::VertexIndexOutOfBounds {
                        triangle,
                        corner,
                        index,
                        vertex_count: vcount,
                    });
                }
            }
        }

        let mut face_normals = vec![[0.0; 3]; triangles.len()];
        let mut vertex_accum = vec![[0.0; 3]; vcount];
        let mut edge_accum: BTreeMap<(usize, usize), [f64; 3]> = BTreeMap::new();
        let mut ordered_triangles = Vec::with_capacity(triangles.len());
        let mut tri_centroids = vec![[0.0; 3]; triangles.len()];

        let mut mesh_min = [f64::INFINITY; 3];
        let mut mesh_max = [f64::NEG_INFINITY; 3];

        for (ti, &[i0, i1, i2]) in triangles.iter().enumerate() {
            let v0 = vertices[i0];
            let v1 = vertices[i1];
            let v2 = vertices[i2];
            let e01 = sub3(v1, v0);
            let e02 = sub3(v2, v0);
            let raw_n = cross3(e01, e02);
            let area2 = dot3(raw_n, raw_n);
            if !(area2 > DEGENERATE_AREA2_EPS) {
                continue;
            }
            let n = scale3(raw_n, 1.0 / area2.sqrt());
            face_normals[ti] = n;
            ordered_triangles.push(ti);

            mesh_min = min3(mesh_min, min3(v0, min3(v1, v2)));
            mesh_max = max3(mesh_max, max3(v0, max3(v1, v2)));
            tri_centroids[ti] = scale3(add3(add3(v0, v1), v2), 1.0 / 3.0);

            // Bærentzen–Aanæs angle-weighted vertex pseudonormals.
            let a0 = corner_angle(sub3(v1, v0), sub3(v2, v0));
            let a1 = corner_angle(sub3(v2, v1), sub3(v0, v1));
            let a2 = corner_angle(sub3(v0, v2), sub3(v1, v2));
            vertex_accum[i0] = add3(vertex_accum[i0], scale3(n, a0));
            vertex_accum[i1] = add3(vertex_accum[i1], scale3(n, a1));
            vertex_accum[i2] = add3(vertex_accum[i2], scale3(n, a2));

            // Equal-weighted undirected edge pseudonormals (deterministic BTreeMap).
            for (u, w) in [(i0, i1), (i1, i2), (i2, i0)] {
                let key = if u <= w { (u, w) } else { (w, u) };
                let entry = edge_accum.entry(key).or_insert([0.0; 3]);
                *entry = add3(*entry, n);
            }
        }

        if ordered_triangles.is_empty() {
            return Err(OctreeSdfError::AllTrianglesDegenerate);
        }

        let vertex_pseudonormals: Vec<[f64; 3]> =
            vertex_accum.into_iter().map(normalize_or_zero).collect();

        let mut triangle_edge_pseudonormals = vec![[[0.0; 3]; 3]; triangles.len()];
        for &ti in &ordered_triangles {
            let [i0, i1, i2] = triangles[ti];
            let edges = [(i0, i1), (i1, i2), (i2, i0)];
            for (slot, (u, w)) in edges.into_iter().enumerate() {
                let key = if u <= w { (u, w) } else { (w, u) };
                let sum = edge_accum.get(&key).copied().unwrap_or(face_normals[ti]);
                let unit = normalize_or_zero(sum);
                triangle_edge_pseudonormals[ti][slot] = if dot3(unit, unit) > 0.0 {
                    unit
                } else {
                    face_normals[ti]
                };
            }
        }

        let mut nodes = Vec::with_capacity(ordered_triangles.len() * 2);
        let len = ordered_triangles.len();
        build_bvh_recursive(
            vertices,
            triangles,
            &tri_centroids,
            &mut ordered_triangles,
            0,
            len,
            0,
            max_leaf_triangles,
            &mut nodes,
        );

        Ok(Self {
            vertices: vertices.to_vec(),
            triangles: triangles.to_vec(),
            ordered_triangles,
            nodes,
            face_normals,
            vertex_pseudonormals,
            triangle_edge_pseudonormals,
            mesh_min,
            mesh_max,
        })
    }

    /// Input mesh vertices \[m\].
    #[must_use]
    pub fn vertices(&self) -> &[[f64; 3]] {
        &self.vertices
    }

    /// Input mesh triangles (vertex index triples).
    #[must_use]
    pub fn triangles(&self) -> &[[usize; 3]] {
        &self.triangles
    }

    /// Non-degenerate triangle indices ordered contiguously per BVH leaf.
    #[must_use]
    pub fn ordered_triangles(&self) -> &[usize] {
        &self.ordered_triangles
    }

    /// Flat array of BVH nodes (`nodes()[0]` is always the root).
    #[must_use]
    pub fn nodes(&self) -> &[TriangleBvhNode] {
        &self.nodes
    }

    /// Tight AABB `(min, max)` over all non-degenerate triangles \[m\].
    #[must_use]
    pub const fn root_aabb(&self) -> ([f64; 3], [f64; 3]) {
        (self.mesh_min, self.mesh_max)
    }

    /// Number of non-degenerate triangles indexed by the BVH.
    #[must_use]
    pub fn non_degenerate_triangle_count(&self) -> usize {
        self.ordered_triangles.len()
    }

    /// Precomputed unit face normal for triangle `triangle_index`.
    #[must_use]
    pub fn face_normal(&self, triangle_index: usize) -> [f64; 3] {
        self.face_normals[triangle_index]
    }

    /// Precomputed angle-weighted unit pseudonormal for vertex `vertex_index`.
    #[must_use]
    pub fn vertex_pseudonormal(&self, vertex_index: usize) -> [f64; 3] {
        self.vertex_pseudonormals[vertex_index]
    }

    /// Find the closest non-degenerate triangle point to `point` via iterative
    /// nearest-first BVH traversal (zero heap allocations).
    #[must_use]
    pub fn closest_triangle(&self, point: [f64; 3]) -> ClosestTriangleHit {
        let mut best_tri = self.ordered_triangles[0];
        let mut best_pt = self.vertices[self.triangles[best_tri][0]];
        let mut best_d2 = f64::INFINITY;
        let mut best_feat = ClosestFeature::Face;

        let mut stack = [(0usize, 0.0f64); MAX_BVH_DEPTH * 2 + 4];
        let mut sp = 1usize;
        stack[0] = (
            0,
            point_aabb_dist2(point, self.nodes[0].aabb_min, self.nodes[0].aabb_max),
        );

        while sp > 0 {
            sp -= 1;
            let (node_idx, lower_d2) = stack[sp];
            if lower_d2 > best_d2 {
                continue;
            }
            let node = self.nodes[node_idx];
            if node.is_leaf() {
                for &ti in &self.ordered_triangles[node.start..node.start + node.count] {
                    let [i0, i1, i2] = self.triangles[ti];
                    let (q, feat) = closest_point_on_triangle(
                        point,
                        self.vertices[i0],
                        self.vertices[i1],
                        self.vertices[i2],
                    );
                    let diff = sub3(point, q);
                    let d2 = dot3(diff, diff);
                    // Deterministic tie-break on triangle index.
                    if d2 < best_d2 || (d2 == best_d2 && ti < best_tri) {
                        best_d2 = d2;
                        best_tri = ti;
                        best_pt = q;
                        best_feat = feat;
                    }
                }
            } else {
                let left = node.left;
                let right = node.right;
                let dl =
                    point_aabb_dist2(point, self.nodes[left].aabb_min, self.nodes[left].aabb_max);
                let dr = point_aabb_dist2(
                    point,
                    self.nodes[right].aabb_min,
                    self.nodes[right].aabb_max,
                );
                // Push farther child first so the nearer child is popped first.
                if dl <= dr {
                    if dr <= best_d2 {
                        stack[sp] = (right, dr);
                        sp += 1;
                    }
                    if dl <= best_d2 {
                        stack[sp] = (left, dl);
                        sp += 1;
                    }
                } else {
                    if dl <= best_d2 {
                        stack[sp] = (left, dl);
                        sp += 1;
                    }
                    if dr <= best_d2 {
                        stack[sp] = (right, dr);
                        sp += 1;
                    }
                }
            }
        }

        ClosestTriangleHit {
            triangle_index: best_tri,
            closest_point: best_pt,
            squared_distance: best_d2,
            feature: best_feat,
        }
    }

    /// Exact signed distance from `point` to a closed orientable triangle mesh
    /// using Bærentzen–Aanæs angle-weighted pseudonormals (`< 0` inside, `> 0` outside).
    #[must_use]
    pub fn signed_distance(&self, point: [f64; 3]) -> f64 {
        let hit = self.closest_triangle(point);
        if hit.squared_distance == 0.0 {
            return 0.0;
        }
        let dist = hit.squared_distance.sqrt();
        let diff = sub3(point, hit.closest_point);
        let tri = self.triangles[hit.triangle_index];
        let pnormal = match hit.feature {
            ClosestFeature::Vertex(k) => {
                let vn = self.vertex_pseudonormals[tri[usize::from(k)]];
                if dot3(vn, vn) > 0.0 {
                    vn
                } else {
                    self.face_normals[hit.triangle_index]
                }
            }
            ClosestFeature::Edge(k) => {
                self.triangle_edge_pseudonormals[hit.triangle_index][usize::from(k)]
            }
            ClosestFeature::Face => self.face_normals[hit.triangle_index],
        };
        if dot3(diff, pnormal) < 0.0 {
            -dist
        } else {
            dist
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_bvh_recursive(
    vertices: &[[f64; 3]],
    triangles: &[[usize; 3]],
    centroids: &[[f64; 3]],
    ordered: &mut [usize],
    start: usize,
    count: usize,
    depth: usize,
    max_leaf_triangles: usize,
    nodes: &mut Vec<TriangleBvhNode>,
) -> usize {
    let mut aabb_min = [f64::INFINITY; 3];
    let mut aabb_max = [f64::NEG_INFINITY; 3];
    for &ti in &ordered[start..start + count] {
        for vi in triangles[ti] {
            let v = vertices[vi];
            aabb_min = min3(aabb_min, v);
            aabb_max = max3(aabb_max, v);
        }
    }
    let center = scale3(add3(aabb_min, aabb_max), 0.5);
    let mut max_r2 = 0.0f64;
    for &ti in &ordered[start..start + count] {
        for vi in triangles[ti] {
            let d = sub3(vertices[vi], center);
            let r2 = dot3(d, d);
            if r2 > max_r2 {
                max_r2 = r2;
            }
        }
    }
    let radius = max_r2.sqrt();

    let node_idx = nodes.len();
    nodes.push(TriangleBvhNode {
        aabb_min,
        aabb_max,
        center,
        radius,
        left: NO_CHILD,
        right: NO_CHILD,
        start,
        count,
    });

    if count <= max_leaf_triangles || depth >= MAX_BVH_DEPTH {
        return node_idx;
    }

    let extent = sub3(aabb_max, aabb_min);
    let axis = if extent[0] >= extent[1] && extent[0] >= extent[2] {
        0
    } else if extent[1] >= extent[2] {
        1
    } else {
        2
    };

    ordered[start..start + count].sort_by(|&a, &b| {
        match centroids[a][axis].total_cmp(&centroids[b][axis]) {
            Ordering::Equal => a.cmp(&b),
            other => other,
        }
    });

    let mid = count / 2;
    let left = build_bvh_recursive(
        vertices,
        triangles,
        centroids,
        ordered,
        start,
        mid,
        depth + 1,
        max_leaf_triangles,
        nodes,
    );
    let right = build_bvh_recursive(
        vertices,
        triangles,
        centroids,
        ordered,
        start + mid,
        count - mid,
        depth + 1,
        max_leaf_triangles,
        nodes,
    );

    nodes[node_idx].left = left;
    nodes[node_idx].right = right;
    nodes[node_idx].count = 0;
    node_idx
}

// ---------------------------------------------------------------------------
// C^0 Octree SDF
// ---------------------------------------------------------------------------

/// One octree cell inside [`OctreeSdf`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OctreeSdfNode {
    /// Subdivision depth (`0` = root).
    pub depth: u8,
    /// Integer lower corner on the `2^max_depth` finest grid.
    pub origin: [u32; 3],
    /// Eight child indices (`dx | (dy << 1) | (dz << 2)`), or `usize::MAX` if leaf.
    pub children: [usize; 8],
    /// Eight corner indices into [`OctreeSdf::vertex_values`] in the same bit order.
    pub corners: [usize; 8],
}

impl OctreeSdfNode {
    /// Returns `true` if this octree node is a leaf.
    #[inline]
    #[must_use]
    pub const fn is_leaf(&self) -> bool {
        self.children[0] == NO_CHILD
    }
}

/// Summary statistics recorded during [`OctreeSdf::from_triangle_mesh`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OctreeSdfStats {
    /// Total allocated octree nodes (internal + leaves).
    pub node_count: usize,
    /// Number of leaf cells.
    pub leaf_count: usize,
    /// Deepest leaf depth actually reached.
    pub max_leaf_depth: u8,
    /// Shallowest leaf depth present in the tree.
    pub min_leaf_depth: u8,
    /// Total unique shared grid corner vertices.
    pub vertex_count: usize,
    /// Number of vertices evaluated via exact BVH signed distance.
    pub evaluated_vertex_count: usize,
    /// Number of hanging vertices constrained by parent face/edge trilinear averaging.
    pub hanging_vertex_count: usize,
    /// Additional nodes created by the 2:1 balance pass.
    pub balance_nodes_added: usize,
    /// Non-degenerate input triangles indexed during construction.
    pub non_degenerate_triangles: usize,
}

/// Crack-free `C^0` adaptive octree signed distance field over a triangle mesh.
///
/// Inside the padded root AABB, [`OctreeSdf::distance`] performs trilinear
/// interpolation over shared cell corners whose hanging nodes were averaged
/// from coarser neighbor faces/edges in shallow-to-deep BFS order, and
/// [`OctreeSdf::gradient`] returns the exact analytic trilinear partial
/// derivatives. Outside the root AABB, [`OctreeSdf::distance`] returns
/// `sdf(clamped) + box_dist` (continuous across the root boundary) and
/// [`OctreeSdf::gradient`] returns a central finite-difference gradient.
#[derive(Clone, Debug)]
pub struct OctreeSdf {
    config: OctreeSdfConfig,
    grid_n: u32,
    mesh_min: [f64; 3],
    mesh_max: [f64; 3],
    root_center: [f64; 3],
    root_half: [f64; 3],
    root_min: [f64; 3],
    root_max: [f64; 3],
    nodes: Vec<OctreeSdfNode>,
    vertex_values: Vec<f64>,
    stats: OctreeSdfStats,
}

impl OctreeSdf {
    /// Build a crack-free `C^0` octree SDF from an indexed triangle mesh.
    ///
    /// For reliable inside/outside signs on concave bodies, the mesh should be
    /// closed, consistently outward-oriented, and share vertex indices along
    /// edges so angle-weighted vertex and edge pseudonormals combine all
    /// incident faces.
    pub fn from_triangle_mesh(
        vertices: &[[f64; 3]],
        triangles: &[[usize; 3]],
        config: OctreeSdfConfig,
    ) -> Result<Self, OctreeSdfError> {
        config.validate()?;
        let bvh = TriangleBvh::from_mesh(vertices, triangles)?;
        Self::from_bvh(&bvh, config)
    }

    /// Build a crack-free `C^0` octree SDF from a prebuilt [`TriangleBvh`].
    pub fn from_bvh(bvh: &TriangleBvh, config: OctreeSdfConfig) -> Result<Self, OctreeSdfError> {
        config.validate()?;
        let (mesh_min, mesh_max) = bvh.root_aabb();
        let root_center = scale3(add3(mesh_min, mesh_max), 0.5);
        let raw_half = scale3(sub3(mesh_max, mesh_min), 0.5);
        let root_half = [
            (raw_half[0] * config.aabb_padding_factor).max(OCTREE_SDF_MIN_HALF_EXTENT),
            (raw_half[1] * config.aabb_padding_factor).max(OCTREE_SDF_MIN_HALF_EXTENT),
            (raw_half[2] * config.aabb_padding_factor).max(OCTREE_SDF_MIN_HALF_EXTENT),
        ];
        let root_min = sub3(root_center, root_half);
        let root_max = add3(root_center, root_half);

        let max_depth = config.max_depth;
        let grid_n = 1u32 << max_depth;
        let inv_grid_n = 1.0 / f64::from(grid_n);
        let root_size = scale3(root_half, 2.0);

        let mut nodes = vec![OctreeSdfNode {
            depth: 0,
            origin: [0, 0, 0],
            children: [NO_CHILD; 8],
            corners: [0; 8],
        }];
        let mut nodes_by_depth: Vec<Vec<usize>> = vec![Vec::new(); usize::from(max_depth) + 1];
        nodes_by_depth[0].push(0);

        // Step 1: BFS triangle-box overlap subdivision up to max_depth.
        if max_depth > 0 {
            let mut active_tris: Vec<(usize, Vec<usize>)> =
                vec![(0, bvh.ordered_triangles().to_vec())];
            let mut head = 0usize;
            while head < active_tris.len() {
                let node_idx = active_tris[head].0;
                let parent_tris = core::mem::take(&mut active_tris[head].1);
                head += 1;

                let depth = nodes[node_idx].depth;
                if depth >= max_depth || parent_tris.is_empty() {
                    continue;
                }
                if nodes.len() + 8 > config.max_nodes {
                    return Err(OctreeSdfError::NodeBudgetExceeded {
                        max_nodes: config.max_nodes,
                    });
                }

                let origin = nodes[node_idx].origin;
                let child_depth = depth + 1;
                let child_step = 1u32 << (max_depth - child_depth);
                let child_half = [
                    0.5 * root_size[0] * f64::from(child_step) * inv_grid_n,
                    0.5 * root_size[1] * f64::from(child_step) * inv_grid_n,
                    0.5 * root_size[2] * f64::from(child_step) * inv_grid_n,
                ];

                let first_child = nodes.len();
                let mut child_indices = [NO_CHILD; 8];
                for c in 0..8usize {
                    let dx = (c & 1) as u32;
                    let dy = ((c >> 1) & 1) as u32;
                    let dz = ((c >> 2) & 1) as u32;
                    let c_origin = [
                        origin[0] + dx * child_step,
                        origin[1] + dy * child_step,
                        origin[2] + dz * child_step,
                    ];
                    let ci = first_child + c;
                    child_indices[c] = ci;
                    nodes.push(OctreeSdfNode {
                        depth: child_depth,
                        origin: c_origin,
                        children: [NO_CHILD; 8],
                        corners: [0; 8],
                    });
                    nodes_by_depth[usize::from(child_depth)].push(ci);

                    if child_depth < max_depth {
                        let c_center = [
                            root_min[0]
                                + f64::from(c_origin[0]) * inv_grid_n * root_size[0]
                                + child_half[0],
                            root_min[1]
                                + f64::from(c_origin[1]) * inv_grid_n * root_size[1]
                                + child_half[1],
                            root_min[2]
                                + f64::from(c_origin[2]) * inv_grid_n * root_size[2]
                                + child_half[2],
                        ];
                        let mut overlap = Vec::new();
                        for &ti in &parent_tris {
                            let [i0, i1, i2] = bvh.triangles()[ti];
                            if triangle_overlaps_aabb(
                                bvh.vertices()[i0],
                                bvh.vertices()[i1],
                                bvh.vertices()[i2],
                                c_center,
                                child_half,
                            ) {
                                overlap.push(ti);
                            }
                        }
                        if !overlap.is_empty() {
                            active_tris.push((ci, overlap));
                        }
                    }
                }
                nodes[node_idx].children = child_indices;
            }
        }

        // Step 2: Optional single-pass ripple-down 2:1 balance across faces & edges.
        let nodes_before_balance = nodes.len();
        if config.balance_2_to_1 && max_depth >= 2 {
            let mut offsets = Vec::with_capacity(18);
            for dz in -1i64..=1 {
                for dy in -1i64..=1 {
                    for dx in -1i64..=1 {
                        let manhattan = dx.abs() + dy.abs() + dz.abs();
                        if manhattan == 1 || manhattan == 2 {
                            offsets.push([dx, dy, dz]);
                        }
                    }
                }
            }

            for d in (2..=max_depth).rev() {
                let step = i64::from(1u32 << (max_depth - d));
                let limit = i64::from(grid_n);
                let bucket_len = nodes_by_depth[usize::from(d)].len();
                for pos in 0..bucket_len {
                    let ni = nodes_by_depth[usize::from(d)][pos];
                    let orig = nodes[ni].origin;
                    for [dx, dy, dz] in &offsets {
                        let px = i64::from(orig[0])
                            + if *dx < 0 {
                                -1
                            } else if *dx > 0 {
                                step
                            } else {
                                0
                            };
                        let py = i64::from(orig[1])
                            + if *dy < 0 {
                                -1
                            } else if *dy > 0 {
                                step
                            } else {
                                0
                            };
                        let pz = i64::from(orig[2])
                            + if *dz < 0 {
                                -1
                            } else if *dz > 0 {
                                step
                            } else {
                                0
                            };
                        if px < 0 || px >= limit || py < 0 || py >= limit || pz < 0 || pz >= limit {
                            continue;
                        }
                        let probe = [px as u32, py as u32, pz as u32];
                        let mut nb = find_leaf_at_grid(&nodes, max_depth, probe);
                        while nodes[nb].depth + 1 < d {
                            if nodes.len() + 8 > config.max_nodes {
                                return Err(OctreeSdfError::NodeBudgetExceeded {
                                    max_nodes: config.max_nodes,
                                });
                            }
                            split_empty_node(&mut nodes, &mut nodes_by_depth, max_depth, nb);
                            nb = find_leaf_at_grid(&nodes, max_depth, probe);
                        }
                    }
                }
            }
        }
        let balance_nodes_added = nodes.len() - nodes_before_balance;

        // Step 3: Allocate canonical shared integer-grid corner vertices across all nodes.
        let mut vert_map: BTreeMap<(u32, u32, u32), usize> = BTreeMap::new();
        let mut vert_coords: Vec<[u32; 3]> = Vec::new();
        for node in &mut nodes {
            let step = 1u32 << (max_depth - node.depth);
            for c in 0..8usize {
                let dx = (c & 1) as u32;
                let dy = ((c >> 1) & 1) as u32;
                let dz = ((c >> 2) & 1) as u32;
                let key = (
                    node.origin[0] + dx * step,
                    node.origin[1] + dy * step,
                    node.origin[2] + dz * step,
                );
                let vid = if let Some(&existing) = vert_map.get(&key) {
                    existing
                } else {
                    let id = vert_coords.len();
                    vert_map.insert(key, id);
                    vert_coords.push([key.0, key.1, key.2]);
                    id
                };
                node.corners[c] = vid;
            }
        }

        // Group vertices by canonical grid level (BFS shallow-to-deep).
        let mut verts_by_level: Vec<Vec<usize>> = vec![Vec::new(); usize::from(max_depth) + 1];
        for (vid, &coord) in vert_coords.iter().enumerate() {
            let level = grid_vertex_level(coord, max_depth);
            verts_by_level[usize::from(level)].push(vid);
        }
        for bucket in &mut verts_by_level {
            bucket.sort_by_key(|&vid| vert_coords[vid]);
        }

        // Step 4: Evaluate exact BVH SDF at non-hanging vertices and interpolate
        // hanging vertices from the coarsest incident leaf for exact C^0 continuity.
        let mut vertex_values = vec![0.0f64; vert_coords.len()];
        let mut evaluated_vertex_count = 0usize;
        let mut hanging_vertex_count = 0usize;

        for (level_usize, bucket) in verts_by_level.iter().enumerate() {
            let level = level_usize as u8;
            for &vid in bucket {
                let coord = vert_coords[vid];
                if let Some(coarsest_leaf) =
                    find_coarsest_hanging_leaf(&nodes, max_depth, grid_n, coord, level)
                {
                    let val = eval_leaf_trilinear_at_grid(
                        &nodes[coarsest_leaf],
                        &vertex_values,
                        max_depth,
                        coord,
                    );
                    vertex_values[vid] = val;
                    hanging_vertex_count += 1;
                } else {
                    let p = [
                        root_min[0] + f64::from(coord[0]) * inv_grid_n * root_size[0],
                        root_min[1] + f64::from(coord[1]) * inv_grid_n * root_size[1],
                        root_min[2] + f64::from(coord[2]) * inv_grid_n * root_size[2],
                    ];
                    vertex_values[vid] = bvh.signed_distance(p);
                    evaluated_vertex_count += 1;
                }
            }
        }

        let mut leaf_count = 0usize;
        let mut min_leaf_depth = max_depth;
        let mut max_leaf_depth = 0u8;
        for node in &nodes {
            if node.is_leaf() {
                leaf_count += 1;
                if node.depth < min_leaf_depth {
                    min_leaf_depth = node.depth;
                }
                if node.depth > max_leaf_depth {
                    max_leaf_depth = node.depth;
                }
            }
        }

        let stats = OctreeSdfStats {
            node_count: nodes.len(),
            leaf_count,
            max_leaf_depth,
            min_leaf_depth,
            vertex_count: vertex_values.len(),
            evaluated_vertex_count,
            hanging_vertex_count,
            balance_nodes_added,
            non_degenerate_triangles: bvh.non_degenerate_triangle_count(),
        };

        Ok(Self {
            config,
            grid_n,
            mesh_min,
            mesh_max,
            root_center,
            root_half,
            root_min,
            root_max,
            nodes,
            vertex_values,
            stats,
        })
    }

    /// Build configuration used to construct this octree.
    #[must_use]
    pub const fn config(&self) -> OctreeSdfConfig {
        self.config
    }

    /// Finest grid cell count per axis (`2^max_depth`).
    #[must_use]
    pub const fn grid_resolution(&self) -> u32 {
        self.grid_n
    }

    /// Padded root AABB center \[m\].
    #[must_use]
    pub const fn root_center(&self) -> [f64; 3] {
        self.root_center
    }

    /// Padded root AABB half-extents \[m\].
    #[must_use]
    pub const fn root_half_extents(&self) -> [f64; 3] {
        self.root_half
    }

    /// Padded root AABB `(min, max)` \[m\].
    #[must_use]
    pub const fn root_aabb(&self) -> ([f64; 3], [f64; 3]) {
        (self.root_min, self.root_max)
    }

    /// Unpadded input triangle mesh AABB `(min, max)` \[m\].
    #[must_use]
    pub const fn mesh_aabb(&self) -> ([f64; 3], [f64; 3]) {
        (self.mesh_min, self.mesh_max)
    }

    /// Flat array of octree nodes (`nodes()[0]` is root).
    #[must_use]
    pub fn nodes(&self) -> &[OctreeSdfNode] {
        &self.nodes
    }

    /// Shared corner signed-distance values indexed by [`OctreeSdfNode::corners`].
    #[must_use]
    pub fn vertex_values(&self) -> &[f64] {
        &self.vertex_values
    }

    /// Construction statistics.
    #[must_use]
    pub const fn stats(&self) -> OctreeSdfStats {
        self.stats
    }

    /// Returns the depth of the leaf cell containing `point`, or `None` if
    /// `point` lies strictly outside the padded root AABB.
    #[must_use]
    pub fn leaf_depth_at(&self, point: [f64; 3]) -> Option<u8> {
        if !self.contains_point(point) {
            return None;
        }
        Some(self.nodes[self.find_leaf_for_point(point)].depth)
    }

    /// Returns `true` if `point` lies inside or on the padded root AABB.
    #[inline]
    #[must_use]
    pub fn contains_point(&self, point: [f64; 3]) -> bool {
        point[0] >= self.root_min[0]
            && point[0] <= self.root_max[0]
            && point[1] >= self.root_min[1]
            && point[1] <= self.root_max[1]
            && point[2] >= self.root_min[2]
            && point[2] <= self.root_max[2]
    }

    /// Signed Euclidean distance to the surface (`< 0` inside, `> 0` outside) \[m\].
    ///
    /// Inside the root AABB this evaluates the `C^0` trilinear field. Outside,
    /// it projects `point` onto the root AABB (`box_projection`) and returns
    /// `sdf(clamped) + box_dist`, remaining continuous across the boundary.
    #[must_use]
    pub fn distance(&self, point: [f64; 3]) -> f64 {
        let (clamped, box_dist) = self.project_to_root_box(point);
        let base = self.trilinear_distance_clamped(clamped);
        if box_dist > 0.0 {
            base + box_dist
        } else {
            base
        }
    }

    /// Gradient of [`OctreeSdf::distance`] at `point`.
    ///
    /// Exact analytic trilinear partial derivatives inside the root AABB;
    /// central finite differences outside the root AABB.
    #[must_use]
    pub fn gradient(&self, point: [f64; 3]) -> [f64; 3] {
        self.distance_and_gradient(point).1
    }

    /// Evaluates both [`OctreeSdf::distance`] and [`OctreeSdf::gradient`] at `point`.
    #[must_use]
    pub fn distance_and_gradient(&self, point: [f64; 3]) -> (f64, [f64; 3]) {
        if self.contains_point(point) {
            self.trilinear_value_and_grad(point)
        } else {
            let val = self.distance(point);
            let eps = self.config.exterior_fd_eps;
            let inv_2eps = 0.5 / eps;
            let gx = (self.distance([point[0] + eps, point[1], point[2]])
                - self.distance([point[0] - eps, point[1], point[2]]))
                * inv_2eps;
            let gy = (self.distance([point[0], point[1] + eps, point[2]])
                - self.distance([point[0], point[1] - eps, point[2]]))
                * inv_2eps;
            let gz = (self.distance([point[0], point[1], point[2] + eps])
                - self.distance([point[0], point[1], point[2] - eps]))
                * inv_2eps;
            (val, [gx, gy, gz])
        }
    }

    /// Projects `point` onto the padded root AABB, returning `(clamped, box_dist)`
    /// (`box_dist == 0.0` when `point` is inside or on the boundary).
    #[inline]
    #[must_use]
    pub fn project_to_root_box(&self, point: [f64; 3]) -> ([f64; 3], f64) {
        let clamped = [
            point[0].clamp(self.root_min[0], self.root_max[0]),
            point[1].clamp(self.root_min[1], self.root_max[1]),
            point[2].clamp(self.root_min[2], self.root_max[2]),
        ];
        let diff = sub3(point, clamped);
        let d2 = dot3(diff, diff);
        let box_dist = if d2 > 0.0 { d2.sqrt() } else { 0.0 };
        (clamped, box_dist)
    }

    #[inline]
    fn cell_bounds(&self, node: &OctreeSdfNode) -> ([f64; 3], [f64; 3]) {
        let inv_grid = 1.0 / f64::from(self.grid_n);
        let step = 1u32 << (self.config.max_depth - node.depth);
        let full = [
            self.root_max[0] - self.root_min[0],
            self.root_max[1] - self.root_min[1],
            self.root_max[2] - self.root_min[2],
        ];
        let lo = [
            self.root_min[0] + f64::from(node.origin[0]) * inv_grid * full[0],
            self.root_min[1] + f64::from(node.origin[1]) * inv_grid * full[1],
            self.root_min[2] + f64::from(node.origin[2]) * inv_grid * full[2],
        ];
        let size = [
            f64::from(step) * inv_grid * full[0],
            f64::from(step) * inv_grid * full[1],
            f64::from(step) * inv_grid * full[2],
        ];
        (lo, size)
    }

    #[inline]
    fn find_leaf_for_point(&self, p: [f64; 3]) -> usize {
        let mut idx = 0usize;
        let inv_grid = 1.0 / f64::from(self.grid_n);
        let full = [
            self.root_max[0] - self.root_min[0],
            self.root_max[1] - self.root_min[1],
            self.root_max[2] - self.root_min[2],
        ];
        while !self.nodes[idx].is_leaf() {
            let node = &self.nodes[idx];
            let half_step = 1u32 << (self.config.max_depth - node.depth - 1);
            let mx = self.root_min[0] + f64::from(node.origin[0] + half_step) * inv_grid * full[0];
            let my = self.root_min[1] + f64::from(node.origin[1] + half_step) * inv_grid * full[1];
            let mz = self.root_min[2] + f64::from(node.origin[2] + half_step) * inv_grid * full[2];
            let c = usize::from(p[0] >= mx)
                | (usize::from(p[1] >= my) << 1)
                | (usize::from(p[2] >= mz) << 2);
            idx = node.children[c];
        }
        idx
    }

    #[inline]
    fn trilinear_distance_clamped(&self, p: [f64; 3]) -> f64 {
        let leaf = &self.nodes[self.find_leaf_for_point(p)];
        let (lo, size) = self.cell_bounds(leaf);
        let tx = ((p[0] - lo[0]) / size[0]).clamp(0.0, 1.0);
        let ty = ((p[1] - lo[1]) / size[1]).clamp(0.0, 1.0);
        let tz = ((p[2] - lo[2]) / size[2]).clamp(0.0, 1.0);
        let wx0 = 1.0 - tx;
        let wy0 = 1.0 - ty;
        let wz0 = 1.0 - tz;

        let c000 = self.vertex_values[leaf.corners[0]];
        let c100 = self.vertex_values[leaf.corners[1]];
        let c010 = self.vertex_values[leaf.corners[2]];
        let c110 = self.vertex_values[leaf.corners[3]];
        let c001 = self.vertex_values[leaf.corners[4]];
        let c101 = self.vertex_values[leaf.corners[5]];
        let c011 = self.vertex_values[leaf.corners[6]];
        let c111 = self.vertex_values[leaf.corners[7]];

        let c00 = c000 * wx0 + c100 * tx;
        let c10 = c010 * wx0 + c110 * tx;
        let c01 = c001 * wx0 + c101 * tx;
        let c11 = c011 * wx0 + c111 * tx;
        let c0 = c00 * wy0 + c10 * ty;
        let c1 = c01 * wy0 + c11 * ty;
        c0 * wz0 + c1 * tz
    }

    #[inline]
    fn trilinear_value_and_grad(&self, p: [f64; 3]) -> (f64, [f64; 3]) {
        let leaf = &self.nodes[self.find_leaf_for_point(p)];
        let (lo, size) = self.cell_bounds(leaf);
        let tx = ((p[0] - lo[0]) / size[0]).clamp(0.0, 1.0);
        let ty = ((p[1] - lo[1]) / size[1]).clamp(0.0, 1.0);
        let tz = ((p[2] - lo[2]) / size[2]).clamp(0.0, 1.0);
        let wx0 = 1.0 - tx;
        let wy0 = 1.0 - ty;
        let wz0 = 1.0 - tz;

        let c000 = self.vertex_values[leaf.corners[0]];
        let c100 = self.vertex_values[leaf.corners[1]];
        let c010 = self.vertex_values[leaf.corners[2]];
        let c110 = self.vertex_values[leaf.corners[3]];
        let c001 = self.vertex_values[leaf.corners[4]];
        let c101 = self.vertex_values[leaf.corners[5]];
        let c011 = self.vertex_values[leaf.corners[6]];
        let c111 = self.vertex_values[leaf.corners[7]];

        let c00 = c000 * wx0 + c100 * tx;
        let c10 = c010 * wx0 + c110 * tx;
        let c01 = c001 * wx0 + c101 * tx;
        let c11 = c011 * wx0 + c111 * tx;
        let c0 = c00 * wy0 + c10 * ty;
        let c1 = c01 * wy0 + c11 * ty;
        let val = c0 * wz0 + c1 * tz;

        let dx = ((c100 - c000) * wy0 * wz0
            + (c110 - c010) * ty * wz0
            + (c101 - c001) * wy0 * tz
            + (c111 - c011) * ty * tz)
            / size[0];
        let dy = ((c010 - c000) * wx0 * wz0
            + (c110 - c100) * tx * wz0
            + (c011 - c001) * wx0 * tz
            + (c111 - c101) * tx * tz)
            / size[1];
        let dz = ((c001 - c000) * wx0 * wy0
            + (c101 - c100) * tx * wy0
            + (c011 - c010) * wx0 * ty
            + (c111 - c110) * tx * ty)
            / size[2];

        (val, [dx, dy, dz])
    }
}

// ---------------------------------------------------------------------------
// Octree grid helpers for balancing and C^0 hanging-node averaging
// ---------------------------------------------------------------------------

#[inline]
fn find_leaf_at_grid(nodes: &[OctreeSdfNode], max_depth: u8, cell: [u32; 3]) -> usize {
    let mut idx = 0usize;
    while !nodes[idx].is_leaf() {
        let node = &nodes[idx];
        let half = 1u32 << (max_depth - node.depth - 1);
        let c = usize::from(cell[0] >= node.origin[0] + half)
            | (usize::from(cell[1] >= node.origin[1] + half) << 1)
            | (usize::from(cell[2] >= node.origin[2] + half) << 2);
        idx = node.children[c];
    }
    idx
}

fn split_empty_node(
    nodes: &mut Vec<OctreeSdfNode>,
    nodes_by_depth: &mut [Vec<usize>],
    max_depth: u8,
    node_idx: usize,
) {
    let origin = nodes[node_idx].origin;
    let child_depth = nodes[node_idx].depth + 1;
    let child_step = 1u32 << (max_depth - child_depth);
    let first_child = nodes.len();
    let mut children = [NO_CHILD; 8];
    for (c, slot) in children.iter_mut().enumerate() {
        let dx = (c & 1) as u32;
        let dy = ((c >> 1) & 1) as u32;
        let dz = ((c >> 2) & 1) as u32;
        let ci = first_child + c;
        *slot = ci;
        nodes.push(OctreeSdfNode {
            depth: child_depth,
            origin: [
                origin[0] + dx * child_step,
                origin[1] + dy * child_step,
                origin[2] + dz * child_step,
            ],
            children: [NO_CHILD; 8],
            corners: [0; 8],
        });
        nodes_by_depth[usize::from(child_depth)].push(ci);
    }
    nodes[node_idx].children = children;
}

/// Returns the smallest octree depth `d` at which `coord` is a valid grid corner.
#[inline]
fn grid_vertex_level(coord: [u32; 3], max_depth: u8) -> u8 {
    let combined = coord[0] | coord[1] | coord[2];
    if combined == 0 {
        return 0;
    }
    let tz = combined.trailing_zeros();
    let shift = tz.min(u32::from(max_depth)) as u8;
    max_depth - shift
}

/// If grid vertex `coord` (at canonical `level`) lies on the interior of a face
/// or edge of a coarser leaf (`leaf.depth < level`), returns the coarsest such
/// leaf index. Otherwise returns `None`.
fn find_coarsest_hanging_leaf(
    nodes: &[OctreeSdfNode],
    max_depth: u8,
    grid_n: u32,
    coord: [u32; 3],
    level: u8,
) -> Option<usize> {
    if level == 0 {
        return None;
    }
    let step = 1u32 << (max_depth - level);
    let odd = [
        (coord[0] & step) != 0,
        (coord[1] & step) != 0,
        (coord[2] & step) != 0,
    ];
    let odd_count = usize::from(odd[0]) + usize::from(odd[1]) + usize::from(odd[2]);
    if odd_count == 3 {
        // Strictly inside a subdivided parent cell: never hanging.
        return None;
    }

    let mut best_leaf: Option<usize> = None;
    let mut best_depth = level;

    let limit = i64::from(grid_n);
    // Probe every finest-grid voxel incident to `coord` along even axes.
    let rx: &[i64] = if odd[0] { &[0] } else { &[-1, 0] };
    let ry: &[i64] = if odd[1] { &[0] } else { &[-1, 0] };
    let rz: &[i64] = if odd[2] { &[0] } else { &[-1, 0] };

    for &ox in rx {
        let px = i64::from(coord[0]) + ox;
        if px < 0 || px >= limit {
            continue;
        }
        for &oy in ry {
            let py = i64::from(coord[1]) + oy;
            if py < 0 || py >= limit {
                continue;
            }
            for &oz in rz {
                let pz = i64::from(coord[2]) + oz;
                if pz < 0 || pz >= limit {
                    continue;
                }
                let leaf_idx =
                    find_leaf_at_grid(nodes, max_depth, [px as u32, py as u32, pz as u32]);
                let d = nodes[leaf_idx].depth;
                if d < best_depth {
                    best_depth = d;
                    best_leaf = Some(leaf_idx);
                }
            }
        }
    }

    best_leaf
}

/// Evaluates a coarser leaf's trilinear interpolant at an integer grid coordinate
/// `coord` lying on one of its faces or edges.
///
/// For a 1-level transition (`leaf.depth + 1 == level`), this reduces identically
/// to the exact `0.5 * (c0 + c1)` edge midpoint or `0.25 * (c00 + c10 + c01 + c11)`
/// face midpoint average.
#[inline]
fn eval_leaf_trilinear_at_grid(
    leaf: &OctreeSdfNode,
    vertex_values: &[f64],
    max_depth: u8,
    coord: [u32; 3],
) -> f64 {
    let step = f64::from(1u32 << (max_depth - leaf.depth));
    let tx = f64::from(coord[0] - leaf.origin[0]) / step;
    let ty = f64::from(coord[1] - leaf.origin[1]) / step;
    let tz = f64::from(coord[2] - leaf.origin[2]) / step;
    let wx0 = 1.0 - tx;
    let wy0 = 1.0 - ty;
    let wz0 = 1.0 - tz;

    let c000 = vertex_values[leaf.corners[0]];
    let c100 = vertex_values[leaf.corners[1]];
    let c010 = vertex_values[leaf.corners[2]];
    let c110 = vertex_values[leaf.corners[3]];
    let c001 = vertex_values[leaf.corners[4]];
    let c101 = vertex_values[leaf.corners[5]];
    let c011 = vertex_values[leaf.corners[6]];
    let c111 = vertex_values[leaf.corners[7]];

    let c00 = c000 * wx0 + c100 * tx;
    let c10 = c010 * wx0 + c110 * tx;
    let c01 = c001 * wx0 + c101 * tx;
    let c11 = c011 * wx0 + c111 * tx;
    let c0 = c00 * wy0 + c10 * ty;
    let c1 = c01 * wy0 + c11 * ty;
    c0 * wz0 + c1 * tz
}
