//! Pure-Rust 3D convex hull, coplanar polygon merging, `polymap` adjacency,
//! and MuJoCo 4.1.1-style 4-wide SoA edge blocks ([`HullEdgeBlocks4`]).
//!
//! Arithmetic uses ordinary `f64` with zero fused multiply-add (`.mul_add`)
//! for cross-ISA determinism.
#![forbid(unsafe_code)]

use crate::primitives::{add, cross, dot, scale, sub};
use core::fmt;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Minimum hull vertex count at which [`HullEdgeBlocks4`] hill-climbing is built.
///
/// Smaller polytopes run a deterministic exhaustive `O(V)` scan.
pub const HILLCLIMB_MIN_VERTICES: usize = 10;

/// Default dihedral angle tolerance (radians) for merging coplanar hull
/// triangles into convex polygon faces for MultiCCD patch clipping.
pub const DEFAULT_COPLANAR_ANGLE_TOL_RAD: f64 = 0.01;

/// Number of discrete 3×3×3 cube seed directions `(cx, cy, cz) in {-1, 0, 1}^3`.
pub const EXTREMA_DIRECTIONS: usize = 27;

/// Threshold for quantizing a unit local direction onto `{-1, 0, 1}^3`
/// (MuJoCo `mjc_hillclimbSupport`).
pub const QUANTIZE_THRESHOLD: f64 = 0.4;

/// Typed refusal for [`ConvexHull`] construction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HullError {
    /// Fewer than 4 points were supplied.
    TooFewPoints {
        /// Number of supplied points.
        got: usize,
    },
    /// A supplied coordinate is `NaN` or infinite.
    NonFinite {
        /// Zero-based index of the offending point.
        index: usize,
    },
    /// The coplanar merge angle tolerance is not finite or out of `[0, pi/2)`.
    InvalidAngleTolerance {
        /// Supplied angle tolerance in radians.
        angle_tol_rad: f64,
    },
    /// The input point cloud lacks positive 3D volume (coincident, collinear,
    /// or coplanar).
    DegeneratePointCloud {
        /// Short machine-stable reason string.
        reason: &'static str,
    },
}

impl fmt::Display for HullError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooFewPoints { got } => {
                write!(f, "convex hull requires at least 4 points, got {got}")
            }
            Self::NonFinite { index } => {
                write!(
                    f,
                    "convex hull input point {index} has non-finite coordinate"
                )
            }
            Self::InvalidAngleTolerance { angle_tol_rad } => write!(
                f,
                "coplanar merge angle tolerance {angle_tol_rad} must be in [0, pi/2)"
            ),
            Self::DegeneratePointCloud { reason } => {
                write!(f, "degenerate convex hull point cloud: {reason}")
            }
        }
    }
}

impl core::error::Error for HullError {}

/// MuJoCo 4.1.1-style 4-wide Structure-of-Arrays hull edge blocks for
/// branchless-tail hill-climbing support queries.
///
/// Unused tail lanes in every 4-wide block are padded with the **owner
/// vertex** `(ux, uy, uz)` and `owner_id`. Because `dot(owner, dir) <= max`,
/// tail lanes can never satisfy strict `>` — eliminating tail masks/branches
/// while guaranteeing exact argmax dot-product parity with exhaustive scan.
#[derive(Clone, Debug, PartialEq)]
pub struct HullEdgeBlocks4 {
    /// Farthest local hull vertex index for each `(cx, cy, cz) in {-1, 0, 1}^3`,
    /// indexed as `(cx + 1) * 9 + (cy + 1) * 3 + (cz + 1)`.
    pub extrema: [u32; EXTREMA_DIRECTIONS],
    /// `[b0, b1)` block slice per hull vertex (`ceil(deg / 4)` blocks).
    pub hull_blk: Vec<[u32; 2]>,
    /// 4-wide SoA neighbor coordinates `[x0..3, y0..3, z0..3]` per block.
    pub edge_vert: Vec<[f64; 12]>,
    /// 4-wide neighbor local hull vertex IDs per block (tails padded with owner).
    pub edge_id: Vec<[u32; 4]>,
}

impl HullEdgeBlocks4 {
    /// Quantize a local direction onto the 3×3×3 extrema table index `0..27`.
    ///
    /// Scales [`QUANTIZE_THRESHOLD`] (`0.4`) by `||local_dir||` so both unit
    /// and unnormalized nonzero directions map identically.
    #[must_use]
    pub fn quantize_direction(local_dir: [f64; 3]) -> usize {
        let mut dir = local_dir;
        let mut norm_sq = dot(dir, dir);
        // Peak-scale only when `dot(dir, dir)` overflows or underflows into
        // subnormals/zero, preserving 0-ULP arithmetic on normal vectors while
        // keeping arbitrary finite unnormalized directions scale-invariant.
        if (!norm_sq.is_finite() || norm_sq < f64::MIN_POSITIVE)
            && dir[0].is_finite()
            && dir[1].is_finite()
            && dir[2].is_finite()
        {
            let peak = dir[0].abs().max(dir[1].abs()).max(dir[2].abs());
            if peak > 0.0 {
                dir = [dir[0] / peak, dir[1] / peak, dir[2] / peak];
                norm_sq = dot(dir, dir);
            }
        }
        let norm = norm_sq.sqrt();
        let threshold = QUANTIZE_THRESHOLD * norm;
        let q = |c: f64| -> usize {
            if c > threshold {
                2
            } else if c < -threshold {
                0
            } else {
                1
            }
        };
        q(dir[0]) * 9 + q(dir[1]) * 3 + q(dir[2])
    }

    /// Build an optional single-precision (`f32`) copy of `edge_vert` for fast
    /// callers willing to trade precision for cache footprint.
    #[must_use]
    pub fn to_f32_edge_blocks(&self) -> Vec<[f32; 12]> {
        self.edge_vert
            .iter()
            .map(|blk| blk.map(|c| c as f32))
            .collect()
    }
}

/// One merged convex polygon face on a [`ConvexHull`].
///
/// Vertices stored in `poly_verts[vert_start..vert_start + vert_len]` are
/// ordered counter-clockwise when viewed from outside along `+normal`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HullPolygon {
    /// Outward unit face normal in hull local coordinates.
    pub normal: [f64; 3],
    /// Supporting plane offset `max_i dot(normal, v_i)`.
    pub offset: f64,
    /// Starting offset into the hull's flattened polygon vertex array.
    pub vert_start: u32,
    /// Number of vertices in this convex polygon (`>= 3`).
    pub vert_len: u32,
}

/// Validated 3D convex polytope with optional [`HullEdgeBlocks4`] acceleration
/// and merged coplanar polygon faces + vertex-to-polygon `polymap` adjacency.
#[derive(Clone, Debug, PartialEq)]
pub struct ConvexHull {
    vertices: Vec<[f64; 3]>,
    triangles: Vec<[u32; 3]>,
    center: [f64; 3],
    bounding_radius: f64,
    neighbor_adr: Vec<[u32; 2]>,
    neighbors: Vec<u32>,
    edge_blocks: Option<HullEdgeBlocks4>,
    polygons: Vec<HullPolygon>,
    poly_verts: Vec<u32>,
    polymap_adr: Vec<[u32; 2]>,
    polymap: Vec<u32>,
    max_poly_verts: usize,
    max_vert_poly_deg: usize,
}

#[derive(Clone, Copy)]
struct RawFace {
    verts: [usize; 3],
    normal: [f64; 3],
    offset: f64,
}

impl ConvexHull {
    /// Construct a validated 3D convex hull from a point cloud using
    /// [`DEFAULT_COPLANAR_ANGLE_TOL_RAD`] (`0.01 rad`).
    ///
    /// # Errors
    /// Refuses fewer than 4 points, non-finite coordinates, or zero-volume
    /// (coincident/collinear/coplanar) point sets.
    pub fn from_points(points: &[[f64; 3]]) -> Result<Self, HullError> {
        Self::from_points_with_options(points, DEFAULT_COPLANAR_ANGLE_TOL_RAD)
    }

    /// Construct a validated 3D convex hull with an explicit coplanar face
    /// merge angle tolerance in radians (`[0.0, pi/2)`).
    ///
    /// # Errors
    /// Refuses invalid angle tolerance, fewer than 4 points, non-finite
    /// coordinates, or degenerate point clouds.
    #[allow(clippy::too_many_lines)]
    pub fn from_points_with_options(
        points: &[[f64; 3]],
        angle_tol_rad: f64,
    ) -> Result<Self, HullError> {
        Self::from_points_capped(points, None, angle_tol_rad)
    }

    /// Construct a validated 3D convex hull optionally capped to at most
    /// `max_vertices` vertices (matching MuJoCo `maxhullvert` / Qhull `Q9 TA(max-4)`
    /// furthest-of-all-furthest incremental insertion; values `< 4` are refused).
    ///
    /// # Errors
    /// Refuses invalid angle tolerance, `max_vertices < Some(4)`, fewer than 4
    /// points, non-finite coordinates, or degenerate point clouds.
    #[allow(clippy::too_many_lines)]
    pub fn from_points_capped(
        points: &[[f64; 3]],
        max_vertices: Option<usize>,
        angle_tol_rad: f64,
    ) -> Result<Self, HullError> {
        if let Some(cap) = max_vertices
            && cap < 4
        {
            return Err(HullError::TooFewPoints { got: cap });
        }
        if !angle_tol_rad.is_finite()
            || angle_tol_rad < 0.0
            || angle_tol_rad >= core::f64::consts::FRAC_PI_2
        {
            return Err(HullError::InvalidAngleTolerance { angle_tol_rad });
        }
        if points.len() < 4 {
            return Err(HullError::TooFewPoints { got: points.len() });
        }
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for (index, p) in points.iter().enumerate() {
            if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
                return Err(HullError::NonFinite { index });
            }
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let span = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(hi[2] - lo[2]);
        if !span.is_finite() || span <= 0.0 {
            return Err(HullError::DegeneratePointCloud {
                reason: "all points are coincident",
            });
        }
        let eps = 1.0e-11 * span;
        let area_eps = 1.0e-14 * span * span;
        let vol_eps = 1.0e-14 * span * span * span;

        // Seed simplex: farthest pair among axis extrema.
        let mut extrema_seed = [0usize; 6];
        for k in 0..3 {
            let mut imin = 0usize;
            let mut imax = 0usize;
            for (i, p) in points.iter().enumerate().skip(1) {
                if p[k] < points[imin][k] {
                    imin = i;
                }
                if p[k] > points[imax][k] {
                    imax = i;
                }
            }
            extrema_seed[2 * k] = imin;
            extrema_seed[2 * k + 1] = imax;
        }
        let mut best_d2 = -1.0_f64;
        let mut i0 = 0usize;
        let mut i1 = 1usize;
        for &a in &extrema_seed {
            for &b in &extrema_seed {
                let d = sub(points[b], points[a]);
                let d2 = dot(d, d);
                if d2 > best_d2 {
                    best_d2 = d2;
                    i0 = a;
                    i1 = b;
                }
            }
        }
        if best_d2 <= area_eps {
            return Err(HullError::DegeneratePointCloud {
                reason: "points are coincident within tolerance",
            });
        }

        // Third point farthest from line (i0, i1).
        let line = sub(points[i1], points[i0]);
        let mut best_cross2 = -1.0_f64;
        let mut i2 = 0usize;
        for (i, &p) in points.iter().enumerate() {
            if i == i0 || i == i1 {
                continue;
            }
            let c = cross(sub(p, points[i0]), line);
            let c2 = dot(c, c);
            if c2 > best_cross2 {
                best_cross2 = c2;
                i2 = i;
            }
        }
        if best_cross2.sqrt() <= area_eps {
            return Err(HullError::DegeneratePointCloud {
                reason: "points are collinear",
            });
        }

        // Fourth point farthest from plane (i0, i1, i2).
        let tri_n = cross(sub(points[i1], points[i0]), sub(points[i2], points[i0]));
        let mut best_vol = -1.0_f64;
        let mut i3 = 0usize;
        for (i, &p) in points.iter().enumerate() {
            if i == i0 || i == i1 || i == i2 {
                continue;
            }
            let vol = dot(sub(p, points[i0]), tri_n).abs();
            if vol > best_vol {
                best_vol = vol;
                i3 = i;
            }
        }
        if best_vol <= vol_eps {
            return Err(HullError::DegeneratePointCloud {
                reason: "points are coplanar",
            });
        }
        // Orient (i0, i1, i2) so its outward normal points AWAY from i3.
        if dot(sub(points[i3], points[i0]), tri_n) > 0.0 {
            core::mem::swap(&mut i1, &mut i2);
        }

        let make_raw_face = |a: usize, b: usize, c: usize| -> Option<RawFace> {
            let pa = points[a];
            let nn = cross(sub(points[b], pa), sub(points[c], pa));
            let len = dot(nn, nn).sqrt();
            if !len.is_finite() || len <= 1.0e-15 * span * span {
                return None;
            }
            let normal = scale(nn, 1.0 / len);
            Some(RawFace {
                verts: [a, b, c],
                normal,
                offset: dot(normal, pa),
            })
        };

        let mut faces = Vec::with_capacity(64);
        for [a, b, c] in [[i0, i1, i2], [i0, i3, i1], [i1, i3, i2], [i2, i3, i0]] {
            let face = make_raw_face(a, b, c).ok_or(HullError::DegeneratePointCloud {
                reason: "initial tetrahedron face degenerate",
            })?;
            faces.push(face);
        }

        // Deterministic farthest-outside incremental convex hull.
        let mut remaining: Vec<usize> = (0..points.len())
            .filter(|&i| i != i0 && i != i1 && i != i2 && i != i3)
            .collect();
        let mut next_remaining = Vec::with_capacity(remaining.len());
        let mut vis_edges: BTreeSet<(usize, usize)> = BTreeSet::new();
        let mut keep_faces: Vec<RawFace> = Vec::with_capacity(64);

        let mut active_verts: BTreeSet<usize> = BTreeSet::from([i0, i1, i2, i3]);
        while !remaining.is_empty() {
            if let Some(cap) = max_vertices
                && active_verts.len() >= cap
            {
                break;
            }
            let mut best_idx: Option<usize> = None;
            let mut best_dist = eps;
            next_remaining.clear();
            for &idx in &remaining {
                let p = points[idx];
                let mut max_d = f64::NEG_INFINITY;
                for f in &faces {
                    let d = dot(f.normal, p) - f.offset;
                    if d > max_d {
                        max_d = d;
                    }
                }
                if max_d > eps {
                    next_remaining.push(idx);
                    if max_d > best_dist {
                        best_dist = max_d;
                        best_idx = Some(idx);
                    }
                }
            }
            let Some(pivot) = best_idx else {
                break;
            };
            let p = points[pivot];
            vis_edges.clear();
            keep_faces.clear();
            for &f in &faces {
                if dot(f.normal, p) - f.offset > eps {
                    let [a, b, c] = f.verts;
                    vis_edges.insert((a, b));
                    vis_edges.insert((b, c));
                    vis_edges.insert((c, a));
                } else {
                    keep_faces.push(f);
                }
            }
            for &(u, v) in &vis_edges {
                if !vis_edges.contains(&(v, u))
                    && let Some(nf) = make_raw_face(u, v, pivot)
                {
                    keep_faces.push(nf);
                }
            }
            core::mem::swap(&mut faces, &mut keep_faces);
            if max_vertices.is_some() {
                active_verts.clear();
                for f in &faces {
                    active_verts.insert(f.verts[0]);
                    active_verts.insert(f.verts[1]);
                    active_verts.insert(f.verts[2]);
                }
            }
            remaining.clear();
            for &idx in &next_remaining {
                if idx != pivot {
                    remaining.push(idx);
                }
            }
        }

        if faces.len() < 4 {
            return Err(HullError::DegeneratePointCloud {
                reason: "collapsed hull has fewer than 4 faces",
            });
        }

        // Compact hull extreme vertices in deterministic ascending original-index order.
        let mut orig_to_local: BTreeMap<usize, u32> = BTreeMap::new();
        for f in &faces {
            for &v in &f.verts {
                orig_to_local.insert(v, 0);
            }
        }
        let mut vertices = Vec::with_capacity(orig_to_local.len());
        for (&orig, slot) in &mut orig_to_local {
            *slot = vertices.len() as u32;
            vertices.push(points[orig]);
        }
        let num_verts = vertices.len();
        let triangles: Vec<[u32; 3]> = faces
            .iter()
            .map(|f| {
                [
                    orig_to_local[&f.verts[0]],
                    orig_to_local[&f.verts[1]],
                    orig_to_local[&f.verts[2]],
                ]
            })
            .collect();

        // Interior centroid and bounding radius about the local origin.
        let mut sum = [0.0; 3];
        let mut max_r2 = 0.0_f64;
        for &v in &vertices {
            sum = add(sum, v);
            max_r2 = max_r2.max(dot(v, v));
        }
        let center = scale(sum, 1.0 / (num_verts as f64));
        let bounding_radius = max_r2.sqrt();

        // Verify outward triangle orientation relative to interior centroid.
        let mut oriented_tris = triangles;
        for tri in &mut oriented_tris {
            let pa = vertices[tri[0] as usize];
            let pb = vertices[tri[1] as usize];
            let pc = vertices[tri[2] as usize];
            let nn = cross(sub(pb, pa), sub(pc, pa));
            if dot(nn, sub(pa, center)) < 0.0 {
                tri.swap(1, 2);
            }
        }

        // Build sorted undirected 1-skeleton adjacency from the triangulated hull.
        let mut adj_sets: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); num_verts];
        for &[a, b, c] in &oriented_tris {
            adj_sets[a as usize].insert(b);
            adj_sets[a as usize].insert(c);
            adj_sets[b as usize].insert(a);
            adj_sets[b as usize].insert(c);
            adj_sets[c as usize].insert(a);
            adj_sets[c as usize].insert(b);
        }
        let mut neighbor_adr = Vec::with_capacity(num_verts);
        let mut neighbors = Vec::new();
        for set in &adj_sets {
            let start = neighbors.len() as u32;
            neighbors.extend(set.iter().copied());
            neighbor_adr.push([start, neighbors.len() as u32]);
        }

        // Build 4-wide SoA edge blocks for V >= HILLCLIMB_MIN_VERTICES.
        let edge_blocks = if num_verts >= HILLCLIMB_MIN_VERTICES {
            Some(build_edge_blocks4(&vertices, &neighbor_adr, &neighbors))
        } else {
            None
        };

        // Merge coplanar triangles into convex polygons + vertex->polygon polymap.
        let (polygons, poly_verts, polymap_adr, polymap, max_poly_verts, max_vert_poly_deg) =
            merge_coplanar_polygons(&vertices, &oriented_tris, angle_tol_rad, span);

        Ok(Self {
            vertices,
            triangles: oriented_tris,
            center,
            bounding_radius,
            neighbor_adr,
            neighbors,
            edge_blocks,
            polygons,
            poly_verts,
            polymap_adr,
            polymap,
            max_poly_verts,
            max_vert_poly_deg,
        })
    }

    /// Shift `points` by their AABB midpoint `mid` and divide by `size = max_extent`
    /// into `[-0.5, 0.5]^3` before constructing a validated 3D convex hull.
    ///
    /// Eliminates world-offset coordinate cancellation (e.g. millimeter parts at
    /// `1e8 m` offsets) and `span^3` overflow/underflow across extreme physical
    /// scales (`1e-110..1e110 m`). Returns `(hull, mid, size)` where world
    /// coordinates reconstruct as `mid + size * q`.
    ///
    /// # Errors
    /// Refuses fewer than 4 points, non-finite coordinates, or degenerate
    /// (coincident/collinear/coplanar) point clouds.
    pub fn from_points_scale_normalized(
        points: &[[f64; 3]],
    ) -> Result<(Self, [f64; 3], f64), HullError> {
        Self::from_points_scale_normalized_with_options(
            points,
            None,
            DEFAULT_COPLANAR_ANGLE_TOL_RAD,
        )
    }

    /// Scale-normalized [`Self::from_points_capped`] constructor shifting by the
    /// AABB midpoint `mid` and dividing by `size = max_extent` into `[-0.5, 0.5]^3`.
    ///
    /// # Errors
    /// Refuses invalid angle tolerance, `max_vertices < Some(4)`, fewer than 4
    /// points, non-finite coordinates, or degenerate point clouds.
    pub fn from_points_scale_normalized_with_options(
        points: &[[f64; 3]],
        max_vertices: Option<usize>,
        angle_tol_rad: f64,
    ) -> Result<(Self, [f64; 3], f64), HullError> {
        if let Some(cap) = max_vertices
            && cap < 4
        {
            return Err(HullError::TooFewPoints { got: cap });
        }
        if !angle_tol_rad.is_finite()
            || angle_tol_rad < 0.0
            || angle_tol_rad >= core::f64::consts::FRAC_PI_2
        {
            return Err(HullError::InvalidAngleTolerance { angle_tol_rad });
        }
        if points.len() < 4 {
            return Err(HullError::TooFewPoints { got: points.len() });
        }
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for (index, p) in points.iter().enumerate() {
            if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
                return Err(HullError::NonFinite { index });
            }
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let ext = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
        let size = ext[0].max(ext[1]).max(ext[2]);
        if !size.is_finite() || size <= 0.0 {
            return Err(HullError::DegeneratePointCloud {
                reason: "all points are coincident or span is not finite",
            });
        }
        let mid = [
            lo[0] + 0.5 * ext[0],
            lo[1] + 0.5 * ext[1],
            lo[2] + 0.5 * ext[2],
        ];
        if !(mid[0].is_finite() && mid[1].is_finite() && mid[2].is_finite()) {
            return Err(HullError::DegeneratePointCloud {
                reason: "point cloud midpoint is not finite",
            });
        }
        let mut normalized = Vec::with_capacity(points.len());
        for (index, &p) in points.iter().enumerate() {
            let q = [
                (p[0] - mid[0]) / size,
                (p[1] - mid[1]) / size,
                (p[2] - mid[2]) / size,
            ];
            if !(q[0].is_finite() && q[1].is_finite() && q[2].is_finite()) {
                return Err(HullError::NonFinite { index });
            }
            normalized.push(q);
        }
        let hull = Self::from_points_capped(&normalized, max_vertices, angle_tol_rad)?;
        Ok((hull, mid, size))
    }

    /// Convenience constructor for an axis-aligned box hull with given positive
    /// `half_extents`.
    ///
    /// # Errors
    /// Refuses non-finite or non-positive half extents.
    pub fn box_hull(half_extents: [f64; 3]) -> Result<Self, HullError> {
        if !half_extents.iter().all(|h| h.is_finite() && *h > 0.0) {
            return Err(HullError::DegeneratePointCloud {
                reason: "box half_extents must be finite and positive",
            });
        }
        let [hx, hy, hz] = half_extents;
        let pts = [
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [-hx, hy, -hz],
            [hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [-hx, hy, hz],
            [hx, hy, hz],
        ];
        Self::from_points(&pts)
    }

    /// Convenience constructor for a 6-vertex triangular heightfield prism with
    /// top triangle vertices `top_triangle` and flat bottom at `z = base_z`.
    ///
    /// # Errors
    /// Refuses non-finite inputs, degenerate top triangle, or `base_z` not
    /// strictly below the lowest top vertex.
    pub fn heightfield_prism(top_triangle: [[f64; 3]; 3], base_z: f64) -> Result<Self, HullError> {
        if !base_z.is_finite() {
            return Err(HullError::NonFinite { index: 3 });
        }
        for (i, p) in top_triangle.iter().enumerate() {
            if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
                return Err(HullError::NonFinite { index: i });
            }
            if base_z >= p[2] {
                return Err(HullError::DegeneratePointCloud {
                    reason: "heightfield prism base_z must lie strictly below top triangle",
                });
            }
        }
        let pts = [
            top_triangle[0],
            top_triangle[1],
            top_triangle[2],
            [top_triangle[0][0], top_triangle[0][1], base_z],
            [top_triangle[1][0], top_triangle[1][1], base_z],
            [top_triangle[2][0], top_triangle[2][1], base_z],
        ];
        Self::from_points(&pts)
    }

    /// Compacted extreme vertices of the convex hull in local coordinates.
    #[must_use]
    pub fn vertices(&self) -> &[[f64; 3]] {
        &self.vertices
    }

    /// Outward-oriented hull triangles (local vertex indices).
    #[must_use]
    pub fn triangles(&self) -> &[[u32; 3]] {
        &self.triangles
    }

    /// Arithmetic centroid of the extreme vertices (guaranteed interior).
    #[must_use]
    pub const fn center(&self) -> [f64; 3] {
        self.center
    }

    /// Radius of the origin-centered sphere enclosing all hull vertices.
    #[must_use]
    pub const fn bounding_radius(&self) -> f64 {
        self.bounding_radius
    }

    /// 4-wide SoA edge blocks (`Some` when `vertices().len() >= 10`).
    #[must_use]
    pub fn edge_blocks(&self) -> Option<&HullEdgeBlocks4> {
        self.edge_blocks.as_ref()
    }

    /// Merged coplanar convex polygon faces.
    #[must_use]
    pub fn polygons(&self) -> &[HullPolygon] {
        &self.polygons
    }

    /// CCW local vertex indices of merged polygon `poly_idx`.
    #[must_use]
    pub fn polygon_vertex_indices(&self, poly_idx: usize) -> &[u32] {
        let poly = self.polygons[poly_idx];
        let s = poly.vert_start as usize;
        &self.poly_verts[s..s + poly.vert_len as usize]
    }

    /// Sorted merged polygon indices incident to hull vertex `vert_idx` (`polymap`).
    #[must_use]
    pub fn vertex_polygons(&self, vert_idx: usize) -> &[u32] {
        let [s, e] = self.polymap_adr[vert_idx];
        &self.polymap[s as usize..e as usize]
    }

    /// Sorted 1-skeleton neighbor vertex indices incident to hull vertex `vert_idx`.
    #[must_use]
    pub fn vertex_neighbors(&self, vert_idx: usize) -> &[u32] {
        let [s, e] = self.neighbor_adr[vert_idx];
        &self.neighbors[s as usize..e as usize]
    }

    /// Largest vertex count of any merged polygon face.
    #[must_use]
    pub const fn max_polygon_vertices(&self) -> usize {
        self.max_poly_verts
    }

    /// Largest number of merged polygons incident to any single vertex.
    #[must_use]
    pub const fn max_vertex_polygon_degree(&self) -> usize {
        self.max_vert_poly_deg
    }

    /// Snap a support vertex interior to a merged coplanar polygon face onto the
    /// polygon's outline vertex furthest along `local_dir` (MuJoCo `meshOutlineSupport`,
    /// commit `dc73e1b`). Exact when the merged polygon is treated as flat and
    /// prevents MultiCCD face-contact degeneration on tessellated CAD surfaces.
    #[inline]
    fn snap_interior_to_outline(&self, local_dir: [f64; 3], vert_idx: usize) -> usize {
        if self.polygons.is_empty() {
            return vert_idx;
        }
        let incident = self.vertex_polygons(vert_idx);
        if incident.len() != 1 {
            return vert_idx;
        }
        let outline = self.polygon_vertex_indices(incident[0] as usize);
        let mut best = vert_idx;
        let mut max_dot = f64::NEG_INFINITY;
        for &ov in outline {
            let ov_usize = ov as usize;
            if ov_usize == vert_idx {
                return vert_idx;
            }
            let vdot = dot(local_dir, self.vertices[ov_usize]);
            if vdot > max_dot {
                max_dot = vdot;
                best = ov_usize;
            }
        }
        best
    }

    /// Deterministic `O(V)` exhaustive local support query returning
    /// `(vertex_index, local_point)` maximizing `dot(local_dir, v)`.
    #[must_use]
    pub fn brute_force_support(&self, local_dir: [f64; 3]) -> (u32, [f64; 3]) {
        let mut best_idx = 0usize;
        let mut best_dot = dot(local_dir, self.vertices[0]);
        for (i, &v) in self.vertices.iter().enumerate().skip(1) {
            let d = dot(local_dir, v);
            if d > best_dot {
                best_dot = d;
                best_idx = i;
            }
        }
        let best_idx = self.snap_interior_to_outline(local_dir, best_idx);
        (best_idx as u32, self.vertices[best_idx])
    }

    /// MuJoCo 4.1.1-style local support query using [`HullEdgeBlocks4`] 4-wide
    /// SoA hill-climbing when `vertices().len() >= 10`, or exhaustive scan on
    /// smaller polytopes.
    ///
    /// Selects the better seed between `warm_start` (when valid) and the
    /// quantized 3×3×3 cube extremum, then climbs strictly increasing neighbor
    /// dot products until a local (hence global, by convexity) maximum is reached.
    #[must_use]
    pub fn hillclimb_support(
        &self,
        local_dir: [f64; 3],
        warm_start: Option<u32>,
    ) -> (u32, [f64; 3]) {
        self.hillclimb_support_with_ops(local_dir, warm_start, fs_simd::wide4::wide4_ops())
    }

    /// Deterministic 4-wide SoA hill-climbing support query dispatched through
    /// an explicit [`fs_simd::wide4::Wide4Ops`] table (FMA strictly OFF).
    ///
    /// Evaluates each 4-neighbor block via `(ops.dot4_soa3_f64)` and filters
    /// strictly improving lanes via `(ops.bitmask_gt_f64)` + `trailing_zeros`.
    /// Passing [`fs_simd::wide4::scalar_wide4_ops`] produces bit-identical
    /// results to the active ISA table on every CPU architecture.
    #[must_use]
    pub fn hillclimb_support_with_ops(
        &self,
        local_dir: [f64; 3],
        warm_start: Option<u32>,
        ops: &fs_simd::wide4::Wide4Ops,
    ) -> (u32, [f64; 3]) {
        let Some(blocks) = &self.edge_blocks else {
            return self.brute_force_support(local_dir);
        };
        let grid_slot = HullEdgeBlocks4::quantize_direction(local_dir);
        let grid_idx = blocks.extrema[grid_slot] as usize;
        let mut imax = match warm_start {
            Some(w) if (w as usize) < self.vertices.len() => w as usize,
            _ => grid_idx,
        };
        let mut max_dot = dot(local_dir, self.vertices[imax]);
        if grid_idx != imax {
            let seed_dot = dot(local_dir, self.vertices[grid_idx]);
            if seed_dot > max_dot {
                max_dot = seed_dot;
                imax = grid_idx;
            }
        }

        let dot4 = ops.dot4_soa3_f64;
        let cmp_gt = ops.bitmask_gt_f64;
        loop {
            let prev = imax;
            let [b0, b1] = blocks.hull_blk[imax];
            for b in b0 as usize..b1 as usize {
                let ev = &blocks.edge_vert[b];
                let xs = [ev[0], ev[1], ev[2], ev[3]];
                let ys = [ev[4], ev[5], ev[6], ev[7]];
                let zs = [ev[8], ev[9], ev[10], ev[11]];
                // 4-wide FMA-off SoA dot product; tail lanes hold the owner
                // vertex whose dot <= max_dot and never pass strict `>`.
                let dots = dot4(local_dir, &xs, &ys, &zs);
                let mut mask = cmp_gt(dots, [max_dot; 4]);
                if mask != 0 {
                    let ids = blocks.edge_id[b];
                    while mask != 0 {
                        let k = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        if dots[k] > max_dot {
                            max_dot = dots[k];
                            imax = ids[k] as usize;
                        }
                    }
                }
            }
            if imax == prev {
                break;
            }
        }
        let imax = self.snap_interior_to_outline(local_dir, imax);
        (imax as u32, self.vertices[imax])
    }

    /// Local support alias delegating to [`Self::hillclimb_support`].
    #[must_use]
    pub fn support_local(&self, local_dir: [f64; 3], warm_start: Option<u32>) -> (u32, [f64; 3]) {
        self.hillclimb_support(local_dir, warm_start)
    }
}

fn build_edge_blocks4(
    vertices: &[[f64; 3]],
    neighbor_adr: &[[u32; 2]],
    neighbors: &[u32],
) -> HullEdgeBlocks4 {
    let mut extrema = [0u32; EXTREMA_DIRECTIONS];
    let mut max_vals = [f64::NEG_INFINITY; EXTREMA_DIRECTIONS];
    for (local_id, &[x, y, z]) in vertices.iter().enumerate() {
        let mut k = 0usize;
        for cx in [-1.0_f64, 0.0, 1.0] {
            for cy in [-1.0_f64, 0.0, 1.0] {
                for cz in [-1.0_f64, 0.0, 1.0] {
                    let d = x * cx + y * cy + z * cz;
                    if d > max_vals[k] {
                        max_vals[k] = d;
                        extrema[k] = local_id as u32;
                    }
                    k += 1;
                }
            }
        }
    }

    let num_verts = vertices.len();
    let mut hull_blk = Vec::with_capacity(num_verts);
    let mut edge_vert = Vec::new();
    let mut edge_id = Vec::new();

    for (local_id, &[ux, uy, uz]) in vertices.iter().enumerate() {
        let [s, e] = neighbor_adr[local_id];
        let nbs = &neighbors[s as usize..e as usize];
        let b0 = edge_vert.len() as u32;
        let mut off = 0usize;
        while off < nbs.len() {
            let mut ev = [0.0_f64; 12];
            let mut ei = [local_id as u32; 4];
            for k in 0..4 {
                if off + k < nbs.len() {
                    let nb = nbs[off + k];
                    let nv = vertices[nb as usize];
                    ev[k] = nv[0];
                    ev[4 + k] = nv[1];
                    ev[8 + k] = nv[2];
                    ei[k] = nb;
                } else {
                    // Pad tail lane with owner vertex (dot <= current max).
                    ev[k] = ux;
                    ev[4 + k] = uy;
                    ev[8 + k] = uz;
                    ei[k] = local_id as u32;
                }
            }
            edge_vert.push(ev);
            edge_id.push(ei);
            off += 4;
        }
        hull_blk.push([b0, edge_vert.len() as u32]);
    }

    HullEdgeBlocks4 {
        extrema,
        hull_blk,
        edge_vert,
        edge_id,
    }
}

#[allow(clippy::type_complexity)]
fn merge_coplanar_polygons(
    vertices: &[[f64; 3]],
    triangles: &[[u32; 3]],
    angle_tol_rad: f64,
    span: f64,
) -> (
    Vec<HullPolygon>,
    Vec<u32>,
    Vec<[u32; 2]>,
    Vec<u32>,
    usize,
    usize,
) {
    let ntris = triangles.len();
    let mut tri_normals = Vec::with_capacity(ntris);
    let mut tri_areas = Vec::with_capacity(ntris);
    let mut edge_owner: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    for (ti, &[a, b, c]) in triangles.iter().enumerate() {
        let pa = vertices[a as usize];
        let pb = vertices[b as usize];
        let pc = vertices[c as usize];
        let nn = cross(sub(pb, pa), sub(pc, pa));
        let len = dot(nn, nn).sqrt();
        let unit_n = if len > 0.0 {
            scale(nn, 1.0 / len)
        } else {
            [0.0, 0.0, 1.0]
        };
        tri_normals.push(unit_n);
        tri_areas.push(0.5 * len);
        edge_owner.insert((a, b), ti);
        edge_owner.insert((b, c), ti);
        edge_owner.insert((c, a), ti);
    }

    let cos_tol = angle_tol_rad.cos();
    let mut visited = vec![false; ntris];
    let mut polygons = Vec::new();
    let mut poly_verts = Vec::new();
    let mut vert_polys: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); vertices.len()];
    let mut max_poly_verts = 0usize;
    let mut queue = VecDeque::new();

    for seed in 0..ntris {
        if visited[seed] {
            continue;
        }
        visited[seed] = true;
        queue.clear();
        queue.push_back(seed);
        let mut cluster = Vec::new();
        let seed_n = tri_normals[seed];
        while let Some(cur) = queue.pop_front() {
            cluster.push(cur);
            let cur_n = tri_normals[cur];
            let [a, b, c] = triangles[cur];
            for (u, v) in [(a, b), (b, c), (c, a)] {
                if let Some(&nb) = edge_owner.get(&(v, u))
                    && !visited[nb]
                    && dot(seed_n, tri_normals[nb]) >= cos_tol
                    && dot(cur_n, tri_normals[nb]) >= cos_tol
                {
                    visited[nb] = true;
                    queue.push_back(nb);
                }
            }
        }

        // Area-weighted outward normal.
        let mut n_sum = [0.0; 3];
        let mut cluster_verts: BTreeSet<u32> = BTreeSet::new();
        for &ti in &cluster {
            let a = tri_areas[ti];
            let tn = tri_normals[ti];
            n_sum = add(n_sum, scale(tn, a));
            for &v in &triangles[ti] {
                cluster_verts.insert(v);
            }
        }
        let n_len = dot(n_sum, n_sum).sqrt();
        let normal = if n_len > 0.0 {
            scale(n_sum, 1.0 / n_len)
        } else {
            seed_n
        };

        // Order boundary vertices strictly convex CCW in the plane of `normal`.
        let ordered = order_convex_polygon_ccw(vertices, &cluster_verts, normal, span);
        if ordered.len() < 3 {
            continue;
        }
        let mut offset = f64::NEG_INFINITY;
        for &vid in &ordered {
            offset = offset.max(dot(normal, vertices[vid as usize]));
        }
        let poly_id = polygons.len() as u32;
        let vert_start = poly_verts.len() as u32;
        poly_verts.extend(ordered.iter().copied());
        let vert_len = ordered.len() as u32;
        max_poly_verts = max_poly_verts.max(ordered.len());
        polygons.push(HullPolygon {
            normal,
            offset,
            vert_start,
            vert_len,
        });
        for &vid in &cluster_verts {
            vert_polys[vid as usize].insert(poly_id);
        }
    }

    let mut polymap_adr = Vec::with_capacity(vertices.len());
    let mut polymap = Vec::new();
    let mut max_vert_poly_deg = 0usize;
    for set in &vert_polys {
        let s = polymap.len() as u32;
        polymap.extend(set.iter().copied());
        max_vert_poly_deg = max_vert_poly_deg.max(set.len());
        polymap_adr.push([s, polymap.len() as u32]);
    }

    (
        polygons,
        poly_verts,
        polymap_adr,
        polymap,
        max_poly_verts,
        max_vert_poly_deg,
    )
}

fn plane_basis(normal: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let hint = if normal[0].abs() < 0.8 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let u_raw = cross(hint, normal);
    let u_len = dot(u_raw, u_raw).sqrt();
    let u = if u_len > 0.0 {
        scale(u_raw, 1.0 / u_len)
    } else {
        [1.0, 0.0, 0.0]
    };
    let v = cross(normal, u);
    (u, v)
}

fn order_convex_polygon_ccw(
    vertices: &[[f64; 3]],
    ids: &BTreeSet<u32>,
    normal: [f64; 3],
    span: f64,
) -> Vec<u32> {
    let (u_axis, v_axis) = plane_basis(normal);
    let mut pts2d: Vec<(f64, f64, u32)> = ids
        .iter()
        .map(|&id| {
            let p = vertices[id as usize];
            (dot(p, u_axis), dot(p, v_axis), id)
        })
        .collect();
    pts2d.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.1.total_cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    if pts2d.len() <= 3 {
        let mut out: Vec<u32> = pts2d.iter().map(|t| t.2).collect();
        if out.len() == 3 {
            let cross2 = (pts2d[1].0 - pts2d[0].0) * (pts2d[2].1 - pts2d[0].1)
                - (pts2d[1].1 - pts2d[0].1) * (pts2d[2].0 - pts2d[0].0);
            if cross2 < 0.0 {
                out.swap(1, 2);
            }
        }
        return out;
    }

    let cross2d = |o: (f64, f64, u32), a: (f64, f64, u32), b: (f64, f64, u32)| -> f64 {
        (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
    };
    let area_tol = 1.0e-12 * span * span;

    let mut lower: Vec<(f64, f64, u32)> = Vec::with_capacity(pts2d.len());
    for &p in &pts2d {
        while lower.len() >= 2
            && cross2d(lower[lower.len() - 2], lower[lower.len() - 1], p) <= area_tol
        {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<(f64, f64, u32)> = Vec::with_capacity(pts2d.len());
    for &p in pts2d.iter().rev() {
        while upper.len() >= 2
            && cross2d(upper[upper.len() - 2], upper[upper.len() - 1], p) <= area_tol
        {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower.into_iter().map(|t| t.2).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_sphere_cloud(n: usize) -> Vec<[f64; 3]> {
        let golden = core::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
        (0..n)
            .map(|i| {
                let y = 1.0 - (2.0 * (i as f64) + 1.0) / (n as f64);
                let r = (1.0 - y * y).max(0.0).sqrt();
                let theta = golden * (i as f64);
                [r * theta.cos(), y, r * theta.sin()]
            })
            .collect()
    }

    #[test]
    fn quantize_direction_is_scale_invariant_across_overflow_and_underflow() {
        assert_eq!(HullEdgeBlocks4::quantize_direction([1.0, 0.0, 0.0]), 22);
        assert_eq!(HullEdgeBlocks4::quantize_direction([1.0e200, 0.0, 0.0]), 22);
        assert_eq!(
            HullEdgeBlocks4::quantize_direction([1.0e-200, 1.0e-201, 0.0]),
            22
        );
        assert_eq!(
            HullEdgeBlocks4::quantize_direction([f64::from_bits(1), 0.0, 0.0]),
            22
        );
        assert_eq!(
            HullEdgeBlocks4::quantize_direction([1.0e200, 1.0e200, -1.0e200]),
            HullEdgeBlocks4::quantize_direction([1.0, 1.0, -1.0])
        );
        assert_eq!(
            HullEdgeBlocks4::quantize_direction([1.0e-160, 0.45e-160, 0.0]),
            HullEdgeBlocks4::quantize_direction([1.0, 0.45, 0.0])
        );
        // Zero and non-finite directions map safely to the center slot (13).
        assert_eq!(HullEdgeBlocks4::quantize_direction([0.0, 0.0, 0.0]), 13);
        assert_eq!(
            HullEdgeBlocks4::quantize_direction([f64::NAN, 0.0, 0.0]),
            13
        );
        assert_eq!(
            HullEdgeBlocks4::quantize_direction([f64::INFINITY, 0.0, 0.0]),
            13
        );
    }

    #[test]
    fn from_points_capped_enforces_vertex_budget_and_refuses_below_four() {
        let cloud = unit_sphere_cloud(48);
        assert_eq!(
            ConvexHull::from_points_capped(&cloud, Some(0), DEFAULT_COPLANAR_ANGLE_TOL_RAD),
            Err(HullError::TooFewPoints { got: 0 })
        );
        assert_eq!(
            ConvexHull::from_points_capped(&cloud, Some(3), DEFAULT_COPLANAR_ANGLE_TOL_RAD),
            Err(HullError::TooFewPoints { got: 3 })
        );

        let uncapped = ConvexHull::from_points(&cloud).expect("uncapped hull");
        let via_none = ConvexHull::from_points_capped(&cloud, None, DEFAULT_COPLANAR_ANGLE_TOL_RAD)
            .expect("none cap matches uncapped");
        assert_eq!(uncapped, via_none);
        assert_eq!(uncapped.vertices().len(), 48);

        let tet = ConvexHull::from_points_capped(&cloud, Some(4), DEFAULT_COPLANAR_ANGLE_TOL_RAD)
            .expect("tetrahedron cap");
        assert_eq!(tet.vertices().len(), 4);
        assert!(tet.edge_blocks().is_none());

        let eight = ConvexHull::from_points_capped(&cloud, Some(8), DEFAULT_COPLANAR_ANGLE_TOL_RAD)
            .expect("8-vertex cap");
        assert!(eight.vertices().len() <= 8 && eight.vertices().len() >= 4);
        assert!(eight.edge_blocks().is_none());

        let twelve =
            ConvexHull::from_points_capped(&cloud, Some(12), DEFAULT_COPLANAR_ANGLE_TOL_RAD)
                .expect("12-vertex cap");
        assert!(twelve.vertices().len() <= 12 && twelve.vertices().len() >= 10);
        assert!(twelve.edge_blocks().is_some());
        let (b_idx, _) = twelve.brute_force_support([0.3, -0.7, 0.6]);
        let (h_idx, _) = twelve.hillclimb_support([0.3, -0.7, 0.6], None);
        assert_eq!(b_idx, h_idx);
    }

    #[test]
    fn support_snaps_interior_merged_polygon_vertex_to_outline() {
        // Unit cube corners plus a slightly raised (+1e-4 m along +z) center vertex on
        // the top face: dihedral angle ~2e-4 rad << DEFAULT_COPLANAR_ANGLE_TOL_RAD (0.01 rad),
        // so the 4 top triangles merge into one flat quad polygon whose outline is the
        // 4 top corners, with the raised center vertex strictly interior to that polygon.
        let mut pts = vec![
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
            [0.0, 0.0, 1.0001], // raised center on +z face
            [0.0, 0.0, -1.0001], // raised center on -z face (keeps V >= 10 -> hillclimb active!)
        ];
        // Add tiny raised centers on ±x so hillclimb edge blocks are guaranteed active.
        pts.push([1.0001, 0.0, 0.0]);
        pts.push([-1.0001, 0.0, 0.0]);

        let hull = ConvexHull::from_points(&pts).expect("subdivided cube hull");
        assert!(hull.edge_blocks().is_some(), "hillclimb path active");
        let center_top = hull
            .vertices()
            .iter()
            .position(|v| (v[0]).abs() < 1e-9 && (v[1]).abs() < 1e-9 && v[2] > 1.0)
            .expect("raised top center vertex kept on hull");
        let incident = hull.vertex_polygons(center_top);
        assert_eq!(incident.len(), 1, "center belongs strictly to one merged polygon");
        let outline = hull.polygon_vertex_indices(incident[0] as usize);
        assert!(
            !outline.contains(&(center_top as u32)),
            "center vertex must be interior to merged polygon outline"
        );

        // Query strictly upward with tiny +x,+y tilt: raw max is `center_top`,
        // but snapped support MUST return the (+1, +1, +1) outline corner!
        let dir = [1e-6, 1e-6, 1.0];
        let (b_idx, b_pt) = hull.brute_force_support(dir);
        let (h_idx, h_pt) = hull.hillclimb_support(dir, Some(center_top as u32));
        assert_eq!(b_idx, h_idx);
        assert!(outline.contains(&b_idx), "snapped vertex must lie on polygon outline");
        assert!((b_pt[0] - 1.0).abs() < 1e-12 && (b_pt[1] - 1.0).abs() < 1e-12);
        assert_eq!(b_pt, h_pt);
    }

    #[test]
    fn from_points_scale_normalized_handles_micro_macro_offset_and_extreme_scales() {
        let base_cube = [
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5],
            [-0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
        ];

        for (scale_m, offset) in [
            (1.0e-5, [0.0, 0.0, 0.0]),
            (1.0e3, [0.0, 0.0, 0.0]),
            (1.0e-5, [1.0e8, -1.0e8, 1.0e8]),
            (1.0e-3, [1.0e8, 1.0e8, 1.0e8]),
            (1.0e-110, [0.0, 0.0, 0.0]),
            (1.0e110, [0.0, 0.0, 0.0]),
        ] {
            let pts: Vec<[f64; 3]> = base_cube
                .iter()
                .map(|p| {
                    [
                        offset[0] + p[0] * scale_m,
                        offset[1] + p[1] * scale_m,
                        offset[2] + p[2] * scale_m,
                    ]
                })
                .collect();
            let (hull, mid, size) = ConvexHull::from_points_scale_normalized(&pts)
                .expect("scale-normalized hull must succeed");
            assert_eq!(hull.vertices().len(), 8);
            assert_eq!(hull.polygons().len(), 6);
            for &v in hull.vertices() {
                assert!(v[0].abs() <= 0.5 + 1e-9);
                assert!(v[1].abs() <= 0.5 + 1e-9);
                assert!(v[2].abs() <= 0.5 + 1e-9);
            }
            assert!((size - scale_m).abs() <= 1e-2 * scale_m);
            for k in 0..3 {
                assert!((mid[k] - offset[k]).abs() <= 1e-3 * scale_m + 1e-12 * offset[k].abs());
            }
        }

        // Degenerate clouds refuse cleanly with DegeneratePointCloud.
        let coplanar = [
            [1.0e8, 1.0e8, 0.0],
            [1.0e8 + 1.0, 1.0e8, 0.0],
            [1.0e8 + 1.0, 1.0e8 + 1.0, 0.0],
            [1.0e8, 1.0e8 + 1.0, 0.0],
        ];
        assert!(matches!(
            ConvexHull::from_points_scale_normalized(&coplanar),
            Err(HullError::DegeneratePointCloud { .. })
        ));
        let collinear = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
        ];
        assert!(matches!(
            ConvexHull::from_points_scale_normalized(&collinear),
            Err(HullError::DegeneratePointCloud { .. })
        ));
    }
}
