//! Homotopy-guarded certified signed distance classification and uniform
//! 1-Lipschitz field-chart publication for closed rational NURBS shells
//! (`fs-rep-nurbs`; beads `frankensim-alien-w2-root-wbmsu.4`,
//! `frankensim-sj31i.57.2`, and `frankensim-sj31i.57.3`).
//!
//! Keeps four authority states strictly non-confusable:
//! 1. [`NurbsFieldAuthority::UnsignedEnclosure`] — certified outward-rounded
//!    unsigned distance `[d_lo, d_hi]` only (no sign, no Lipschitz chart claim).
//! 2. [`NurbsFieldAuthority::LocalOrientationEstimate`] — heuristic local
//!    orientation sign estimate (`Estimate` only, explicitly no Lipschitz bound).
//! 3. [`NurbsFieldAuthority::GloballyCertifiedSign`] — pointwise certified
//!    signed distance requiring BOTH an admitted [`ClosedShellTopologyReceipt`]
//!    (closed 2-manifold edges, single-cycle vertex links, strictly positive
//!    per-component outward volume with valid nesting, and non-adjacent
//!    self-intersection freedom) AND the topological homotopy guard
//!    `d_lo > cage_hausdorff_ub` paired with coverage-complete dipole solid-angle
//!    winding (`fs_rep_mesh::CertifiedWindingTree`).
//! 4. [`NurbsFieldAuthority::UniformFieldChartAuthority`] — exhaustive spatial
//!    domain partition with per-cell outward-rounded 1-Lipschitz uniform
//!    distance enclosures `[lo - r_cell, hi + r_cell]` verified across 100% of
//!    cells, ready for independent checking via [`crate::certified_checker`].

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::certified_distance::{
    CertifiedDistanceBudget, CertifiedDistanceRefusal, certified_distance_nurbs_surface,
};
use crate::surface::NurbsSurface;
use fs_evidence::ProvenanceHash;
use fs_exec::Cx;
use fs_geom::{Aabb, Point3};
use fs_ivl::Interval;
use fs_rep_mesh::{
    CertifiedWindingBudget, CertifiedWindingStats, CertifiedWindingTree, IndeterminateReason,
    SignVerdict, Soup,
};

/// Strictly non-confusable authority grades for NURBS distance, sign, and
/// field-chart queries (bead `frankensim-sj31i.57.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum NurbsFieldAuthority {
    /// Certified outward-rounded unsigned distance enclosure only.
    UnsignedEnclosure,
    /// Local orientation heuristic sign estimate (Estimate only; no Lipschitz).
    LocalOrientationEstimate,
    /// Pointwise globally certified sign backed by an admitted closed-shell
    /// topology receipt, homotopy guard, and coverage-complete dipole winding.
    GloballyCertifiedSign,
    /// Exhaustive spatial-domain uniform field chart backed by closed-shell
    /// topology, exhaustive cell coverage, and verified 1-Lipschitz bounds.
    UniformFieldChartAuthority,
}

impl NurbsFieldAuthority {
    /// Stable lowercase identifier for receipts and structured logs.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UnsignedEnclosure => "unsigned-enclosure",
            Self::LocalOrientationEstimate => "local-orientation-estimate",
            Self::GloballyCertifiedSign => "globally-certified-sign",
            Self::UniformFieldChartAuthority => "uniform-field-chart-authority",
        }
    }
}

/// Three-valued point/cell classification keeping boundary ambiguity explicit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThreeValuedSign {
    /// Strictly interior (`signed_hi < 0`).
    Inside,
    /// Strictly exterior (`signed_lo > 0`).
    Outside,
    /// On boundary, straddling zero, inside homotopy tube, or topology unadmitted.
    BoundaryOrUnknown,
}

impl ThreeValuedSign {
    /// Stable lowercase identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Inside => "inside",
            Self::Outside => "outside",
            Self::BoundaryOrUnknown => "boundary-or-unknown",
        }
    }
}

/// Structured refusal explaining why a cage mesh failed closed-shell topology
/// and orientation admission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShellTopologyRefusal {
    /// Mesh has zero vertices or zero triangles.
    EmptyMesh,
    /// A vertex coordinate was NaN or infinite.
    NonFiniteVertex {
        /// Offending vertex index.
        vertex: usize,
    },
    /// Triangle referenced an out-of-range vertex index.
    InvalidTriangleIndex {
        /// Offending triangle index.
        triangle: usize,
    },
    /// Triangle has repeated vertex indices or zero area enclosure.
    DegenerateTriangle {
        /// Offending triangle index.
        triangle: usize,
    },
    /// Mesh is open (at least one edge has only one incident triangle).
    OpenBoundary {
        /// Number of open boundary edges discovered.
        boundary_edges: usize,
    },
    /// Mesh has non-manifold edges (more than two incident triangles).
    NonManifoldEdge {
        /// Number of non-manifold edges discovered.
        nonmanifold_edges: usize,
    },
    /// Two faces sharing an edge traverse it in the same direction.
    OrientationConflict {
        /// Number of orientation-conflicting edges discovered.
        conflicting_edges: usize,
    },
    /// Incident triangles at a vertex do not form a single closed fan cycle
    /// (pinch / bowtie non-manifold vertex).
    NonManifoldVertexPinch {
        /// Offending vertex index.
        vertex: u32,
        /// Number of disconnected fan cycles around `vertex`.
        link_cycles: usize,
    },
    /// A connected component has non-positive, zero-straddling, or invalidly
    /// un-nested negative signed volume (catches inverted shells and opposing
    /// multi-component shells whose aggregate volume looks positive).
    InvertedOrIndeterminateComponentVolume {
        /// Zero-based connected component index.
        component: usize,
    },
    /// Two non-adjacent triangles intersect in 3-D space.
    SelfIntersection {
        /// First intersecting triangle index.
        tri_a: usize,
        /// Second intersecting triangle index.
        tri_b: usize,
    },
    /// Cooperative cancellation triggered via `Cx` during topology admission.
    Cancelled,
}

/// Admitted closed-shell topology and orientation receipt required before any
/// global sign or uniform field-chart authority may be minted.
#[derive(Debug, Clone, PartialEq)]
pub struct ClosedShellTopologyReceipt {
    /// Content-addressed identity of the admitted cage mesh.
    pub shell_identity: ProvenanceHash,
    /// Number of vertices in the admitted shell.
    pub vertex_count: usize,
    /// Number of triangles in the admitted shell.
    pub triangle_count: usize,
    /// Number of connected closed manifold shell components.
    pub component_count: usize,
    /// Outward-rounded signed-volume interval `(vol_lo, vol_hi)` per component.
    pub component_volumes: Vec<(f64, f64)>,
    /// Euler characteristic `V - E + F`.
    pub euler_characteristic: i64,
    /// Confirmed every vertex link is a single closed manifold cycle.
    pub vertex_links_manifold: bool,
    /// Confirmed zero non-adjacent triangle-triangle self-intersections.
    pub self_intersection_free: bool,
    /// Deterministic receipt hash covering all fields above.
    pub receipt_hash: ProvenanceHash,
}

/// Compute a canonical content identity hash for a triangle soup.
#[must_use]
pub fn hash_soup_identity(cage: &Soup) -> ProvenanceHash {
    let mut bytes = Vec::with_capacity(
        16 + cage.positions.len() * 24 + cage.triangles.len() * 12,
    );
    bytes.extend_from_slice(b"fs-rep-nurbs:cage-soup:v1:");
    bytes.extend_from_slice(&(cage.positions.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&(cage.triangles.len() as u64).to_le_bytes());
    for p in &cage.positions {
        bytes.extend_from_slice(&p.x.to_bits().to_le_bytes());
        bytes.extend_from_slice(&p.y.to_bits().to_le_bytes());
        bytes.extend_from_slice(&p.z.to_bits().to_le_bytes());
    }
    for tri in &cage.triangles {
        bytes.extend_from_slice(&tri[0].to_le_bytes());
        bytes.extend_from_slice(&tri[1].to_le_bytes());
        bytes.extend_from_slice(&tri[2].to_le_bytes());
    }
    ProvenanceHash::of_bytes(&bytes)
}

/// Compute the deterministic hash of a [`ClosedShellTopologyReceipt`] payload.
#[must_use]
pub fn compute_topology_receipt_hash(
    shell_identity: ProvenanceHash,
    vertex_count: usize,
    triangle_count: usize,
    component_count: usize,
    component_volumes: &[(f64, f64)],
    euler_characteristic: i64,
    vertex_links_manifold: bool,
    self_intersection_free: bool,
) -> ProvenanceHash {
    let mut bytes = Vec::with_capacity(96 + component_volumes.len() * 16);
    bytes.extend_from_slice(b"fs-rep-nurbs:closed-shell-topology-receipt:v1:");
    bytes.extend_from_slice(&shell_identity.0.to_le_bytes());
    bytes.extend_from_slice(&(vertex_count as u64).to_le_bytes());
    bytes.extend_from_slice(&(triangle_count as u64).to_le_bytes());
    bytes.extend_from_slice(&(component_count as u64).to_le_bytes());
    bytes.extend_from_slice(&euler_characteristic.to_le_bytes());
    bytes.push(u8::from(vertex_links_manifold));
    bytes.push(u8::from(self_intersection_free));
    for &(lo, hi) in component_volumes {
        bytes.extend_from_slice(&lo.to_bits().to_le_bytes());
        bytes.extend_from_slice(&hi.to_bits().to_le_bytes());
    }
    ProvenanceHash::of_bytes(&bytes)
}

fn vec3_sub(a: Point3, b: Point3) -> [f64; 3] {
    [a.x - b.x, a.y - b.y, a.z - b.z]
}

fn vec3_cross(u: [f64; 3], v: [f64; 3]) -> [f64; 3] {
    [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ]
}

fn vec3_dot(u: [f64; 3], v: [f64; 3]) -> f64 {
    u[0] * v[0] + u[1] * v[1] + u[2] * v[2]
}

fn tri_aabb_outward(a: Point3, b: Point3, c: Point3) -> ([f64; 3], [f64; 3]) {
    let lo = [
        a.x.min(b.x).min(c.x).next_down(),
        a.y.min(b.y).min(c.y).next_down(),
        a.z.min(b.z).min(c.z).next_down(),
    ];
    let hi = [
        a.x.max(b.x).max(c.x).next_up(),
        a.y.max(b.y).max(c.y).next_up(),
        a.z.max(b.z).max(c.z).next_up(),
    ];
    (lo, hi)
}

fn aabbs_overlap(a: ([f64; 3], [f64; 3]), b: ([f64; 3], [f64; 3])) -> bool {
    a.0[0] <= b.1[0]
        && a.1[0] >= b.0[0]
        && a.0[1] <= b.1[1]
        && a.1[1] >= b.0[1]
        && a.0[2] <= b.1[2]
        && a.1[2] >= b.0[2]
}

/// Conservative segment-triangle intersection test (returns true if segment
/// `[p0, p1]` intersects or comes within `eps` of triangle `(t0, t1, t2)`).
fn segment_intersects_triangle(
    p0: Point3,
    p1: Point3,
    t0: Point3,
    t1: Point3,
    t2: Point3,
) -> bool {
    let dir = vec3_sub(p1, p0);
    let e1 = vec3_sub(t1, t0);
    let e2 = vec3_sub(t2, t0);
    let h = vec3_cross(dir, e2);
    let det = vec3_dot(e1, h);
    let eps = 1e-12;
    if det.abs() <= eps {
        // Coplanar / parallel segment check: check if segment endpoints project inside triangle.
        let n = vec3_cross(e1, e2);
        let n2 = vec3_dot(n, n);
        if n2 <= 0.0 {
            return true;
        }
        let d0 = vec3_dot(vec3_sub(p0, t0), n).abs();
        let d1 = vec3_dot(vec3_sub(p1, t0), n).abs();
        if d0 > eps * n2.sqrt() && d1 > eps * n2.sqrt() {
            return false;
        }
        // Coplanar: test point-in-triangle for midpoint & endpoints.
        for alpha in [0.0, 0.5, 1.0] {
            let p = Point3::new(
                p0.x + alpha * dir[0],
                p0.y + alpha * dir[1],
                p0.z + alpha * dir[2],
            );
            let vp = vec3_sub(p, t0);
            let d00 = vec3_dot(e1, e1);
            let d01 = vec3_dot(e1, e2);
            let d11 = vec3_dot(e2, e2);
            let d20 = vec3_dot(vp, e1);
            let d21 = vec3_dot(vp, e2);
            let denom = d00 * d11 - d01 * d01;
            if denom.abs() > 0.0 {
                let v = (d11 * d20 - d01 * d21) / denom;
                let w = (d00 * d21 - d01 * d20) / denom;
                let u = 1.0 - v - w;
                if u >= -eps && v >= -eps && w >= -eps {
                    return true;
                }
            }
        }
        return false;
    }
    let inv_det = 1.0 / det;
    let s = vec3_sub(p0, t0);
    let u = inv_det * vec3_dot(s, h);
    if u < -eps || u > 1.0 + eps {
        return false;
    }
    let q = vec3_cross(s, e1);
    let v = inv_det * vec3_dot(dir, q);
    if v < -eps || u + v > 1.0 + eps {
        return false;
    }
    let t = inv_det * vec3_dot(e2, q);
    t >= -eps && t <= 1.0 + eps
}

fn non_adjacent_triangles_intersect(a: [Point3; 3], b: [Point3; 3]) -> bool {
    let edges_a = [(a[0], a[1]), (a[1], a[2]), (a[2], a[0])];
    for (p0, p1) in edges_a {
        if segment_intersects_triangle(p0, p1, b[0], b[1], b[2]) {
            return true;
        }
    }
    let edges_b = [(b[0], b[1]), (b[1], b[2]), (b[2], b[0])];
    for (p0, p1) in edges_b {
        if segment_intersects_triangle(p0, p1, a[0], a[1], a[2]) {
            return true;
        }
    }
    false
}

/// Rigorously admit a cage mesh's closed 2-manifold topology, vertex-link
/// manifoldness, per-component outward orientation & nesting, and
/// non-adjacent self-intersection freedom.
///
/// Polls cooperative cancellation via `cx` at bounded boundaries and never
/// publishes a partial receipt on cancellation or refusal.
pub fn admit_closed_shell_topology(
    cage: &Soup,
    cx: Option<&Cx<'_>>,
) -> Result<ClosedShellTopologyReceipt, ShellTopologyRefusal> {
    if cage.positions.is_empty() || cage.triangles.is_empty() {
        return Err(ShellTopologyRefusal::EmptyMesh);
    }
    for (idx, p) in cage.positions.iter().enumerate() {
        if !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite() {
            return Err(ShellTopologyRefusal::NonFiniteVertex { vertex: idx });
        }
    }
    if let Some(c) = cx
        && c.checkpoint().is_err()
    {
        return Err(ShellTopologyRefusal::Cancelled);
    }

    let n_verts = cage.positions.len();
    let n_tris = cage.triangles.len();

    // 1. Validate triangle indices, non-degeneracy, and build undirected edge map
    //    + directed vertex-link adjacency map + per-triangle AABBs.
    let mut edge_use: BTreeMap<[u32; 2], Vec<(usize, i8)>> = BTreeMap::new();
    let mut vertex_next: BTreeMap<u32, Vec<(u32, u32)>> = BTreeMap::new();
    let mut tri_aabbs = Vec::with_capacity(n_tris);
    let mut used_vertices = BTreeSet::new();

    for (t_idx, &[ia, ib, ic]) in cage.triangles.iter().enumerate() {
        if t_idx & 63 == 0
            && let Some(c) = cx
            && c.checkpoint().is_err()
        {
            return Err(ShellTopologyRefusal::Cancelled);
        }
        let (a_i, b_i, c_i) = (ia as usize, ib as usize, ic as usize);
        if a_i >= n_verts || b_i >= n_verts || c_i >= n_verts {
            return Err(ShellTopologyRefusal::InvalidTriangleIndex { triangle: t_idx });
        }
        if ia == ib || ib == ic || ic == ia {
            return Err(ShellTopologyRefusal::DegenerateTriangle { triangle: t_idx });
        }
        let (pa, pb, pc) = (cage.positions[a_i], cage.positions[b_i], cage.positions[c_i]);
        let cross = vec3_cross(vec3_sub(pb, pa), vec3_sub(pc, pa));
        let area2_sq = vec3_dot(cross, cross);
        if !area2_sq.is_finite() || area2_sq <= 0.0 {
            return Err(ShellTopologyRefusal::DegenerateTriangle { triangle: t_idx });
        }
        tri_aabbs.push(tri_aabb_outward(pa, pb, pc));
        used_vertices.insert(ia);
        used_vertices.insert(ib);
        used_vertices.insert(ic);

        let corners = [ia, ib, ic];
        for k in 0..3 {
            let u = corners[k];
            let v = corners[(k + 1) % 3];
            let w = corners[(k + 2) % 3];
            let (key, dir) = if u < v { ([u, v], 1i8) } else { ([v, u], -1i8) };
            edge_use.entry(key).or_default().push((t_idx, dir));
            // Around vertex `u`, triangle `(u, v, w)` advances link edge `v -> w`.
            vertex_next.entry(u).or_default().push((v, w));
        }
    }

    // 2. Closed 2-manifold edge and consistent orientation check.
    let mut boundary_edges = 0usize;
    let mut nonmanifold_edges = 0usize;
    let mut conflicting_edges = 0usize;
    let mut tri_neighbors: Vec<Vec<usize>> = vec![Vec::new(); n_tris];

    for uses in edge_use.values() {
        match uses.len() {
            1 => boundary_edges += 1,
            2 => {
                if uses[0].1 + uses[1].1 != 0 {
                    conflicting_edges += 1;
                }
                tri_neighbors[uses[0].0].push(uses[1].0);
                tri_neighbors[uses[1].0].push(uses[0].0);
            }
            _ => nonmanifold_edges += 1,
        }
    }
    if boundary_edges > 0 {
        return Err(ShellTopologyRefusal::OpenBoundary { boundary_edges });
    }
    if nonmanifold_edges > 0 {
        return Err(ShellTopologyRefusal::NonManifoldEdge { nonmanifold_edges });
    }
    if conflicting_edges > 0 {
        return Err(ShellTopologyRefusal::OrientationConflict { conflicting_edges });
    }

    // 3. Vertex-link manifoldness check: incident triangles around every used
    //    vertex must form ONE single closed cycle (no bowtie / pinch vertices).
    for (&v, links) in &vertex_next {
        let mut next_map: BTreeMap<u32, u32> = BTreeMap::new();
        for &(from, to) in links {
            if next_map.insert(from, to).is_some() {
                return Err(ShellTopologyRefusal::NonManifoldVertexPinch {
                    vertex: v,
                    link_cycles: 2,
                });
            }
        }
        let mut visited = BTreeSet::new();
        let mut cycles = 0usize;
        for &start in next_map.keys() {
            if visited.contains(&start) {
                continue;
            }
            cycles += 1;
            let mut cur = start;
            while visited.insert(cur) {
                let Some(&nxt) = next_map.get(&cur) else {
                    return Err(ShellTopologyRefusal::NonManifoldVertexPinch {
                        vertex: v,
                        link_cycles: cycles,
                    });
                };
                cur = nxt;
            }
            if cur != start {
                return Err(ShellTopologyRefusal::NonManifoldVertexPinch {
                    vertex: v,
                    link_cycles: cycles,
                });
            }
        }
        if cycles != 1 {
            return Err(ShellTopologyRefusal::NonManifoldVertexPinch {
                vertex: v,
                link_cycles: cycles,
            });
        }
    }

    // 4. Connected components + per-component outward-rounded interval signed volume.
    let mut comp_of = vec![usize::MAX; n_tris];
    let mut comp_volumes: Vec<(f64, f64)> = Vec::new();
    let mut comp_aabbs: Vec<([f64; 3], [f64; 3])> = Vec::new();

    for start_t in 0..n_tris {
        if comp_of[start_t] != usize::MAX {
            continue;
        }
        let comp_id = comp_volumes.len();
        let mut queue = VecDeque::new();
        comp_of[start_t] = comp_id;
        queue.push_back(start_t);
        let mut comp_tris = Vec::new();
        while let Some(t) = queue.pop_front() {
            comp_tris.push(t);
            for &nb in &tri_neighbors[t] {
                if comp_of[nb] == usize::MAX {
                    comp_of[nb] = comp_id;
                    queue.push_back(nb);
                }
            }
        }

        // Shift by component's first vertex to preserve full floating precision.
        let ref_pt = cage.positions[cage.triangles[comp_tris[0]][0] as usize];
        let mut vol6 = Interval::point(0.0);
        let mut c_lo = [f64::INFINITY; 3];
        let mut c_hi = [f64::NEG_INFINITY; 3];

        for &t in &comp_tris {
            let [ia, ib, ic] = cage.triangles[t];
            let (pa, pb, pc) = (
                cage.positions[ia as usize],
                cage.positions[ib as usize],
                cage.positions[ic as usize],
            );
            for p in [pa, pb, pc] {
                c_lo[0] = c_lo[0].min(p.x);
                c_lo[1] = c_lo[1].min(p.y);
                c_lo[2] = c_lo[2].min(p.z);
                c_hi[0] = c_hi[0].max(p.x);
                c_hi[1] = c_hi[1].max(p.y);
                c_hi[2] = c_hi[2].max(p.z);
            }
            let ax = Interval::point(pa.x) - Interval::point(ref_pt.x);
            let ay = Interval::point(pa.y) - Interval::point(ref_pt.y);
            let az = Interval::point(pa.z) - Interval::point(ref_pt.z);
            let bx = Interval::point(pb.x) - Interval::point(ref_pt.x);
            let by = Interval::point(pb.y) - Interval::point(ref_pt.y);
            let bz = Interval::point(pb.z) - Interval::point(ref_pt.z);
            let cx_i = Interval::point(pc.x) - Interval::point(ref_pt.x);
            let cy_i = Interval::point(pc.y) - Interval::point(ref_pt.y);
            let cz_i = Interval::point(pc.z) - Interval::point(ref_pt.z);

            let det = ax * (by * cz_i - bz * cy_i)
                - ay * (bx * cz_i - bz * cx_i)
                + az * (bx * cy_i - by * cx_i);
            vol6 = vol6 + det;
        }
        let vol = vol6 / Interval::point(6.0);
        if !vol.lo().is_finite() || !vol.hi().is_finite() {
            return Err(ShellTopologyRefusal::InvertedOrIndeterminateComponentVolume {
                component: comp_id,
            });
        }
        comp_volumes.push((vol.lo(), vol.hi()));
        comp_aabbs.push((c_lo, c_hi));
    }

    // Every component must have strictly nonzero interval volume; negative
    // volume (internal cavity) is ONLY admitted when its AABB lies strictly
    // inside an outer positive-volume component (blocks opposing un-nested shells!).
    for (idx, &(v_lo, v_hi)) in comp_volumes.iter().enumerate() {
        if v_lo > 0.0 {
            continue;
        }
        if v_hi < 0.0 {
            let inner = comp_aabbs[idx];
            let nested_inside_outer = comp_volumes.iter().enumerate().any(|(j, &(o_lo, _))| {
                j != idx
                    && o_lo > 0.0
                    && comp_aabbs[j].0[0] < inner.0[0]
                    && comp_aabbs[j].0[1] < inner.0[1]
                    && comp_aabbs[j].0[2] < inner.0[2]
                    && comp_aabbs[j].1[0] > inner.1[0]
                    && comp_aabbs[j].1[1] > inner.1[1]
                    && comp_aabbs[j].1[2] > inner.1[2]
            });
            if nested_inside_outer {
                continue;
            }
        }
        return Err(ShellTopologyRefusal::InvertedOrIndeterminateComponentVolume { component: idx });
    }

    // 5. Non-adjacent triangle-triangle self-intersection check.
    for i in 0..n_tris {
        if i & 31 == 0
            && let Some(c) = cx
            && c.checkpoint().is_err()
        {
            return Err(ShellTopologyRefusal::Cancelled);
        }
        let ti = cage.triangles[i];
        let aabb_i = tri_aabbs[i];
        let pts_i = [
            cage.positions[ti[0] as usize],
            cage.positions[ti[1] as usize],
            cage.positions[ti[2] as usize],
        ];
        for j in (i + 1)..n_tris {
            let tj = cage.triangles[j];
            // Skip pairs sharing at least one vertex.
            if ti[0] == tj[0]
                || ti[0] == tj[1]
                || ti[0] == tj[2]
                || ti[1] == tj[0]
                || ti[1] == tj[1]
                || ti[1] == tj[2]
                || ti[2] == tj[0]
                || ti[2] == tj[1]
                || ti[2] == tj[2]
            {
                continue;
            }
            if !aabbs_overlap(aabb_i, tri_aabbs[j]) {
                continue;
            }
            let pts_j = [
                cage.positions[tj[0] as usize],
                cage.positions[tj[1] as usize],
                cage.positions[tj[2] as usize],
            ];
            if non_adjacent_triangles_intersect(pts_i, pts_j) {
                return Err(ShellTopologyRefusal::SelfIntersection { tri_a: i, tri_b: j });
            }
        }
    }

    let shell_identity = hash_soup_identity(cage);
    let euler_characteristic =
        (used_vertices.len() as i64) - (edge_use.len() as i64) + (n_tris as i64);
    let receipt_hash = compute_topology_receipt_hash(
        shell_identity,
        used_vertices.len(),
        n_tris,
        comp_volumes.len(),
        &comp_volumes,
        euler_characteristic,
        true,
        true,
    );

    Ok(ClosedShellTopologyReceipt {
        shell_identity,
        vertex_count: used_vertices.len(),
        triangle_count: n_tris,
        component_count: comp_volumes.len(),
        component_volumes: comp_volumes,
        euler_characteristic,
        vertex_links_manifold: true,
        self_intersection_free: true,
        receipt_hash,
    })
}

/// Closed rational NURBS shell paired with a watertight cage mesh, its
/// rigorously checked topology receipt (if closed/manifold/oriented/simple),
/// and a rigorously certified upper bound `cage_hausdorff_ub >= d_H(NURBS, cage)`.
#[derive(Debug, Clone)]
pub struct CertifiedNurbsShell<'a> {
    /// Patches forming the NURBS shell.
    pub patches: &'a [NurbsSurface<f64>],
    /// Tessellation cage approximating `patches`.
    pub cage: Soup,
    /// Certified hierarchical dipole tree built over `cage`.
    pub winding_tree: CertifiedWindingTree,
    /// Rigorous upper bound on the Hausdorff distance between `patches` and `cage`.
    pub cage_hausdorff_ub: f64,
    /// Admitted closed-shell topology/orientation receipt, if `cage` passed all
    /// topological admission checks. `None` prevents any global sign promotion!
    pub topology_receipt: Option<ClosedShellTopologyReceipt>,
    /// Recorded refusal when `cage` failed closed-shell topology admission.
    pub topology_refusal: Option<ShellTopologyRefusal>,
}

impl<'a> CertifiedNurbsShell<'a> {
    /// Construct a certified NURBS shell wrapper with automatic closed-shell
    /// topology admission and pre-built dipole tree.
    ///
    /// If `cage` fails closed-shell topology checks (open, non-manifold,
    /// pinch vertex, inverted/un-nested component, or self-intersecting), the
    /// shell is still constructed with `topology_receipt = None` so unsigned
    /// distance queries remain available while global sign queries fail closed
    /// to `IndeterminateSign(TopologyNotAdmitted(..))`.
    pub fn new(
        patches: &'a [NurbsSurface<f64>],
        cage: Soup,
        cage_hausdorff_ub: f64,
        winding_leaf_size: usize,
    ) -> Result<Self, CertifiedDistanceRefusal> {
        if patches.is_empty() {
            return Err(CertifiedDistanceRefusal::InvalidSurface(
                "NURBS shell must contain at least one patch",
            ));
        }
        if !cage_hausdorff_ub.is_finite() || cage_hausdorff_ub < 0.0 {
            return Err(CertifiedDistanceRefusal::InvalidInput(
                "cage_hausdorff_ub must be finite and >= 0",
            ));
        }
        let (topology_receipt, topology_refusal) = match admit_closed_shell_topology(&cage, None) {
            Ok(rec) => (Some(rec), None),
            Err(err) => (None, Some(err)),
        };
        let winding_tree = CertifiedWindingTree::build(&cage, winding_leaf_size);
        Ok(Self {
            patches,
            cage,
            winding_tree,
            cage_hausdorff_ub,
            topology_receipt,
            topology_refusal,
        })
    }

    /// Construct a shell requiring closed-shell topology admission to succeed
    /// immediately (with cooperative `Cx` cancellation polling).
    pub fn new_admitted(
        patches: &'a [NurbsSurface<f64>],
        cage: Soup,
        cage_hausdorff_ub: f64,
        winding_leaf_size: usize,
        cx: Option<&Cx<'_>>,
    ) -> Result<Self, Result<ShellTopologyRefusal, CertifiedDistanceRefusal>> {
        if patches.is_empty() {
            return Err(Err(CertifiedDistanceRefusal::InvalidSurface(
                "NURBS shell must contain at least one patch",
            )));
        }
        if !cage_hausdorff_ub.is_finite() || cage_hausdorff_ub < 0.0 {
            return Err(Err(CertifiedDistanceRefusal::InvalidInput(
                "cage_hausdorff_ub must be finite and >= 0",
            )));
        }
        let receipt = admit_closed_shell_topology(&cage, cx).map_err(Ok)?;
        let winding_tree = CertifiedWindingTree::build(&cage, winding_leaf_size);
        Ok(Self {
            patches,
            cage,
            winding_tree,
            cage_hausdorff_ub,
            topology_receipt: Some(receipt),
            topology_refusal: None,
        })
    }
}

/// Reason a NURBS shell signed-distance query returned `IndeterminateSign`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NurbsSignIndeterminateReason {
    /// Cage mesh failed closed-shell topology/orientation admission, so sign
    /// cannot be promoted above unsigned distance enclosure.
    TopologyNotAdmitted(ShellTopologyRefusal),
    /// Query lies within the `cage_hausdorff_ub` homotopy tube (`d_lo <= cage_hausdorff_ub`),
    /// so cage winding cannot certify exact NURBS sign without tighter tessellation.
    WithinCageTolerance,
    /// Cage dipole winding remained ambiguous around `0.5`.
    WindingAmbiguous(IndeterminateReason),
}

/// Complete homotopy-certified signed distance result for a NURBS shell.
#[derive(Debug, Clone, PartialEq)]
pub enum CertifiedNurbsSdfQuery {
    /// Strictly certified inside (`signed_lo <= signed_dist <= signed_hi < 0`).
    CertifiedInside {
        /// Outward lower bound on signed distance (`-d_hi`).
        signed_lo: f64,
        /// Outward upper bound on signed distance (`-d_lo`).
        signed_hi: f64,
        /// Winding audit counters.
        winding_stats: CertifiedWindingStats,
    },
    /// Strictly certified outside (`0 < signed_lo <= signed_dist <= signed_hi`).
    CertifiedOutside {
        /// Outward lower bound on signed distance (`+d_lo`).
        signed_lo: f64,
        /// Outward upper bound on signed distance (`+d_hi`).
        signed_hi: f64,
        /// Winding audit counters.
        winding_stats: CertifiedWindingStats,
    },
    /// Unsigned distance bracket is valid, but sign could not be certified.
    IndeterminateSign {
        /// Valid unsigned distance lower bound across all shell patches.
        unsigned_lo: f64,
        /// Valid unsigned distance upper bound across all shell patches.
        unsigned_hi: f64,
        /// Honest reason sign could not be certified.
        reason: NurbsSignIndeterminateReason,
    },
}

impl CertifiedNurbsSdfQuery {
    /// Authority grade earned by this pointwise query.
    #[must_use]
    pub const fn authority(&self) -> NurbsFieldAuthority {
        match self {
            Self::CertifiedInside { .. } | Self::CertifiedOutside { .. } => {
                NurbsFieldAuthority::GloballyCertifiedSign
            }
            Self::IndeterminateSign { .. } => NurbsFieldAuthority::UnsignedEnclosure,
        }
    }

    /// Three-valued classification of this pointwise query.
    #[must_use]
    pub const fn three_valued_sign(&self) -> ThreeValuedSign {
        match self {
            Self::CertifiedInside { .. } => ThreeValuedSign::Inside,
            Self::CertifiedOutside { .. } => ThreeValuedSign::Outside,
            Self::IndeterminateSign { .. } => ThreeValuedSign::BoundaryOrUnknown,
        }
    }
}

/// Evaluate homotopy-certified signed distance to `shell` at query `q`.
///
/// Requires an admitted [`ClosedShellTopologyReceipt`] on `shell`; otherwise
/// preserves the valid unsigned distance enclosure and returns
/// [`CertifiedNurbsSdfQuery::IndeterminateSign`] with
/// [`NurbsSignIndeterminateReason::TopologyNotAdmitted`].
pub fn certified_signed_distance_nurbs_shell(
    shell: &CertifiedNurbsShell<'_>,
    q: Point3,
    dist_budget: CertifiedDistanceBudget,
    winding_budget: CertifiedWindingBudget,
    cx: Option<&Cx<'_>>,
) -> Result<CertifiedNurbsSdfQuery, CertifiedDistanceRefusal> {
    let mut global_lo = f64::INFINITY;
    let mut global_hi = f64::INFINITY;

    for patch in shell.patches {
        let verdict = certified_distance_nurbs_surface(patch, q, dist_budget, cx)?;
        let (p_lo, p_hi) = verdict.bracket();
        global_lo = global_lo.min(p_lo);
        global_hi = global_hi.min(p_hi);
    }

    // Topology admission guard: never mint global sign on an unadmitted shell!
    if shell.topology_receipt.is_none() {
        let refusal = shell
            .topology_refusal
            .clone()
            .unwrap_or(ShellTopologyRefusal::EmptyMesh);
        return Ok(CertifiedNurbsSdfQuery::IndeterminateSign {
            unsigned_lo: global_lo,
            unsigned_hi: global_hi,
            reason: NurbsSignIndeterminateReason::TopologyNotAdmitted(refusal),
        });
    }

    // Homotopy guard: strictly require `global_lo > cage_hausdorff_ub`!
    if global_lo <= shell.cage_hausdorff_ub {
        return Ok(CertifiedNurbsSdfQuery::IndeterminateSign {
            unsigned_lo: global_lo,
            unsigned_hi: global_hi,
            reason: NurbsSignIndeterminateReason::WithinCageTolerance,
        });
    }

    let (sign_verdict, winding_stats) =
        shell
            .winding_tree
            .classify_sign(&shell.cage, q, winding_budget, cx);

    match sign_verdict {
        SignVerdict::CertifiedInside { .. } => Ok(CertifiedNurbsSdfQuery::CertifiedInside {
            signed_lo: -global_hi,
            signed_hi: -global_lo,
            winding_stats,
        }),
        SignVerdict::CertifiedOutside { .. } => Ok(CertifiedNurbsSdfQuery::CertifiedOutside {
            signed_lo: global_lo,
            signed_hi: global_hi,
            winding_stats,
        }),
        SignVerdict::Indeterminate { reason, .. } => Ok(CertifiedNurbsSdfQuery::IndeterminateSign {
            unsigned_lo: global_lo,
            unsigned_hi: global_hi,
            reason: NurbsSignIndeterminateReason::WindingAmbiguous(reason),
        }),
    }
}

// ---------------------------------------------------------------------------
// Exhaustive Uniform 1-Lipschitz Certified Field Chart (bead sj31i.57.2)
// ---------------------------------------------------------------------------

/// Budget and spatial-domain declaration for [`build_certified_uniform_field_chart`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UniformFieldChartBudget {
    /// Declared finite 3-D spatial domain covered exhaustively by the chart.
    pub domain: Aabb,
    /// Uniform partition dimensions `[nx, ny, nz]` (each `>= 1`).
    pub grid_dims: [usize; 3],
    /// Maximum total cells admitted (`nx * ny * nz <= max_cells`).
    pub max_cells: usize,
    /// Per-cell unsigned NURBS distance budget.
    pub dist_budget: CertifiedDistanceBudget,
    /// Per-cell dipole winding budget.
    pub winding_budget: CertifiedWindingBudget,
    /// Explicit physical length unit label (e.g. `"m"`).
    pub unit: &'static str,
}

/// One cell of an exhaustive 1-Lipschitz uniform certified NURBS field chart.
#[derive(Debug, Clone, PartialEq)]
pub struct UniformFieldCell {
    /// Deterministic cell grid coordinates `(ix, iy, iz)`.
    pub index: [usize; 3],
    /// Exact spatial box covered by this cell.
    pub bounds: Aabb,
    /// Cell evaluation center `c`.
    pub center: Point3,
    /// Outward-rounded Euclidean half-diagonal upper bound `r_cell >= max_{x in cell} ||x - c||_2`.
    pub half_diagonal_ub: f64,
    /// Authority earned at the cell center.
    pub center_authority: NurbsFieldAuthority,
    /// Certified interval at the cell center (`[signed_lo, signed_hi]` when
    /// `GloballyCertifiedSign`, or `[unsigned_lo, unsigned_hi]` when `UnsignedEnclosure`).
    pub center_interval: (f64, f64),
    /// Uniform interval valid at EVERY point `x in bounds` by the 1-Lipschitz
    /// triangle inequality `|f(x) - f(c)| <= r_cell`.
    pub uniform_interval: (f64, f64),
    /// Rigorous three-valued sign valid uniformly over the entire cell.
    pub sign: ThreeValuedSign,
    /// Proven Lipschitz constant upper bound (`Some(1.0)` for exact Euclidean SDF).
    pub lipschitz_constant_ub: Option<f64>,
    /// Deterministic content hash of this cell record.
    pub cell_hash: ProvenanceHash,
}

/// Exhaustive certified uniform spatial field chart over a declared domain.
#[derive(Debug, Clone, PartialEq)]
pub struct CertifiedNurbsFieldChart {
    /// Declared 3-D domain partitioned exhaustively by `cells`.
    pub domain: Aabb,
    /// Grid dimensions `[nx, ny, nz]`.
    pub grid_dims: [usize; 3],
    /// Declared length unit.
    pub unit: String,
    /// Identity of the cage shell bound to this chart.
    pub shell_identity: ProvenanceHash,
    /// Admitted closed-shell topology receipt (required for `UniformFieldChartAuthority`).
    pub topology_receipt: Option<ClosedShellTopologyReceipt>,
    /// Certified Hausdorff cage upper bound used for homotopy guarding.
    pub cage_hausdorff_ub: f64,
    /// Overall chart authority (`UniformFieldChartAuthority` ONLY when topology is
    /// admitted and every cell closed exhaustively with verified 1-Lipschitz bounds;
    /// otherwise strictly `UnsignedEnclosure`).
    pub authority: NurbsFieldAuthority,
    /// Certified uniform Lipschitz constant (`Some(1.0)` on certified charts; `None` on estimates).
    pub lipschitz_bound: Option<f64>,
    /// Complete ordered list of cells in canonical `(ix, iy, iz)` row-major order.
    pub cells: Vec<UniformFieldCell>,
    /// Deterministic content hash covering domain, topology receipt, authority, and every cell.
    pub chart_hash: ProvenanceHash,
    /// Explicit no-claim scope statement.
    pub no_claim: String,
}

/// Compute outward-rounded Euclidean half-diagonal upper bound for a box `bounds`
/// relative to `center`.
#[must_use]
pub fn outward_half_diagonal_ub(bounds: Aabb, center: Point3) -> f64 {
    let dx = (Interval::point(bounds.max.x) - Interval::point(center.x))
        .abs()
        .hi()
        .max(
            (Interval::point(center.x) - Interval::point(bounds.min.x))
                .abs()
                .hi(),
        );
    let dy = (Interval::point(bounds.max.y) - Interval::point(center.y))
        .abs()
        .hi()
        .max(
            (Interval::point(center.y) - Interval::point(bounds.min.y))
                .abs()
                .hi(),
        );
    let dz = (Interval::point(bounds.max.z) - Interval::point(center.z))
        .abs()
        .hi()
        .max(
            (Interval::point(center.z) - Interval::point(bounds.min.z))
                .abs()
                .hi(),
        );
    let dx_i = Interval::point(dx);
    let dy_i = Interval::point(dy);
    let dz_i = Interval::point(dz);
    let sum_sq = dx_i * dx_i + dy_i * dy_i + dz_i * dz_i;
    sum_sq.sqrt().hi()
}

/// Compute canonical cell hash for tamper detection and independent verification.
#[must_use]
pub fn compute_uniform_cell_hash(cell: &UniformFieldCell) -> ProvenanceHash {
    let mut b = Vec::with_capacity(160);
    b.extend_from_slice(b"fs-rep-nurbs:uniform-cell:v1:");
    for idx in cell.index {
        b.extend_from_slice(&(idx as u64).to_le_bytes());
    }
    for v in [
        cell.bounds.min.x,
        cell.bounds.min.y,
        cell.bounds.min.z,
        cell.bounds.max.x,
        cell.bounds.max.y,
        cell.bounds.max.z,
        cell.center.x,
        cell.center.y,
        cell.center.z,
        cell.half_diagonal_ub,
        cell.center_interval.0,
        cell.center_interval.1,
        cell.uniform_interval.0,
        cell.uniform_interval.1,
    ] {
        b.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    b.extend_from_slice(cell.center_authority.as_str().as_bytes());
    b.push(0);
    b.extend_from_slice(cell.sign.as_str().as_bytes());
    b.push(0);
    if let Some(lip) = cell.lipschitz_constant_ub {
        b.push(1);
        b.extend_from_slice(&lip.to_bits().to_le_bytes());
    } else {
        b.push(0);
    }
    ProvenanceHash::of_bytes(&b)
}

/// Compute canonical chart hash binding domain, grid, topology receipt,
/// authority, Lipschitz bound, and all cell hashes.
#[must_use]
pub fn compute_uniform_chart_hash(chart: &CertifiedNurbsFieldChart) -> ProvenanceHash {
    let mut b = Vec::with_capacity(192 + chart.cells.len() * 8);
    b.extend_from_slice(b"fs-rep-nurbs:uniform-field-chart:v1:");
    for v in [
        chart.domain.min.x,
        chart.domain.min.y,
        chart.domain.min.z,
        chart.domain.max.x,
        chart.domain.max.y,
        chart.domain.max.z,
        chart.cage_hausdorff_ub,
    ] {
        b.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    for d in chart.grid_dims {
        b.extend_from_slice(&(d as u64).to_le_bytes());
    }
    b.extend_from_slice(chart.unit.as_bytes());
    b.push(0);
    b.extend_from_slice(&chart.shell_identity.0.to_le_bytes());
    if let Some(rec) = &chart.topology_receipt {
        b.push(1);
        b.extend_from_slice(&rec.receipt_hash.0.to_le_bytes());
    } else {
        b.push(0);
    }
    b.extend_from_slice(chart.authority.as_str().as_bytes());
    b.push(0);
    if let Some(lip) = chart.lipschitz_bound {
        b.push(1);
        b.extend_from_slice(&lip.to_bits().to_le_bytes());
    } else {
        b.push(0);
    }
    b.extend_from_slice(&(chart.cells.len() as u64).to_le_bytes());
    for cell in &chart.cells {
        b.extend_from_slice(&cell.cell_hash.0.to_le_bytes());
    }
    ProvenanceHash::of_bytes(&b)
}

/// Build an exhaustive 1-Lipschitz uniform certified NURBS field chart over
/// `budget.domain` partitioned into `budget.grid_dims`.
///
/// Polls `cx` at every cell boundary; on cancellation or budget violation,
/// returns an error without publishing any partial chart. If `shell` lacks an
/// admitted [`ClosedShellTopologyReceipt`], the published chart stays strictly
/// at [`NurbsFieldAuthority::UnsignedEnclosure`] (zero authority laundering).
pub fn build_certified_uniform_field_chart(
    shell: &CertifiedNurbsShell<'_>,
    budget: UniformFieldChartBudget,
    cx: Option<&Cx<'_>>,
) -> Result<CertifiedNurbsFieldChart, CertifiedDistanceRefusal> {
    let [nx, ny, nz] = budget.grid_dims;
    if nx == 0 || ny == 0 || nz == 0 {
        return Err(CertifiedDistanceRefusal::InvalidInput(
            "uniform field chart grid dimensions must all be >= 1",
        ));
    }
    if budget.unit.trim().is_empty() {
        return Err(CertifiedDistanceRefusal::InvalidInput(
            "uniform field chart unit label must be non-empty",
        ));
    }
    let total_cells = nx
        .checked_mul(ny)
        .and_then(|v| v.checked_mul(nz))
        .ok_or(CertifiedDistanceRefusal::InvalidInput(
            "uniform field chart grid cell count overflows usize",
        ))?;
    if total_cells > budget.max_cells {
        return Err(CertifiedDistanceRefusal::InvalidInput(
            "uniform field chart cell count exceeds max_cells budget",
        ));
    }
    let d = budget.domain;
    if !d.min.x.is_finite()
        || !d.min.y.is_finite()
        || !d.min.z.is_finite()
        || !d.max.x.is_finite()
        || !d.max.y.is_finite()
        || !d.max.z.is_finite()
        || !(d.min.x < d.max.x && d.min.y < d.max.y && d.min.z < d.max.z)
    {
        return Err(CertifiedDistanceRefusal::InvalidInput(
            "uniform field chart domain must be finite with strictly positive span on all axes",
        ));
    }

    let axis_edges = |lo: f64, hi: f64, n: usize| -> Vec<f64> {
        let mut edges = Vec::with_capacity(n + 1);
        edges.push(lo);
        for k in 1..n {
            let t = (k as f64) / (n as f64);
            edges.push(lo + (hi - lo) * t);
        }
        edges.push(hi);
        edges
    };
    let xs = axis_edges(d.min.x, d.max.x, nx);
    let ys = axis_edges(d.min.y, d.max.y, ny);
    let zs = axis_edges(d.min.z, d.max.z, nz);

    let mut cells = Vec::with_capacity(total_cells);
    for ix in 0..nx {
        for iy in 0..ny {
            for iz in 0..nz {
                if let Some(c) = cx
                    && c.checkpoint().is_err()
                {
                    return Err(CertifiedDistanceRefusal::Cancelled);
                }
                let bounds = Aabb {
                    min: Point3::new(xs[ix], ys[iy], zs[iz]),
                    max: Point3::new(xs[ix + 1], ys[iy + 1], zs[iz + 1]),
                };
                let center = Point3::new(
                    0.5 * (bounds.min.x + bounds.max.x),
                    0.5 * (bounds.min.y + bounds.max.y),
                    0.5 * (bounds.min.z + bounds.max.z),
                );
                let r = outward_half_diagonal_ub(bounds, center);
                let r_ivl = Interval::point(r);

                let q = certified_signed_distance_nurbs_shell(
                    shell,
                    center,
                    budget.dist_budget,
                    budget.winding_budget,
                    cx,
                )?;

                let (center_authority, center_interval, uniform_interval, sign) = match q {
                    CertifiedNurbsSdfQuery::CertifiedInside {
                        signed_lo,
                        signed_hi,
                        ..
                    } => {
                        let u_lo = (Interval::point(signed_lo) - r_ivl).lo();
                        let u_hi = (Interval::point(signed_hi) + r_ivl).hi();
                        let s = if u_hi < 0.0 {
                            ThreeValuedSign::Inside
                        } else {
                            ThreeValuedSign::BoundaryOrUnknown
                        };
                        (
                            NurbsFieldAuthority::GloballyCertifiedSign,
                            (signed_lo, signed_hi),
                            (u_lo, u_hi),
                            s,
                        )
                    }
                    CertifiedNurbsSdfQuery::CertifiedOutside {
                        signed_lo,
                        signed_hi,
                        ..
                    } => {
                        let u_lo = (Interval::point(signed_lo) - r_ivl).lo();
                        let u_hi = (Interval::point(signed_hi) + r_ivl).hi();
                        let s = if u_lo > 0.0 {
                            ThreeValuedSign::Outside
                        } else {
                            ThreeValuedSign::BoundaryOrUnknown
                        };
                        (
                            NurbsFieldAuthority::GloballyCertifiedSign,
                            (signed_lo, signed_hi),
                            (u_lo, u_hi),
                            s,
                        )
                    }
                    CertifiedNurbsSdfQuery::IndeterminateSign {
                        unsigned_lo,
                        unsigned_hi,
                        ..
                    } => {
                        let u_lo = (Interval::point(unsigned_lo) - r_ivl).lo().max(0.0);
                        let u_hi = (Interval::point(unsigned_hi) + r_ivl).hi();
                        (
                            NurbsFieldAuthority::UnsignedEnclosure,
                            (unsigned_lo, unsigned_hi),
                            (u_lo, u_hi),
                            ThreeValuedSign::BoundaryOrUnknown,
                        )
                    }
                };

                let mut cell = UniformFieldCell {
                    index: [ix, iy, iz],
                    bounds,
                    center,
                    half_diagonal_ub: r,
                    center_authority,
                    center_interval,
                    uniform_interval,
                    sign,
                    lipschitz_constant_ub: Some(1.0),
                    cell_hash: ProvenanceHash(0),
                };
                cell.cell_hash = compute_uniform_cell_hash(&cell);
                cells.push(cell);
            }
        }
    }

    let authority = if shell.topology_receipt.is_some() {
        NurbsFieldAuthority::UniformFieldChartAuthority
    } else {
        NurbsFieldAuthority::UnsignedEnclosure
    };
    let shell_identity = hash_soup_identity(&shell.cage);
    let no_claim = if authority == NurbsFieldAuthority::UniformFieldChartAuthority {
        "Uniform 1-Lipschitz certified field chart covers the declared domain box only; cells straddling zero or within cage_hausdorff_ub remain BoundaryOrUnknown."
            .to_string()
    } else {
        "Shell topology was not admitted as a simple closed oriented 2-manifold; chart provides unsigned distance enclosures only and makes zero interior/exterior sign claims."
            .to_string()
    };

    let mut chart = CertifiedNurbsFieldChart {
        domain: d,
        grid_dims: budget.grid_dims,
        unit: budget.unit.to_string(),
        shell_identity,
        topology_receipt: shell.topology_receipt.clone(),
        cage_hausdorff_ub: shell.cage_hausdorff_ub,
        authority,
        lipschitz_bound: Some(1.0),
        cells,
        chart_hash: ProvenanceHash(0),
        no_claim,
    };
    chart.chart_hash = compute_uniform_chart_hash(&chart);
    Ok(chart)
}

impl CertifiedNurbsFieldChart {
    /// Look up the uniform certified enclosure covering any point `q` inside
    /// `self.domain` (returns `None` outside `self.domain`).
    #[must_use]
    pub fn query_uniform(&self, q: Point3) -> Option<(&UniformFieldCell, ThreeValuedSign, (f64, f64))> {
        if !self.domain.contains(q) {
            return None;
        }
        let [nx, ny, nz] = self.grid_dims;
        let locate = |val: f64, lo: f64, hi: f64, n: usize| -> usize {
            let frac = ((val - lo) / (hi - lo)).clamp(0.0, 1.0);
            let idx = (frac * (n as f64)) as usize;
            idx.min(n - 1)
        };
        let ix = locate(q.x, self.domain.min.x, self.domain.max.x, nx);
        let iy = locate(q.y, self.domain.min.y, self.domain.max.y, ny);
        let iz = locate(q.z, self.domain.min.z, self.domain.max.z, nz);
        let flat = (ix * ny + iy) * nz + iz;
        if let Some(cell) = self.cells.get(flat)
            && cell.bounds.contains(q)
        {
            return Some((cell, cell.sign, cell.uniform_interval));
        }
        // Handle exact boundary tie fallback by scanning direct neighbors.
        self.cells
            .iter()
            .find(|c| c.bounds.contains(q))
            .map(|c| (c, c.sign, c.uniform_interval))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::KnotVector;
    use fs_rep_mesh::shapes::cube;

    fn bilinear_face(
        p00: [f64; 3],
        p10: [f64; 3],
        p01: [f64; 3],
        p11: [f64; 3],
    ) -> NurbsSurface<f64> {
        let ku = KnotVector::new(vec![0.0, 0.0, 1.0, 1.0], 1).expect("ku");
        let kv = KnotVector::new(vec![0.0, 0.0, 1.0, 1.0], 1).expect("kv");
        let points = vec![vec![p00, p01], vec![p10, p11]];
        let weights = vec![vec![1.0, 1.0], vec![1.0, 1.0]];
        NurbsSurface::new(ku, kv, &points, &weights).expect("face")
    }

    #[test]
    fn nurbs_certified_sdf_homotopy_sign_e2e() {
        let c = 0.5;
        let patches = vec![
            bilinear_face([-c, -c, -c], [c, -c, -c], [-c, c, -c], [c, c, -c]),
            bilinear_face([-c, -c, c], [c, -c, c], [-c, c, c], [c, c, c]),
            bilinear_face([-c, -c, -c], [c, -c, -c], [-c, -c, c], [c, -c, c]),
            bilinear_face([-c, c, -c], [c, c, -c], [-c, c, c], [c, c, c]),
            bilinear_face([-c, -c, -c], [-c, c, -c], [-c, -c, c], [-c, c, c]),
            bilinear_face([c, -c, -c], [c, c, -c], [c, -c, c], [c, c, c]),
        ];
        let cage = cube(Point3::new(0.0, 0.0, 0.0), 0.5);
        let shell = CertifiedNurbsShell::new(&patches, cage, 1e-4, 4).expect("shell");
        assert!(shell.topology_receipt.is_some());
        let db = CertifiedDistanceBudget {
            tol: 1e-5,
            ..CertifiedDistanceBudget::default()
        };
        let wb = CertifiedWindingBudget::default();

        let q_in =
            certified_signed_distance_nurbs_shell(&shell, Point3::new(0.0, 0.0, 0.0), db, wb, None)
                .expect("inside");
        match q_in {
            CertifiedNurbsSdfQuery::CertifiedInside {
                signed_lo,
                signed_hi,
                ..
            } => {
                assert!(signed_lo <= -0.5 + 1e-12 && -0.5 <= signed_hi + 1e-12);
            }
            other => panic!("expected CertifiedInside, got {other:?}"),
        }

        let q_out =
            certified_signed_distance_nurbs_shell(&shell, Point3::new(3.0, 0.0, 0.0), db, wb, None)
                .expect("outside");
        match q_out {
            CertifiedNurbsSdfQuery::CertifiedOutside {
                signed_lo,
                signed_hi,
                ..
            } => {
                assert!(signed_lo <= 2.5 + 1e-12 && 2.5 <= signed_hi + 1e-12);
            }
            other => panic!("expected CertifiedOutside, got {other:?}"),
        }

        let q_near = certified_signed_distance_nurbs_shell(
            &shell,
            Point3::new(0.5 + 1e-5, 0.0, 0.0),
            db,
            wb,
            None,
        )
        .expect("near");
        assert!(matches!(
            q_near,
            CertifiedNurbsSdfQuery::IndeterminateSign {
                reason: NurbsSignIndeterminateReason::WithinCageTolerance,
                ..
            }
        ));
    }
}
