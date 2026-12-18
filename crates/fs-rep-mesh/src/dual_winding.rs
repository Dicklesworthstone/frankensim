//! Separate-BVH two-sided thin-sheet collision geometry (`DualWindingMeshBvh`)
//! for `fs-rep-mesh` (bead `frankensim-physika-uplift-root-0vyf4.2`).
//!
//! When a thin static triangle sheet must collide from both front and back
//! sides, duplicating reversed triangles into a *single* mesh doubles every
//! internal edge's valence from 2 to 4, causing active-edge / normal-cone
//! filters to see artificial sharp convex ridges at every flat internal edge.
//!
//! [`DualWindingMeshBvh`] avoids that degeneracy by constructing **two
//! completely separate** triangle soups and [`BvhWithSlabs`] acceleration
//! structures:
//! - `front`: original winding `(a, b, c)` (outward normal `(b - a) × (c - a)`)
//! - `back`: reversed winding `(a, c, b)` (outward normal `(c - a) × (b - a)`)
//!
//! Each half preserves true manifold internal-edge valence `<= 2`, while
//! unified ray, segment, and AABB queries transparently test both sides with
//! front-face-only culling per side so incident hits always report the true
//! struck side (`Side::Front | Side::Back`) and an incident-facing outward
//! unit normal (`normal · delta <= 0`).
//!
//! **Authority boundary:** [`DualWindingMeshBvh`] provides geometric two-sided
//! thin-sheet collision queries (`Estimate`-class collision geometry), **not**
//! closed-solid interior generalized-winding topology.

use crate::chart::BvhNode;
use crate::sah_bvh::{
    BvhBuildError, FrontFaceMode, OrientedSlab, SahBuildBudget, SahCostCertificate, SlabBvhError,
    SlabTraversalStats, BvhWithSlabs,
};
use crate::winding::Soup;
use std::collections::BTreeMap;
use core::fmt;
use core::mem::size_of;
use fs_exec::Cx;
use fs_geom::{Aabb, Point3, Vec3};

/// Admission policy for zero-area or repeated-vertex degenerate triangles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DegeneratePolicy {
    /// Skip degenerate triangles while recording their count and preserving
    /// original triangle index provenance in [`DualWindingHit::source_tri_index`].
    Skip,
    /// Refuse admission immediately with [`DualWindingError::DegenerateTriangle`].
    Refuse,
}

/// Which side of the thin two-sided sheet was struck or queried.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Side {
    /// Original triangle winding `(a, b, c)`.
    Front,
    /// Reversed triangle winding `(a, c, b)`.
    Back,
}

/// Side selection filter for [`DualWindingMeshBvh::query_aabb_leaves`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SideFilter {
    /// Visit only `front` BVH leaves.
    FrontOnly,
    /// Visit only `back` BVH leaves.
    BackOnly,
    /// Visit `front` leaves followed by `back` leaves.
    Both,
}

/// Unified two-sided ray or segment hit returned by [`DualWindingMeshBvh`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DualWindingHit {
    /// Parameter `t` along the query direction/segment (`point = origin + t * delta`).
    pub t: f64,
    /// Triangle index inside the retained `front` / `back` [`Soup`].
    pub tri_index: u32,
    /// Original triangle index in the caller's input [`Soup`].
    pub source_tri_index: u32,
    /// Struck sheet side (`Front` or `Back`).
    pub side: Side,
    /// Intersection point `origin + t * delta`.
    pub point: Point3,
    /// Incident-facing outward unit normal guaranteed `normal · delta <= 0`.
    pub normal: Vec3,
}

/// Deterministic undirected edge-valence audit across both halves of a
/// [`DualWindingMeshBvh`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EdgeValenceReport {
    /// Maximum undirected edge valence in `front` (`<= 2` for manifold sheets).
    pub front_max_edge_valence: usize,
    /// Maximum undirected edge valence in `back` (`<= 2` for manifold sheets).
    pub back_max_edge_valence: usize,
    /// Number of valence-1 boundary edges in `front`.
    pub front_boundary_edges: usize,
    /// Number of valence-2 interior edges in `front`.
    pub front_interior_edges: usize,
    /// Number of valence `>= 3` non-manifold edges in `front`.
    pub front_non_manifold_edges: usize,
    /// Number of valence-1 boundary edges in `back`.
    pub back_boundary_edges: usize,
    /// Number of valence-2 interior edges in `back`.
    pub back_interior_edges: usize,
    /// Number of valence `>= 3` non-manifold edges in `back`.
    pub back_non_manifold_edges: usize,
    /// Count of degenerate input triangles skipped under [`DegeneratePolicy::Skip`].
    pub skipped_degenerate_triangles: usize,
}

/// Structured construction refusal for [`DualWindingMeshBvh`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DualWindingError {
    /// An input position contained NaN or infinite coordinates.
    NonFiniteVertex {
        /// Index in `soup.positions`.
        vertex_index: usize,
    },
    /// A triangle referenced a vertex index past `soup.positions.len()`.
    OutOfBoundsIndex {
        /// Offending triangle index in `soup.triangles`.
        tri_index: usize,
        /// Out-of-bounds vertex index.
        vertex_index: u32,
        /// Available vertex count.
        position_count: usize,
    },
    /// A zero-area or repeated-vertex triangle was rejected under [`DegeneratePolicy::Refuse`].
    DegenerateTriangle {
        /// Offending triangle index in `soup.triangles`.
        tri_index: usize,
    },
    /// Underlying oriented-slab SAH+vEB build or memory-budget refusal.
    SlabBuild(SlabBvhError),
    /// Cooperative cancellation observed via [`Cx::checkpoint`].
    Cancelled,
}

impl From<SlabBvhError> for DualWindingError {
    fn from(err: SlabBvhError) -> Self {
        match err {
            SlabBvhError::Cancelled => Self::Cancelled,
            other => Self::SlabBuild(other),
        }
    }
}

impl fmt::Display for DualWindingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteVertex { vertex_index } => {
                write!(f, "non-finite vertex coordinate at index {vertex_index}")
            }
            Self::OutOfBoundsIndex {
                tri_index,
                vertex_index,
                position_count,
            } => write!(
                f,
                "triangle {tri_index} references vertex {vertex_index} >= {position_count}"
            ),
            Self::DegenerateTriangle { tri_index } => {
                write!(f, "zero-area or repeated-vertex triangle at index {tri_index}")
            }
            Self::SlabBuild(err) => write!(f, "{err}"),
            Self::Cancelled => write!(f, "dual-winding mesh BVH build cancelled"),
        }
    }
}

impl std::error::Error for DualWindingError {}

/// Separate front- and back-winding SAH+vEB+slab BVHs over a thin two-sided
/// triangle mesh surface.
pub struct DualWindingMeshBvh {
    front_soup: Soup,
    back_soup: Soup,
    front_bvh: BvhWithSlabs,
    back_bvh: BvhWithSlabs,
    front_cert: SahCostCertificate,
    back_cert: SahCostCertificate,
    source_tri_indices: Vec<u32>,
    skipped_degenerate_triangles: usize,
}

impl DualWindingMeshBvh {
    /// Validate `soup` and build separate `front` `(a, b, c)` and `back`
    /// `(a, c, b)` SAH+vEB+[`OrientedSlab`] BVHs under explicit `policy`,
    /// `budget`, and `cx`.
    pub fn new(
        soup: &Soup,
        policy: DegeneratePolicy,
        budget: SahBuildBudget,
        cx: &Cx<'_>,
    ) -> Result<Self, DualWindingError> {
        if cx.checkpoint().is_err() {
            return Err(DualWindingError::Cancelled);
        }
        budget.validate().map_err(SlabBvhError::from)?;

        for (vi, &p) in soup.positions.iter().enumerate() {
            if (vi & 1023) == 0 && cx.checkpoint().is_err() {
                return Err(DualWindingError::Cancelled);
            }
            if !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite() {
                return Err(DualWindingError::NonFiniteVertex { vertex_index: vi });
            }
        }

        let pos_len = soup.positions.len();
        let mut front_tris: Vec<[u32; 3]> = Vec::new();
        let mut back_tris: Vec<[u32; 3]> = Vec::new();
        let mut source_tri_indices: Vec<u32> = Vec::new();
        let mut skipped = 0usize;

        // First validate indices and count valid triangles before reserving
        // BVH memory, enforcing `budget.max_bytes` up front before allocation.
        let mut valid_count = 0usize;
        for (ti, &[ia, ib, ic]) in soup.triangles.iter().enumerate() {
            if (ti & 1023) == 0 && cx.checkpoint().is_err() {
                return Err(DualWindingError::Cancelled);
            }
            for &idx in &[ia, ib, ic] {
                if (idx as usize) >= pos_len {
                    return Err(DualWindingError::OutOfBoundsIndex {
                        tri_index: ti,
                        vertex_index: idx,
                        position_count: pos_len,
                    });
                }
            }
            let a = soup.positions[ia as usize];
            let b = soup.positions[ib as usize];
            let c = soup.positions[ic as usize];
            if ia == ib || ib == ic || ia == ic || is_degenerate_triangle(a, b, c) {
                match policy {
                    DegeneratePolicy::Skip => skipped += 1,
                    DegeneratePolicy::Refuse => {
                        return Err(DualWindingError::DegenerateTriangle { tri_index: ti });
                    }
                }
            } else {
                valid_count += 1;
            }
        }

        if valid_count > 0 {
            let single_side_bytes = estimate_single_side_bvh_bytes(valid_count);
            let total_required = single_side_bytes.saturating_mul(2);
            if total_required > budget.max_bytes {
                return Err(DualWindingError::SlabBuild(SlabBvhError::Build(
                    BvhBuildError::BudgetExceeded {
                        required_bytes: total_required,
                        max_bytes: budget.max_bytes,
                    },
                )));
            }
        }

        front_tris.reserve(valid_count);
        back_tris.reserve(valid_count);
        source_tri_indices.reserve(valid_count);

        for (ti, &[ia, ib, ic]) in soup.triangles.iter().enumerate() {
            if (ti & 1023) == 0 && cx.checkpoint().is_err() {
                return Err(DualWindingError::Cancelled);
            }
            let a = soup.positions[ia as usize];
            let b = soup.positions[ib as usize];
            let c = soup.positions[ic as usize];
            if ia == ib || ib == ic || ia == ic || is_degenerate_triangle(a, b, c) {
                continue;
            }
            front_tris.push([ia, ib, ic]);
            back_tris.push([ia, ic, ib]);
            source_tri_indices.push(ti as u32);
        }

        let front_soup = Soup {
            positions: soup.positions.clone(),
            triangles: front_tris,
        };
        let back_soup = Soup {
            positions: soup.positions.clone(),
            triangles: back_tris,
        };

        let mut front_budget = budget;
        front_budget.max_bytes = budget.max_bytes / 2;
        let (front_bvh, front_cert) = BvhWithSlabs::build_sah_veb(&front_soup, front_budget, cx)?;

        let mut back_budget = budget;
        back_budget.max_bytes = budget.max_bytes.saturating_sub(front_cert.retained_bytes);
        let (back_bvh, back_cert) = BvhWithSlabs::build_sah_veb(&back_soup, back_budget, cx)?;

        Ok(Self {
            front_soup,
            back_soup,
            front_bvh,
            back_bvh,
            front_cert,
            back_cert,
            source_tri_indices,
            skipped_degenerate_triangles: skipped,
        })
    }

    /// Borrow the front-winding `(a, b, c)` triangle soup.
    #[must_use]
    pub fn front_soup(&self) -> &Soup {
        &self.front_soup
    }

    /// Borrow the back-winding `(a, c, b)` triangle soup.
    #[must_use]
    pub fn back_soup(&self) -> &Soup {
        &self.back_soup
    }

    /// Borrow the front-side [`BvhWithSlabs`].
    #[must_use]
    pub fn front_bvh(&self) -> &BvhWithSlabs {
        &self.front_bvh
    }

    /// Borrow the back-side [`BvhWithSlabs`].
    #[must_use]
    pub fn back_bvh(&self) -> &BvhWithSlabs {
        &self.back_bvh
    }

    /// SAH cost certificate for the `front` BVH.
    #[must_use]
    pub fn front_certificate(&self) -> SahCostCertificate {
        self.front_cert
    }

    /// SAH cost certificate for the `back` BVH.
    #[must_use]
    pub fn back_certificate(&self) -> SahCostCertificate {
        self.back_cert
    }

    /// Number of retained valid triangles per side.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.front_soup.triangles.len()
    }

    /// Number of degenerate input triangles skipped during construction.
    #[must_use]
    pub fn skipped_degenerate_triangles(&self) -> usize {
        self.skipped_degenerate_triangles
    }

    /// Map a retained triangle index back to its index in the original input [`Soup`].
    #[must_use]
    pub fn source_tri_index(&self, tri_index: u32) -> Option<u32> {
        self.source_tri_indices.get(tri_index as usize).copied()
    }

    /// Total retained BVH bytes across both `front` and `back` trees.
    #[must_use]
    pub fn retained_bytes(&self) -> usize {
        self.front_bvh
            .retained_bytes()
            .saturating_add(self.back_bvh.retained_bytes())
    }

    /// Compute deterministic undirected edge-valence histograms for both
    /// `front` and `back` sub-meshes.
    #[must_use]
    pub fn edge_valence_report(&self) -> EdgeValenceReport {
        let (f_max, f_b, f_i, f_nm) = count_edge_valences(&self.front_soup);
        let (b_max, b_b, b_i, b_nm) = count_edge_valences(&self.back_soup);
        EdgeValenceReport {
            front_max_edge_valence: f_max,
            back_max_edge_valence: b_max,
            front_boundary_edges: f_b,
            front_interior_edges: f_i,
            front_non_manifold_edges: f_nm,
            back_boundary_edges: b_b,
            back_interior_edges: b_i,
            back_non_manifold_edges: b_nm,
            skipped_degenerate_triangles: self.skipped_degenerate_triangles,
        }
    }

    /// Cast segment `p(t) = origin + t * delta`, `t in [0, 1]`, against both
    /// sides of the sheet.
    ///
    /// When `exact == true`, uses `exact_ray::ray_triangle_exact_volume` for
    /// shared-edge watertightness under arbitrary offsets and scales; otherwise
    /// uses Woop watertight intersection. Always returns the earliest incident
    /// crossing with outward unit normal satisfying `normal · delta <= 0`.
    #[must_use]
    pub fn raycast_segment_both_sides(
        &self,
        origin: Point3,
        delta: Vec3,
        exact: bool,
    ) -> Option<DualWindingHit> {
        self.raycast_segment_with_stats(origin, delta, exact, false)
            .0
    }

    /// Cast segment `p(t) = origin + t * delta`, `t in [0, 1]` (or `(0, 1]`
    /// when `strict_positive == true`, excluding `t == 0` initial overlaps for
    /// thin-sheet anti-tunneling sweeps), against both sides of the sheet.
    #[must_use]
    pub fn raycast_segment_both_sides_strict(
        &self,
        origin: Point3,
        delta: Vec3,
        exact: bool,
        strict_positive: bool,
    ) -> Option<DualWindingHit> {
        self.raycast_segment_with_stats(origin, delta, exact, strict_positive)
            .0
    }

    /// Cast ray `p(t) = origin + t * dir`, `t in [0, t_max]`, against both
    /// sides of the sheet.
    #[must_use]
    pub fn raycast_ray_both_sides(
        &self,
        origin: Point3,
        dir: Vec3,
        t_max: f64,
        exact: bool,
    ) -> Option<DualWindingHit> {
        self.raycast_internal(origin, dir, 0.0, t_max, exact, false, None)
            .0
    }

    /// Cast segment `p(t) = origin + t * delta` against both sides while
    /// returning combined [`SlabTraversalStats`].
    #[must_use]
    pub fn raycast_segment_with_stats(
        &self,
        origin: Point3,
        delta: Vec3,
        exact: bool,
        strict_positive: bool,
    ) -> (Option<DualWindingHit>, SlabTraversalStats) {
        if delta.x == 0.0 && delta.y == 0.0 && delta.z == 0.0 {
            return (None, SlabTraversalStats::default());
        }
        let end = origin.offset(delta);
        self.raycast_internal(origin, delta, 0.0, 1.0, exact, strict_positive, Some(end))
    }

    /// Visit all leaf triangle index slices overlapping `aabb` on the selected
    /// sheet side(s), applying both AABB and [`OrientedSlab`] pruning.
    pub fn query_aabb_leaves(
        &self,
        aabb: &Aabb,
        side_filter: SideFilter,
        mut visitor: impl FnMut(Side, &[u32]),
    ) {
        match side_filter {
            SideFilter::FrontOnly => {
                self.front_bvh
                    .query_aabb_leaves(aabb, |tris| visitor(Side::Front, tris));
            }
            SideFilter::BackOnly => {
                self.back_bvh
                    .query_aabb_leaves(aabb, |tris| visitor(Side::Back, tris));
            }
            SideFilter::Both => {
                self.front_bvh
                    .query_aabb_leaves(aabb, |tris| visitor(Side::Front, tris));
                self.back_bvh
                    .query_aabb_leaves(aabb, |tris| visitor(Side::Back, tris));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn raycast_internal(
        &self,
        origin: Point3,
        dir: Vec3,
        t_min: f64,
        t_max: f64,
        exact: bool,
        strict_min: bool,
        segment_end: Option<Point3>,
    ) -> (Option<DualWindingHit>, SlabTraversalStats) {
        if self.front_soup.triangles.is_empty()
            || !t_min.is_finite()
            || !t_max.is_finite()
            || t_min > t_max
            || !origin.x.is_finite()
            || !origin.y.is_finite()
            || !origin.z.is_finite()
            || !dir.x.is_finite()
            || !dir.y.is_finite()
            || !dir.z.is_finite()
            || (dir.x == 0.0 && dir.y == 0.0 && dir.z == 0.0)
        {
            return (None, SlabTraversalStats::default());
        }

        let (front_raw, front_stats) = if exact {
            let (h, s) = self.front_bvh.raycast_exact_internal(
                &self.front_soup,
                origin,
                dir,
                t_min,
                t_max,
                strict_min,
                segment_end,
                FrontFaceMode::FrontFacingOnly,
            );
            (h.map(|e| (e.t, e.tri_index)), s)
        } else {
            let (h, s) = self.front_bvh.raycast_woop_internal(
                &self.front_soup,
                origin,
                dir,
                t_max,
                strict_min,
                FrontFaceMode::FrontFacingOnly,
            );
            (h.map(|e| (e.t, e.tri_index)), s)
        };

        let back_t_max = front_raw.map_or(t_max, |(t, _)| t);
        let (back_raw, back_stats) = if exact {
            let (h, s) = self.back_bvh.raycast_exact_internal(
                &self.back_soup,
                origin,
                dir,
                t_min,
                back_t_max,
                strict_min,
                segment_end,
                FrontFaceMode::FrontFacingOnly,
            );
            (h.map(|e| (e.t, e.tri_index)), s)
        } else {
            let (h, s) = self.back_bvh.raycast_woop_internal(
                &self.back_soup,
                origin,
                dir,
                back_t_max,
                strict_min,
                FrontFaceMode::FrontFacingOnly,
            );
            (h.map(|e| (e.t, e.tri_index)), s)
        };

        let combined_stats = combine_stats(front_stats, back_stats);
        let winner = match (front_raw, back_raw) {
            (Some((tf, idf)), Some((tb, idb))) => {
                // Deterministic tie-breaking: strictly smaller `t`, then
                // `Side::Front` before `Side::Back`.
                if tb < tf {
                    Some((Side::Back, tb, idb))
                } else {
                    Some((Side::Front, tf, idf))
                }
            }
            (Some((tf, idf)), None) => Some((Side::Front, tf, idf)),
            (None, Some((tb, idb))) => Some((Side::Back, tb, idb)),
            (None, None) => None,
        };

        let hit = winner.map(|(side, t, tri_index)| {
            let soup = match side {
                Side::Front => &self.front_soup,
                Side::Back => &self.back_soup,
            };
            let [a, b, c] = soup.tri(tri_index as usize);
            let mut normal = scale_safe_triangle_normal(a, b, c);
            if normal.dot(dir) > 0.0 {
                normal = normal.scale(-1.0);
            }
            let source_tri_index = self.source_tri_indices[tri_index as usize];
            DualWindingHit {
                t,
                tri_index,
                source_tri_index,
                side,
                point: origin.offset(dir.scale(t)),
                normal,
            }
        });

        (hit, combined_stats)
    }
}

fn estimate_single_side_bvh_bytes(n: usize) -> usize {
    let max_nodes = 2usize.saturating_mul(n);
    let per_node = size_of::<BvhNode>().saturating_add(size_of::<Option<OrientedSlab>>());
    max_nodes
        .saturating_mul(per_node)
        .saturating_add(n.saturating_mul(size_of::<u32>()))
}

fn combine_stats(a: SlabTraversalStats, b: SlabTraversalStats) -> SlabTraversalStats {
    SlabTraversalStats {
        base: crate::sah_bvh::BvhTraversalStats {
            node_visits: a.base.node_visits + b.base.node_visits,
            leaf_visits: a.base.leaf_visits + b.base.leaf_visits,
            tri_tests: a.base.tri_tests + b.base.tri_tests,
            early_t_culls: a.base.early_t_culls + b.base.early_t_culls,
        },
        slab_culls: a.slab_culls + b.slab_culls,
    }
}

fn is_degenerate_triangle(a: Point3, b: Point3, c: Point3) -> bool {
    let ab = b.delta_from(a);
    let ac = c.delta_from(a);
    let max_ab = ab.x.abs().max(ab.y.abs()).max(ab.z.abs());
    let max_ac = ac.x.abs().max(ac.y.abs()).max(ac.z.abs());
    if !max_ab.is_finite() || !max_ac.is_finite() || max_ab <= 0.0 || max_ac <= 0.0 {
        return true;
    }
    let sab = Vec3::new(ab.x / max_ab, ab.y / max_ab, ab.z / max_ab);
    let sac = Vec3::new(ac.x / max_ac, ac.y / max_ac, ac.z / max_ac);
    let cx = sab.y * sac.z - sab.z * sac.y;
    let cy = sab.z * sac.x - sab.x * sac.z;
    let cz = sab.x * sac.y - sab.y * sac.x;
    let cross2 = cx * cx + cy * cy + cz * cz;
    !cross2.is_finite() || cross2 <= 1.0e-24
}

fn scale_safe_triangle_normal(a: Point3, b: Point3, c: Point3) -> Vec3 {
    let ab = b.delta_from(a);
    let ac = c.delta_from(a);
    let max_ab = ab.x.abs().max(ab.y.abs()).max(ab.z.abs()).max(1.0e-300);
    let max_ac = ac.x.abs().max(ac.y.abs()).max(ac.z.abs()).max(1.0e-300);
    let sab = Vec3::new(ab.x / max_ab, ab.y / max_ab, ab.z / max_ab);
    let sac = Vec3::new(ac.x / max_ac, ac.y / max_ac, ac.z / max_ac);
    let cx = sab.y * sac.z - sab.z * sac.y;
    let cy = sab.z * sac.x - sab.x * sac.z;
    let cz = sab.x * sac.y - sab.y * sac.x;
    let len = (cx * cx + cy * cy + cz * cz).sqrt();
    if len > 0.0 && len.is_finite() {
        Vec3::new(cx / len, cy / len, cz / len)
    } else {
        Vec3::new(0.0, 0.0, 1.0)
    }
}

fn count_edge_valences(soup: &Soup) -> (usize, usize, usize, usize) {
    let mut edges: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    for &[ia, ib, ic] in &soup.triangles {
        for (u, v) in [(ia, ib), (ib, ic), (ic, ia)] {
            let key = if u <= v { (u, v) } else { (v, u) };
            *edges.entry(key).or_insert(0) += 1;
        }
    }
    let mut max_val = 0usize;
    let mut boundary = 0usize;
    let mut interior = 0usize;
    let mut non_manifold = 0usize;
    for &count in edges.values() {
        if count > max_val {
            max_val = count;
        }
        match count {
            1 => boundary += 1,
            2 => interior += 1,
            _ => non_manifold += 1,
        }
    }
    (max_val, boundary, interior, non_manifold)
}
