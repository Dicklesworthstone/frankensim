//! KD-tree pruned anisotropic Voronoi pre-fracture, hierarchical padded-window
//! source subdivision, exact half-space mesh splitting/subtraction, shared-area
//! bond extraction, and cross-cell `Corners` vertex sharing (Layer: L2).
//!
//! Pure safe Rust (`#![deny(unsafe_code)]`), deterministic (`BTreeMap`/`BTreeSet`
//! only, `fs_rand` Philox RNG, `fs_math::det` transcendentals, `fs_ivl` exact
//! `orient2d`/`orient3d` predicates), budget-guarded, and cancellation-aware via
//! [`fs_exec::Cx`].
//!
//! # Key Guarantees
//! - **Volume conservation:** `|sum(V_i) - V_source| <= 1e-10 * V_source`
//!   (verified fail-closed before returning [`VoronoiCutResult`]).
//! - **Watertight manifold output:** Every emitted shard is closed, outward-oriented,
//!   positively-volumed, and passes [`HalfEdgeMesh::from_triangles`] +
//!   [`HalfEdgeMesh::check_invariants`].
//! - **Exact face provenance:** Surviving exterior triangles retain
//!   `source_face = Some(orig_tri_id)`; newly generated interior cut faces carry
//!   `source_face = None`.
//! - **Cross-cell `Corners` non-collapse:** Distinct pieces share bitwise-identical
//!   `Point3` coordinates across mating cut boundaries without ever merging two
//!   distinct vertices of the same piece or snapping coordinates to a grid.
//! - **Reusable half-space primitives:** [`split_mesh_by_plane`],
//!   [`clip_mesh_by_plane`], and [`subtract_convex_polyhedron`] handle non-convex
//!   and hollow closed meshes (multi-loop planar cross-sections with exact
//!   Eberly hole-to-outer-loop visibility bridging).

use core::cmp::Ordering;
use core::fmt;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

use fs_exec::Cx;
use fs_geom::{Aabb, Point3, Vec3};
use fs_ivl::{Sign, orient2d, orient3d};
use fs_math::det::{pow as det_pow, sin_cos as det_sin_cos, sqrt as det_sqrt};
use fs_math::eft::{two_prod, two_sum};
use fs_rand::StreamKey;

use crate::halfedge::{HalfEdgeMesh, MeshBuildError, NO_FACE};
use crate::polygon::{MAX_POLYGON_VERTICES, MAX_POLYGON_WORK, triangulate_polygon};
use crate::winding::Soup;

/// Minimum allowed Voronoi site count.
pub const MIN_VORONOI_SITES: usize = 2;
/// Hard maximum allowed Voronoi site count.
pub const MAX_VORONOI_SITES: usize = 50_000;
/// Default axial metric scale for [`FracturePattern::AnisotropicGrain`].
pub const DEFAULT_AXIAL_METRIC_SCALE: f64 = 0.14;
/// Default radial exponent for [`FracturePattern::ThroughPaneRadial`].
pub const DEFAULT_RADIAL_EXPONENT: f64 = 1.4;
/// Default fail-closed relative volume conservation tolerance (`1e-10`).
pub const VOLUME_CONSERVATION_REL_TOL: f64 = 1e-10;
/// Triangle count threshold above which internal BVH nodes apply padded window clips.
const WINDOW_SUBDIV_TRIANGLE_THRESHOLD: usize = 128;
/// Golden angle in radians: `pi * (3 - sqrt(5))`.
const GOLDEN_ANGLE_RAD: f64 = 2.399_963_229_728_653;
/// Stable `fs_rand::StreamKey` kernel identifier for Voronoi site sampling.
const VORONOI_STREAM_KERNEL_ID: u32 = 0x564F_5239; // "VOR9"

/// Principal Cartesian axis selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Axis {
    /// X axis (index 0).
    X,
    /// Y axis (index 1).
    Y,
    /// Z axis (index 2).
    Z,
}

impl Axis {
    /// Zero-based coordinate index (`0`, `1`, or `2`).
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::X => 0,
            Self::Y => 1,
            Self::Z => 2,
        }
    }

    /// The other two axes in cyclic right-handed order.
    #[must_use]
    pub const fn other_axes(self) -> (usize, usize) {
        match self {
            Self::X => (1, 2),
            Self::Y => (2, 0),
            Self::Z => (0, 1),
        }
    }
}

/// An oriented half-space plane keeping `{ p : dot(normal, p) >= offset }`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CutPlane {
    /// Unit normal pointing into the kept (positive) half-space.
    pub normal: Vec3,
    /// Signed offset such that `dot(normal, p) == offset` lies on the plane.
    pub offset: f64,
}

impl CutPlane {
    /// Construct from a point on the plane and a non-zero normal vector.
    ///
    /// # Errors
    /// Returns [`VoronoiCutError::InvalidPattern`] if `point` or `normal` is
    /// non-finite or `normal` has zero length.
    pub fn from_point_normal(point: Point3, normal: Vec3) -> Result<Self, VoronoiCutError> {
        if !point_is_finite(point) || !vec_is_finite(normal) {
            return Err(VoronoiCutError::InvalidPattern(
                "cut plane point or normal is non-finite",
            ));
        }
        let n2 = normal.dot(normal);
        if !(n2.is_finite() && n2 > 0.0) {
            return Err(VoronoiCutError::InvalidPattern(
                "cut plane normal must have finite positive length",
            ));
        }
        let inv = 1.0 / det_sqrt(n2);
        let unit = normal.scale(inv);
        let offset = unit.x * point.x + unit.y * point.y + unit.z * point.z;
        if !offset.is_finite() {
            return Err(VoronoiCutError::InvalidPattern(
                "cut plane offset overflowed finite f64 range",
            ));
        }
        Ok(Self {
            normal: unit,
            offset,
        })
    }

    /// Construct directly from an already-normalized normal and offset.
    #[must_use]
    pub const fn from_unit_normal_offset(normal: Vec3, offset: f64) -> Self {
        Self { normal, offset }
    }

    /// Fast floating-point signed distance `dot(normal, p) - offset`.
    #[must_use]
    #[inline]
    pub fn distance(&self, p: Point3) -> f64 {
        self.normal.x * p.x + self.normal.y * p.y + self.normal.z * p.z - self.offset
    }

    /// Error-free-transformation compensated signed distance `dot(normal, p) - offset`,
    /// preserving sign and mantissa accuracy even at large world translations (`1e9 m`).
    #[must_use]
    #[inline]
    pub fn distance_eft(&self, p: Point3) -> f64 {
        let (px, ex) = two_prod(self.normal.x, p.x);
        let (py, ey) = two_prod(self.normal.y, p.y);
        let (pz, ez) = two_prod(self.normal.z, p.z);
        // Exact 7-term expansion sum on the stack (zero heap allocation).
        let terms = [px, py, pz, -self.offset, ex, ey, ez];
        let mut exp = [0.0_f64; 8];
        let mut len = 0usize;
        for &term in &terms {
            if term == 0.0 {
                continue;
            }
            len = grow_expansion_small(&mut exp, len, term);
        }
        let mut sum = 0.0_f64;
        for &val in &exp[..len] {
            sum += val;
        }
        sum
    }

    /// Reverse the half-space orientation (`dot(-normal, p) >= -offset`).
    #[must_use]
    pub const fn flipped(&self) -> Self {
        Self {
            normal: Vec3::new(-self.normal.x, -self.normal.y, -self.normal.z),
            offset: -self.offset,
        }
    }

    /// Translate the plane by `+shift`.
    #[must_use]
    fn translated(&self, shift: Vec3) -> Self {
        Self {
            normal: self.normal,
            offset: self.offset + self.normal.dot(shift),
        }
    }
}

/// Site distribution and anisotropic metric tensor for Voronoi fracture.
#[derive(Debug, Clone, PartialEq)]
pub enum FracturePattern {
    /// Isotropic metric `[1, 1, 1]` with uniform deterministic Philox sites in
    /// the source AABB (concrete, stone, ceramic).
    Isotropic {
        /// Number of Voronoi sites (`2..=50_000`).
        site_count: usize,
    },
    /// Fiber-aligned anisotropic metric stretching cells into splinters along
    /// `stretch_axis` (wood, directional composites).
    AnisotropicGrain {
        /// Number of Voronoi sites (`2..=50_000`).
        site_count: usize,
        /// Fiber/grain direction along which cells elongate.
        stretch_axis: Axis,
        /// Positive metric scale along `stretch_axis` (default [`DEFAULT_AXIAL_METRIC_SCALE`]).
        axial_metric_scale: f64,
    },
    /// Zero metric along `thin_axis` (pure through-thickness cracks) with
    /// golden-angle phyllotaxis spiral sites concentrated around `impact_center`
    /// (glass, brittle plates).
    ThroughPaneRadial {
        /// Number of Voronoi sites (`2..=50_000`).
        site_count: usize,
        /// Axis perpendicular to the pane (`metric[thin_axis] = 0.0`).
        thin_axis: Axis,
        /// Radial concentration exponent (default [`DEFAULT_RADIAL_EXPONENT`]).
        radial_exponent: f64,
        /// Optional impact center in world coordinates; defaults to source AABB center.
        impact_center: Option<Point3>,
    },
    /// Caller-supplied explicit site coordinates and positive-semidefinite
    /// diagonal metric `[mx, my, mz]` (at least one axis strictly positive).
    ExplicitSites {
        /// Explicit site positions in world coordinates (`2..=50_000`).
        sites: Vec<Point3>,
        /// Diagonal metric tensor weights (`>= 0.0`, at least one `> 0.0`).
        metric: [f64; 3],
    },
}

impl FracturePattern {
    /// Convenience constructor for [`Self::AnisotropicGrain`] using
    /// [`DEFAULT_AXIAL_METRIC_SCALE`] (`0.14`).
    #[must_use]
    pub const fn anisotropic_grain_default(site_count: usize, stretch_axis: Axis) -> Self {
        Self::AnisotropicGrain {
            site_count,
            stretch_axis,
            axial_metric_scale: DEFAULT_AXIAL_METRIC_SCALE,
        }
    }

    /// Convenience constructor for [`Self::ThroughPaneRadial`] using
    /// [`DEFAULT_RADIAL_EXPONENT`] (`1.4`) centered on the source AABB.
    #[must_use]
    pub const fn through_pane_radial_default(site_count: usize, thin_axis: Axis) -> Self {
        Self::ThroughPaneRadial {
            site_count,
            thin_axis,
            radial_exponent: DEFAULT_RADIAL_EXPONENT,
            impact_center: None,
        }
    }
}

/// How to handle a Voronoi cell that intersects a non-convex source into
/// multiple disconnected manifold components.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DisconnectedPiecePolicy {
    /// Split disconnected components into separate canonical [`VoronoiPiece`]s
    /// (default; standard for hollow pipes, L-brackets, notched beams).
    SplitIntoSeparatePieces,
    /// Refuse with [`VoronoiCutError::DisconnectedShard`] when any cell splits
    /// into more than one connected component.
    Refuse,
}

/// Explicit resource budgets for [`voronoi_cut`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VoronoiCutBudget {
    /// Maximum admitted Voronoi sites (capped by [`MAX_VORONOI_SITES`]).
    pub max_sites: usize,
    /// Maximum cumulative vertices across all output pieces.
    pub max_output_vertices: usize,
    /// Maximum cumulative triangles across all output pieces.
    pub max_output_triangles: usize,
    /// Maximum estimated output bytes across pieces and bonds.
    pub max_bytes: usize,
}

impl Default for VoronoiCutBudget {
    fn default() -> Self {
        Self {
            max_sites: MAX_VORONOI_SITES,
            max_output_vertices: 2_000_000,
            max_output_triangles: 4_000_000,
            max_bytes: 256 * 1024 * 1024,
        }
    }
}

/// Configuration for [`voronoi_cut`] and [`voronoi_cut_tagged`].
#[derive(Debug, Clone, PartialEq)]
pub struct VoronoiCutConfig {
    /// Site pattern and anisotropic metric.
    pub pattern: FracturePattern,
    /// Deterministic Philox RNG seed (ignored for [`FracturePattern::ExplicitSites`],
    /// still recorded in [`VoronoiCutReceipt`]).
    pub seed: u64,
    /// Policy for disconnected shards inside one Voronoi cell.
    pub disconnected_policy: DisconnectedPiecePolicy,
    /// Explicit resource caps.
    pub budget: VoronoiCutBudget,
    /// Enable hierarchical padded-window source subdivision (default `true`).
    pub use_hierarchical_windows: bool,
}

impl VoronoiCutConfig {
    /// Construct a default configuration for a pattern and seed.
    #[must_use]
    pub fn new(pattern: FracturePattern, seed: u64) -> Self {
        Self {
            pattern,
            seed,
            disconnected_policy: DisconnectedPiecePolicy::SplitIntoSeparatePieces,
            budget: VoronoiCutBudget::default(),
            use_hierarchical_windows: true,
        }
    }
}

/// A triangle mesh carrying exact per-triangle source-face provenance.
#[derive(Debug, Clone, PartialEq)]
pub struct TaggedMesh {
    /// Vertex positions in world coordinates.
    pub positions: Vec<Point3>,
    /// Outward-oriented triangle vertex index triples.
    pub triangles: Vec<[u32; 3]>,
    /// Provenance parallel to `triangles`: `Some(orig_face)` for original
    /// exterior surface triangles (or clipped fragments thereof), `None` for
    /// newly created interior cut faces.
    pub source_face: Vec<Option<u32>>,
}

impl TaggedMesh {
    /// Lift a [`Soup`] into a [`TaggedMesh`], assigning triangle `i` provenance `Some(i as u32)`.
    #[must_use]
    pub fn from_soup(soup: &Soup) -> Self {
        let source_face = (0..soup.triangles.len())
            .map(|i| Some(i as u32))
            .collect();
        Self {
            positions: soup.positions.clone(),
            triangles: soup.triangles.clone(),
            source_face,
        }
    }

    /// Project to an untagged [`Soup`].
    #[must_use]
    pub fn to_soup(&self) -> Soup {
        Soup {
            positions: self.positions.clone(),
            triangles: self.triangles.clone(),
        }
    }

    /// Triangle count.
    #[must_use]
    pub fn num_triangles(&self) -> usize {
        self.triangles.len()
    }

    /// Axis-aligned bounding box of all referenced vertices, or `None` if empty.
    #[must_use]
    pub fn aabb(&self) -> Option<Aabb> {
        if self.triangles.is_empty() || self.positions.is_empty() {
            return None;
        }
        let mut min = Point3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut max = Point3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for tri in &self.triangles {
            for &vi in tri {
                let p = self.positions[vi as usize];
                min.x = min.x.min(p.x);
                min.y = min.y.min(p.y);
                min.z = min.z.min(p.z);
                max.x = max.x.max(p.x);
                max.y = max.y.max(p.y);
                max.z = max.z.max(p.z);
            }
        }
        Some(Aabb { min, max })
    }

    /// Signed enclosed volume and volume-weighted centroid, computed relative to
    /// the mesh AABB minimum with compensated summation for large-coordinate accuracy.
    #[must_use]
    pub fn volume_and_centroid(&self) -> (f64, Point3) {
        let Some(bounds) = self.aabb() else {
            return (0.0, Point3::new(0.0, 0.0, 0.0));
        };
        let origin = bounds.min;
        let mut vol6 = 0.0_f64;
        let mut vol6_c = 0.0_f64;
        let mut cx = 0.0_f64;
        let mut cx_c = 0.0_f64;
        let mut cy = 0.0_f64;
        let mut cy_c = 0.0_f64;
        let mut cz = 0.0_f64;
        let mut cz_c = 0.0_f64;
        for &[ia, ib, ic] in &self.triangles {
            let a = self.positions[ia as usize].delta_from(origin);
            let b = self.positions[ib as usize].delta_from(origin);
            let c = self.positions[ic as usize].delta_from(origin);
            let v6 = a.dot(cross(b, c));
            kahan_add(&mut vol6, &mut vol6_c, v6);
            kahan_add(&mut cx, &mut cx_c, v6 * (a.x + b.x + c.x));
            kahan_add(&mut cy, &mut cy_c, v6 * (a.y + b.y + c.y));
            kahan_add(&mut cz, &mut cz_c, v6 * (a.z + b.z + c.z));
        }
        let vol = vol6 / 6.0;
        if vol.abs() <= 0.0 {
            return (0.0, origin);
        }
        let inv = 1.0 / (4.0 * vol6);
        let centroid = Point3::new(origin.x + cx * inv, origin.y + cy * inv, origin.z + cz * inv);
        (vol, centroid)
    }

    /// Signed enclosed volume `[m^3]`.
    #[must_use]
    pub fn signed_volume(&self) -> f64 {
        self.volume_and_centroid().0
    }

    /// Total surface area across all triangles `[m^2]`.
    #[must_use]
    pub fn surface_area(&self) -> f64 {
        let mut sum = 0.0_f64;
        let mut comp = 0.0_f64;
        for &[ia, ib, ic] in &self.triangles {
            let area = tri_area(
                self.positions[ia as usize],
                self.positions[ib as usize],
                self.positions[ic as usize],
            );
            kahan_add(&mut sum, &mut comp, area);
        }
        sum
    }

    /// Surface area across exterior-provenance (`source_face.is_some()`) triangles `[m^2]`.
    #[must_use]
    pub fn exterior_surface_area(&self) -> f64 {
        let mut sum = 0.0_f64;
        let mut comp = 0.0_f64;
        for (idx, &[ia, ib, ic]) in self.triangles.iter().enumerate() {
            if self.source_face.get(idx).copied().flatten().is_some() {
                let area = tri_area(
                    self.positions[ia as usize],
                    self.positions[ib as usize],
                    self.positions[ic as usize],
                );
                kahan_add(&mut sum, &mut comp, area);
            }
        }
        sum
    }

    /// Partition into edge-connected manifold components with compacted vertex buffers.
    #[must_use]
    pub fn split_connected_components(&self) -> Vec<Self> {
        let n_tris = self.triangles.len();
        if n_tris == 0 {
            return Vec::new();
        }
        // Build undirected-edge -> incident faces adjacency deterministically.
        let mut edge_faces: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
        for (fi, &[a, b, c]) in self.triangles.iter().enumerate() {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let key = (u.min(v), u.max(v));
                edge_faces.entry(key).or_default().push(fi);
            }
        }
        let mut visited = vec![false; n_tris];
        let mut components = Vec::new();
        let mut queue = Vec::new();
        for start in 0..n_tris {
            if visited[start] {
                continue;
            }
            visited[start] = true;
            queue.clear();
            queue.push(start);
            let mut cursor = 0usize;
            while cursor < queue.len() {
                let f = queue[cursor];
                cursor += 1;
                let [a, b, c] = self.triangles[f];
                for (u, v) in [(a, b), (b, c), (c, a)] {
                    let key = (u.min(v), u.max(v));
                    if let Some(nbrs) = edge_faces.get(&key) {
                        for &nf in nbrs {
                            if !visited[nf] {
                                visited[nf] = true;
                                queue.push(nf);
                            }
                        }
                    }
                }
            }
            queue.sort_unstable();
            components.push(self.extract_face_subset(&queue));
        }
        components
    }

    fn extract_face_subset(&self, face_indices: &[usize]) -> Self {
        let mut remap = vec![u32::MAX; self.positions.len()];
        let mut positions = Vec::new();
        let mut triangles = Vec::with_capacity(face_indices.len());
        let mut source_face = Vec::with_capacity(face_indices.len());
        for &fi in face_indices {
            let tri = self.triangles[fi];
            let mut mapped = [0u32; 3];
            for k in 0..3 {
                let old = tri[k] as usize;
                let new_id = if remap[old] == u32::MAX {
                    let id = positions.len() as u32;
                    positions.push(self.positions[old]);
                    remap[old] = id;
                    id
                } else {
                    remap[old]
                };
                mapped[k] = new_id;
            }
            triangles.push(mapped);
            source_face.push(self.source_face[fi]);
        }
        Self {
            positions,
            triangles,
            source_face,
        }
    }

    fn translate(&mut self, shift: Vec3) {
        for p in &mut self.positions {
            *p = p.offset(shift);
        }
    }
}

/// One generated watertight Voronoi shard.
#[derive(Debug, Clone, PartialEq)]
pub struct VoronoiPiece {
    /// Canonical deterministic piece index (`0..pieces.len()`).
    pub piece_id: usize,
    /// Originating Voronoi site index (`0..sites.len()`).
    pub site_id: usize,
    /// Connected-component ordinal within `site_id`.
    pub component_id: usize,
    /// Watertight outward-oriented manifold shard mesh with exact `source_face` provenance.
    pub mesh: TaggedMesh,
    /// Positive signed volume `[m^3]`.
    pub volume_m3: f64,
    /// Volume-weighted centroid `[m]`.
    pub centroid_m: Point3,
}

/// Exact shared interior fracture bond between two neighboring pieces.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoronoiBond {
    /// Smaller piece index (`piece_a < piece_b`).
    pub piece_a: usize,
    /// Larger piece index (`piece_a < piece_b`).
    pub piece_b: usize,
    /// Exact shared interior cut area `[m^2]`.
    pub area_m2: f64,
    /// Area-weighted centroid of the shared bond interface `[m]`.
    pub anchor_m: Point3,
    /// Unit normal pointing from `piece_b` toward `piece_a` (inward to `piece_a`).
    pub normal: Vec3,
}

/// Evidence-bearing execution receipt for [`voronoi_cut`].
#[derive(Debug, Clone, PartialEq)]
pub struct VoronoiCutReceipt {
    /// Validated source mesh volume `[m^3]`.
    pub source_volume_m3: f64,
    /// Sum of emitted piece volumes `[m^3]`.
    pub total_piece_volume_m3: f64,
    /// Absolute volume closure residual `|sum(V_i) - V_source|` `[m^3]`.
    pub volume_abs_error_m3: f64,
    /// Relative volume closure residual `|sum(V_i) - V_source| / V_source`.
    pub volume_rel_error: f64,
    /// Source exterior surface area `[m^2]`.
    pub source_surface_area_m2: f64,
    /// Sum of exterior-provenance triangle areas across all pieces `[m^2]`.
    pub exterior_surface_area_m2: f64,
    /// Sum of unique shared bond interface areas `[m^2]`.
    pub total_bond_area_m2: f64,
    /// Number of admitted Voronoi sites.
    pub site_count: usize,
    /// Number of emitted non-empty manifold pieces.
    pub piece_count: usize,
    /// Number of emitted shared bonds.
    pub bond_count: usize,
    /// Cumulative output vertex count across all pieces.
    pub total_output_vertices: usize,
    /// Cumulative output triangle count across all pieces.
    pub total_output_triangles: usize,
    /// Number of cross-cell vertices unified to a bitwise-identical canonical `Corners` point.
    pub shared_corner_merges: usize,
    /// Number of padded AABB window clips performed during hierarchical subdivision.
    pub window_clips_performed: usize,
    /// Total polygon-face clip evaluations performed across window and leaf plane clips
    /// (excluding planes skipped in O(1) by the solid AABB fast path).
    pub clip_face_tests: usize,
    /// Deterministic Philox seed recorded from the configuration.
    pub seed: u64,
}

/// Full output of [`voronoi_cut`] / [`voronoi_cut_tagged`].
#[derive(Debug, Clone, PartialEq)]
pub struct VoronoiCutResult {
    /// Admitted Voronoi site positions in world coordinates.
    pub sites: Vec<Point3>,
    /// Diagonal metric tensor weights `[mx, my, mz]`.
    pub metric: [f64; 3],
    /// Generated watertight manifold shard pieces in canonical `(site_id, component_id)` order.
    pub pieces: Vec<VoronoiPiece>,
    /// Shared-area bonds in canonical `(piece_a, piece_b)` order.
    pub bonds: Vec<VoronoiBond>,
    /// Conservation and accounting receipt.
    pub receipt: VoronoiCutReceipt,
}

/// Structured teaching errors for Voronoi fracture and half-space mesh operations.
#[derive(Debug, Clone, PartialEq)]
pub enum VoronoiCutError {
    /// Source mesh is empty, non-finite, has out-of-range indices, or contains degenerate faces.
    InvalidMesh(&'static str),
    /// Source mesh failed manifold half-edge construction.
    NonManifoldSource(MeshBuildError),
    /// Source mesh has open boundary half-edges.
    OpenSource {
        /// Number of boundary (`NO_FACE`) half-edges detected.
        boundary_half_edges: usize,
    },
    /// Source mesh contains multiple disconnected shells.
    DisconnectedSource {
        /// Number of connected triangle components found.
        component_count: usize,
    },
    /// Source mesh has non-positive or non-finite enclosed volume.
    NonPositiveVolume {
        /// Measured signed volume `[m^3]`.
        signed_volume: f64,
    },
    /// Site count outside admitted `[min, max]` bounds.
    InvalidSiteCount {
        /// Requested site count.
        count: usize,
        /// Minimum allowed.
        min: usize,
        /// Maximum allowed.
        max: usize,
    },
    /// Invalid fracture pattern parameter or cut plane.
    InvalidPattern(&'static str),
    /// Two explicit sites coincide under the active metric tensor.
    DuplicateMetricSites {
        /// First site index.
        first: usize,
        /// Second site index.
        second: usize,
    },
    /// A Voronoi cell split into multiple disconnected components under [`DisconnectedPiecePolicy::Refuse`].
    DisconnectedShard {
        /// Site index that produced disconnected pieces.
        site_id: usize,
        /// Component count produced.
        component_count: usize,
    },
    /// Resource cap in [`VoronoiCutBudget`] exceeded.
    BudgetExceeded {
        /// Name of exceeded resource.
        resource: &'static str,
        /// Configured limit.
        limit: usize,
        /// Observed or required value.
        observed: usize,
    },
    /// Output shard volume sum failed fail-closed conservation audit.
    VolumeConservationFailed {
        /// Relative closure error `|sum(V_i) - V_source| / V_source`.
        rel_error: f64,
        /// Required upper bound.
        limit: f64,
    },
    /// Planar cap polygon tracing or triangulation refused degenerate/ambiguous geometry.
    TriangulationFailed(&'static str),
    /// Cooperative cancellation observed via [`Cx::checkpoint`].
    Cancelled,
}

impl fmt::Display for VoronoiCutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMesh(msg) => write!(f, "voronoi_cut refused invalid mesh: {msg}"),
            Self::NonManifoldSource(err) => {
                write!(f, "voronoi_cut refused non-manifold source mesh: {err}")
            }
            Self::OpenSource {
                boundary_half_edges,
            } => write!(
                f,
                "voronoi_cut refused open source mesh with {boundary_half_edges} boundary half-edges"
            ),
            Self::DisconnectedSource { component_count } => write!(
                f,
                "voronoi_cut refused disconnected source mesh ({component_count} components; expected 1)"
            ),
            Self::NonPositiveVolume { signed_volume } => write!(
                f,
                "voronoi_cut refused source mesh with non-positive signed volume ({signed_volume:e} m^3)"
            ),
            Self::InvalidSiteCount { count, min, max } => write!(
                f,
                "voronoi_cut refused site count {count} outside [{min}, {max}]"
            ),
            Self::InvalidPattern(msg) => write!(f, "voronoi_cut refused invalid pattern: {msg}"),
            Self::DuplicateMetricSites { first, second } => write!(
                f,
                "voronoi_cut refused coincident sites ({first}, {second}) under active metric"
            ),
            Self::DisconnectedShard {
                site_id,
                component_count,
            } => write!(
                f,
                "voronoi_cut refused disconnected shard at site {site_id} ({component_count} components)"
            ),
            Self::BudgetExceeded {
                resource,
                limit,
                observed,
            } => write!(
                f,
                "voronoi_cut budget exceeded for {resource}: observed {observed} > limit {limit}"
            ),
            Self::VolumeConservationFailed { rel_error, limit } => write!(
                f,
                "voronoi_cut volume conservation failed: relative error {rel_error:e} > {limit:e}"
            ),
            Self::TriangulationFailed(msg) => {
                write!(f, "voronoi_cut planar cap triangulation failed: {msg}")
            }
            Self::Cancelled => f.write_str("voronoi_cut cancelled via execution context"),
        }
    }
}

impl core::error::Error for VoronoiCutError {}

#[inline]
fn check_cx(cx: &Cx<'_>) -> Result<(), VoronoiCutError> {
    cx.checkpoint().map_err(|_| VoronoiCutError::Cancelled)
}

// ---------------------------------------------------------------------------
// Section 1: Anisotropic Metric-Space Sites & Balanced Median-Split KD-Tree
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum KdKind {
    Leaf { site_idx: usize },
    Internal { left: usize, right: usize },
}

#[derive(Debug, Clone)]
struct KdNode {
    /// Bounding box in metric-scaled coordinates `site * metric`.
    metric_aabb: Aabb,
    /// Bounding box in world/local coordinates of the union of clipped Voronoi cells.
    cell_aabb: Aabb,
    kind: KdKind,
}

/// Generated Voronoi sites together with their balanced median-split KD-tree
/// in anisotropic metric space `points[i] * metric`.
#[derive(Debug, Clone)]
pub struct VoronoiSites {
    sites: Vec<Point3>,
    scaled: Vec<Point3>,
    metric: [f64; 3],
    nodes: Vec<KdNode>,
    root: usize,
}

impl VoronoiSites {
    /// Generate deterministic Voronoi sites and build their balanced median-split KD-tree.
    ///
    /// # Errors
    /// Refuses invalid site counts, non-finite parameters, duplicate metric-projected
    /// explicit sites, budget exhaustion, or cancellation.
    pub fn generate(
        source_aabb: Aabb,
        pattern: &FracturePattern,
        seed: u64,
        budget: &VoronoiCutBudget,
        cx: &Cx<'_>,
    ) -> Result<Self, VoronoiCutError> {
        check_cx(cx)?;
        if !point_is_finite(source_aabb.min) || !point_is_finite(source_aabb.max) {
            return Err(VoronoiCutError::InvalidMesh(
                "source AABB contains non-finite bounds",
            ));
        }
        let span = source_aabb.max.delta_from(source_aabb.min);
        let center = Point3::new(
            0.5 * (source_aabb.min.x + source_aabb.max.x),
            0.5 * (source_aabb.min.y + source_aabb.max.y),
            0.5 * (source_aabb.min.z + source_aabb.max.z),
        );

        let max_allowed = budget.max_sites.min(MAX_VORONOI_SITES);
        let (sites, metric, strict_unique) = match pattern {
            FracturePattern::Isotropic { site_count } => {
                validate_site_count(*site_count, budget.max_sites, max_allowed)?;
                let mut stream = StreamKey {
                    seed,
                    kernel: VORONOI_STREAM_KERNEL_ID,
                    tile: 0,
                }
                .stream();
                let mut sites = Vec::with_capacity(*site_count);
                for _ in 0..*site_count {
                    check_cx(cx)?;
                    let u0 = stream.next_f64();
                    let u1 = stream.next_f64();
                    let u2 = stream.next_f64();
                    sites.push(Point3::new(
                        source_aabb.min.x + u0 * span.x,
                        source_aabb.min.y + u1 * span.y,
                        source_aabb.min.z + u2 * span.z,
                    ));
                }
                (sites, [1.0, 1.0, 1.0], false)
            }
            FracturePattern::AnisotropicGrain {
                site_count,
                stretch_axis,
                axial_metric_scale,
            } => {
                validate_site_count(*site_count, budget.max_sites, max_allowed)?;
                if !(axial_metric_scale.is_finite() && *axial_metric_scale > 0.0) {
                    return Err(VoronoiCutError::InvalidPattern(
                        "axial_metric_scale must be finite and strictly positive",
                    ));
                }
                let mut metric = [1.0, 1.0, 1.0];
                metric[stretch_axis.index()] = *axial_metric_scale;
                let mut stream = StreamKey {
                    seed,
                    kernel: VORONOI_STREAM_KERNEL_ID,
                    tile: 1,
                }
                .stream();
                let mut sites = Vec::with_capacity(*site_count);
                for _ in 0..*site_count {
                    check_cx(cx)?;
                    let u0 = stream.next_f64();
                    let u1 = stream.next_f64();
                    let u2 = stream.next_f64();
                    sites.push(Point3::new(
                        source_aabb.min.x + u0 * span.x,
                        source_aabb.min.y + u1 * span.y,
                        source_aabb.min.z + u2 * span.z,
                    ));
                }
                (sites, metric, false)
            }
            FracturePattern::ThroughPaneRadial {
                site_count,
                thin_axis,
                radial_exponent,
                impact_center,
            } => {
                validate_site_count(*site_count, budget.max_sites, max_allowed)?;
                if !(radial_exponent.is_finite() && *radial_exponent > 0.0) {
                    return Err(VoronoiCutError::InvalidPattern(
                        "radial_exponent must be finite and strictly positive",
                    ));
                }
                let origin_pt = match *impact_center {
                    Some(c) => {
                        if !point_is_finite(c) {
                            return Err(VoronoiCutError::InvalidPattern(
                                "impact_center contains non-finite coordinates",
                            ));
                        }
                        c
                    }
                    None => center,
                };
                let mut metric = [1.0, 1.0, 1.0];
                let thin_idx = thin_axis.index();
                metric[thin_idx] = 0.0;
                let (u_ax, v_ax) = thin_axis.other_axes();
                let span_arr = [span.x, span.y, span.z];
                let origin_arr = [origin_pt.x, origin_pt.y, origin_pt.z];
                let mut stream = StreamKey {
                    seed,
                    kernel: VORONOI_STREAM_KERNEL_ID,
                    tile: 2,
                }
                .stream();
                let n_f = *site_count as f64;
                let mut sites = Vec::with_capacity(*site_count);
                for i in 0..*site_count {
                    check_cx(cx)?;
                    let u0 = stream.next_f64();
                    let u1 = stream.next_f64();
                    let theta = (i as f64) * GOLDEN_ANGLE_RAD + 0.4 * u0;
                    let frac = (i as f64 + u1) / n_f;
                    let r = if frac <= 0.0 {
                        0.0
                    } else {
                        0.49 * det_pow(frac, *radial_exponent)
                    };
                    let (sin_t, cos_t) = det_sin_cos(theta);
                    let mut c = origin_arr;
                    c[u_ax] = origin_arr[u_ax] + r * span_arr[u_ax] * cos_t;
                    c[v_ax] = origin_arr[v_ax] + r * span_arr[v_ax] * sin_t;
                    sites.push(Point3::new(c[0], c[1], c[2]));
                }
                (sites, metric, false)
            }
            FracturePattern::ExplicitSites { sites, metric } => {
                validate_site_count(sites.len(), budget.max_sites, max_allowed)?;
                for &m in metric {
                    if !(m.is_finite() && m >= 0.0) {
                        return Err(VoronoiCutError::InvalidPattern(
                            "explicit metric components must be finite and non-negative",
                        ));
                    }
                }
                if metric[0] == 0.0 && metric[1] == 0.0 && metric[2] == 0.0 {
                    return Err(VoronoiCutError::InvalidPattern(
                        "explicit metric must have at least one strictly positive axis",
                    ));
                }
                for &p in sites {
                    if !point_is_finite(p) {
                        return Err(VoronoiCutError::InvalidPattern(
                            "explicit site contains non-finite coordinates",
                        ));
                    }
                }
                (sites.clone(), *metric, true)
            }
        };

        Self::from_raw_sites(sites, metric, strict_unique, cx)
    }

    fn from_raw_sites(
        sites: Vec<Point3>,
        metric: [f64; 3],
        refuse_duplicates: bool,
        cx: &Cx<'_>,
    ) -> Result<Self, VoronoiCutError> {
        let scaled: Vec<Point3> = sites
            .iter()
            .map(|&p| Point3::new(p.x * metric[0], p.y * metric[1], p.z * metric[2]))
            .collect();

        if refuse_duplicates {
            let mut order: Vec<usize> = (0..scaled.len()).collect();
            order.sort_by(|&a, &b| cmp_point_lex(scaled[a], scaled[b]).then_with(|| a.cmp(&b)));
            for pair in order.windows(2) {
                let (i, j) = (pair[0], pair[1]);
                let raw = bisector_raw(sites[i], sites[j], metric);
                if raw.dot(raw) == 0.0 {
                    return Err(VoronoiCutError::DuplicateMetricSites {
                        first: i.min(j),
                        second: i.max(j),
                    });
                }
            }
        }

        let mut indices: Vec<usize> = (0..sites.len()).collect();
        let mut nodes = Vec::with_capacity(sites.len().saturating_mul(2));
        let root = build_kd_recursive(&scaled, &mut indices, &mut nodes, cx)?;
        Ok(Self {
            sites,
            scaled,
            metric,
            nodes,
            root,
        })
    }

    /// World-space Voronoi site positions.
    #[must_use]
    pub fn sites(&self) -> &[Point3] {
        &self.sites
    }

    /// Active diagonal metric tensor `[mx, my, mz]`.
    #[must_use]
    pub const fn metric(&self) -> [f64; 3] {
        self.metric
    }

    /// Number of sites.
    #[must_use]
    pub fn len(&self) -> usize {
        self.sites.len()
    }

    /// Whether the site set is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.sites.is_empty()
    }

    fn populate_cell_aabbs(&mut self, cell_aabbs: &[Option<Aabb>]) {
        self.populate_cell_aabbs_rec(self.root, cell_aabbs);
    }

    fn populate_cell_aabbs_rec(&mut self, node_idx: usize, cell_aabbs: &[Option<Aabb>]) -> Option<Aabb> {
        let kind = self.nodes[node_idx].kind.clone();
        let bounds = match kind {
            KdKind::Leaf { site_idx } => cell_aabbs[site_idx],
            KdKind::Internal { left, right } => {
                let lb = self.populate_cell_aabbs_rec(left, cell_aabbs);
                let rb = self.populate_cell_aabbs_rec(right, cell_aabbs);
                match (lb, rb) {
                    (Some(a), Some(b)) => Some(a.union(&b)),
                    (Some(a), None) => Some(a),
                    (None, Some(b)) => Some(b),
                    (None, None) => None,
                }
            }
        };
        self.nodes[node_idx].cell_aabb = bounds.unwrap_or(Aabb {
            min: Point3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY),
            max: Point3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
        });
        bounds
    }
}

fn validate_site_count(
    count: usize,
    budget_max: usize,
    hard_max: usize,
) -> Result<(), VoronoiCutError> {
    if count < MIN_VORONOI_SITES {
        return Err(VoronoiCutError::InvalidSiteCount {
            count,
            min: MIN_VORONOI_SITES,
            max: hard_max,
        });
    }
    if count > budget_max {
        return Err(VoronoiCutError::BudgetExceeded {
            resource: "max_sites",
            limit: budget_max,
            observed: count,
        });
    }
    if count > MAX_VORONOI_SITES {
        return Err(VoronoiCutError::InvalidSiteCount {
            count,
            min: MIN_VORONOI_SITES,
            max: MAX_VORONOI_SITES,
        });
    }
    Ok(())
}

fn build_kd_recursive(
    scaled: &[Point3],
    indices: &mut [usize],
    nodes: &mut Vec<KdNode>,
    cx: &Cx<'_>,
) -> Result<usize, VoronoiCutError> {
    check_cx(cx)?;
    let empty_cell_aabb = Aabb {
        min: Point3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY),
        max: Point3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
    };
    if indices.len() == 1 {
        let s = indices[0];
        let p = scaled[s];
        let id = nodes.len();
        nodes.push(KdNode {
            metric_aabb: Aabb { min: p, max: p },
            cell_aabb: empty_cell_aabb,
            kind: KdKind::Leaf { site_idx: s },
        });
        return Ok(id);
    }

    let mut min = Point3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut max = Point3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for &s in indices.iter() {
        let p = scaled[s];
        min.x = min.x.min(p.x);
        min.y = min.y.min(p.y);
        min.z = min.z.min(p.z);
        max.x = max.x.max(p.x);
        max.y = max.y.max(p.y);
        max.z = max.z.max(p.z);
    }
    let metric_aabb = Aabb { min, max };
    let extent = [max.x - min.x, max.y - min.y, max.z - min.z];
    let mut split_axis = 0usize;
    if extent[1] > extent[split_axis] {
        split_axis = 1;
    }
    if extent[2] > extent[split_axis] {
        split_axis = 2;
    }

    let mid = indices.len() / 2;
    indices.select_nth_unstable_by(mid, |&a, &b| {
        point_coord(scaled[a], split_axis)
            .total_cmp(&point_coord(scaled[b], split_axis))
            .then_with(|| a.cmp(&b))
    });
    let (left_slice, right_slice) = indices.split_at_mut(mid);
    let left = build_kd_recursive(scaled, left_slice, nodes, cx)?;
    let right = build_kd_recursive(scaled, right_slice, nodes, cx)?;
    let id = nodes.len();
    nodes.push(KdNode {
        metric_aabb,
        cell_aabb: empty_cell_aabb,
        kind: KdKind::Internal { left, right },
    });
    Ok(id)
}

// ---------------------------------------------------------------------------
// Section 2: Nearest-Neighbor Pruned Convex Voronoi Cell Construction
// ---------------------------------------------------------------------------

/// An active Voronoi bisector cutting plane recorded on a convex cell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActiveCutPlane {
    /// Neighboring Voronoi site index.
    pub neighbor: usize,
    /// Inward-pointing bisector plane (`dot(normal, x) >= offset` is cell `site_idx`).
    pub plane: CutPlane,
}

/// A single convex Voronoi cell clipped against the enclosing envelope.
#[derive(Debug, Clone)]
pub struct ConvexCell {
    /// Site index owning this cell.
    pub site_idx: usize,
    /// Clipped convex cell vertices.
    pub vertices: Vec<Point3>,
    /// Axis-aligned bounding box of the clipped convex cell.
    pub bounds: Aabb,
    /// Active surviving Voronoi bisector planes (excluding outer box faces).
    pub cut_planes: Vec<ActiveCutPlane>,
    /// Maximum squared metric distance from `sites[site_idx]` to any cell vertex.
    pub max_vertex_radius_sq: f64,
}

#[derive(Debug, Clone)]
struct ConvexFace {
    verts: Vec<u32>,
    neighbor: Option<usize>,
    plane: CutPlane,
}

#[derive(Debug, Clone)]
struct ConvexPolyhedron {
    verts: Vec<Point3>,
    faces: Vec<ConvexFace>,
}

impl ConvexPolyhedron {
    fn from_aabb(aabb: Aabb) -> Self {
        let (x0, y0, z0) = (aabb.min.x, aabb.min.y, aabb.min.z);
        let (x1, y1, z1) = (aabb.max.x, aabb.max.y, aabb.max.z);
        let verts = vec![
            Point3::new(x0, y0, z0), // 0
            Point3::new(x1, y0, z0), // 1
            Point3::new(x1, y1, z0), // 2
            Point3::new(x0, y1, z0), // 3
            Point3::new(x0, y0, z1), // 4
            Point3::new(x1, y0, z1), // 5
            Point3::new(x1, y1, z1), // 6
            Point3::new(x0, y1, z1), // 7
        ];
        // Each face's plane normal points INWARD into the box; face vertices wind
        // CCW viewed from OUTSIDE (outward normal = -plane.normal).
        let faces = vec![
            ConvexFace {
                verts: vec![0, 3, 2, 1], // -z face, inward +z
                neighbor: None,
                plane: CutPlane::from_unit_normal_offset(Vec3::new(0.0, 0.0, 1.0), z0),
            },
            ConvexFace {
                verts: vec![4, 5, 6, 7], // +z face, inward -z
                neighbor: None,
                plane: CutPlane::from_unit_normal_offset(Vec3::new(0.0, 0.0, -1.0), -z1),
            },
            ConvexFace {
                verts: vec![0, 1, 5, 4], // -y face, inward +y
                neighbor: None,
                plane: CutPlane::from_unit_normal_offset(Vec3::new(0.0, 1.0, 0.0), y0),
            },
            ConvexFace {
                verts: vec![3, 7, 6, 2], // +y face, inward -y
                neighbor: None,
                plane: CutPlane::from_unit_normal_offset(Vec3::new(0.0, -1.0, 0.0), -y1),
            },
            ConvexFace {
                verts: vec![0, 4, 7, 3], // -x face, inward +x
                neighbor: None,
                plane: CutPlane::from_unit_normal_offset(Vec3::new(1.0, 0.0, 0.0), x0),
            },
            ConvexFace {
                verts: vec![1, 2, 6, 5], // +x face, inward -x
                neighbor: None,
                plane: CutPlane::from_unit_normal_offset(Vec3::new(-1.0, 0.0, 0.0), -x1),
            },
        ];
        Self { verts, faces }
    }

    fn max_metric_radius_sq(&self, site_scaled: Point3, metric: [f64; 3]) -> f64 {
        let mut best = 0.0_f64;
        for &v in &self.verts {
            let dx = v.x * metric[0] - site_scaled.x;
            let dy = v.y * metric[1] - site_scaled.y;
            let dz = v.z * metric[2] - site_scaled.z;
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 > best {
                best = d2;
            }
        }
        best
    }

    fn aabb(&self) -> Option<Aabb> {
        if self.verts.is_empty() {
            return None;
        }
        let mut min = Point3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut max = Point3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for &v in &self.verts {
            min.x = min.x.min(v.x);
            min.y = min.y.min(v.y);
            min.z = min.z.min(v.z);
            max.x = max.x.max(v.x);
            max.y = max.y.max(v.y);
            max.z = max.z.max(v.z);
        }
        Some(Aabb { min, max })
    }

    /// Clip this convex polyhedron to keep `plane.distance(v) >= 0`.
    /// Returns `true` if the polyhedron was modified.
    #[allow(clippy::too_many_lines)]
    fn clip_by_plane(&mut self, plane: CutPlane, neighbor: Option<usize>, eps: f64) -> bool {
        if self.verts.is_empty() || self.faces.is_empty() {
            return false;
        }
        let dists: Vec<f64> = self
            .verts
            .iter()
            .map(|&v| plane.distance_eft(v))
            .collect();
        let mut min_d = f64::INFINITY;
        let mut max_d = f64::NEG_INFINITY;
        for &d in &dists {
            if d < min_d {
                min_d = d;
            }
            if d > max_d {
                max_d = d;
            }
        }
        // Spec: only clip when some vertex violates `plane.distance(v) < -0.01 * eps`.
        if min_d >= -0.01 * eps {
            return false;
        }
        if max_d <= 0.01 * eps {
            self.verts.clear();
            self.faces.clear();
            return true;
        }

        let snap = (eps * 1e-4).max(1e-14);
        let mut signs: Vec<i8> = dists
            .iter()
            .map(|&d| {
                if d > snap {
                    1
                } else if d < -snap {
                    -1
                } else {
                    0
                }
            })
            .collect();

        let mut new_verts = self.verts.clone();
        let mut edge_cut: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        let mut new_faces: Vec<ConvexFace> = Vec::with_capacity(self.faces.len() + 1);
        // Directed edges lying on the clip plane from surviving faces:
        // reversed direction closes the new cap face CCW from outside (-plane.normal).
        let mut cap_segments: Vec<(u32, u32)> = Vec::new();

        for face in &self.faces {
            let m = face.verts.len();
            if m < 3 {
                continue;
            }
            let mut has_pos = false;
            let mut has_neg = false;
            for &vi in &face.verts {
                let s = signs[vi as usize];
                if s > 0 {
                    has_pos = true;
                } else if s < 0 {
                    has_neg = true;
                }
            }
            if !has_pos {
                // Entirely on negative or coplanar-only side (if all 0, outward normal check).
                if has_neg {
                    continue;
                }
                // All vertices on plane: keep only if face outward normal aligns with -plane.normal.
                if face.plane.normal.dot(plane.normal) > 0.0 {
                    new_faces.push(face.clone());
                }
                continue;
            }
            if !has_neg {
                // Entirely on positive/on side: keep face unchanged, collect any `On-On` boundary edge.
                for k in 0..m {
                    let a = face.verts[k];
                    let b = face.verts[(k + 1) % m];
                    if signs[a as usize] == 0 && signs[b as usize] == 0 {
                        cap_segments.push((b, a));
                    }
                }
                new_faces.push(face.clone());
                continue;
            }

            // Straddling face: clip polygon against `plane.distance >= 0`.
            let mut clipped: Vec<u32> = Vec::with_capacity(m + 2);
            for k in 0..m {
                let a = face.verts[k];
                let b = face.verts[(k + 1) % m];
                let sa = signs[a as usize];
                let sb = signs[b as usize];
                if sa >= 0 && clipped.last().copied() != Some(a) {
                    clipped.push(a);
                }
                if (sa > 0 && sb < 0) || (sa < 0 && sb > 0) {
                    let key = (a.min(b), a.max(b));
                    let w = *edge_cut.entry(key).or_insert_with(|| {
                        let (lo, hi) = key;
                        let p_lo = new_verts[lo as usize];
                        let p_hi = new_verts[hi as usize];
                        let d_lo = dists[lo as usize];
                        let d_hi = dists[hi as usize];
                        let t = (d_lo / (d_lo - d_hi)).clamp(0.0, 1.0);
                        let p = lerp_point(p_lo, p_hi, t);
                        let idx = new_verts.len() as u32;
                        new_verts.push(p);
                        signs.push(0);
                        idx
                    });
                    if clipped.last().copied() != Some(w) {
                        clipped.push(w);
                    }
                }
            }
            while clipped.len() > 1 && clipped.first() == clipped.last() {
                clipped.pop();
            }
            if clipped.len() >= 3 {
                let cm = clipped.len();
                for k in 0..cm {
                    let a = clipped[k];
                    let b = clipped[(k + 1) % cm];
                    if signs[a as usize] == 0 && signs[b as usize] == 0 && a != b {
                        cap_segments.push((b, a));
                    }
                }
                new_faces.push(ConvexFace {
                    verts: clipped,
                    neighbor: face.neighbor,
                    plane: face.plane,
                });
            }
        }

        // Cancel any opposite segments (can arise from coplanar kept face) and assemble cap loop.
        let cap_cycle = assemble_convex_cap_cycle(&new_verts, &cap_segments, plane);
        if cap_cycle.len() >= 3 {
            new_faces.push(ConvexFace {
                verts: cap_cycle,
                neighbor,
                plane,
            });
        }

        // Compact vertices to keep only active indices.
        let mut remap = vec![u32::MAX; new_verts.len()];
        let mut compact_verts = Vec::new();
        for face in &mut new_faces {
            for vi in &mut face.verts {
                let old = *vi as usize;
                let id = if remap[old] == u32::MAX {
                    let next = compact_verts.len() as u32;
                    compact_verts.push(new_verts[old]);
                    remap[old] = next;
                    next
                } else {
                    remap[old]
                };
                *vi = id;
            }
        }
        self.verts = compact_verts;
        self.faces = new_faces;
        true
    }
}

fn assemble_convex_cap_cycle(
    verts: &[Point3],
    segments: &[(u32, u32)],
    plane: CutPlane,
) -> Vec<u32> {
    if segments.len() < 3 {
        return Vec::new();
    }
    let mut active: BTreeSet<(u32, u32)> = BTreeSet::new();
    for &(u, v) in segments {
        if u == v {
            continue;
        }
        if !active.remove(&(v, u)) {
            active.insert((u, v));
        }
    }
    if active.len() < 3 {
        return Vec::new();
    }
    let mut next_of: BTreeMap<u32, u32> = BTreeMap::new();
    for &(u, v) in &active {
        next_of.insert(u, v);
    }
    if let Some(&start) = next_of.keys().next() {
        let mut cycle = Vec::with_capacity(next_of.len());
        let mut cur = start;
        let limit = next_of.len() + 1;
        for _ in 0..limit {
            cycle.push(cur);
            let Some(&nxt) = next_of.get(&cur) else {
                cycle.clear();
                break;
            };
            cur = nxt;
            if cur == start {
                break;
            }
        }
        if cycle.len() == next_of.len() && cycle.len() >= 3 {
            return cycle;
        }
    }
    // Geometric fallback for rare floating-point edge-order gaps on convex cap:
    // sort unique cap vertices strictly by CCW angle around centroid in plane basis.
    let mut uniq: BTreeSet<u32> = BTreeSet::new();
    for &(u, v) in &active {
        uniq.insert(u);
        uniq.insert(v);
    }
    let mut ids: Vec<u32> = uniq.into_iter().collect();
    if ids.len() < 3 {
        return Vec::new();
    }
    let cap_normal = Vec3::new(-plane.normal.x, -plane.normal.y, -plane.normal.z);
    let (e1, e2) = orthonormal_basis(cap_normal);
    let mut cx = 0.0;
    let mut cy = 0.0;
    let mut cz = 0.0;
    for &id in &ids {
        let p = verts[id as usize];
        cx += p.x;
        cy += p.y;
        cz += p.z;
    }
    let inv = 1.0 / (ids.len() as f64);
    let center = Point3::new(cx * inv, cy * inv, cz * inv);
    ids.sort_by(|&a, &b| {
        let da = verts[a as usize].delta_from(center);
        let db = verts[b as usize].delta_from(center);
        let pa = [da.dot(e1), da.dot(e2)];
        let pb = [db.dot(e1), db.dot(e2)];
        cmp_ccw_angle(pa, pb).then_with(|| a.cmp(&b))
    });
    ids
}

#[derive(Debug, Clone, Copy)]
struct HeapItem {
    dist_sq: f64,
    node_idx: usize,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.dist_sq.to_bits() == other.dist_sq.to_bits() && self.node_idx == other.node_idx
    }
}
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap by `(dist_sq, node_idx)`.
        other
            .dist_sq
            .total_cmp(&self.dist_sq)
            .then_with(|| other.node_idx.cmp(&self.node_idx))
    }
}

/// Construct the exact metric-space Voronoi cell for `site_idx` inside `envelope`
/// using KD-tree best-first nearest-neighbor search with exact `4 * R_max^2` pruning.
///
/// # Errors
/// Returns [`VoronoiCutError::Cancelled`] on cancellation or
/// [`VoronoiCutError::InvalidPattern`] if `site_idx >= sites.len()`.
pub fn build_voronoi_cell(
    sites: &VoronoiSites,
    site_idx: usize,
    envelope: Aabb,
    eps: f64,
    cx: &Cx<'_>,
) -> Result<ConvexCell, VoronoiCutError> {
    check_cx(cx)?;
    if site_idx >= sites.len() {
        return Err(VoronoiCutError::InvalidPattern("site_idx out of range"));
    }
    let metric = sites.metric;
    let si_scaled = sites.scaled[site_idx];

    let mut poly = ConvexPolyhedron::from_aabb(envelope);
    let mut max_r2 = poly.max_metric_radius_sq(si_scaled, metric);

    let mut heap = BinaryHeap::new();
    let root_d2 = point_aabb_dist_sq(si_scaled, &sites.nodes[sites.root].metric_aabb);
    heap.push(HeapItem {
        dist_sq: root_d2,
        node_idx: sites.root,
    });

    while let Some(item) = heap.pop() {
        check_cx(cx)?;
        // Exact pruning termination with tiny FP guard: any site beyond 2*R_max
        // in metric distance cannot have a bisector intersecting this convex cell.
        if item.dist_sq > (4.0 + 1e-6) * max_r2 {
            break;
        }
        let node = &sites.nodes[item.node_idx];
        match node.kind {
            KdKind::Leaf { site_idx: j } => {
                if j == site_idx {
                    continue;
                }
                let (lo, hi) = if site_idx < j {
                    (site_idx, j)
                } else {
                    (j, site_idx)
                };
                let s_lo = sites.sites[lo];
                let s_hi = sites.sites[hi];
                let raw = bisector_raw(s_lo, s_hi, metric);
                let n2 = raw.dot(raw);
                if !(n2.is_finite() && n2 > 0.0) {
                    // Coincident sites under degenerate metric: skip cleanly.
                    continue;
                }
                let normal = raw.scale(1.0 / det_sqrt(n2));
                let mid = Point3::new(
                    0.5 * (s_lo.x + s_hi.x),
                    0.5 * (s_lo.y + s_hi.y),
                    0.5 * (s_lo.z + s_hi.z),
                );
                let offset = normal.x * mid.x + normal.y * mid.y + normal.z * mid.z;
                let canon_plane = CutPlane::from_unit_normal_offset(normal, offset);
                let plane = if site_idx == lo {
                    canon_plane
                } else {
                    canon_plane.flipped()
                };
                if poly.clip_by_plane(plane, Some(j), eps) {
                    max_r2 = poly.max_metric_radius_sq(si_scaled, metric);
                    if poly.verts.is_empty() {
                        break;
                    }
                }
            }
            KdKind::Internal { left, right } => {
                let ld2 = point_aabb_dist_sq(si_scaled, &sites.nodes[left].metric_aabb);
                if ld2 <= (4.0 + 1e-6) * max_r2 {
                    heap.push(HeapItem {
                        dist_sq: ld2,
                        node_idx: left,
                    });
                }
                let rd2 = point_aabb_dist_sq(si_scaled, &sites.nodes[right].metric_aabb);
                if rd2 <= (4.0 + 1e-6) * max_r2 {
                    heap.push(HeapItem {
                        dist_sq: rd2,
                        node_idx: right,
                    });
                }
            }
        }
    }

    let mut cut_planes: Vec<ActiveCutPlane> = poly
        .faces
        .iter()
        .filter_map(|face| {
            face.neighbor.map(|neighbor| ActiveCutPlane {
                neighbor,
                plane: face.plane,
            })
        })
        .collect();
    // Deterministic ordering by neighbor site index.
    cut_planes.sort_by_key(|cp| cp.neighbor);

    let bounds = poly.aabb().unwrap_or(envelope);
    Ok(ConvexCell {
        site_idx,
        vertices: poly.verts,
        bounds,
        cut_planes,
        max_vertex_radius_sq: max_r2,
    })
}

// ---------------------------------------------------------------------------
// Section 3: Exact Pure-Rust Half-Space Mesh Splitter & Convex Subtraction
// ---------------------------------------------------------------------------

/// Split a closed outward-oriented manifold [`TaggedMesh`] by `plane` into
/// `(pos_half, neg_half)`:
/// - `pos_half` retains `{ p : dot(plane.normal, p) >= plane.offset }`
/// - `neg_half` retains `{ p : dot(plane.normal, p) <= plane.offset }`
///
/// Surviving original exterior triangles preserve `source_face`; newly created
/// planar cap triangles receive `source_face = None`. Non-convex and hollow
/// cross-sections (multiple loops and holes) are bridged deterministically with
/// exact [`fs_ivl::orient2d`] predicates before triangulation.
///
/// # Errors
/// Returns [`VoronoiCutError::Cancelled`] on cancellation or
/// [`VoronoiCutError::InvalidPattern`] / [`VoronoiCutError::TriangulationFailed`]
/// on non-finite planes or degenerate cross-sections.
pub fn split_mesh_by_plane(
    mesh: &TaggedMesh,
    plane: CutPlane,
    cx: &Cx<'_>,
) -> Result<(Option<TaggedMesh>, Option<TaggedMesh>), VoronoiCutError> {
    check_cx(cx)?;
    validate_cut_plane(plane)?;
    let (pos, neg) = split_mesh_internal(mesh, None, plane, true, true, cx)?;
    Ok((pos.map(|(m, _)| m), neg.map(|(m, _)| m)))
}

/// Clip a closed outward-oriented manifold [`TaggedMesh`] to the positive
/// half-space `{ p : dot(plane.normal, p) >= plane.offset }`.
///
/// # Errors
/// Returns [`VoronoiCutError`] on cancellation, invalid plane, or triangulation failure.
pub fn clip_mesh_by_plane(
    mesh: &TaggedMesh,
    plane: CutPlane,
    cx: &Cx<'_>,
) -> Result<Option<TaggedMesh>, VoronoiCutError> {
    check_cx(cx)?;
    validate_cut_plane(plane)?;
    let (pos, _) = split_mesh_internal(mesh, None, plane, true, false, cx)?;
    Ok(pos.map(|(m, _)| m))
}

/// Subtract a convex polyhedron `K = ⋂ { dot(p.normal, x) <= p.offset }` (defined
/// by its **outward-pointing** face planes `outward_planes`) from a closed
/// outward-oriented manifold mesh `mesh`, returning:
/// - `inside_core`: `mesh ∩ K` (`None` if disjoint), and
/// - `outside_components`: connected watertight manifold components partitioning
///   `mesh \ K` (with open concave crater walls exact-matched to `inside_core`
///   and zero T-junctions!).
///
/// Built purely by sequential peeling via [`split_mesh_by_plane`]: each plane
/// `P_k` peels `inside` into `(outside_k, inside_next)`, retaining exterior
/// `mesh` faces from every `outside_k`, flipping the crater-wall cap faces of
/// `inside_core`, and resolving collinear rim T-junctions conformally.
///
/// # Errors
/// Returns [`VoronoiCutError`] on invalid planes, cancellation, or triangulation failure.
pub fn subtract_convex_polyhedron(
    mesh: &TaggedMesh,
    outward_planes: &[CutPlane],
    cx: &Cx<'_>,
) -> Result<(Option<TaggedMesh>, Vec<TaggedMesh>), VoronoiCutError> {
    check_cx(cx)?;
    if mesh.triangles.is_empty() {
        return Ok((None, Vec::new()));
    }
    if outward_planes.is_empty() {
        return Ok((Some(mesh.clone()), Vec::new()));
    }
    for &p in outward_planes {
        validate_cut_plane(p)?;
    }

    let Some(bounds) = mesh.aabb() else {
        return Ok((None, Vec::new()));
    };
    let diag = bounds.max.delta_from(bounds.min).norm().max(1e-12);
    // Shared vertices between `out_mesh` and `inside` along cut plane P_k are
    // bitwise identical; keep welding tight (`1e-12 * diag`) so distinct vertices
    // on thin corners/slivers are never collapsed onto neighbors.
    let weld_tol = 1e-12 * diag;

    // Track `is_peel_cap` separately from `source_face` so we preserve caller's
    // pre-existing `source_face = None` interior faces (multi-generation splits!).
    let mut inside = mesh.clone();
    let mut inside_is_cap = vec![false; inside.triangles.len()];

    let mut outside_positions: Vec<Point3> = Vec::new();
    let mut outside_triangles: Vec<[u32; 3]> = Vec::new();
    let mut outside_source_face: Vec<Option<u32>> = Vec::new();
    let mut welder = SpatialWelder::new(bounds.min, weld_tol);

    for &plane in outward_planes {
        check_cx(cx)?;
        // `plane.normal` points OUTWARD from K:
        //   pos half (`dot(n, x) >= offset`) -> `outside_k`
        //   neg half (`dot(n, x) <= offset`) -> `inside_next`
        let (pos_opt, neg_opt) =
            split_mesh_internal(&inside, Some(&inside_is_cap), plane, true, true, cx)?;

        if let Some((out_mesh, out_flags)) = pos_opt {
            for (fi, &tri) in out_mesh.triangles.iter().enumerate() {
                if !out_flags[fi] {
                    let v0 = welder.insert(out_mesh.positions[tri[0] as usize], &mut outside_positions);
                    let v1 = welder.insert(out_mesh.positions[tri[1] as usize], &mut outside_positions);
                    let v2 = welder.insert(out_mesh.positions[tri[2] as usize], &mut outside_positions);
                    if v0 != v1 && v1 != v2 && v2 != v0 {
                        outside_triangles.push([v0, v1, v2]);
                        outside_source_face.push(out_mesh.source_face[fi]);
                    }
                }
            }
        }

        match neg_opt {
            Some((next_mesh, next_flags)) => {
                inside = next_mesh;
                inside_is_cap = next_flags;
            }
            None => {
                // Disjoint from K: entire original mesh stays outside.
                return Ok((None, mesh.split_connected_components()));
            }
        }
    }

    // If nothing remained outside, K completely contains `mesh`.
    if outside_triangles.is_empty() {
        return Ok((Some(inside), Vec::new()));
    }

    // Add flipped crater-wall faces from `inside` (the triangles created by peeling K).
    for (fi, &tri) in inside.triangles.iter().enumerate() {
        if inside_is_cap[fi] {
            let v0 = welder.insert(inside.positions[tri[0] as usize], &mut outside_positions);
            let v1 = welder.insert(inside.positions[tri[2] as usize], &mut outside_positions);
            let v2 = welder.insert(inside.positions[tri[1] as usize], &mut outside_positions);
            if v0 != v1 && v1 != v2 && v2 != v0 {
                outside_triangles.push([v0, v1, v2]);
                outside_source_face.push(None);
            }
        }
    }

    // Cancel any exact opposite-orientation duplicate triangle pairs `[a,b,c]`
    // vs `[a,c,b]` (zero-thickness flaps created if welding merged an edge).
    cancel_opposite_duplicate_triangles(&mut outside_triangles, &mut outside_source_face);

    // Resolve any collinear rim T-junctions where an earlier `outside_k` triangle's
    // rim edge along plane P_k was split by a later plane P_r (r > k) on `inside_core`.
    resolve_collinear_t_junctions(
        &outside_positions,
        &mut outside_triangles,
        &mut outside_source_face,
        diag,
        cx,
    )?;

    cancel_opposite_duplicate_triangles(&mut outside_triangles, &mut outside_source_face);
    eliminate_collinear_triangles(
        &outside_positions,
        &mut outside_triangles,
        &mut outside_source_face,
        cx,
    )?;
    unfold_coplanar_folded_slivers_3d(
        &outside_positions,
        &mut outside_triangles,
        &mut outside_source_face,
    );

    let combined = TaggedMesh {
        positions: outside_positions,
        triangles: outside_triangles,
        source_face: outside_source_face,
    };
    let vol_eps = diag * diag * diag * 1e-18;
    let components: Vec<TaggedMesh> = combined
        .split_connected_components()
        .into_iter()
        .filter(|c| c.signed_volume() > vol_eps)
        .collect();

    let inside_opt = if inside.signed_volume() > vol_eps {
        eliminate_collinear_triangles(
            &inside.positions,
            &mut inside.triangles,
            &mut inside.source_face,
            cx,
        )?;
        Some(inside)
    } else {
        None
    };
    Ok((inside_opt, components))
}

fn cancel_opposite_duplicate_triangles(
    triangles: &mut Vec<[u32; 3]>,
    source_face: &mut Vec<Option<u32>>,
) {
    let mut active_by_key: BTreeMap<[u32; 3], Vec<usize>> = BTreeMap::new();
    let mut keep = vec![true; triangles.len()];
    for (idx, &[a, b, c]) in triangles.iter().enumerate() {
        let mut key = [a, b, c];
        key.sort_unstable();
        let entry = active_by_key.entry(key).or_default();
        // Check if an earlier active triangle has the EXACT opposite cyclic orientation.
        let opp_pos = entry.iter().position(|&prev| {
            let [pa, pb, pc] = triangles[prev];
            (pa == a && pb == c && pc == b)
                || (pa == b && pb == a && pc == c)
                || (pa == c && pb == b && pc == a)
        });
        if let Some(pos) = opp_pos {
            let prev = entry.remove(pos);
            keep[prev] = false;
            keep[idx] = false;
        } else {
            entry.push(idx);
        }
    }
    if keep.iter().all(|&k| k) {
        return;
    }
    let mut next_tris = Vec::with_capacity(triangles.len());
    let mut next_sf = Vec::with_capacity(source_face.len());
    for (idx, &k) in keep.iter().enumerate() {
        if k {
            next_tris.push(triangles[idx]);
            next_sf.push(source_face[idx]);
        }
    }
    *triangles = next_tris;
    *source_face = next_sf;
}

/// Eliminate zero-area collinear needle/cap triangles (`h <= 1e-10 * l_max`)
/// from a closed oriented manifold triangle mesh via boundary-preserving
/// longest-edge twin splits:
/// `{T0 = [u, v, m], T_twin = [v, u, w]} -> {[v, m, w], [m, u, w]}`.
///
/// Preserves exact half-edge closure (`∂₂M = 0`), volume, and surface area
/// while preventing 1-ULP collinear triangles from producing inverted `-n`
/// folded-flat normal pairs during downstream self-intersection verification.
fn eliminate_collinear_triangles(
    positions: &[Point3],
    triangles: &mut Vec<[u32; 3]>,
    source_face: &mut Vec<Option<u32>>,
    cx: &Cx<'_>,
) -> Result<(), VoronoiCutError> {
    let n = triangles.len();
    if n < 2 {
        return Ok(());
    }
    let mut alive = vec![true; n];
    let mut he: BTreeMap<(u32, u32), Option<(usize, u32)>> = BTreeMap::new();
    for (idx, &[a, b, c]) in triangles.iter().enumerate() {
        for (u, v, m) in [(a, b, c), (b, c, a), (c, a, b)] {
            he.entry((u, v))
                .and_modify(|slot| *slot = None)
                .or_insert(Some((idx, m)));
        }
    }

    let is_collinear_longest = |tri: [u32; 3]| -> Option<(u32, u32, u32, f64)> {
        let [a, b, c] = tri;
        if a == b || b == c || c == a {
            return None;
        }
        let pa = positions[a as usize];
        let pb = positions[b as usize];
        let pc = positions[c as usize];
        let d_ab = dist_sq(pa, pb);
        let d_bc = dist_sq(pb, pc);
        let d_ca = dist_sq(pc, pa);
        let (lmax2, u, v, m) = if d_ab >= d_bc && d_ab >= d_ca {
            (d_ab, a, b, c)
        } else if d_bc >= d_ca {
            (d_bc, b, c, a)
        } else {
            (d_ca, c, a, b)
        };
        if lmax2 <= 0.0 {
            return None;
        }
        let lmax = det_sqrt(lmax2);
        let pu = positions[u as usize];
        let pv = positions[v as usize];
        let pm = positions[m as usize];
        let uv = pv.delta_from(pu);
        let um = pm.delta_from(pu);
        let area2 = det_sqrt(cross(uv, um).dot(cross(uv, um)));
        let h = area2 / lmax;
        if h <= 1.0e-10 * lmax {
            let par = um.dot(uv) / lmax2;
            if (0.0..=1.0).contains(&par) {
                return Some((u, v, m, lmax2));
            }
        }
        None
    };

    let mut queue: Vec<usize> = Vec::new();
    for idx in 0..n {
        if is_collinear_longest(triangles[idx]).is_some() {
            queue.push(idx);
        }
    }

    let max_ops = n.saturating_mul(8).max(256);
    let mut ops = 0usize;
    let mut any_removed = false;

    while let Some(idx) = queue.pop() {
        if ops >= max_ops {
            break;
        }
        if ops.trailing_zeros() >= 8 {
            check_cx(cx)?;
        }
        if !alive[idx] {
            continue;
        }
        let Some((u, v, m, lmax2)) = is_collinear_longest(triangles[idx]) else {
            continue;
        };
        // Require unique manifold ownership on both `(u, v)` and `(v, u)`.
        let Some(Some((ti_check, m_check))) = he.get(&(u, v)).copied() else {
            continue;
        };
        if ti_check != idx || m_check != m {
            continue;
        }
        let Some(Some((tj, w))) = he.get(&(v, u)).copied() else {
            continue;
        };
        if tj == idx || !alive[tj] {
            continue;
        }

        // Verify all outer half-edges of both triangles have unique manifold ownership.
        if !matches!(he.get(&(v, m)), Some(Some((t, _))) if *t == idx)
            || !matches!(he.get(&(m, u)), Some(Some((t, _))) if *t == idx)
            || !matches!(he.get(&(u, w)), Some(Some((t, _))) if *t == tj)
            || !matches!(he.get(&(w, v)), Some(Some((t, _))) if *t == tj)
        {
            continue;
        }

        if w == m {
            // Exact opposite-orientation duplicate pair `[u, v, m]` + `[v, u, m]`: remove both.
            for (e0, e1) in [(u, v), (v, m), (m, u), (v, u), (u, m), (m, v)] {
                he.remove(&(e0, e1));
            }
            alive[idx] = false;
            alive[tj] = false;
            any_removed = true;
            ops += 1;
            continue;
        }

        if w == u || w == v {
            continue;
        }
        // Prevent ping-pong if `w` is also collinear and neither child shrinks `lmax`.
        let new_max2 = dist_sq(positions[v as usize], positions[m as usize])
            .max(dist_sq(positions[m as usize], positions[w as usize]))
            .max(dist_sq(positions[w as usize], positions[v as usize]))
            .max(dist_sq(positions[m as usize], positions[u as usize]))
            .max(dist_sq(positions[u as usize], positions[w as usize]));
        let twin_also_collinear = is_collinear_longest(triangles[tj]).is_some();
        if twin_also_collinear && new_max2 >= lmax2 * (1.0 - 1.0e-12) {
            continue;
        }

        // Verify neither target edge `(m, w)` / `(w, m)` already collides in `he`.
        if he.contains_key(&(m, w)) || he.contains_key(&(w, m)) {
            continue;
        }

        // Perform exact boundary-preserving longest-edge split:
        // `{T0 = [u, v, m], T_twin = [v, u, w]} -> {[v, m, w], [m, u, w]}`.
        let sf_twin = source_face[tj];
        he.remove(&(u, v));
        he.remove(&(v, u));
        he.insert((v, m), Some((tj, w)));
        he.insert((m, w), Some((tj, v)));
        he.insert((w, v), Some((tj, m)));
        he.insert((m, u), Some((idx, w)));
        he.insert((u, w), Some((idx, m)));
        he.insert((w, m), Some((idx, u)));

        triangles[tj] = [v, m, w];
        triangles[idx] = [m, u, w];
        source_face[idx] = sf_twin;
        ops += 1;

        if is_collinear_longest(triangles[tj]).is_some() {
            queue.push(tj);
        }
        if is_collinear_longest(triangles[idx]).is_some() {
            queue.push(idx);
        }
    }

    if any_removed {
        let mut next_tris = Vec::with_capacity(n);
        let mut next_sf = Vec::with_capacity(n);
        for i in 0..n {
            if alive[i] {
                next_tris.push(triangles[i]);
                next_sf.push(source_face[i]);
            }
        }
        *triangles = next_tris;
        *source_face = next_sf;
    }
    Ok(())
}

fn unfold_coplanar_folded_slivers_3d(
    positions: &[Point3],
    triangles: &mut [[u32; 3]],
    source_face: &mut [Option<u32>],
) {
    let n = triangles.len();
    if n < 2 {
        return;
    }
    for _pass in 0..8 {
        let mut edge_owner: BTreeMap<(u32, u32), Option<(usize, u32)>> = BTreeMap::new();
        for (fi, &[a, b, c]) in triangles.iter().enumerate() {
            for (u, v, opp) in [(a, b, c), (b, c, a), (c, a, b)] {
                edge_owner
                    .entry((u, v))
                    .and_modify(|slot| *slot = None)
                    .or_insert(Some((fi, opp)));
            }
        }
        let mut flipped = false;
        let mut touched = vec![false; n];
        for (&(u, v), &owner_opt) in &edge_owner {
            let Some((ti, x)) = owner_opt else {
                continue;
            };
            if touched[ti] {
                continue;
            }
            let Some(Some((tj, y))) = edge_owner.get(&(v, u)).copied() else {
                continue;
            };
            if ti >= tj || touched[tj] || x == y || x == u || x == v || y == u || y == v {
                continue;
            }
            let pu = positions[u as usize];
            let pv = positions[v as usize];
            let px = positions[x as usize];
            let py = positions[y as usize];
            let uv = pv.delta_from(pu);
            let elen2 = uv.dot(uv);
            if elen2 <= 0.0 {
                continue;
            }
            let n1 = cross(uv, px.delta_from(pu));
            let n2 = cross(pu.delta_from(pv), py.delta_from(pv));
            let l1 = det_sqrt(n1.dot(n1));
            let l2 = det_sqrt(n2.dot(n2));
            if l1 <= 0.0 || l2 <= 0.0 {
                continue;
            }
            let cos_ang = n1.dot(n2) / (l1 * l2);
            if cos_ang > -0.999_999 {
                continue;
            }
            // Verify both opposite vertices lie on the same side of edge `(u, v)` (folded flat).
            let inv_e = 1.0 / elen2;
            let dx = px.delta_from(pu);
            let dy = py.delta_from(pu);
            let proj_x = dx.dot(uv) * inv_e;
            let proj_y = dy.dot(uv) * inv_e;
            let perp_x = Vec3::new(
                dx.x - proj_x * uv.x,
                dx.y - proj_x * uv.y,
                dx.z - proj_x * uv.z,
            );
            let perp_y = Vec3::new(
                dy.x - proj_y * uv.x,
                dy.y - proj_y * uv.y,
                dy.z - proj_y * uv.z,
            );
            let px_len = det_sqrt(perp_x.dot(perp_x));
            let py_len = det_sqrt(perp_y.dot(perp_y));
            if perp_x.dot(perp_y) <= 1.0e-12 * px_len * py_len {
                continue;
            }

            // Flip shared edge `(u, v)` -> `(x, y)`:
            // `{[u, v, x], [v, u, y]}` -> `{[u, y, x], [y, v, x]}` (identical outer half-edges).
            let (n_ref, l_ref, sf_ref) = if l2 >= l1 {
                (n2, l2, source_face[tj])
            } else {
                (n1, l1, source_face[ti])
            };
            let nf1 = cross(py.delta_from(pu), px.delta_from(pu));
            let nf2 = cross(pv.delta_from(py), px.delta_from(py));
            let lf1 = det_sqrt(nf1.dot(nf1));
            let lf2 = det_sqrt(nf2.dot(nf2));
            if lf1 > 0.0
                && lf2 > 0.0
                && nf1.dot(n_ref) > 0.999 * lf1 * l_ref
                && nf2.dot(n_ref) > 0.999 * lf2 * l_ref
            {
                triangles[ti] = [u, y, x];
                triangles[tj] = [y, v, x];
                source_face[ti] = sf_ref;
                source_face[tj] = sf_ref;
                touched[ti] = true;
                touched[tj] = true;
                flipped = true;
            }
        }
        if !flipped {
            break;
        }
    }
}

fn resolve_collinear_t_junctions(
    positions: &[Point3],
    triangles: &mut Vec<[u32; 3]>,
    source_face: &mut Vec<Option<u32>>,
    diag: f64,
    cx: &Cx<'_>,
) -> Result<(), VoronoiCutError> {
    let dist_tol = 1e-10 * diag;
    for _pass in 0..8 {
        check_cx(cx)?;
        let mut edge_counts: BTreeMap<(u32, u32), usize> = BTreeMap::new();
        for &[a, b, c] in triangles.iter() {
            *edge_counts.entry((a, b)).or_insert(0) += 1;
            *edge_counts.entry((b, c)).or_insert(0) += 1;
            *edge_counts.entry((c, a)).or_insert(0) += 1;
        }
        let mut unmatched: BTreeSet<(u32, u32)> = BTreeSet::new();
        let mut boundary_verts: BTreeSet<u32> = BTreeSet::new();
        for (&(u, v), &cnt) in &edge_counts {
            let rev = edge_counts.get(&(v, u)).copied().unwrap_or(0);
            if cnt > rev {
                unmatched.insert((u, v));
                boundary_verts.insert(u);
                boundary_verts.insert(v);
            }
        }
        if unmatched.is_empty() {
            return Ok(());
        }
        let bverts: Vec<u32> = boundary_verts.into_iter().collect();
        let mut any_split = false;
        let mut next_tris = Vec::with_capacity(triangles.len());
        let mut next_sf = Vec::with_capacity(source_face.len());

        for (fi, &tri) in triangles.iter().enumerate() {
            let sf = source_face[fi];
            let mut split_done = false;
            for edge_slot in 0..3 {
                let a = tri[edge_slot];
                let b = tri[(edge_slot + 1) % 3];
                let c = tri[(edge_slot + 2) % 3];
                if !unmatched.contains(&(a, b)) {
                    continue;
                }
                let pa = positions[a as usize];
                let pb = positions[b as usize];
                let pc = positions[c as usize];
                let ab = pb.delta_from(pa);
                let ac = pc.delta_from(pa);
                let orig_n = cross(ab, ac);
                let orig_n2 = orig_n.dot(orig_n);
                let len2 = ab.dot(ab);
                if len2 <= 0.0 {
                    continue;
                }
                let len = det_sqrt(len2);
                let mut splits: Vec<(f64, u32)> = Vec::new();
                for &w in &bverts {
                    if w == a || w == b || w == c {
                        continue;
                    }
                    let pw = positions[w as usize];
                    let aw = pw.delta_from(pa);
                    let param = aw.dot(ab) / len2;
                    if param <= 1e-10 || param >= 1.0 - 1e-10 {
                        continue;
                    }
                    let perp = Vec3::new(
                        aw.x - param * ab.x,
                        aw.y - param * ab.y,
                        aw.z - param * ab.z,
                    );
                    let perp_d = det_sqrt(perp.dot(perp));
                    if perp_d <= dist_tol.min(1e-7 * len) {
                        // Never split if the shifted vertex `w` would invert either sub-triangle.
                        let n1 = cross(aw, ac);
                        let n2 = cross(pb.delta_from(pw), pc.delta_from(pw));
                        if orig_n2 > 0.0 && (n1.dot(orig_n) < 0.0 || n2.dot(orig_n) < 0.0) {
                            continue;
                        }
                        splits.push((param, w));
                    }
                }
                if !splits.is_empty() {
                    splits.sort_by(|x, y| x.0.total_cmp(&y.0).then_with(|| x.1.cmp(&y.1)));
                    let mut prev = a;
                    for (_, w) in splits {
                        next_tris.push([prev, w, c]);
                        next_sf.push(sf);
                        prev = w;
                    }
                    next_tris.push([prev, b, c]);
                    next_sf.push(sf);
                    any_split = true;
                    split_done = true;
                    break;
                }
            }
            if !split_done {
                next_tris.push(tri);
                next_sf.push(sf);
            }
        }
        *triangles = next_tris;
        *source_face = next_sf;
        if !any_split {
            break;
        }
    }
    Ok(())
}

type SplitSideResult = Option<(TaggedMesh, Vec<bool>)>;

#[allow(clippy::too_many_lines)]
fn split_mesh_internal(
    mesh: &TaggedMesh,
    peel_flags: Option<&[bool]>,
    plane: CutPlane,
    want_pos: bool,
    want_neg: bool,
    cx: &Cx<'_>,
) -> Result<(SplitSideResult, SplitSideResult), VoronoiCutError> {
    check_cx(cx)?;
    if mesh.triangles.is_empty() {
        return Ok((None, None));
    }
    let Some(bounds) = mesh.aabb() else {
        return Ok((None, None));
    };
    let diag = bounds.max.delta_from(bounds.min).norm().max(1e-12);

    // O(1) AABB fast-path before touching any vertices or triangles.
    let (aabb_min_d, aabb_max_d) = plane_aabb_distance_bounds(plane, &bounds);
    if aabb_min_d > 0.0 {
        let pos = if want_pos {
            let flags = peel_flags
                .map_or_else(|| vec![false; mesh.triangles.len()], <[bool]>::to_vec);
            Some((mesh.clone(), flags))
        } else {
            None
        };
        return Ok((pos, None));
    }
    if aabb_max_d < 0.0 {
        let neg = if want_neg {
            let flags = peel_flags
                .map_or_else(|| vec![false; mesh.triangles.len()], <[bool]>::to_vec);
            Some((mesh.clone(), flags))
        } else {
            None
        };
        return Ok((None, neg));
    }

    // Classify every vertex using exact EFT-compensated plane distance with a
    // tight `1e-13 * diag` plane-incidence snap band so multi-plane vertices
    // (such as degree-5 icosahedron corners differing by 1-2 ULPs) stay cleanly
    // on-plane without shaving microscopic `1e-16` sliver caps.
    let snap_eps = 1.0e-13 * diag;
    let nv = mesh.positions.len();
    let mut dists = Vec::with_capacity(nv);
    let mut signs = Vec::with_capacity(nv);
    for &p in &mesh.positions {
        let d = plane.distance_eft(p);
        if d > snap_eps {
            dists.push(d);
            signs.push(1i8);
        } else if d < -snap_eps {
            dists.push(d);
            signs.push(-1i8);
        } else {
            dists.push(0.0);
            signs.push(0i8);
        }
    }

    // Exact-underflow promotion: if a straddling edge `(lo, hi)` would interpolate
    // to a point bitwise identical to either endpoint, promote that endpoint to `On`
    // so every remaining cut edge creates a strictly distinct intersection vertex.
    for _pass in 0..4 {
        let mut promoted = false;
        for &[i0, i1, i2] in &mesh.triangles {
            for (u, v) in [(i0, i1), (i1, i2), (i2, i0)] {
                let (lo, hi) = if u < v { (u, v) } else { (v, u) };
                let slo = signs[lo as usize];
                let shi = signs[hi as usize];
                if (slo > 0 && shi < 0) || (slo < 0 && shi > 0) {
                    let d_lo = dists[lo as usize];
                    let d_hi = dists[hi as usize];
                    let t = (d_lo / (d_lo - d_hi)).clamp(0.0, 1.0);
                    let p_lo = mesh.positions[lo as usize];
                    let p_hi = mesh.positions[hi as usize];
                    let p = lerp_point(p_lo, p_hi, t);
                    if point_bits_eq(p, p_lo) {
                        signs[lo as usize] = 0;
                        dists[lo as usize] = 0.0;
                        promoted = true;
                    } else if point_bits_eq(p, p_hi) {
                        signs[hi as usize] = 0;
                        dists[hi as usize] = 0.0;
                        promoted = true;
                    }
                }
            }
        }
        if !promoted {
            break;
        }
    }

    let any_pos = signs.iter().any(|&s| s > 0);
    let any_neg = signs.iter().any(|&s| s < 0);

    if !any_neg {
        let pos = if want_pos {
            let flags = peel_flags
                .map_or_else(|| vec![false; mesh.triangles.len()], <[bool]>::to_vec);
            Some((mesh.clone(), flags))
        } else {
            None
        };
        return Ok((pos, None));
    }
    if !any_pos {
        let neg = if want_neg {
            let flags = peel_flags
                .map_or_else(|| vec![false; mesh.triangles.len()], <[bool]>::to_vec);
            Some((mesh.clone(), flags))
        } else {
            None
        };
        return Ok((None, neg));
    }

    // Build shared vertex table: original vertices + newly cut edge intersections.
    let mut shared_positions = mesh.positions.clone();
    let mut is_on_plane: Vec<bool> = signs.iter().map(|&s| s == 0).collect();
    let mut edge_cut: BTreeMap<(u32, u32), u32> = BTreeMap::new();

    let mut pos_tris: Vec<[u32; 3]> = Vec::new();
    let mut pos_sf: Vec<Option<u32>> = Vec::new();
    let mut pos_flags: Vec<bool> = Vec::new();
    let mut neg_tris: Vec<[u32; 3]> = Vec::new();
    let mut neg_sf: Vec<Option<u32>> = Vec::new();
    let mut neg_flags: Vec<bool> = Vec::new();

    for (fi, &tri) in mesh.triangles.iter().enumerate() {
        if fi.trailing_zeros() >= 10 {
            check_cx(cx)?;
        }
        let sf = mesh.source_face[fi];
        let pflag = peel_flags.is_some_and(|f| f[fi]);
        let [i0, i1, i2] = tri;
        let s0 = signs[i0 as usize];
        let s1 = signs[i1 as usize];
        let s2 = signs[i2 as usize];

        let n_pos = usize::from(s0 > 0) + usize::from(s1 > 0) + usize::from(s2 > 0);
        let n_neg = usize::from(s0 < 0) + usize::from(s1 < 0) + usize::from(s2 < 0);

        if n_neg == 0 && n_pos > 0 {
            if want_pos {
                pos_tris.push(tri);
                pos_sf.push(sf);
                pos_flags.push(pflag);
            }
            continue;
        }
        if n_pos == 0 && n_neg > 0 {
            if want_neg {
                neg_tris.push(tri);
                neg_sf.push(sf);
                neg_flags.push(pflag);
            }
            continue;
        }
        if n_pos == 0 && n_neg == 0 {
            // Coplanar triangle: classify strictly by exact `fs_ivl::orient3d`
            // comparing outward triangle normal against `plane.normal` (never drop
            // a triangle silently so half-edge balance stays closed).
            let side = classify_coplanar_triangle(
                shared_positions[i0 as usize],
                shared_positions[i1 as usize],
                shared_positions[i2 as usize],
                plane.normal,
            );
            match side {
                CoplanarSide::NegHalf => {
                    if want_neg {
                        neg_tris.push(tri);
                        neg_sf.push(sf);
                        neg_flags.push(pflag);
                    }
                }
                CoplanarSide::PosHalf => {
                    if want_pos {
                        pos_tris.push(tri);
                        pos_sf.push(sf);
                        pos_flags.push(pflag);
                    }
                }
            }
            continue;
        }

        // Straddling triangle: compute exact cached edge intersections.
        let mut cut_edge = |u: u32, v: u32| -> u32 {
            let key = (u.min(v), u.max(v));
            *edge_cut.entry(key).or_insert_with(|| {
                let (lo, hi) = key;
                let d_lo = dists[lo as usize];
                let d_hi = dists[hi as usize];
                let t = (d_lo / (d_lo - d_hi)).clamp(0.0, 1.0);
                let p = lerp_point(shared_positions[lo as usize], shared_positions[hi as usize], t);
                let id = shared_positions.len() as u32;
                shared_positions.push(p);
                is_on_plane.push(true);
                id
            })
        };

        if n_pos == 1 && n_neg == 1 {
            // Rotate so `a` is `On`, `(b, c)` straddles.
            let (a, b, c, sb) = if s0 == 0 {
                (i0, i1, i2, s1)
            } else if s1 == 0 {
                (i1, i2, i0, s2)
            } else {
                (i2, i0, i1, s0)
            };
            let w = cut_edge(b, c);
            if sb > 0 {
                // `b` is Pos, `c` is Neg.
                if want_pos {
                    pos_tris.push([a, b, w]);
                    pos_sf.push(sf);
                    pos_flags.push(pflag);
                }
                if want_neg {
                    neg_tris.push([a, w, c]);
                    neg_sf.push(sf);
                    neg_flags.push(pflag);
                }
            } else {
                // `b` is Neg, `c` is Pos.
                if want_neg {
                    neg_tris.push([a, b, w]);
                    neg_sf.push(sf);
                    neg_flags.push(pflag);
                }
                if want_pos {
                    pos_tris.push([a, w, c]);
                    pos_sf.push(sf);
                    pos_flags.push(pflag);
                }
            }
        } else if n_pos == 1 && n_neg == 2 {
            // Rotate so `a` is the lone Pos vertex; `b` and `c` are Neg.
            let (a, b, c) = if s0 > 0 {
                (i0, i1, i2)
            } else if s1 > 0 {
                (i1, i2, i0)
            } else {
                (i2, i0, i1)
            };
            let wab = cut_edge(a, b);
            let wca = cut_edge(c, a);
            if want_pos {
                pos_tris.push([a, wab, wca]);
                pos_sf.push(sf);
                pos_flags.push(pflag);
            }
            if want_neg {
                // Quad (wab, b, c, wca): pick deterministic shorter diagonal.
                if dist_sq(shared_positions[wab as usize], shared_positions[c as usize])
                    <= dist_sq(shared_positions[b as usize], shared_positions[wca as usize])
                {
                    neg_tris.push([wab, b, c]);
                    neg_tris.push([wab, c, wca]);
                } else {
                    neg_tris.push([wab, b, wca]);
                    neg_tris.push([b, c, wca]);
                }
                neg_sf.push(sf);
                neg_sf.push(sf);
                neg_flags.push(pflag);
                neg_flags.push(pflag);
            }
        } else {
            // `n_neg == 1 && n_pos == 2`: rotate so `a` is lone Neg vertex; `b` and `c` are Pos.
            let (a, b, c) = if s0 < 0 {
                (i0, i1, i2)
            } else if s1 < 0 {
                (i1, i2, i0)
            } else {
                (i2, i0, i1)
            };
            let wab = cut_edge(a, b);
            let wca = cut_edge(c, a);
            if want_neg {
                neg_tris.push([a, wab, wca]);
                neg_sf.push(sf);
                neg_flags.push(pflag);
            }
            if want_pos {
                if dist_sq(shared_positions[wab as usize], shared_positions[c as usize])
                    <= dist_sq(shared_positions[b as usize], shared_positions[wca as usize])
                {
                    pos_tris.push([wab, b, c]);
                    pos_tris.push([wab, c, wca]);
                } else {
                    pos_tris.push([wab, b, wca]);
                    pos_tris.push([b, c, wca]);
                }
                pos_sf.push(sf);
                pos_sf.push(sf);
                pos_flags.push(pflag);
                pos_flags.push(pflag);
            }
        }
    }

    let pos_out = if want_pos && !pos_tris.is_empty() {
        let cap_normal = Vec3::new(-plane.normal.x, -plane.normal.y, -plane.normal.z);
        Some(cap_and_compact_half(
            &shared_positions,
            &is_on_plane,
            pos_tris,
            pos_sf,
            pos_flags,
            cap_normal,
            cx,
        )?)
    } else {
        None
    };

    let neg_out = if want_neg && !neg_tris.is_empty() {
        let cap_normal = plane.normal;
        Some(cap_and_compact_half(
            &shared_positions,
            &is_on_plane,
            neg_tris,
            neg_sf,
            neg_flags,
            cap_normal,
            cx,
        )?)
    } else {
        None
    };

    Ok((pos_out, neg_out))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CoplanarSide {
    PosHalf,
    NegHalf,
}

/// Classify a triangle coplanar with `plane` using exact [`fs_ivl::orient3d`]:
/// - Outward normal aligned with `+plane_normal` => solid interior is on `NegHalf`.
/// - Outward normal aligned with `-plane_normal` => solid interior is on `PosHalf`.
fn classify_coplanar_triangle(a: Point3, b: Point3, c: Point3, plane_normal: Vec3) -> CoplanarSide {
    let ab = b.delta_from(a);
    let ac = c.delta_from(a);
    let scale = det_sqrt(ab.dot(ab).max(ac.dot(ac))).max(1.0);
    let d = a.offset(plane_normal.scale(scale));
    // Shewchuk `orient3d(a, b, c, d)` is Negative when `((b-a) x (c-a)) . (d-a) > 0`.
    match orient3d([a.x, a.y, a.z], [b.x, b.y, b.z], [c.x, c.y, c.z], [d.x, d.y, d.z]) {
        Sign::Negative => CoplanarSide::NegHalf,
        Sign::Positive => CoplanarSide::PosHalf,
        Sign::Zero => {
            if cross(ab, ac).dot(plane_normal) >= 0.0 {
                CoplanarSide::NegHalf
            } else {
                CoplanarSide::PosHalf
            }
        }
    }
}

/// Find open plane-incident edges of one half, trace multi-loop planar boundaries,
/// bridge holes deterministically, triangulate caps with outward normal `cap_normal`,
/// and compact the vertex buffer.
fn cap_and_compact_half(
    shared_positions: &[Point3],
    is_on_plane: &[bool],
    mut tris: Vec<[u32; 3]>,
    mut source_face: Vec<Option<u32>>,
    mut peel_flags: Vec<bool>,
    cap_normal: Vec3,
    cx: &Cx<'_>,
) -> Result<(TaggedMesh, Vec<bool>), VoronoiCutError> {
    check_cx(cx)?;
    // Only half-edges with BOTH endpoints on the cut plane can be unmatched.
    let mut plane_edge_balance: BTreeMap<(u32, u32), i32> = BTreeMap::new();
    for &[a, b, c] in &tris {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            if is_on_plane[u as usize] && is_on_plane[v as usize] && u != v {
                if u < v {
                    *plane_edge_balance.entry((u, v)).or_insert(0) += 1;
                } else {
                    *plane_edge_balance.entry((v, u)).or_insert(0) -= 1;
                }
            }
        }
    }

    // Open half-edge `(u, v)` on existing triangles requires REVERSED cap edge `(v, u)`.
    let mut cap_edges: Vec<(u32, u32)> = Vec::new();
    for (&(lo, hi), &bal) in &plane_edge_balance {
        if bal > 0 {
            // Net existing half-edges `lo -> hi`: cap needs `hi -> lo`.
            for _ in 0..bal {
                cap_edges.push((hi, lo));
            }
        } else if bal < 0 {
            // Net existing half-edges `hi -> lo`: cap needs `lo -> hi`.
            for _ in 0..(-bal) {
                cap_edges.push((lo, hi));
            }
        }
    }

    if !cap_edges.is_empty() {
        let cap_tris = triangulate_planar_cap(shared_positions, &cap_edges, cap_normal, cx)?;
        for t in cap_tris {
            tris.push(t);
            source_face.push(None);
            peel_flags.push(true);
        }
    }

    // Compact vertex buffer in deterministic traversal order.
    let mut remap = vec![u32::MAX; shared_positions.len()];
    let mut positions = Vec::new();
    for tri in &mut tris {
        for vi in tri.iter_mut() {
            let old = *vi as usize;
            let new_id = if remap[old] == u32::MAX {
                let id = positions.len() as u32;
                positions.push(shared_positions[old]);
                remap[old] = id;
                id
            } else {
                remap[old]
            };
            *vi = new_id;
        }
    }

    Ok((
        TaggedMesh {
            positions,
            triangles: tris,
            source_face,
        },
        peel_flags,
    ))
}

/// Trace directed boundary edges on a plane into simple outer/hole loops, assign
/// holes to their innermost enclosing outer loops, bridge holes deterministically
/// using [`fs_ivl::orient2d`], and triangulate every face.
#[allow(clippy::too_many_lines)]
fn triangulate_planar_cap(
    positions: &[Point3],
    cap_edges: &[(u32, u32)],
    cap_normal: Vec3,
    cx: &Cx<'_>,
) -> Result<Vec<[u32; 3]>, VoronoiCutError> {
    let (outers, outer_holes, sliver_loops, project) =
        extract_cap_loops_and_holes(positions, cap_edges, cap_normal, cx)?;

    let mut out_tris = Vec::new();
    for (oi, outer) in outers.into_iter().enumerate() {
        check_cx(cx)?;
        let assigned_holes = &outer_holes[oi];
        if assigned_holes.is_empty() {
            if outer.len() <= MAX_POLYGON_VERTICES
                && let Ok(tris) = triangulate_polygon(positions, &outer)
                && tris
                    .iter()
                    .all(|&[a, b, c]| orient2d(project(a), project(b), project(c)) == Sign::Positive)
            {
                out_tris.extend(tris);
                continue;
            }
            let tris = ear_clip_exact_2d(&outer, &project, cx)?;
            out_tris.extend(tris);
        } else {
            let merged = bridge_holes_into_outer(outer, assigned_holes, &project, cx)?;
            let tris = ear_clip_exact_2d(&merged, &project, cx)?;
            out_tris.extend(tris);
        }
    }

    // Close every near-zero-area sliver loop too so every open half-edge in
    // `cap_edges` receives its exact topological twin (`∂₂M = 0` preserved).
    for sliver in sliver_loops {
        check_cx(cx)?;
        if sliver.len() < 3 {
            continue;
        }
        if let Ok(tris) = ear_clip_exact_2d(&sliver, &project, cx) {
            out_tris.extend(tris);
        } else {
            for k in 1..sliver.len() - 1 {
                let a = sliver[0];
                let b = sliver[k];
                let c = sliver[k + 1];
                if a != b && b != c && c != a {
                    out_tris.push([a, b, c]);
                }
            }
        }
    }

    Ok(out_tris)
}

#[allow(clippy::too_many_lines, clippy::type_complexity)]
fn extract_cap_loops_and_holes<'a>(
    positions: &'a [Point3],
    cap_edges: &[(u32, u32)],
    cap_normal: Vec3,
    cx: &Cx<'_>,
) -> Result<
    (
        Vec<Vec<u32>>,
        Vec<Vec<Vec<u32>>>,
        Vec<Vec<u32>>,
        impl Fn(u32) -> [f64; 2] + 'a,
    ),
    VoronoiCutError,
> {
    check_cx(cx)?;
    let (e1, e2) = orthonormal_basis(cap_normal);
    // Anchor 2D projection on the first cap vertex to retain full 53-bit precision
    // even at large world offsets.
    let anchor = positions[cap_edges[0].0 as usize];
    let project = move |vi: u32| -> [f64; 2] {
        let d = positions[vi as usize].delta_from(anchor);
        [d.dot(e1), d.dot(e2)]
    };

    // Build outgoing adjacency table (sorted deterministically).
    let mut outgoing: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for &(u, v) in cap_edges {
        if u != v {
            outgoing.entry(u).or_default().push(v);
        }
    }
    for nbrs in outgoing.values_mut() {
        nbrs.sort_unstable();
    }

    // Trace all directed closed loops; at pinch vertices (out-degree > 1), pick
    // the tightest interior CCW turn and split any intermediate repeated vertex
    // into its own vertex-simple cycle so every traced loop is strictly simple.
    let mut loops: Vec<Vec<u32>> = Vec::new();
    let mut used_edges: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    let mut total_edges: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    for &(u, v) in cap_edges {
        if u != v {
            *total_edges.entry((u, v)).or_insert(0) += 1;
        }
    }

    for (&(start_u, start_v), &cap_cnt) in &total_edges {
        while used_edges.get(&(start_u, start_v)).copied().unwrap_or(0) < cap_cnt {
            check_cx(cx)?;
            let mut loop_verts = vec![start_u];
            *used_edges.entry((start_u, start_v)).or_insert(0) += 1;
            let mut prev = start_u;
            let mut cur = start_v;
            let max_steps = cap_edges.len() + 1;
            let mut closed = false;
            for _ in 0..max_steps {
                if cur == start_u {
                    closed = true;
                    break;
                }
                if let Some(pos) = loop_verts.iter().position(|&v| v == cur) {
                    // Pinch vertex revisited mid-walk: peel off the closed
                    // vertex-simple sub-cycle `[cur, ...]` and continue.
                    let sub = loop_verts.split_off(pos);
                    if sub.len() >= 3 {
                        loops.push(sub);
                    }
                }
                loop_verts.push(cur);
                let Some(cands) = outgoing.get(&cur) else {
                    break;
                };
                let avail: Vec<u32> = cands
                    .iter()
                    .copied()
                    .filter(|&nxt| {
                        let used = used_edges.get(&(cur, nxt)).copied().unwrap_or(0);
                        let cap = total_edges.get(&(cur, nxt)).copied().unwrap_or(0);
                        used < cap
                    })
                    .collect();
                if avail.is_empty() {
                    break;
                }
                let chosen = if avail.len() == 1 {
                    avail[0]
                } else {
                    choose_tightest_ccw_turn(project(prev), project(cur), &avail, &project)
                };
                *used_edges.entry((cur, chosen)).or_insert(0) += 1;
                prev = cur;
                cur = chosen;
            }
            if !closed || loop_verts.len() < 3 {
                return Err(VoronoiCutError::TriangulationFailed(
                    "planar cut boundary did not form closed loops",
                ));
            }
            loops.push(loop_verts);
        }
    }

    // Compute exact 2D signed area for every traced loop. Near-zero-area sliver
    // loops are NEVER dropped (dropping them would leave open boundary half-edges);
    // instead they are closed separately in `sliver_loops` so they neither break
    // closedness nor confuse hole-to-outer containment tests.
    let mut cap_min_u = f64::INFINITY;
    let mut cap_max_u = f64::NEG_INFINITY;
    let mut cap_min_v = f64::INFINITY;
    let mut cap_max_v = f64::NEG_INFINITY;
    for lp in &loops {
        for &v in lp {
            let p = project(v);
            cap_min_u = cap_min_u.min(p[0]);
            cap_max_u = cap_max_u.max(p[0]);
            cap_min_v = cap_min_v.min(p[1]);
            cap_max_v = cap_max_v.max(p[1]);
        }
    }
    let cap_du = (cap_max_u - cap_min_u).max(0.0);
    let cap_dv = (cap_max_v - cap_min_v).max(0.0);
    let cap_span_sq = (cap_du * cap_du + cap_dv * cap_dv).max(1.0e-24);

    let mut outers: Vec<(Vec<u32>, f64)> = Vec::new();
    let mut holes: Vec<(Vec<u32>, f64)> = Vec::new();
    let mut sliver_loops: Vec<Vec<u32>> = Vec::new();
    for lp in loops {
        let pts2d: Vec<[f64; 2]> = lp.iter().map(|&v| project(v)).collect();
        let mut min_u = f64::INFINITY;
        let mut max_u = f64::NEG_INFINITY;
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for &[u, v] in &pts2d {
            min_u = min_u.min(u);
            max_u = max_u.max(u);
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
        let du = (max_u - min_u).max(0.0);
        let dv = (max_v - min_v).max(0.0);
        let loop_span_sq = du * du + dv * dv;
        let deg_tol = 1.0e-14 * loop_span_sq.max(cap_span_sq * 1.0e-12);
        let area2 = signed_area_2d(&pts2d);
        if area2 > deg_tol {
            outers.push((lp, area2));
        } else if area2 < -deg_tol {
            holes.push((lp, area2));
        } else {
            sliver_loops.push(lp);
        }
    }

    if outers.is_empty() {
        if holes.is_empty() {
            return Ok((Vec::new(), Vec::new(), sliver_loops, project));
        }
        // Only treat unenclosed negative loops as slivers if every one is tiny
        // numerical noise; macro negative loops with no outer remain an error.
        let micro_hole_tol = 1.0e-10 * cap_span_sq;
        if holes.iter().all(|(_, a2)| a2.abs() <= micro_hole_tol) {
            for (h, _) in holes {
                sliver_loops.push(h);
            }
            return Ok((Vec::new(), Vec::new(), sliver_loops, project));
        }
        return Err(VoronoiCutError::TriangulationFailed(
            "hole loop had no enclosing outer loop",
        ));
    }

    // Assign each hole to its smallest enclosing outer loop (supports nested rings
    // and pinch vertices where a single vertex may touch an outer boundary).
    let outer_pts_all: Vec<Vec<[f64; 2]>> = outers
        .iter()
        .map(|(outer, _)| outer.iter().map(|&v| project(v)).collect())
        .collect();
    let mut outer_holes: Vec<Vec<Vec<u32>>> = vec![Vec::new(); outers.len()];
    for (hole, hole_area2) in holes {
        let hole_pts: Vec<[f64; 2]> = hole.iter().map(|&v| project(v)).collect();
        let mut best_outer: Option<(usize, f64)> = None;
        for (oi, (_, outer_area2)) in outers.iter().enumerate() {
            let outer_pts = &outer_pts_all[oi];
            let hl = hole_pts.len();
            let enclosed = (0..hl).any(|k| {
                let p0 = hole_pts[k];
                let p1 = hole_pts[(k + 1) % hl];
                let mid = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])];
                point_in_polygon_2d_exact(p0, outer_pts)
                    || point_in_polygon_2d_exact(mid, outer_pts)
            });
            if enclosed {
                match best_outer {
                    None => best_outer = Some((oi, *outer_area2)),
                    Some((_, best_area)) if *outer_area2 < best_area => {
                        best_outer = Some((oi, *outer_area2));
                    }
                    _ => {}
                }
            }
        }
        if let Some((oi, _)) = best_outer {
            outer_holes[oi].push(hole);
        } else if hole_area2.abs() <= 1.0e-10 * cap_span_sq {
            sliver_loops.push(hole);
        } else {
            return Err(VoronoiCutError::TriangulationFailed(
                "hole loop had no enclosing outer loop",
            ));
        }
    }

    Ok((
        outers.into_iter().map(|(l, _)| l).collect(),
        outer_holes,
        sliver_loops,
        project,
    ))
}

fn choose_tightest_ccw_turn<F>(prev: [f64; 2], cur: [f64; 2], cands: &[u32], project: &F) -> u32
where
    F: Fn(u32) -> [f64; 2],
{
    // Incoming direction reversed points from `cur` back toward `prev`.
    // Walking a CCW outer boundary keeps interior to the LEFT, so at a pinch vertex
    // taking the candidate that minimizes the CCW angle from `cur -> prev`
    // (equivalently the sharpest LEFT turn) keeps loops disjoint without crossing.
    let ref_dir = [prev[0] - cur[0], prev[1] - cur[1]];
    let mut best = cands[0];
    let mut best_vec = {
        let p = project(best);
        [p[0] - cur[0], p[1] - cur[1]]
    };
    for &c in &cands[1..] {
        let p = project(c);
        let v = [p[0] - cur[0], p[1] - cur[1]];
        if ccw_angle_after_ref(ref_dir, v, best_vec) == Ordering::Less {
            best = c;
            best_vec = v;
        }
    }
    best
}

/// Compare CCW turn angles of `a` and `b` measured counterclockwise from `ref_dir` in `(0, 2*pi]`.
fn ccw_angle_after_ref(ref_dir: [f64; 2], a: [f64; 2], b: [f64; 2]) -> Ordering {
    // Express `a` and `b` in basis `(ref_dir, perp(ref_dir))`.
    let ra = [
        ref_dir[0] * a[0] + ref_dir[1] * a[1],
        ref_dir[0] * a[1] - ref_dir[1] * a[0],
    ];
    let rb = [
        ref_dir[0] * b[0] + ref_dir[1] * b[1],
        ref_dir[0] * b[1] - ref_dir[1] * b[0],
    ];
    cmp_ccw_angle_strict_pos(ra, rb)
}

/// Compare polar angles in `[0, 2*pi)` without transcendentals using exact cross products.
fn cmp_ccw_angle(a: [f64; 2], b: [f64; 2]) -> Ordering {
    let ha = half_plane(a);
    let hb = half_plane(b);
    ha.cmp(&hb).then_with(|| {
        match orient2d([0.0, 0.0], a, b) {
            Sign::Positive => Ordering::Less,
            Sign::Negative => Ordering::Greater,
            Sign::Zero => Ordering::Equal,
        }
    })
}

/// Compare polar angles in `(0, 2*pi]` (treating +x ray as `2*pi` so turnaround is last).
fn cmp_ccw_angle_strict_pos(a: [f64; 2], b: [f64; 2]) -> Ordering {
    let ha = half_plane_strict_pos(a);
    let hb = half_plane_strict_pos(b);
    ha.cmp(&hb).then_with(|| {
        match orient2d([0.0, 0.0], a, b) {
            Sign::Positive => Ordering::Less,
            Sign::Negative => Ordering::Greater,
            Sign::Zero => Ordering::Equal,
        }
    })
}

#[inline]
fn half_plane(v: [f64; 2]) -> u8 {
    u8::from(!(v[1] > 0.0 || (v[1] == 0.0 && v[0] >= 0.0)))
}

#[inline]
fn half_plane_strict_pos(v: [f64; 2]) -> u8 {
    if v[1] > 0.0 {
        0
    } else if v[1] == 0.0 && v[0] < 0.0 {
        1
    } else if v[1] < 0.0 {
        2
    } else {
        3
    }
}

/// Eberly's deterministic hole-to-outer-loop visibility-diagonal bridging using
/// exact [`fs_ivl::orient2d`] predicates.
#[allow(clippy::too_many_lines)]
fn bridge_holes_into_outer<F>(
    mut outer: Vec<u32>,
    holes: &[Vec<u32>],
    project: &F,
    cx: &Cx<'_>,
) -> Result<Vec<u32>, VoronoiCutError>
where
    F: Fn(u32) -> [f64; 2],
{
    // For each hole, find its rightmost vertex `(max u, tie-break max v, min vertex id)`.
    let mut hole_order: Vec<(usize, usize, [f64; 2], u32)> = Vec::with_capacity(holes.len());
    for (hi, hole) in holes.iter().enumerate() {
        let mut best_idx = 0usize;
        let mut best_pt = project(hole[0]);
        let mut best_vid = hole[0];
        for (idx, &vid) in hole.iter().enumerate().skip(1) {
            let pt = project(vid);
            let better = pt[0]
                .total_cmp(&best_pt[0])
                .then_with(|| pt[1].total_cmp(&best_pt[1]))
                .then_with(|| best_vid.cmp(&vid));
            if better == Ordering::Greater {
                best_idx = idx;
                best_pt = pt;
                best_vid = vid;
            }
        }
        hole_order.push((hi, best_idx, best_pt, best_vid));
    }
    // Sort holes descending by rightmost `u`.
    hole_order.sort_by(|a, b| {
        b.2[0]
            .total_cmp(&a.2[0])
            .then_with(|| b.2[1].total_cmp(&a.2[1]))
            .then_with(|| a.3.cmp(&b.3))
            .then_with(|| a.0.cmp(&b.0))
    });

    for (hi, m_local_idx, m_pt, m_vid) in hole_order {
        check_cx(cx)?;
        let hole = &holes[hi];
        let n = outer.len();
        let outer_pts: Vec<[f64; 2]> = outer.iter().map(|&v| project(v)).collect();

        // Cast ray `+u` from `m_pt` to find closest crossing edge of `outer`.
        let mut best_hit: Option<(f64, usize, bool)> = None; // (hit_u, outer_slot, direct_vertex)
        for i in 0..n {
            let j = (i + 1) % n;
            let a = outer_pts[i];
            let b = outer_pts[j];
            // Only edges whose interior is to the LEFT can be hit from inside going `+u`:
            // that requires `a.y <= m.y <= b.y` with `b.y > a.y`, or a direct vertex hit.
            if (a[1] - m_pt[1]) == 0.0 && a[0] >= m_pt[0] {
                // Check if `m_pt -> a` lies inside `outer`'s sector at `i`.
                let prev_pt = outer_pts[(i + n - 1) % n];
                let valid_sector = in_polygon_cone_2d(prev_pt, a, b, m_pt)
                    || (a[0] > m_pt[0]
                        && (b[1] > m_pt[1] || prev_pt[1] < m_pt[1])
                        && in_polygon_cone_2d_inclusive(prev_pt, a, b, m_pt));
                if valid_sector {
                    let u = a[0];
                    let replace = match best_hit {
                        None => true,
                        Some((bu, _, _)) => u < bu,
                    };
                    if replace {
                        best_hit = Some((u, i, true));
                    }
                }
            }
            if a[1] <= m_pt[1] && b[1] > m_pt[1] {
                // Check `m_pt` is strictly to the LEFT of edge `a -> b` (or on it).
                if orient2d(a, b, m_pt) != Sign::Negative {
                    let t = (m_pt[1] - a[1]) / (b[1] - a[1]);
                    let hit_u = a[0] + t * (b[0] - a[0]);
                    if hit_u >= m_pt[0] {
                        let replace = match best_hit {
                            None => true,
                            Some((bu, _, _)) => hit_u < bu,
                        };
                        if replace {
                            best_hit = Some((hit_u, i, false));
                        }
                    }
                }
            }
        }

        let Some((hit_u, hit_edge, direct_vertex)) = best_hit else {
            return Err(VoronoiCutError::TriangulationFailed(
                "hole-bridging ray found no visible outer boundary edge",
            ));
        };

        let visible_slot = if direct_vertex {
            hit_edge
        } else {
            let j = (hit_edge + 1) % n;
            let a = outer_pts[hit_edge];
            let b = outer_pts[j];
            let p_slot = if a[0] >= b[0] { hit_edge } else { j };
            let p_pt = outer_pts[p_slot];
            let i_pt = [hit_u, m_pt[1]];

            // Search for reflex vertices of `outer` inside triangle `(m_pt, i_pt, p_pt)`.
            let mut chosen_slot = p_slot;
            let mut best_slope_abs = f64::INFINITY;
            let mut best_d2 = f64::INFINITY;
            for r_slot in 0..n {
                if r_slot == p_slot {
                    continue;
                }
                let r_pt = outer_pts[r_slot];
                if outer[r_slot] == outer[p_slot] || outer[r_slot] == m_vid {
                    continue;
                }
                let prev_pt = outer_pts[(r_slot + n - 1) % n];
                let next_pt = outer_pts[(r_slot + 1) % n];
                // Must be a reflex vertex (or collinear notch) facing `m_pt`.
                if orient2d(prev_pt, r_pt, next_pt) == Sign::Positive {
                    continue;
                }
                if !in_polygon_cone_2d(prev_pt, r_pt, next_pt, m_pt) {
                    continue;
                }
                if point_in_triangle_2d_inclusive(r_pt, m_pt, i_pt, p_pt) {
                    let dx = r_pt[0] - m_pt[0];
                    let dy = (r_pt[1] - m_pt[1]).abs();
                    let slope = if dx > 0.0 { dy / dx } else { f64::INFINITY };
                    let d2 = dx * dx + dy * dy;
                    let better = slope < best_slope_abs
                        || (slope.total_cmp(&best_slope_abs) == Ordering::Equal && d2 < best_d2);
                    if better {
                        best_slope_abs = slope;
                        best_d2 = d2;
                        chosen_slot = r_slot;
                    }
                }
            }
            // If `outer[chosen_slot]` appears multiple times (previous hole bridge),
            // pick the exact slot whose interior cone contains `m_pt`.
            let target_vid = outer[chosen_slot];
            let mut exact_slot = chosen_slot;
            for slot in 0..n {
                if outer[slot] == target_vid {
                    let prev_pt = outer_pts[(slot + n - 1) % n];
                    let cur_pt = outer_pts[slot];
                    let next_pt = outer_pts[(slot + 1) % n];
                    if in_polygon_cone_2d(prev_pt, cur_pt, next_pt, m_pt) {
                        exact_slot = slot;
                        break;
                    }
                }
            }
            exact_slot
        };

        // Splice hole at `visible_slot`:
        // `... outer[visible_slot], hole[m], hole[m+1], ..., hole[m], outer[visible_slot], ...`
        let mut merged = Vec::with_capacity(outer.len() + hole.len() + 2);
        merged.extend_from_slice(&outer[..=visible_slot]);
        let hm = hole.len();
        for offset in 0..=hm {
            merged.push(hole[(m_local_idx + offset) % hm]);
        }
        merged.push(outer[visible_slot]);
        if visible_slot + 1 < outer.len() {
            merged.extend_from_slice(&outer[visible_slot + 1..]);
        }
        outer = merged;
    }

    Ok(outer)
}

/// Exact [`fs_ivl::orient2d`]-backed ear clipping supporting collinear boundary
/// vertices and hole-bridged polygons without moving or dropping any vertex.
#[allow(clippy::too_many_lines)]
fn ear_clip_exact_2d<F>(
    polygon: &[u32],
    project: &F,
    cx: &Cx<'_>,
) -> Result<Vec<[u32; 3]>, VoronoiCutError>
where
    F: Fn(u32) -> [f64; 2],
{
    let n = polygon.len();
    if n < 3 {
        return Err(VoronoiCutError::TriangulationFailed(
            "planar cap loop has fewer than 3 vertices",
        ));
    }
    let mut rem_ids: Vec<u32> = polygon.to_vec();
    let mut rem_pts: Vec<[f64; 2]> = polygon.iter().map(|&v| project(v)).collect();
    let mut min_u = f64::INFINITY;
    let mut max_u = f64::NEG_INFINITY;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &[u, v] in &rem_pts {
        min_u = min_u.min(u);
        max_u = max_u.max(u);
        min_v = min_v.min(v);
        max_v = max_v.max(v);
    }
    let span = (max_u - min_u).max(max_v - min_v).max(1e-12);
    let sliver_det_tol = 1e-9 * span * span;
    let collinear_dist_tol = 1e-10 * span;
    let max_work = MAX_POLYGON_WORK.max(n.saturating_mul(n).saturating_mul(4));
    let mut tris = Vec::with_capacity(n - 2);
    let mut work = 0usize;

    // Fast O(m) collinear-chain collapse: temporarily collapse strictly interior
    // collinear (or within `1e-10 * span` rotated-plane projection roundoff)
    // boundary chains between non-collinear corners into reduced edges `(u, v)`,
    // triangulate the compact corner polygon, and then subdivide every emitted
    // macro-triangle cleanly along its collapsed boundary chains so EVERY emitted
    // triangle has strictly positive area (zero stacked slivers) and zero T-junctions.
    let mut id_counts: BTreeMap<u32, usize> = BTreeMap::new();
    for &vid in &rem_ids {
        *id_counts.entry(vid).or_insert(0) += 1;
    }
    let is_between_collinear = |pa: [f64; 2], pb: [f64; 2], pc: [f64; 2]| -> bool {
        let abx = pb[0] - pa[0];
        let aby = pb[1] - pa[1];
        let bcx = pc[0] - pb[0];
        let bcy = pc[1] - pb[1];
        if abx * bcx + aby * bcy <= 0.0 {
            return false;
        }
        let acx = pc[0] - pa[0];
        let acy = pc[1] - pa[1];
        let ac_len2 = acx * acx + acy * acy;
        if ac_len2 <= 0.0 {
            return false;
        }
        let cross = (abx * acy - aby * acx).abs();
        cross * cross <= collinear_dist_tol * collinear_dist_tol * ac_len2
    };
    let mut edge_chains: BTreeMap<(u32, u32), Vec<u32>> = BTreeMap::new();
    if rem_ids.len() >= 4 {
        let len = rem_ids.len();
        let mut corner_indices: Vec<usize> = Vec::with_capacity(len);
        for i in 0..len {
            let prev_i = (i + len - 1) % len;
            let next_i = (i + 1) % len;
            let a = rem_ids[prev_i];
            let b = rem_ids[i];
            let c = rem_ids[next_i];
            let is_collinear_interior = a != b
                && b != c
                && c != a
                && id_counts.get(&a).copied().unwrap_or(0) == 1
                && id_counts.get(&b).copied().unwrap_or(0) == 1
                && id_counts.get(&c).copied().unwrap_or(0) == 1
                && is_between_collinear(rem_pts[prev_i], rem_pts[i], rem_pts[next_i]);
            if !is_collinear_interior {
                corner_indices.push(i);
            }
        }
        if corner_indices.len() >= 3 && corner_indices.len() < len {
            let mut reduced_ids: Vec<u32> = Vec::with_capacity(corner_indices.len());
            let mut reduced_pts: Vec<[f64; 2]> = Vec::with_capacity(corner_indices.len());
            let cn = corner_indices.len();
            for c_pos in 0..cn {
                let ci = corner_indices[c_pos];
                let cj = corner_indices[(c_pos + 1) % cn];
                let mut chain_idx = Vec::new();
                let mut k = ci;
                loop {
                    chain_idx.push(k);
                    if k == cj {
                        break;
                    }
                    k = (k + 1) % len;
                }
                let u = rem_ids[ci];
                let v = rem_ids[cj];
                let pu = rem_pts[ci];
                let pv = rem_pts[cj];
                let valid_chain = chain_idx.len() > 2
                    && u != v
                    && !edge_chains.contains_key(&(u, v))
                    && chain_idx[1..chain_idx.len() - 1]
                        .iter()
                        .all(|&mid_i| is_between_collinear(pu, rem_pts[mid_i], pv));
                if valid_chain {
                    let chain_vids: Vec<u32> = chain_idx.iter().map(|&idx| rem_ids[idx]).collect();
                    edge_chains.insert((u, v), chain_vids);
                    reduced_ids.push(u);
                    reduced_pts.push(pu);
                } else {
                    for &idx in &chain_idx[..chain_idx.len() - 1] {
                        reduced_ids.push(rem_ids[idx]);
                        reduced_pts.push(rem_pts[idx]);
                    }
                }
            }
            if reduced_ids.len() >= 3 {
                rem_ids = reduced_ids;
                rem_pts = reduced_pts;
            } else {
                edge_chains.clear();
            }
        }
    }

    let mut non_convex: Vec<usize> = Vec::new();
    let mut cursor = 0usize;

    while rem_ids.len() > 3 {
        check_cx(cx)?;
        // First collapse any consecutive duplicate vertex IDs `[..., a, a, ...]`
        // left behind after cancelling a bridge spike.
        let mut collapsed_dup = false;
        let m_pre = rem_ids.len();
        for idx in 0..m_pre {
            let next_i = (idx + 1) % m_pre;
            if rem_ids[idx] == rem_ids[next_i] {
                rem_ids.remove(next_i);
                rem_pts.remove(next_i);
                collapsed_dup = true;
                break;
            }
        }
        if collapsed_dup {
            continue;
        }
        let m = rem_ids.len();
        cursor %= m;

        // Collect all non-strictly-convex (reflex, collinear, or duplicated bridge)
        // vertex indices once per step. By Meisters' theorem, any vertex inside a
        // candidate convex ear `(a, b, c)` of a simple polygon must include at least
        // one non-strictly-convex vertex, cutting inner checks from O(m) to O(r)
        // (and to O(1) on convex polygons!).
        id_counts.clear();
        for &vid in &rem_ids {
            *id_counts.entry(vid).or_insert(0) += 1;
        }
        non_convex.clear();
        for k in 0..m {
            let pk = rem_pts[(k + m - 1) % m];
            let ck = rem_pts[k];
            let nk = rem_pts[(k + 1) % m];
            if orient2d(pk, ck, nk) != Sign::Positive
                || id_counts.get(&rem_ids[k]).copied().unwrap_or(0) > 1
            {
                non_convex.push(k);
            }
        }

        let mut found_ear: Option<(usize, [u32; 3])> = None;

        for step in 0..m {
            let idx = (cursor + step) % m;
            work += 1;
            if work > max_work {
                return Err(VoronoiCutError::TriangulationFailed(
                    "planar cap triangulation exceeded MAX_POLYGON_WORK",
                ));
            }
            let prev_i = (idx + m - 1) % m;
            let next_i = (idx + 1) % m;
            let a = rem_ids[prev_i];
            let b = rem_ids[idx];
            let c = rem_ids[next_i];
            if a == b || b == c || c == a {
                continue;
            }
            let pa = rem_pts[prev_i];
            let pb = rem_pts[idx];
            let pc = rem_pts[next_i];
            if orient2d(pa, pb, pc) != Sign::Positive {
                continue;
            }
            // Local cone checks at `prev_i` and `next_i` prevent invalid diagonals
            // across duplicated bridge vertices.
            let prev_prev = rem_pts[(prev_i + m - 1) % m];
            let next_next = rem_pts[(next_i + 1) % m];
            if !in_polygon_cone_2d_inclusive(prev_prev, pa, pb, pc) {
                continue;
            }
            if !in_polygon_cone_2d_inclusive(pb, pc, next_next, pa) {
                continue;
            }

            let mut blocked = false;
            for &k in &non_convex {
                if k == prev_i || k == idx || k == next_i {
                    continue;
                }
                let q = rem_ids[k];
                if q == a || q == b || q == c {
                    continue;
                }
                work += 1;
                if work > MAX_POLYGON_WORK {
                    return Err(VoronoiCutError::TriangulationFailed(
                        "planar cap triangulation exceeded MAX_POLYGON_WORK",
                    ));
                }
                let pq = rem_pts[k];
                if point2_bits_eq(pq, pa) || point2_bits_eq(pq, pb) || point2_bits_eq(pq, pc) {
                    continue;
                }
                if orient2d(pa, pb, pq) != Sign::Negative
                    && orient2d(pb, pc, pq) != Sign::Negative
                    && orient2d(pc, pa, pq) != Sign::Negative
                {
                    blocked = true;
                    break;
                }
            }
            if !blocked {
                found_ear = Some((idx, [a, b, c]));
                break;
            }
        }

        if let Some((at, tri)) = found_ear {
            tris.push(tri);
            rem_ids.remove(at);
            rem_pts.remove(at);
            cursor = at;
        } else {
            // Check for zero-area spike `(a, b, a)` left after collapsing a bridge.
            let mut removed_spike = false;
            for idx in 0..m {
                let prev_i = (idx + m - 1) % m;
                let next_i = (idx + 1) % m;
                if rem_ids[prev_i] == rem_ids[next_i] {
                    rem_ids.remove(idx);
                    rem_pts.remove(idx);
                    removed_spike = true;
                    break;
                }
            }
            if !removed_spike {
                // Stitch a zero-area collinear vertex WITHOUT dropping boundary edges
                // (emitting `[a, b, c]` keeps half-edge manifoldness intact with 0 T-junctions).
                let mut stitched = false;
                for idx in 0..m {
                    let prev_i = (idx + m - 1) % m;
                    let next_i = (idx + 1) % m;
                    let a = rem_ids[prev_i];
                    let b = rem_ids[idx];
                    let c = rem_ids[next_i];
                    let pa = rem_pts[prev_i];
                    let pb = rem_pts[idx];
                    let pc = rem_pts[next_i];
                    if orient2d(pa, pb, pc) == Sign::Zero && a != b && b != c && c != a {
                        tris.push([a, b, c]);
                        rem_ids.remove(idx);
                        rem_pts.remove(idx);
                        stitched = true;
                        break;
                    }
                }
                if !stitched {
                    // Tier 4a: collapse a 1-ULP foldback or micro-sliver created when
                    // multiple consecutive plane cuts intersect a straight edge with
                    // floating-point `lerp_point` rounding. Emitting `[a, b, c]` keeps
                    // every boundary half-edge paired with an exact twin (0 T-junctions).
                    let mut best_sliver: Option<(usize, f64, [u32; 3])> = None;
                    for idx in 0..m {
                        let prev_i = (idx + m - 1) % m;
                        let next_i = (idx + 1) % m;
                        let a = rem_ids[prev_i];
                        let b = rem_ids[idx];
                        let c = rem_ids[next_i];
                        if a == b || b == c || c == a {
                            continue;
                        }
                        let pa = rem_pts[prev_i];
                        let pb = rem_pts[idx];
                        let pc = rem_pts[next_i];
                        let det2 = ((pb[0] - pa[0]) * (pc[1] - pa[1])
                            - (pb[1] - pa[1]) * (pc[0] - pa[0]))
                            .abs();
                        if det2 <= sliver_det_tol {
                            let replace = match best_sliver {
                                None => true,
                                Some((_, best_d, _)) => det2 < best_d,
                            };
                            if replace {
                                best_sliver = Some((idx, det2, [a, b, c]));
                            }
                        }
                    }
                    if let Some((at, _, tri)) = best_sliver {
                        tris.push(tri);
                        rem_ids.remove(at);
                        rem_pts.remove(at);
                        stitched = true;
                    }
                }
                if !stitched {
                    // Tier 4b: relaxed positive-area ear (handles bridge-vertex local-cone
                    // grazing degeneracies) picking the strictly positive corner with fewest
                    // interior vertices.
                    let mut best_pos: Option<(usize, usize, f64, [u32; 3])> = None;
                    for idx in 0..m {
                        let prev_i = (idx + m - 1) % m;
                        let next_i = (idx + 1) % m;
                        let a = rem_ids[prev_i];
                        let b = rem_ids[idx];
                        let c = rem_ids[next_i];
                        if a == b || b == c || c == a {
                            continue;
                        }
                        let pa = rem_pts[prev_i];
                        let pb = rem_pts[idx];
                        let pc = rem_pts[next_i];
                        if orient2d(pa, pb, pc) != Sign::Positive {
                            continue;
                        }
                        let mut blockers = 0usize;
                        for k in 0..m {
                            if k == prev_i || k == idx || k == next_i {
                                continue;
                            }
                            let q = rem_ids[k];
                            if q == a || q == b || q == c {
                                continue;
                            }
                            let pq = rem_pts[k];
                            if orient2d(pa, pb, pq) == Sign::Positive
                                && orient2d(pb, pc, pq) == Sign::Positive
                                && orient2d(pc, pa, pq) == Sign::Positive
                            {
                                blockers += 1;
                            }
                        }
                        let det2 = ((pb[0] - pa[0]) * (pc[1] - pa[1])
                            - (pb[1] - pa[1]) * (pc[0] - pa[0]))
                            .abs();
                        let replace = match best_pos {
                            None => true,
                            Some((_, best_blk, best_d, _)) => {
                                blockers < best_blk || (blockers == best_blk && det2 < best_d)
                            }
                        };
                        if replace {
                            best_pos = Some((idx, blockers, det2, [a, b, c]));
                        }
                    }
                    if let Some((at, _, _, tri)) = best_pos {
                        tris.push(tri);
                        rem_ids.remove(at);
                        rem_pts.remove(at);
                        stitched = true;
                    }
                }
                if !stitched {
                    return Err(VoronoiCutError::TriangulationFailed(
                        "no valid ear found in planar cap polygon",
                    ));
                }
            }
        }
    }

    if rem_ids.len() == 3 {
        let [a, b, c] = [rem_ids[0], rem_ids[1], rem_ids[2]];
        if a != b && b != c && c != a {
            tris.push([a, b, c]);
        }
    }

    if edge_chains.is_empty() {
        unfold_planar_cap_slivers(&mut tris, project);
        return Ok(tris);
    }

    // Expand every positive-area macro-triangle along any collapsed collinear
    // boundary chains so every output triangle stays strictly positive-area and
    // preserves every original boundary half-edge with zero T-junctions.
    let mut expanded = Vec::with_capacity(n.saturating_sub(2));
    for [u, v, w] in tris {
        subdivide_triangle_with_chains([u, v, w], &mut edge_chains, &mut expanded);
    }
    unfold_planar_cap_slivers(&mut expanded, project);
    Ok(expanded)
}

/// Repair any zero- or negative-area folded micro-sliver triangles in a planar
/// cap triangulation via boundary-preserving internal diagonal flips
/// `{[u, v, x], [v, u, y]} -> {[u, y, x], [y, v, x]}`.
fn unfold_planar_cap_slivers<F>(tris: &mut [[u32; 3]], project: &F)
where
    F: Fn(u32) -> [f64; 2],
{
    let n = tris.len();
    if n < 2 {
        return;
    }
    for _pass in 0..8 {
        let mut flipped = false;
        for i in 0..n {
            let [a, b, c] = tris[i];
            if orient2d(project(a), project(b), project(c)) == Sign::Positive {
                continue;
            }
            let edges = [(a, b, c), (b, c, a), (c, a, b)];
            'edge_search: for (u, v, x) in edges {
                for j in 0..n {
                    if j == i {
                        continue;
                    }
                    let [d, e, f] = tris[j];
                    let opp = if d == v && e == u {
                        Some(f)
                    } else if e == v && f == u {
                        Some(d)
                    } else if f == v && d == u {
                        Some(e)
                    } else {
                        None
                    };
                    let Some(y) = opp else {
                        continue;
                    };
                    if y == x || orient2d(project(d), project(e), project(f)) != Sign::Positive {
                        continue;
                    }
                    if orient2d(project(u), project(y), project(x)) == Sign::Positive
                        && orient2d(project(y), project(v), project(x)) == Sign::Positive
                    {
                        tris[i] = [u, y, x];
                        tris[j] = [y, v, x];
                        flipped = true;
                        break 'edge_search;
                    }
                }
            }
        }
        if !flipped {
            break;
        }
    }
}

/// Subdivide a positive-area triangle `[u, v, w]` along 0, 1, 2, or 3 collapsed
/// strictly-collinear boundary chains without creating any zero-area triangles
/// or unmatched boundary edges.
fn subdivide_triangle_with_chains(
    [u, v, w]: [u32; 3],
    edge_chains: &mut BTreeMap<(u32, u32), Vec<u32>>,
    out: &mut Vec<[u32; 3]>,
) {
    let ab = edge_chains.remove(&(u, v));
    let bc = edge_chains.remove(&(v, w));
    let ca = edge_chains.remove(&(w, u));
    match (ab, bc, ca) {
        (None, None, None) => {
            out.push([u, v, w]);
        }
        (Some(p), None, None) => {
            for i in 0..p.len() - 1 {
                out.push([p[i], p[i + 1], w]);
            }
        }
        (None, Some(q), None) => {
            for i in 0..q.len() - 1 {
                out.push([q[i], q[i + 1], u]);
            }
        }
        (None, None, Some(r)) => {
            for i in 0..r.len() - 1 {
                out.push([r[i], r[i + 1], v]);
            }
        }
        (Some(p), Some(q), None) => {
            let q1 = q[1];
            for i in 0..p.len() - 1 {
                out.push([p[i], p[i + 1], q1]);
            }
            for j in 1..q.len() - 1 {
                out.push([u, q[j], q[j + 1]]);
            }
        }
        (None, Some(q), Some(r)) => {
            let r1 = r[1];
            for i in 0..q.len() - 1 {
                out.push([q[i], q[i + 1], r1]);
            }
            for j in 1..r.len() - 1 {
                out.push([v, r[j], r[j + 1]]);
            }
        }
        (Some(p), None, Some(r)) => {
            let p1 = p[1];
            for i in 0..r.len() - 1 {
                out.push([r[i], r[i + 1], p1]);
            }
            for j in 1..p.len() - 1 {
                out.push([w, p[j], p[j + 1]]);
            }
        }
        (Some(p), Some(q), Some(r)) => {
            let q1 = q[1];
            let r1 = r[1];
            for i in 0..p.len() - 1 {
                out.push([p[i], p[i + 1], q1]);
            }
            for j in 1..q.len() - 1 {
                out.push([q[j], q[j + 1], r1]);
            }
            for s in 1..r.len() - 1 {
                out.push([q1, r[s], r[s + 1]]);
            }
        }
    }
}

#[inline]
fn signed_area_2d(pts: &[[f64; 2]]) -> f64 {
    let n = pts.len();
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        kahan_add(&mut sum, &mut comp, a[0] * b[1] - a[1] * b[0]);
    }
    sum
}

/// Exact winding-number point-in-polygon test in 2D using [`fs_ivl::orient2d`].
fn point_in_polygon_2d_exact(p: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let n = poly.len();
    let mut winding = 0i32;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        if a[1] <= p[1] {
            if b[1] > p[1] && orient2d(a, b, p) == Sign::Positive {
                winding += 1;
            }
        } else if b[1] <= p[1] && orient2d(a, b, p) == Sign::Negative {
            winding -= 1;
        }
    }
    winding != 0
}

#[inline]
fn point_in_triangle_2d_inclusive(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    let o = orient2d(a, b, c);
    match o {
        Sign::Positive => {
            orient2d(a, b, p) != Sign::Negative
                && orient2d(b, c, p) != Sign::Negative
                && orient2d(c, a, p) != Sign::Negative
        }
        Sign::Negative => {
            orient2d(a, b, p) != Sign::Positive
                && orient2d(b, c, p) != Sign::Positive
                && orient2d(c, a, p) != Sign::Positive
        }
        Sign::Zero => false,
    }
}

/// Classify whether CCW polygon corner `prev -> v -> next` is strictly reflex
/// (> 180 deg interior angle, including a 360 deg hairpin turnaround).
#[inline]
fn is_reflex_corner_2d(prev: [f64; 2], v: [f64; 2], next: [f64; 2]) -> bool {
    match orient2d(prev, v, next) {
        Sign::Negative => true,
        Sign::Positive => false,
        Sign::Zero => {
            let d1 = [v[0] - prev[0], v[1] - prev[1]];
            let d2 = [next[0] - v[0], next[1] - v[1]];
            d1[0] * d2[0] + d1[1] * d2[1] < 0.0
        }
    }
}

/// Strict O'Rourke interior cone test at CCW vertex `v` (`prev -> v -> next`).
#[inline]
fn in_polygon_cone_2d(prev: [f64; 2], v: [f64; 2], next: [f64; 2], target: [f64; 2]) -> bool {
    if is_reflex_corner_2d(prev, v, next) {
        !(orient2d(prev, v, target) != Sign::Positive
            && orient2d(v, next, target) != Sign::Positive)
    } else {
        orient2d(prev, v, target) == Sign::Positive && orient2d(v, next, target) == Sign::Positive
    }
}

/// Inclusive cone test allowing diagonals collinear with adjacent boundary edges
/// (needed when consecutive collinear edges exist on the polygon boundary).
#[inline]
fn in_polygon_cone_2d_inclusive(
    prev: [f64; 2],
    v: [f64; 2],
    next: [f64; 2],
    target: [f64; 2],
) -> bool {
    if is_reflex_corner_2d(prev, v, next) {
        !(orient2d(prev, v, target) == Sign::Negative
            && orient2d(v, next, target) == Sign::Negative)
    } else {
        orient2d(prev, v, target) != Sign::Negative && orient2d(v, next, target) != Sign::Negative
    }
}

// ---------------------------------------------------------------------------
// Section 4: Cross-Cell `Corners` Vertex Sharing
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct CornerEntry {
    pos: Point3,
    pieces: Vec<usize>,
}

/// Deterministic 3D spatial bin map that lets distinct fracture pieces share
/// bitwise-identical canonical `Point3` coordinates across cut boundaries
/// without ever collapsing two vertices of the same piece or snapping to a grid.
#[derive(Debug, Clone)]
pub struct Corners {
    origin: Point3,
    bin: f64,
    tol_sq: f64,
    grid: BTreeMap<[i64; 3], Vec<CornerEntry>>,
    merges: usize,
    unique_count: usize,
}

impl Corners {
    /// Create a new `Corners` registry relative to `origin` with bin width `bin`
    /// and match tolerance `0.001 * bin`.
    ///
    /// # Errors
    /// Returns [`VoronoiCutError::InvalidPattern`] if `origin` is non-finite or
    /// `bin <= 0.0`.
    pub fn new(origin: Point3, bin: f64) -> Result<Self, VoronoiCutError> {
        if !(point_is_finite(origin) && bin.is_finite() && bin > 0.0) {
            return Err(VoronoiCutError::InvalidPattern(
                "Corners requires finite origin and strictly positive bin width",
            ));
        }
        let tol = 0.001 * bin;
        Ok(Self {
            origin,
            bin,
            tol_sq: tol * tol,
            grid: BTreeMap::new(),
            merges: 0,
            unique_count: 0,
        })
    }

    /// Canonicalize `point` for `piece_id`, searching the deterministic
    /// `3 x 3 x 3` neighborhood of `[i64; 3]` bins around `point`.
    ///
    /// Guarantees:
    /// - Never merges two distinct vertices belonging to the same `piece_id`.
    /// - Never snaps a vertex to a grid (every canonical coordinate is the exact
    ///   original `Point3` of the first piece that inserted it).
    pub fn canonicalize(&mut self, piece_id: usize, point: Point3) -> Point3 {
        let base = self.key_for(point);
        let mut best: Option<([i64; 3], usize, f64)> = None;
        for dx in -1..=1_i64 {
            for dy in -1..=1_i64 {
                for dz in -1..=1_i64 {
                    let key = [
                        base[0].saturating_add(dx),
                        base[1].saturating_add(dy),
                        base[2].saturating_add(dz),
                    ];
                    let Some(entries) = self.grid.get(&key) else {
                        continue;
                    };
                    for (ei, entry) in entries.iter().enumerate() {
                        // Strict non-collapse invariant inside the same piece.
                        if entry.pieces.contains(&piece_id) {
                            continue;
                        }
                        let d2 = dist_sq(point, entry.pos);
                        if d2 <= self.tol_sq {
                            let replace = match best {
                                None => true,
                                Some((_, _, bd2)) => d2 < bd2,
                            };
                            if replace {
                                best = Some((key, ei, d2));
                            }
                        }
                    }
                }
            }
        }

        if let Some((key, ei, _)) = best {
            let entry = &mut self.grid.get_mut(&key).expect("matched key exists")[ei];
            entry.pieces.push(piece_id);
            let canonical = entry.pos;
            if canonical.x.to_bits() != point.x.to_bits()
                || canonical.y.to_bits() != point.y.to_bits()
                || canonical.z.to_bits() != point.z.to_bits()
            {
                self.merges += 1;
            }
            return canonical;
        }

        self.grid.entry(base).or_default().push(CornerEntry {
            pos: point,
            pieces: vec![piece_id],
        });
        self.unique_count += 1;
        point
    }

    /// Number of vertex coordinates adjusted to match an existing cross-cell corner.
    #[must_use]
    pub const fn merges(&self) -> usize {
        self.merges
    }

    /// Number of distinct canonical corners registered.
    #[must_use]
    pub const fn unique_corners(&self) -> usize {
        self.unique_count
    }

    #[inline]
    fn key_for(&self, p: Point3) -> [i64; 3] {
        [
            ((p.x - self.origin.x) / self.bin).floor() as i64,
            ((p.y - self.origin.y) / self.bin).floor() as i64,
            ((p.z - self.origin.z) / self.bin).floor() as i64,
        ]
    }
}

/// Simple deterministic spatial welder used internally by `subtract_convex_polyhedron`.
struct SpatialWelder {
    origin: Point3,
    tol: f64,
    tol_sq: f64,
    grid: BTreeMap<[i64; 3], Vec<u32>>,
}

impl SpatialWelder {
    fn new(origin: Point3, tol: f64) -> Self {
        let safe_tol = tol.max(1e-15);
        Self {
            origin,
            tol: safe_tol,
            tol_sq: safe_tol * safe_tol,
            grid: BTreeMap::new(),
        }
    }

    fn insert(&mut self, p: Point3, positions: &mut Vec<Point3>) -> u32 {
        let base = [
            ((p.x - self.origin.x) / self.tol).floor() as i64,
            ((p.y - self.origin.y) / self.tol).floor() as i64,
            ((p.z - self.origin.z) / self.tol).floor() as i64,
        ];
        let mut best: Option<(u32, f64)> = None;
        for dx in -1..=1_i64 {
            for dy in -1..=1_i64 {
                for dz in -1..=1_i64 {
                    let key = [
                        base[0].saturating_add(dx),
                        base[1].saturating_add(dy),
                        base[2].saturating_add(dz),
                    ];
                    if let Some(ids) = self.grid.get(&key) {
                        for &id in ids {
                            let d2 = dist_sq(p, positions[id as usize]);
                            if d2 <= self.tol_sq {
                                let replace = match best {
                                    None => true,
                                    Some((bid, bd2)) => {
                                        d2 < bd2
                                            || (d2.total_cmp(&bd2) == Ordering::Equal && id < bid)
                                    }
                                };
                                if replace {
                                    best = Some((id, d2));
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Some((id, _)) = best {
            return id;
        }
        let id = positions.len() as u32;
        positions.push(p);
        self.grid.entry(base).or_default().push(id);
        id
    }
}

// ---------------------------------------------------------------------------
// Section 5: Hierarchical Padded-Window Subdivision & Top-Level `voronoi_cut`
// ---------------------------------------------------------------------------

/// Cut an arbitrary closed outward-oriented manifold [`Soup`] into watertight
/// anisotropic Voronoi fragments with exact shared-area bonds and cross-cell
/// `Corners` vertex sharing.
///
/// # Errors
/// Refuses open, non-manifold, disconnected, non-finite, or non-positive-volume
/// source meshes; invalid patterns or site counts; duplicate metric-projected
/// explicit sites; budget exhaustion; volume-conservation drift above `1e-10`;
/// and cancellation.
pub fn voronoi_cut(
    source: &Soup,
    config: &VoronoiCutConfig,
    cx: &Cx<'_>,
) -> Result<VoronoiCutResult, VoronoiCutError> {
    let tagged = TaggedMesh::from_soup(source);
    voronoi_cut_tagged(&tagged, config, cx)
}

/// Same as [`voronoi_cut`], accepting a pre-tagged [`TaggedMesh`] so multi-generation
/// fracture pipelines preserve original exterior `source_face` provenance across cuts.
///
/// # Errors
/// Same structured refusal contract as [`voronoi_cut`].
#[allow(clippy::too_many_lines)]
pub fn voronoi_cut_tagged(
    source: &TaggedMesh,
    config: &VoronoiCutConfig,
    cx: &Cx<'_>,
) -> Result<VoronoiCutResult, VoronoiCutError> {
    check_cx(cx)?;
    let validated = validate_source_mesh(source, cx)?;
    let origin = validated.aabb.min;
    let diag = validated.diag;
    let eps = diag * 1e-8;

    // Shift into origin-relative local frame `[0, span]` for full 53-bit precision
    // even when the source lives at `1e9 m` world coordinates.
    let neg_origin = Vec3::new(-origin.x, -origin.y, -origin.z);
    let pos_origin = Vec3::new(origin.x, origin.y, origin.z);

    let mut local_source = source.clone();
    local_source.translate(neg_origin);
    let local_aabb = Aabb {
        min: Point3::new(0.0, 0.0, 0.0),
        max: validated.aabb.max.offset(neg_origin),
    };

    // Generate sites in world coordinates, then shift into local coordinates for clipping.
    let world_sites = VoronoiSites::generate(
        validated.aabb,
        &config.pattern,
        config.seed,
        &config.budget,
        cx,
    )?;
    let local_site_pts: Vec<Point3> = world_sites
        .sites()
        .iter()
        .map(|&p| p.offset(neg_origin))
        .collect();
    let mut local_sites = VoronoiSites::from_raw_sites(
        local_site_pts,
        world_sites.metric(),
        matches!(config.pattern, FracturePattern::ExplicitSites { .. }),
        cx,
    )?;

    // Build all nearest-neighbor-pruned convex Voronoi cells inside padded envelope.
    let envelope = local_aabb.inflate(16.0 * eps);
    let n_sites = local_sites.len();
    let mut cells: Vec<ConvexCell> = Vec::with_capacity(n_sites);
    let mut cell_aabbs: Vec<Option<Aabb>> = Vec::with_capacity(n_sites);
    for site_idx in 0..n_sites {
        check_cx(cx)?;
        let cell = build_voronoi_cell(&local_sites, site_idx, envelope, eps, cx)?;
        let opt_box = if cell.vertices.is_empty() {
            None
        } else {
            Some(cell.bounds)
        };
        cell_aabbs.push(opt_box);
        cells.push(cell);
    }

    // Reuse KD-tree as BVH over actual clipped Voronoi cell AABBs.
    local_sites.populate_cell_aabbs(&cell_aabbs);

    // Traverse top-down with hierarchical padded-window subdivision (or flat leaf clipping)
    // using untriangulated planar polygons (`PolyMesh`) throughout clipping so NO artificial
    // intermediate quad diagonals can ever split shared Voronoi bond boundaries!
    let local_poly = PolyMesh::from_tagged_mesh(&local_source);
    let mut raw_site_meshes: Vec<Vec<TaggedMesh>> = vec![Vec::new(); n_sites];
    let mut window_clips_performed = 0usize;
    let mut clip_face_tests = 0usize;
    let mut budget_tracker = OutputBudgetTracker::new(config.budget);

    if config.use_hierarchical_windows {
        let mut ctx = WindowTraverseCtx {
            sites: &local_sites,
            cells: &cells,
            eps,
            vol_floor: diag * diag * diag * 1e-18,
            policy: config.disconnected_policy,
            raw_site_meshes: &mut raw_site_meshes,
            window_clips_performed: &mut window_clips_performed,
            clip_face_tests: &mut clip_face_tests,
            budget_tracker: &mut budget_tracker,
        };
        traverse_window_bvh(&mut ctx, local_sites.root, &local_poly, local_aabb, cx)?;
    } else {
        let vol_floor = diag * diag * diag * 1e-18;
        for site_idx in 0..n_sites {
            check_cx(cx)?;
            let cell = &cells[site_idx];
            if cell.vertices.is_empty() || !aabbs_overlap(&local_aabb, &cell.bounds) {
                continue;
            }
            intersect_leaf_cell(
                &local_poly,
                cell,
                vol_floor,
                config.disconnected_policy,
                &mut raw_site_meshes[site_idx],
                &mut clip_face_tests,
                &mut budget_tracker,
                cx,
            )?;
        }
    }

    // Assemble canonical pieces in `(site_id, component_id)` order, shift back to
    // world coordinates, and unify cross-cell vertices through `Corners`.
    let mut corners = Corners::new(origin, eps)?;
    let mut pieces: Vec<VoronoiPiece> = Vec::new();
    let mut site_to_pieces: Vec<Vec<usize>> = vec![Vec::new(); n_sites];

    for (site_id, meshes) in raw_site_meshes.into_iter().enumerate() {
        check_cx(cx)?;
        for (component_id, mut mesh) in meshes.into_iter().enumerate() {
            let piece_id = pieces.len();
            mesh.translate(pos_origin);
            for p in &mut mesh.positions {
                *p = corners.canonicalize(piece_id, *p);
            }
            let (volume_m3, centroid_m) = mesh.volume_and_centroid();
            if !(volume_m3.is_finite() && volume_m3 > 0.0) {
                continue;
            }
            site_to_pieces[site_id].push(piece_id);
            pieces.push(VoronoiPiece {
                piece_id,
                site_id,
                component_id,
                mesh,
                volume_m3,
                centroid_m,
            });
        }
    }

    // Extract exact shared-area bonds across recorded active cutting planes (`i < j`).
    let mut bonds: Vec<VoronoiBond> = Vec::new();
    let area_floor = eps * eps;
    for (i, cell) in cells.iter().enumerate() {
        check_cx(cx)?;
        if site_to_pieces[i].is_empty() {
            continue;
        }
        for acp in &cell.cut_planes {
            let j = acp.neighbor;
            if i >= j || site_to_pieces[j].is_empty() {
                continue;
            }
            // Translate cell cutting plane from local coordinates back to world coordinates.
            let world_plane = acp.plane.translated(pos_origin);
            extract_bonds_for_plane_pair(
                &pieces,
                &site_to_pieces[i],
                &site_to_pieces[j],
                world_plane,
                eps,
                area_floor,
                &mut bonds,
            );
        }
    }
    bonds.sort_by_key(|b| (b.piece_a, b.piece_b));

    budget_tracker.check_bonds(bonds.len())?;

    // Accounting & fail-closed volume conservation verification.
    let mut total_piece_volume = 0.0_f64;
    let mut vol_comp = 0.0_f64;
    let mut total_ext_area = 0.0_f64;
    let mut ext_comp = 0.0_f64;
    let mut total_verts = 0usize;
    let mut total_tris = 0usize;
    for piece in &pieces {
        kahan_add(&mut total_piece_volume, &mut vol_comp, piece.volume_m3);
        kahan_add(
            &mut total_ext_area,
            &mut ext_comp,
            piece.mesh.exterior_surface_area(),
        );
        total_verts += piece.mesh.positions.len();
        total_tris += piece.mesh.triangles.len();
    }
    let mut total_bond_area = 0.0_f64;
    let mut bond_comp = 0.0_f64;
    for b in &bonds {
        kahan_add(&mut total_bond_area, &mut bond_comp, b.area_m2);
    }

    let volume_abs_error = (total_piece_volume - validated.volume).abs();
    let volume_rel_error = volume_abs_error / validated.volume;
    if !(volume_rel_error.is_finite() && volume_rel_error <= VOLUME_CONSERVATION_REL_TOL) {
        return Err(VoronoiCutError::VolumeConservationFailed {
            rel_error: volume_rel_error,
            limit: VOLUME_CONSERVATION_REL_TOL,
        });
    }

    let receipt = VoronoiCutReceipt {
        source_volume_m3: validated.volume,
        total_piece_volume_m3: total_piece_volume,
        volume_abs_error_m3: volume_abs_error,
        volume_rel_error,
        source_surface_area_m2: validated.surface_area,
        exterior_surface_area_m2: total_ext_area,
        total_bond_area_m2: total_bond_area,
        site_count: n_sites,
        piece_count: pieces.len(),
        bond_count: bonds.len(),
        total_output_vertices: total_verts,
        total_output_triangles: total_tris,
        shared_corner_merges: corners.merges(),
        window_clips_performed,
        clip_face_tests,
        seed: config.seed,
    };

    Ok(VoronoiCutResult {
        sites: world_sites.sites,
        metric: world_sites.metric,
        pieces,
        bonds,
        receipt,
    })
}

struct WindowTraverseCtx<'a> {
    sites: &'a VoronoiSites,
    cells: &'a [ConvexCell],
    eps: f64,
    vol_floor: f64,
    policy: DisconnectedPiecePolicy,
    raw_site_meshes: &'a mut [Vec<TaggedMesh>],
    window_clips_performed: &'a mut usize,
    clip_face_tests: &'a mut usize,
    budget_tracker: &'a mut OutputBudgetTracker,
}

#[derive(Clone)]
struct PolyFace {
    verts: Vec<u32>,
    source_face: Option<u32>,
    normal: Vec3,
}

#[derive(Clone)]
struct PolyMesh {
    positions: Vec<Point3>,
    faces: Vec<PolyFace>,
}

impl PolyMesh {
    fn from_tagged_mesh(mesh: &TaggedMesh) -> Self {
        let mut faces = Vec::with_capacity(mesh.triangles.len());
        for (ti, &[i0, i1, i2]) in mesh.triangles.iter().enumerate() {
            let p0 = mesh.positions[i0 as usize];
            let p1 = mesh.positions[i1 as usize];
            let p2 = mesh.positions[i2 as usize];
            let n = cross(p1.delta_from(p0), p2.delta_from(p0));
            let n_len = det_sqrt(n.dot(n));
            let normal = if n_len > 0.0 {
                n.scale(1.0 / n_len)
            } else {
                Vec3::new(0.0, 0.0, 1.0)
            };
            faces.push(PolyFace {
                verts: vec![i0, i1, i2],
                source_face: mesh.source_face[ti],
                normal,
            });
        }
        Self {
            positions: mesh.positions.clone(),
            faces,
        }
    }

    fn num_faces(&self) -> usize {
        self.faces.len()
    }

    fn aabb(&self) -> Option<Aabb> {
        if self.faces.is_empty() || self.positions.is_empty() {
            return None;
        }
        let mut min = Point3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut max = Point3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for f in &self.faces {
            for &vi in &f.verts {
                let p = self.positions[vi as usize];
                min.x = min.x.min(p.x);
                min.y = min.y.min(p.y);
                min.z = min.z.min(p.z);
                max.x = max.x.max(p.x);
                max.y = max.y.max(p.y);
                max.z = max.z.max(p.z);
            }
        }
        Some(Aabb { min, max })
    }

    fn triangulate_face(
        positions: &[Point3],
        face: &PolyFace,
        cx: &Cx<'_>,
    ) -> Result<Vec<[u32; 3]>, VoronoiCutError> {
        let n = face.verts.len();
        if n < 3 {
            return Ok(Vec::new());
        }
        if n == 3 {
            return Ok(vec![[face.verts[0], face.verts[1], face.verts[2]]]);
        }
        let (e1, e2) = orthonormal_basis(face.normal);
        let anchor = positions[face.verts[0] as usize];
        let project = |vi: u32| -> [f64; 2] {
            let d = positions[vi as usize].delta_from(anchor);
            [d.dot(e1), d.dot(e2)]
        };
        if n <= MAX_POLYGON_VERTICES
            && let Ok(tris) = triangulate_polygon(positions, &face.verts)
            && tris
                .iter()
                .all(|&[a, b, c]| orient2d(project(a), project(b), project(c)) == Sign::Positive)
        {
            return Ok(tris);
        }
        ear_clip_exact_2d(&face.verts, &project, cx)
    }

    #[allow(clippy::too_many_lines)]
    fn clip_by_plane(
        &mut self,
        plane: CutPlane,
        clip_face_tests: &mut usize,
        cx: &Cx<'_>,
    ) -> Result<bool, VoronoiCutError> {
        check_cx(cx)?;
        if self.faces.is_empty() {
            return Ok(false);
        }
        let Some(bounds) = self.aabb() else {
            self.faces.clear();
            return Ok(false);
        };
        let (aabb_min_d, aabb_max_d) = plane_aabb_distance_bounds(plane, &bounds);
        if aabb_min_d > 0.0 {
            return Ok(true);
        }
        if aabb_max_d < 0.0 {
            self.faces.clear();
            return Ok(false);
        }
        *clip_face_tests = clip_face_tests.saturating_add(self.faces.len());
        let diag = bounds.max.delta_from(bounds.min).norm().max(1e-12);
        let eps = 1e-12 * diag;

        let n_orig = self.positions.len();
        let mut dists = Vec::with_capacity(n_orig);
        let mut signs = Vec::with_capacity(n_orig);
        for &p in &self.positions {
            let d = plane.distance_eft(p);
            dists.push(d);
            let s = if d > eps {
                1i8
            } else if d < -eps {
                -1i8
            } else {
                0i8
            };
            signs.push(s);
        }

        // Canonical geometric endpoint ordering for bitwise-identical cut points across
        // opposite-side shards regardless of local vertex indices or plane orientation.
        let ordered_edge_lerp = |p_u: Point3, d_u: f64, p_v: Point3, d_v: f64| -> Point3 {
            let ku = (p_u.x.to_bits(), p_u.y.to_bits(), p_u.z.to_bits());
            let kv = (p_v.x.to_bits(), p_v.y.to_bits(), p_v.z.to_bits());
            let (p_lo, d_lo, p_hi, d_hi) = if ku <= kv {
                (p_u, d_u, p_v, d_v)
            } else {
                (p_v, d_v, p_u, d_u)
            };
            let t = (d_lo / (d_lo - d_hi)).clamp(0.0, 1.0);
            lerp_point(p_lo, p_hi, t)
        };

        // Promote any endpoint whose edge-plane intersection collapses bitwise onto it
        // (essential at large world offsets to avoid zero-length edges / duplicate vertices).
        loop {
            let mut promoted = false;
            for face in &self.faces {
                let m = face.verts.len();
                for i in 0..m {
                    let u = face.verts[i];
                    let v = face.verts[(i + 1) % m];
                    let su = signs[u as usize];
                    let sv = signs[v as usize];
                    if (su > 0 && sv < 0) || (su < 0 && sv > 0) {
                        let p_u = self.positions[u as usize];
                        let p_v = self.positions[v as usize];
                        let p = ordered_edge_lerp(p_u, dists[u as usize], p_v, dists[v as usize]);
                        if point_bits_eq(p, p_u) {
                            signs[u as usize] = 0;
                            dists[u as usize] = 0.0;
                            promoted = true;
                        } else if point_bits_eq(p, p_v) {
                            signs[v as usize] = 0;
                            dists[v as usize] = 0.0;
                            promoted = true;
                        }
                    }
                }
            }
            if !promoted {
                break;
            }
        }
        let mut is_on_plane: Vec<bool> = signs.iter().map(|&s| s == 0).collect();

        let mut shared_positions = core::mem::take(&mut self.positions);
        let mut edge_cut: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        let mut kept_faces: Vec<PolyFace> = Vec::with_capacity(self.faces.len());
        let old_faces = core::mem::take(&mut self.faces);

        let mut clip_convex_loop = |verts: &[u32],
                                    sf: Option<u32>,
                                    normal: Vec3,
                                    shared_positions: &mut Vec<Point3>,
                                    is_on_plane: &mut Vec<bool>,
                                    edge_cut: &mut BTreeMap<(u32, u32), u32>|
         -> Option<PolyFace> {
            let m = verts.len();
            let mut out: Vec<u32> = Vec::with_capacity(m + 2);
            for i in 0..m {
                let u = verts[i];
                let v = verts[(i + 1) % m];
                let su = signs[u as usize];
                let sv = signs[v as usize];
                if su >= 0 {
                    if out.last().copied() != Some(u) {
                        out.push(u);
                    }
                }
                if (su > 0 && sv < 0) || (su < 0 && sv > 0) {
                    let key = (u.min(v), u.max(v));
                    let w = *edge_cut.entry(key).or_insert_with(|| {
                        let (lo, hi) = key;
                        let p = ordered_edge_lerp(
                            shared_positions[lo as usize],
                            dists[lo as usize],
                            shared_positions[hi as usize],
                            dists[hi as usize],
                        );
                        let id = shared_positions.len() as u32;
                        shared_positions.push(p);
                        is_on_plane.push(true);
                        id
                    });
                    if out.last().copied() != Some(w) {
                        out.push(w);
                    }
                }
            }
            if out.len() >= 2 && out.first() == out.last() {
                out.pop();
            }
            if out.len() >= 3 {
                Some(PolyFace {
                    verts: out,
                    source_face: sf,
                    normal,
                })
            } else {
                None
            }
        };

        for (fi, face) in old_faces.into_iter().enumerate() {
            if fi.trailing_zeros() >= 10 {
                check_cx(cx)?;
            }
            let mut n_pos = 0usize;
            let mut n_neg = 0usize;
            for &vi in &face.verts {
                let s = signs[vi as usize];
                if s > 0 {
                    n_pos += 1;
                } else if s < 0 {
                    n_neg += 1;
                }
            }
            if n_neg == 0 && n_pos > 0 {
                kept_faces.push(face);
                continue;
            }
            if n_pos == 0 && n_neg > 0 {
                continue;
            }
            if n_pos == 0 && n_neg == 0 {
                if face.normal.dot(plane.normal) < 0.0 {
                    kept_faces.push(face);
                }
                continue;
            }
            // Count `>= 0 -> < 0` exits along the face boundary. Any convex polygon
            // has at most 1 exit; non-convex faces with >1 exit are triangulated
            // locally into convex triangles before clipping.
            let m = face.verts.len();
            let exits = (0..m)
                .filter(|&i| signs[face.verts[i] as usize] >= 0 && signs[face.verts[(i + 1) % m] as usize] < 0)
                .count();
            if exits <= 1 {
                if let Some(clipped) = clip_convex_loop(
                    &face.verts,
                    face.source_face,
                    face.normal,
                    &mut shared_positions,
                    &mut is_on_plane,
                    &mut edge_cut,
                ) {
                    kept_faces.push(clipped);
                }
            } else {
                let tris = Self::triangulate_face(&shared_positions, &face, cx)?;
                for tri in tris {
                    let mut tp = 0usize;
                    let mut tn = 0usize;
                    for vi in tri {
                        let s = signs[vi as usize];
                        if s > 0 {
                            tp += 1;
                        } else if s < 0 {
                            tn += 1;
                        }
                    }
                    if tn == 0 && tp > 0 {
                        kept_faces.push(PolyFace {
                            verts: tri.to_vec(),
                            source_face: face.source_face,
                            normal: face.normal,
                        });
                    } else if tp > 0 && tn > 0
                        && let Some(clipped) = clip_convex_loop(
                            &tri,
                            face.source_face,
                            face.normal,
                            &mut shared_positions,
                            &mut is_on_plane,
                            &mut edge_cut,
                        )
                    {
                        kept_faces.push(clipped);
                    }
                }
            }
        }

        if kept_faces.is_empty() {
            self.positions.clear();
            self.faces.clear();
            return Ok(false);
        }

        // Extract open plane-incident boundary edges from kept polygons.
        let mut plane_edge_balance: BTreeMap<(u32, u32), i32> = BTreeMap::new();
        for face in &kept_faces {
            let m = face.verts.len();
            for i in 0..m {
                let u = face.verts[i];
                let v = face.verts[(i + 1) % m];
                if is_on_plane[u as usize] && is_on_plane[v as usize] && u != v {
                    if u < v {
                        *plane_edge_balance.entry((u, v)).or_insert(0) += 1;
                    } else {
                        *plane_edge_balance.entry((v, u)).or_insert(0) -= 1;
                    }
                }
            }
        }
        let mut cap_edges: Vec<(u32, u32)> = Vec::new();
        for (&(lo, hi), &bal) in &plane_edge_balance {
            if bal > 0 {
                for _ in 0..bal {
                    cap_edges.push((hi, lo));
                }
            } else if bal < 0 {
                for _ in 0..(-bal) {
                    cap_edges.push((lo, hi));
                }
            }
        }
        if !cap_edges.is_empty() {
            let cap_normal = Vec3::new(-plane.normal.x, -plane.normal.y, -plane.normal.z);
            let (outers, outer_holes, sliver_loops, project) =
                extract_cap_loops_and_holes(&shared_positions, &cap_edges, cap_normal, cx)?;
            for (oi, outer) in outers.into_iter().enumerate() {
                let holes = &outer_holes[oi];
                if holes.is_empty() {
                    kept_faces.push(PolyFace {
                        verts: outer,
                        source_face: None,
                        normal: cap_normal,
                    });
                } else {
                    let merged = bridge_holes_into_outer(outer, holes, &project, cx)?;
                    let tris = ear_clip_exact_2d(&merged, &project, cx)?;
                    for t in tris {
                        kept_faces.push(PolyFace {
                            verts: t.to_vec(),
                            source_face: None,
                            normal: cap_normal,
                        });
                    }
                }
            }
            for sliver in sliver_loops {
                if sliver.len() < 3 {
                    continue;
                }
                let tris = ear_clip_exact_2d(&sliver, &project, cx).unwrap_or_else(|_| {
                    let mut fan = Vec::with_capacity(sliver.len().saturating_sub(2));
                    for k in 1..sliver.len() - 1 {
                        let a = sliver[0];
                        let b = sliver[k];
                        let c = sliver[k + 1];
                        if a != b && b != c && c != a {
                            fan.push([a, b, c]);
                        }
                    }
                    fan
                });
                for t in tris {
                    kept_faces.push(PolyFace {
                        verts: t.to_vec(),
                        source_face: None,
                        normal: cap_normal,
                    });
                }
            }
        }

        // Compact vertex buffer in deterministic traversal order.
        let mut remap = vec![u32::MAX; shared_positions.len()];
        let mut compacted = Vec::new();
        for face in &mut kept_faces {
            for vi in &mut face.verts {
                let old = *vi as usize;
                let new_id = if remap[old] == u32::MAX {
                    let id = compacted.len() as u32;
                    compacted.push(shared_positions[old]);
                    remap[old] = id;
                    id
                } else {
                    remap[old]
                };
                *vi = new_id;
            }
        }
        self.positions = compacted;
        self.faces = kept_faces;
        Ok(true)
    }

    fn into_tagged_mesh(self, cx: &Cx<'_>) -> Result<TaggedMesh, VoronoiCutError> {
        let mut triangles = Vec::with_capacity(self.faces.len() * 2);
        let mut source_face = Vec::with_capacity(self.faces.len() * 2);
        for (fi, face) in self.faces.iter().enumerate() {
            if fi.trailing_zeros() >= 10 {
                check_cx(cx)?;
            }
            let tris = Self::triangulate_face(&self.positions, face, cx)?;
            for t in tris {
                triangles.push(t);
                source_face.push(face.source_face);
            }
        }
        Ok(TaggedMesh {
            positions: self.positions,
            triangles,
            source_face,
        })
    }
}

fn traverse_window_bvh(
    ctx: &mut WindowTraverseCtx<'_>,
    node_idx: usize,
    parent_solid: &PolyMesh,
    parent_aabb: Aabb,
    cx: &Cx<'_>,
) -> Result<(), VoronoiCutError> {
    check_cx(cx)?;
    let node = &ctx.sites.nodes[node_idx];
    if !aabb_is_nonempty(&node.cell_aabb) || !aabbs_overlap(&parent_aabb, &node.cell_aabb) {
        return Ok(());
    }

    match node.kind {
        KdKind::Leaf { site_idx } => {
            let cell = &ctx.cells[site_idx];
            if cell.vertices.is_empty() {
                return Ok(());
            }
            intersect_leaf_cell(
                parent_solid,
                cell,
                ctx.vol_floor,
                ctx.policy,
                &mut ctx.raw_site_meshes[site_idx],
                ctx.clip_face_tests,
                ctx.budget_tracker,
                cx,
            )
        }
        KdKind::Internal { left, right } => {
            let should_window = parent_solid.num_faces() > WINDOW_SUBDIV_TRIANGLE_THRESHOLD
                && !aabb_contains_aabb(&node.cell_aabb, &parent_aabb);

            if should_window {
                let win = node.cell_aabb.inflate(16.0 * ctx.eps);
                if let Some((clipped, did_clip)) = clip_solid_to_aabb_window(
                    parent_solid,
                    parent_aabb,
                    win,
                    ctx.clip_face_tests,
                    cx,
                )? {
                    if did_clip {
                        *ctx.window_clips_performed += 1;
                    }
                    if let Some(sub_aabb) = clipped.aabb() {
                        traverse_window_bvh(ctx, left, &clipped, sub_aabb, cx)?;
                        traverse_window_bvh(ctx, right, &clipped, sub_aabb, cx)?;
                    }
                }
            } else {
                traverse_window_bvh(ctx, left, parent_solid, parent_aabb, cx)?;
                traverse_window_bvh(ctx, right, parent_solid, parent_aabb, cx)?;
            }
            Ok(())
        }
    }
}

fn clip_solid_to_aabb_window(
    solid: &PolyMesh,
    solid_aabb: Aabb,
    win: Aabb,
    clip_face_tests: &mut usize,
    cx: &Cx<'_>,
) -> Result<Option<(PolyMesh, bool)>, VoronoiCutError> {
    let min_planes = [
        (
            solid_aabb.min.x < win.min.x,
            CutPlane::from_unit_normal_offset(Vec3::new(1.0, 0.0, 0.0), win.min.x),
        ),
        (
            solid_aabb.max.x > win.max.x,
            CutPlane::from_unit_normal_offset(Vec3::new(-1.0, 0.0, 0.0), -win.max.x),
        ),
        (
            solid_aabb.min.y < win.min.y,
            CutPlane::from_unit_normal_offset(Vec3::new(0.0, 1.0, 0.0), win.min.y),
        ),
        (
            solid_aabb.max.y > win.max.y,
            CutPlane::from_unit_normal_offset(Vec3::new(0.0, -1.0, 0.0), -win.max.y),
        ),
        (
            solid_aabb.min.z < win.min.z,
            CutPlane::from_unit_normal_offset(Vec3::new(0.0, 0.0, 1.0), win.min.z),
        ),
        (
            solid_aabb.max.z > win.max.z,
            CutPlane::from_unit_normal_offset(Vec3::new(0.0, 0.0, -1.0), -win.max.z),
        ),
    ];

    let mut current: Option<PolyMesh> = None;
    let mut did_clip = false;
    for (needed, plane) in min_planes {
        if !needed {
            continue;
        }
        check_cx(cx)?;
        let poly = current.get_or_insert_with(|| solid.clone());
        if !poly.clip_by_plane(plane, clip_face_tests, cx)? {
            return Ok(None);
        }
        did_clip = true;
    }
    match current {
        Some(m) => Ok(Some((m, did_clip))),
        None => Ok(Some((solid.clone(), false))),
    }
}

fn intersect_leaf_cell(
    local_solid: &PolyMesh,
    cell: &ConvexCell,
    vol_floor: f64,
    policy: DisconnectedPiecePolicy,
    out_slot: &mut Vec<TaggedMesh>,
    clip_face_tests: &mut usize,
    budget_tracker: &mut OutputBudgetTracker,
    cx: &Cx<'_>,
) -> Result<(), VoronoiCutError> {
    let mut poly = local_solid.clone();
    for acp in &cell.cut_planes {
        check_cx(cx)?;
        if !poly.clip_by_plane(acp.plane, clip_face_tests, cx)? {
            return Ok(());
        }
    }
    if poly.faces.is_empty() {
        return Ok(());
    }
    let mesh = poly.into_tagged_mesh(cx)?;
    if mesh.triangles.is_empty() {
        return Ok(());
    }

    let components: Vec<TaggedMesh> = mesh
        .split_connected_components()
        .into_iter()
        .filter(|c| c.signed_volume() > vol_floor)
        .collect();
    if components.is_empty() {
        return Ok(());
    }
    if components.len() > 1 && policy == DisconnectedPiecePolicy::Refuse {
        return Err(VoronoiCutError::DisconnectedShard {
            site_id: cell.site_idx,
            component_count: components.len(),
        });
    }
    for comp in &components {
        budget_tracker.record_piece(comp)?;
    }
    *out_slot = components;
    Ok(())
}

// ---------------------------------------------------------------------------
// Section 6: Exact Shared-Area Bond Extraction
// ---------------------------------------------------------------------------

struct PlanePatchSummary {
    piece_id: usize,
    area_m2: f64,
    anchor_m: Point3,
    /// Exact canonical vertex bit-keys lying on the cut plane for mating multi-component matching.
    vertex_bits: BTreeSet<[u64; 3]>,
    plane_aabb: Aabb,
}

fn summarize_piece_on_plane(
    piece: &VoronoiPiece,
    plane: CutPlane,
    expected_outward_dir: Vec3,
    eps: f64,
) -> Option<PlanePatchSummary> {
    let mut area_sum = 0.0_f64;
    let mut area_comp = 0.0_f64;
    let mut cx = 0.0_f64;
    let mut cy = 0.0_f64;
    let mut cz = 0.0_f64;
    let mut vbits = BTreeSet::new();
    let mut min = Point3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut max = Point3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);

    for (fi, &[ia, ib, ic]) in piece.mesh.triangles.iter().enumerate() {
        // Strictly exclude original exterior surface triangles (`source_face.is_some()`).
        if piece.mesh.source_face[fi].is_some() {
            continue;
        }
        let pa = piece.mesh.positions[ia as usize];
        let pb = piece.mesh.positions[ib as usize];
        let pc = piece.mesh.positions[ic as usize];
        if plane.distance_eft(pa).abs() >= eps
            || plane.distance_eft(pb).abs() >= eps
            || plane.distance_eft(pc).abs() >= eps
        {
            continue;
        }
        let n2 = cross(pb.delta_from(pa), pc.delta_from(pa));
        if n2.dot(expected_outward_dir) <= 0.0 {
            continue;
        }
        let area = 0.5 * det_sqrt(n2.dot(n2));
        if area <= 0.0 {
            continue;
        }
        kahan_add(&mut area_sum, &mut area_comp, area);
        cx += area * (pa.x + pb.x + pc.x) / 3.0;
        cy += area * (pa.y + pb.y + pc.y) / 3.0;
        cz += area * (pa.z + pb.z + pc.z) / 3.0;
        for p in [pa, pb, pc] {
            vbits.insert([p.x.to_bits(), p.y.to_bits(), p.z.to_bits()]);
            min.x = min.x.min(p.x);
            min.y = min.y.min(p.y);
            min.z = min.z.min(p.z);
            max.x = max.x.max(p.x);
            max.y = max.y.max(p.y);
            max.z = max.z.max(p.z);
        }
    }

    if area_sum <= 0.0 {
        return None;
    }
    Some(PlanePatchSummary {
        piece_id: piece.piece_id,
        area_m2: area_sum,
        anchor_m: Point3::new(cx / area_sum, cy / area_sum, cz / area_sum),
        vertex_bits: vbits,
        plane_aabb: Aabb { min, max },
    })
}

fn extract_bonds_for_plane_pair(
    pieces: &[VoronoiPiece],
    pieces_a: &[usize],
    pieces_b: &[usize],
    plane: CutPlane,
    eps: f64,
    area_floor: f64,
    bonds: &mut Vec<VoronoiBond>,
) {
    // `plane.normal` points inward to site `i` (`pieces_a`), so outward cut faces
    // of `pieces_a` point along `-plane.normal`, and those of `pieces_b` point along `+plane.normal`.
    let neg_n = Vec3::new(-plane.normal.x, -plane.normal.y, -plane.normal.z);
    let pos_n = plane.normal;

    if pieces_a.len() == 1 && pieces_b.len() == 1 {
        let pa = pieces_a[0];
        let pb = pieces_b[0];
        let Some(sa) = summarize_piece_on_plane(&pieces[pa], plane, neg_n, eps) else {
            return;
        };
        let Some(sb) = summarize_piece_on_plane(&pieces[pb], plane, pos_n, eps) else {
            return;
        };
        if sa.area_m2 > area_floor && sb.area_m2 > area_floor {
            bonds.push(VoronoiBond {
                piece_a: pa,
                piece_b: pb,
                area_m2: sa.area_m2,
                anchor_m: sa.anchor_m,
                normal: plane.normal,
            });
        }
        return;
    }

    // Disconnected-component case: match each component patch on `pieces_a` with its
    // mating component patch on `pieces_b` via exact shared `Corners` vertices + AABB overlap.
    let sums_a: Vec<PlanePatchSummary> = pieces_a
        .iter()
        .filter_map(|&pa| summarize_piece_on_plane(&pieces[pa], plane, neg_n, eps))
        .filter(|s| s.area_m2 > area_floor)
        .collect();
    let sums_b: Vec<PlanePatchSummary> = pieces_b
        .iter()
        .filter_map(|&pb| summarize_piece_on_plane(&pieces[pb], plane, pos_n, eps))
        .filter(|s| s.area_m2 > area_floor)
        .collect();

    for sa in &sums_a {
        for sb in &sums_b {
            let expanded_a = sa.plane_aabb.inflate(eps);
            if !aabbs_overlap(&expanded_a, &sb.plane_aabb) {
                continue;
            }
            let shared_verts = sa.vertex_bits.intersection(&sb.vertex_bits).count();
            if shared_verts >= 3 {
                // Use the exact mating patch area (min of both sides if one piece spans
                // two separate components of the neighbor, or exact shared overlap).
                let area = sa.area_m2.min(sb.area_m2);
                let anchor = if sa.area_m2 <= sb.area_m2 {
                    sa.anchor_m
                } else {
                    sb.anchor_m
                };
                if area > area_floor {
                    bonds.push(VoronoiBond {
                        piece_a: sa.piece_id,
                        piece_b: sb.piece_id,
                        area_m2: area,
                        anchor_m: anchor,
                        normal: plane.normal,
                    });
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Section 7: Source Validation, Budget Tracking & Numerical Helpers
// ---------------------------------------------------------------------------

struct ValidatedSource {
    aabb: Aabb,
    diag: f64,
    volume: f64,
    surface_area: f64,
}

#[allow(clippy::too_many_lines)]
fn validate_source_mesh(
    mesh: &TaggedMesh,
    cx: &Cx<'_>,
) -> Result<ValidatedSource, VoronoiCutError> {
    check_cx(cx)?;
    if mesh.positions.len() < 4 || mesh.triangles.len() < 4 {
        return Err(VoronoiCutError::InvalidMesh(
            "closed 3D source mesh requires at least 4 vertices and 4 triangles",
        ));
    }
    if mesh.source_face.len() != mesh.triangles.len() {
        return Err(VoronoiCutError::InvalidMesh(
            "TaggedMesh::source_face length does not match triangles length",
        ));
    }
    for &p in &mesh.positions {
        if !point_is_finite(p) {
            return Err(VoronoiCutError::InvalidMesh(
                "source mesh contains non-finite vertex coordinates",
            ));
        }
    }
    let nv = mesh.positions.len() as u32;
    for &[a, b, c] in &mesh.triangles {
        if a >= nv || b >= nv || c >= nv {
            return Err(VoronoiCutError::InvalidMesh(
                "source triangle references out-of-range vertex index",
            ));
        }
        if a == b || b == c || c == a {
            return Err(VoronoiCutError::InvalidMesh(
                "source mesh contains degenerate triangle with repeated vertex index",
            ));
        }
    }

    let he = HalfEdgeMesh::from_triangles(mesh.positions.clone(), &mesh.triangles)
        .map_err(VoronoiCutError::NonManifoldSource)?;
    if he.check_invariants().is_some() {
        return Err(VoronoiCutError::InvalidMesh(
            "source mesh failed half-edge structural invariants",
        ));
    }
    let boundary_count = he.half_edges.iter().filter(|h| h.face == NO_FACE).count();
    if boundary_count > 0 {
        return Err(VoronoiCutError::OpenSource {
            boundary_half_edges: boundary_count,
        });
    }

    // Single connected component check via BFS over face twins.
    let nf = he.face_count();
    let mut visited = vec![false; nf];
    let mut stack = vec![0usize];
    visited[0] = true;
    let mut visited_count = 0usize;
    while let Some(f) = stack.pop() {
        visited_count += 1;
        let h0 = he.face_edge[f];
        let h1 = he.half_edges[h0 as usize].next;
        let h2 = he.half_edges[h1 as usize].next;
        for h in [h0, h1, h2] {
            let twin = he.half_edges[h as usize].twin;
            let nbr_face = he.half_edges[twin as usize].face;
            if nbr_face != NO_FACE {
                let nfi = nbr_face as usize;
                if !visited[nfi] {
                    visited[nfi] = true;
                    stack.push(nfi);
                }
            }
        }
    }
    if visited_count != nf {
        let mut components = 1usize;
        for start in 0..nf {
            if visited[start] {
                continue;
            }
            components += 1;
            visited[start] = true;
            stack.push(start);
            while let Some(f) = stack.pop() {
                let h0 = he.face_edge[f];
                let h1 = he.half_edges[h0 as usize].next;
                let h2 = he.half_edges[h1 as usize].next;
                for h in [h0, h1, h2] {
                    let twin = he.half_edges[h as usize].twin;
                    let nbr_face = he.half_edges[twin as usize].face;
                    if nbr_face != NO_FACE {
                        let nfi = nbr_face as usize;
                        if !visited[nfi] {
                            visited[nfi] = true;
                            stack.push(nfi);
                        }
                    }
                }
            }
        }
        return Err(VoronoiCutError::DisconnectedSource {
            component_count: components,
        });
    }

    let aabb = mesh
        .aabb()
        .ok_or(VoronoiCutError::InvalidMesh("source mesh has empty AABB"))?;
    let span = aabb.max.delta_from(aabb.min);
    let diag = det_sqrt(span.dot(span));
    if !(diag.is_finite() && diag > 0.0) {
        return Err(VoronoiCutError::InvalidMesh(
            "source mesh has zero or non-finite bounding diagonal",
        ));
    }
    let volume = mesh.signed_volume();
    if !(volume.is_finite() && volume > 0.0) {
        return Err(VoronoiCutError::NonPositiveVolume {
            signed_volume: volume,
        });
    }
    let surface_area = mesh.surface_area();
    Ok(ValidatedSource {
        aabb,
        diag,
        volume,
        surface_area,
    })
}

struct OutputBudgetTracker {
    budget: VoronoiCutBudget,
    vertices: usize,
    triangles: usize,
    bytes: usize,
}

impl OutputBudgetTracker {
    const fn new(budget: VoronoiCutBudget) -> Self {
        Self {
            budget,
            vertices: 0,
            triangles: 0,
            bytes: 0,
        }
    }

    fn record_piece(&mut self, mesh: &TaggedMesh) -> Result<(), VoronoiCutError> {
        self.vertices = self.vertices.saturating_add(mesh.positions.len());
        if self.vertices > self.budget.max_output_vertices {
            return Err(VoronoiCutError::BudgetExceeded {
                resource: "max_output_vertices",
                limit: self.budget.max_output_vertices,
                observed: self.vertices,
            });
        }
        self.triangles = self.triangles.saturating_add(mesh.triangles.len());
        if self.triangles > self.budget.max_output_triangles {
            return Err(VoronoiCutError::BudgetExceeded {
                resource: "max_output_triangles",
                limit: self.budget.max_output_triangles,
                observed: self.triangles,
            });
        }
        let add_bytes = mesh
            .positions
            .len()
            .saturating_mul(core::mem::size_of::<Point3>())
            .saturating_add(
                mesh.triangles
                    .len()
                    .saturating_mul(core::mem::size_of::<[u32; 3]>() + core::mem::size_of::<Option<u32>>()),
            );
        self.bytes = self.bytes.saturating_add(add_bytes);
        if self.bytes > self.budget.max_bytes {
            return Err(VoronoiCutError::BudgetExceeded {
                resource: "max_bytes",
                limit: self.budget.max_bytes,
                observed: self.bytes,
            });
        }
        Ok(())
    }

    fn check_bonds(&mut self, bond_count: usize) -> Result<(), VoronoiCutError> {
        let add_bytes = bond_count.saturating_mul(core::mem::size_of::<VoronoiBond>());
        self.bytes = self.bytes.saturating_add(add_bytes);
        if self.bytes > self.budget.max_bytes {
            return Err(VoronoiCutError::BudgetExceeded {
                resource: "max_bytes",
                limit: self.budget.max_bytes,
                observed: self.bytes,
            });
        }
        Ok(())
    }
}

fn validate_cut_plane(plane: CutPlane) -> Result<(), VoronoiCutError> {
    if !vec_is_finite(plane.normal) || !plane.offset.is_finite() {
        return Err(VoronoiCutError::InvalidPattern(
            "cut plane contains non-finite normal or offset",
        ));
    }
    let n2 = plane.normal.dot(plane.normal);
    if !(n2.is_finite() && n2 > 0.0) {
        return Err(VoronoiCutError::InvalidPattern(
            "cut plane normal must be non-zero",
        ));
    }
    Ok(())
}

#[inline]
fn point_is_finite(p: Point3) -> bool {
    p.x.is_finite() && p.y.is_finite() && p.z.is_finite()
}

#[inline]
fn point_bits_eq(a: Point3, b: Point3) -> bool {
    a.x.to_bits() == b.x.to_bits()
        && a.y.to_bits() == b.y.to_bits()
        && a.z.to_bits() == b.z.to_bits()
}

#[inline]
fn point2_bits_eq(a: [f64; 2], b: [f64; 2]) -> bool {
    a[0].to_bits() == b[0].to_bits() && a[1].to_bits() == b[1].to_bits()
}

#[inline]
fn vec_is_finite(v: Vec3) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

#[inline]
fn point_coord(p: Point3, axis: usize) -> f64 {
    match axis {
        0 => p.x,
        1 => p.y,
        _ => p.z,
    }
}

#[inline]
fn cmp_point_lex(a: Point3, b: Point3) -> Ordering {
    a.x.total_cmp(&b.x)
        .then_with(|| a.y.total_cmp(&b.y))
        .then_with(|| a.z.total_cmp(&b.z))
}

#[inline]
fn bisector_raw(si: Point3, sj: Point3, metric: [f64; 3]) -> Vec3 {
    Vec3::new(
        (si.x - sj.x) * metric[0] * metric[0],
        (si.y - sj.y) * metric[1] * metric[1],
        (si.z - sj.z) * metric[2] * metric[2],
    )
}

#[inline]
fn cross(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )
}

#[inline]
fn tri_area(a: Point3, b: Point3, c: Point3) -> f64 {
    let n2 = cross(b.delta_from(a), c.delta_from(a));
    0.5 * det_sqrt(n2.dot(n2))
}

#[inline]
fn dist_sq(a: Point3, b: Point3) -> f64 {
    let d = a.delta_from(b);
    d.dot(d)
}

#[inline]
fn lerp_point(a: Point3, b: Point3, t: f64) -> Point3 {
    let d = b.delta_from(a);
    Point3::new(a.x + t * d.x, a.y + t * d.y, a.z + t * d.z)
}

#[inline]
fn kahan_add(sum: &mut f64, comp: &mut f64, val: f64) {
    let y = val - *comp;
    let t = *sum + y;
    *comp = (t - *sum) - y;
    *sum = t;
}

/// Stack-only Shewchuk `GrowExpansion` for 7-term EFT plane distance.
#[inline]
fn grow_expansion_small(exp: &mut [f64; 8], len: usize, mut q: f64) -> usize {
    let mut out = 0usize;
    for i in 0..len {
        let (s, e) = two_sum(q, exp[i]);
        q = s;
        if e != 0.0 {
            exp[out] = e;
            out += 1;
        }
    }
    if q != 0.0 || out == 0 {
        exp[out] = q;
        out += 1;
    }
    out
}

/// Deterministic right-handed orthonormal 2D basis `(e1, e2)` such that
/// `cross(e1, e2) == unit(normal)`.
fn orthonormal_basis(normal: Vec3) -> (Vec3, Vec3) {
    let inv = 1.0 / det_sqrt(normal.dot(normal)).max(1e-300);
    let n = normal.scale(inv);
    let ref_axis = if n.x.abs() <= n.y.abs() && n.x.abs() <= n.z.abs() {
        Vec3::new(1.0, 0.0, 0.0)
    } else if n.y.abs() <= n.z.abs() {
        Vec3::new(0.0, 1.0, 0.0)
    } else {
        Vec3::new(0.0, 0.0, 1.0)
    };
    let e1_raw = cross(n, ref_axis);
    let e1 = e1_raw.scale(1.0 / det_sqrt(e1_raw.dot(e1_raw)));
    let e2 = cross(n, e1);
    (e1, e2)
}

#[inline]
fn point_aabb_dist_sq(p: Point3, aabb: &Aabb) -> f64 {
    let dx = if p.x < aabb.min.x {
        aabb.min.x - p.x
    } else if p.x > aabb.max.x {
        p.x - aabb.max.x
    } else {
        0.0
    };
    let dy = if p.y < aabb.min.y {
        aabb.min.y - p.y
    } else if p.y > aabb.max.y {
        p.y - aabb.max.y
    } else {
        0.0
    };
    let dz = if p.z < aabb.min.z {
        aabb.min.z - p.z
    } else if p.z > aabb.max.z {
        p.z - aabb.max.z
    } else {
        0.0
    };
    dx * dx + dy * dy + dz * dz
}

#[inline]
fn aabb_is_nonempty(a: &Aabb) -> bool {
    a.min.x <= a.max.x && a.min.y <= aabb_max_y(a) && a.min.z <= a.max.z
}

#[inline]
fn aabb_max_y(a: &Aabb) -> f64 {
    a.max.y
}

#[inline]
fn aabbs_overlap(a: &Aabb, b: &Aabb) -> bool {
    a.min.x <= b.max.x
        && a.max.x >= b.min.x
        && a.min.y <= b.max.y
        && a.max.y >= b.min.y
        && a.min.z <= b.max.z
        && a.max.z >= b.min.z
}

#[inline]
fn aabb_contains_aabb(outer: &Aabb, inner: &Aabb) -> bool {
    outer.min.x <= inner.min.x
        && outer.max.x >= inner.max.x
        && outer.min.y <= inner.min.y
        && outer.max.y >= inner.max.y
        && outer.min.z <= inner.min.z
        && outer.max.z >= inner.max.z
}

#[inline]
fn plane_aabb_distance_bounds(plane: CutPlane, aabb: &Aabb) -> (f64, f64) {
    let min_pt = Point3::new(
        if plane.normal.x >= 0.0 {
            aabb.min.x
        } else {
            aabb.max.x
        },
        if plane.normal.y >= 0.0 {
            aabb.min.y
        } else {
            aabb.max.y
        },
        if plane.normal.z >= 0.0 {
            aabb.min.z
        } else {
            aabb.max.z
        },
    );
    let max_pt = Point3::new(
        if plane.normal.x >= 0.0 {
            aabb.max.x
        } else {
            aabb.min.x
        },
        if plane.normal.y >= 0.0 {
            aabb.max.y
        } else {
            aabb.min.y
        },
        if plane.normal.z >= 0.0 {
            aabb.max.z
        } else {
            aabb.min.z
        },
    );
    (plane.distance_eft(min_pt), plane.distance_eft(max_pt))
}
