//! Validated 3D heightfield terrain chart (`HeightFieldChart`) with a
//! deterministic bottom-up 2×2 min/max elevation pyramid, exact O(1) neighbor
//! triangle adjacency, piecewise-linear and bilinear sampling, pyramid-pruned
//! raycasting, and internal-edge / vertex-star Voronoi normal-cone clamping
//! (bead `frankensim-mujoco-robotics-k6d9k.16`).
//!
//! Layer: L2 (`fs-geom`).
//!
//! # Grid & Triangulation Conventions (MuJoCo 4.1.1)
//!
//! - The grid has `nrow >= 2` vertex rows (`y` axis) and `ncol >= 2` vertex
//!   columns (`x` axis), forming `nr = nrow - 1` by `nc = ncol - 1` rectangular
//!   cells over `[-size_x_m, +size_x_m] x [-size_y_m, +size_y_m]`.
//! - Row-major elevation storage: vertex `(r, c)` lives at index `r * ncol + c`.
//!   Stored elevations are pre-scaled in metres (`z_m = raw * elev_scale_m`),
//!   validated finite with `z_m >= -base_thickness_m`, and `-0.0` is normalized
//!   to `+0.0`.
//! - Each cell `(r, c)` is split along the diagonal from `v00 = (r, c)` to
//!   `v11 = (r + 1, c + 1)` into two counter-clockwise (viewed from `+z`)
//!   triangles matching `mjc_initHFieldPrism`:
//!   - `tri = 0` (upper-left, `u <= v`): `[v10, v00, v11]`
//!   - `tri = 1` (lower-right, `u >= v`): `[v00, v01, v11]`
//! - Arithmetic is ordinary IEEE-754 `f64` with no fused multiply-add.

#![forbid(unsafe_code)]

use crate::{
    Aabb, Axis, BettiBounds, Chart, ChartSample, Differentiability, Point3, TraceStepClaim, Vec3,
};
use fs_evidence::NumericalCertificate;
use fs_exec::Cx;

/// Tolerance used to classify coplanar adjacent triangles and cone boundaries.
pub const FLAT_SEAM_TOLERANCE: f64 = 1.0e-12;

/// Smallest admissible vector length before treating a direction as degenerate.
const MIN_VECTOR_NORM: f64 = 1.0e-15;

/// Cancellation polling stride for pyramid branch-and-bound evaluations.
const CHECKPOINT_STRIDE: usize = 64;

// ---------------------------------------------------------------------------
// Small pure-f64 vector helpers (no FMA, scale-safe normalization).
// ---------------------------------------------------------------------------

#[inline]
fn canonical_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

#[inline]
fn canonical_vec3(v: [f64; 3]) -> [f64; 3] {
    [
        canonical_zero(v[0]),
        canonical_zero(v[1]),
        canonical_zero(v[2]),
    ]
}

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
fn robust_norm3(a: [f64; 3]) -> f64 {
    let m = a[0].abs().max(a[1].abs()).max(a[2].abs());
    if m == 0.0 || !m.is_finite() {
        return m;
    }
    let b = [a[0] / m, a[1] / m, a[2] / m];
    m * dot3(b, b).sqrt()
}

#[inline]
fn robust_unit3(a: [f64; 3]) -> Option<[f64; 3]> {
    if !(a[0].is_finite() && a[1].is_finite() && a[2].is_finite()) {
        return None;
    }
    let m = a[0].abs().max(a[1].abs()).max(a[2].abs());
    if m == 0.0 {
        return None;
    }
    let b = [a[0] / m, a[1] / m, a[2] / m];
    let len = dot3(b, b).sqrt();
    if !(len.is_finite() && len > 0.0) {
        return None;
    }
    Some(canonical_vec3([b[0] / len, b[1] / len, b[2] / len]))
}

#[inline]
fn is_finite3(a: [f64; 3]) -> bool {
    a[0].is_finite() && a[1].is_finite() && a[2].is_finite()
}

// ---------------------------------------------------------------------------
// Public schema & typed refusals
// ---------------------------------------------------------------------------

/// Physical dimensions of a [`HeightFieldChart`] in SI metres (matching
/// MuJoCo's four-component `hfield_size`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeightFieldExtent {
    /// Half-extent along local `x` in metres (`x in [-size_x_m, +size_x_m]`).
    pub size_x_m: f64,
    /// Half-extent along local `y` in metres (`y in [-size_y_m, +size_y_m]`).
    pub size_y_m: f64,
    /// Non-negative scale multiplying raw elevation samples (`z_m = raw * elev_scale_m`).
    pub elev_scale_m: f64,
    /// Positive solid base depth below `z = 0` (`z_bottom = -base_thickness_m`).
    pub base_thickness_m: f64,
}

impl HeightFieldExtent {
    /// Construct a heightfield extent descriptor in SI metres.
    #[must_use]
    pub const fn new(
        size_x_m: f64,
        size_y_m: f64,
        elev_scale_m: f64,
        base_thickness_m: f64,
    ) -> Self {
        Self {
            size_x_m,
            size_y_m,
            elev_scale_m,
            base_thickness_m,
        }
    }
}

/// Typed refusal emitted when constructing or querying a [`HeightFieldChart`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HeightFieldError {
    /// Fewer than 2 vertex rows were provided.
    TooFewRows {
        /// Supplied row count.
        nrow: usize,
    },
    /// Fewer than 2 vertex columns were provided.
    TooFewCols {
        /// Supplied column count.
        ncol: usize,
    },
    /// `nrow * ncol` overflowed `usize`.
    GridSizeOverflow {
        /// Supplied row count.
        nrow: usize,
        /// Supplied column count.
        ncol: usize,
    },
    /// Elevation array length did not equal `nrow * ncol`.
    ElevationCountMismatch {
        /// Expected sample count (`nrow * ncol`).
        expected: usize,
        /// Actual supplied sample count.
        actual: usize,
    },
    /// One of the four extent parameters failed positivity, finiteness, or span checks.
    InvalidExtent {
        /// Name of the offending extent field.
        field: &'static str,
        /// Exact IEEE-754 bit pattern of the offending value.
        value_bits: u64,
        /// Human-readable cause.
        reason: &'static str,
    },
    /// Adjacent grid lines collapse in `f64` precision on the given axis.
    UnrepresentableGridSpacing {
        /// Offending horizontal axis.
        axis: Axis,
    },
    /// A raw input elevation sample was NaN or infinite.
    NonFiniteElevation {
        /// Sample row index.
        row: usize,
        /// Sample column index.
        col: usize,
        /// Exact IEEE-754 bit pattern of the raw sample.
        value_bits: u64,
    },
    /// Multiplying a finite raw elevation by `elev_scale_m` overflowed to infinity.
    NonFiniteScaledElevation {
        /// Sample row index.
        row: usize,
        /// Sample column index.
        col: usize,
    },
    /// A scaled elevation sample lies strictly below `-base_thickness_m`.
    ElevationBelowBase {
        /// Sample row index.
        row: usize,
        /// Sample column index.
        col: usize,
        /// Scaled elevation in metres.
        z_m: f64,
        /// Bottom plane coordinate `-base_thickness_m` in metres.
        base_z_m: f64,
    },
    /// The vertical span `max_elevation_m - (-base_thickness_m)` overflowed `f64`.
    NonFiniteHeightSpan,
    /// A raycast origin, direction, or `t_max` was malformed.
    InvalidRay {
        /// Human-readable cause.
        reason: &'static str,
    },
    /// An AABB / subgrid query had non-finite or inverted bounds.
    InvalidSubgridQuery {
        /// Human-readable cause.
        reason: &'static str,
    },
}

impl core::fmt::Display for HeightFieldError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match *self {
            Self::TooFewRows { nrow } => {
                write!(f, "heightfield refused: nrow must be >= 2, got {nrow}")
            }
            Self::TooFewCols { ncol } => {
                write!(f, "heightfield refused: ncol must be >= 2, got {ncol}")
            }
            Self::GridSizeOverflow { nrow, ncol } => {
                write!(
                    f,
                    "heightfield refused: grid size {nrow} x {ncol} overflows usize"
                )
            }
            Self::ElevationCountMismatch { expected, actual } => write!(
                f,
                "heightfield refused: expected {expected} elevation samples, got {actual}"
            ),
            Self::InvalidExtent { field, reason, .. } => {
                write!(f, "heightfield refused: {field} {reason}")
            }
            Self::UnrepresentableGridSpacing { axis } => write!(
                f,
                "heightfield refused: grid spacing on {axis:?} axis is not representable as distinct f64 nodes"
            ),
            Self::NonFiniteElevation { row, col, .. } => {
                write!(
                    f,
                    "heightfield refused: non-finite elevation sample at ({row}, {col})"
                )
            }
            Self::NonFiniteScaledElevation { row, col } => write!(
                f,
                "heightfield refused: scaled elevation overflowed at ({row}, {col})"
            ),
            Self::ElevationBelowBase {
                row,
                col,
                z_m,
                base_z_m,
            } => write!(
                f,
                "heightfield refused: elevation {z_m} m at ({row}, {col}) lies below base plane {base_z_m} m"
            ),
            Self::NonFiniteHeightSpan => {
                write!(f, "heightfield refused: vertical height span overflows f64")
            }
            Self::InvalidRay { reason } => write!(f, "heightfield raycast refused: {reason}"),
            Self::InvalidSubgridQuery { reason } => {
                write!(f, "heightfield subgrid query refused: {reason}")
            }
        }
    }
}

impl core::error::Error for HeightFieldError {}

/// Canonical identifier for one heightfield triangle prism `(row, col, tri)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TriangleId {
    /// Cell row index in `0..nrow - 1`.
    pub row: usize,
    /// Cell column index in `0..ncol - 1`.
    pub col: usize,
    /// Triangle index within the cell:
    /// `0` = upper-left `[v10, v00, v11]`, `1` = lower-right `[v00, v01, v11]`.
    pub tri: u8,
}

impl TriangleId {
    /// Construct a triangle identifier.
    #[must_use]
    pub const fn new(row: usize, col: usize, tri: u8) -> Self {
        Self { row, col, tri }
    }

    /// Encode as a linear prism index `(row * ncell_cols + col) * 2 + tri`
    /// (MuJoCo `mjc_hfieldPrismId`), returning `None` on invalid `tri`/`col` or overflow.
    #[must_use]
    pub fn prism_id(self, ncell_cols: usize) -> Option<usize> {
        if self.tri > 1 || self.col >= ncell_cols {
            return None;
        }
        let cell = self.row.checked_mul(ncell_cols)?.checked_add(self.col)?;
        cell.checked_mul(2)?.checked_add(usize::from(self.tri))
    }

    /// Decode a linear prism index into `(row, col, tri)` (MuJoCo `mjc_hfieldPrismCoords`).
    #[must_use]
    pub fn from_prism_id(prism_id: usize, ncell_cols: usize) -> Option<Self> {
        if ncell_cols == 0 {
            return None;
        }
        let cell = prism_id / 2;
        let tri = (prism_id % 2) as u8;
        let row = cell / ncell_cols;
        let col = cell % ncell_cols;
        Some(Self { row, col, tri })
    }
}

/// Six-vertex counter-clockwise triangular prism extruded vertically from
/// `z = -base_thickness_m` up to the elevated top triangle of `(row, col, tri)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrianglePrism {
    /// Canonical triangle identifier.
    pub id: TriangleId,
    /// Top triangle vertices `[p0, p1, p2]`, CCW when viewed from `+z`.
    pub top: [[f64; 3]; 3],
    /// Corresponding bottom triangle vertices at `z = -base_thickness_m`.
    pub bottom: [[f64; 3]; 3],
    /// Grid vertex `(row, col)` indices corresponding to `top[0..3]`.
    pub grid_vertices: [(usize, usize); 3],
    /// Unit outward normal of the top triangle (`top_normal[2] > 0`).
    pub top_normal: [f64; 3],
    /// Unit outward horizontal normals of the three vertical side quads, where
    /// side `k` connects `top[k] -> top[(k + 1) % 3]`.
    pub side_normals: [[f64; 3]; 3],
    /// Adjacent triangle across each top edge `k`, or `None` on an outer perimeter wall.
    pub neighbors: [Option<TriangleId>; 3],
}

/// Half-open cell subgrid range `[rmin, rmax) x [cmin, cmax)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SubgridBounds {
    /// Inclusive lower row cell index.
    pub rmin: usize,
    /// Exclusive upper row cell index.
    pub rmax: usize,
    /// Inclusive lower column cell index.
    pub cmin: usize,
    /// Exclusive upper column cell index.
    pub cmax: usize,
}

impl SubgridBounds {
    /// Number of cell rows in this subgrid.
    #[must_use]
    pub const fn row_count(self) -> usize {
        self.rmax.saturating_sub(self.rmin)
    }

    /// Number of cell columns in this subgrid.
    #[must_use]
    pub const fn col_count(self) -> usize {
        self.cmax.saturating_sub(self.cmin)
    }

    /// Total number of cells covered by this subgrid.
    #[must_use]
    pub const fn cell_count(self) -> usize {
        self.row_count().saturating_mul(self.col_count())
    }

    /// True if the subgrid covers zero cells.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.rmin >= self.rmax || self.cmin >= self.cmax
    }
}

/// Closest feature on a top triangle `[p0, p1, p2]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TriangleFeature {
    /// Strictly inside the triangle face.
    Face,
    /// On directed CCW edge `k` (`top[k] -> top[(k + 1) % 3]`, `k in 0..3`).
    Edge(u8),
    /// At triangle corner `top[i]` (`i in 0..3`).
    Vertex(u8),
}

/// Result of clamping a candidate outward unit normal into the Voronoi normal
/// cone of a heightfield triangle feature.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EdgeClampOutcome {
    /// Candidate normal already lies inside the feature's outward normal cone.
    Unchanged([f64; 3]),
    /// Candidate normal was projected onto the feature's outward normal cone.
    Clamped([f64; 3]),
    /// Candidate normal tilts past a flat/convex interior seam strictly into a
    /// neighbor triangle's Voronoi region (or points below the surface into an
    /// adjacent solid prism column).
    ///
    /// Point-witness colliders drop such ghost contacts because the adjacent
    /// triangle already owns the strictly deeper contact; callers that need a
    /// safe fallback normal may read `clamped_normal`.
    RejectedIntoNeighbor {
        /// Nearest admissible unit normal on this feature's cone.
        clamped_normal: [f64; 3],
    },
}

impl EdgeClampOutcome {
    /// Return the unit normal associated with this outcome.
    #[must_use]
    pub const fn normal(self) -> [f64; 3] {
        match self {
            Self::Unchanged(n) | Self::Clamped(n) => n,
            Self::RejectedIntoNeighbor { clamped_normal } => clamped_normal,
        }
    }

    /// True when the contact should be dropped as a ghost hit into a neighbor.
    #[must_use]
    pub const fn is_rejected(self) -> bool {
        matches!(self, Self::RejectedIntoNeighbor { .. })
    }
}

/// Which exterior surface of a prism was struck by a raycast.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PrismSurface {
    /// Elevated top triangle face.
    Top,
    /// Exterior vertical perimeter quad along edge `k` (`0..3`).
    OuterWall(u8),
    /// Flat bottom face at `z = -base_thickness_m`.
    Bottom,
}

/// Exact ray-heightfield intersection record in heightfield-local coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeightFieldRayHit {
    /// Ray parameter `t` in `[0, t_max]` satisfying `point = origin + t * dir`.
    pub t: f64,
    /// Intersection point in heightfield-local coordinates \[m\].
    pub point: Point3,
    /// Unit outward surface normal at the intersection point.
    pub normal: Vec3,
    /// Canonical identifier of the struck prism.
    pub triangle: TriangleId,
    /// Which exterior face of the prism was struck.
    pub surface: PrismSurface,
}

// ---------------------------------------------------------------------------
// Exact closest point on a triangle (Ericson §5.1.5)
// ---------------------------------------------------------------------------

/// Compute the exact closest point on triangle `[a, b, c]` to `p`, returning
/// `(closest_point, feature, barycentric_weights)` (Ericson, *Real-Time
/// Collision Detection*, §5.1.5).
#[must_use]
pub fn closest_point_on_triangle(
    p: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> ([f64; 3], TriangleFeature, [f64; 3]) {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, TriangleFeature::Vertex(0), [1.0, 0.0, 0.0]);
    }

    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, TriangleFeature::Vertex(1), [0.0, 1.0, 0.0]);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (
            add3(a, scale3(ab, v)),
            TriangleFeature::Edge(0),
            [1.0 - v, v, 0.0],
        );
    }

    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, TriangleFeature::Vertex(2), [0.0, 0.0, 1.0]);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (
            add3(a, scale3(ac, w)),
            TriangleFeature::Edge(2),
            [1.0 - w, 0.0, w],
        );
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (
            add3(b, scale3(sub3(c, b), w)),
            TriangleFeature::Edge(1),
            [0.0, 1.0 - w, w],
        );
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let u = 1.0 - v - w;
    let q = add3(a, add3(scale3(ab, v), scale3(ac, w)));
    (q, TriangleFeature::Face, [u, v, w])
}

// ---------------------------------------------------------------------------
// Deterministic bottom-up 2×2 min/max elevation pyramid
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
struct PyramidLevel {
    rows: usize,
    cols: usize,
    offset: usize,
}

#[derive(Debug, Clone, PartialEq)]
struct MinMaxPyramid {
    levels: Vec<PyramidLevel>,
    /// `(min_z_m, max_z_m)` per node across all levels, stored contiguously.
    bounds: Vec<(f64, f64)>,
}

impl MinMaxPyramid {
    fn build(nrow: usize, ncol: usize, elevations_m: &[f64]) -> Self {
        let nr = nrow - 1;
        let nc = ncol - 1;

        let mut levels = Vec::new();
        let mut total = 0_usize;
        let mut r = nr;
        let mut c = nc;
        loop {
            levels.push(PyramidLevel {
                rows: r,
                cols: c,
                offset: total,
            });
            total += r * c;
            if r == 1 && c == 1 {
                break;
            }
            r = r.div_ceil(2);
            c = c.div_ceil(2);
        }

        let mut bounds = vec![(0.0, 0.0); total];

        // Level 0: exact min/max over the 4 vertices of each cell (r, c).
        for row in 0..nr {
            let row0 = row * ncol;
            let row1 = (row + 1) * ncol;
            let dst_row = row * nc;
            for col in 0..nc {
                let z00 = elevations_m[row0 + col];
                let z01 = elevations_m[row0 + col + 1];
                let z10 = elevations_m[row1 + col];
                let z11 = elevations_m[row1 + col + 1];
                let lo = z00.min(z01).min(z10).min(z11);
                let hi = z00.max(z01).max(z10).max(z11);
                bounds[dst_row + col] = (lo, hi);
            }
        }

        // Levels 1..: exact 2×2 pooling (odd edges pool only in-bounds children).
        for lvl in 1..levels.len() {
            let prev = &levels[lvl - 1];
            let curr = &levels[lvl];
            let (p_rows, p_cols, p_off) = (prev.rows, prev.cols, prev.offset);
            let (c_rows, c_cols, c_off) = (curr.rows, curr.cols, curr.offset);
            for row in 0..c_rows {
                let pr0 = row * 2;
                let pr1 = (pr0 + 1).min(p_rows - 1);
                for col in 0..c_cols {
                    let pc0 = col * 2;
                    let pc1 = (pc0 + 1).min(p_cols - 1);
                    let b00 = bounds[p_off + pr0 * p_cols + pc0];
                    let b01 = bounds[p_off + pr0 * p_cols + pc1];
                    let b10 = bounds[p_off + pr1 * p_cols + pc0];
                    let b11 = bounds[p_off + pr1 * p_cols + pc1];
                    let lo = b00.0.min(b01.0).min(b10.0).min(b11.0);
                    let hi = b00.1.max(b01.1).max(b10.1).max(b11.1);
                    bounds[c_off + row * c_cols + col] = (lo, hi);
                }
            }
        }

        Self { levels, bounds }
    }

    #[inline]
    fn root_level(&self) -> usize {
        self.levels.len() - 1
    }

    #[inline]
    fn node(&self, level: usize, row: usize, col: usize) -> (f64, f64) {
        let meta = &self.levels[level];
        self.bounds[meta.offset + row * meta.cols + col]
    }

    /// Cell span `[r0, r1) x [c0, c1)` covered by pyramid node `(level, nr_idx, nc_idx)`.
    #[inline]
    fn node_cell_span(
        &self,
        level: usize,
        node_row: usize,
        node_col: usize,
    ) -> (usize, usize, usize, usize) {
        let nr = self.levels[0].rows;
        let nc = self.levels[0].cols;
        let span = 1_usize << level;
        let r0 = node_row.saturating_mul(span);
        let c0 = node_col.saturating_mul(span);
        let r1 = r0.saturating_add(span).min(nr);
        let c1 = c0.saturating_add(span).min(nc);
        (r0, r1, c0, c1)
    }

    /// Exact `(min_z, max_z)` across every cell overlapping `query`.
    fn query_minmax(&self, query: SubgridBounds) -> Option<(f64, f64)> {
        if query.is_empty() {
            return None;
        }
        let nr = self.levels[0].rows;
        let nc = self.levels[0].cols;
        if query.rmax > nr || query.cmax > nc {
            return None;
        }
        let mut stack = [(0_usize, 0_usize, 0_usize); 256];
        let mut sp = 0_usize;
        stack[sp] = (self.root_level(), 0, 0);
        sp += 1;

        let mut min_z = f64::INFINITY;
        let mut max_z = f64::NEG_INFINITY;

        while sp > 0 {
            sp -= 1;
            let (lvl, n_row, n_col) = stack[sp];
            let (r0, r1, c0, c1) = self.node_cell_span(lvl, n_row, n_col);
            if r1 <= query.rmin || r0 >= query.rmax || c1 <= query.cmin || c0 >= query.cmax {
                continue;
            }
            let (lo, hi) = self.node(lvl, n_row, n_col);
            // Already dominated by accumulated bounds.
            if lo >= min_z && hi <= max_z {
                continue;
            }
            // Fully contained inside query window or leaf cell.
            if lvl == 0
                || (r0 >= query.rmin && r1 <= query.rmax && c0 >= query.cmin && c1 <= query.cmax)
            {
                min_z = min_z.min(lo);
                max_z = max_z.max(hi);
                continue;
            }
            let child_lvl = lvl - 1;
            let child_meta = &self.levels[child_lvl];
            let cr0 = n_row * 2;
            let cc0 = n_col * 2;
            for dr in [1_usize, 0] {
                let cr = cr0 + dr;
                if cr >= child_meta.rows {
                    continue;
                }
                for dc in [1_usize, 0] {
                    let cc = cc0 + dc;
                    if cc >= child_meta.cols {
                        continue;
                    }
                    stack[sp] = (child_lvl, cr, cc);
                    sp += 1;
                }
            }
        }
        Some((min_z, max_z))
    }

    /// True if any cell inside `query` has `[cell_min, cell_max]` overlapping `[z_lo, z_hi]`.
    fn any_cell_overlaps_z(&self, query: SubgridBounds, z_lo: f64, z_hi: f64) -> bool {
        if query.is_empty() || z_lo > z_hi {
            return false;
        }
        let mut stack = [(0_usize, 0_usize, 0_usize); 256];
        let mut sp = 0_usize;
        stack[sp] = (self.root_level(), 0, 0);
        sp += 1;

        while sp > 0 {
            sp -= 1;
            let (lvl, n_row, n_col) = stack[sp];
            let (r0, r1, c0, c1) = self.node_cell_span(lvl, n_row, n_col);
            if r1 <= query.rmin || r0 >= query.rmax || c1 <= query.cmin || c0 >= query.cmax {
                continue;
            }
            let (lo, hi) = self.node(lvl, n_row, n_col);
            if hi < z_lo || lo > z_hi {
                continue;
            }
            if lvl == 0 {
                return true;
            }
            let fully_inside =
                r0 >= query.rmin && r1 <= query.rmax && c0 >= query.cmin && c1 <= query.cmax;
            if fully_inside && lo >= z_lo && hi <= z_hi {
                return true;
            }
            let child_lvl = lvl - 1;
            let child_meta = &self.levels[child_lvl];
            let cr0 = n_row * 2;
            let cc0 = n_col * 2;
            for dr in [1_usize, 0] {
                let cr = cr0 + dr;
                if cr >= child_meta.rows {
                    continue;
                }
                for dc in [1_usize, 0] {
                    let cc = cc0 + dc;
                    if cc >= child_meta.cols {
                        continue;
                    }
                    stack[sp] = (child_lvl, cr, cc);
                    sp += 1;
                }
            }
        }
        false
    }
}

// ---------------------------------------------------------------------------
// HeightFieldChart
// ---------------------------------------------------------------------------

/// Immutable validated 3D heightfield terrain chart (Layer L2).
///
/// The represented solid region is the union of the `2 * (nrow - 1) * (ncol - 1)`
/// six-vertex triangular prisms extruded from `z = -base_thickness_m` up to the
/// continuous piecewise-linear triangulated elevation surface.
#[derive(Debug, Clone, PartialEq)]
pub struct HeightFieldChart {
    nrow: usize,
    ncol: usize,
    extent: HeightFieldExtent,
    dx_m: f64,
    dy_m: f64,
    elevations_m: Vec<f64>,
    min_elevation_m: f64,
    max_elevation_m: f64,
    pyramid: MinMaxPyramid,
}

fn validate_positive_finite(field: &'static str, value: f64) -> Result<(), HeightFieldError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(HeightFieldError::InvalidExtent {
            field,
            value_bits: value.to_bits(),
            reason: "must be finite and strictly positive",
        });
    }
    Ok(())
}

impl HeightFieldChart {
    /// Validate and build a heightfield chart from row-major raw elevation samples.
    ///
    /// Scaled elevations `z_m = raw * extent.elev_scale_m` must all be finite
    /// and `>= -extent.base_thickness_m`. `extent.elev_scale_m == 0.0` is
    /// permitted and yields a flat `z = 0` terrain.
    pub fn new(
        nrow: usize,
        ncol: usize,
        extent: HeightFieldExtent,
        elevations: Vec<f64>,
    ) -> Result<Self, HeightFieldError> {
        if nrow < 2 {
            return Err(HeightFieldError::TooFewRows { nrow });
        }
        if ncol < 2 {
            return Err(HeightFieldError::TooFewCols { ncol });
        }
        let expected = nrow
            .checked_mul(ncol)
            .ok_or(HeightFieldError::GridSizeOverflow { nrow, ncol })?;
        if elevations.len() != expected {
            return Err(HeightFieldError::ElevationCountMismatch {
                expected,
                actual: elevations.len(),
            });
        }

        validate_positive_finite("size_x_m", extent.size_x_m)?;
        validate_positive_finite("size_y_m", extent.size_y_m)?;
        if !extent.elev_scale_m.is_finite() || extent.elev_scale_m < 0.0 {
            return Err(HeightFieldError::InvalidExtent {
                field: "elev_scale_m",
                value_bits: extent.elev_scale_m.to_bits(),
                reason: "must be finite and non-negative",
            });
        }
        validate_positive_finite("base_thickness_m", extent.base_thickness_m)?;

        let span_x = 2.0 * extent.size_x_m;
        if !span_x.is_finite() {
            return Err(HeightFieldError::InvalidExtent {
                field: "size_x_m",
                value_bits: extent.size_x_m.to_bits(),
                reason: "2 * size_x_m overflows f64",
            });
        }
        let span_y = 2.0 * extent.size_y_m;
        if !span_y.is_finite() {
            return Err(HeightFieldError::InvalidExtent {
                field: "size_y_m",
                value_bits: extent.size_y_m.to_bits(),
                reason: "2 * size_y_m overflows f64",
            });
        }

        let nr = nrow - 1;
        let nc = ncol - 1;
        let dx_m = span_x / (nc as f64);
        let dy_m = span_y / (nr as f64);
        if !(dx_m.is_finite() && dx_m > 0.0 && (-extent.size_x_m + dx_m) > -extent.size_x_m) {
            return Err(HeightFieldError::UnrepresentableGridSpacing { axis: Axis::X });
        }
        if !(dy_m.is_finite() && dy_m > 0.0 && (-extent.size_y_m + dy_m) > -extent.size_y_m) {
            return Err(HeightFieldError::UnrepresentableGridSpacing { axis: Axis::Y });
        }
        // Also ensure adjacent nodes near +size do not collapse.
        if nc >= 2 {
            let prev_x = dx_m * ((nc - 1) as f64) - extent.size_x_m;
            if !(prev_x < extent.size_x_m) {
                return Err(HeightFieldError::UnrepresentableGridSpacing { axis: Axis::X });
            }
        }
        if nr >= 2 {
            let prev_y = dy_m * ((nr - 1) as f64) - extent.size_y_m;
            if !(prev_y < extent.size_y_m) {
                return Err(HeightFieldError::UnrepresentableGridSpacing { axis: Axis::Y });
            }
        }

        let base_z_m = -extent.base_thickness_m;
        let mut elevations_m = Vec::with_capacity(expected);
        let mut min_elevation_m = f64::INFINITY;
        let mut max_elevation_m = f64::NEG_INFINITY;

        for (idx, raw) in elevations.into_iter().enumerate() {
            let row = idx / ncol;
            let col = idx % ncol;
            if !raw.is_finite() {
                return Err(HeightFieldError::NonFiniteElevation {
                    row,
                    col,
                    value_bits: raw.to_bits(),
                });
            }
            let scaled = raw * extent.elev_scale_m;
            if !scaled.is_finite() {
                return Err(HeightFieldError::NonFiniteScaledElevation { row, col });
            }
            let z_m = canonical_zero(scaled);
            if z_m < base_z_m {
                return Err(HeightFieldError::ElevationBelowBase {
                    row,
                    col,
                    z_m,
                    base_z_m,
                });
            }
            min_elevation_m = min_elevation_m.min(z_m);
            max_elevation_m = max_elevation_m.max(z_m);
            elevations_m.push(z_m);
        }

        if !(max_elevation_m - base_z_m).is_finite() {
            return Err(HeightFieldError::NonFiniteHeightSpan);
        }

        let extent = HeightFieldExtent {
            size_x_m: extent.size_x_m,
            size_y_m: extent.size_y_m,
            elev_scale_m: canonical_zero(extent.elev_scale_m),
            base_thickness_m: extent.base_thickness_m,
        };
        let pyramid = MinMaxPyramid::build(nrow, ncol, &elevations_m);

        Ok(Self {
            nrow,
            ncol,
            extent,
            dx_m,
            dy_m,
            elevations_m,
            min_elevation_m,
            max_elevation_m,
            pyramid,
        })
    }

    /// Construct a heightfield directly from elevations already expressed in metres
    /// (`elev_scale_m = 1.0`).
    pub fn from_meters(
        nrow: usize,
        ncol: usize,
        size_x_m: f64,
        size_y_m: f64,
        base_thickness_m: f64,
        elevations_m: Vec<f64>,
    ) -> Result<Self, HeightFieldError> {
        Self::new(
            nrow,
            ncol,
            HeightFieldExtent::new(size_x_m, size_y_m, 1.0, base_thickness_m),
            elevations_m,
        )
    }

    /// Construct a heightfield from normalized or raw `f32` samples (widened
    /// losslessly to `f64` after checking finiteness).
    pub fn from_f32(
        nrow: usize,
        ncol: usize,
        extent: HeightFieldExtent,
        elevations: &[f32],
    ) -> Result<Self, HeightFieldError> {
        if nrow < 2 {
            return Err(HeightFieldError::TooFewRows { nrow });
        }
        if ncol < 2 {
            return Err(HeightFieldError::TooFewCols { ncol });
        }
        let expected = nrow
            .checked_mul(ncol)
            .ok_or(HeightFieldError::GridSizeOverflow { nrow, ncol })?;
        if elevations.len() != expected {
            return Err(HeightFieldError::ElevationCountMismatch {
                expected,
                actual: elevations.len(),
            });
        }
        let mut widened = Vec::with_capacity(expected);
        for (idx, &v) in elevations.iter().enumerate() {
            if !v.is_finite() {
                return Err(HeightFieldError::NonFiniteElevation {
                    row: idx / ncol,
                    col: idx % ncol,
                    value_bits: f64::from(v).to_bits(),
                });
            }
            widened.push(f64::from(v));
        }
        Self::new(nrow, ncol, extent, widened)
    }

    /// Number of vertex rows (`>= 2`).
    #[inline]
    #[must_use]
    pub const fn nrow(&self) -> usize {
        self.nrow
    }

    /// Number of vertex columns (`>= 2`).
    #[inline]
    #[must_use]
    pub const fn ncol(&self) -> usize {
        self.ncol
    }

    /// Number of cell rows (`nrow - 1 >= 1`).
    #[inline]
    #[must_use]
    pub const fn ncell_rows(&self) -> usize {
        self.nrow - 1
    }

    /// Number of cell columns (`ncol - 1 >= 1`).
    #[inline]
    #[must_use]
    pub const fn ncell_cols(&self) -> usize {
        self.ncol - 1
    }

    /// Validated physical extent descriptor.
    #[inline]
    #[must_use]
    pub const fn extent(&self) -> HeightFieldExtent {
        self.extent
    }

    /// Nominal column cell spacing `2 * size_x_m / (ncol - 1)` in metres.
    #[inline]
    #[must_use]
    pub const fn dx_m(&self) -> f64 {
        self.dx_m
    }

    /// Nominal row cell spacing `2 * size_y_m / (nrow - 1)` in metres.
    #[inline]
    #[must_use]
    pub const fn dy_m(&self) -> f64 {
        self.dy_m
    }

    /// Minimum scaled elevation across the grid in metres.
    #[inline]
    #[must_use]
    pub const fn min_elevation_m(&self) -> f64 {
        self.min_elevation_m
    }

    /// Maximum scaled elevation across the grid in metres.
    #[inline]
    #[must_use]
    pub const fn max_elevation_m(&self) -> f64 {
        self.max_elevation_m
    }

    /// Bottom plane elevation `-base_thickness_m` in metres.
    #[inline]
    #[must_use]
    pub const fn base_z_m(&self) -> f64 {
        -self.extent.base_thickness_m
    }

    /// Immutable row-major slice of pre-scaled elevations in metres.
    #[inline]
    #[must_use]
    pub fn elevations_m(&self) -> &[f64] {
        &self.elevations_m
    }

    /// Tight local-frame axis-aligned bounding box of the solid heightfield.
    #[inline]
    #[must_use]
    pub const fn local_aabb(&self) -> Aabb {
        Aabb {
            min: Point3::new(
                -self.extent.size_x_m,
                -self.extent.size_y_m,
                self.base_z_m(),
            ),
            max: Point3::new(
                self.extent.size_x_m,
                self.extent.size_y_m,
                self.max_elevation_m,
            ),
        }
    }

    #[inline]
    fn grid_x_unchecked(&self, col: usize) -> f64 {
        if col == 0 {
            -self.extent.size_x_m
        } else if col == self.ncell_cols() {
            self.extent.size_x_m
        } else {
            canonical_zero(self.dx_m * (col as f64) - self.extent.size_x_m)
        }
    }

    #[inline]
    fn grid_y_unchecked(&self, row: usize) -> f64 {
        if row == 0 {
            -self.extent.size_y_m
        } else if row == self.ncell_rows() {
            self.extent.size_y_m
        } else {
            canonical_zero(self.dy_m * (row as f64) - self.extent.size_y_m)
        }
    }

    #[inline]
    fn elev_unchecked(&self, row: usize, col: usize) -> f64 {
        self.elevations_m[row * self.ncol + col]
    }

    #[inline]
    fn point_unchecked(&self, row: usize, col: usize) -> [f64; 3] {
        [
            self.grid_x_unchecked(col),
            self.grid_y_unchecked(row),
            self.elev_unchecked(row, col),
        ]
    }

    /// Local `x` coordinate of vertex column `col` (`0..ncol`).
    #[must_use]
    pub fn grid_x(&self, col: usize) -> Option<f64> {
        (col < self.ncol).then(|| self.grid_x_unchecked(col))
    }

    /// Local `y` coordinate of vertex row `row` (`0..nrow`).
    #[must_use]
    pub fn grid_y(&self, row: usize) -> Option<f64> {
        (row < self.nrow).then(|| self.grid_y_unchecked(row))
    }

    /// Scaled elevation in metres at grid vertex `(row, col)`.
    #[must_use]
    pub fn elevation_at_grid(&self, row: usize, col: usize) -> Option<f64> {
        (row < self.nrow && col < self.ncol).then(|| self.elev_unchecked(row, col))
    }

    /// Local 3D position of grid vertex `(row, col)`.
    #[must_use]
    pub fn grid_point(&self, row: usize, col: usize) -> Option<Point3> {
        if row < self.nrow && col < self.ncol {
            let p = self.point_unchecked(row, col);
            Some(Point3::new(p[0], p[1], p[2]))
        } else {
            None
        }
    }

    /// True if grid vertex `(row, col)` lies on the outer footprint perimeter.
    #[inline]
    #[must_use]
    pub fn is_boundary_vertex(&self, row: usize, col: usize) -> bool {
        row == 0 || row + 1 == self.nrow || col == 0 || col + 1 == self.ncol
    }

    #[inline]
    fn valid_tri(&self, id: TriangleId) -> bool {
        id.row < self.ncell_rows() && id.col < self.ncell_cols() && id.tri <= 1
    }

    // -----------------------------------------------------------------------
    // Coarse 2×2 min/max pyramid queries
    // -----------------------------------------------------------------------

    /// Number of levels in the bottom-up 2×2 cell min/max pyramid (`>= 1`).
    /// Level `0` holds individual cells; `pyramid_levels() - 1` is the 1×1 root.
    #[inline]
    #[must_use]
    pub fn pyramid_levels(&self) -> usize {
        self.pyramid.levels.len()
    }

    /// Node grid dimensions `(rows, cols)` at pyramid `level`.
    #[must_use]
    pub fn pyramid_level_dims(&self, level: usize) -> Option<(usize, usize)> {
        self.pyramid.levels.get(level).map(|l| (l.rows, l.cols))
    }

    /// Exact `(min_z_m, max_z_m)` elevation enclosure of pyramid node `(level, node_row, node_col)`.
    #[must_use]
    pub fn pyramid_node_bounds(
        &self,
        level: usize,
        node_row: usize,
        node_col: usize,
    ) -> Option<(f64, f64)> {
        let meta = self.pyramid.levels.get(level)?;
        if node_row >= meta.rows || node_col >= meta.cols {
            return None;
        }
        Some(self.pyramid.node(level, node_row, node_col))
    }

    /// Cell span covered by pyramid node `(level, node_row, node_col)`.
    #[must_use]
    pub fn pyramid_node_span(
        &self,
        level: usize,
        node_row: usize,
        node_col: usize,
    ) -> Option<SubgridBounds> {
        let meta = self.pyramid.levels.get(level)?;
        if node_row >= meta.rows || node_col >= meta.cols {
            return None;
        }
        let (rmin, rmax, cmin, cmax) = self.pyramid.node_cell_span(level, node_row, node_col);
        Some(SubgridBounds {
            rmin,
            rmax,
            cmin,
            cmax,
        })
    }

    /// Exact `(min_z_m, max_z_m)` over all vertices belonging to cells in `bounds`.
    /// Returns `None` if `bounds` is empty or extends past the grid.
    #[must_use]
    pub fn subgrid_elevation_bounds(&self, bounds: SubgridBounds) -> Option<(f64, f64)> {
        self.pyramid.query_minmax(bounds)
    }

    /// Fast pyramid-pruned check whether `aabb` overlaps the elevation interval
    /// `[cell_min_z, cell_max_z]` of at least one cell in the heightfield footprint.
    pub fn aabb_overlaps_surface(&self, aabb: Aabb) -> Result<bool, HeightFieldError> {
        let Some(subgrid) = self.aabb_to_subgrid(
            [aabb.min.x, aabb.min.y, aabb.min.z],
            [aabb.max.x, aabb.max.y, aabb.max.z],
        )?
        else {
            return Ok(false);
        };
        Ok(self
            .pyramid
            .any_cell_overlaps_z(subgrid, aabb.min.z, aabb.max.z))
    }

    /// Fast pyramid-pruned check whether `aabb` overlaps the solid prism region
    /// `[-base_thickness_m, cell_max_z]` of at least one cell in the footprint.
    pub fn aabb_overlaps_solid(&self, aabb: Aabb) -> Result<bool, HeightFieldError> {
        let Some(subgrid) = self.aabb_to_subgrid(
            [aabb.min.x, aabb.min.y, aabb.min.z],
            [aabb.max.x, aabb.max.y, aabb.max.z],
        )?
        else {
            return Ok(false);
        };
        if aabb.max.z < self.base_z_m() {
            return Ok(false);
        }
        let Some((_, max_z)) = self.pyramid.query_minmax(subgrid) else {
            return Ok(false);
        };
        Ok(max_z >= aabb.min.z)
    }

    // -----------------------------------------------------------------------
    // Subgrid & 2-bit triangle zmin mask (MuJoCo `engine_collision_nonconvex`)
    // -----------------------------------------------------------------------

    /// Convert a heightfield-local axis-aligned box `[min, max]` into its tight
    /// overlapping cell subgrid `[rmin, rmax) x [cmin, cmax)`.
    ///
    /// Matches MuJoCo `hfieldBoundsToSubgrid`: returns `Ok(None)` when disjoint
    /// from the solid heightfield support box, and expands symmetrically by one
    /// cell on each side if a zero-width query lies exactly on an interior grid
    /// line (or one cell inward on a perimeter line).
    pub fn aabb_to_subgrid(
        &self,
        min: [f64; 3],
        max: [f64; 3],
    ) -> Result<Option<SubgridBounds>, HeightFieldError> {
        if !is_finite3(min) || !is_finite3(max) {
            return Err(HeightFieldError::InvalidSubgridQuery {
                reason: "query bounds must be finite",
            });
        }
        if min[0] > max[0] || min[1] > max[1] || min[2] > max[2] {
            return Err(HeightFieldError::InvalidSubgridQuery {
                reason: "query bounds must satisfy min <= max on every axis",
            });
        }
        let sx = self.extent.size_x_m;
        let sy = self.extent.size_y_m;
        if min[0] > sx
            || max[0] < -sx
            || min[1] > sy
            || max[1] < -sy
            || min[2] > self.max_elevation_m
            || max[2] < self.base_z_m()
        {
            return Ok(None);
        }

        let nr = self.ncell_rows();
        let nc = self.ncell_cols();
        let inv_span_x = 1.0 / (2.0 * sx);
        let inv_span_y = 1.0 / (2.0 * sy);

        let u_lo = ((min[0] + sx) * inv_span_x * (nc as f64)).floor();
        let u_hi = ((max[0] + sx) * inv_span_x * (nc as f64)).ceil();
        let v_lo = ((min[1] + sy) * inv_span_y * (nr as f64)).floor();
        let v_hi = ((max[1] + sy) * inv_span_y * (nr as f64)).ceil();

        let mut cmin = u_lo.clamp(0.0, nc as f64) as usize;
        let mut cmax = u_hi.clamp(0.0, nc as f64) as usize;
        let mut rmin = v_lo.clamp(0.0, nr as f64) as usize;
        let mut rmax = v_hi.clamp(0.0, nr as f64) as usize;

        // Symmetric expansion when AABB lies exactly on a grid line.
        if cmin == cmax {
            if cmin > 0 {
                cmin -= 1;
            }
            if cmax < nc {
                cmax += 1;
            }
        }
        if rmin == rmax {
            if rmin > 0 {
                rmin -= 1;
            }
            if rmax < nr {
                rmax += 1;
            }
        }

        Ok(Some(SubgridBounds {
            rmin,
            rmax,
            cmin,
            cmax,
        }))
    }

    /// 2-bit mask of triangles in cell `(row, col)` that have at least one top
    /// vertex with elevation `>= zmin` (MuJoCo `mjc_hfieldCellMask`).
    ///
    /// - Bit `0` (`0b01`): `tri = 0` (`[v10, v00, v11]`).
    /// - Bit `1` (`0b10`): `tri = 1` (`[v00, v01, v11]`).
    ///
    /// Returns `0` if `(row, col)` is out of bounds. NaN `zmin` fails closed
    /// and returns `0b11` for any valid cell.
    #[inline]
    #[must_use]
    pub fn cell_zmin_mask(&self, row: usize, col: usize, zmin: f64) -> u8 {
        if row >= self.ncell_rows() || col >= self.ncell_cols() {
            return 0;
        }
        let h00 = self.elev_unchecked(row, col);
        let h10 = self.elev_unchecked(row + 1, col);
        let h01 = self.elev_unchecked(row, col + 1);
        let h11 = self.elev_unchecked(row + 1, col + 1);
        let mut mask = 0_u8;
        if !(h10 < zmin && h00 < zmin && h11 < zmin) {
            mask |= 1;
        }
        if !(h00 < zmin && h01 < zmin && h11 < zmin) {
            mask |= 2;
        }
        mask
    }

    // -----------------------------------------------------------------------
    // Triangle geometry & O(1) adjacency
    // -----------------------------------------------------------------------

    /// Grid vertex `(row, col)` indices of the CCW top triangle `id`.
    #[inline]
    #[must_use]
    pub fn triangle_grid_vertices(&self, id: TriangleId) -> Option<[(usize, usize); 3]> {
        if !self.valid_tri(id) {
            return None;
        }
        Some(Self::tri_grid_vertices_unchecked(id))
    }

    #[inline]
    const fn tri_grid_vertices_unchecked(id: TriangleId) -> [(usize, usize); 3] {
        if id.tri == 0 {
            [
                (id.row + 1, id.col),
                (id.row, id.col),
                (id.row + 1, id.col + 1),
            ]
        } else {
            [
                (id.row, id.col),
                (id.row, id.col + 1),
                (id.row + 1, id.col + 1),
            ]
        }
    }

    /// CCW top triangle vertices `[p0, p1, p2]` in heightfield-local metres.
    #[must_use]
    pub fn triangle_vertices(&self, id: TriangleId) -> Option<[[f64; 3]; 3]> {
        if !self.valid_tri(id) {
            return None;
        }
        let gv = Self::tri_grid_vertices_unchecked(id);
        Some([
            self.point_unchecked(gv[0].0, gv[0].1),
            self.point_unchecked(gv[1].0, gv[1].1),
            self.point_unchecked(gv[2].0, gv[2].1),
        ])
    }

    /// Exact scale-safe unit outward normal (`z > 0`) of top triangle `id`.
    #[must_use]
    pub fn triangle_normal(&self, id: TriangleId) -> Option<[f64; 3]> {
        if !self.valid_tri(id) {
            return None;
        }
        Some(self.tri_normal_unchecked(id))
    }

    #[inline]
    fn tri_normal_unchecked(&self, id: TriangleId) -> [f64; 3] {
        let r = id.row;
        let c = id.col;
        let z00 = self.elev_unchecked(r, c);
        let z10 = self.elev_unchecked(r + 1, c);
        let z01 = self.elev_unchecked(r, c + 1);
        let z11 = self.elev_unchecked(r + 1, c + 1);
        let dx = self.grid_x_unchecked(c + 1) - self.grid_x_unchecked(c);
        let dy = self.grid_y_unchecked(r + 1) - self.grid_y_unchecked(r);
        let (dz_dx, dz_dy) = if id.tri == 0 {
            ((z11 - z10) / dx, (z10 - z00) / dy)
        } else {
            ((z01 - z00) / dx, (z11 - z01) / dy)
        };
        let raw = [-dz_dx, -dz_dy, 1.0];
        if let Some(u) = robust_unit3(raw) {
            u
        } else {
            // Unreachable for finite dz_dx, dz_dy; fallback keeps z >= 0 invariant.
            let unscaled = if id.tri == 0 {
                [-dy * (z11 - z10), -dx * (z10 - z00), dx * dy]
            } else {
                [-dy * (z01 - z00), -dx * (z11 - z01), dx * dy]
            };
            robust_unit3(unscaled).unwrap_or([0.0, 0.0, 1.0])
        }
    }

    /// Unit outward horizontal normal of vertical side face `edge` (`0..3`) of
    /// prism `id` (`edge k` runs CCW from `top[k]` to `top[(k + 1) % 3]`).
    #[must_use]
    pub fn side_normal(&self, id: TriangleId, edge: u8) -> Option<[f64; 3]> {
        if !self.valid_tri(id) || edge >= 3 {
            return None;
        }
        let verts = self.triangle_vertices(id)?;
        Some(side_normal_from_verts(verts, usize::from(edge)))
    }

    /// O(1) lookup of the triangle adjacent to `id` across directed CCW edge
    /// `edge` (`0..3`), or `None` when `edge` lies on the outer footprint border
    /// (or if `id` / `edge` is out of bounds).
    #[inline]
    #[must_use]
    pub fn neighbor_triangle(&self, id: TriangleId, edge: u8) -> Option<TriangleId> {
        if !self.valid_tri(id) || edge >= 3 {
            return None;
        }
        self.neighbor_unchecked(id, edge)
    }

    #[inline]
    fn neighbor_unchecked(&self, id: TriangleId, edge: u8) -> Option<TriangleId> {
        let r = id.row;
        let c = id.col;
        if id.tri == 0 {
            match edge {
                0 => (c > 0).then(|| TriangleId::new(r, c - 1, 1)),
                1 => Some(TriangleId::new(r, c, 1)),
                2 => (r + 1 < self.ncell_rows()).then(|| TriangleId::new(r + 1, c, 1)),
                _ => None,
            }
        } else {
            match edge {
                0 => (r > 0).then(|| TriangleId::new(r - 1, c, 0)),
                1 => (c + 1 < self.ncell_cols()).then(|| TriangleId::new(r, c + 1, 0)),
                2 => Some(TriangleId::new(r, c, 0)),
                _ => None,
            }
        }
    }

    /// O(1) lookup of the neighbor triangle's unit outward top normal across
    /// `edge` (`0..3`), or `None` on an outer boundary edge.
    #[inline]
    #[must_use]
    pub fn neighbor_normal(&self, id: TriangleId, edge: u8) -> Option<[f64; 3]> {
        let nbr = self.neighbor_triangle(id, edge)?;
        Some(self.tri_normal_unchecked(nbr))
    }

    /// Build the full 6-vertex CCW [`TrianglePrism`] record for `id`.
    #[must_use]
    pub fn prism(&self, id: TriangleId) -> Option<TrianglePrism> {
        if !self.valid_tri(id) {
            return None;
        }
        let grid_vertices = Self::tri_grid_vertices_unchecked(id);
        let top = [
            self.point_unchecked(grid_vertices[0].0, grid_vertices[0].1),
            self.point_unchecked(grid_vertices[1].0, grid_vertices[1].1),
            self.point_unchecked(grid_vertices[2].0, grid_vertices[2].1),
        ];
        let bz = self.base_z_m();
        let bottom = [
            [top[0][0], top[0][1], bz],
            [top[1][0], top[1][1], bz],
            [top[2][0], top[2][1], bz],
        ];
        let top_normal = self.tri_normal_unchecked(id);
        let side_normals = [
            side_normal_from_verts(top, 0),
            side_normal_from_verts(top, 1),
            side_normal_from_verts(top, 2),
        ];
        let neighbors = [
            self.neighbor_unchecked(id, 0),
            self.neighbor_unchecked(id, 1),
            self.neighbor_unchecked(id, 2),
        ];
        Some(TrianglePrism {
            id,
            top,
            bottom,
            grid_vertices,
            top_normal,
            side_normals,
            neighbors,
        })
    }

    /// Return the up-to-6 triangles incident to grid vertex `(row, col)` in a
    /// zero-allocation fixed array plus active count.
    #[must_use]
    pub fn vertex_incident_triangles(&self, row: usize, col: usize) -> ([TriangleId; 6], usize) {
        let mut out = [TriangleId::new(0, 0, 0); 6];
        if row >= self.nrow || col >= self.ncol {
            return (out, 0);
        }
        let nr = self.ncell_rows();
        let nc = self.ncell_cols();
        let mut count = 0_usize;
        if row < nr && col < nc {
            out[count] = TriangleId::new(row, col, 0);
            count += 1;
            out[count] = TriangleId::new(row, col, 1);
            count += 1;
        }
        if row < nr && col > 0 {
            out[count] = TriangleId::new(row, col - 1, 1);
            count += 1;
        }
        if row > 0 && col > 0 {
            out[count] = TriangleId::new(row - 1, col - 1, 0);
            count += 1;
            out[count] = TriangleId::new(row - 1, col - 1, 1);
            count += 1;
        }
        if row > 0 && col < nc {
            out[count] = TriangleId::new(row - 1, col, 0);
            count += 1;
        }
        (out, count)
    }

    /// Return the up-to-6 one-ring neighbor grid vertices connected to
    /// `(row, col)` by triangulation edges (fixed array, zero heap allocation).
    #[must_use]
    pub fn vertex_ring_neighbors(&self, row: usize, col: usize) -> ([(usize, usize); 6], usize) {
        let mut out = [(0_usize, 0_usize); 6];
        if row >= self.nrow || col >= self.ncol {
            return (out, 0);
        }
        let mut count = 0_usize;
        if row + 1 < self.nrow {
            out[count] = (row + 1, col);
            count += 1;
        }
        if col > 0 {
            out[count] = (row, col - 1);
            count += 1;
        }
        if row > 0 && col > 0 {
            out[count] = (row - 1, col - 1);
            count += 1;
        }
        if row > 0 {
            out[count] = (row - 1, col);
            count += 1;
        }
        if col + 1 < self.ncol {
            out[count] = (row, col + 1);
            count += 1;
        }
        if row + 1 < self.nrow && col + 1 < self.ncol {
            out[count] = (row + 1, col + 1);
            count += 1;
        }
        (out, count)
    }

    // -----------------------------------------------------------------------
    // Elevation & normal sampling (exact triangle + bilinear)
    // -----------------------------------------------------------------------

    /// Locate cell `(row, col)` and normalized coordinates `(u, v) in [0, 1]^2`
    /// for a heightfield-local `(x, y)` inside `[-size_x_m, +size_x_m] x [-size_y_m, +size_y_m]`.
    fn locate_cell(&self, x: f64, y: f64) -> Option<(usize, usize, f64, f64)> {
        if !(x.is_finite() && y.is_finite()) {
            return None;
        }
        let sx = self.extent.size_x_m;
        let sy = self.extent.size_y_m;
        if x < -sx || x > sx || y < -sy || y > sy {
            return None;
        }
        let nr = self.ncell_rows();
        let nc = self.ncell_cols();
        let gx = ((x + sx) / (2.0 * sx)) * (nc as f64);
        let gy = ((y + sy) / (2.0 * sy)) * (nr as f64);
        let mut col = (gx.floor().clamp(0.0, (nc - 1) as f64)) as usize;
        let mut row = (gy.floor().clamp(0.0, (nr - 1) as f64)) as usize;

        // Guard 1-ULP rounding against exact `grid_x` / `grid_y` nodes.
        while col + 1 < nc && x >= self.grid_x_unchecked(col + 1) {
            col += 1;
        }
        while col > 0 && x < self.grid_x_unchecked(col) {
            col -= 1;
        }
        while row + 1 < nr && y >= self.grid_y_unchecked(row + 1) {
            row += 1;
        }
        while row > 0 && y < self.grid_y_unchecked(row) {
            row -= 1;
        }

        let x0 = self.grid_x_unchecked(col);
        let x1 = self.grid_x_unchecked(col + 1);
        let y0 = self.grid_y_unchecked(row);
        let y1 = self.grid_y_unchecked(row + 1);
        let u = ((x - x0) / (x1 - x0)).clamp(0.0, 1.0);
        let v = ((y - y0) / (y1 - y0)).clamp(0.0, 1.0);
        Some((row, col, u, v))
    }

    /// Sample exact piecewise-linear elevation, unit upward normal, and active
    /// [`TriangleId`] on the triangulated surface at local `(x, y)`.
    ///
    /// Returns `None` if `(x, y)` is non-finite or strictly outside the footprint.
    #[must_use]
    pub fn sample_triangle(&self, x: f64, y: f64) -> Option<(f64, Vec3, TriangleId)> {
        let (row, col, u, v) = self.locate_cell(x, y)?;
        let z00 = self.elev_unchecked(row, col);
        let z10 = self.elev_unchecked(row + 1, col);
        let z01 = self.elev_unchecked(row, col + 1);
        let z11 = self.elev_unchecked(row + 1, col + 1);
        let (tri, z) = if u <= v {
            // tri 0: [v10 (0,1), v00 (0,0), v11 (1,1)]
            // z = z00 + (z11 - z10) * u + (z10 - z00) * v
            (0_u8, z00 + (z11 - z10) * u + (z10 - z00) * v)
        } else {
            // tri 1: [v00 (0,0), v01 (1,0), v11 (1,1)]
            // z = z00 + (z01 - z00) * u + (z11 - z01) * v
            (1_u8, z00 + (z01 - z00) * u + (z11 - z01) * v)
        };
        let id = TriangleId::new(row, col, tri);
        let n = self.tri_normal_unchecked(id);
        Some((canonical_zero(z), Vec3::new(n[0], n[1], n[2]), id))
    }

    /// Sample bilinearly interpolated elevation and analytic surface unit normal
    /// at local `(x, y)`.
    ///
    /// Returns `None` if `(x, y)` is non-finite or strictly outside the footprint.
    #[must_use]
    pub fn sample_bilinear(&self, x: f64, y: f64) -> Option<(f64, Vec3)> {
        let (row, col, u, v) = self.locate_cell(x, y)?;
        let z00 = self.elev_unchecked(row, col);
        let z10 = self.elev_unchecked(row + 1, col);
        let z01 = self.elev_unchecked(row, col + 1);
        let z11 = self.elev_unchecked(row + 1, col + 1);
        let z_bot = z00 + (z01 - z00) * u;
        let z_top = z10 + (z11 - z10) * u;
        let z = z_bot + (z_top - z_bot) * v;

        let dx = self.grid_x_unchecked(col + 1) - self.grid_x_unchecked(col);
        let dy = self.grid_y_unchecked(row + 1) - self.grid_y_unchecked(row);
        let dz_du = (z01 - z00) * (1.0 - v) + (z11 - z10) * v;
        let dz_dv = (z10 - z00) * (1.0 - u) + (z11 - z01) * u;
        let n = robust_unit3([-(dz_du / dx), -(dz_dv / dy), 1.0]).unwrap_or([0.0, 0.0, 1.0]);
        Some((canonical_zero(z), Vec3::new(n[0], n[1], n[2])))
    }

    // -----------------------------------------------------------------------
    // Internal-edge & vertex-star Voronoi normal-cone clamping
    // -----------------------------------------------------------------------

    /// True if `edge` (`0..3`) of triangle `id` is an **interior** edge whose
    /// adjacent triangle is coplanar within [`FLAT_SEAM_TOLERANCE`].
    #[must_use]
    pub fn is_interior_flat_edge(&self, id: TriangleId, edge: u8) -> bool {
        let Some(nbr) = self.neighbor_triangle(id, edge) else {
            return false;
        };
        let n_a = self.tri_normal_unchecked(id);
        let n_b = self.tri_normal_unchecked(nbr);
        let Some(verts) = self.triangle_vertices(id) else {
            return false;
        };
        let k = usize::from(edge);
        let Some(e_dir) = robust_unit3(sub3(verts[(k + 1) % 3], verts[k])) else {
            return false;
        };
        let Some(t_out) = robust_unit3(cross3(e_dir, n_a)) else {
            return false;
        };
        dot3(n_b, t_out).abs() <= FLAT_SEAM_TOLERANCE && dot3(n_b, n_a) > 0.0
    }

    /// True if grid vertex `(row, col)` is strictly interior and all 6 incident
    /// triangles share the same normal within [`FLAT_SEAM_TOLERANCE`].
    #[must_use]
    pub fn is_interior_flat_vertex(&self, row: usize, col: usize) -> bool {
        if row == 0 || row + 1 >= self.nrow || col == 0 || col + 1 >= self.ncol {
            return false;
        }
        let (tris, count) = self.vertex_incident_triangles(row, col);
        if count == 0 {
            return false;
        }
        let n0 = self.tri_normal_unchecked(tris[0]);
        for t in &tris[1..count] {
            let nj = self.tri_normal_unchecked(*t);
            if robust_norm3(sub3(nj, n0)) > FLAT_SEAM_TOLERANCE {
                return false;
            }
        }
        true
    }

    /// Clamp a candidate outward contact normal (heightfield-local) against the
    /// Voronoi normal cone of `feature` on top triangle `id`.
    ///
    /// Returns `None` if `id` / `feature` is out of bounds or `candidate_normal`
    /// is zero / non-finite.
    #[must_use]
    pub fn clamp_feature_normal(
        &self,
        id: TriangleId,
        feature: TriangleFeature,
        candidate_normal: [f64; 3],
    ) -> Option<EdgeClampOutcome> {
        if !self.valid_tri(id) {
            return None;
        }
        let cand = robust_unit3(candidate_normal)?;
        match feature {
            TriangleFeature::Face => {
                let n_a = self.tri_normal_unchecked(id);
                if robust_norm3(sub3(cand, n_a)) <= FLAT_SEAM_TOLERANCE {
                    Some(EdgeClampOutcome::Unchanged(n_a))
                } else if dot3(cand, n_a) < -FLAT_SEAM_TOLERANCE {
                    Some(EdgeClampOutcome::RejectedIntoNeighbor {
                        clamped_normal: n_a,
                    })
                } else {
                    Some(EdgeClampOutcome::Clamped(n_a))
                }
            }
            TriangleFeature::Edge(edge) => self.clamp_edge_normal(id, edge, cand),
            TriangleFeature::Vertex(v_idx) => self.clamp_vertex_normal(id, v_idx, cand),
        }
    }

    /// Clamp a candidate unit outward normal against directed CCW edge `edge`
    /// (`0..3`) of top triangle `id`.
    #[must_use]
    pub fn clamp_edge_normal(
        &self,
        id: TriangleId,
        edge: u8,
        candidate_normal: [f64; 3],
    ) -> Option<EdgeClampOutcome> {
        if !self.valid_tri(id) || edge >= 3 {
            return None;
        }
        let cand = robust_unit3(candidate_normal)?;
        let verts = self.triangle_vertices(id)?;
        let n_a = self.tri_normal_unchecked(id);
        let k = usize::from(edge);
        let e_dir = robust_unit3(sub3(verts[(k + 1) % 3], verts[k]))?;
        let t_out = robust_unit3(cross3(e_dir, n_a))?;

        let cn = dot3(cand, n_a);
        let sn = dot3(cand, t_out);
        let ce = dot3(cand, e_dir);
        let theta_n = sn.atan2(cn);

        let Some(nbr) = self.neighbor_unchecked(id, edge) else {
            // Outer perimeter edge: convex wedge between top face normal `n_a`
            // and vertical exterior wall normal `n_wall`.
            let n_wall = side_normal_from_verts(verts, k);
            let theta_w = dot3(n_wall, t_out).atan2(dot3(n_wall, n_a));
            if theta_n <= 0.0 {
                return Some(EdgeClampOutcome::Clamped(n_a));
            }
            if theta_n >= theta_w {
                return Some(EdgeClampOutcome::Clamped(n_wall));
            }
            if ce.abs() > FLAT_SEAM_TOLERANCE {
                let proj = robust_unit3(add3(scale3(n_a, cn), scale3(t_out, sn))).unwrap_or(n_a);
                return Some(EdgeClampOutcome::Clamped(proj));
            }
            return Some(EdgeClampOutcome::Unchanged(cand));
        };

        let n_b = self.tri_normal_unchecked(nbr);
        let c_b = dot3(n_b, n_a);
        let s_b = dot3(n_b, t_out);

        // Flat interior seam: normal cone is the singleton `{ n_a }`.
        if s_b.abs() <= FLAT_SEAM_TOLERANCE && c_b > 0.0 {
            if sn > FLAT_SEAM_TOLERANCE || cn < 0.0 {
                return Some(EdgeClampOutcome::RejectedIntoNeighbor {
                    clamped_normal: n_a,
                });
            }
            return Some(EdgeClampOutcome::Clamped(n_a));
        }

        // Concave interior valley: no external edge wedge; clamp to `n_a`
        // (rejecting candidates pointing strictly underground below `n_a`).
        if s_b < -FLAT_SEAM_TOLERANCE {
            if cn < -FLAT_SEAM_TOLERANCE {
                return Some(EdgeClampOutcome::RejectedIntoNeighbor {
                    clamped_normal: n_a,
                });
            }
            return Some(EdgeClampOutcome::Clamped(n_a));
        }

        // Convex interior ridge: genuine dihedral wedge `theta in [0, theta_b]`.
        let theta_b = s_b.atan2(c_b);
        if theta_n < -FLAT_SEAM_TOLERANCE {
            if cn < -FLAT_SEAM_TOLERANCE {
                return Some(EdgeClampOutcome::RejectedIntoNeighbor {
                    clamped_normal: n_a,
                });
            }
            return Some(EdgeClampOutcome::Clamped(n_a));
        }
        if theta_n > theta_b + FLAT_SEAM_TOLERANCE {
            return Some(EdgeClampOutcome::RejectedIntoNeighbor {
                clamped_normal: n_b,
            });
        }
        if theta_n <= 0.0 {
            return Some(EdgeClampOutcome::Clamped(n_a));
        }
        if theta_n >= theta_b {
            return Some(EdgeClampOutcome::Clamped(n_b));
        }
        if ce.abs() > FLAT_SEAM_TOLERANCE {
            let proj = robust_unit3(add3(scale3(n_a, cn), scale3(t_out, sn))).unwrap_or(n_a);
            return Some(EdgeClampOutcome::Clamped(proj));
        }
        Some(EdgeClampOutcome::Unchanged(cand))
    }

    /// Clamp a candidate unit outward normal against the exact polar normal cone
    /// of corner `vertex_idx` (`0..3`) of top triangle `id`.
    ///
    /// A unit direction `u` is a valid outward supporting normal at grid vertex
    /// `v` iff `u · (w_i - v) <= 0` for every incident one-ring neighbor `w_i`
    /// (and `u_z >= 0`). On an interior flat vertex, the cone collapses to
    /// `{ n_a }`; on a convex ridge or peak vertex, genuine ridge/peak normals
    /// pass through untouched while ghost lateral tilts are removed by exact
    /// finite active-set projection (0 iterations, zero heap allocation).
    #[must_use]
    pub fn clamp_vertex_normal(
        &self,
        id: TriangleId,
        vertex_idx: u8,
        candidate_normal: [f64; 3],
    ) -> Option<EdgeClampOutcome> {
        if !self.valid_tri(id) || vertex_idx >= 3 {
            return None;
        }
        let cand = robust_unit3(candidate_normal)?;
        let (vr, vc) = Self::tri_grid_vertices_unchecked(id)[usize::from(vertex_idx)];
        let n_a = self.tri_normal_unchecked(id);
        let is_bnd = self.is_boundary_vertex(vr, vc);

        let (inc_tris, n_tris) = self.vertex_incident_triangles(vr, vc);
        let mut inc_normals = [[0.0_f64; 3]; 6];
        let mut all_coplanar = !is_bnd;
        for i in 0..n_tris {
            let nj = self.tri_normal_unchecked(inc_tris[i]);
            inc_normals[i] = nj;
            if all_coplanar && robust_norm3(sub3(nj, n_a)) > FLAT_SEAM_TOLERANCE {
                all_coplanar = false;
            }
        }
        if all_coplanar {
            if robust_norm3(sub3(cand, n_a)) <= FLAT_SEAM_TOLERANCE && dot3(cand, n_a) >= 0.0 {
                return Some(EdgeClampOutcome::Clamped(n_a));
            }
            return Some(EdgeClampOutcome::RejectedIntoNeighbor {
                clamped_normal: n_a,
            });
        }

        let vp = self.point_unchecked(vr, vc);
        let (ring, n_ring) = self.vertex_ring_neighbors(vr, vc);
        let mut edges = [[0.0_f64; 3]; 7];
        let mut n_top_edges = 0_usize;
        for &(rr, cc) in &ring[..n_ring] {
            if let Some(u) = robust_unit3(sub3(self.point_unchecked(rr, cc), vp)) {
                edges[n_top_edges] = u;
                n_top_edges += 1;
            }
        }
        let mut n_edges = n_top_edges;
        if is_bnd {
            edges[n_edges] = [0.0, 0.0, -1.0];
            n_edges += 1;
        }

        let is_feasible = |u: [f64; 3]| -> bool {
            if u[2] < -FLAT_SEAM_TOLERANCE {
                return false;
            }
            for e in &edges[..n_edges] {
                if dot3(u, *e) > FLAT_SEAM_TOLERANCE {
                    return false;
                }
            }
            true
        };

        if is_feasible(cand) {
            return Some(EdgeClampOutcome::Unchanged(cand));
        }

        let violates_top = edges[..n_top_edges]
            .iter()
            .any(|e| dot3(cand, *e) > FLAT_SEAM_TOLERANCE);

        let mut best_u: Option<[f64; 3]> = None;
        let mut best_dot = -2.0_f64;
        let mut consider = |u: [f64; 3]| {
            if !is_feasible(u) {
                return;
            }
            let d = dot3(u, cand);
            if d > best_dot {
                best_dot = d;
                best_u = Some(u);
            }
        };

        // 0-dimensional extreme candidates: incident triangle normals.
        for &nj in &inc_normals[..n_tris] {
            consider(nj);
        }
        // 1-active constraint projections onto each edge plane `u · e_i = 0`.
        for &e in &edges[..n_edges] {
            let p = sub3(cand, scale3(e, dot3(cand, e)));
            if robust_norm3(p) > 1.0e-14
                && let Some(u) = robust_unit3(p)
            {
                consider(u);
            }
        }
        // 2-active constraint extreme rays `±(e_i x e_j)`.
        for i in 0..n_edges {
            for j in (i + 1)..n_edges {
                let cr = cross3(edges[i], edges[j]);
                if robust_norm3(cr) > 1.0e-14
                    && let Some(u) = robust_unit3(cr)
                {
                    consider(u);
                    consider(canonical_vec3([-u[0], -u[1], -u[2]]));
                }
            }
        }

        match best_u {
            None => {
                // Strictly concave bowl or saddle vertex: empty polar cone.
                if dot3(cand, n_a) < -FLAT_SEAM_TOLERANCE {
                    Some(EdgeClampOutcome::RejectedIntoNeighbor {
                        clamped_normal: n_a,
                    })
                } else {
                    Some(EdgeClampOutcome::Clamped(n_a))
                }
            }
            Some(u) => {
                if violates_top {
                    Some(EdgeClampOutcome::RejectedIntoNeighbor { clamped_normal: u })
                } else {
                    Some(EdgeClampOutcome::Clamped(u))
                }
            }
        }
    }

    /// True if unit direction `normal` lies within the admissible outward normal
    /// cone of `feature` on top triangle `id` (within `tolerance_rad_sin`).
    ///
    /// Used by SAT prism-vs-box contact resolution to reject ghost penetration
    /// exit axes anchored on flat or concave interior seams while keeping all
    /// genuine convex ridge/peak axes.
    #[must_use]
    pub fn is_normal_in_feature_cone(
        &self,
        id: TriangleId,
        feature: TriangleFeature,
        normal: [f64; 3],
    ) -> bool {
        let Some(outcome) = self.clamp_feature_normal(id, feature, normal) else {
            return false;
        };
        match outcome {
            EdgeClampOutcome::Unchanged(_) => true,
            EdgeClampOutcome::Clamped(clamped) => {
                let Some(u) = robust_unit3(normal) else {
                    return false;
                };
                robust_norm3(sub3(u, clamped)) <= 1.0e-9
            }
            EdgeClampOutcome::RejectedIntoNeighbor { .. } => false,
        }
    }

    // -----------------------------------------------------------------------
    // Pyramid-accelerated exact raycast
    // -----------------------------------------------------------------------

    /// Cast a ray `origin + t * dir` (`0 <= t <= t_max`) against the solid
    /// heightfield in heightfield-local coordinates using top-down min/max
    /// pyramid culling.
    ///
    /// Tests elevated top triangles, outer vertical perimeter walls, and flat
    /// bottom faces. Returns the earliest hit in `[0, t_max]` with deterministic
    /// tie-break on `(triangle, surface)`.
    pub fn raycast(
        &self,
        origin: Point3,
        dir: Vec3,
        t_max: f64,
    ) -> Result<Option<HeightFieldRayHit>, HeightFieldError> {
        let o = [origin.x, origin.y, origin.z];
        let d = [dir.x, dir.y, dir.z];
        if !is_finite3(o) {
            return Err(HeightFieldError::InvalidRay {
                reason: "origin must be finite",
            });
        }
        if !is_finite3(d) || robust_norm3(d) == 0.0 {
            return Err(HeightFieldError::InvalidRay {
                reason: "direction must be finite and non-zero",
            });
        }
        if !t_max.is_finite() || t_max < 0.0 {
            return Err(HeightFieldError::InvalidRay {
                reason: "t_max must be finite and non-negative",
            });
        }

        let base_z = self.base_z_m();
        let root_lvl = self.pyramid.root_level();
        let root_aabb_min = [-self.extent.size_x_m, -self.extent.size_y_m, base_z];
        let root_aabb_max = [
            self.extent.size_x_m,
            self.extent.size_y_m,
            self.max_elevation_m,
        ];
        let Some(root_t_enter) = ray_aabb_enter(o, d, root_aabb_min, root_aabb_max, t_max) else {
            return Ok(None);
        };

        let mut stack = [(0_usize, 0_usize, 0_usize, 0.0_f64); 256];
        let mut sp = 0_usize;
        stack[sp] = (root_lvl, 0, 0, root_t_enter);
        sp += 1;

        let mut best: Option<HeightFieldRayHit> = None;
        let mut best_t = t_max;

        while sp > 0 {
            sp -= 1;
            let (lvl, n_row, n_col, t_enter) = stack[sp];
            if t_enter > best_t {
                continue;
            }
            if lvl == 0 {
                for tri in 0..=1_u8 {
                    let id = TriangleId::new(n_row, n_col, tri);
                    if let Some(prism) = self.prism(id) {
                        raycast_prism(o, d, &prism, &mut best, &mut best_t);
                    }
                }
                continue;
            }

            let child_lvl = lvl - 1;
            let child_meta = &self.pyramid.levels[child_lvl];
            let cr0 = n_row * 2;
            let cc0 = n_col * 2;
            let mut children = [(0_usize, 0_usize, 0.0_f64); 4];
            let mut n_children = 0_usize;
            for dr in 0..2_usize {
                let cr = cr0 + dr;
                if cr >= child_meta.rows {
                    continue;
                }
                for dc in 0..2_usize {
                    let cc = cc0 + dc;
                    if cc >= child_meta.cols {
                        continue;
                    }
                    let (r0, r1, c0, c1) = self.pyramid.node_cell_span(child_lvl, cr, cc);
                    let (_, hi_z) = self.pyramid.node(child_lvl, cr, cc);
                    let bmin = [self.grid_x_unchecked(c0), self.grid_y_unchecked(r0), base_z];
                    let bmax = [self.grid_x_unchecked(c1), self.grid_y_unchecked(r1), hi_z];
                    if let Some(te) = ray_aabb_enter(o, d, bmin, bmax, best_t) {
                        children[n_children] = (cr, cc, te);
                        n_children += 1;
                    }
                }
            }
            // Sort descending by `t_enter` so the nearest child pops first.
            for i in 1..n_children {
                let key = children[i];
                let mut j = i;
                while j > 0 && children[j - 1].2.total_cmp(&key.2).is_lt() {
                    children[j] = children[j - 1];
                    j -= 1;
                }
                children[j] = key;
            }
            for &(cr, cc, te) in &children[..n_children] {
                stack[sp] = (child_lvl, cr, cc, te);
                sp += 1;
            }
        }

        Ok(best)
    }

    /// Distance squared from point `p` to an exterior boundary of `prism`
    /// (top triangle, bottom triangle, and outer perimeter vertical quads).
    fn point_prism_surface_dist_sq(&self, p: [f64; 3], id: TriangleId) -> f64 {
        let Some(prism) = self.prism(id) else {
            return f64::INFINITY;
        };
        let (qt, _, _) = closest_point_on_triangle(p, prism.top[0], prism.top[1], prism.top[2]);
        let dt = sub3(p, qt);
        let mut best_d2 = dot3(dt, dt);

        let (qb, _, _) =
            closest_point_on_triangle(p, prism.bottom[0], prism.bottom[2], prism.bottom[1]);
        let db = sub3(p, qb);
        best_d2 = best_d2.min(dot3(db, db));

        for k in 0..3_usize {
            if prism.neighbors[k].is_some() {
                continue;
            }
            let k1 = (k + 1) % 3;
            let (q1, _, _) =
                closest_point_on_triangle(p, prism.bottom[k], prism.bottom[k1], prism.top[k1]);
            let d1 = sub3(p, q1);
            best_d2 = best_d2.min(dot3(d1, d1));
            let (q2, _, _) =
                closest_point_on_triangle(p, prism.bottom[k], prism.top[k1], prism.top[k]);
            let d2 = sub3(p, q2);
            best_d2 = best_d2.min(dot3(d2, d2));
        }
        best_d2
    }
}

#[inline]
fn side_normal_from_verts(verts: [[f64; 3]; 3], edge: usize) -> [f64; 3] {
    let e = sub3(verts[(edge + 1) % 3], verts[edge]);
    robust_unit3([e[1], -e[0], 0.0]).unwrap_or([1.0, 0.0, 0.0])
}

#[allow(clippy::too_many_arguments)]
fn record_ray_hit(
    o: [f64; 3],
    d: [f64; 3],
    triangle: TriangleId,
    t: f64,
    normal: [f64; 3],
    surface: PrismSurface,
    best: &mut Option<HeightFieldRayHit>,
    best_t: &mut f64,
) {
    let better = match best {
        None => t <= *best_t,
        Some(prev) => {
            t < prev.t || (t == prev.t && (triangle, surface) < (prev.triangle, prev.surface))
        }
    };
    if better {
        let p = add3(o, scale3(d, t));
        *best_t = t;
        *best = Some(HeightFieldRayHit {
            t,
            point: Point3::new(p[0], p[1], p[2]),
            normal: Vec3::new(normal[0], normal[1], normal[2]),
            triangle,
            surface,
        });
    }
}

fn raycast_prism(
    o: [f64; 3],
    d: [f64; 3],
    prism: &TrianglePrism,
    best: &mut Option<HeightFieldRayHit>,
    best_t: &mut f64,
) {
    // Top face (CCW from +z).
    if let Some(t) = ray_triangle(o, d, prism.top[0], prism.top[1], prism.top[2], *best_t) {
        record_ray_hit(
            o,
            d,
            prism.id,
            t,
            prism.top_normal,
            PrismSurface::Top,
            best,
            best_t,
        );
    }

    // Exterior vertical perimeter side quads (skip internal shared walls).
    for k in 0..3_usize {
        if prism.neighbors[k].is_some() {
            continue;
        }
        let k1 = (k + 1) % 3;
        let b0 = prism.bottom[k];
        let b1 = prism.bottom[k1];
        let t1 = prism.top[k1];
        let t0 = prism.top[k];
        let surf = PrismSurface::OuterWall(k as u8);
        if let Some(t) = ray_triangle(o, d, b0, b1, t1, *best_t) {
            record_ray_hit(o, d, prism.id, t, prism.side_normals[k], surf, best, best_t);
        }
        if let Some(t) = ray_triangle(o, d, b0, t1, t0, *best_t) {
            record_ray_hit(o, d, prism.id, t, prism.side_normals[k], surf, best, best_t);
        }
    }

    // Flat bottom face (CW from +z = CCW from -z).
    if let Some(t) = ray_triangle(
        o,
        d,
        prism.bottom[0],
        prism.bottom[2],
        prism.bottom[1],
        *best_t,
    ) {
        record_ray_hit(
            o,
            d,
            prism.id,
            t,
            [0.0, 0.0, -1.0],
            PrismSurface::Bottom,
            best,
            best_t,
        );
    }
}

/// Slab-method ray vs AABB entry parameter in `[0, t_max]` (double-sided, NaN-safe).
fn ray_aabb_enter(
    o: [f64; 3],
    d: [f64; 3],
    bmin: [f64; 3],
    bmax: [f64; 3],
    t_max: f64,
) -> Option<f64> {
    let mut t_lo = 0.0_f64;
    let mut t_hi = t_max;
    for axis in 0..3 {
        let inv = 1.0 / d[axis];
        if !inv.is_finite() {
            if o[axis] < bmin[axis] || o[axis] > bmax[axis] {
                return None;
            }
        } else {
            let mut t0 = (bmin[axis] - o[axis]) * inv;
            let mut t1 = (bmax[axis] - o[axis]) * inv;
            if t0.is_nan() || t1.is_nan() {
                continue;
            }
            if t0 > t1 {
                core::mem::swap(&mut t0, &mut t1);
            }
            // Small conservative inflation guards IEEE-754 slab rounding on borders.
            t_lo = t_lo.max(t0.next_down().next_down());
            t_hi = t_hi.min(t1.next_up().next_up());
            if t_lo > t_hi {
                return None;
            }
        }
    }
    Some(t_lo.max(0.0))
}

/// Double-sided Möller-Trumbore ray-triangle intersection returning `t in [0, t_max]`.
fn ray_triangle(
    o: [f64; 3],
    d: [f64; 3],
    v0: [f64; 3],
    v1: [f64; 3],
    v2: [f64; 3],
    t_max: f64,
) -> Option<f64> {
    const BARY_EPS: f64 = 1.0e-12;
    let e1 = sub3(v1, v0);
    let e2 = sub3(v2, v0);
    let pvec = cross3(d, e2);
    let det = dot3(e1, pvec);
    let area_scale = robust_norm3(e1) * robust_norm3(e2) * robust_norm3(d);
    if det.abs() <= MIN_VECTOR_NORM * area_scale.max(1.0) {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = sub3(o, v0);
    let u = dot3(tvec, pvec) * inv_det;
    if !(-BARY_EPS..=1.0 + BARY_EPS).contains(&u) {
        return None;
    }
    let qvec = cross3(tvec, e1);
    let v = dot3(d, qvec) * inv_det;
    if v < -BARY_EPS || u + v > 1.0 + BARY_EPS {
        return None;
    }
    let t = dot3(e2, qvec) * inv_det;
    if t >= -BARY_EPS && t <= t_max {
        Some(t.max(0.0))
    } else {
        None
    }
}

#[inline]
fn point_aabb_dist_sq(p: [f64; 3], bmin: [f64; 3], bmax: [f64; 3]) -> f64 {
    let mut sum = 0.0_f64;
    for axis in 0..3 {
        let delta = if p[axis] < bmin[axis] {
            bmin[axis] - p[axis]
        } else if p[axis] > bmax[axis] {
            p[axis] - bmax[axis]
        } else {
            0.0
        };
        sum += delta * delta;
    }
    sum
}

impl Chart for HeightFieldChart {
    fn eval(&self, x: Point3, cx: &Cx<'_>) -> ChartSample {
        let p = [x.x, x.y, x.z];
        if !is_finite3(p) || cx.checkpoint().is_err() {
            return ChartSample {
                signed_distance: f64::NAN,
                gradient: None,
                lipschitz: None,
                error: NumericalCertificate::no_claim(),
            };
        }

        let base_z = self.base_z_m();
        let inside = match self.sample_triangle(x.x, x.y) {
            Some((z_surf, _, _)) => x.z >= base_z && x.z <= z_surf,
            None => false,
        };

        // Initialize upper bound from the local column (if over footprint) so
        // branch-and-bound prunes almost all distant pyramid blocks immediately.
        let mut best_d2 = f64::INFINITY;
        if let Some((_, _, id)) = self.sample_triangle(x.x, x.y) {
            best_d2 = self.point_prism_surface_dist_sq(p, id);
        }

        let mut stack = [(0_usize, 0_usize, 0_usize, 0.0_f64); 256];
        let mut sp = 0_usize;
        stack[sp] = (self.pyramid.root_level(), 0, 0, 0.0);
        sp += 1;

        let mut visited = 0_usize;
        while sp > 0 {
            visited += 1;
            if visited.is_multiple_of(CHECKPOINT_STRIDE) && cx.checkpoint().is_err() {
                return ChartSample {
                    signed_distance: f64::NAN,
                    gradient: None,
                    lipschitz: None,
                    error: NumericalCertificate::no_claim(),
                };
            }
            sp -= 1;
            let (lvl, n_row, n_col, lower_d2) = stack[sp];
            if lower_d2 > best_d2 {
                continue;
            }
            if lvl == 0 {
                let d0 = self.point_prism_surface_dist_sq(p, TriangleId::new(n_row, n_col, 0));
                let d1 = self.point_prism_surface_dist_sq(p, TriangleId::new(n_row, n_col, 1));
                best_d2 = best_d2.min(d0).min(d1);
                continue;
            }

            let child_lvl = lvl - 1;
            let child_meta = &self.pyramid.levels[child_lvl];
            let cr0 = n_row * 2;
            let cc0 = n_col * 2;
            let mut children = [(0_usize, 0_usize, 0.0_f64); 4];
            let mut n_children = 0_usize;
            for dr in 0..2_usize {
                let cr = cr0 + dr;
                if cr >= child_meta.rows {
                    continue;
                }
                for dc in 0..2_usize {
                    let cc = cc0 + dc;
                    if cc >= child_meta.cols {
                        continue;
                    }
                    let (r0, r1, c0, c1) = self.pyramid.node_cell_span(child_lvl, cr, cc);
                    let (_, hi_z) = self.pyramid.node(child_lvl, cr, cc);
                    let bmin = [self.grid_x_unchecked(c0), self.grid_y_unchecked(r0), base_z];
                    let bmax = [self.grid_x_unchecked(c1), self.grid_y_unchecked(r1), hi_z];
                    let ld2 = point_aabb_dist_sq(p, bmin, bmax);
                    if ld2 <= best_d2 {
                        children[n_children] = (cr, cc, ld2);
                        n_children += 1;
                    }
                }
            }
            for i in 1..n_children {
                let key = children[i];
                let mut j = i;
                while j > 0 && children[j - 1].2.total_cmp(&key.2).is_lt() {
                    children[j] = children[j - 1];
                    j -= 1;
                }
                children[j] = key;
            }
            for &(cr, cc, ld2) in &children[..n_children] {
                stack[sp] = (child_lvl, cr, cc, ld2);
                sp += 1;
            }
        }

        let dist = best_d2.sqrt();
        let signed_distance = if dist == 0.0 {
            0.0
        } else if inside {
            -dist
        } else {
            dist
        };
        let error = if signed_distance.is_finite() {
            NumericalCertificate::estimate(signed_distance, signed_distance)
        } else {
            NumericalCertificate::no_claim()
        };

        ChartSample {
            signed_distance,
            gradient: None,
            lipschitz: None,
            error,
        }
    }

    fn support(&self) -> Aabb {
        self.local_aabb()
    }

    fn trace_step_claim(&self) -> TraceStepClaim {
        TraceStepClaim::NoClaim
    }

    fn topology_hint(&self) -> BettiBounds {
        if self.min_elevation_m > self.base_z_m() {
            BettiBounds::exact(1, 0, 0)
        } else {
            BettiBounds::unknown()
        }
    }

    fn name(&self) -> &'static str {
        "geom/heightfield"
    }

    fn differentiability(&self) -> Differentiability {
        Differentiability::C0
    }
}
