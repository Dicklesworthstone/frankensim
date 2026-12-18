//! Concavity-preserving concave-to-convex mesh decomposition (bead
//! `frankensim-physika-uplift-root-0vyf4.3`).
//!
//! Pure-Rust L2 geometry decomposition for dynamic concave rigid bodies (gear
//! teeth, escapement wheels, hollow boxes with internal cavities, L-brackets,
//! C-channels, hollow tubes, and smooth concave craters):
//!
//! 1. **Manifold shell decomposition & orientation validation:** pairs opposite
//!    directed edges by exact coordinates (unifying UV-split coincident
//!    vertices deterministically) via Union-Find to separate closed oriented
//!    2-manifold shells. Open boundaries, duplicate/non-manifold edges,
//!    zero-volume shells, and triangle-triangle self-intersections fail closed
//!    with [`DecompError::NonSolidSurface`] carrying [`DecompositionSurfaceFallback`].
//!    Standalone globally inverted shells (`volume < 0` with no enclosing outer
//!    shell) obey [`OrientationPolicy`] (`RefuseInverted` default, `FlipInverted`
//!    opt-in).
//! 2. **Signed-solid-angle cavity pairing:** pairs inward-oriented cavity shells
//!    (`volume < 0`) with their smallest-volume enclosing positive outer shell
//!    using AABB containment plus exact Van Oosterom–Strackee normalized
//!    winding number (`|W| > 0.5`, i.e. `|Omega| > 2*pi`) evaluated strictly
//!    with [`fs_math::det::atan2`] and [`Dd`] compensated summation for
//!    cross-ISA bit-determinism.
//! 3. **Surface-normal ray-exit concavity metric (NOT volume difference):**
//!    uses wall-thickness-aware tolerance `tau = min(0.02 * max_extent, V / A)`
//!    (overridable via [`DecompConfig::concavity_tolerance_m`]), builds
//!    scale-normalized convex hulls via [`ConvexHull::from_points_scale_normalized`],
//!    and evaluates 7 surface sample points per triangle directly in normalized
//!    coordinates against outward hull half-spaces (`n_p . n_f > 0.01`).
//! 4. **Reentrant-crease interior-bisector splitting & principal-axis fallback:**
//!    collects sharp concave creases where `(n_other x n_this) . (q - p) > 0.3 * ||q - p||`
//!    with interior bisector planes `normalize(n_other - n_this)`, scores
//!    balanced creases by `edge_len^2 * (1 - dist / span)`, falls back to
//!    5-iteration deterministic power iteration on centered points snapped
//!    within `0.15 * (high - low)`, clips triangles and creases via canonical
//!    Sutherland–Hodgman clipping, and discards zero-thickness slivers below
//!    `0.05 * tol`.
//!
//! Authority: always [`NumericalKind::Estimate`] (surface-sampled concavity
//! bound over 7 points per triangle, not a certified Hausdorff enclosure).
#![forbid(unsafe_code)]

use crate::hull::{ConvexHull, HullError};
use crate::moments::{MeshMoments, MeshMomentsError};
use crate::primitives::{add, cross, dot, scale, sub};
use core::cmp::Ordering;
use core::fmt;
use fs_evidence::NumericalKind;
use fs_exec::Cx;
use fs_math::dd::Dd;
use fs_rep_mesh::Soup;
use std::collections::BTreeMap;

/// Default maximum total convex parts across all solid components.
pub const DEFAULT_DECOMP_MAX_PARTS: usize = 4096;

/// Default maximum binary split recursion depth.
pub const DEFAULT_DECOMP_MAX_DEPTH: usize = 48;

/// Default maximum deterministic work units per decomposition call.
pub const DEFAULT_DECOMP_MAX_WORK_UNITS: u64 = 50_000_000;

/// Default maximum estimated memory budget in bytes (256 MiB).
pub const DEFAULT_DECOMP_MAX_BYTES: usize = 256 * 1024 * 1024;

/// Stride for polling `Cx` and work budget in tight loops.
const POLL_STRIDE: usize = 256;

/// Policy governing standalone globally inverted shells (`volume < 0` with no
/// enclosing positive outer shell).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OrientationPolicy {
    /// Fail closed on standalone globally inverted shells (default).
    #[default]
    RefuseInverted,
    /// Opt-in: flip triangle winding on standalone globally inverted shells so
    /// they become positive-volume outward-oriented solids.
    FlipInverted,
}

/// Explicit deterministic resource ceilings for [`decompose_concave_mesh`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecompBudget {
    /// Maximum total convex parts emitted across all solid components.
    pub max_parts: usize,
    /// Maximum binary split recursion depth.
    pub max_depth: usize,
    /// Maximum deterministic work units (edge pairings, cavity winding
    /// evaluations, self-intersection checks, ray-exit samples, clipping steps).
    pub max_work_units: u64,
    /// Maximum estimated retained + scratch memory budget in bytes.
    pub max_bytes: usize,
}

impl Default for DecompBudget {
    fn default() -> Self {
        Self {
            max_parts: DEFAULT_DECOMP_MAX_PARTS,
            max_depth: DEFAULT_DECOMP_MAX_DEPTH,
            max_work_units: DEFAULT_DECOMP_MAX_WORK_UNITS,
            max_bytes: DEFAULT_DECOMP_MAX_BYTES,
        }
    }
}

/// Configuration for [`decompose_concave_mesh`] and [`decompose_concave_indexed`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DecompConfig {
    /// Optional absolute surface-normal ray-exit concavity tolerance (metres).
    /// When `None`, defaults per solid component to wall-thickness-aware
    /// `min(0.02 * max_extent, V / A)`.
    pub concavity_tolerance_m: Option<f64>,
    /// Policy for standalone globally inverted shells.
    pub orientation_policy: OrientationPolicy,
    /// Explicit work, depth, part-count, and memory ceilings.
    pub budget: DecompBudget,
}

/// Structured non-solid surface refusal diagnostic when an input mesh violates
/// closed-manifold watertight solid preconditions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecompositionSurfaceFallback {
    /// One or more directed edges had no opposite directed twin (open boundary / hole).
    OpenBoundary {
        /// Count of unpaired boundary half-edges detected.
        unpaired_half_edges: usize,
    },
    /// One or more directed edges occurred multiple times with identical
    /// orientation (non-manifold fan, duplicate face, or local winding mismatch).
    NonManifoldEdge {
        /// Count of duplicate directed half-edges detected.
        duplicate_half_edges: usize,
    },
    /// A closed connected shell had zero or numerically degenerate signed volume.
    ZeroVolumeShell {
        /// Canonical zero-based shell index.
        shell_index: usize,
    },
    /// Detected triangle-triangle self-intersection or invalid cavity/outer nesting.
    SelfIntersecting {
        /// Machine-stable diagnostic reason.
        reason: &'static str,
    },
}

impl fmt::Display for DecompositionSurfaceFallback {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OpenBoundary {
                unpaired_half_edges,
            } => write!(
                f,
                "open surface boundary ({unpaired_half_edges} unpaired half-edges)"
            ),
            Self::NonManifoldEdge {
                duplicate_half_edges,
            } => write!(
                f,
                "non-manifold edge or winding conflict ({duplicate_half_edges} duplicate half-edges)"
            ),
            Self::ZeroVolumeShell { shell_index } => {
                write!(f, "closed shell {shell_index} has zero or degenerate volume")
            }
            Self::SelfIntersecting { reason } => {
                write!(f, "self-intersecting or invalid solid nesting: {reason}")
            }
        }
    }
}

/// Typed refusal for concave-to-convex mesh decomposition.
#[derive(Clone, Debug, PartialEq)]
pub enum DecompError {
    /// Configuration parameters are invalid (non-finite/non-positive tolerance or zero budget).
    InvalidConfig {
        /// Machine-stable diagnostic reason.
        reason: &'static str,
    },
    /// Input mesh has fewer than 4 triangles and cannot enclose a 3D solid.
    EmptyOrTooSmall {
        /// Supplied triangle count.
        triangles: usize,
    },
    /// A triangle referenced an out-of-range vertex index.
    InvalidIndex {
        /// Zero-based triangle index.
        triangle: usize,
        /// Corner index (`0..3`).
        corner: usize,
        /// Out-of-bounds vertex index.
        index: u32,
        /// Available position count.
        positions: usize,
    },
    /// A triangle vertex had a `NaN` or infinite coordinate.
    NonFiniteVertex {
        /// Zero-based triangle index.
        triangle: usize,
        /// Corner index (`0..3`).
        corner: usize,
    },
    /// Input mesh failed closed-manifold solid preconditions.
    NonSolidSurface(DecompositionSurfaceFallback),
    /// A standalone shell had negative signed volume with no enclosing outer
    /// shell while [`OrientationPolicy::RefuseInverted`] is active.
    InvertedShell {
        /// Canonical zero-based shell index.
        shell_index: usize,
        /// Computed negative signed volume.
        signed_volume: f64,
    },
    /// An explicit [`DecompBudget`] limit was exceeded.
    BudgetExceeded {
        /// Name of the exceeded limit (`"max_parts"`, `"max_work_units"`, or `"max_bytes"`).
        limit: &'static str,
        /// Observed or required value.
        observed: u64,
        /// Configured ceiling.
        ceiling: u64,
    },
    /// Convex hull construction refused an unexpected degenerate configuration.
    Hull(HullError),
    /// Signed-tetrahedra moments computation refused.
    Moments(MeshMomentsError),
    /// Execution was cancelled through [`Cx`].
    Cancelled,
}

impl fmt::Display for DecompError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig { reason } => write!(f, "invalid decomposition config: {reason}"),
            Self::EmptyOrTooSmall { triangles } => write!(
                f,
                "closed 3D mesh requires at least 4 triangles, got {triangles}"
            ),
            Self::InvalidIndex {
                triangle,
                corner,
                index,
                positions,
            } => write!(
                f,
                "triangle {triangle} corner {corner} references vertex {index}, \
                 but only {positions} positions exist"
            ),
            Self::NonFiniteVertex { triangle, corner } => write!(
                f,
                "triangle {triangle} corner {corner} has non-finite coordinate"
            ),
            Self::NonSolidSurface(fb) => write!(f, "non-solid input surface: {fb}"),
            Self::InvertedShell {
                shell_index,
                signed_volume,
            } => write!(
                f,
                "standalone shell {shell_index} is globally inverted (signed volume {signed_volume:.6e}); \
                 set OrientationPolicy::FlipInverted to opt into flipping"
            ),
            Self::BudgetExceeded {
                limit,
                observed,
                ceiling,
            } => write!(
                f,
                "decomposition budget `{limit}` exceeded: observed {observed} > ceiling {ceiling}"
            ),
            Self::Hull(e) => write!(f, "convex hull error during decomposition: {e}"),
            Self::Moments(e) => write!(f, "mesh moments error during decomposition: {e}"),
            Self::Cancelled => write!(f, "concave decomposition cancelled via Cx"),
        }
    }
}

impl core::error::Error for DecompError {}

impl From<HullError> for DecompError {
    fn from(err: HullError) -> Self {
        Self::Hull(err)
    }
}

impl From<MeshMomentsError> for DecompError {
    fn from(err: MeshMomentsError) -> Self {
        Self::Moments(err)
    }
}

/// One convex piece emitted by [`decompose_concave_mesh`].
#[derive(Clone, Debug, PartialEq)]
pub struct DecomposedPart {
    /// Scale-normalized [`ConvexHull`] in `[-0.5, 0.5]^3` local coordinates.
    pub hull: ConvexHull,
    /// World-space AABB midpoint `mid` used to normalize this part.
    pub mid: [f64; 3],
    /// World-space normalization extent `size > 0` (`world = mid + size * local`).
    pub size: f64,
    /// World-space extreme vertices matching `hull.vertices()` one-to-one.
    pub world_vertices: Vec<[f64; 3]>,
    /// Exact unit-density geometric moments of this convex part in world coordinates.
    pub moments: MeshMoments,
    /// Measured maximum surface-normal ray-exit error (metres) over all
    /// 7-point triangle samples belonging to this convex piece.
    pub max_ray_exit_error_m: f64,
    /// Zero-based solid component index (outer shell + paired cavities) that
    /// generated this part.
    pub source_component: usize,
}

impl DecomposedPart {
    /// Map a point from normalized `[-0.5, 0.5]^3` hull space to world space.
    #[must_use]
    pub fn world_point(&self, local: [f64; 3]) -> [f64; 3] {
        [
            self.mid[0] + self.size * local[0],
            self.mid[1] + self.size * local[1],
            self.mid[2] + self.size * local[2],
        ]
    }

    /// Map a point from world space into normalized `[-0.5, 0.5]^3` hull space.
    #[must_use]
    pub fn local_point(&self, world: [f64; 3]) -> [f64; 3] {
        [
            (world[0] - self.mid[0]) / self.size,
            (world[1] - self.mid[1]) / self.size,
            (world[2] - self.mid[2]) / self.size,
        ]
    }

    /// Maximum signed half-space distance `size * max_p (n_p . q - d_p)` from
    /// `world_p` to this convex part's outward bounding planes.
    ///
    /// Strictly positive values prove `world_p` lies outside the convex hull
    /// by at least that Euclidean distance (a sound lower bound on clearance).
    /// Non-positive values mean `world_p` lies inside or on the boundary.
    #[must_use]
    pub fn max_plane_signed_distance(&self, world_p: [f64; 3]) -> f64 {
        let q = self.local_point(world_p);
        let planes = extract_hull_planes(&self.hull);
        let mut max_sd = f64::NEG_INFINITY;
        for (n_p, d_p) in planes {
            let sd = dot(n_p, q) - d_p;
            if sd > max_sd {
                max_sd = sd;
            }
        }
        max_sd * self.size
    }

    /// Whether `world_p` lies inside (or within `margin` metres outside) this
    /// convex part's half-space intersection.
    #[must_use]
    pub fn contains_point(&self, world_p: [f64; 3], margin: f64) -> bool {
        self.max_plane_signed_distance(world_p) <= margin
    }

    /// Whether a probe sphere `(center, radius)` is strictly clear of this
    /// convex part (guaranteed disjoint when `max_plane_signed_distance(center) > radius`).
    #[must_use]
    pub fn sphere_clears(&self, center: [f64; 3], radius: f64) -> bool {
        self.max_plane_signed_distance(center) > radius
    }

    /// Exact convex-polytope ray-slab intersection test for ray
    /// `p(t) = origin + t * dir` over `t in [t_min, t_max]`.
    ///
    /// Returns `Some((t_enter, t_exit))` if the ray intersects this convex part,
    /// or `None` if the ray misses it completely.
    #[must_use]
    pub fn ray_intersects(
        &self,
        origin: [f64; 3],
        dir: [f64; 3],
        t_min: f64,
        t_max: f64,
    ) -> Option<(f64, f64)> {
        let q0 = self.local_point(origin);
        let qd = scale(dir, 1.0 / self.size);
        let mut t0 = t_min;
        let mut t1 = t_max;
        for (n_p, d_p) in extract_hull_planes(&self.hull) {
            let num = d_p - dot(n_p, q0);
            let den = dot(n_p, qd);
            if den.abs() <= 1.0e-15 {
                if num < 0.0 {
                    return None;
                }
            } else {
                let t = num / den;
                if den > 0.0 {
                    // Exiting half-space: t <= num / den
                    t1 = t1.min(t);
                } else {
                    // Entering half-space: t >= num / den
                    t0 = t0.max(t);
                }
                if t0 > t1 {
                    return None;
                }
            }
        }
        Some((t0, t1))
    }
}

/// Complete receipt and concave-to-convex decomposition of a closed manifold solid.
#[derive(Clone, Debug, PartialEq)]
pub struct DecomposedSolid {
    /// Emitted convex parts across all solid components.
    pub parts: Vec<DecomposedPart>,
    /// Exact cancellation-free unit-density geometric moments of the full input
    /// solid (outer shells minus paired cavities).
    pub moments: MeshMoments,
    /// Worst measured surface-normal ray-exit depth (metres) over all 7-point
    /// triangle samples across all emitted leaf parts.
    pub achieved_max_ray_exit_error_m: f64,
    /// Maximum concavity tolerance (metres) used across solid components.
    pub tolerance_m: f64,
    /// Number of connected closed manifold surface shells found in the input.
    pub shell_count: usize,
    /// Number of solid components (positive outer shells with paired cavities).
    pub solid_component_count: usize,
    /// Number of internal cavity shells paired with enclosing outer shells.
    pub cavity_count: usize,
    /// Number of standalone inverted shells flipped under [`OrientationPolicy::FlipInverted`].
    pub flipped_shell_count: usize,
    /// Number of coplanar or zero-thickness sub-regions below `0.05 * tol`
    /// cleanly discarded during splitting.
    pub discarded_sliver_count: usize,
    /// Total deterministic work units consumed.
    pub work_units_used: u64,
    /// Evidence authority: always [`NumericalKind::Estimate`] (7-point per-triangle
    /// surface-sampled concavity bound, not a certified Hausdorff enclosure).
    pub authority: NumericalKind,
}

impl DecomposedSolid {
    /// Whether a probe sphere `(center, radius)` clears EVERY decomposed convex part.
    #[must_use]
    pub fn probe_sphere_clears_all(&self, center: [f64; 3], radius: f64) -> bool {
        self.parts.iter().all(|p| p.sphere_clears(center, radius))
    }

    /// Whether a probe ray `origin + t * dir` (`t in [t_min, t_max]`) misses
    /// EVERY decomposed convex part.
    #[must_use]
    pub fn probe_ray_clears_all(
        &self,
        origin: [f64; 3],
        dir: [f64; 3],
        t_min: f64,
        t_max: f64,
    ) -> bool {
        self.parts
            .iter()
            .all(|p| p.ray_intersects(origin, dir, t_min, t_max).is_none())
    }
}

// ---------------------------------------------------------------------------
// Deterministic Van Oosterom-Strackee solid angle / normalized winding number
// ---------------------------------------------------------------------------

/// Robust Euclidean norm immune to intermediate overflow/underflow at extreme scales.
#[inline]
fn safe_norm(v: [f64; 3]) -> f64 {
    let peak = v[0].abs().max(v[1].abs()).max(v[2].abs());
    if peak == 0.0 || !peak.is_finite() {
        return peak;
    }
    let sx = v[0] / peak;
    let sy = v[1] / peak;
    let sz = v[2] / peak;
    peak * (sx * sx + sy * sy + sz * sz).sqrt()
}

/// Exact Van Oosterom–Strackee normalized solid angle `W = Omega / (4 * pi)` of
/// triangle `(a, b, c)` viewed from `p`, using [`fs_math::det::atan2`] for
/// cross-ISA bit-determinism and unit-vector normalization for scale invariance.
///
/// Closed-shell interior satisfies `|W| > 0.5` (equivalently `|Omega| > 2 * pi`),
/// matching [`fs_rep_mesh::triangle_winding`] scale conventions.
#[must_use]
pub fn triangle_winding_det(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let va = sub(a, p);
    let vb = sub(b, p);
    let vc = sub(c, p);
    let la = safe_norm(va);
    let lb = safe_norm(vb);
    let lc = safe_norm(vc);
    if la == 0.0 || lb == 0.0 || lc == 0.0 {
        return 0.0;
    }
    let ua = scale(va, 1.0 / la);
    let ub = scale(vb, 1.0 / lb);
    let uc = scale(vc, 1.0 / lc);
    let det = dot(ua, cross(ub, uc));
    let denom = 1.0 + dot(ua, ub) + dot(ub, uc) + dot(uc, ua);
    let omega = 2.0 * fs_math::det::atan2(det, denom);
    omega / (4.0 * core::f64::consts::PI)
}

/// Exact generalized winding number of an oriented triangle shell at query
/// point `p`, summed in [`Dd`] precision using [`triangle_winding_det`].
///
/// For a closed outward-oriented shell, interior points evaluate to `W ≈ +1.0`
/// (`|W| > 0.5`) and exterior points evaluate to `W ≈ 0.0`.
#[must_use]
pub fn shell_winding_det(triangles: &[[[f64; 3]; 3]], p: [f64; 3]) -> f64 {
    let mut acc = Dd::ZERO;
    for &[a, b, c] in triangles {
        acc = acc + Dd::from_f64(triangle_winding_det(p, a, b, c));
    }
    acc.to_f64()
}

// ---------------------------------------------------------------------------
// Internal canonical primitives, budgeting, Union-Find, BVH, clipping
// ---------------------------------------------------------------------------

type CoordKey = [u64; 3];

#[inline]
fn coord_bits(x: f64) -> u64 {
    if x == 0.0 {
        0.0_f64.to_bits()
    } else {
        x.to_bits()
    }
}

#[inline]
fn point_key(p: [f64; 3]) -> CoordKey {
    [coord_bits(p[0]), coord_bits(p[1]), coord_bits(p[2])]
}

#[inline]
fn cmp_point_lex(a: [f64; 3], b: [f64; 3]) -> Ordering {
    a[0].total_cmp(&b[0])
        .then_with(|| a[1].total_cmp(&b[1]))
        .then_with(|| a[2].total_cmp(&b[2]))
}

#[derive(Clone, Copy)]
struct Box3 {
    lo: [f64; 3],
    hi: [f64; 3],
}

impl Box3 {
    const EMPTY: Self = Self {
        lo: [f64::INFINITY; 3],
        hi: [f64::NEG_INFINITY; 3],
    };

    #[inline]
    fn expand_point(&mut self, p: [f64; 3]) {
        for k in 0..3 {
            self.lo[k] = self.lo[k].min(p[k]);
            self.hi[k] = self.hi[k].max(p[k]);
        }
    }

    #[inline]
    fn expand_box(&mut self, other: Self) {
        for k in 0..3 {
            self.lo[k] = self.lo[k].min(other.lo[k]);
            self.hi[k] = self.hi[k].max(other.hi[k]);
        }
    }

    #[inline]
    fn extents(&self) -> [f64; 3] {
        [
            self.hi[0] - self.lo[0],
            self.hi[1] - self.lo[1],
            self.hi[2] - self.lo[2],
        ]
    }

    #[inline]
    fn max_extent(&self) -> f64 {
        let e = self.extents();
        e[0].max(e[1]).max(e[2])
    }

    #[inline]
    fn midpoint(&self) -> [f64; 3] {
        let e = self.extents();
        [
            self.lo[0] + 0.5 * e[0],
            self.lo[1] + 0.5 * e[1],
            self.lo[2] + 0.5 * e[2],
        ]
    }

    #[inline]
    fn contains_point(&self, p: [f64; 3], slack: f64) -> bool {
        p[0] >= self.lo[0] - slack
            && p[0] <= self.hi[0] + slack
            && p[1] >= self.lo[1] - slack
            && p[1] <= self.hi[1] + slack
            && p[2] >= self.lo[2] - slack
            && p[2] <= self.hi[2] + slack
    }

    #[inline]
    fn contains_box(&self, inner: Self, slack: f64) -> bool {
        inner.lo[0] >= self.lo[0] - slack
            && inner.hi[0] <= self.hi[0] + slack
            && inner.lo[1] >= self.lo[1] - slack
            && inner.hi[1] <= self.hi[1] + slack
            && inner.lo[2] >= self.lo[2] - slack
            && inner.hi[2] <= self.hi[2] + slack
    }

    #[inline]
    fn overlaps(&self, other: Self, slack: f64) -> bool {
        self.lo[0] <= other.hi[0] + slack
            && self.hi[0] >= other.lo[0] - slack
            && self.lo[1] <= other.hi[1] + slack
            && self.hi[1] >= other.lo[1] - slack
            && self.lo[2] <= other.hi[2] + slack
            && self.hi[2] >= other.lo[2] - slack
    }
}

struct BudgetTracker<'cx, 'a> {
    budget: DecompBudget,
    cx: &'cx Cx<'a>,
    work_units: u64,
    peak_bytes: usize,
}

impl<'cx, 'a> BudgetTracker<'cx, 'a> {
    fn new(budget: DecompBudget, cx: &'cx Cx<'a>) -> Self {
        Self {
            budget,
            cx,
            work_units: 0,
            peak_bytes: 0,
        }
    }

    fn poll(&mut self, delta_work: u64) -> Result<(), DecompError> {
        if self.cx.checkpoint().is_err() {
            return Err(DecompError::Cancelled);
        }
        self.work_units = self.work_units.saturating_add(delta_work);
        if self.work_units > self.budget.max_work_units {
            return Err(DecompError::BudgetExceeded {
                limit: "max_work_units",
                observed: self.work_units,
                ceiling: self.budget.max_work_units,
            });
        }
        Ok(())
    }

    fn check_bytes(&mut self, bytes: usize) -> Result<(), DecompError> {
        self.peak_bytes = self.peak_bytes.max(bytes);
        if bytes > self.budget.max_bytes {
            return Err(DecompError::BudgetExceeded {
                limit: "max_bytes",
                observed: bytes as u64,
                ceiling: self.budget.max_bytes as u64,
            });
        }
        Ok(())
    }
}

struct UnionFind {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            rank: vec![0; n],
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return;
        }
        if self.rank[ra] < self.rank[rb] {
            self.parent[ra] = rb;
        } else if self.rank[ra] > self.rank[rb] {
            self.parent[rb] = ra;
        } else {
            self.parent[rb] = ra;
            self.rank[ra] = self.rank[ra].saturating_add(1);
        }
    }
}

#[derive(Clone, Copy)]
struct FaceTri {
    verts: [[f64; 3]; 3],
    normal: [f64; 3],
}

impl FaceTri {
    fn from_verts(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> Option<Self> {
        let cr = cross(sub(b, a), sub(c, a));
        let len = safe_norm(cr);
        if !len.is_finite() || len == 0.0 {
            return None;
        }
        Some(Self {
            verts: [a, b, c],
            normal: scale(cr, 1.0 / len),
        })
    }
}

#[derive(Clone, Copy)]
struct Crease {
    p0: [f64; 3],
    p1: [f64; 3],
    axis: [f64; 3],
    offset: f64,
}

struct ShellData {
    id: usize,
    tri_indices: Vec<usize>,
    tris: Vec<[[f64; 3]; 3]>,
    signed_volume: f64,
    aabb: Box3,
    flipped: bool,
}

/// Extract outward unit half-space planes `(n_p, d_p)` from a normalized
/// [`ConvexHull`], guaranteeing `d_p = max_i dot(n_p, v_i)` over all hull
/// vertices so every vertex satisfies `dot(n_p, v) <= d_p` without under-estimation.
fn extract_hull_planes(hull: &ConvexHull) -> Vec<([f64; 3], f64)> {
    let verts = hull.vertices();
    let polys = hull.polygons();
    let mut planes = Vec::with_capacity(polys.len());
    for poly in polys {
        let mut d_p = poly.offset;
        for &v in verts {
            let dp = dot(poly.normal, v);
            if dp > d_p {
                d_p = dp;
            }
        }
        planes.push((poly.normal, d_p));
    }
    planes
}

/// Compute scale-invariant world [`MeshMoments`] from a normalized convex hull
/// `(hull, mid, size)`, avoiding large-offset subtraction cancellation at `1e8 m`.
fn moments_from_normalized_hull(
    hull: &ConvexHull,
    mid: [f64; 3],
    size: f64,
) -> Result<MeshMoments, DecompError> {
    let nm = MeshMoments::from_hull(hull)?;
    let s2 = size * size;
    let s3 = s2 * size;
    let s5 = s3 * s2;
    let mut covariance = [[0.0_f64; 3]; 3];
    let mut unit_mass_inertia = [[0.0_f64; 3]; 3];
    let mut unit_density_inertia = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            covariance[i][j] = nm.covariance[i][j] * s2;
            unit_mass_inertia[i][j] = nm.unit_mass_inertia[i][j] * s2;
            unit_density_inertia[i][j] = nm.unit_density_inertia[i][j] * s5;
        }
    }
    let moments = MeshMoments {
        volume: nm.volume * s3,
        surface_area: nm.surface_area * s2,
        com: [
            mid[0] + size * nm.com[0],
            mid[1] + size * nm.com[1],
            mid[2] + size * nm.com[2],
        ],
        covariance,
        unit_mass_inertia,
        unit_density_inertia,
    };
    if !(moments.volume.is_finite()
        && moments.volume > 0.0
        && moments.surface_area.is_finite()
        && moments.com.iter().all(|v| v.is_finite()))
    {
        return Err(DecompError::Moments(MeshMomentsError::NonFiniteResult {
            reason: "scaled convex part moments became non-finite",
        }));
    }
    Ok(moments)
}

// ---------------------------------------------------------------------------
// Budgeted deterministic self-intersection detection (AABB BVH)
// ---------------------------------------------------------------------------

struct BvhNode {
    aabb: Box3,
    left: usize,
    right: usize,
    start: usize,
    count: usize,
}

fn build_tri_bvh(
    tri_aabbs: &[Box3],
    tri_centers: &[[f64; 3]],
    order: &mut [usize],
    nodes: &mut Vec<BvhNode>,
    start: usize,
    count: usize,
) -> usize {
    let mut aabb = Box3::EMPTY;
    let mut cbox = Box3::EMPTY;
    for &idx in &order[start..start + count] {
        aabb.expand_box(tri_aabbs[idx]);
        cbox.expand_point(tri_centers[idx]);
    }
    let node_id = nodes.len();
    nodes.push(BvhNode {
        aabb,
        left: usize::MAX,
        right: usize::MAX,
        start,
        count,
    });
    if count <= 4 {
        return node_id;
    }
    let ext = cbox.extents();
    let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
        0
    } else if ext[1] >= ext[2] {
        1
    } else {
        2
    };
    if ext[axis] <= 0.0 {
        return node_id;
    }
    let slice = &mut order[start..start + count];
    slice.sort_by(|&a, &b| {
        tri_centers[a][axis]
            .total_cmp(&tri_centers[b][axis])
            .then_with(|| a.cmp(&b))
    });
    let mid = count / 2;
    let left = build_tri_bvh(tri_aabbs, tri_centers, order, nodes, start, mid);
    let right = build_tri_bvh(
        tri_aabbs,
        tri_centers,
        order,
        nodes,
        start + mid,
        count - mid,
    );
    nodes[node_id].left = left;
    nodes[node_id].right = right;
    nodes[node_id].count = 0;
    node_id
}

/// True when segment `(p, q)` strictly straddles the plane of `(a, b, c)` and
/// intersects the triangle `(a, b, c)` (including boundary edges for 0-shared
/// disjoint triangles).
fn segment_pierces_triangle(
    p: [f64; 3],
    q: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
    strict_interior: bool,
) -> bool {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let cr = cross(ab, ac);
    let cr_len = safe_norm(cr);
    if cr_len == 0.0 || !cr_len.is_finite() {
        return false;
    }
    let n = scale(cr, 1.0 / cr_len);
    let edge_scale = safe_norm(ab)
        .max(safe_norm(ac))
        .max(safe_norm(sub(q, p)));
    let plane_eps = 1.0e-9 * edge_scale;

    let dp = dot(n, sub(p, a));
    let dq = dot(n, sub(q, a));
    let straddles = (dp > plane_eps && dq < -plane_eps) || (dp < -plane_eps && dq > plane_eps);
    if !straddles {
        return false;
    }
    let t = dp / (dp - dq);
    let x = add(p, scale(sub(q, p), t));

    let e0 = dot(n, cross(sub(b, a), sub(x, a)));
    let e1 = dot(n, cross(sub(c, b), sub(x, b)));
    let e2 = dot(n, cross(sub(a, c), sub(x, c)));
    let margin = 1.0e-9 * cr_len;
    if strict_interior {
        e0 > margin && e1 > margin && e2 > margin
    } else {
        e0 >= -margin && e1 >= -margin && e2 >= -margin
    }
}

fn triangles_self_intersect(
    ids_a: [usize; 3],
    va: [[f64; 3]; 3],
    ids_b: [usize; 3],
    vb: [[f64; 3]; 3],
) -> bool {
    let mut shared = [0usize; 3];
    let mut n_shared = 0usize;
    for &u in &ids_a {
        if ids_b.contains(&u) {
            shared[n_shared] = u;
            n_shared += 1;
        }
    }
    match n_shared {
        3 => true,
        2 => {
            // Two triangles sharing an edge intersect only if folded flat onto
            // each other (0-degree interior dihedral angle).
            let na = cross(sub(va[1], va[0]), sub(va[2], va[0]));
            let nb = cross(sub(vb[1], vb[0]), sub(vb[2], vb[0]));
            let la = safe_norm(na);
            let lb = safe_norm(nb);
            if la == 0.0 || lb == 0.0 {
                return false;
            }
            let cos_ang = dot(scale(na, 1.0 / la), scale(nb, 1.0 / lb));
            if cos_ang > -0.999_999 {
                return false;
            }
            let opp_a = (0..3)
                .find(|&k| ids_a[k] != shared[0] && ids_a[k] != shared[1])
                .map_or(va[0], |k| va[k]);
            let opp_b = (0..3)
                .find(|&k| ids_b[k] != shared[0] && ids_b[k] != shared[1])
                .map_or(vb[0], |k| vb[k]);
            let e0 = (0..3)
                .find(|&k| ids_a[k] == shared[0])
                .map_or(va[0], |k| va[k]);
            let e1 = (0..3)
                .find(|&k| ids_a[k] == shared[1])
                .map_or(va[1], |k| va[k]);
            let edge = sub(e1, e0);
            let elen = safe_norm(edge);
            if elen == 0.0 {
                return false;
            }
            let eu = scale(edge, 1.0 / elen);
            let da = sub(opp_a, e0);
            let db = sub(opp_b, e0);
            let pa = sub(da, scale(eu, dot(da, eu)));
            let pb = sub(db, scale(eu, dot(db, eu)));
            dot(pa, pb) > 1.0e-12 * safe_norm(pa) * safe_norm(pb)
        }
        1 => {
            // One shared vertex: check if either opposite edge strictly pierces
            // the interior of the other triangle.
            let s = shared[0];
            let mut oa = [[0.0; 3]; 2];
            let mut idx = 0;
            for k in 0..3 {
                if ids_a[k] != s {
                    oa[idx] = va[k];
                    idx += 1;
                }
            }
            let mut ob = [[0.0; 3]; 2];
            idx = 0;
            for k in 0..3 {
                if ids_b[k] != s {
                    ob[idx] = vb[k];
                    idx += 1;
                }
            }
            segment_pierces_triangle(oa[0], oa[1], vb[0], vb[1], vb[2], true)
                || segment_pierces_triangle(ob[0], ob[1], va[0], va[1], va[2], true)
        }
        _ => {
            // Disjoint vertex sets: test all 6 edges against the opposite triangle.
            let edges_a = [(va[0], va[1]), (va[1], va[2]), (va[2], va[0])];
            for (p, q) in edges_a {
                if segment_pierces_triangle(p, q, vb[0], vb[1], vb[2], false) {
                    return true;
                }
            }
            let edges_b = [(vb[0], vb[1]), (vb[1], vb[2]), (vb[2], vb[0])];
            for (p, q) in edges_b {
                if segment_pierces_triangle(p, q, va[0], va[1], va[2], false) {
                    return true;
                }
            }
            false
        }
    }
}

fn check_mesh_self_intersections(
    canon_tris: &[[usize; 3]],
    unique_pos: &[[f64; 3]],
    tracker: &mut BudgetTracker<'_, '_>,
) -> Result<(), DecompError> {
    let n = canon_tris.len();
    if n < 2 {
        return Ok(());
    }
    let mut tri_aabbs = Vec::with_capacity(n);
    let mut tri_centers = Vec::with_capacity(n);
    let mut global_box = Box3::EMPTY;
    for &[u, v, w] in canon_tris {
        let pa = unique_pos[u];
        let pb = unique_pos[v];
        let pc = unique_pos[w];
        let mut b = Box3::EMPTY;
        b.expand_point(pa);
        b.expand_point(pb);
        b.expand_point(pc);
        global_box.expand_box(b);
        tri_aabbs.push(b);
        tri_centers.push([
            (pa[0] + pb[0] + pc[0]) / 3.0,
            (pa[1] + pb[1] + pc[1]) / 3.0,
            (pa[2] + pb[2] + pc[2]) / 3.0,
        ]);
    }
    let slack = 1.0e-12 * global_box.max_extent();
    let mut order: Vec<usize> = (0..n).collect();
    let mut nodes = Vec::with_capacity(2 * n);
    let root = build_tri_bvh(&tri_aabbs, &tri_centers, &mut order, &mut nodes, 0, n);
    tracker.poll(n as u64)?;

    let mut stack = Vec::with_capacity(64);
    let mut pair_checks = 0usize;
    for ti in 0..n {
        if ti.is_multiple_of(POLL_STRIDE) {
            tracker.poll(POLL_STRIDE as u64)?;
        }
        let b_i = tri_aabbs[ti];
        let ids_i = canon_tris[ti];
        let vi = [
            unique_pos[ids_i[0]],
            unique_pos[ids_i[1]],
            unique_pos[ids_i[2]],
        ];
        stack.clear();
        stack.push(root);
        while let Some(nid) = stack.pop() {
            let node = &nodes[nid];
            if !node.aabb.overlaps(b_i, slack) {
                continue;
            }
            if node.count > 0 {
                for &tj in &order[node.start..node.start + node.count] {
                    if tj <= ti {
                        continue;
                    }
                    if !tri_aabbs[tj].overlaps(b_i, slack) {
                        continue;
                    }
                    pair_checks += 1;
                    if pair_checks.is_multiple_of(POLL_STRIDE) {
                        tracker.poll(POLL_STRIDE as u64)?;
                    }
                    let ids_j = canon_tris[tj];
                    let vj = [
                        unique_pos[ids_j[0]],
                        unique_pos[ids_j[1]],
                        unique_pos[ids_j[2]],
                    ];
                    if triangles_self_intersect(ids_i, vi, ids_j, vj) {
                        return Err(DecompError::NonSolidSurface(
                            DecompositionSurfaceFallback::SelfIntersecting {
                                reason: "non-adjacent triangles intersect",
                            },
                        ));
                    }
                }
            } else {
                stack.push(node.right);
                stack.push(node.left);
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Surface-normal ray-exit concavity evaluation (7 samples per triangle)
// ---------------------------------------------------------------------------

/// Evaluate the worst-case surface-normal ray-exit depth in normalized hull
/// coordinates (`q = (p - mid) / size`) over all 7 sample points of every face.
fn evaluate_ray_exit_depth_norm(
    tris: &[FaceTri],
    planes: &[([f64; 3], f64)],
    mid: [f64; 3],
    size: f64,
    tracker: &mut BudgetTracker<'_, '_>,
) -> Result<f64, DecompError> {
    let inv_size = 1.0 / size;
    let mut max_depth = 0.0_f64;
    for (ti, tri) in tris.iter().enumerate() {
        if ti.is_multiple_of(POLL_STRIDE) {
            tracker.poll((POLL_STRIDE * 7) as u64)?;
        }
        let [a, b, c] = tri.verts;
        let n_f = tri.normal;
        let samples = [
            a,
            b,
            c,
            [
                (a[0] + b[0] + c[0]) / 3.0,
                (a[1] + b[1] + c[1]) / 3.0,
                (a[2] + b[2] + c[2]) / 3.0,
            ],
            [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])],
            [0.5 * (b[0] + c[0]), 0.5 * (b[1] + c[1]), 0.5 * (b[2] + c[2])],
            [0.5 * (c[0] + a[0]), 0.5 * (c[1] + a[1]), 0.5 * (c[2] + a[2])],
        ];
        for p in samples {
            let q = [
                (p[0] - mid[0]) * inv_size,
                (p[1] - mid[1]) * inv_size,
                (p[2] - mid[2]) * inv_size,
            ];
            let mut best = f64::INFINITY;
            for &(n_p, d_p) in planes {
                let denom = dot(n_p, n_f);
                if denom > 0.01 {
                    let depth = (d_p - dot(n_p, q)) / denom;
                    if depth < best {
                        best = depth;
                    }
                }
            }
            if !best.is_finite() {
                // Fallback for ultra-acute needle geometry where every hull plane
                // meets `n_f` below 0.01 cosine (~89.4 deg).
                for &(n_p, d_p) in planes {
                    let denom = dot(n_p, n_f);
                    if denom > 1.0e-9 {
                        let depth = (d_p - dot(n_p, q)) / denom;
                        if depth < best {
                            best = depth;
                        }
                    }
                }
            }
            if best.is_finite() && best > max_depth {
                max_depth = best;
            }
        }
    }
    Ok(max_depth.max(0.0))
}

/// Minimum thickness of a normalized convex hull along its outward face normals,
/// returned in world metres (`size * min_p (d_p - min_v dot(n_p, v))`).
fn hull_min_thickness_m(hull: &ConvexHull, planes: &[([f64; 3], f64)], size: f64) -> f64 {
    let verts = hull.vertices();
    let mut min_w = f64::INFINITY;
    for &(n_p, d_p) in planes {
        let mut lo = f64::INFINITY;
        for &v in verts {
            let proj = dot(n_p, v);
            if proj < lo {
                lo = proj;
            }
        }
        let w = (d_p - lo).max(0.0);
        if w < min_w {
            min_w = w;
        }
    }
    if min_w.is_finite() {
        min_w * size
    } else {
        0.0
    }
}

// ---------------------------------------------------------------------------
// Split plane selection: reentrant creases + 5-iter principal-axis fallback
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_lines)]
fn select_split_plane(
    tris: &[FaceTri],
    creases: &[Crease],
    node_box: Box3,
    tracker: &mut BudgetTracker<'_, '_>,
) -> Result<([f64; 3], f64), DecompError> {
    let mid = node_box.midpoint();
    let span = node_box.max_extent();
    let min_balance = 0.1 * span;

    // 1. Score sharp reentrant creases inside the current box (`dist < 0.9 * span`)
    //    by `edge_len^2 * (1 - dist / span)` subject to balanced split
    //    `min(-below, above) >= 0.1 * span`.
    let mut best_score = 0.0_f64;
    let mut best_plane: Option<([f64; 3], f64)> = None;

    for (ci, crease) in creases.iter().enumerate() {
        if ci.is_multiple_of(POLL_STRIDE) {
            tracker.poll(POLL_STRIDE as u64)?;
        }
        let edge_len = safe_norm(sub(crease.p1, crease.p0));
        if edge_len <= 1.0e-12 * span {
            continue;
        }
        let dist = (dot(crease.axis, mid) - crease.offset).abs();
        if dist >= 0.9 * span {
            continue;
        }
        let mut below = f64::INFINITY;
        let mut above = f64::NEG_INFINITY;
        for tri in tris {
            for &v in &tri.verts {
                let sd = dot(crease.axis, v) - crease.offset;
                if sd < below {
                    below = sd;
                }
                if sd > above {
                    above = sd;
                }
            }
        }
        if (-below).min(above) < min_balance {
            continue;
        }
        let score = (edge_len * edge_len) * (1.0 - dist / span);
        if score > best_score {
            best_score = score;
            best_plane = Some((crease.axis, crease.offset));
        }
    }

    if let Some(plane) = best_plane {
        return Ok(plane);
    }

    // 2. Smooth concave fallback: 5-iteration deterministic power iteration on
    //    scale-normalized centered points, bisected at `(low + high) / 2` and
    //    snapped to the nearest vertex within `0.15 * (high - low)`.
    tracker.poll(tris.len() as u64)?;
    let inv_span = 1.0 / span;
    let mut count = 0.0_f64;
    let mut mean = [0.0_f64; 3];
    for tri in tris {
        for &v in &tri.verts {
            let q = [
                (v[0] - mid[0]) * inv_span,
                (v[1] - mid[1]) * inv_span,
                (v[2] - mid[2]) * inv_span,
            ];
            mean[0] += q[0];
            mean[1] += q[1];
            mean[2] += q[2];
            count += 1.0;
        }
    }
    if count > 0.0 {
        mean = scale(mean, 1.0 / count);
    }

    let mut scatter = [[0.0_f64; 3]; 3];
    for tri in tris {
        for &v in &tri.verts {
            let c = [
                (v[0] - mid[0]) * inv_span - mean[0],
                (v[1] - mid[1]) * inv_span - mean[1],
                (v[2] - mid[2]) * inv_span - mean[2],
            ];
            for i in 0..3 {
                for j in i..3 {
                    scatter[i][j] += c[i] * c[j];
                }
            }
        }
    }
    scatter[1][0] = scatter[0][1];
    scatter[2][0] = scatter[0][2];
    scatter[2][1] = scatter[1][2];

    // Seed from largest diagonal variance with small deterministic off-axis
    // perturbation so diagonal/symmetric scatter matrices never stall on a
    // non-dominant eigenvector.
    let mut u = if scatter[0][0] >= scatter[1][1] && scatter[0][0] >= scatter[2][2] {
        [1.0, 0.25, 0.17]
    } else if scatter[1][1] >= scatter[2][2] {
        [0.25, 1.0, 0.17]
    } else {
        [0.25, 0.17, 1.0]
    };
    let u_len = safe_norm(u);
    u = scale(u, 1.0 / u_len);

    for _ in 0..5 {
        let next = [
            scatter[0][0] * u[0] + scatter[0][1] * u[1] + scatter[0][2] * u[2],
            scatter[1][0] * u[0] + scatter[1][1] * u[1] + scatter[1][2] * u[2],
            scatter[2][0] * u[0] + scatter[2][1] * u[1] + scatter[2][2] * u[2],
        ];
        let nlen = safe_norm(next);
        if nlen > 1.0e-15 && nlen.is_finite() {
            u = scale(next, 1.0 / nlen);
        } else {
            break;
        }
    }

    // Canonicalize sign of axis for deterministic tie-breaking.
    if u[0] < -1.0e-12
        || (u[0].abs() <= 1.0e-12 && u[1] < -1.0e-12)
        || (u[0].abs() <= 1.0e-12 && u[1].abs() <= 1.0e-12 && u[2] < 0.0)
    {
        u = [-u[0], -u[1], -u[2]];
    }

    let mut low = f64::INFINITY;
    let mut high = f64::NEG_INFINITY;
    for tri in tris {
        for &v in &tri.verts {
            let proj = dot(u, v);
            if proj < low {
                low = proj;
            }
            if proj > high {
                high = proj;
            }
        }
    }
    let mid_proj = 0.5 * (low + high);
    let snap_radius = 0.15 * (high - low);
    let mut best_offset = mid_proj;
    let mut best_snap_dist = snap_radius;
    let mut snapped = false;
    for tri in tris {
        for &v in &tri.verts {
            let proj = dot(u, v);
            let d = (proj - mid_proj).abs();
            if d <= snap_radius
                && (!snapped
                    || d < best_snap_dist
                    || (d.total_cmp(&best_snap_dist) == Ordering::Equal && proj < best_offset))
            {
                best_snap_dist = d;
                best_offset = proj;
                snapped = true;
            }
        }
    }
    Ok((u, best_offset))
}

// ---------------------------------------------------------------------------
// Canonical Sutherland-Hodgman triangle and crease clipping
// ---------------------------------------------------------------------------

/// Compute the plane-edge intersection point canonically (invariant to endpoint
/// swap) so both sides of a split and adjacent triangles share bit-identical
/// cut coordinates.
#[inline]
fn clip_edge_canonical(u: [f64; 3], du: f64, v: [f64; 3], dv: f64) -> [f64; 3] {
    let (p0, d0, p1, d1) = if cmp_point_lex(u, v) != Ordering::Greater {
        (u, du, v, dv)
    } else {
        (v, dv, u, du)
    };
    let denom = d0 - d1;
    let t = if denom != 0.0 {
        (d0 / denom).clamp(0.0, 1.0)
    } else {
        0.5
    };
    [
        p0[0] + t * (p1[0] - p0[0]),
        p0[1] + t * (p1[1] - p0[1]),
        p0[2] + t * (p1[2] - p0[2]),
    ]
}

/// Sutherland–Hodgman clip of triangle `tri` against half-space `keep_above`:
/// `keep_above = true` keeps `dot(axis, p) >= offset`,
/// `keep_above = false` keeps `dot(axis, p) <= offset`.
fn clip_triangle_halfspace(
    verts: [[f64; 3]; 3],
    dists: [f64; 3],
    orig_normal: [f64; 3],
    keep_above: bool,
    area_eps: f64,
    out: &mut Vec<FaceTri>,
) {
    let mut poly = [[0.0_f64; 3]; 4];
    let mut plen = 0usize;
    let sign = if keep_above { 1.0 } else { -1.0 };

    for i in 0..3 {
        let j = (i + 1) % 3;
        let a = verts[i];
        let b = verts[j];
        let da = dists[i] * sign;
        let db = dists[j] * sign;
        let a_in = da >= 0.0;
        let b_in = db >= 0.0;

        if a_in {
            if plen < 4 {
                poly[plen] = a;
                plen += 1;
            }
            if !b_in {
                let hit = clip_edge_canonical(a, dists[i], b, dists[j]);
                if plen < 4 {
                    poly[plen] = hit;
                    plen += 1;
                }
            }
        } else if b_in {
            let hit = clip_edge_canonical(a, dists[i], b, dists[j]);
            if plen < 4 {
                poly[plen] = hit;
                plen += 1;
            }
        }
    }

    let push_if_valid = |p0: [f64; 3], p1: [f64; 3], p2: [f64; 3], dst: &mut Vec<FaceTri>| {
        let cr = cross(sub(p1, p0), sub(p2, p0));
        let len = safe_norm(cr);
        if len > area_eps && len.is_finite() {
            let n = scale(cr, 1.0 / len);
            // Preserve the parent triangle's exact outward normal direction.
            if dot(n, orig_normal) >= 0.0 {
                dst.push(FaceTri {
                    verts: [p0, p1, p2],
                    normal: orig_normal,
                });
            } else {
                dst.push(FaceTri {
                    verts: [p0, p2, p1],
                    normal: orig_normal,
                });
            }
        }
    };

    if plen == 3 {
        push_if_valid(poly[0], poly[1], poly[2], out);
    } else if plen == 4 {
        push_if_valid(poly[0], poly[1], poly[2], out);
        push_if_valid(poly[0], poly[2], poly[3], out);
    }
}

fn split_triangles_and_creases(
    tris: &[FaceTri],
    creases: &[Crease],
    axis: [f64; 3],
    offset: f64,
    span: f64,
) -> (Vec<FaceTri>, Vec<FaceTri>, Vec<Crease>, Vec<Crease>) {
    let plane_eps = 1.0e-12 * span;
    let area_eps = 1.0e-15 * span * span;
    let mut below_tris = Vec::with_capacity(tris.len());
    let mut above_tris = Vec::with_capacity(tris.len());

    for &tri in tris {
        let [a, b, c] = tri.verts;
        let da = dot(axis, a) - offset;
        let db = dot(axis, b) - offset;
        let dc = dot(axis, c) - offset;

        let all_coplanar = da.abs() <= plane_eps && db.abs() <= plane_eps && dc.abs() <= plane_eps;
        if all_coplanar {
            // A boundary face lying on the cut plane belongs strictly to the
            // half-space whose outward normal matches `tri.normal`:
            // - outward normal pointing toward `below` (`dot(n, axis) < 0`) => `above` solid
            // - outward normal pointing toward `above` (`dot(n, axis) >= 0`) => `below` solid
            if dot(tri.normal, axis) < 0.0 {
                above_tris.push(tri);
            } else {
                below_tris.push(tri);
            }
        } else if da >= -plane_eps && db >= -plane_eps && dc >= -plane_eps {
            above_tris.push(tri);
        } else if da <= plane_eps && db <= plane_eps && dc <= plane_eps {
            below_tris.push(tri);
        } else {
            let dists = [da, db, dc];
            clip_triangle_halfspace(tri.verts, dists, tri.normal, false, area_eps, &mut below_tris);
            clip_triangle_halfspace(tri.verts, dists, tri.normal, true, area_eps, &mut above_tris);
        }
    }

    let mut below_creases = Vec::with_capacity(creases.len());
    let mut above_creases = Vec::with_capacity(creases.len());
    for &cr in creases {
        let d0 = dot(axis, cr.p0) - offset;
        let d1 = dot(axis, cr.p1) - offset;
        if d0.abs() <= plane_eps && d1.abs() <= plane_eps {
            // Crease lies right on the split plane; already resolved by this cut.
            continue;
        }
        if d0 >= -plane_eps && d1 >= -plane_eps {
            above_creases.push(cr);
        } else if d0 <= plane_eps && d1 <= plane_eps {
            below_creases.push(cr);
        } else {
            let pm = clip_edge_canonical(cr.p0, d0, cr.p1, d1);
            if d0 < 0.0 {
                if safe_norm(sub(pm, cr.p0)) > plane_eps {
                    below_creases.push(Crease { p1: pm, ..cr });
                }
                if safe_norm(sub(cr.p1, pm)) > plane_eps {
                    above_creases.push(Crease { p0: pm, ..cr });
                }
            } else {
                if safe_norm(sub(cr.p1, pm)) > plane_eps {
                    below_creases.push(Crease { p0: pm, ..cr });
                }
                if safe_norm(sub(pm, cr.p0)) > plane_eps {
                    above_creases.push(Crease { p1: pm, ..cr });
                }
            }
        }
    }

    (below_tris, above_tris, below_creases, above_creases)
}

// ---------------------------------------------------------------------------
// Recursive binary concave decomposition driver
// ---------------------------------------------------------------------------

struct DecompRunState<'s, 'cx, 'a> {
    component_id: usize,
    tol: f64,
    parts: &'s mut Vec<DecomposedPart>,
    achieved_max_err: &'s mut f64,
    discarded_slivers: &'s mut usize,
    retained_bytes: &'s mut usize,
    tracker: &'s mut BudgetTracker<'cx, 'a>,
}

#[allow(clippy::too_many_lines)]
fn decompose_node(
    tris: Vec<FaceTri>,
    creases: Vec<Crease>,
    depth: usize,
    state: &mut DecompRunState<'_, '_, '_>,
) -> Result<(), DecompError> {
    if tris.is_empty() {
        return Ok(());
    }
    state.tracker.poll(1)?;
    let stack_bytes = *state.retained_bytes
        + tris.len() * core::mem::size_of::<FaceTri>()
        + creases.len() * core::mem::size_of::<Crease>();
    state.tracker.check_bytes(stack_bytes)?;

    let mut node_box = Box3::EMPTY;
    let mut pts = Vec::with_capacity(tris.len() * 3);
    for tri in &tris {
        for &v in &tri.verts {
            node_box.expand_point(v);
            pts.push(v);
        }
    }
    let span = node_box.max_extent();
    let sliver_tol = 0.05 * state.tol;
    if depth > 0 && (!span.is_finite() || span < sliver_tol) {
        *state.discarded_slivers += 1;
        return Ok(());
    }

    let (hull, mid, size) = match ConvexHull::from_points_scale_normalized(&pts) {
        Ok(res) => res,
        Err(HullError::DegeneratePointCloud { .. } | HullError::TooFewPoints { .. })
            if depth > 0 =>
        {
            // Zero-thickness coplanar or collinear sub-region below tolerance.
            *state.discarded_slivers += 1;
            return Ok(());
        }
        Err(err) => return Err(DecompError::Hull(err)),
    };

    let planes = extract_hull_planes(&hull);
    if depth > 0 {
        let min_thick = hull_min_thickness_m(&hull, &planes, size);
        if min_thick < sliver_tol {
            *state.discarded_slivers += 1;
            return Ok(());
        }
    }

    let max_depth_norm =
        evaluate_ray_exit_depth_norm(&tris, &planes, mid, size, state.tracker)?;
    let max_depth_m = max_depth_norm * size;
    let norm_tol = state.tol / size;

    if max_depth_norm <= norm_tol || depth >= state.tracker.budget.max_depth {
        if state.parts.len() >= state.tracker.budget.max_parts {
            return Err(DecompError::BudgetExceeded {
                limit: "max_parts",
                observed: (state.parts.len() + 1) as u64,
                ceiling: state.tracker.budget.max_parts as u64,
            });
        }
        let world_vertices: Vec<[f64; 3]> = hull
            .vertices()
            .iter()
            .map(|&v| [mid[0] + size * v[0], mid[1] + size * v[1], mid[2] + size * v[2]])
            .collect();
        let moments = moments_from_normalized_hull(&hull, mid, size)?;
        let part_bytes = core::mem::size_of::<DecomposedPart>()
            + world_vertices.len() * core::mem::size_of::<[f64; 3]>()
            + hull.vertices().len() * core::mem::size_of::<[f64; 3]>()
            + hull.triangles().len() * core::mem::size_of::<[u32; 3]>()
            + hull.polygons().len() * 64;
        *state.retained_bytes += part_bytes;
        state.tracker.check_bytes(*state.retained_bytes)?;
        if max_depth_m > *state.achieved_max_err {
            *state.achieved_max_err = max_depth_m;
        }
        state.parts.push(DecomposedPart {
            hull,
            mid,
            size,
            world_vertices,
            moments,
            max_ray_exit_error_m: max_depth_m,
            source_component: state.component_id,
        });
        return Ok(());
    }

    // Fail fast if even emitting the current already-full part budget is exceeded.
    if state.parts.len() >= state.tracker.budget.max_parts {
        return Err(DecompError::BudgetExceeded {
            limit: "max_parts",
            observed: (state.parts.len() + 1) as u64,
            ceiling: state.tracker.budget.max_parts as u64,
        });
    }

    let (axis, offset) = select_split_plane(&tris, &creases, node_box, state.tracker)?;
    let (mut below_tris, mut above_tris, mut below_creases, mut above_creases) =
        split_triangles_and_creases(&tris, &creases, axis, offset, span);

    // Guard against degenerate/stalled splits where one side received zero
    // triangles: try unsnapped world-axis box-midpoint splits in descending
    // extent order before giving up.
    if below_tris.is_empty() || above_tris.is_empty() {
        let ext = node_box.extents();
        let mut axes = [
            (ext[0], [1.0, 0.0, 0.0], mid[0]),
            (ext[1], [0.0, 1.0, 0.0], mid[1]),
            (ext[2], [0.0, 0.0, 1.0], mid[2]),
        ];
        axes.sort_by(|a, b| b.0.total_cmp(&a.0));
        for &(ax_ext, fb_axis, fb_off) in &axes {
            if ax_ext <= 1.0e-12 * span {
                continue;
            }
            let (bt, at, bc, ac) =
                split_triangles_and_creases(&tris, &creases, fb_axis, fb_off, span);
            if !bt.is_empty() && !at.is_empty() {
                below_tris = bt;
                above_tris = at;
                below_creases = bc;
                above_creases = ac;
                break;
            }
        }
    }

    if below_tris.is_empty() || above_tris.is_empty() {
        // Cannot subdivide further cleanly; emit this hull as a leaf.
        if state.parts.len() >= state.tracker.budget.max_parts {
            return Err(DecompError::BudgetExceeded {
                limit: "max_parts",
                observed: (state.parts.len() + 1) as u64,
                ceiling: state.tracker.budget.max_parts as u64,
            });
        }
        let world_vertices: Vec<[f64; 3]> = hull
            .vertices()
            .iter()
            .map(|&v| [mid[0] + size * v[0], mid[1] + size * v[1], mid[2] + size * v[2]])
            .collect();
        let moments = moments_from_normalized_hull(&hull, mid, size)?;
        if max_depth_m > *state.achieved_max_err {
            *state.achieved_max_err = max_depth_m;
        }
        state.parts.push(DecomposedPart {
            hull,
            mid,
            size,
            world_vertices,
            moments,
            max_ray_exit_error_m: max_depth_m,
            source_component: state.component_id,
        });
        return Ok(());
    }

    // Free parent buffers before recursing so peak memory stays bounded.
    drop(tris);
    drop(creases);
    drop(pts);
    drop(planes);
    drop(hull);

    decompose_node(below_tris, below_creases, depth + 1, state)?;
    decompose_node(above_tris, above_creases, depth + 1, state)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Public entry points
// ---------------------------------------------------------------------------

/// Decompose a closed manifold triangle [`Soup`] into concavity-preserving
/// convex hulls with cancellation-free [`MeshMoments`].
///
/// # Errors
/// Returns structured [`DecompError`] on invalid configuration, empty/degenerate
/// meshes, non-finite coordinates, open/non-manifold/self-intersecting surfaces
/// ([`DecompError::NonSolidSurface`]), standalone inverted shells under
/// [`OrientationPolicy::RefuseInverted`], budget exhaustion
/// ([`DecompError::BudgetExceeded`]), or [`Cx`] cancellation.
pub fn decompose_concave_mesh(
    soup: &Soup,
    config: &DecompConfig,
    cx: &Cx<'_>,
) -> Result<DecomposedSolid, DecompError> {
    let positions: Vec<[f64; 3]> = soup.positions.iter().map(|p| [p.x, p.y, p.z]).collect();
    decompose_concave_indexed(&positions, &soup.triangles, config, cx)
}

/// Decompose a closed manifold indexed triangle mesh into concavity-preserving
/// convex hulls with cancellation-free [`MeshMoments`].
///
/// # Errors
/// See [`decompose_concave_mesh`].
#[allow(clippy::too_many_lines)]
pub fn decompose_concave_indexed(
    positions: &[[f64; 3]],
    triangles: &[[u32; 3]],
    config: &DecompConfig,
    cx: &Cx<'_>,
) -> Result<DecomposedSolid, DecompError> {
    // 0. Validate configuration & budget.
    if config.budget.max_parts == 0 {
        return Err(DecompError::InvalidConfig {
            reason: "budget.max_parts must be at least 1",
        });
    }
    if config.budget.max_work_units == 0 {
        return Err(DecompError::InvalidConfig {
            reason: "budget.max_work_units must be at least 1",
        });
    }
    if config.budget.max_bytes == 0 {
        return Err(DecompError::InvalidConfig {
            reason: "budget.max_bytes must be at least 1",
        });
    }
    if let Some(tol) = config.concavity_tolerance_m
        && (!tol.is_finite() || tol <= 0.0)
    {
        return Err(DecompError::InvalidConfig {
            reason: "concavity_tolerance_m must be finite and strictly positive",
        });
    }
    if triangles.len() < 4 {
        return Err(DecompError::EmptyOrTooSmall {
            triangles: triangles.len(),
        });
    }

    let mut tracker = BudgetTracker::new(config.budget, cx);
    tracker.poll(1)?;
    let input_bytes = positions.len() * core::mem::size_of::<[f64; 3]>()
        + triangles.len() * core::mem::size_of::<[u32; 3]>();
    tracker.check_bytes(input_bytes)?;

    // 1. Validate vertices and unify coincident vertices by exact coordinates
    //    (handles UV-split seams deterministically).
    let mut coord_to_id: BTreeMap<CoordKey, usize> = BTreeMap::new();
    let mut unique_pos: Vec<[f64; 3]> = Vec::new();
    let mut canon_tris: Vec<[usize; 3]> = Vec::with_capacity(triangles.len());

    for (ti, &[ia, ib, ic]) in triangles.iter().enumerate() {
        if ti.is_multiple_of(POLL_STRIDE) {
            tracker.poll(POLL_STRIDE as u64)?;
        }
        let mut tri_ids = [0usize; 3];
        for (ci, idx) in [ia, ib, ic].into_iter().enumerate() {
            let Some(&p) = positions.get(idx as usize) else {
                return Err(DecompError::InvalidIndex {
                    triangle: ti,
                    corner: ci,
                    index: idx,
                    positions: positions.len(),
                });
            };
            if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
                return Err(DecompError::NonFiniteVertex {
                    triangle: ti,
                    corner: ci,
                });
            }
            let key = point_key(p);
            let vid = if let Some(&existing) = coord_to_id.get(&key) {
                existing
            } else {
                let next = unique_pos.len();
                coord_to_id.insert(key, next);
                unique_pos.push([
                    if p[0] == 0.0 { 0.0 } else { p[0] },
                    if p[1] == 0.0 { 0.0 } else { p[1] },
                    if p[2] == 0.0 { 0.0 } else { p[2] },
                ]);
                next
            };
            tri_ids[ci] = vid;
        }
        if tri_ids[0] == tri_ids[1] || tri_ids[1] == tri_ids[2] || tri_ids[2] == tri_ids[0] {
            return Err(DecompError::NonSolidSurface(
                DecompositionSurfaceFallback::NonManifoldEdge {
                    duplicate_half_edges: 1,
                },
            ));
        }
        canon_tris.push(tri_ids);
    }

    // 2. Pair opposite directed edges via deterministic BTreeMap + Union-Find
    //    to discover closed manifold surface shells.
    let mut half_edges: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    let mut duplicate_half_edges = 0usize;
    for (ti, &[u, v, w]) in canon_tris.iter().enumerate() {
        if ti.is_multiple_of(POLL_STRIDE) {
            tracker.poll(POLL_STRIDE as u64)?;
        }
        for edge in [(u, v), (v, w), (w, u)] {
            if half_edges.insert(edge, ti).is_some() {
                duplicate_half_edges += 1;
            }
        }
    }
    if duplicate_half_edges > 0 {
        return Err(DecompError::NonSolidSurface(
            DecompositionSurfaceFallback::NonManifoldEdge {
                duplicate_half_edges,
            },
        ));
    }

    let mut uf = UnionFind::new(canon_tris.len());
    let mut unpaired_half_edges = 0usize;
    for (edge_idx, (&(u, v), &t_uv)) in half_edges.iter().enumerate() {
        if edge_idx.is_multiple_of(POLL_STRIDE) {
            tracker.poll(POLL_STRIDE as u64)?;
        }
        if let Some(&t_vu) = half_edges.get(&(v, u)) {
            uf.union(t_uv, t_vu);
        } else {
            unpaired_half_edges += 1;
        }
    }
    if unpaired_half_edges > 0 {
        return Err(DecompError::NonSolidSurface(
            DecompositionSurfaceFallback::OpenBoundary {
                unpaired_half_edges,
            },
        ));
    }

    // Check triangle-triangle self-intersections before integrating volumes or
    // decomposing shells.
    check_mesh_self_intersections(&canon_tris, &unique_pos, &mut tracker)?;

    // 3. Assemble connected shells in canonical order (by smallest triangle ID).
    let mut root_to_tris: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for ti in 0..canon_tris.len() {
        let r = uf.find(ti);
        root_to_tris.entry(r).or_default().push(ti);
    }
    let mut raw_shells: Vec<Vec<usize>> = root_to_tris.into_values().collect();
    raw_shells.sort_by_key(|v| v[0]);

    let mut shells: Vec<ShellData> = Vec::with_capacity(raw_shells.len());
    for (sid, tri_indices) in raw_shells.into_iter().enumerate() {
        tracker.poll(tri_indices.len() as u64)?;
        let mut tris = Vec::with_capacity(tri_indices.len());
        let mut aabb = Box3::EMPTY;
        for &ti in &tri_indices {
            let [u, v, w] = canon_tris[ti];
            let pa = unique_pos[u];
            let pb = unique_pos[v];
            let pc = unique_pos[w];
            aabb.expand_point(pa);
            aabb.expand_point(pb);
            aabb.expand_point(pc);
            tris.push([pa, pb, pc]);
        }
        let span = aabb.max_extent();
        let (signed_volume, surface_area) = MeshMoments::signed_volume_and_area(&tris)?;
        if !span.is_finite()
            || span <= 0.0
            || !signed_volume.is_finite()
            || !surface_area.is_finite()
            || signed_volume.abs() <= 1.0e-14 * span * span * span
        {
            return Err(DecompError::NonSolidSurface(
                DecompositionSurfaceFallback::ZeroVolumeShell { shell_index: sid },
            ));
        }
        shells.push(ShellData {
            id: sid,
            tri_indices,
            tris,
            signed_volume,
            aabb,
            flipped: false,
        });
    }

    // 4. Separate positive outer shells vs negative (cavity or standalone inverted)
    //    shells, and pair each negative shell via AABB + deterministic Van
    //    Oosterom-Strackee winding number (`|W| > 0.5`).
    let mut positive_ids: Vec<usize> = Vec::new();
    let mut negative_ids: Vec<usize> = Vec::new();
    for (idx, sh) in shells.iter().enumerate() {
        if sh.signed_volume > 0.0 {
            positive_ids.push(idx);
        } else {
            negative_ids.push(idx);
        }
    }

    // Maps outer shell index -> list of paired cavity shell indices.
    let mut outer_cavities: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &pid in &positive_ids {
        outer_cavities.insert(pid, Vec::new());
    }

    let mut cavity_count = 0usize;
    let mut flipped_shell_count = 0usize;

    for &nid in &negative_ids {
        // Choose sample point from negative shell (first vertex; fallback to
        // triangle centroid if sample falls near boundary winding 0.5).
        let neg_tri0 = shells[nid].tris[0];
        let sample_v = neg_tri0[0];
        let sample_c = [
            (neg_tri0[0][0] + neg_tri0[1][0] + neg_tri0[2][0]) / 3.0,
            (neg_tri0[0][1] + neg_tri0[1][1] + neg_tri0[2][1]) / 3.0,
            (neg_tri0[0][2] + neg_tri0[1][2] + neg_tri0[2][2]) / 3.0,
        ];
        let neg_box = shells[nid].aabb;

        let mut enclosing_outer: Option<(usize, f64)> = None;
        for &pid in &positive_ids {
            let pos_box = shells[pid].aabb;
            let pos_slack = 1.0e-9 * pos_box.max_extent();
            if !pos_box.contains_point(sample_v, pos_slack) {
                continue;
            }
            tracker.poll(shells[pid].tris.len() as u64)?;
            let mut w = shell_winding_det(&shells[pid].tris, sample_v);
            if (0.25..=0.75).contains(&w.abs()) {
                tracker.poll(shells[pid].tris.len() as u64)?;
                w = shell_winding_det(&shells[pid].tris, sample_c);
            }
            if w.abs() > 0.5 {
                let pvol = shells[pid].signed_volume;
                let replace = match enclosing_outer {
                    None => true,
                    Some((_, best_vol)) => pvol < best_vol,
                };
                if replace {
                    enclosing_outer = Some((pid, pvol));
                }
            }
        }

        if let Some((parent_pid, _)) = enclosing_outer {
            let pos_box = shells[parent_pid].aabb;
            let pos_slack = 1.0e-9 * pos_box.max_extent();
            if !pos_box.contains_box(neg_box, pos_slack) {
                return Err(DecompError::NonSolidSurface(
                    DecompositionSurfaceFallback::SelfIntersecting {
                        reason: "cavity shell extends outside enclosing outer shell",
                    },
                ));
            }
            outer_cavities.entry(parent_pid).or_default().push(nid);
            cavity_count += 1;
        } else {
            // Standalone globally inverted shell!
            match config.orientation_policy {
                OrientationPolicy::RefuseInverted => {
                    return Err(DecompError::InvertedShell {
                        shell_index: shells[nid].id,
                        signed_volume: shells[nid].signed_volume,
                    });
                }
                OrientationPolicy::FlipInverted => {
                    let sh = &mut shells[nid];
                    for tri in &mut sh.tris {
                        tri.swap(1, 2);
                    }
                    sh.signed_volume = -sh.signed_volume;
                    sh.flipped = true;
                    // Also flip canonical triangle indices so crease extraction
                    // uses outward orientation consistently.
                    for &ti in &sh.tri_indices {
                        canon_tris[ti].swap(1, 2);
                    }
                    flipped_shell_count += 1;
                    outer_cavities.insert(nid, Vec::new());
                }
            }
        }
    }

    // Validate disjointness of positive outer shells (no outer shell nested inside
    // another outer shell without an intervening cavity — overlap check).
    let active_outers: Vec<usize> = outer_cavities.keys().copied().collect();
    for (idx_a, &oa) in active_outers.iter().enumerate() {
        for &ob in &active_outers[idx_a + 1..] {
            if !shells[oa].aabb.overlaps(shells[ob].aabb, 0.0) {
                continue;
            }
            let va = shells[oa].tris[0][0];
            let vb = shells[ob].tris[0][0];
            let sa_slack = 1.0e-9 * shells[oa].aabb.max_extent();
            let sb_slack = 1.0e-9 * shells[ob].aabb.max_extent();
            if shells[ob].aabb.contains_point(va, sb_slack) {
                tracker.poll(shells[ob].tris.len() as u64)?;
                let w = shell_winding_det(&shells[ob].tris, va);
                if w.abs() > 0.5 {
                    // Allowed only if `oa` lies inside a cavity of `ob` (matryoshka solid).
                    let mut inside_cavity = false;
                    if let Some(cavs) = outer_cavities.get(&ob) {
                        for &cid in cavs {
                            if shells[cid].aabb.contains_point(va, 1.0e-9 * shells[cid].aabb.max_extent()) {
                                tracker.poll(shells[cid].tris.len() as u64)?;
                                if shell_winding_det(&shells[cid].tris, va).abs() > 0.5 {
                                    inside_cavity = true;
                                    break;
                                }
                            }
                        }
                    }
                    if !inside_cavity {
                        return Err(DecompError::NonSolidSurface(
                            DecompositionSurfaceFallback::SelfIntersecting {
                                reason: "overlapping positive outer shells",
                            },
                        ));
                    }
                }
            }
            if shells[oa].aabb.contains_point(vb, sa_slack) {
                tracker.poll(shells[oa].tris.len() as u64)?;
                let w = shell_winding_det(&shells[oa].tris, vb);
                if w.abs() > 0.5 {
                    let mut inside_cavity = false;
                    if let Some(cavs) = outer_cavities.get(&oa) {
                        for &cid in cavs {
                            if shells[cid].aabb.contains_point(vb, 1.0e-9 * shells[cid].aabb.max_extent()) {
                                tracker.poll(shells[cid].tris.len() as u64)?;
                                if shell_winding_det(&shells[cid].tris, vb).abs() > 0.5 {
                                    inside_cavity = true;
                                    break;
                                }
                            }
                        }
                    }
                    if !inside_cavity {
                        return Err(DecompError::NonSolidSurface(
                            DecompositionSurfaceFallback::SelfIntersecting {
                                reason: "overlapping positive outer shells",
                            },
                        ));
                    }
                }
            }
        }
    }

    // Rebuild directed half-edge map if any standalone inverted shell was flipped,
    // and collect sharp reentrant creases per solid component.
    if flipped_shell_count > 0 {
        half_edges.clear();
        for (ti, &[u, v, w]) in canon_tris.iter().enumerate() {
            half_edges.insert((u, v), ti);
            half_edges.insert((v, w), ti);
            half_edges.insert((w, u), ti);
        }
    }

    let mut tri_normals: Vec<[f64; 3]> = Vec::with_capacity(canon_tris.len());
    for &[u, v, w] in &canon_tris {
        let pa = unique_pos[u];
        let pb = unique_pos[v];
        let pc = unique_pos[w];
        let cr = cross(sub(pb, pa), sub(pc, pa));
        let len = safe_norm(cr);
        tri_normals.push(if len > 0.0 && len.is_finite() {
            scale(cr, 1.0 / len)
        } else {
            [0.0, 0.0, 0.0]
        });
    }

    // Compute full solid moments across all solid components (outer + paired cavities).
    let mut all_solid_tris: Vec<[[f64; 3]; 3]> = Vec::with_capacity(canon_tris.len());
    for (&outer_id, cav_ids) in &outer_cavities {
        all_solid_tris.extend_from_slice(&shells[outer_id].tris);
        for &cid in cav_ids {
            all_solid_tris.extend_from_slice(&shells[cid].tris);
        }
    }
    let solid_moments = MeshMoments::from_triangles(&all_solid_tris)?;

    // 5. Decompose each solid component (outer shell + its paired cavities).
    let mut parts: Vec<DecomposedPart> = Vec::new();
    let mut achieved_max_err = 0.0_f64;
    let mut max_tolerance_m = 0.0_f64;
    let mut discarded_slivers = 0usize;
    let mut retained_bytes = input_bytes;

    for (comp_idx, (&outer_id, cav_ids)) in outer_cavities.iter().enumerate() {
        let mut comp_tri_ids: Vec<usize> =
            Vec::with_capacity(shells[outer_id].tri_indices.len());
        let mut comp_raw_tris: Vec<[[f64; 3]; 3]> =
            Vec::with_capacity(shells[outer_id].tris.len());
        let mut comp_box = shells[outer_id].aabb;

        comp_tri_ids.extend_from_slice(&shells[outer_id].tri_indices);
        comp_raw_tris.extend_from_slice(&shells[outer_id].tris);
        for &cid in cav_ids {
            comp_tri_ids.extend_from_slice(&shells[cid].tri_indices);
            comp_raw_tris.extend_from_slice(&shells[cid].tris);
            comp_box.expand_box(shells[cid].aabb);
        }

        // Verify positive combined component volume (catches overlapping cavities).
        let comp_moments = MeshMoments::from_triangles(&comp_raw_tris).map_err(|err| match err {
            MeshMomentsError::NonPositiveVolume { .. } => DecompError::NonSolidSurface(
                DecompositionSurfaceFallback::SelfIntersecting {
                    reason: "combined outer shell and cavities have non-positive net volume",
                },
            ),
            other => DecompError::Moments(other),
        })?;
        let comp_extent = comp_box.max_extent();
        if comp_moments.volume <= 1.0e-14 * comp_extent * comp_extent * comp_extent {
            return Err(DecompError::NonSolidSurface(
                DecompositionSurfaceFallback::SelfIntersecting {
                    reason: "combined outer shell and cavities have negligible net volume",
                },
            ));
        }

        // Wall-thickness-aware tolerance: min(0.02 * max_extent, V / A).
        let tol = match config.concavity_tolerance_m {
            Some(user_tol) => user_tol,
            None => (0.02 * comp_extent).min(comp_moments.volume / comp_moments.surface_area),
        };
        if !tol.is_finite() || tol <= 0.0 {
            return Err(DecompError::InvalidConfig {
                reason: "derived wall-thickness tolerance is not positive and finite",
            });
        }
        if tol > max_tolerance_m {
            max_tolerance_m = tol;
        }

        // Collect sharp reentrant creases on this component's manifold edges:
        // `(n_other x n_this) . (q - p) > 0.3 * ||q - p||`
        // with interior bisector normal `axis = normalize(n_other - n_this)`.
        let mut comp_creases: Vec<Crease> = Vec::new();
        for &t_this in &comp_tri_ids {
            let [u, v, w] = canon_tris[t_this];
            let n_this = tri_normals[t_this];
            for (ep, eq) in [(u, v), (v, w), (w, u)] {
                if let Some(&t_other) = half_edges.get(&(eq, ep))
                    && t_this < t_other
                {
                    let n_other = tri_normals[t_other];
                    let p = unique_pos[ep];
                    let q = unique_pos[eq];
                    let edge = sub(q, p);
                    let edge_len = safe_norm(edge);
                    if edge_len <= 0.0 {
                        continue;
                    }
                    let concave_measure = dot(cross(n_other, n_this), edge);
                    if concave_measure > 0.3 * edge_len {
                        let raw_axis = sub(n_other, n_this);
                        let ax_len = safe_norm(raw_axis);
                        if ax_len > 1.0e-12 && ax_len.is_finite() {
                            let axis = scale(raw_axis, 1.0 / ax_len);
                            let mid_e = [
                                0.5 * (p[0] + q[0]),
                                0.5 * (p[1] + q[1]),
                                0.5 * (p[2] + q[2]),
                            ];
                            comp_creases.push(Crease {
                                p0: p,
                                p1: q,
                                axis,
                                offset: dot(axis, mid_e),
                            });
                        }
                    }
                }
            }
        }

        let mut comp_faces: Vec<FaceTri> = Vec::with_capacity(comp_raw_tris.len());
        for &[a, b, c] in &comp_raw_tris {
            if let Some(ft) = FaceTri::from_verts(a, b, c) {
                comp_faces.push(ft);
            }
        }

        let mut state = DecompRunState {
            component_id: comp_idx,
            tol,
            parts: &mut parts,
            achieved_max_err: &mut achieved_max_err,
            discarded_slivers: &mut discarded_slivers,
            retained_bytes: &mut retained_bytes,
            tracker: &mut tracker,
        };
        decompose_node(comp_faces, comp_creases, 0, &mut state)?;
    }

    Ok(DecomposedSolid {
        parts,
        moments: solid_moments,
        achieved_max_ray_exit_error_m: achieved_max_err,
        tolerance_m: max_tolerance_m,
        shell_count: shells.len(),
        solid_component_count: outer_cavities.len(),
        cavity_count,
        flipped_shell_count,
        discarded_sliver_count: discarded_slivers,
        work_units_used: tracker.work_units,
        authority: NumericalKind::Estimate,
    })
}
