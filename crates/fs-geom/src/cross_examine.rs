//! Authentic oriented-intersection and interval-winding cross-examiner
//! (`frankensim-sj31i.45`).
//!
//! # Why this module exists
//!
//! [`crate::validate_outside_ray_samples`] checks a finite Boolean inside/outside
//! sequence along rays whose endpoints are both strictly outside the geometry.
//! Any Boolean sequence whose first and last bits agree has an even number of
//! toggles by construction, so parity cannot independently falsify a sheaf seam
//! certificate or detect flipped orientation, missing faces, coincident double
//! sheets, or even-multiplicity tangencies.
//!
//! This module implements genuinely independent, representation-independent
//! topology and orientation falsifiers built on exact adaptive predicates
//! (`fs_ivl::predicates::{orient2d, orient3d}`), exact triangle contact
//! (`fs_ivl::triangle`), outward-rounded interval arithmetic (`fs_ivl::Interval`),
//! and series-certified inverse angles (`fs_ivl::angle::atan2_upper_half_plane`):
//!
//! 1. **Exact oriented ray-surface intersection** on [`OrientedBoundaryMesh`]
//!    via Shewchuk `orient3d` / `orient2d` signs, classifying strict transverse
//!    crossings (`Entering` = `-1`, `Exiting` = `+1`), exact edge/vertex/coplanar
//!    ambiguities, coincident overlapping sheets, and multi-material side jumps.
//! 2. **Certified interval solid-angle winding & topological degree** via
//!    Van Oosterom–Strackee's exact solid-angle formula evaluated strictly in
//!    outward-rounded `Interval` arithmetic with `atan2_upper_half_plane`. Any
//!    enclosure strictly between consecutive integers proves a non-zero boundary
//!    cycle (`∂M ≠ 0`, i.e., open crack / missing sheet / nonmanifold defect);
//!    certified `-1` inside proves global orientation reversal; `|k| ≥ 2` proves
//!    multi-cover / coincident sheets.
//! 3. **Coverage-complete implicit-chart interval subdivision** on any
//!    `&dyn Chart` carrying [`TraceStepClaim::ExactDistance`] or
//!    [`TraceStepClaim::LipschitzImplicit`], certifying unique simple crossings
//!    with [`Chart::trace_normal_neighborhood`] and trapping grazing/even-multiplicity
//!    tangencies as explicit [`AmbiguityWitness`]es (`Unknown`) instead of
//!    silently claiming a miss.
//! 4. **2D Krawczyk trimmed parametric patch intersection** on any
//!    [`OrientedSurfacePatch`] (NURBS/Bézier/analytic trimmed patches),
//!    handling trim curves, singular Jacobians, overlapping sheets, and trim
//!    sliver leaks without guessing.
//! 5. **Evidentially independent sheaf cross-examination**: audits a
//!    [`SheafVerdict`] strictly from admitted source geometry and independent
//!    probes — never reusing `SheafComplex` samples, candidate cells, or
//!    residuals — and stamps an auditable [`IndependenceAuditRecord`] plus an
//!    honest [`LocalToGlobalTheoremStatus`] that never promotes a conjectural
//!    cover bridge to default continuum authority.
//!
//! # Anti-laundering guarantee
//!
//! [`crate::OutsideRaySampleReport`] has no conversion into any type, verdict,
//! or certificate in this module.

#![forbid(unsafe_code)]

use crate::{
    Aabb, Chart, ChartSample, Point3, SamplingDomain, SamplingDomainError, SheafVerdict,
    TraceNormalCone, TraceStepClaim, Vec3,
};
use fs_evidence::{NumericalCertificate, NumericalKind};
use fs_exec::Cx;
use fs_ivl::angle::{ANGLE_ENCLOSURE_SEMANTICS_VERSION, atan2_upper_half_plane};
use fs_ivl::predicates::{Sign, Stage, orient2d, orient3d_with_stage};
use fs_ivl::triangle::{IntersectKind, intersect_indexed, projection_axis};
use fs_ivl::{INTERVAL_SEMANTICS_VERSION, Interval};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

/// Stable verifier identity recorded in every cross-examination report and log.
pub const CROSS_EXAMINER_VERIFIER_ID: &str = "fs-geom::cross_examine::oriented_winding_v1";

/// Monotonic semantic version of the cross-examiner verdict and theorem rules.
pub const CROSS_EXAMINER_VERIFIER_VERSION: u32 = 1;

/// Maximum coordinate magnitude admitted to exact `orient3d` / interval kernels.
///
/// Bounding `|coord| ≤ 1e75` guarantees every difference (`≤ 2e75`) and degree-3
/// determinant monomial (`≤ 8e225 ≪ f64::MAX`) stays strictly inside the
/// overflow-free Shewchuk certified domain without panicking.
pub const CROSS_EXAMINER_MAX_COORDINATE: f64 = 1.0e75;

/// Default maximum subdivision steps per cross-examination call.
pub const CROSS_EXAMINER_DEFAULT_MAX_SUBDIVISIONS: usize = 65_536;

/// Default maximum `Chart::eval` calls admitted per cross-examination call.
pub const CROSS_EXAMINER_DEFAULT_MAX_CHART_EVALS: usize = 262_144;

/// Default maximum exact orientation predicate calls admitted per call.
pub const CROSS_EXAMINER_DEFAULT_MAX_PREDICATE_CALLS: usize = 4_194_304;

/// Default maximum triangle solid-angle terms admitted per call.
pub const CROSS_EXAMINER_DEFAULT_MAX_SOLID_ANGLE_TERMS: usize = 4_194_304;

/// Default maximum localized defect or ambiguity witnesses retained in a report.
pub const CROSS_EXAMINER_DEFAULT_MAX_WITNESSES: usize = 256;

/// Default maximum binary/quadtree subdivision depth.
pub const CROSS_EXAMINER_DEFAULT_MAX_DEPTH: u32 = 40;

/// Identifier for a physical material domain on either side of an oriented interface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MaterialId(pub u32);

impl MaterialId {
    /// Canonical unbounded exterior / void domain.
    pub const EXTERIOR: Self = Self(0);
    /// Default single-solid interior material domain.
    pub const SOLID: Self = Self(1);
}

/// Ordered material labels immediately adjacent to an oriented boundary sheet.
///
/// The surface normal points from `inside` toward `outside`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct MaterialSides {
    /// Material on the negative-normal (`-n`, interior) side of the sheet.
    pub inside: MaterialId,
    /// Material on the positive-normal (`+n`, exterior) side of the sheet.
    pub outside: MaterialId,
}

impl Default for MaterialSides {
    fn default() -> Self {
        Self {
            inside: MaterialId::SOLID,
            outside: MaterialId::EXTERIOR,
        }
    }
}

/// Representation family of an admitted geometric source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum RepresentationKind {
    /// Indexed oriented triangle boundary mesh.
    OrientedMesh,
    /// Implicit signed-distance / Lipschitz-implicit [`Chart`].
    ImplicitChart,
    /// Parametric surface patch with explicit trim-curve oracle.
    TrimmedParametricPatch,
    /// Audited sheaf verdict metadata (never sampled for oracle inputs).
    SheafVerdictTarget,
}

/// Source identity stamped into independence records and structured logs.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct SourcePresentationId {
    /// Geometric representation family.
    pub representation: RepresentationKind,
    /// Human-readable source label or chart name.
    pub label: String,
    /// Deterministic 128-bit canonical content fingerprint (32 lowercase hex chars).
    pub fingerprint_hex: String,
}

/// A finite directed ray segment `p(t) = start + t * (end - start)`, `t ∈ [0, 1]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RaySegment {
    /// Segment origin (`t = 0`).
    pub start: Point3,
    /// Segment terminus (`t = 1`).
    pub end: Point3,
    /// Whether both endpoints are declared strictly outside the target solid.
    ///
    /// When `true`, the oracle independently verifies exteriority (by support
    /// exclusion, winding `0`, or rigorous positive chart enclosure) and checks
    /// closed-boundary crossing conservation (`signed_crossing_sum == 0` and
    /// material return to `MaterialId::EXTERIOR`).
    pub endpoints_outside: bool,
}

impl RaySegment {
    /// Construct a finite directed ray segment declared outside-to-outside.
    #[must_use]
    pub const fn outside_to_outside(start: Point3, end: Point3) -> Self {
        Self {
            start,
            end,
            endpoints_outside: true,
        }
    }

    /// Construct a general finite directed ray segment (endpoints unrestricted).
    #[must_use]
    pub const fn general(start: Point3, end: Point3) -> Self {
        Self {
            start,
            end,
            endpoints_outside: false,
        }
    }
}

/// Expected solid/winding role for a pointwise interval winding probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindingExpectation {
    /// Probe point must have a certified integer winding number (closed cycle),
    /// with no prescribed sign beyond avoiding multi-cover (`|k| > 1`).
    IntegerClosedCycle,
    /// Probe point is expected strictly outside (`W == 0`).
    Exterior,
    /// Probe point is expected strictly inside a positively oriented solid (`W == +1`).
    InteriorPositive,
    /// Probe point is expected to match a specific integer winding number `k`.
    ExactInteger(i32),
}

/// A query point for certified interval solid-angle winding cross-examination.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindingProbe {
    /// World-space query location.
    pub point: Point3,
    /// Expected topological degree class at `point`.
    pub expectation: WindingExpectation,
}

impl WindingProbe {
    /// Create a probe expecting `point` to lie strictly inside (`W == +1`).
    #[must_use]
    pub const fn interior(point: Point3) -> Self {
        Self {
            point,
            expectation: WindingExpectation::InteriorPositive,
        }
    }

    /// Create a probe expecting `point` to lie strictly outside (`W == 0`).
    #[must_use]
    pub const fn exterior(point: Point3) -> Self {
        Self {
            point,
            expectation: WindingExpectation::Exterior,
        }
    }

    /// Create an unlabeled probe asserting only closed-cycle integrality.
    #[must_use]
    pub const fn closed_cycle(point: Point3) -> Self {
        Self {
            point,
            expectation: WindingExpectation::IntegerClosedCycle,
        }
    }
}

/// Explicit work, subdivision, and witness retention caps for cross-examination.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrossExaminationBudget {
    /// Maximum subdivision cells explored across rays or patches.
    pub max_subdivisions: usize,
    /// Maximum `Chart::eval` invocations allowed.
    pub max_chart_evaluations: usize,
    /// Maximum exact `orient2d`/`orient3d` predicate calls allowed.
    pub max_predicate_calls: usize,
    /// Maximum solid-angle triangle terms allowed.
    pub max_solid_angle_terms: usize,
    /// Maximum localized defect/ambiguity witnesses retained in a report.
    pub max_witnesses: usize,
    /// Maximum subdivision tree depth.
    pub max_depth: u32,
    /// Stopping width in ray parameter `t ∈ [0, 1]` before unresolved cells
    /// report [`AmbiguityReason::SubdivisionDepthExhausted`].
    pub min_parameter_width: f64,
}

impl Default for CrossExaminationBudget {
    fn default() -> Self {
        Self {
            max_subdivisions: CROSS_EXAMINER_DEFAULT_MAX_SUBDIVISIONS,
            max_chart_evaluations: CROSS_EXAMINER_DEFAULT_MAX_CHART_EVALS,
            max_predicate_calls: CROSS_EXAMINER_DEFAULT_MAX_PREDICATE_CALLS,
            max_solid_angle_terms: CROSS_EXAMINER_DEFAULT_MAX_SOLID_ANGLE_TERMS,
            max_witnesses: CROSS_EXAMINER_DEFAULT_MAX_WITNESSES,
            max_depth: CROSS_EXAMINER_DEFAULT_MAX_DEPTH,
            min_parameter_width: 1.0e-7,
        }
    }
}

/// Configuration for authentic oriented-intersection and winding cross-examination.
#[derive(Debug, Clone, PartialEq)]
pub struct CrossExaminationConfig {
    /// Explicit work and subdivision caps.
    pub budget: CrossExaminationBudget,
    /// Explicit finite clip box for charts whose declared support is unbounded.
    pub domain_clip: Option<Aabb>,
    /// Whether mesh cross-examination also checks combinatorial oriented
    /// half-edge manifold closure (`∂₂M = 0`) and exact self-intersection freedom.
    pub verify_mesh_topology: bool,
    /// Whether multi-material side transitions along each ray must match
    /// (`exited_material == entered_material`, exterior segments == `EXTERIOR`).
    pub check_material_sides: bool,
    /// Tolerance in ray parameter `t` within which distinct surface hits from
    /// different presentations are considered matching (for multi-representation
    /// agreement checks).
    pub representation_agreement_tol_t: f64,
    /// Deterministic seed tag echoed in audit logs (never used for unseeded RNG).
    pub audit_seed: u64,
}

impl Default for CrossExaminationConfig {
    fn default() -> Self {
        Self {
            budget: CrossExaminationBudget::default(),
            domain_clip: None,
            verify_mesh_topology: true,
            check_material_sides: true,
            representation_agreement_tol_t: 1.0e-4,
            audit_seed: 0,
        }
    }
}

/// One oriented triangle belonging to an [`OrientedBoundaryMesh`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OrientedTriangle {
    /// Counter-clockwise vertex indices viewed from the outward (`+n`) side.
    pub vertices: [usize; 3],
    /// Material domains separated by this face.
    pub material_sides: MaterialSides,
    /// Owning topological patch or CAD face identifier.
    pub patch_id: u32,
}

impl OrientedTriangle {
    /// Construct a default single-material triangle on patch `0`.
    #[must_use]
    pub const fn new(v0: usize, v1: usize, v2: usize) -> Self {
        Self {
            vertices: [v0, v1, v2],
            material_sides: MaterialSides {
                inside: MaterialId::SOLID,
                outside: MaterialId::EXTERIOR,
            },
            patch_id: 0,
        }
    }

    /// Construct an oriented triangle with explicit material sides and patch ID.
    #[must_use]
    pub const fn with_materials(
        vertices: [usize; 3],
        material_sides: MaterialSides,
        patch_id: u32,
    ) -> Self {
        Self {
            vertices,
            material_sides,
            patch_id,
        }
    }
}

/// Validated indexed oriented triangle boundary representation.
#[derive(Debug, Clone, PartialEq)]
pub struct OrientedBoundaryMesh {
    source_id: SourcePresentationId,
    vertices: Vec<Point3>,
    triangles: Vec<OrientedTriangle>,
    bounds: Aabb,
}

impl OrientedBoundaryMesh {
    /// Admit an indexed oriented boundary mesh after validating finiteness,
    /// overflow-free predicate domain, and valid vertex indices.
    ///
    /// Note: degenerate faces, open boundaries, flipped faces, and
    /// self-intersections are intentionally admitted so the cross-examiner can
    /// detect and report them as localized [`DefectWitness`]es!
    ///
    /// # Errors
    /// Returns [`CrossExamineError`] if the mesh is empty, has out-of-bounds
    /// indices, or contains non-finite / out-of-domain coordinates.
    pub fn new(
        label: impl Into<String>,
        vertices: Vec<Point3>,
        triangles: Vec<OrientedTriangle>,
    ) -> Result<Self, CrossExamineError> {
        if vertices.is_empty() || triangles.is_empty() {
            return Err(CrossExamineError::EmptyGeometry);
        }
        let mut min = [f64::INFINITY; 3];
        let mut max = [f64::NEG_INFINITY; 3];
        for (vi, p) in vertices.iter().copied().enumerate() {
            validate_point(p, "mesh-vertex", vi)?;
            min[0] = min[0].min(p.x);
            min[1] = min[1].min(p.y);
            min[2] = min[2].min(p.z);
            max[0] = max[0].max(p.x);
            max[1] = max[1].max(p.y);
            max[2] = max[2].max(p.z);
        }
        for (ti, tri) in triangles.iter().enumerate() {
            for &idx in &tri.vertices {
                if idx >= vertices.len() {
                    return Err(CrossExamineError::InvalidVertexIndex {
                        triangle: ti,
                        vertex: idx,
                        vertex_count: vertices.len(),
                    });
                }
            }
        }
        let label = label.into();
        let fingerprint_hex = fingerprint_mesh(&label, &vertices, &triangles);
        let bounds = Aabb::new(
            Point3::new(min[0], min[1], min[2]),
            Point3::new(max[0], max[1], max[2]),
        );
        Ok(Self {
            source_id: SourcePresentationId {
                representation: RepresentationKind::OrientedMesh,
                label,
                fingerprint_hex,
            },
            vertices,
            triangles,
            bounds,
        })
    }

    /// Source identity and content fingerprint of this mesh.
    #[must_use]
    pub fn source_id(&self) -> &SourcePresentationId {
        &self.source_id
    }

    /// Mesh vertices.
    #[must_use]
    pub fn vertices(&self) -> &[Point3] {
        &self.vertices
    }

    /// Oriented triangles.
    #[must_use]
    pub fn triangles(&self) -> &[OrientedTriangle] {
        &self.triangles
    }

    /// Axis-aligned bounding box enclosing all mesh vertices.
    #[must_use]
    pub const fn bounds(&self) -> Aabb {
        self.bounds
    }

    /// Coordinates of triangle `i` as `[[f64; 3]; 3]`.
    #[must_use]
    pub fn triangle_coords(&self, i: usize) -> [[f64; 3]; 3] {
        let [a, b, c] = self.triangles[i].vertices;
        [
            point_to_array(self.vertices[a]),
            point_to_array(self.vertices[b]),
            point_to_array(self.vertices[c]),
        ]
    }
}

/// Rigorous enclosure of a parametric surface patch `S(u, v)` and its partial
/// derivatives over a parameter rectangle `U × V`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PatchBoxEnclosure {
    /// Outward interval enclosure of `S(u, v)` for `(u, v) ∈ U × V`.
    pub position: [Interval; 3],
    /// Outward interval enclosure of `∂S/∂u` over `U × V`.
    pub du: [Interval; 3],
    /// Outward interval enclosure of `∂S/∂v` over `U × V`.
    pub dv: [Interval; 3],
    /// True if the patch chart is singular (e.g., pole or vanishing Jacobian)
    /// anywhere inside `U × V`.
    pub is_singular: bool,
}

impl PatchBoxEnclosure {
    /// Outward interval enclosure of the oriented unnormalized surface normal
    /// `N(u, v) = (∂S/∂u) × (∂S/∂v)`.
    #[must_use]
    pub fn normal_box(&self) -> [Interval; 3] {
        ivl_cross(self.du, self.dv)
    }
}

/// Trim-curve classification over a parameter rectangle `U × V`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrimBoxStatus {
    /// Every `(u, v) ∈ U × V` is proven strictly inside the active trimmed patch.
    AllInside,
    /// Every `(u, v) ∈ U × V` is proven strictly outside the trimmed patch.
    AllOutside,
    /// The rectangle straddles or touches a trim curve boundary.
    CrossesTrim,
}

/// Representation-independent interface for an oriented trimmed parametric
/// surface patch (e.g., NURBS, Bézier, or analytic trimmed surface).
pub trait OrientedSurfacePatch: Send + Sync {
    /// Stable source identity and content fingerprint.
    fn source_id(&self) -> SourcePresentationId;

    /// Admitted finite rectangular parameter domain `([u_min, u_max], [v_min, v_max])`.
    fn domain_uv(&self) -> ([f64; 2], [f64; 2]);

    /// Material domains separated by this patch (`inside` on `-n`, `outside` on `+n`).
    fn material_sides(&self) -> MaterialSides;

    /// Owning CAD patch identifier.
    fn patch_id(&self) -> u32;

    /// Evaluate rigorous position and partial-derivative enclosures over `u × v`.
    ///
    /// # Errors
    /// Propagates cancellation or invalid-domain errors.
    fn eval_box(
        &self,
        u: Interval,
        v: Interval,
        cx: &Cx<'_>,
    ) -> Result<PatchBoxEnclosure, CrossExamineError>;

    /// Classify the trim-curve domain status over `u × v`.
    ///
    /// # Errors
    /// Propagates cancellation or invalid-domain errors.
    fn trim_box(
        &self,
        u: Interval,
        v: Interval,
        cx: &Cx<'_>,
    ) -> Result<TrimBoxStatus, CrossExamineError>;
}

/// Exact analytic trimmed planar quadrilateral patch `S(u, v) = origin + u * axis_u + v * axis_v`
/// on `u ∈ [0, 1], v ∈ [0, 1]`, with optional rectangular or circular interior trim hole.
#[derive(Debug, Clone)]
pub struct TrimmedPlanarPatch {
    label: String,
    patch_id: u32,
    origin: Point3,
    axis_u: Vec3,
    axis_v: Vec3,
    /// Active trim sub-box `[u_lo, u_hi] × [v_lo, v_hi]` inside `[0, 1]^2`.
    active_u: [f64; 2],
    active_v: [f64; 2],
    /// Optional circular hole `(u_c, v_c, radius)` removed from the active domain.
    hole: Option<(f64, f64, f64)>,
    material_sides: MaterialSides,
}

impl TrimmedPlanarPatch {
    /// Construct a full (untrimmed) planar parallelogram patch on `[0, 1]^2`.
    #[must_use]
    pub fn new(
        label: impl Into<String>,
        patch_id: u32,
        origin: Point3,
        axis_u: Vec3,
        axis_v: Vec3,
    ) -> Self {
        Self {
            label: label.into(),
            patch_id,
            origin,
            axis_u,
            axis_v,
            active_u: [0.0, 1.0],
            active_v: [0.0, 1.0],
            hole: None,
            material_sides: MaterialSides::default(),
        }
    }

    /// Restrict the active trimmed region to `[u_lo, u_hi] × [v_lo, v_hi]`.
    #[must_use]
    pub fn with_trim_rect(mut self, active_u: [f64; 2], active_v: [f64; 2]) -> Self {
        self.active_u = active_u;
        self.active_v = active_v;
        self
    }

    /// Cut a circular trim hole centered at `(u_c, v_c)` with radius `r`.
    #[must_use]
    pub fn with_circular_hole(mut self, u_c: f64, v_c: f64, radius: f64) -> Self {
        self.hole = Some((u_c, v_c, radius));
        self
    }

    /// Override material sides on `-n` and `+n`.
    #[must_use]
    pub fn with_materials(mut self, material_sides: MaterialSides) -> Self {
        self.material_sides = material_sides;
        self
    }
}

impl OrientedSurfacePatch for TrimmedPlanarPatch {
    fn source_id(&self) -> SourcePresentationId {
        let mut h = DualHasher::new("trimmed-planar-patch-v1");
        h.write_str(&self.label);
        h.write_u32(self.patch_id);
        h.write_point(self.origin);
        h.write_vec(self.axis_u);
        h.write_vec(self.axis_v);
        h.write_f64(self.active_u[0]);
        h.write_f64(self.active_u[1]);
        h.write_f64(self.active_v[0]);
        h.write_f64(self.active_v[1]);
        if let Some((uc, vc, r)) = self.hole {
            h.write_u32(1);
            h.write_f64(uc);
            h.write_f64(vc);
            h.write_f64(r);
        } else {
            h.write_u32(0);
        }
        SourcePresentationId {
            representation: RepresentationKind::TrimmedParametricPatch,
            label: self.label.clone(),
            fingerprint_hex: h.finish_hex(),
        }
    }

    fn domain_uv(&self) -> ([f64; 2], [f64; 2]) {
        ([0.0, 1.0], [0.0, 1.0])
    }

    fn material_sides(&self) -> MaterialSides {
        self.material_sides
    }

    fn patch_id(&self) -> u32 {
        self.patch_id
    }

    fn eval_box(
        &self,
        u: Interval,
        v: Interval,
        cx: &Cx<'_>,
    ) -> Result<PatchBoxEnclosure, CrossExamineError> {
        check_cancel(cx, "trimmed-planar-eval")?;
        let du = [
            Interval::point(self.axis_u.x),
            Interval::point(self.axis_u.y),
            Interval::point(self.axis_u.z),
        ];
        let dv = [
            Interval::point(self.axis_v.x),
            Interval::point(self.axis_v.y),
            Interval::point(self.axis_v.z),
        ];
        let position = [
            Interval::point(self.origin.x) + u * du[0] + v * dv[0],
            Interval::point(self.origin.y) + u * du[1] + v * dv[1],
            Interval::point(self.origin.z) + u * du[2] + v * dv[2],
        ];
        let n = ivl_cross(du, dv);
        let is_singular = n[0].contains_zero() && n[1].contains_zero() && n[2].contains_zero();
        Ok(PatchBoxEnclosure {
            position,
            du,
            dv,
            is_singular,
        })
    }

    fn trim_box(
        &self,
        u: Interval,
        v: Interval,
        cx: &Cx<'_>,
    ) -> Result<TrimBoxStatus, CrossExamineError> {
        check_cancel(cx, "trimmed-planar-trim")?;
        if u.hi() < self.active_u[0]
            || u.lo() > self.active_u[1]
            || v.hi() < self.active_v[0]
            || v.lo() > self.active_v[1]
        {
            return Ok(TrimBoxStatus::AllOutside);
        }
        let strictly_in_rect = u.lo() > self.active_u[0]
            && u.hi() < self.active_u[1]
            && v.lo() > self.active_v[0]
            && v.hi() < self.active_v[1];
        if let Some((uc, vc, r)) = self.hole {
            let du = u - Interval::point(uc);
            let dv = v - Interval::point(vc);
            let dist2 = du * du + dv * dv;
            let r2 = Interval::point(r) * Interval::point(r);
            if dist2.hi() < r2.lo() {
                return Ok(TrimBoxStatus::AllOutside);
            }
            if dist2.lo() <= r2.hi() {
                return Ok(TrimBoxStatus::CrossesTrim);
            }
        }
        if strictly_in_rect {
            Ok(TrimBoxStatus::AllInside)
        } else {
            Ok(TrimBoxStatus::CrossesTrim)
        }
    }
}

/// Exact analytic trimmed spherical patch parameterized by azimuth `u = φ` and
/// colatitude `v = θ ∈ [0, π]`:
/// `S(φ, θ) = center + R * (sin θ cos φ, sin θ sin φ, cos θ)`.
///
/// The poles `θ = 0` and `θ = π` have vanishing `∂S/∂φ` and are honestly
/// flagged `is_singular = true` whenever `sin(θ)` contains zero!
/// Setting `flip_orientation = true` reverses the normal inward (for seeded
/// orientation-reversal tests).
#[derive(Debug, Clone)]
pub struct TrimmedSphericalPatch {
    label: String,
    patch_id: u32,
    center: Point3,
    radius: f64,
    phi_domain: [f64; 2],
    theta_domain: [f64; 2],
    flip_orientation: bool,
    material_sides: MaterialSides,
}

impl TrimmedSphericalPatch {
    /// Construct a trimmed spherical patch over `phi_domain × theta_domain`.
    #[must_use]
    pub fn new(
        label: impl Into<String>,
        patch_id: u32,
        center: Point3,
        radius: f64,
        phi_domain: [f64; 2],
        theta_domain: [f64; 2],
    ) -> Self {
        Self {
            label: label.into(),
            patch_id,
            center,
            radius,
            phi_domain,
            theta_domain,
            flip_orientation: false,
            material_sides: MaterialSides::default(),
        }
    }

    /// Flip patch orientation (`+n` points inward instead of outward).
    #[must_use]
    pub fn with_flipped_orientation(mut self, flip: bool) -> Self {
        self.flip_orientation = flip;
        self
    }

    /// Set material sides.
    #[must_use]
    pub fn with_materials(mut self, material_sides: MaterialSides) -> Self {
        self.material_sides = material_sides;
        self
    }
}

impl OrientedSurfacePatch for TrimmedSphericalPatch {
    fn source_id(&self) -> SourcePresentationId {
        let mut h = DualHasher::new("trimmed-spherical-patch-v1");
        h.write_str(&self.label);
        h.write_u32(self.patch_id);
        h.write_point(self.center);
        h.write_f64(self.radius);
        h.write_f64(self.phi_domain[0]);
        h.write_f64(self.phi_domain[1]);
        h.write_f64(self.theta_domain[0]);
        h.write_f64(self.theta_domain[1]);
        h.write_u32(u32::from(self.flip_orientation));
        SourcePresentationId {
            representation: RepresentationKind::TrimmedParametricPatch,
            label: self.label.clone(),
            fingerprint_hex: h.finish_hex(),
        }
    }

    fn domain_uv(&self) -> ([f64; 2], [f64; 2]) {
        (self.phi_domain, self.theta_domain)
    }

    fn material_sides(&self) -> MaterialSides {
        self.material_sides
    }

    fn patch_id(&self) -> u32 {
        self.patch_id
    }

    fn eval_box(
        &self,
        u: Interval,
        v: Interval,
        cx: &Cx<'_>,
    ) -> Result<PatchBoxEnclosure, CrossExamineError> {
        check_cancel(cx, "trimmed-sphere-eval")?;
        // Standard outward normal is `(∂S/∂θ) × (∂S/∂φ)`, so swap the sign of
        // `du` vs `dv` by parameterizing `u` as `θ` or flipping:
        // With `(u, v) = (φ, θ)`:
        //   S_φ = R * (-sin θ sin φ,  sin θ cos φ, 0)
        //   S_θ = R * ( cos θ cos φ,  cos θ sin φ, -sin θ)
        //   S_φ × S_θ = -R² sin θ * (sin θ cos φ, sin θ sin φ, cos θ)  (inward!)
        //   So for outward `+n`, we map `φ_eff = if flip { u } else { -u }`?
        //   Even cleaner: swap orientation directly via `s = -u`? No, changing
        //   `S(u, v)` changes `u`! Instead define `S(u, v)` with `φ = u` when
        //   flipped and `S(u, v)` with `y = -R sin θ sin φ`? No — simply map
        //   `u` to `-φ` when `flip_orientation == false` so `S_u × S_v` is
        //   strictly outward `(+R² sin θ * r_hat)`!
        //   Check: with `φ = -u` (`flip == false`):
        //     S(u, v) = c + R (sin v cos u, -sin v sin u, cos v)
        //     S_u = R (-sin v sin u, -sin v cos u, 0)
        //     S_v = R ( cos v cos u, -cos v sin u, -sin v)
        //     S_u × S_v = R² * (
        //       (-sin v cos u)(-sin v) - 0,
        //       0 - (-sin v sin u)(-sin v),
        //       (-sin v sin u)(-cos v sin u) - (-sin v cos u)(cos v cos u)
        //     ) = R² sin v * (sin v cos u, -sin v sin u, cos v) = +R² sin v * r_hat!
        let r = Interval::point(self.radius);
        let sin_u = u.sin();
        let cos_u = u.cos();
        let sin_v = v.sin();
        let cos_v = v.cos();
        let sign_y = if self.flip_orientation {
            Interval::point(1.0)
        } else {
            Interval::point(-1.0)
        };
        let position = [
            Interval::point(self.center.x) + r * sin_v * cos_u,
            Interval::point(self.center.y) + sign_y * r * sin_v * sin_u,
            Interval::point(self.center.z) + r * cos_v,
        ];
        let du = [
            -(r * sin_v * sin_u),
            sign_y * r * sin_v * cos_u,
            Interval::point(0.0),
        ];
        let dv = [
            r * cos_v * cos_u,
            sign_y * r * cos_v * sin_u,
            -(r * sin_v),
        ];
        let is_singular = self.radius <= 0.0 || sin_v.contains_zero();
        Ok(PatchBoxEnclosure {
            position,
            du,
            dv,
            is_singular,
        })
    }

    fn trim_box(
        &self,
        u: Interval,
        v: Interval,
        cx: &Cx<'_>,
    ) -> Result<TrimBoxStatus, CrossExamineError> {
        check_cancel(cx, "trimmed-sphere-trim")?;
        if u.hi() < self.phi_domain[0]
            || u.lo() > self.phi_domain[1]
            || v.hi() < self.theta_domain[0]
            || v.lo() > self.theta_domain[1]
        {
            return Ok(TrimBoxStatus::AllOutside);
        }
        if u.lo() > self.phi_domain[0]
            && u.hi() < self.phi_domain[1]
            && v.lo() > self.theta_domain[0]
            && v.hi() < self.theta_domain[1]
        {
            Ok(TrimBoxStatus::AllInside)
        } else {
            Ok(TrimBoxStatus::CrossesTrim)
        }
    }
}

/// Orientation of a directed ray crossing an oriented surface sheet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrossingOrientation {
    /// Ray moves from `+n` (outside) into `-n` (inside): `d · n < 0`, sign `-1`.
    Entering,
    /// Ray moves from `-n` (inside) out to `+n` (outside): `d · n > 0`, sign `+1`.
    Exiting,
    /// Crossing sign could not be certified uniquely.
    Indeterminate,
}

impl CrossingOrientation {
    /// Signed integer contribution to topological intersection number.
    #[must_use]
    pub const fn signed_contribution(self) -> i32 {
        match self {
            Self::Entering => -1,
            Self::Exiting => 1,
            Self::Indeterminate => 0,
        }
    }
}

/// Certified multiplicity semantics for an oriented surface-ray intersection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MultiplicityBound {
    /// Proven simple transverse intersection (`count == 1`) or exact count of
    /// transverse hits.
    Exact(usize),
    /// Intermediate-Value-Theorem sign reversal without a normal-cone
    /// monotonicity proof: proves at least `min_count` (odd) crossings with
    /// exact net signed degree `net_signed_degree ∈ {-1, +1}`.
    AtLeastOdd {
        /// Proven lower bound on crossing count (`≥ 1`).
        min_count: usize,
        /// Exact net signed topological degree across the bracket.
        net_signed_degree: i32,
    },
    /// Ambiguous root set (even-multiplicity tangency, coincident sheets,
    /// trim boundary, singular chart, or budget cap).
    Ambiguous {
        /// Enclosing ray parameter interval.
        interval_t: Interval,
        /// Specific ambiguity cause.
        reason: AmbiguityReason,
    },
}

/// One certified oriented surface-ray crossing event.
#[derive(Debug, Clone, PartialEq)]
pub struct OrientedCrossing {
    /// Index of the ray in the caller's ray slice.
    pub ray_index: usize,
    /// Entity index (triangle index, chart index, or patch index).
    pub entity_index: u32,
    /// Owning patch identifier when available.
    pub patch_id: u32,
    /// Certified outward ray parameter enclosure `t ∈ [t_lo, t_hi] ⊆ [0, 1]`.
    pub t_interval: Interval,
    /// Representative 3D crossing position (midpoint of `t_interval`).
    pub point: Point3,
    /// Certified crossing orientation.
    pub orientation: CrossingOrientation,
    /// Multiplicity and transversality status.
    pub multiplicity: MultiplicityBound,
    /// Material sides separated by the crossed sheet.
    pub material_sides: MaterialSides,
    /// Exact predicate stage when resolved by `orient3d`, if applicable.
    pub predicate_stage: Option<Stage>,
}

/// Why an intersection or winding evaluation could not be resolved unambiguously.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum AmbiguityReason {
    /// Ray is tangent or grazing (`0 ∈ n · d` on the crossing enclosure).
    GrazingOrTangent,
    /// Interval cannot prune zero with same-sign endpoints (even-multiplicity
    /// tangency or unseparated double root).
    EvenMultiplicityCandidate,
    /// Ray intersects an exact mesh edge or vertex (`orient3d == Zero`).
    BoundaryEdgeOrVertexHit,
    /// Ray lies coplanar with a mesh face.
    CoplanarSheet,
    /// A ray endpoint lies on the boundary surface.
    EndpointOnBoundary,
    /// Crossing lands on or cannot separate from a parametric trim curve.
    TrimCurveBoundary,
    /// Parametric patch Jacobian is singular in the root enclosure.
    SingularPatchJacobian,
    /// Source chart lacks certified `TraceStepClaim` or rigorous sample enclosure.
    UnprovenChartAuthority,
    /// Subdivision reached `max_depth` or `min_parameter_width` without resolving.
    SubdivisionDepthExhausted,
    /// Work/predicate/evaluation cap exhausted before proving completeness.
    BudgetExhausted,
    /// Solid-angle winding enclosure straddles an integer or boundary discontinuity.
    WindingStraddlesBoundaryOrInteger,
}

/// Classification of an independently proven geometric or sheaf defect.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum DefectKind {
    /// Local flipped face/patch or global inverted orientation (`W == -1` inside).
    OrientationReversal,
    /// Open boundary edge, missing face, non-zero outside-to-outside signed
    /// crossing sum, or provably non-integer generalized winding number.
    MissingSheetOrOpenBoundary,
    /// Coincident double sheets along a ray or multi-cover winding (`|W| ≥ 2`).
    CoincidentSheets,
    /// Non-manifold mesh edge (`> 2` incident faces) or incompatible half-edge pairing.
    NonManifoldBoundary,
    /// Consecutive crossings disagree on intervening material ID or exterior label.
    MaterialSideMismatch,
    /// Exact triangle self-intersection in a boundary mesh.
    SelfIntersection,
    /// Certified winding or ray classification contradicts a chart's rigorous sign.
    ChartSignContradiction,
    /// Audited `SheafVerdict::Pass` is refuted by independent geometric evidence.
    SheafPassContradicted,
    /// Two presentations of the same region disagree on certified crossings/winding.
    RepresentationDisagreement,
    /// Trimmed patch assembly leaks a ray through a trim sliver or gap.
    TrimSliverOrGap,
    /// Exact zero-area triangle or degenerate boundary sheet.
    DegenerateGeometry,
}

/// Localized witness for a proven defect.
#[derive(Debug, Clone, PartialEq)]
pub struct DefectWitness {
    /// Defect class.
    pub kind: DefectKind,
    /// 3D localization of the defect.
    pub location: Point3,
    /// Ray index when witnessed by a ray probe.
    pub ray_index: Option<usize>,
    /// Enclosing ray parameter interval when applicable.
    pub parameter_interval: Option<Interval>,
    /// Offending face, chart, or patch indices.
    pub offending_entities: Vec<u32>,
    /// Certified winding enclosure when witnessed by a winding probe.
    pub measured_winding: Option<Interval>,
    /// Exact net signed crossing sum when witnessed by a ray probe.
    pub signed_crossing_sum: Option<i32>,
    /// Concise human- and log-readable explanation.
    pub detail: String,
}

/// Localized witness for an honest `Unknown` / ambiguity condition.
#[derive(Debug, Clone, PartialEq)]
pub struct AmbiguityWitness {
    /// Specific ambiguity reason.
    pub reason: AmbiguityReason,
    /// 3D localization of the ambiguous neighborhood.
    pub location: Point3,
    /// Ray index when witnessed by a ray probe.
    pub ray_index: Option<usize>,
    /// Enclosing ray parameter interval when applicable.
    pub parameter_interval: Option<Interval>,
    /// Involved face, chart, or patch indices.
    pub entities: Vec<u32>,
    /// Concise explanation.
    pub detail: String,
}

/// Certified classification of a pointwise interval solid-angle winding query.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WindingClassification {
    /// Winding interval encloses a unique integer `k` with strict separation
    /// from `k - 1` and `k + 1`.
    CertifiedInteger(i32),
    /// Winding interval lies strictly between consecutive integers
    /// `(lower_floor, lower_floor + 1)` — a mathematical proof that the
    /// boundary cycle is NOT closed (`∂M ≠ 0`).
    ProvenNonInteger {
        /// Greatest integer strictly below `enclosure.lo()`.
        lower_floor: i32,
    },
    /// Query point lies exactly on boundary triangle `face_index`.
    OnBoundary {
        /// Triangle index containing `query`.
        face_index: usize,
    },
    /// Enclosure is too wide to isolate a unique integer or non-integer gap.
    Ambiguous,
}

/// Output of [`compute_interval_winding`] at one query point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IntervalWindingSample {
    /// Query point.
    pub query: Point3,
    /// Rigorous outward-rounded winding enclosure `W(q) ∈ [lo, hi]`.
    pub enclosure: Interval,
    /// Exact classification derived from `enclosure` and exact boundary tests.
    pub classification: WindingClassification,
    /// Number of triangles summed.
    pub faces_evaluated: usize,
}

/// Exact theorem established by a positive [`CrossExaminerVerdict::Corroborated`] result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrossExaminationTheorem {
    /// Closed oriented non-self-intersecting polyhedral 2-manifold (`∂₂M = 0`,
    /// zero exact triangle self-intersections, exact oriented ray crossings,
    /// certified integer winding in `{0, +1}`).
    ClosedOrientedPolyhedralJordanBrouwer,
    /// Exact Shewchuk `orient3d` oriented crossing consistency on the admitted
    /// ray segments only (does not extrapolate off-ray).
    ExactPredicateOrientedRaySlice,
    /// Outward-rounded Van Oosterom–Strackee solid-angle winding at the
    /// admitted query points only.
    IntervalSolidAngleWindingPointwise,
    /// Coverage-complete Lipschitz interval subdivision + normal-cone
    /// monotonicity along the admitted ray segments only.
    ChartIntervalSubdivisionRaySlice,
    /// 2D Krawczyk interval-certified ray intersections on trimmed parametric
    /// patches along the admitted ray segments only.
    TrimmedPatchIntervalRaySlice,
    /// Independent cross-agreement between multiple geometric presentations
    /// (e.g., mesh + implicit charts + audited sheaf verdict) on the admitted
    /// probe set.
    MultiRepresentationCrossAgreement,
}

/// Explicit local-to-global theorem status, separating proved global polyhedral
/// theorems from probe-local slices and conjectural cover/sheaf bridges.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LocalToGlobalTheoremStatus {
    /// Global closed oriented 2-manifold boundary proved by combinatorial
    /// half-edge pairing (`∂₂M = 0`) + exact triangle non-self-intersection +
    /// outward winding verification.
    ProvedGlobalPolyhedralBoundary {
        /// Number of oriented triangles proved closed and non-self-intersecting.
        face_count: usize,
        /// Number of uniquely paired opposite directed edges (`3 * face_count / 2`).
        undirected_edge_count: usize,
    },
    /// Proved strictly on the admitted finite set of rays and/or winding probes.
    ProvedOnAdmittedProbeSetOnly {
        /// Number of rays certified.
        rays_certified: usize,
        /// Number of winding probes certified.
        winding_probes_certified: usize,
    },
    /// Research bridge connecting local cover/sheaf compatibility, oriented
    /// intersection parity, and continuum boundary validity.
    ///
    /// **NEVER default authority:** `is_default_authority` is always `false`
    /// until cover-completeness (`sj31i.44.2`/`44.3`) supplies exhaustive
    /// finite-intersection witnesses.
    ConjecturalCoverBridge {
        /// Number of independent source presentations corroborated.
        presentations_checked: usize,
        /// Number of oriented ray crossings corroborated across presentations.
        corroborated_crossings: usize,
        /// Always `false`: conjectures cannot mint default continuum authority.
        is_default_authority: bool,
        /// Exact missing premise preventing promotion to global continuum proof.
        missing_premise: &'static str,
    },
}

/// Top-level verdict of authentic cross-examination.
#[derive(Debug, Clone, PartialEq)]
pub enum CrossExaminerVerdict {
    /// All checks succeeded with rigorous authority under the named theorem and domain.
    Corroborated {
        /// Exact theorem proved.
        theorem: CrossExaminationTheorem,
        /// Explicit local-to-global authority boundary.
        local_to_global: LocalToGlobalTheoremStatus,
        /// Admitted finite geometric domain covered by the run.
        domain: SamplingDomain,
    },
    /// At least one independent geometric or sheaf defect was proven with a
    /// localized witness.
    Falsified {
        /// Localized defect witnesses (capped by `budget.max_witnesses`).
        defects: Vec<DefectWitness>,
        /// Local-to-global boundary context.
        local_to_global: LocalToGlobalTheoremStatus,
    },
    /// Ambiguity, tangency, singular chart, unproven source authority, or budget
    /// exhaustion prevented a positive or falsifying decision. Never guessed.
    Unknown {
        /// Localized ambiguity witnesses.
        ambiguities: Vec<AmbiguityWitness>,
        /// Primary ambiguity reason.
        reason: AmbiguityReason,
        /// Local-to-global boundary context.
        local_to_global: LocalToGlobalTheoremStatus,
    },
}

/// Algorithm family recorded in [`IndependenceAuditRecord`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OracleAlgorithm {
    /// Exact Shewchuk `orient3d`/`orient2d` oriented ray intersection.
    ExactPredicateRayIntersection,
    /// Van Oosterom–Strackee outward-interval solid-angle winding.
    IntervalSolidAngleWinding,
    /// Coverage-complete Lipschitz interval branch-and-bound on implicit charts.
    IntervalSubdivisionImplicitRay,
    /// 2D Krawczyk interval subdivision on trimmed parametric patches.
    IntervalParametricTrimmedPatch,
    /// Multi-oracle combined cross-examination (mesh + charts + sheaf verdict).
    CombinedCrossExamination,
}

/// Work counters consumed during a cross-examination run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CrossExaminationWork {
    /// Subdivision cells processed.
    pub subdivisions: usize,
    /// `Chart::eval` invocations performed.
    pub chart_evaluations: usize,
    /// Exact `orient2d`/`orient3d` predicate calls performed.
    pub predicate_calls: usize,
    /// Exact escalations (`Stage::Exact`) observed in `orient3d`.
    pub exact_predicate_escalations: usize,
    /// Solid-angle triangle terms evaluated.
    pub solid_angle_terms: usize,
    /// Rays fully processed.
    pub rays_processed: usize,
    /// Winding probes fully processed.
    pub winding_probes_processed: usize,
}

/// Auditable proof of algorithmic and evidential independence from the seam certifier.
#[derive(Debug, Clone, PartialEq)]
pub struct IndependenceAuditRecord {
    /// Stable verifier identifier.
    pub verifier_id: &'static str,
    /// Verifier semantic version.
    pub verifier_version: u32,
    /// Interval arithmetic semantic version (`fs_ivl::INTERVAL_SEMANTICS_VERSION`).
    pub interval_semantics_version: u32,
    /// Angle enclosure semantic version (`fs_ivl::angle::ANGLE_ENCLOSURE_SEMANTICS_VERSION`).
    pub angle_semantics_version: u32,
    /// Primary oracle algorithm family.
    pub algorithm: OracleAlgorithm,
    /// Always `false`: never consumes `SheafComplex::interfaces` samples.
    pub reuses_sheaf_samples: bool,
    /// Always `false`: never consumes `SheafComplex` candidate cells/triples.
    pub reuses_sheaf_candidate_cells: bool,
    /// Always `false`: never consumes `SheafComplex` residual classifications.
    pub reuses_sheaf_residuals: bool,
    /// Admitted source presentation identities.
    pub sources: Vec<SourcePresentationId>,
    /// Admitted work budgets.
    pub budgets_admitted: CrossExaminationBudget,
    /// Consumed work counters.
    pub budgets_consumed: CrossExaminationWork,
    /// Audit seed tag.
    pub audit_seed: u64,
}

/// Complete report returned by every authentic cross-examination entry point.
#[derive(Debug, Clone, PartialEq)]
pub struct CrossExaminationReport {
    /// Typed verdict (`Corroborated`, `Falsified`, or `Unknown`).
    pub verdict: CrossExaminerVerdict,
    /// Certified oriented ray crossings collected during the run.
    pub crossings: Vec<OrientedCrossing>,
    /// Certified interval winding samples collected during the run.
    pub winding_samples: Vec<IntervalWindingSample>,
    /// Evidential independence and budget telemetry record.
    pub independence: IndependenceAuditRecord,
    /// Overall numerical certificate class of the cross-examination evidence.
    pub numerical_certificate: NumericalCertificate,
}

impl CrossExaminationReport {
    /// Emit a deterministic, bounded single-line JSON record capturing source
    /// identities, algorithm, theorem/verdict, exact predicates/intervals,
    /// defects/ambiguities, budgets, seed, and verifier versions.
    #[must_use]
    pub fn to_diagnostic_jsonl(&self) -> String {
        let mut out = String::with_capacity(512);
        let verdict_tag = match &self.verdict {
            CrossExaminerVerdict::Corroborated { .. } => "corroborated",
            CrossExaminerVerdict::Falsified { .. } => "falsified",
            CrossExaminerVerdict::Unknown { .. } => "unknown",
        };
        let theorem_tag = match &self.verdict {
            CrossExaminerVerdict::Corroborated { theorem, .. } => format!("{theorem:?}"),
            _ => "None".to_string(),
        };
        let defect_count = match &self.verdict {
            CrossExaminerVerdict::Falsified { defects, .. } => defects.len(),
            _ => 0,
        };
        let ambiguity_count = match &self.verdict {
            CrossExaminerVerdict::Unknown { ambiguities, .. } => ambiguities.len(),
            _ => 0,
        };
        let _ = write!(
            out,
            "{{\"verifier_id\":\"{}\",\"verifier_version\":{},\"interval_version\":{},\"angle_version\":{},\"algorithm\":\"{:?}\",\"reuses_sheaf_samples\":{},\"reuses_sheaf_candidate_cells\":{},\"reuses_sheaf_residuals\":{},\"audit_seed\":{},\"verdict\":\"{}\",\"theorem\":\"{}\",\"numerical_kind\":\"{:?}\",\"crossings\":{},\"winding_samples\":{},\"defects\":{},\"ambiguities\":{},\"work\":{{\"subdivisions\":{},\"chart_evals\":{},\"predicate_calls\":{},\"exact_escalations\":{},\"solid_angle_terms\":{},\"rays\":{},\"winding_probes\":{}}},\"sources\":[",
            self.independence.verifier_id,
            self.independence.verifier_version,
            self.independence.interval_semantics_version,
            self.independence.angle_semantics_version,
            self.independence.algorithm,
            self.independence.reuses_sheaf_samples,
            self.independence.reuses_sheaf_candidate_cells,
            self.independence.reuses_sheaf_residuals,
            self.independence.audit_seed,
            verdict_tag,
            theorem_tag,
            self.numerical_certificate.kind,
            self.crossings.len(),
            self.winding_samples.len(),
            defect_count,
            ambiguity_count,
            self.independence.budgets_consumed.subdivisions,
            self.independence.budgets_consumed.chart_evaluations,
            self.independence.budgets_consumed.predicate_calls,
            self.independence.budgets_consumed.exact_predicate_escalations,
            self.independence.budgets_consumed.solid_angle_terms,
            self.independence.budgets_consumed.rays_processed,
            self.independence.budgets_consumed.winding_probes_processed,
        );
        for (i, src) in self.independence.sources.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"kind\":\"{:?}\",\"label\":\"{}\",\"fingerprint\":\"{}\"}}",
                src.representation,
                escape_json(&src.label),
                src.fingerprint_hex
            );
        }
        out.push_str("]}");
        out
    }
}

/// Structured refusal errors (invalid inputs, domain violations, or cancellation).
///
/// Notice: geometric ambiguities and budget exhaustion inside valid runs are
/// returned as [`CrossExaminerVerdict::Unknown`], whereas malformed inputs,
/// out-of-domain coordinates, and `Cx` cancellation return `Err(...)` with zero
/// partial publication.
#[derive(Debug, Clone, PartialEq)]
pub enum CrossExamineError {
    /// Input mesh, chart list, patch list, or probe list was empty.
    EmptyGeometry,
    /// No rays or probes were supplied for the requested check.
    EmptyProbes,
    /// Invalid configuration or non-positive budget cap.
    InvalidConfig {
        /// Offending field name.
        field: &'static str,
        /// Reason for refusal.
        reason: &'static str,
    },
    /// A triangle referenced an out-of-bounds vertex index.
    InvalidVertexIndex {
        /// Triangle index.
        triangle: usize,
        /// Out-of-bounds vertex index.
        vertex: usize,
        /// Available vertex count.
        vertex_count: usize,
    },
    /// A coordinate was non-finite or exceeded `CROSS_EXAMINER_MAX_COORDINATE`.
    CoordinateOutOfCertifiedDomain {
        /// Semantic context where the coordinate appeared.
        context: &'static str,
        /// Element index.
        index: usize,
        /// Offending point.
        point: Point3,
    },
    /// A ray segment had identical start and end points (`‖end - start‖ == 0`).
    DegenerateRay {
        /// Ray index.
        ray_index: usize,
    },
    /// A chart returned a non-finite nominal signed distance.
    NonFiniteChartSample {
        /// Chart index.
        chart_index: usize,
        /// Query point.
        point: Point3,
        /// Offending signed distance.
        value: f64,
    },
    /// A parametric patch declared an invalid or inverted UV domain.
    InvalidPatchDomain {
        /// Patch index.
        patch_index: usize,
    },
    /// Domain admission failed.
    Domain(SamplingDomainError),
    /// Cancellation observed via `Cx` — zero partial report published.
    Cancelled {
        /// Stage where cancellation was observed.
        stage: &'static str,
    },
}

impl core::fmt::Display for CrossExamineError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::EmptyGeometry => write!(f, "cross-examination refused: geometry input is empty"),
            Self::EmptyProbes => write!(f, "cross-examination refused: probe list is empty"),
            Self::InvalidConfig { field, reason } => {
                write!(f, "cross-examination refused: invalid {field}: {reason}")
            }
            Self::InvalidVertexIndex {
                triangle,
                vertex,
                vertex_count,
            } => write!(
                f,
                "cross-examination refused: triangle {triangle} references vertex {vertex} >= {vertex_count}"
            ),
            Self::CoordinateOutOfCertifiedDomain {
                context,
                index,
                point,
            } => write!(
                f,
                "cross-examination refused: {context}[{index}] coordinate {point:?} is outside finite certified domain |x| <= {CROSS_EXAMINER_MAX_COORDINATE:e}"
            ),
            Self::DegenerateRay { ray_index } => {
                write!(
                    f,
                    "cross-examination refused: ray {ray_index} has zero length"
                )
            }
            Self::NonFiniteChartSample {
                chart_index,
                point,
                value,
            } => write!(
                f,
                "cross-examination refused: chart {chart_index} returned non-finite sample {value} at {point:?}"
            ),
            Self::InvalidPatchDomain { patch_index } => {
                write!(
                    f,
                    "cross-examination refused: patch {patch_index} declared invalid UV domain"
                )
            }
            Self::Domain(err) => write!(f, "cross-examination refused: domain error: {err}"),
            Self::Cancelled { stage } => {
                write!(f, "cross-examination cancelled at stage {stage}")
            }
        }
    }
}

impl core::error::Error for CrossExamineError {}

impl From<SamplingDomainError> for CrossExamineError {
    fn from(value: SamplingDomainError) -> Self {
        Self::Domain(value)
    }
}

/// Exact combinatorial + self-intersection topology audit of an [`OrientedBoundaryMesh`].
#[derive(Debug, Clone, PartialEq)]
pub struct MeshTopologyAudit {
    /// Total triangles checked.
    pub face_count: usize,
    /// Unique undirected edges observed.
    pub undirected_edge_count: usize,
    /// True iff every face is non-degenerate, every directed edge has a unique
    /// opposite half-edge (`∂₂M = 0`), and no two faces self-intersect.
    pub is_closed_oriented_embedded_manifold: bool,
    /// Localized topological defects discovered.
    pub defects: Vec<DefectWitness>,
}

// ============================================================================
// Public Entry Points
// ============================================================================

/// Audit the combinatorial oriented manifold closure (`∂₂M = 0`), face
/// non-degeneracy, and exact triangle-triangle embeddedness of `mesh`.
///
/// Uses `fs_ivl::triangle::{projection_axis, intersect_indexed}` (exact
/// adaptive Shewchuk predicates).
///
/// # Errors
/// Returns [`CrossExamineError::Cancelled`] on `Cx` cancellation or
/// [`CrossExamineError::InvalidConfig`] on invalid budget.
pub fn audit_mesh_topology(
    mesh: &OrientedBoundaryMesh,
    budget: &CrossExaminationBudget,
    work: &mut CrossExaminationWork,
    cx: &Cx<'_>,
) -> Result<MeshTopologyAudit, CrossExamineError> {
    validate_budget(budget)?;
    let mut defects: Vec<DefectWitness> = Vec::new();
    let mut edge_counts: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    let mut undirected_edges: BTreeSet<(usize, usize)> = BTreeSet::new();

    for (fi, tri) in mesh.triangles.iter().enumerate() {
        if fi & 63 == 0 {
            check_cancel(cx, "mesh-topology-faces")?;
        }
        let coords = mesh.triangle_coords(fi);
        work.predicate_calls = work.predicate_calls.saturating_add(3);
        if projection_axis(&coords).is_none() {
            push_defect(
                &mut defects,
                budget.max_witnesses,
                DefectWitness {
                    kind: DefectKind::DegenerateGeometry,
                    location: triangle_centroid(coords),
                    ray_index: None,
                    parameter_interval: None,
                    offending_entities: vec![fi as u32],
                    measured_winding: None,
                    signed_crossing_sum: None,
                    detail: format!("triangle {fi} has exact zero area under orient2d"),
                },
            );
        }
        let [v0, v1, v2] = tri.vertices;
        for (a, b) in [(v0, v1), (v1, v2), (v2, v0)] {
            edge_counts.entry((a, b)).or_default().push(fi);
            let u = if a < b { (a, b) } else { (b, a) };
            undirected_edges.insert(u);
        }
    }

    for &(u, v) in &undirected_edges {
        check_cancel(cx, "mesh-topology-edges")?;
        let fwd = edge_counts.get(&(u, v)).map_or(&[][..], Vec::as_slice);
        let rev = edge_counts.get(&(v, u)).map_or(&[][..], Vec::as_slice);
        let total = fwd.len() + rev.len();
        let mid = midpoint_of(mesh.vertices[u], mesh.vertices[v]);
        if total == 1 {
            let face = if let Some(&f) = fwd.first() { f } else { rev[0] };
            push_defect(
                &mut defects,
                budget.max_witnesses,
                DefectWitness {
                    kind: DefectKind::MissingSheetOrOpenBoundary,
                    location: mid,
                    ray_index: None,
                    parameter_interval: None,
                    offending_entities: vec![face as u32],
                    measured_winding: None,
                    signed_crossing_sum: None,
                    detail: format!(
                        "unpaired open boundary edge ({u}, {v}) incident only to triangle {face}"
                    ),
                },
            );
        } else if total == 2 && (fwd.len() == 2 || rev.len() == 2) {
            let pair = if fwd.len() == 2 { fwd } else { rev };
            push_defect(
                &mut defects,
                budget.max_witnesses,
                DefectWitness {
                    kind: DefectKind::OrientationReversal,
                    location: mid,
                    ray_index: None,
                    parameter_interval: None,
                    offending_entities: pair.iter().map(|&x| x as u32).collect(),
                    measured_winding: None,
                    signed_crossing_sum: None,
                    detail: format!(
                        "triangles {} and {} share edge ({u}, {v}) with identical orientation (flipped face or non-orientable seam)",
                        pair[0], pair[1]
                    ),
                },
            );
        } else if total > 2 {
            let mut all_faces: Vec<u32> = fwd
                .iter()
                .chain(rev.iter())
                .map(|&x| x as u32)
                .collect();
            all_faces.sort_unstable();
            push_defect(
                &mut defects,
                budget.max_witnesses,
                DefectWitness {
                    kind: DefectKind::NonManifoldBoundary,
                    location: mid,
                    ray_index: None,
                    parameter_interval: None,
                    offending_entities: all_faces,
                    measured_winding: None,
                    signed_crossing_sum: None,
                    detail: format!(
                        "non-manifold edge ({u}, {v}) shared by {total} triangles (fwd={}, rev={})",
                        fwd.len(),
                        rev.len()
                    ),
                },
            );
        }
    }

    // Exact triangle-triangle embeddedness check with O(1) AABB prefilter.
    let face_aabbs: Vec<Aabb> = (0..mesh.triangles.len())
        .map(|i| triangle_aabb(mesh.triangle_coords(i)))
        .collect();
    let mut non_self_intersecting = true;
    'outer: for i in 0..mesh.triangles.len() {
        check_cancel(cx, "mesh-topology-self-intersection")?;
        let coords_i = mesh.triangle_coords(i);
        if projection_axis(&coords_i).is_none() {
            continue;
        }
        let ti = [
            mesh.triangles[i].vertices[0] as u32,
            mesh.triangles[i].vertices[1] as u32,
            mesh.triangles[i].vertices[2] as u32,
        ];
        for j in (i + 1)..mesh.triangles.len() {
            if work.predicate_calls >= budget.max_predicate_calls {
                non_self_intersecting = false;
                break 'outer;
            }
            if !aabbs_overlap(&face_aabbs[i], &face_aabbs[j]) {
                continue;
            }
            let coords_j = mesh.triangle_coords(j);
            if projection_axis(&coords_j).is_none() {
                continue;
            }
            let tj = [
                mesh.triangles[j].vertices[0] as u32,
                mesh.triangles[j].vertices[1] as u32,
                mesh.triangles[j].vertices[2] as u32,
            ];
            work.predicate_calls = work.predicate_calls.saturating_add(6);
            if let Some(kind) = intersect_indexed(ti, tj, &coords_i, &coords_j) {
                non_self_intersecting = false;
                let same_verts = {
                    let mut a = ti;
                    let mut b = tj;
                    a.sort_unstable();
                    b.sort_unstable();
                    a == b
                };
                let defect_kind = if same_verts {
                    DefectKind::CoincidentSheets
                } else {
                    DefectKind::SelfIntersection
                };
                let detail = match kind {
                    IntersectKind::Crossing => {
                        format!("triangles {i} and {j} strictly cross in interior")
                    }
                    IntersectKind::Touching if same_verts => {
                        format!("triangles {i} and {j} form a coincident double sheet")
                    }
                    IntersectKind::Touching => {
                        format!("triangles {i} and {j} overlap or touch beyond shared feature")
                    }
                };
                push_defect(
                    &mut defects,
                    budget.max_witnesses,
                    DefectWitness {
                        kind: defect_kind,
                        location: midpoint_of(
                            triangle_centroid(coords_i),
                            triangle_centroid(coords_j),
                        ),
                        ray_index: None,
                        parameter_interval: None,
                        offending_entities: vec![i as u32, j as u32],
                        measured_winding: None,
                        signed_crossing_sum: None,
                        detail,
                    },
                );
            }
        }
    }

    let is_closed = defects.is_empty() && non_self_intersecting;
    Ok(MeshTopologyAudit {
        face_count: mesh.triangles.len(),
        undirected_edge_count: undirected_edges.len(),
        is_closed_oriented_embedded_manifold: is_closed,
        defects,
    })
}

/// Compute the certified outward-rounded Van Oosterom–Strackee solid-angle
/// winding number `W(query) = (1 / 4π) ∑ Ω_i(query)` for `mesh`.
///
/// Uses only outward-rounded `fs_ivl::Interval` operations, exact `orient3d`
/// sign classification, and series-certified `fs_ivl::angle::atan2_upper_half_plane`
/// (zero `libm::atan2` ULP assumptions).
///
/// # Errors
/// Refuses out-of-domain query coordinates, invalid budget, or `Cx` cancellation.
pub fn compute_interval_winding(
    mesh: &OrientedBoundaryMesh,
    query: Point3,
    budget: &CrossExaminationBudget,
    work: &mut CrossExaminationWork,
    cx: &Cx<'_>,
) -> Result<IntervalWindingSample, CrossExamineError> {
    validate_budget(budget)?;
    validate_point(query, "winding-query", 0)?;

    let q_arr = point_to_array(query);
    let q_ivl = [
        Interval::point(query.x),
        Interval::point(query.y),
        Interval::point(query.z),
    ];
    let mut omega_sum = Interval::point(0.0);
    let mut evaluated = 0usize;

    for (fi, _tri) in mesh.triangles.iter().enumerate() {
        if fi & 63 == 0 {
            check_cancel(cx, "interval-winding")?;
        }
        if work.solid_angle_terms >= budget.max_solid_angle_terms
            || work.predicate_calls >= budget.max_predicate_calls
        {
            return Ok(IntervalWindingSample {
                query,
                enclosure: Interval::WHOLE,
                classification: WindingClassification::Ambiguous,
                faces_evaluated: evaluated,
            });
        }
        let coords = mesh.triangle_coords(fi);
        let (orient_sign, stage) = orient3d_with_stage(coords[0], coords[1], coords[2], q_arr);
        work.predicate_calls = work.predicate_calls.saturating_add(1);
        if stage == Stage::Exact {
            work.exact_predicate_escalations = work.exact_predicate_escalations.saturating_add(1);
        }

        // Exact on-triangle boundary detection when coplanar.
        if orient_sign == Sign::Zero {
            if point_in_triangle_exact(q_arr, &coords, work) {
                return Ok(IntervalWindingSample {
                    query,
                    enclosure: Interval::WHOLE,
                    classification: WindingClassification::OnBoundary { face_index: fi },
                    faces_evaluated: evaluated + 1,
                });
            }
            // Coplanar strictly outside triangle: exact solid angle is 0!
            evaluated += 1;
            work.solid_angle_terms = work.solid_angle_terms.saturating_add(1);
            continue;
        }

        let u = [
            Interval::point(coords[0][0]) - q_ivl[0],
            Interval::point(coords[0][1]) - q_ivl[1],
            Interval::point(coords[0][2]) - q_ivl[2],
        ];
        let v = [
            Interval::point(coords[1][0]) - q_ivl[0],
            Interval::point(coords[1][1]) - q_ivl[1],
            Interval::point(coords[1][2]) - q_ivl[2],
        ];
        let w = [
            Interval::point(coords[2][0]) - q_ivl[0],
            Interval::point(coords[2][1]) - q_ivl[1],
            Interval::point(coords[2][2]) - q_ivl[2],
        ];

        let nu = ivl_norm3(u);
        let nv = ivl_norm3(v);
        let nw = ivl_norm3(w);
        if nu.lo() <= 0.0 || nv.lo() <= 0.0 || nw.lo() <= 0.0 {
            return Ok(IntervalWindingSample {
                query,
                enclosure: Interval::WHOLE,
                classification: WindingClassification::OnBoundary { face_index: fi },
                faces_evaluated: evaluated + 1,
            });
        }

        // det(u, v, w) = u · (v × w). Exact sign is `orient_sign` (Positive ⇒ det > 0).
        let det_raw = ivl_dot(u, ivl_cross(v, w));
        let den = nu * nv * nw
            + ivl_dot(u, v) * nw
            + ivl_dot(v, w) * nu
            + ivl_dot(w, u) * nv;

        let omega_i = match orient_sign {
            Sign::Positive => {
                // Exact sign proves det > 0, so clamp lower endpoint to >= 0.
                let num_pos = Interval::new(det_raw.lo().max(0.0), det_raw.hi().max(0.0));
                match atan2_upper_half_plane(num_pos, den) {
                    Some(half_angle) => Interval::point(2.0) * half_angle,
                    None => {
                        return Ok(IntervalWindingSample {
                            query,
                            enclosure: Interval::WHOLE,
                            classification: WindingClassification::Ambiguous,
                            faces_evaluated: evaluated + 1,
                        });
                    }
                }
            }
            Sign::Negative => {
                // Exact sign proves det < 0, so `-det > 0`.
                let neg_det = -det_raw;
                let num_pos = Interval::new(neg_det.lo().max(0.0), neg_det.hi().max(0.0));
                match atan2_upper_half_plane(num_pos, den) {
                    Some(half_angle) => -(Interval::point(2.0) * half_angle),
                    None => {
                        return Ok(IntervalWindingSample {
                            query,
                            enclosure: Interval::WHOLE,
                            classification: WindingClassification::Ambiguous,
                            faces_evaluated: evaluated + 1,
                        });
                    }
                }
            }
            Sign::Zero => Interval::point(0.0),
        };

        omega_sum = omega_sum + omega_i;
        evaluated += 1;
        work.solid_angle_terms = work.solid_angle_terms.saturating_add(1);
    }

    let four_pi = Interval::point(4.0) * pi_interval();
    let winding = omega_sum / four_pi;
    let classification = classify_winding_interval(winding);
    work.winding_probes_processed = work.winding_probes_processed.saturating_add(1);

    Ok(IntervalWindingSample {
        query,
        enclosure: winding,
        classification,
        faces_evaluated: evaluated,
    })
}

/// Cross-examine an [`OrientedBoundaryMesh`] using exact Shewchuk `orient3d`
/// oriented ray-triangle intersections (and optional combinatorial topology audit).
///
/// Detects:
/// - local or global orientation reversals (non-zero signed crossing sum on
///   outside-to-outside rays, or first exterior crossing `Exiting` instead of `Entering`),
/// - missing faces / open boundaries (unbalanced signed crossing sum, or
///   unpaired half-edge),
/// - coincident overlapping sheets (faces with overlapping ray parameter
///   enclosures along a ray, even if opposite orientations cancel in net sum!),
/// - multi-material side mismatches along consecutive ray segments,
/// - grazing/edge/vertex/coplanar ray hits honestly classified as `Unknown`.
///
/// # Errors
/// Returns [`CrossExamineError`] on invalid inputs, degenerate rays, or cancellation.
pub fn cross_examine_mesh_rays(
    mesh: &OrientedBoundaryMesh,
    rays: &[RaySegment],
    cfg: &CrossExaminationConfig,
    cx: &Cx<'_>,
) -> Result<CrossExaminationReport, CrossExamineError> {
    validate_config(cfg)?;
    if rays.is_empty() {
        return Err(CrossExamineError::EmptyProbes);
    }
    validate_rays(rays)?;

    let domain = resolve_domain_with_rays(mesh.bounds(), rays, cfg.domain_clip)?;
    let mut work = CrossExaminationWork::default();
    let mut defects: Vec<DefectWitness> = Vec::new();
    let mut ambiguities: Vec<AmbiguityWitness> = Vec::new();
    let mut all_crossings: Vec<OrientedCrossing> = Vec::new();

    let topo = if cfg.verify_mesh_topology {
        let audit = audit_mesh_topology(mesh, &cfg.budget, &mut work, cx)?;
        for d in &audit.defects {
            push_defect(&mut defects, cfg.budget.max_witnesses, d.clone());
        }
        Some(audit)
    } else {
        None
    };

    let face_aabbs: Vec<Aabb> = (0..mesh.triangles.len())
        .map(|i| triangle_aabb(mesh.triangle_coords(i)))
        .collect();

    for (ri, &ray) in rays.iter().enumerate() {
        check_cancel(cx, "mesh-ray-loop")?;
        let ray_box = Aabb::new(ray.start, ray.end);
        let mut ray_crossings: Vec<OrientedCrossing> = Vec::new();
        let mut ray_ambiguous = false;

        if ray.endpoints_outside && (mesh.bounds().contains(ray.start) || mesh.bounds().contains(ray.end))
        {
            // Verify endpoints truly lie outside via certified interval winding.
            for (label, ep) in [("start", ray.start), ("end", ray.end)] {
                if mesh.bounds().contains(ep) {
                    let w = compute_interval_winding(mesh, ep, &cfg.budget, &mut work, cx)?;
                    match w.classification {
                        WindingClassification::CertifiedInteger(0) => {}
                        WindingClassification::CertifiedInteger(k) => {
                            push_defect(
                                &mut defects,
                                cfg.budget.max_witnesses,
                                DefectWitness {
                                    kind: DefectKind::ChartSignContradiction,
                                    location: ep,
                                    ray_index: Some(ri),
                                    parameter_interval: None,
                                    offending_entities: Vec::new(),
                                    measured_winding: Some(w.enclosure),
                                    signed_crossing_sum: None,
                                    detail: format!(
                                        "ray {ri} {label} declared outside but certified winding is {k}"
                                    ),
                                },
                            );
                        }
                        WindingClassification::ProvenNonInteger { .. } => {
                            push_defect(
                                &mut defects,
                                cfg.budget.max_witnesses,
                                DefectWitness {
                                    kind: DefectKind::MissingSheetOrOpenBoundary,
                                    location: ep,
                                    ray_index: Some(ri),
                                    parameter_interval: None,
                                    offending_entities: Vec::new(),
                                    measured_winding: Some(w.enclosure),
                                    signed_crossing_sum: None,
                                    detail: format!(
                                        "ray {ri} {label} has provably non-integer winding {:?}",
                                        w.enclosure
                                    ),
                                },
                            );
                        }
                        WindingClassification::OnBoundary { face_index } => {
                            ray_ambiguous = true;
                            push_ambiguity(
                                &mut ambiguities,
                                cfg.budget.max_witnesses,
                                AmbiguityWitness {
                                    reason: AmbiguityReason::EndpointOnBoundary,
                                    location: ep,
                                    ray_index: Some(ri),
                                    parameter_interval: Some(Interval::point(if label == "start" {
                                        0.0
                                    } else {
                                        1.0
                                    })),
                                    entities: vec![face_index as u32],
                                    detail: format!(
                                        "ray {ri} {label} endpoint lies exactly on triangle {face_index}"
                                    ),
                                },
                            );
                        }
                        WindingClassification::Ambiguous => {
                            ray_ambiguous = true;
                            push_ambiguity(
                                &mut ambiguities,
                                cfg.budget.max_witnesses,
                                AmbiguityWitness {
                                    reason: AmbiguityReason::WindingStraddlesBoundaryOrInteger,
                                    location: ep,
                                    ray_index: Some(ri),
                                    parameter_interval: None,
                                    entities: Vec::new(),
                                    detail: format!(
                                        "ray {ri} {label} endpoint outside status ambiguous"
                                    ),
                                },
                            );
                        }
                    }
                }
            }
        }

        for (fi, tri) in mesh.triangles.iter().enumerate() {
            if fi & 127 == 0 {
                check_cancel(cx, "mesh-ray-triangles")?;
            }
            if work.predicate_calls >= cfg.budget.max_predicate_calls {
                ray_ambiguous = true;
                push_ambiguity(
                    &mut ambiguities,
                    cfg.budget.max_witnesses,
                    AmbiguityWitness {
                        reason: AmbiguityReason::BudgetExhausted,
                        location: midpoint_of(ray.start, ray.end),
                        ray_index: Some(ri),
                        parameter_interval: Some(Interval::new(0.0, 1.0)),
                        entities: vec![fi as u32],
                        detail: "exact predicate budget exhausted during mesh ray trace".to_string(),
                    },
                );
                break;
            }
            if !aabbs_overlap(&ray_box, &face_aabbs[fi]) {
                continue;
            }
            let coords = mesh.triangle_coords(fi);
            match exact_ray_triangle_crossing(ri, fi, tri, &coords, ray, &mut work) {
                RayTriOutcome::Miss => {}
                RayTriOutcome::Transverse(crossing) => ray_crossings.push(crossing),
                RayTriOutcome::Ambiguous(amb) => {
                    ray_ambiguous = true;
                    push_ambiguity(&mut ambiguities, cfg.budget.max_witnesses, amb);
                }
                RayTriOutcome::Degenerate(def) => {
                    push_defect(&mut defects, cfg.budget.max_witnesses, def);
                }
            }
        }

        // Canonical deterministic ordering by t_interval midpoint, then entity index.
        ray_crossings.sort_by(|a, b| {
            a.t_interval
                .midpoint()
                .total_cmp(&b.t_interval.midpoint())
                .then_with(|| a.entity_index.cmp(&b.entity_index))
        });

        // Coincident sheet check: overlapping parameter enclosures on distinct faces!
        for idx in 0..ray_crossings.len() {
            for jdx in (idx + 1)..ray_crossings.len() {
                if ray_crossings[idx]
                    .t_interval
                    .intersect(ray_crossings[jdx].t_interval)
                    .is_some()
                {
                    let a = &ray_crossings[idx];
                    let b = &ray_crossings[jdx];
                    push_defect(
                        &mut defects,
                        cfg.budget.max_witnesses,
                        DefectWitness {
                            kind: DefectKind::CoincidentSheets,
                            location: a.point,
                            ray_index: Some(ri),
                            parameter_interval: Some(a.t_interval.hull(b.t_interval)),
                            offending_entities: vec![a.entity_index, b.entity_index],
                            measured_winding: None,
                            signed_crossing_sum: Some(
                                a.orientation.signed_contribution()
                                    + b.orientation.signed_contribution(),
                            ),
                            detail: format!(
                                "ray {ri} hit coincident sheets (triangles {} and {}) at overlapping parameter intervals {:?} and {:?}",
                                a.entity_index, b.entity_index, a.t_interval, b.t_interval
                            ),
                        },
                    );
                }
            }
        }

        // Only evaluate closed-ray invariants when this ray had no grazing/edge ambiguity.
        if !ray_ambiguous {
            check_ray_sequence_invariants(
                ri,
                ray,
                &ray_crossings,
                cfg.check_material_sides,
                &cfg.budget,
                &mut defects,
            );
        }

        all_crossings.extend(ray_crossings);
        work.rays_processed = work.rays_processed.saturating_add(1);
    }

    let local_to_global = match topo {
        Some(ref audit) if audit.is_closed_oriented_embedded_manifold && defects.is_empty() && ambiguities.is_empty() => {
            LocalToGlobalTheoremStatus::ProvedGlobalPolyhedralBoundary {
                face_count: audit.face_count,
                undirected_edge_count: audit.undirected_edge_count,
            }
        }
        _ => LocalToGlobalTheoremStatus::ProvedOnAdmittedProbeSetOnly {
            rays_certified: work.rays_processed,
            winding_probes_certified: work.winding_probes_processed,
        },
    };

    let theorem = match local_to_global {
        LocalToGlobalTheoremStatus::ProvedGlobalPolyhedralBoundary { .. } => {
            CrossExaminationTheorem::ClosedOrientedPolyhedralJordanBrouwer
        }
        _ => CrossExaminationTheorem::ExactPredicateOrientedRaySlice,
    };

    let (verdict, numerical_certificate) = finalize_verdict(
        defects,
        ambiguities,
        theorem,
        local_to_global,
        domain,
        NumericalCertificate::exact(0.0),
    );

    Ok(CrossExaminationReport {
        verdict,
        crossings: all_crossings,
        winding_samples: Vec::new(),
        independence: build_independence(
            OracleAlgorithm::ExactPredicateRayIntersection,
            vec![mesh.source_id().clone()],
            cfg,
            work,
        ),
        numerical_certificate,
    })
}

/// Cross-examine an [`OrientedBoundaryMesh`] at explicit [`WindingProbe`]
/// points using certified outward-rounded interval solid angles.
///
/// # Errors
/// Returns [`CrossExamineError`] on invalid inputs or `Cx` cancellation.
pub fn cross_examine_mesh_winding(
    mesh: &OrientedBoundaryMesh,
    probes: &[WindingProbe],
    cfg: &CrossExaminationConfig,
    cx: &Cx<'_>,
) -> Result<CrossExaminationReport, CrossExamineError> {
    validate_config(cfg)?;
    if probes.is_empty() {
        return Err(CrossExamineError::EmptyProbes);
    }
    let mut probe_box = mesh.bounds();
    for (pi, p) in probes.iter().enumerate() {
        validate_point(p.point, "winding-probe", pi)?;
        probe_box = probe_box.union(&Aabb::new(p.point, p.point));
    }
    let domain = resolve_finite_domain(probe_box, cfg.domain_clip)?;
    let mut work = CrossExaminationWork::default();
    let mut defects: Vec<DefectWitness> = Vec::new();
    let mut ambiguities: Vec<AmbiguityWitness> = Vec::new();
    let mut samples: Vec<IntervalWindingSample> = Vec::with_capacity(probes.len());
    let mut max_half_width = 0.0_f64;

    if cfg.verify_mesh_topology {
        let audit = audit_mesh_topology(mesh, &cfg.budget, &mut work, cx)?;
        for d in audit.defects {
            push_defect(&mut defects, cfg.budget.max_witnesses, d);
        }
    }

    for (pi, &probe) in probes.iter().enumerate() {
        check_cancel(cx, "mesh-winding-probes")?;
        let sample = compute_interval_winding(mesh, probe.point, &cfg.budget, &mut work, cx)?;
        if sample.enclosure.lo().is_finite() && sample.enclosure.hi().is_finite() {
            max_half_width = max_half_width.max(sample.enclosure.rad());
        }
        evaluate_winding_probe(
            pi,
            probe,
            sample,
            &cfg.budget,
            &mut defects,
            &mut ambiguities,
        );
        samples.push(sample);
    }

    let local_to_global = LocalToGlobalTheoremStatus::ProvedOnAdmittedProbeSetOnly {
        rays_certified: 0,
        winding_probes_certified: work.winding_probes_processed,
    };
    let cert = if max_half_width.is_finite() {
        NumericalCertificate::enclosure(-max_half_width, max_half_width)
    } else {
        NumericalCertificate::no_claim()
    };
    let (verdict, numerical_certificate) = finalize_verdict(
        defects,
        ambiguities,
        CrossExaminationTheorem::IntervalSolidAngleWindingPointwise,
        local_to_global,
        domain,
        cert,
    );

    Ok(CrossExaminationReport {
        verdict,
        crossings: Vec::new(),
        winding_samples: samples,
        independence: build_independence(
            OracleAlgorithm::IntervalSolidAngleWinding,
            vec![mesh.source_id().clone()],
            cfg,
            work,
        ),
        numerical_certificate,
    })
}

/// Cross-examine one or more implicit [`Chart`] presentations along directed
/// rays using coverage-complete Lipschitz interval branch-and-bound subdivision
/// and [`Chart::trace_normal_neighborhood`] monotonicity certificates.
///
/// Unlike [`crate::validate_outside_ray_samples`]:
/// - Charts without [`TraceStepClaim::ExactDistance`] or
///   [`TraceStepClaim::LipschitzImplicit`], or with non-rigorous sample
///   certificates (`Estimate` / `NoClaim`), are never promoted — they yield
///   `Unknown` (`UnprovenChartAuthority`).
/// - Grazing / even-multiplicity tangent rays cannot be pruned by interval
///   arithmetic and are honestly trapped as `Unknown`
///   (`EvenMultiplicityCandidate` / `GrazingOrTangent`) rather than silently
///   reported as `0` crossings!
/// - Multi-chart agreement is checked directly on certified crossing intervals
///   and orientations along every ray!
///
/// # Errors
/// Returns [`CrossExamineError`] on invalid inputs, non-finite chart output,
/// or `Cx` cancellation.
pub fn cross_examine_chart_rays(
    charts: &[&dyn Chart],
    rays: &[RaySegment],
    cfg: &CrossExaminationConfig,
    cx: &Cx<'_>,
) -> Result<CrossExaminationReport, CrossExamineError> {
    validate_config(cfg)?;
    if charts.is_empty() {
        return Err(CrossExamineError::EmptyGeometry);
    }
    if rays.is_empty() {
        return Err(CrossExamineError::EmptyProbes);
    }
    validate_rays(rays)?;

    let mut union_support = charts[0].support();
    for ch in &charts[1..] {
        union_support = union_support.union(&ch.support());
    }
    let domain = resolve_domain_with_rays(union_support, rays, cfg.domain_clip)?;
    let mut work = CrossExaminationWork::default();
    let mut defects: Vec<DefectWitness> = Vec::new();
    let mut ambiguities: Vec<AmbiguityWitness> = Vec::new();
    let mut all_crossings: Vec<OrientedCrossing> = Vec::new();
    let mut max_t_rad = 0.0_f64;

    let sources: Vec<SourcePresentationId> = charts
        .iter()
        .enumerate()
        .map(|(i, c)| fingerprint_chart(i, *c))
        .collect();

    for (ri, &ray) in rays.iter().enumerate() {
        check_cancel(cx, "chart-ray-loop")?;
        let mut per_chart_crossings: Vec<Vec<OrientedCrossing>> = Vec::with_capacity(charts.len());
        let mut per_chart_clean: Vec<bool> = Vec::with_capacity(charts.len());

        for (ci, &chart) in charts.iter().enumerate() {
            let mut chart_crossings = Vec::new();
            let mut chart_clean = true;
            let claim = chart.trace_step_claim();
            if claim == TraceStepClaim::NoClaim {
                chart_clean = false;
                push_ambiguity(
                    &mut ambiguities,
                    cfg.budget.max_witnesses,
                    AmbiguityWitness {
                        reason: AmbiguityReason::UnprovenChartAuthority,
                        location: midpoint_of(ray.start, ray.end),
                        ray_index: Some(ri),
                        parameter_interval: Some(Interval::new(0.0, 1.0)),
                        entities: vec![ci as u32],
                        detail: format!(
                            "chart {ci} ('{}') declares TraceStepClaim::NoClaim; interval root certification refused",
                            chart.name()
                        ),
                    },
                );
                per_chart_crossings.push(chart_crossings);
                per_chart_clean.push(chart_clean);
                continue;
            }

            // If ray declared outside-to-outside, verify both endpoints are rigorously outside.
            if ray.endpoints_outside {
                for (label, ep, t_ep) in [("start", ray.start, 0.0), ("end", ray.end, 1.0)] {
                    let s = eval_chart_checked(ci, chart, ep, &mut work, cx)?;
                    let encl = rigorous_trace_interval(chart, ep, &s, cx);
                    match encl {
                        Some(iv) if iv.lo() > 0.0 => {}
                        Some(iv) if iv.hi() < 0.0 => {
                            push_defect(
                                &mut defects,
                                cfg.budget.max_witnesses,
                                DefectWitness {
                                    kind: DefectKind::ChartSignContradiction,
                                    location: ep,
                                    ray_index: Some(ri),
                                    parameter_interval: Some(Interval::point(t_ep)),
                                    offending_entities: vec![ci as u32],
                                    measured_winding: None,
                                    signed_crossing_sum: None,
                                    detail: format!(
                                        "ray {ri} {label} declared outside but chart {ci} rigorously places it inside ({:?})",
                                        iv
                                    ),
                                },
                            );
                        }
                        Some(_) => {
                            chart_clean = false;
                            push_ambiguity(
                                &mut ambiguities,
                                cfg.budget.max_witnesses,
                                AmbiguityWitness {
                                    reason: AmbiguityReason::EndpointOnBoundary,
                                    location: ep,
                                    ray_index: Some(ri),
                                    parameter_interval: Some(Interval::point(t_ep)),
                                    entities: vec![ci as u32],
                                    detail: format!(
                                        "ray {ri} {label} endpoint enclosure straddles zero on chart {ci}"
                                    ),
                                },
                            );
                        }
                        None => {
                            chart_clean = false;
                            push_ambiguity(
                                &mut ambiguities,
                                cfg.budget.max_witnesses,
                                AmbiguityWitness {
                                    reason: AmbiguityReason::UnprovenChartAuthority,
                                    location: ep,
                                    ray_index: Some(ri),
                                    parameter_interval: Some(Interval::point(t_ep)),
                                    entities: vec![ci as u32],
                                    detail: format!(
                                        "chart {ci} lacks rigorous enclosure at ray {ri} {label} endpoint"
                                    ),
                                },
                            );
                        }
                    }
                }
            }

            subdivide_chart_ray(
                ri,
                ci,
                chart,
                ray,
                &cfg.budget,
                &mut work,
                &mut chart_crossings,
                &mut ambiguities,
                &mut chart_clean,
                cx,
            )?;

            chart_crossings.sort_by(|a, b| a.t_interval.lo().total_cmp(&b.t_interval.lo()));
            for c in &chart_crossings {
                max_t_rad = max_t_rad.max(c.t_interval.rad());
            }
            if chart_clean {
                check_ray_sequence_invariants(
                    ri,
                    ray,
                    &chart_crossings,
                    false,
                    &cfg.budget,
                    &mut defects,
                );
            }
            all_crossings.extend(chart_crossings.iter().cloned());
            per_chart_crossings.push(chart_crossings);
            per_chart_clean.push(chart_clean);
        }

        // Cross-check agreement between every pair of cleanly resolved charts on this ray!
        for a in 0..charts.len() {
            if !per_chart_clean[a] {
                continue;
            }
            for b in (a + 1)..charts.len() {
                if !per_chart_clean[b] {
                    continue;
                }
                compare_crossing_lists(
                    ri,
                    ray,
                    a as u32,
                    &per_chart_crossings[a],
                    b as u32,
                    &per_chart_crossings[b],
                    cfg.representation_agreement_tol_t,
                    &cfg.budget,
                    &mut defects,
                );
            }
        }
        work.rays_processed = work.rays_processed.saturating_add(1);
    }

    let local_to_global = LocalToGlobalTheoremStatus::ProvedOnAdmittedProbeSetOnly {
        rays_certified: work.rays_processed,
        winding_probes_certified: 0,
    };
    let cert = NumericalCertificate::enclosure(-max_t_rad, max_t_rad);
    let (verdict, numerical_certificate) = finalize_verdict(
        defects,
        ambiguities,
        CrossExaminationTheorem::ChartIntervalSubdivisionRaySlice,
        local_to_global,
        domain,
        cert,
    );

    Ok(CrossExaminationReport {
        verdict,
        crossings: all_crossings,
        winding_samples: Vec::new(),
        independence: build_independence(
            OracleAlgorithm::IntervalSubdivisionImplicitRay,
            sources,
            cfg,
            work,
        ),
        numerical_certificate,
    })
}

/// Cross-examine an assembly of trimmed parametric surface patches along
/// directed rays using 2D Krawczyk interval Newton + branch-and-bound subdivision.
///
/// Catches orientation-flipped patches, trim-sliver leaks (unbalanced crossings
/// on outside-to-outside rays), coincident overlapping patches, and
/// multi-material mismatches, while honestly reporting grazing tangencies,
/// trim-curve hits, and singular Jacobians as `Unknown`.
///
/// # Errors
/// Returns [`CrossExamineError`] on empty inputs, invalid UV domain, degenerate
/// rays, or `Cx` cancellation.
pub fn cross_examine_trimmed_patches(
    patches: &[&dyn OrientedSurfacePatch],
    rays: &[RaySegment],
    cfg: &CrossExaminationConfig,
    cx: &Cx<'_>,
) -> Result<CrossExaminationReport, CrossExamineError> {
    validate_config(cfg)?;
    if patches.is_empty() {
        return Err(CrossExamineError::EmptyGeometry);
    }
    if rays.is_empty() {
        return Err(CrossExamineError::EmptyProbes);
    }
    validate_rays(rays)?;

    let mut work = CrossExaminationWork::default();
    let mut defects: Vec<DefectWitness> = Vec::new();
    let mut ambiguities: Vec<AmbiguityWitness> = Vec::new();
    let mut all_crossings: Vec<OrientedCrossing> = Vec::new();
    let mut max_t_rad = 0.0_f64;

    let mut patch_bounds = Aabb::new(rays[0].start, rays[0].end);
    let mut sources = Vec::with_capacity(patches.len());
    for (pi, &patch) in patches.iter().enumerate() {
        let (u_dom, v_dom) = patch.domain_uv();
        if !u_dom[0].is_finite()
            || !u_dom[1].is_finite()
            || !v_dom[0].is_finite()
            || !v_dom[1].is_finite()
            || u_dom[0] >= u_dom[1]
            || v_dom[0] >= v_dom[1]
        {
            return Err(CrossExamineError::InvalidPatchDomain { patch_index: pi });
        }
        let encl = patch.eval_box(
            Interval::new(u_dom[0], u_dom[1]),
            Interval::new(v_dom[0], v_dom[1]),
            cx,
        )?;
        let b = Aabb::new(
            Point3::new(encl.position[0].lo(), encl.position[1].lo(), encl.position[2].lo()),
            Point3::new(encl.position[0].hi(), encl.position[1].hi(), encl.position[2].hi()),
        );
        patch_bounds = patch_bounds.union(&b);
        sources.push(patch.source_id());
    }
    let domain = resolve_domain_with_rays(patch_bounds, rays, cfg.domain_clip)?;

    for (ri, &ray) in rays.iter().enumerate() {
        check_cancel(cx, "trimmed-patch-ray-loop")?;
        let mut ray_crossings = Vec::new();
        let mut ray_ambiguous = false;

        for (pi, &patch) in patches.iter().enumerate() {
            intersect_trimmed_patch_ray(
                ri,
                pi,
                patch,
                ray,
                &cfg.budget,
                &mut work,
                &mut ray_crossings,
                &mut ambiguities,
                &mut ray_ambiguous,
                cx,
            )?;
        }

        ray_crossings.sort_by(|a, b| {
            a.t_interval
                .midpoint()
                .total_cmp(&b.t_interval.midpoint())
                .then_with(|| a.entity_index.cmp(&b.entity_index))
        });
        for c in &ray_crossings {
            max_t_rad = max_t_rad.max(c.t_interval.rad());
        }

        // Overlapping parameter enclosures across distinct patches ⇒ coincident sheets!
        for idx in 0..ray_crossings.len() {
            for jdx in (idx + 1)..ray_crossings.len() {
                if ray_crossings[idx]
                    .t_interval
                    .intersect(ray_crossings[jdx].t_interval)
                    .is_some()
                {
                    let a = &ray_crossings[idx];
                    let b = &ray_crossings[jdx];
                    push_defect(
                        &mut defects,
                        cfg.budget.max_witnesses,
                        DefectWitness {
                            kind: DefectKind::CoincidentSheets,
                            location: a.point,
                            ray_index: Some(ri),
                            parameter_interval: Some(a.t_interval.hull(b.t_interval)),
                            offending_entities: vec![a.entity_index, b.entity_index],
                            measured_winding: None,
                            signed_crossing_sum: Some(
                                a.orientation.signed_contribution()
                                    + b.orientation.signed_contribution(),
                            ),
                            detail: format!(
                                "ray {ri} intersected coincident trimmed patches {} and {}",
                                a.entity_index, b.entity_index
                            ),
                        },
                    );
                }
            }
        }

        if !ray_ambiguous {
            let before = defects.len();
            check_ray_sequence_invariants(
                ri,
                ray,
                &ray_crossings,
                cfg.check_material_sides,
                &cfg.budget,
                &mut defects,
            );
            // Upgrade unbalanced outside-to-outside ray crossing on a trimmed patch
            // assembly to `TrimSliverOrGap` when `ray_crossings.len() % 2 == 1`
            // (a ray entered or exited through a trim sliver!).
            if ray.endpoints_outside && ray_crossings.len() % 2 == 1 {
                for d in &mut defects[before..] {
                    if d.kind == DefectKind::MissingSheetOrOpenBoundary {
                        d.kind = DefectKind::TrimSliverOrGap;
                    }
                }
            }
        }

        all_crossings.extend(ray_crossings);
        work.rays_processed = work.rays_processed.saturating_add(1);
    }

    let local_to_global = LocalToGlobalTheoremStatus::ProvedOnAdmittedProbeSetOnly {
        rays_certified: work.rays_processed,
        winding_probes_certified: 0,
    };
    let cert = NumericalCertificate::enclosure(-max_t_rad, max_t_rad);
    let (verdict, numerical_certificate) = finalize_verdict(
        defects,
        ambiguities,
        CrossExaminationTheorem::TrimmedPatchIntervalRaySlice,
        local_to_global,
        domain,
        cert,
    );

    Ok(CrossExaminationReport {
        verdict,
        crossings: all_crossings,
        winding_samples: Vec::new(),
        independence: build_independence(
            OracleAlgorithm::IntervalParametricTrimmedPatch,
            sources,
            cfg,
            work,
        ),
        numerical_certificate,
    })
}

/// Evidentially independent cross-examination of a [`SheafVerdict`] using
/// admitted source geometry (`charts`, optional `reference_mesh`, optional
/// `trimmed_patches`) and independent rays and winding probes.
///
/// **Evidential independence guarantee:** this function takes ONLY the verdict
/// being audited and the admitted geometric sources — it NEVER inspects
/// `SheafComplex::interfaces`, `SheafComplex::samples`, `SheafComplex::triples`,
/// or any sheaf residual.
///
/// If `sheaf_verdict` is `SheafVerdict::Pass { .. }` and any independent oracle
/// proves a defect (orientation reversal, missing sheet, coincident sheet,
/// chart-vs-mesh disagreement, chart sign contradiction with certified winding,
/// etc.), the verdict is [`CrossExaminerVerdict::Falsified`] with a
/// [`DefectKind::SheafPassContradicted`] witness alongside the underlying
/// localized defect witness(es).
///
/// # Errors
/// Returns [`CrossExamineError`] on empty geometry/probes, invalid config, or
/// `Cx` cancellation.
pub fn cross_examine_sheaf_certificate(
    sheaf_verdict: &SheafVerdict,
    charts: &[&dyn Chart],
    reference_mesh: Option<&OrientedBoundaryMesh>,
    trimmed_patches: &[&dyn OrientedSurfacePatch],
    rays: &[RaySegment],
    winding_probes: &[WindingProbe],
    cfg: &CrossExaminationConfig,
    cx: &Cx<'_>,
) -> Result<CrossExaminationReport, CrossExamineError> {
    validate_config(cfg)?;
    if charts.is_empty() && reference_mesh.is_none() && trimmed_patches.is_empty() {
        return Err(CrossExamineError::EmptyGeometry);
    }
    if rays.is_empty() && winding_probes.is_empty() {
        return Err(CrossExamineError::EmptyProbes);
    }
    validate_rays(rays)?;
    for (pi, p) in winding_probes.iter().enumerate() {
        validate_point(p.point, "sheaf-winding-probe", pi)?;
    }

    let mut sources: Vec<SourcePresentationId> = Vec::new();
    sources.push(fingerprint_sheaf_verdict(sheaf_verdict));

    let mut combined_work = CrossExaminationWork::default();
    let mut defects: Vec<DefectWitness> = Vec::new();
    let mut ambiguities: Vec<AmbiguityWitness> = Vec::new();
    let mut crossings: Vec<OrientedCrossing> = Vec::new();
    let mut winding_samples: Vec<IntervalWindingSample> = Vec::new();
    let mut presentations_checked = 0usize;
    let mut domain_box: Option<Aabb> = None;

    let mut mesh_ray_crossings: Option<Vec<OrientedCrossing>> = None;
    let mut mesh_rays_clean = false;

    if let Some(mesh) = reference_mesh {
        presentations_checked += 1;
        sources.push(mesh.source_id().clone());
        domain_box = Some(match domain_box {
            Some(b) => b.union(&mesh.bounds()),
            None => mesh.bounds(),
        });
        if !rays.is_empty() {
            let mr = cross_examine_mesh_rays(mesh, rays, cfg, cx)?;
            accumulate_work(&mut combined_work, mr.independence.budgets_consumed);
            match mr.verdict {
                CrossExaminerVerdict::Corroborated { .. } => {
                    mesh_rays_clean = true;
                }
                CrossExaminerVerdict::Falsified { defects: ds, .. } => {
                    for d in ds {
                        push_defect(&mut defects, cfg.budget.max_witnesses, d);
                    }
                }
                CrossExaminerVerdict::Unknown {
                    ambiguities: ambs, ..
                } => {
                    for a in ambs {
                        push_ambiguity(&mut ambiguities, cfg.budget.max_witnesses, a);
                    }
                }
            }
            mesh_ray_crossings = Some(mr.crossings.clone());
            crossings.extend(mr.crossings);
        }
        if !winding_probes.is_empty() {
            // Avoid double-running mesh topology audit if rays already ran it.
            let mut w_cfg = cfg.clone();
            if !rays.is_empty() {
                w_cfg.verify_mesh_topology = false;
            }
            let mw = cross_examine_mesh_winding(mesh, winding_probes, &w_cfg, cx)?;
            accumulate_work(&mut combined_work, mw.independence.budgets_consumed);
            match mw.verdict {
                CrossExaminerVerdict::Corroborated { .. } => {}
                CrossExaminerVerdict::Falsified { defects: ds, .. } => {
                    for d in ds {
                        push_defect(&mut defects, cfg.budget.max_witnesses, d);
                    }
                }
                CrossExaminerVerdict::Unknown {
                    ambiguities: ambs, ..
                } => {
                    for a in ambs {
                        push_ambiguity(&mut ambiguities, cfg.budget.max_witnesses, a);
                    }
                }
            }
            // Cross-check certified winding against every admitted Chart at every winding probe!
            for sample in &mw.winding_samples {
                if let WindingClassification::CertifiedInteger(w_int) = sample.classification {
                    for (ci, &chart) in charts.iter().enumerate() {
                        let cs = eval_chart_checked(ci, chart, sample.query, &mut combined_work, cx)?;
                        if let Some(iv) = rigorous_trace_interval(chart, sample.query, &cs, cx) {
                            let chart_inside = iv.hi() < 0.0;
                            let chart_outside = iv.lo() > 0.0;
                            if w_int == 1 && chart_outside {
                                push_defect(
                                    &mut defects,
                                    cfg.budget.max_witnesses,
                                    DefectWitness {
                                        kind: DefectKind::ChartSignContradiction,
                                        location: sample.query,
                                        ray_index: None,
                                        parameter_interval: None,
                                        offending_entities: vec![ci as u32],
                                        measured_winding: Some(sample.enclosure),
                                        signed_crossing_sum: None,
                                        detail: format!(
                                            "certified mesh winding is +1 (inside) at {:?} but chart {ci} rigorously reports outside ({:?})",
                                            sample.query, iv
                                        ),
                                    },
                                );
                            } else if w_int == 0 && chart_inside {
                                push_defect(
                                    &mut defects,
                                    cfg.budget.max_witnesses,
                                    DefectWitness {
                                        kind: DefectKind::ChartSignContradiction,
                                        location: sample.query,
                                        ray_index: None,
                                        parameter_interval: None,
                                        offending_entities: vec![ci as u32],
                                        measured_winding: Some(sample.enclosure),
                                        signed_crossing_sum: None,
                                        detail: format!(
                                            "certified mesh winding is 0 (outside) at {:?} but chart {ci} rigorously reports inside ({:?})",
                                            sample.query, iv
                                        ),
                                    },
                                );
                            }
                        }
                    }
                }
            }
            winding_samples.extend(mw.winding_samples);
        }
    }

    let mut chart_ray_crossings: Option<Vec<OrientedCrossing>> = None;
    let mut chart_rays_clean = false;
    if !charts.is_empty() {
        presentations_checked += charts.len();
        for (i, c) in charts.iter().enumerate() {
            sources.push(fingerprint_chart(i, *c));
            domain_box = Some(match domain_box {
                Some(b) => b.union(&c.support()),
                None => c.support(),
            });
        }
        if !rays.is_empty() {
            let cr = cross_examine_chart_rays(charts, rays, cfg, cx)?;
            accumulate_work(&mut combined_work, cr.independence.budgets_consumed);
            match cr.verdict {
                CrossExaminerVerdict::Corroborated { .. } => {
                    chart_rays_clean = true;
                }
                CrossExaminerVerdict::Falsified { defects: ds, .. } => {
                    for d in ds {
                        push_defect(&mut defects, cfg.budget.max_witnesses, d);
                    }
                }
                CrossExaminerVerdict::Unknown {
                    ambiguities: ambs, ..
                } => {
                    for a in ambs {
                        push_ambiguity(&mut ambiguities, cfg.budget.max_witnesses, a);
                    }
                }
            }
            chart_ray_crossings = Some(cr.crossings.clone());
            crossings.extend(cr.crossings);
        }
    }

    if !trimmed_patches.is_empty() {
        presentations_checked += 1;
        for p in trimmed_patches {
            sources.push(p.source_id());
        }
        if !rays.is_empty() {
            let pr = cross_examine_trimmed_patches(trimmed_patches, rays, cfg, cx)?;
            accumulate_work(&mut combined_work, pr.independence.budgets_consumed);
            match pr.verdict {
                CrossExaminerVerdict::Corroborated { .. } => {}
                CrossExaminerVerdict::Falsified { defects: ds, .. } => {
                    for d in ds {
                        push_defect(&mut defects, cfg.budget.max_witnesses, d);
                    }
                }
                CrossExaminerVerdict::Unknown {
                    ambiguities: ambs, ..
                } => {
                    for a in ambs {
                        push_ambiguity(&mut ambiguities, cfg.budget.max_witnesses, a);
                    }
                }
            }
            crossings.extend(pr.crossings);
        }
    }

    // Cross-compare mesh rays vs chart 0 rays when both resolved cleanly!
    if mesh_rays_clean
        && chart_rays_clean
        && let (Some(mc), Some(cc)) = (&mesh_ray_crossings, &chart_ray_crossings)
    {
        for (ri, &ray) in rays.iter().enumerate() {
            let m_list: Vec<OrientedCrossing> =
                mc.iter().filter(|c| c.ray_index == ri).cloned().collect();
            let c_list: Vec<OrientedCrossing> = cc
                .iter()
                .filter(|c| c.ray_index == ri && c.entity_index == 0)
                .cloned()
                .collect();
            compare_crossing_lists(
                ri,
                ray,
                0,
                &m_list,
                1,
                &c_list,
                cfg.representation_agreement_tol_t,
                &cfg.budget,
                &mut defects,
            );
        }
    }

    // If the audited sheaf claimed `Pass` while independent oracles proved a defect,
    // prepend an explicit `SheafPassContradicted` witness!
    if matches!(sheaf_verdict, SheafVerdict::Pass { .. }) && !defects.is_empty() {
        let first = defects[0].clone();
        let mut all = Vec::with_capacity(defects.len() + 1);
        all.push(DefectWitness {
            kind: DefectKind::SheafPassContradicted,
            location: first.location,
            ray_index: first.ray_index,
            parameter_interval: first.parameter_interval,
            offending_entities: first.offending_entities,
            measured_winding: first.measured_winding,
            signed_crossing_sum: first.signed_crossing_sum,
            detail: format!(
                "audited SheafVerdict::Pass contradicted by independent cross-examiner defect ({:?}): {}",
                first.kind, first.detail
            ),
        });
        for d in defects {
            push_defect(&mut all, cfg.budget.max_witnesses, d);
        }
        defects = all;
    } else if matches!(sheaf_verdict, SheafVerdict::Unknown { .. }) && defects.is_empty() {
        // An Unknown sheaf verdict cannot be promoted to Corroborated unless
        // independent geometry actually proved a full global polyhedral theorem;
        // record honest Unknown noting the audited sheaf remained indeterminate.
        push_ambiguity(
            &mut ambiguities,
            cfg.budget.max_witnesses,
            AmbiguityWitness {
                reason: AmbiguityReason::UnprovenChartAuthority,
                location: rays.first().map_or(Point3::new(0.0, 0.0, 0.0), |r| r.start),
                ray_index: None,
                parameter_interval: None,
                entities: Vec::new(),
                detail: "audited SheafVerdict is Unknown; independent probe slice cannot promote it to global seam Pass".to_string(),
            },
        );
    }

    let base_box = domain_box.unwrap_or_else(|| Aabb::new(Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 1.0, 1.0)));
    let domain = resolve_domain_with_rays(base_box, rays, cfg.domain_clip)?;

    let local_to_global = LocalToGlobalTheoremStatus::ConjecturalCoverBridge {
        presentations_checked,
        corroborated_crossings: crossings.len(),
        is_default_authority: false,
        missing_premise: "exhaustive continuum cover and finite-intersection descent witnesses (frankensim-sj31i.44.2/44.3)",
    };

    let (verdict, numerical_certificate) = finalize_verdict(
        defects,
        ambiguities,
        CrossExaminationTheorem::MultiRepresentationCrossAgreement,
        local_to_global,
        domain,
        NumericalCertificate::enclosure(
            -cfg.representation_agreement_tol_t,
            cfg.representation_agreement_tol_t,
        ),
    );

    Ok(CrossExaminationReport {
        verdict,
        crossings,
        winding_samples,
        independence: build_independence(
            OracleAlgorithm::CombinedCrossExamination,
            sources,
            cfg,
            combined_work,
        ),
        numerical_certificate,
    })
}

// ============================================================================
// Internal Exact-Predicate & Interval Kernels
// ============================================================================

enum RayTriOutcome {
    Miss,
    Transverse(OrientedCrossing),
    Ambiguous(AmbiguityWitness),
    Degenerate(DefectWitness),
}

fn exact_ray_triangle_crossing(
    ray_index: usize,
    face_index: usize,
    tri: &OrientedTriangle,
    coords: &[[f64; 3]; 3],
    ray: RaySegment,
    work: &mut CrossExaminationWork,
) -> RayTriOutcome {
    let [v0, v1, v2] = *coords;
    if projection_axis(coords).is_none() {
        work.predicate_calls = work.predicate_calls.saturating_add(3);
        return RayTriOutcome::Degenerate(DefectWitness {
            kind: DefectKind::DegenerateGeometry,
            location: triangle_centroid(*coords),
            ray_index: Some(ray_index),
            parameter_interval: None,
            offending_entities: vec![face_index as u32],
            measured_winding: None,
            signed_crossing_sum: None,
            detail: format!("triangle {face_index} is degenerate (zero area)"),
        });
    }

    let p0 = point_to_array(ray.start);
    let p1 = point_to_array(ray.end);

    let (s0, st0) = orient3d_with_stage(v0, v1, v2, p0);
    let (s1, st1) = orient3d_with_stage(v0, v1, v2, p1);
    work.predicate_calls = work.predicate_calls.saturating_add(2);
    if st0 == Stage::Exact {
        work.exact_predicate_escalations = work.exact_predicate_escalations.saturating_add(1);
    }
    if st1 == Stage::Exact {
        work.exact_predicate_escalations = work.exact_predicate_escalations.saturating_add(1);
    }

    // Strictly on the same side of the supporting plane ⇒ proven disjoint.
    if (s0 == Sign::Positive && s1 == Sign::Positive)
        || (s0 == Sign::Negative && s1 == Sign::Negative)
    {
        return RayTriOutcome::Miss;
    }

    // Coplanar segment.
    if s0 == Sign::Zero && s1 == Sign::Zero {
        if coplanar_segment_meets_triangle(p0, p1, coords, work) {
            return RayTriOutcome::Ambiguous(AmbiguityWitness {
                reason: AmbiguityReason::CoplanarSheet,
                location: midpoint_of(ray.start, ray.end),
                ray_index: Some(ray_index),
                parameter_interval: Some(Interval::new(0.0, 1.0)),
                entities: vec![face_index as u32],
                detail: format!("ray {ray_index} is coplanar with triangle {face_index}"),
            });
        }
        return RayTriOutcome::Miss;
    }

    // One endpoint lies on the triangle plane.
    if s0 == Sign::Zero || s1 == Sign::Zero {
        let (ep, t_ep, label) = if s0 == Sign::Zero {
            (p0, 0.0, "start")
        } else {
            (p1, 1.0, "end")
        };
        if point_in_triangle_exact(ep, coords, work) {
            return RayTriOutcome::Ambiguous(AmbiguityWitness {
                reason: AmbiguityReason::EndpointOnBoundary,
                location: Point3::new(ep[0], ep[1], ep[2]),
                ray_index: Some(ray_index),
                parameter_interval: Some(Interval::point(t_ep)),
                entities: vec![face_index as u32],
                detail: format!(
                    "ray {ray_index} {label} endpoint lies on triangle {face_index}"
                ),
            });
        }
        return RayTriOutcome::Miss;
    }

    // Opposite strict sides of the supporting plane!
    // Recall Shewchuk orient3d(v0, v1, v2, p) == Negative iff p is on +n (outside).
    let (orientation, expected_edge_sign) = match (s0, s1) {
        (Sign::Negative, Sign::Positive) => (CrossingOrientation::Entering, Sign::Positive),
        (Sign::Positive, Sign::Negative) => (CrossingOrientation::Exiting, Sign::Negative),
        _ => unreachable!("same-side and zero cases already handled"),
    };

    let (e0, se0) = orient3d_with_stage(p0, p1, v0, v1);
    let (e1, se1) = orient3d_with_stage(p0, p1, v1, v2);
    let (e2, se2) = orient3d_with_stage(p0, p1, v2, v0);
    work.predicate_calls = work.predicate_calls.saturating_add(3);
    for st in [se0, se1, se2] {
        if st == Stage::Exact {
            work.exact_predicate_escalations = work.exact_predicate_escalations.saturating_add(1);
        }
    }

    let opposite_edge_sign = expected_edge_sign.flip();
    if e0 == opposite_edge_sign || e1 == opposite_edge_sign || e2 == opposite_edge_sign {
        return RayTriOutcome::Miss;
    }

    let t_interval = enclose_ray_plane_parameter(ray, coords, orientation);
    let t_mid = t_interval.midpoint();
    let hit_pt = ray_point(ray, t_mid);

    if e0 == Sign::Zero || e1 == Sign::Zero || e2 == Sign::Zero {
        return RayTriOutcome::Ambiguous(AmbiguityWitness {
            reason: AmbiguityReason::BoundaryEdgeOrVertexHit,
            location: hit_pt,
            ray_index: Some(ray_index),
            parameter_interval: Some(t_interval),
            entities: vec![face_index as u32],
            detail: format!(
                "ray {ray_index} grazes an exact edge or vertex of triangle {face_index}"
            ),
        });
    }

    let worst_stage = if [st0, st1, se0, se1, se2].contains(&Stage::Exact) {
        Stage::Exact
    } else {
        Stage::Filtered
    };

    RayTriOutcome::Transverse(OrientedCrossing {
        ray_index,
        entity_index: face_index as u32,
        patch_id: tri.patch_id,
        t_interval,
        point: hit_pt,
        orientation,
        multiplicity: MultiplicityBound::Exact(1),
        material_sides: tri.material_sides,
        predicate_stage: Some(worst_stage),
    })
}

fn enclose_ray_plane_parameter(
    ray: RaySegment,
    coords: &[[f64; 3]; 3],
    orientation: CrossingOrientation,
) -> Interval {
    let v0 = array_to_ivl(coords[0]);
    let v1 = array_to_ivl(coords[1]);
    let v2 = array_to_ivl(coords[2]);
    let e1 = ivl_sub(v1, v0);
    let e2 = ivl_sub(v2, v0);
    let n = ivl_cross(e1, e2);

    let p0 = point_to_ivl(ray.start);
    let p1 = point_to_ivl(ray.end);
    let mut h0 = ivl_dot(ivl_sub(p0, v0), n);
    let mut h1 = ivl_dot(ivl_sub(p1, v0), n);

    // Exact `orient3d` already proved strict signs of `h0` and `h1`.
    match orientation {
        CrossingOrientation::Entering => {
            h0 = Interval::new(h0.lo().max(0.0), h0.hi().max(0.0));
            h1 = Interval::new(h1.lo().min(0.0), h1.hi().min(0.0));
        }
        CrossingOrientation::Exiting => {
            h0 = Interval::new(h0.lo().min(0.0), h0.hi().min(0.0));
            h1 = Interval::new(h1.lo().max(0.0), h1.hi().max(0.0));
        }
        CrossingOrientation::Indeterminate => {}
    }
    let denom = h0 - h1;
    if denom.contains_zero() || !denom.lo().is_finite() || !denom.hi().is_finite() {
        return Interval::new(0.0, 1.0);
    }
    let raw = h0 / denom;
    match raw.intersect(Interval::new(0.0, 1.0)) {
        Some(clamped) => clamped,
        None => Interval::new(0.0, 1.0),
    }
}

fn check_ray_sequence_invariants(
    ray_index: usize,
    ray: RaySegment,
    crossings: &[OrientedCrossing],
    check_materials: bool,
    budget: &CrossExaminationBudget,
    defects: &mut Vec<DefectWitness>,
) {
    if ray.endpoints_outside {
        let signed_sum: i32 = crossings
            .iter()
            .map(|c| c.orientation.signed_contribution())
            .sum();
        if signed_sum != 0 {
            let kind = if crossings.len() % 2 == 1 {
                DefectKind::MissingSheetOrOpenBoundary
            } else {
                DefectKind::OrientationReversal
            };
            let loc = crossings
                .first()
                .map_or(midpoint_of(ray.start, ray.end), |c| c.point);
            let entities: Vec<u32> = crossings.iter().map(|c| c.entity_index).collect();
            push_defect(
                defects,
                budget.max_witnesses,
                DefectWitness {
                    kind,
                    location: loc,
                    ray_index: Some(ray_index),
                    parameter_interval: crossings.first().map(|c| c.t_interval),
                    offending_entities: entities,
                    measured_winding: None,
                    signed_crossing_sum: Some(signed_sum),
                    detail: format!(
                        "outside-to-outside ray {ray_index} has non-zero signed crossing sum {signed_sum} across {} crossings (Boolean toggle parity alone misses flipped orientation)",
                        crossings.len()
                    ),
                },
            );
        } else if let Some(first) = crossings.first()
            && first.orientation == CrossingOrientation::Exiting
        {
            // All faces flipped together: signed sum is 0 (Exiting then Entering),
            // yet the very first crossing from outside is Exiting!
            push_defect(
                defects,
                budget.max_witnesses,
                DefectWitness {
                    kind: DefectKind::OrientationReversal,
                    location: first.point,
                    ray_index: Some(ray_index),
                    parameter_interval: Some(first.t_interval),
                    offending_entities: vec![first.entity_index],
                    measured_winding: None,
                    signed_crossing_sum: Some(0),
                    detail: format!(
                        "outside-to-outside ray {ray_index} first crossed entity {} in Exiting (+1) direction instead of Entering (-1) (inverted boundary normal)",
                        first.entity_index
                    ),
                },
            );
        }
    }

    if check_materials && !crossings.is_empty() {
        if ray.endpoints_outside {
            let first = &crossings[0];
            let start_mat = match first.orientation {
                CrossingOrientation::Entering => first.material_sides.outside,
                CrossingOrientation::Exiting => first.material_sides.inside,
                CrossingOrientation::Indeterminate => MaterialId::EXTERIOR,
            };
            if start_mat != MaterialId::EXTERIOR {
                push_defect(
                    defects,
                    budget.max_witnesses,
                    DefectWitness {
                        kind: DefectKind::MaterialSideMismatch,
                        location: first.point,
                        ray_index: Some(ray_index),
                        parameter_interval: Some(first.t_interval),
                        offending_entities: vec![first.entity_index],
                        measured_winding: None,
                        signed_crossing_sum: None,
                        detail: format!(
                            "ray {ray_index} enters from exterior into entity {} expecting {:?} instead of EXTERIOR",
                            first.entity_index, start_mat
                        ),
                    },
                );
            }
            let last = &crossings[crossings.len() - 1];
            let end_mat = match last.orientation {
                CrossingOrientation::Entering => last.material_sides.inside,
                CrossingOrientation::Exiting => last.material_sides.outside,
                CrossingOrientation::Indeterminate => MaterialId::EXTERIOR,
            };
            if end_mat != MaterialId::EXTERIOR {
                push_defect(
                    defects,
                    budget.max_witnesses,
                    DefectWitness {
                        kind: DefectKind::MaterialSideMismatch,
                        location: last.point,
                        ray_index: Some(ray_index),
                        parameter_interval: Some(last.t_interval),
                        offending_entities: vec![last.entity_index],
                        measured_winding: None,
                        signed_crossing_sum: None,
                        detail: format!(
                            "ray {ray_index} leaves entity {} into {:?} instead of EXTERIOR",
                            last.entity_index, end_mat
                        ),
                    },
                );
            }
        }
        for pair in crossings.windows(2) {
            let a = &pair[0];
            let b = &pair[1];
            let after_a = match a.orientation {
                CrossingOrientation::Entering => a.material_sides.inside,
                CrossingOrientation::Exiting => a.material_sides.outside,
                CrossingOrientation::Indeterminate => continue,
            };
            let before_b = match b.orientation {
                CrossingOrientation::Entering => b.material_sides.outside,
                CrossingOrientation::Exiting => b.material_sides.inside,
                CrossingOrientation::Indeterminate => continue,
            };
            if after_a != before_b {
                push_defect(
                    defects,
                    budget.max_witnesses,
                    DefectWitness {
                        kind: DefectKind::MaterialSideMismatch,
                        location: midpoint_of(a.point, b.point),
                        ray_index: Some(ray_index),
                        parameter_interval: Some(a.t_interval.hull(b.t_interval)),
                        offending_entities: vec![a.entity_index, b.entity_index],
                        measured_winding: None,
                        signed_crossing_sum: None,
                        detail: format!(
                            "ray {ray_index} exited entity {} into material {:?} but entered entity {} from material {:?}",
                            a.entity_index, after_a, b.entity_index, before_b
                        ),
                    },
                );
            }
        }
    }
}

fn evaluate_winding_probe(
    probe_index: usize,
    probe: WindingProbe,
    sample: IntervalWindingSample,
    budget: &CrossExaminationBudget,
    defects: &mut Vec<DefectWitness>,
    ambiguities: &mut Vec<AmbiguityWitness>,
) {
    match sample.classification {
        WindingClassification::ProvenNonInteger { lower_floor } => {
            push_defect(
                defects,
                budget.max_witnesses,
                DefectWitness {
                    kind: DefectKind::MissingSheetOrOpenBoundary,
                    location: probe.point,
                    ray_index: None,
                    parameter_interval: None,
                    offending_entities: vec![probe_index as u32],
                    measured_winding: Some(sample.enclosure),
                    signed_crossing_sum: None,
                    detail: format!(
                        "probe {probe_index} winding enclosure [{:.6}, {:.6}] lies strictly inside ({lower_floor}, {}), proving ∂M ≠ 0 (open boundary / missing face)",
                        sample.enclosure.lo(),
                        sample.enclosure.hi(),
                        lower_floor + 1
                    ),
                },
            );
        }
        WindingClassification::OnBoundary { face_index } => {
            push_ambiguity(
                ambiguities,
                budget.max_witnesses,
                AmbiguityWitness {
                    reason: AmbiguityReason::EndpointOnBoundary,
                    location: probe.point,
                    ray_index: None,
                    parameter_interval: None,
                    entities: vec![face_index as u32],
                    detail: format!(
                        "winding probe {probe_index} lies directly on boundary triangle {face_index}"
                    ),
                },
            );
        }
        WindingClassification::Ambiguous => {
            push_ambiguity(
                ambiguities,
                budget.max_witnesses,
                AmbiguityWitness {
                    reason: AmbiguityReason::WindingStraddlesBoundaryOrInteger,
                    location: probe.point,
                    ray_index: None,
                    parameter_interval: None,
                    entities: vec![probe_index as u32],
                    detail: format!(
                        "winding probe {probe_index} enclosure {:?} did not isolate a unique integer or non-integer gap",
                        sample.enclosure
                    ),
                },
            );
        }
        WindingClassification::CertifiedInteger(k) => match probe.expectation {
            WindingExpectation::IntegerClosedCycle => {
                if k < 0 {
                    push_defect(
                        defects,
                        budget.max_witnesses,
                        DefectWitness {
                            kind: DefectKind::OrientationReversal,
                            location: probe.point,
                            ray_index: None,
                            parameter_interval: None,
                            offending_entities: vec![probe_index as u32],
                            measured_winding: Some(sample.enclosure),
                            signed_crossing_sum: None,
                            detail: format!(
                                "probe {probe_index} has negative certified winding {k} (inverted orientation)"
                            ),
                        },
                    );
                } else if k > 1 {
                    push_defect(
                        defects,
                        budget.max_witnesses,
                        DefectWitness {
                            kind: DefectKind::CoincidentSheets,
                            location: probe.point,
                            ray_index: None,
                            parameter_interval: None,
                            offending_entities: vec![probe_index as u32],
                            measured_winding: Some(sample.enclosure),
                            signed_crossing_sum: None,
                            detail: format!(
                                "probe {probe_index} has multi-cover certified winding {k} (overlapping/coincident shells)"
                            ),
                        },
                    );
                }
            }
            WindingExpectation::Exterior => {
                if k != 0 {
                    push_defect(
                        defects,
                        budget.max_witnesses,
                        DefectWitness {
                            kind: DefectKind::ChartSignContradiction,
                            location: probe.point,
                            ray_index: None,
                            parameter_interval: None,
                            offending_entities: vec![probe_index as u32],
                            measured_winding: Some(sample.enclosure),
                            signed_crossing_sum: None,
                            detail: format!(
                                "exterior probe {probe_index} has non-zero certified winding {k}"
                            ),
                        },
                    );
                }
            }
            WindingExpectation::InteriorPositive => {
                if k == -1 {
                    push_defect(
                        defects,
                        budget.max_witnesses,
                        DefectWitness {
                            kind: DefectKind::OrientationReversal,
                            location: probe.point,
                            ray_index: None,
                            parameter_interval: None,
                            offending_entities: vec![probe_index as u32],
                            measured_winding: Some(sample.enclosure),
                            signed_crossing_sum: None,
                            detail: format!(
                                "interior probe {probe_index} has certified winding -1 (global orientation reversal)"
                            ),
                        },
                    );
                } else if k.abs() >= 2 {
                    push_defect(
                        defects,
                        budget.max_witnesses,
                        DefectWitness {
                            kind: DefectKind::CoincidentSheets,
                            location: probe.point,
                            ray_index: None,
                            parameter_interval: None,
                            offending_entities: vec![probe_index as u32],
                            measured_winding: Some(sample.enclosure),
                            signed_crossing_sum: None,
                            detail: format!(
                                "interior probe {probe_index} has certified winding {k} (coincident/multi-cover boundary)"
                            ),
                        },
                    );
                } else if k != 1 {
                    push_defect(
                        defects,
                        budget.max_witnesses,
                        DefectWitness {
                            kind: DefectKind::MissingSheetOrOpenBoundary,
                            location: probe.point,
                            ray_index: None,
                            parameter_interval: None,
                            offending_entities: vec![probe_index as u32],
                            measured_winding: Some(sample.enclosure),
                            signed_crossing_sum: None,
                            detail: format!(
                                "interior probe {probe_index} expected winding +1 but certified winding is {k}"
                            ),
                        },
                    );
                }
            }
            WindingExpectation::ExactInteger(expected) => {
                if k != expected {
                    let kind = if k == -expected && expected != 0 {
                        DefectKind::OrientationReversal
                    } else if k.abs() > expected.abs() {
                        DefectKind::CoincidentSheets
                    } else {
                        DefectKind::ChartSignContradiction
                    };
                    push_defect(
                        defects,
                        budget.max_witnesses,
                        DefectWitness {
                            kind,
                            location: probe.point,
                            ray_index: None,
                            parameter_interval: None,
                            offending_entities: vec![probe_index as u32],
                            measured_winding: Some(sample.enclosure),
                            signed_crossing_sum: None,
                            detail: format!(
                                "probe {probe_index} expected winding {expected} but certified winding is {k}"
                            ),
                        },
                    );
                }
            }
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn subdivide_chart_ray(
    ray_index: usize,
    chart_index: usize,
    chart: &dyn Chart,
    ray: RaySegment,
    budget: &CrossExaminationBudget,
    work: &mut CrossExaminationWork,
    out_crossings: &mut Vec<OrientedCrossing>,
    ambiguities: &mut Vec<AmbiguityWitness>,
    chart_clean: &mut bool,
    cx: &Cx<'_>,
) -> Result<(), CrossExamineError> {
    let dir = ray.end.delta_from(ray.start);
    let seg_len_ivl = ivl_norm3(vec_to_ivl(dir));
    let seg_len_upper = seg_len_ivl.hi();
    if !seg_len_upper.is_finite() || seg_len_upper <= 0.0 {
        return Err(CrossExamineError::DegenerateRay { ray_index });
    }
    let dir_unit = dir.scale(1.0 / dir.norm());

    // Deterministic LIFO stack ordered so left child is popped first (sorted `t`).
    let mut stack: Vec<(f64, f64, u32)> = vec![(0.0, 1.0, 0)];

    while let Some((t_lo, t_hi, depth)) = stack.pop() {
        check_cancel(cx, "chart-ray-subdivide")?;
        if work.subdivisions >= budget.max_subdivisions
            || work.chart_evaluations + 3 > budget.max_chart_evaluations
        {
            *chart_clean = false;
            push_ambiguity(
                ambiguities,
                budget.max_witnesses,
                AmbiguityWitness {
                    reason: AmbiguityReason::BudgetExhausted,
                    location: ray_point(ray, f64::midpoint(t_lo, t_hi)),
                    ray_index: Some(ray_index),
                    parameter_interval: Some(Interval::new(t_lo, t_hi)),
                    entities: vec![chart_index as u32],
                    detail: format!(
                        "chart {chart_index} ray {ray_index} exhausted budget on [{t_lo:.6e}, {t_hi:.6e}]"
                    ),
                },
            );
            return Ok(());
        }
        work.subdivisions = work.subdivisions.saturating_add(1);

        let t_mid = f64::midpoint(t_lo, t_hi);
        let p_mid = ray_point(ray, t_mid);
        let s_mid = eval_chart_checked(chart_index, chart, p_mid, work, cx)?;
        let Some(f_mid) = rigorous_trace_interval(chart, p_mid, &s_mid, cx) else {
            *chart_clean = false;
            push_ambiguity(
                ambiguities,
                budget.max_witnesses,
                AmbiguityWitness {
                    reason: AmbiguityReason::UnprovenChartAuthority,
                    location: p_mid,
                    ray_index: Some(ray_index),
                    parameter_interval: Some(Interval::new(t_lo, t_hi)),
                    entities: vec![chart_index as u32],
                    detail: format!(
                        "chart {chart_index} lacked rigorous value enclosure at t={t_mid}"
                    ),
                },
            );
            continue;
        };
        let Some(lip) = s_mid.lipschitz.filter(|l| l.is_finite() && *l > 0.0) else {
            *chart_clean = false;
            push_ambiguity(
                ambiguities,
                budget.max_witnesses,
                AmbiguityWitness {
                    reason: AmbiguityReason::UnprovenChartAuthority,
                    location: p_mid,
                    ray_index: Some(ray_index),
                    parameter_interval: Some(Interval::new(t_lo, t_hi)),
                    entities: vec![chart_index as u32],
                    detail: format!(
                        "chart {chart_index} lacked positive finite Lipschitz bound at t={t_mid}"
                    ),
                },
            );
            continue;
        };

        // Rigorous half-segment Euclidean radius from `p_mid` to endpoints `p(t_lo), p(t_hi)`.
        let half_dt = (t_hi - t_lo).next_up() * 0.5;
        let half_radius_m = (half_dt * seg_len_upper).next_up().next_up();
        let lip_variation = (lip * half_radius_m).next_up();
        let f_box = f_mid + Interval::new(-lip_variation, lip_variation);

        // Coverage-complete zero-free pruning!
        if !f_box.contains_zero() {
            continue;
        }

        // Check endpoints for certified sign change & optional normal-cone monotonicity.
        let p_lo = ray_point(ray, t_lo);
        let p_hi = ray_point(ray, t_hi);
        let s_lo = eval_chart_checked(chart_index, chart, p_lo, work, cx)?;
        let s_hi = eval_chart_checked(chart_index, chart, p_hi, work, cx)?;
        let Some(f_lo) = rigorous_trace_interval(chart, p_lo, &s_lo, cx) else {
            *chart_clean = false;
            push_ambiguity(
                ambiguities,
                budget.max_witnesses,
                AmbiguityWitness {
                    reason: AmbiguityReason::UnprovenChartAuthority,
                    location: p_lo,
                    ray_index: Some(ray_index),
                    parameter_interval: Some(Interval::new(t_lo, t_hi)),
                    entities: vec![chart_index as u32],
                    detail: format!("chart {chart_index} lacked rigorous enclosure at t={t_lo}"),
                },
            );
            continue;
        };
        let Some(f_hi) = rigorous_trace_interval(chart, p_hi, &s_hi, cx) else {
            *chart_clean = false;
            push_ambiguity(
                ambiguities,
                budget.max_witnesses,
                AmbiguityWitness {
                    reason: AmbiguityReason::UnprovenChartAuthority,
                    location: p_hi,
                    ray_index: Some(ray_index),
                    parameter_interval: Some(Interval::new(t_lo, t_hi)),
                    entities: vec![chart_index as u32],
                    detail: format!("chart {chart_index} lacked rigorous enclosure at t={t_hi}"),
                },
            );
            continue;
        };

        let sign_change = if f_lo.lo() > 0.0 && f_hi.hi() < 0.0 {
            Some(CrossingOrientation::Entering)
        } else if f_lo.hi() < 0.0 && f_hi.lo() > 0.0 {
            Some(CrossingOrientation::Exiting)
        } else {
            None
        };

        // Monotonicity pruning: if `trace_normal_neighborhood` certifies strict
        // monotonicity along the ray throughout the subinterval and both
        // endpoints carry the same strict sign, no zero can exist in `[t_lo, t_hi]`.
        let same_strict_sign =
            (f_lo.lo() > 0.0 && f_hi.lo() > 0.0) || (f_lo.hi() < 0.0 && f_hi.hi() < 0.0);
        if same_strict_sign
            && let Some(cone) = chart.trace_normal_neighborhood(p_mid, half_radius_m, cx)
            && certify_monotone_cone(cone, dir_unit).is_some()
        {
            continue;
        }

        if let Some(orient) = sign_change
            && let Some(cone) = chart.trace_normal_neighborhood(p_mid, half_radius_m, cx)
            && let Some(cone_orient) = certify_monotone_cone(cone, dir_unit)
            && cone_orient == orient
            && (t_hi - t_lo) <= budget.min_parameter_width.max(1.0e-6)
        {
            out_crossings.push(OrientedCrossing {
                ray_index,
                entity_index: chart_index as u32,
                patch_id: chart_index as u32,
                t_interval: Interval::new(t_lo, t_hi),
                point: p_mid,
                orientation: orient,
                multiplicity: MultiplicityBound::Exact(1),
                material_sides: MaterialSides::default(),
                predicate_stage: None,
            });
            continue;
        }

        // Subdivide further if depth & width allow.
        // Never bisect directly through a point whose rigorous enclosure contains
        // zero (e.g., an exact dyadic transverse root at `t = 3/16` or `1/2`):
        // if `0 ∈ f_mid`, shift the split point asymmetrically off the root so a
        // simple transverse root remains strictly interior with opposite-sign
        // endpoints, while an even-multiplicity tangency stays strictly trapped.
        let can_split = depth < budget.max_depth
            && (t_hi - t_lo) > budget.min_parameter_width
            && t_mid > t_lo
            && t_mid < t_hi;
        if can_split {
            let t_split = if !f_mid.contains_zero() {
                t_mid
            } else {
                let t_a = t_lo + 0.4875 * (t_hi - t_lo);
                let p_a = ray_point(ray, t_a);
                let s_a = eval_chart_checked(chart_index, chart, p_a, work, cx)?;
                if t_a > t_lo
                    && t_a < t_hi
                    && rigorous_trace_interval(chart, p_a, &s_a, cx)
                        .is_some_and(|iv| !iv.contains_zero())
                {
                    t_a
                } else {
                    let t_b = t_lo + 0.5625 * (t_hi - t_lo);
                    if t_b > t_lo && t_b < t_hi {
                        t_b
                    } else {
                        t_mid
                    }
                }
            };
            stack.push((t_split, t_hi, depth + 1));
            stack.push((t_lo, t_split, depth + 1));
            continue;
        }

        // Terminal leaf: either certified sign change (with or without normal cone)
        // or trapped even-multiplicity / grazing ambiguity!
        if let Some(orient) = sign_change {
            let mult = if let Some(cone) = chart.trace_normal_neighborhood(p_mid, half_radius_m, cx)
                && certify_monotone_cone(cone, dir_unit) == Some(orient)
            {
                MultiplicityBound::Exact(1)
            } else {
                MultiplicityBound::AtLeastOdd {
                    min_count: 1,
                    net_signed_degree: orient.signed_contribution(),
                }
            };
            out_crossings.push(OrientedCrossing {
                ray_index,
                entity_index: chart_index as u32,
                patch_id: chart_index as u32,
                t_interval: Interval::new(t_lo, t_hi),
                point: p_mid,
                orientation: orient,
                multiplicity: mult,
                material_sides: MaterialSides::default(),
                predicate_stage: None,
            });
        } else {
            // Same-sign endpoints yet 0 ∈ F([t_lo, t_hi]) down to min width:
            // grazing tangency or unseparated even-multiplicity root!
            *chart_clean = false;
            let reason = if f_mid.contains_zero()
                && s_mid
                    .gradient
                    .is_some_and(|g| g.dot(dir_unit).abs() < 0.05 * g.norm().max(1.0e-12))
            {
                AmbiguityReason::GrazingOrTangent
            } else {
                AmbiguityReason::EvenMultiplicityCandidate
            };
            push_ambiguity(
                ambiguities,
                budget.max_witnesses,
                AmbiguityWitness {
                    reason,
                    location: p_mid,
                    ray_index: Some(ray_index),
                    parameter_interval: Some(Interval::new(t_lo, t_hi)),
                    entities: vec![chart_index as u32],
                    detail: format!(
                        "chart {chart_index} ray {ray_index} trapped non-prunable zero enclosure {:?} with non-opposite endpoints on [{t_lo:.6e}, {t_hi:.6e}] (grazing/even-multiplicity tangency)",
                        f_box
                    ),
                },
            );
        }
    }

    Ok(())
}

fn certify_monotone_cone(cone: TraceNormalCone, dir_unit: Vec3) -> Option<CrossingOrientation> {
    if !cone.max_deviation.is_finite()
        || cone.max_deviation < 0.0
        || cone.max_deviation >= 1.0
        || !finite_vec(cone.axis)
    {
        return None;
    }
    let axis_norm = cone.axis.norm();
    if !axis_norm.is_finite() || axis_norm <= 0.0 {
        return None;
    }
    // Every unit gradient g in the cone satisfies `‖g - axis‖ ≤ max_deviation`,
    // so `|g · dir_unit - axis · dir_unit| ≤ max_deviation * ‖dir_unit‖`.
    // Include outward rounding slack `16 * EPS` on `axis · dir_unit`.
    let dot = cone.axis.dot(dir_unit);
    let slack = (cone.max_deviation + 16.0 * f64::EPSILON).next_up();
    if dot > slack {
        Some(CrossingOrientation::Exiting)
    } else if dot < -slack {
        Some(CrossingOrientation::Entering)
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn intersect_trimmed_patch_ray(
    ray_index: usize,
    patch_index: usize,
    patch: &dyn OrientedSurfacePatch,
    ray: RaySegment,
    budget: &CrossExaminationBudget,
    work: &mut CrossExaminationWork,
    out_crossings: &mut Vec<OrientedCrossing>,
    ambiguities: &mut Vec<AmbiguityWitness>,
    ray_ambiguous: &mut bool,
    cx: &Cx<'_>,
) -> Result<(), CrossExamineError> {
    let dir = ray.end.delta_from(ray.start);
    let dir_ivl = vec_to_ivl(dir);
    let d_dot_d = ivl_dot(dir_ivl, dir_ivl);
    if d_dot_d.lo() <= 0.0 {
        return Err(CrossExamineError::DegenerateRay { ray_index });
    }

    // Two orthogonal vectors `e1, e2 ⊥ dir` with non-zero norm.
    let e1_vec = if dir.x.abs() + dir.y.abs() >= dir.z.abs() {
        Vec3::new(-dir.y, dir.x, 0.0)
    } else {
        Vec3::new(0.0, -dir.z, dir.y)
    };
    let e1 = vec_to_ivl(e1_vec);
    let e2 = ivl_cross(dir_ivl, e1);
    let p0 = point_to_ivl(ray.start);

    let (u_dom, v_dom) = patch.domain_uv();
    let mut stack: Vec<(Interval, Interval, u32)> = vec![(
        Interval::new(u_dom[0], u_dom[1]),
        Interval::new(v_dom[0], v_dom[1]),
        0,
    )];

    while let Some((u_box, v_box, depth)) = stack.pop() {
        check_cancel(cx, "trimmed-patch-subdivide")?;
        if work.subdivisions >= budget.max_subdivisions {
            *ray_ambiguous = true;
            push_ambiguity(
                ambiguities,
                budget.max_witnesses,
                AmbiguityWitness {
                    reason: AmbiguityReason::BudgetExhausted,
                    location: midpoint_of(ray.start, ray.end),
                    ray_index: Some(ray_index),
                    parameter_interval: Some(Interval::new(0.0, 1.0)),
                    entities: vec![patch_index as u32],
                    detail: format!(
                        "trimmed patch {patch_index} exhausted subdivision budget on ray {ray_index}"
                    ),
                },
            );
            return Ok(());
        }
        work.subdivisions = work.subdivisions.saturating_add(1);

        let trim = patch.trim_box(u_box, v_box, cx)?;
        if trim == TrimBoxStatus::AllOutside {
            continue;
        }

        let encl = patch.eval_box(u_box, v_box, cx)?;
        let rel = ivl_sub(encl.position, p0);
        let g0 = ivl_dot(rel, e1);
        let g1 = ivl_dot(rel, e2);
        if !g0.contains_zero() || !g1.contains_zero() {
            continue;
        }
        let t_box = ivl_dot(rel, dir_ivl) / d_dot_d;
        if t_box.hi() < 0.0 || t_box.lo() > 1.0 {
            continue;
        }

        // Try 2D Krawczyk existence & uniqueness certification when strictly interior & non-singular!
        if !encl.is_singular {
            let n_box = encl.normal_box();
            let nd = ivl_dot(n_box, dir_ivl);
            if !nd.contains_zero() {
                let u_m = u_box.midpoint();
                let v_m = v_box.midpoint();
                let mid_encl = patch.eval_box(Interval::point(u_m), Interval::point(v_m), cx)?;
                let rel_m = ivl_sub(mid_encl.position, p0);
                let gm = [ivl_dot(rel_m, e1), ivl_dot(rel_m, e2)];

                // 2x2 Jacobian box `J_G(B)` and scalar midpoint inverse `Y`.
                let j00 = ivl_dot(encl.du, e1);
                let j01 = ivl_dot(encl.dv, e1);
                let j10 = ivl_dot(encl.du, e2);
                let j11 = ivl_dot(encl.dv, e2);

                let jm00 = ivl_dot(mid_encl.du, e1).midpoint();
                let jm01 = ivl_dot(mid_encl.dv, e1).midpoint();
                let jm10 = ivl_dot(mid_encl.du, e2).midpoint();
                let jm11 = ivl_dot(mid_encl.dv, e2).midpoint();
                let det_m = jm00 * jm11 - jm01 * jm10;

                if det_m.is_finite() && det_m.abs() > 0.0 {
                    let inv_det = 1.0 / det_m;
                    let y00 = Interval::point(jm11 * inv_det);
                    let y01 = Interval::point(-jm01 * inv_det);
                    let y10 = Interval::point(-jm10 * inv_det);
                    let y11 = Interval::point(jm00 * inv_det);

                    // C = I - Y * J_G(B)
                    let c00 = Interval::point(1.0) - (y00 * j00 + y01 * j10);
                    let c01 = -(y00 * j01 + y01 * j11);
                    let c10 = -(y10 * j00 + y11 * j10);
                    let c11 = Interval::point(1.0) - (y10 * j01 + y11 * j11);

                    let du_box = u_box - Interval::point(u_m);
                    let dv_box = v_box - Interval::point(v_m);
                    let k_u = Interval::point(u_m) - (y00 * gm[0] + y01 * gm[1])
                        + (c00 * du_box + c01 * dv_box);
                    let k_v = Interval::point(v_m) - (y10 * gm[0] + y11 * gm[1])
                        + (c10 * du_box + c11 * dv_box);

                    // Krawczyk exclusion: `K(B) ∩ B = ∅` ⇒ proven zero-free!
                    if k_u.intersect(u_box).is_none() || k_v.intersect(v_box).is_none() {
                        continue;
                    }

                    // Krawczyk strict contraction: `K(B) ⊂ int(B)` ⇒ proven unique simple root
                    // inside `K(B)`! Evaluate trim & ray parameter directly on the tight box `K(B)`.
                    let strictly_inside = k_u.lo() > u_box.lo()
                        && k_u.hi() < u_box.hi()
                        && k_v.lo() > v_box.lo()
                        && k_v.hi() < v_box.hi();
                    if strictly_inside {
                        let k_trim = patch.trim_box(k_u, k_v, cx)?;
                        if k_trim == TrimBoxStatus::AllOutside {
                            // The unique root in `B` lies outside the active trim domain!
                            continue;
                        }
                        let k_encl = patch.eval_box(k_u, k_v, cx)?;
                        let k_t = ivl_dot(ivl_sub(k_encl.position, p0), dir_ivl) / d_dot_d;
                        if k_t.hi() < 0.0 || k_t.lo() > 1.0 {
                            continue;
                        }
                        if k_trim == TrimBoxStatus::AllInside
                            && !k_encl.is_singular
                            && k_t.lo() > 0.0
                            && k_t.hi() < 1.0
                        {
                            let orientation = if nd.hi() < 0.0 {
                                CrossingOrientation::Entering
                            } else {
                                CrossingOrientation::Exiting
                            };
                            let t_mid = k_t.midpoint();
                            out_crossings.push(OrientedCrossing {
                                ray_index,
                                entity_index: patch_index as u32,
                                patch_id: patch.patch_id(),
                                t_interval: k_t,
                                point: ray_point(ray, t_mid),
                                orientation,
                                multiplicity: MultiplicityBound::Exact(1),
                                material_sides: patch.material_sides(),
                                predicate_stage: None,
                            });
                            continue;
                        }
                        // Narrow to `K(B)` if `k_trim == CrossesTrim` or `k_t` straddles 0/1
                        // and `K(B)` meaningfully shrank the box.
                        if k_u.width() < 0.5 * u_box.width() && k_v.width() < 0.5 * v_box.width() {
                            stack.push((k_u, k_v, depth + 1));
                            continue;
                        }
                    } else if let (Some(nu), Some(nv)) =
                        (k_u.intersect(u_box), k_v.intersect(v_box))
                        && (nu.width() < 0.5 * u_box.width() || nv.width() < 0.5 * v_box.width())
                        && depth < budget.max_depth
                    {
                        stack.push((nu, nv, depth + 1));
                        continue;
                    }
                }
            }
        }

        // Subdivide along widest UV axis with a deterministic asymmetric split
        // (`0.4875`) to prevent dyadic boundary-split resonance at `0.5`.
        let uw = u_box.width();
        let vw = v_box.width();
        let can_split = depth < budget.max_depth && uw.max(vw) > budget.min_parameter_width;
        if can_split {
            if uw >= vw {
                let u_split = u_box.lo() + 0.4875 * (u_box.hi() - u_box.lo());
                if u_split > u_box.lo() && u_split < u_box.hi() {
                    stack.push((Interval::new(u_split, u_box.hi()), v_box, depth + 1));
                    stack.push((Interval::new(u_box.lo(), u_split), v_box, depth + 1));
                    continue;
                }
            } else {
                let v_split = v_box.lo() + 0.4875 * (v_box.hi() - v_box.lo());
                if v_split > v_box.lo() && v_split < v_box.hi() {
                    stack.push((u_box, Interval::new(v_split, v_box.hi()), depth + 1));
                    stack.push((u_box, Interval::new(v_box.lo(), v_split), depth + 1));
                    continue;
                }
            }
        }

        // Terminal unresolved box: classify exact ambiguity reason without guessing!
        *ray_ambiguous = true;
        let reason = if encl.is_singular {
            AmbiguityReason::SingularPatchJacobian
        } else if trim == TrimBoxStatus::CrossesTrim {
            AmbiguityReason::TrimCurveBoundary
        } else if ivl_dot(encl.normal_box(), dir_ivl).contains_zero() {
            AmbiguityReason::GrazingOrTangent
        } else if t_box.contains(0.0) || t_box.contains(1.0) {
            AmbiguityReason::EndpointOnBoundary
        } else {
            AmbiguityReason::SubdivisionDepthExhausted
        };
        let loc = Point3::new(
            encl.position[0].midpoint(),
            encl.position[1].midpoint(),
            encl.position[2].midpoint(),
        );
        push_ambiguity(
            ambiguities,
            budget.max_witnesses,
            AmbiguityWitness {
                reason,
                location: loc,
                ray_index: Some(ray_index),
                parameter_interval: t_box.intersect(Interval::new(0.0, 1.0)),
                entities: vec![patch_index as u32],
                detail: format!(
                    "trimmed patch {patch_index} unresolved on ray {ray_index} ({reason:?})"
                ),
            },
        );
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn compare_crossing_lists(
    ray_index: usize,
    ray: RaySegment,
    entity_a: u32,
    list_a: &[OrientedCrossing],
    entity_b: u32,
    list_b: &[OrientedCrossing],
    tol_t: f64,
    budget: &CrossExaminationBudget,
    defects: &mut Vec<DefectWitness>,
) {
    if list_a.len() != list_b.len() {
        push_defect(
            defects,
            budget.max_witnesses,
            DefectWitness {
                kind: DefectKind::RepresentationDisagreement,
                location: midpoint_of(ray.start, ray.end),
                ray_index: Some(ray_index),
                parameter_interval: None,
                offending_entities: vec![entity_a, entity_b],
                measured_winding: None,
                signed_crossing_sum: None,
                detail: format!(
                    "ray {ray_index}: presentation {entity_a} has {} crossings while presentation {entity_b} has {}",
                    list_a.len(),
                    list_b.len()
                ),
            },
        );
        return;
    }
    for (ca, cb) in list_a.iter().zip(list_b.iter()) {
        if ca.orientation != cb.orientation {
            push_defect(
                defects,
                budget.max_witnesses,
                DefectWitness {
                    kind: DefectKind::OrientationReversal,
                    location: ca.point,
                    ray_index: Some(ray_index),
                    parameter_interval: Some(ca.t_interval.hull(cb.t_interval)),
                    offending_entities: vec![entity_a, entity_b],
                    measured_winding: None,
                    signed_crossing_sum: None,
                    detail: format!(
                        "ray {ray_index}: presentations {entity_a} and {entity_b} disagree on crossing orientation ({:?} vs {:?})",
                        ca.orientation, cb.orientation
                    ),
                },
            );
            return;
        }
        let gap = (ca.t_interval.lo() - cb.t_interval.hi())
            .max(cb.t_interval.lo() - ca.t_interval.hi())
            .max(0.0);
        if gap > tol_t {
            push_defect(
                defects,
                budget.max_witnesses,
                DefectWitness {
                    kind: DefectKind::RepresentationDisagreement,
                    location: midpoint_of(ca.point, cb.point),
                    ray_index: Some(ray_index),
                    parameter_interval: Some(ca.t_interval.hull(cb.t_interval)),
                    offending_entities: vec![entity_a, entity_b],
                    measured_winding: None,
                    signed_crossing_sum: None,
                    detail: format!(
                        "ray {ray_index}: presentations {entity_a} and {entity_b} crossing parameters differ by {gap:.3e} > {tol_t:.3e}"
                    ),
                },
            );
            return;
        }
    }
}

// ============================================================================
// Helpers: Exact 2D Coplanar Checks, Winding Classification, Intervals, Hashing
// ============================================================================

fn point_in_triangle_exact(
    q: [f64; 3],
    coords: &[[f64; 3]; 3],
    work: &mut CrossExaminationWork,
) -> bool {
    let Some(drop) = projection_axis(coords) else {
        return true;
    };
    let a = project_pt(coords[0], drop);
    let b = project_pt(coords[1], drop);
    let c = project_pt(coords[2], drop);
    let p = project_pt(q, drop);
    let tri_ori = orient2d(a, b, c);
    let s0 = orient2d(a, b, p);
    let s1 = orient2d(b, c, p);
    let s2 = orient2d(c, a, p);
    work.predicate_calls = work.predicate_calls.saturating_add(4);
    match tri_ori {
        Sign::Positive => s0 != Sign::Negative && s1 != Sign::Negative && s2 != Sign::Negative,
        Sign::Negative => s0 != Sign::Positive && s1 != Sign::Positive && s2 != Sign::Positive,
        Sign::Zero => true,
    }
}

fn coplanar_segment_meets_triangle(
    p0: [f64; 3],
    p1: [f64; 3],
    coords: &[[f64; 3]; 3],
    work: &mut CrossExaminationWork,
) -> bool {
    if point_in_triangle_exact(p0, coords, work) || point_in_triangle_exact(p1, coords, work) {
        return true;
    }
    let Some(drop) = projection_axis(coords) else {
        return true;
    };
    let q0 = project_pt(p0, drop);
    let q1 = project_pt(p1, drop);
    let t = [
        project_pt(coords[0], drop),
        project_pt(coords[1], drop),
        project_pt(coords[2], drop),
    ];
    for e in 0..3 {
        if segments_intersect_2d(q0, q1, t[e], t[(e + 1) % 3], work) {
            return true;
        }
    }
    false
}

fn segments_intersect_2d(
    a: [f64; 2],
    b: [f64; 2],
    c: [f64; 2],
    d: [f64; 2],
    work: &mut CrossExaminationWork,
) -> bool {
    let o1 = orient2d(a, b, c);
    let o2 = orient2d(a, b, d);
    let o3 = orient2d(c, d, a);
    let o4 = orient2d(c, d, b);
    work.predicate_calls = work.predicate_calls.saturating_add(4);

    if o1 != o2 && o3 != o4 {
        return true;
    }
    let on_box = |p: [f64; 2], q: [f64; 2], r: [f64; 2]| {
        r[0] >= p[0].min(q[0])
            && r[0] <= p[0].max(q[0])
            && r[1] >= p[1].min(q[1])
            && r[1] <= p[1].max(q[1])
    };
    (o1 == Sign::Zero && on_box(a, b, c))
        || (o2 == Sign::Zero && on_box(a, b, d))
        || (o3 == Sign::Zero && on_box(c, d, a))
        || (o4 == Sign::Zero && on_box(c, d, b))
}

fn classify_winding_interval(enclosure: Interval) -> WindingClassification {
    if !enclosure.lo().is_finite() || !enclosure.hi().is_finite() {
        return WindingClassification::Ambiguous;
    }
    if enclosure.lo().abs() > 1.0e9 || enclosure.hi().abs() > 1.0e9 {
        return WindingClassification::Ambiguous;
    }
    let f_lo = enclosure.lo().floor();
    let f_hi = enclosure.hi().floor();
    // Strictly between two consecutive integers: NO integer lies in `[lo, hi]`!
    if f_lo == f_hi && enclosure.lo() > f_lo && enclosure.hi() < f_lo + 1.0 {
        return WindingClassification::ProvenNonInteger {
            lower_floor: f_lo as i32,
        };
    }
    // Check if the enclosure isolates a unique integer `k` strictly inside `(k - 0.5, k + 0.5)`.
    let k = enclosure.midpoint().round();
    if enclosure.lo() > k - 0.5 && enclosure.hi() < k + 0.5 && enclosure.contains(k) {
        return WindingClassification::CertifiedInteger(k as i32);
    }
    WindingClassification::Ambiguous
}

fn eval_chart_checked(
    chart_index: usize,
    chart: &dyn Chart,
    point: Point3,
    work: &mut CrossExaminationWork,
    cx: &Cx<'_>,
) -> Result<ChartSample, CrossExamineError> {
    let sample = chart.eval(point, cx);
    work.chart_evaluations = work.chart_evaluations.saturating_add(1);
    check_cancel(cx, "chart-eval")?;
    if !sample.signed_distance.is_finite() {
        return Err(CrossExamineError::NonFiniteChartSample {
            chart_index,
            point,
            value: sample.signed_distance,
        });
    }
    Ok(sample)
}

fn rigorous_trace_interval(
    chart: &dyn Chart,
    point: Point3,
    sample: &ChartSample,
    cx: &Cx<'_>,
) -> Option<Interval> {
    let cert = chart.trace_value_enclosure(point, sample, cx);
    match cert.kind {
        NumericalKind::Exact => {
            if sample.signed_distance.is_finite() {
                Some(Interval::point(sample.signed_distance))
            } else {
                None
            }
        }
        NumericalKind::Enclosure => {
            let (lo, hi) = (cert.lo, cert.hi);
            if lo.is_finite() && hi.is_finite() && lo <= hi {
                Some(Interval::new(lo, hi))
            } else {
                None
            }
        }
        NumericalKind::Estimate | NumericalKind::NoClaim => None,
    }
}

fn finalize_verdict(
    defects: Vec<DefectWitness>,
    ambiguities: Vec<AmbiguityWitness>,
    theorem: CrossExaminationTheorem,
    local_to_global: LocalToGlobalTheoremStatus,
    domain: SamplingDomain,
    positive_cert: NumericalCertificate,
) -> (CrossExaminerVerdict, NumericalCertificate) {
    if !defects.is_empty() {
        (
            CrossExaminerVerdict::Falsified {
                defects,
                local_to_global,
            },
            positive_cert,
        )
    } else if !ambiguities.is_empty() {
        let reason = ambiguities[0].reason;
        (
            CrossExaminerVerdict::Unknown {
                ambiguities,
                reason,
                local_to_global,
            },
            NumericalCertificate::no_claim(),
        )
    } else {
        (
            CrossExaminerVerdict::Corroborated {
                theorem,
                local_to_global,
                domain,
            },
            positive_cert,
        )
    }
}

fn build_independence(
    algorithm: OracleAlgorithm,
    sources: Vec<SourcePresentationId>,
    cfg: &CrossExaminationConfig,
    work: CrossExaminationWork,
) -> IndependenceAuditRecord {
    IndependenceAuditRecord {
        verifier_id: CROSS_EXAMINER_VERIFIER_ID,
        verifier_version: CROSS_EXAMINER_VERIFIER_VERSION,
        interval_semantics_version: INTERVAL_SEMANTICS_VERSION,
        angle_semantics_version: ANGLE_ENCLOSURE_SEMANTICS_VERSION,
        algorithm,
        reuses_sheaf_samples: false,
        reuses_sheaf_candidate_cells: false,
        reuses_sheaf_residuals: false,
        sources,
        budgets_admitted: cfg.budget,
        budgets_consumed: work,
        audit_seed: cfg.audit_seed,
    }
}

fn accumulate_work(dst: &mut CrossExaminationWork, src: CrossExaminationWork) {
    dst.subdivisions = dst.subdivisions.saturating_add(src.subdivisions);
    dst.chart_evaluations = dst.chart_evaluations.saturating_add(src.chart_evaluations);
    dst.predicate_calls = dst.predicate_calls.saturating_add(src.predicate_calls);
    dst.exact_predicate_escalations = dst
        .exact_predicate_escalations
        .saturating_add(src.exact_predicate_escalations);
    dst.solid_angle_terms = dst.solid_angle_terms.saturating_add(src.solid_angle_terms);
    dst.rays_processed = dst.rays_processed.saturating_add(src.rays_processed);
    dst.winding_probes_processed = dst
        .winding_probes_processed
        .saturating_add(src.winding_probes_processed);
}

fn validate_budget(budget: &CrossExaminationBudget) -> Result<(), CrossExamineError> {
    if budget.max_subdivisions == 0 {
        return Err(CrossExamineError::InvalidConfig {
            field: "max_subdivisions",
            reason: "must be positive",
        });
    }
    if budget.max_chart_evaluations == 0 {
        return Err(CrossExamineError::InvalidConfig {
            field: "max_chart_evaluations",
            reason: "must be positive",
        });
    }
    if budget.max_predicate_calls == 0 {
        return Err(CrossExamineError::InvalidConfig {
            field: "max_predicate_calls",
            reason: "must be positive",
        });
    }
    if budget.max_solid_angle_terms == 0 {
        return Err(CrossExamineError::InvalidConfig {
            field: "max_solid_angle_terms",
            reason: "must be positive",
        });
    }
    if budget.max_witnesses == 0 {
        return Err(CrossExamineError::InvalidConfig {
            field: "max_witnesses",
            reason: "must be positive",
        });
    }
    if !budget.min_parameter_width.is_finite()
        || budget.min_parameter_width <= 0.0
        || budget.min_parameter_width >= 1.0
    {
        return Err(CrossExamineError::InvalidConfig {
            field: "min_parameter_width",
            reason: "must be finite and in (0, 1)",
        });
    }
    Ok(())
}

fn validate_config(cfg: &CrossExaminationConfig) -> Result<(), CrossExamineError> {
    validate_budget(&cfg.budget)?;
    if !cfg.representation_agreement_tol_t.is_finite()
        || cfg.representation_agreement_tol_t < 0.0
        || cfg.representation_agreement_tol_t > 1.0
    {
        return Err(CrossExamineError::InvalidConfig {
            field: "representation_agreement_tol_t",
            reason: "must be finite and in [0, 1]",
        });
    }
    Ok(())
}

fn validate_rays(rays: &[RaySegment]) -> Result<(), CrossExamineError> {
    for (ri, &ray) in rays.iter().enumerate() {
        validate_point(ray.start, "ray-start", ri)?;
        validate_point(ray.end, "ray-end", ri)?;
        let d = ray.end.delta_from(ray.start);
        if d.dot(d) == 0.0 {
            return Err(CrossExamineError::DegenerateRay { ray_index: ri });
        }
    }
    Ok(())
}

fn validate_point(point: Point3, context: &'static str, index: usize) -> Result<(), CrossExamineError> {
    let ok = point.x.is_finite()
        && point.y.is_finite()
        && point.z.is_finite()
        && point.x.abs() <= CROSS_EXAMINER_MAX_COORDINATE
        && point.y.abs() <= CROSS_EXAMINER_MAX_COORDINATE
        && point.z.abs() <= CROSS_EXAMINER_MAX_COORDINATE;
    if !ok {
        return Err(CrossExamineError::CoordinateOutOfCertifiedDomain {
            context,
            index,
            point,
        });
    }
    Ok(())
}

fn resolve_domain_with_rays(
    mut base: Aabb,
    rays: &[RaySegment],
    clip: Option<Aabb>,
) -> Result<SamplingDomain, CrossExamineError> {
    for r in rays {
        base = base.union(&Aabb::new(r.start, r.end));
    }
    resolve_finite_domain(base, clip)
}

fn resolve_finite_domain(
    base: Aabb,
    clip: Option<Aabb>,
) -> Result<SamplingDomain, CrossExamineError> {
    if base.is_finite() {
        // Inflate a degenerate flat plane or line by a minimal epsilon only if
        // needed for SamplingDomain's positive-volume admission when clip is None.
        let inflated = if base.min.x == base.max.x
            || base.min.y == base.max.y
            || base.min.z == base.max.z
        {
            base.inflate(1.0e-6)
        } else {
            base
        };
        Ok(SamplingDomain::admit(inflated, clip)?)
    } else {
        Ok(SamplingDomain::admit(base, clip)?)
    }
}

fn check_cancel(cx: &Cx<'_>, stage: &'static str) -> Result<(), CrossExamineError> {
    cx.checkpoint()
        .map_err(|_| CrossExamineError::Cancelled { stage })
}

fn push_defect(dst: &mut Vec<DefectWitness>, cap: usize, w: DefectWitness) {
    if dst.len() < cap {
        dst.push(w);
    }
}

fn push_ambiguity(dst: &mut Vec<AmbiguityWitness>, cap: usize, w: AmbiguityWitness) {
    if dst.len() < cap {
        dst.push(w);
    }
}

fn finite_vec(v: Vec3) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

fn point_to_array(p: Point3) -> [f64; 3] {
    [p.x, p.y, p.z]
}

fn point_to_ivl(p: Point3) -> [Interval; 3] {
    [Interval::point(p.x), Interval::point(p.y), Interval::point(p.z)]
}

fn array_to_ivl(a: [f64; 3]) -> [Interval; 3] {
    [Interval::point(a[0]), Interval::point(a[1]), Interval::point(a[2])]
}

fn vec_to_ivl(v: Vec3) -> [Interval; 3] {
    [Interval::point(v.x), Interval::point(v.y), Interval::point(v.z)]
}

fn ivl_sub(a: [Interval; 3], b: [Interval; 3]) -> [Interval; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn ivl_dot(a: [Interval; 3], b: [Interval; 3]) -> Interval {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn ivl_cross(a: [Interval; 3], b: [Interval; 3]) -> [Interval; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn ivl_norm3(a: [Interval; 3]) -> Interval {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

fn pi_interval() -> Interval {
    Interval::new(
        core::f64::consts::PI.next_down(),
        core::f64::consts::PI.next_up(),
    )
}

fn project_pt(p: [f64; 3], drop: usize) -> [f64; 2] {
    match drop {
        0 => [p[1], p[2]],
        1 => [p[2], p[0]],
        _ => [p[0], p[1]],
    }
}

fn ray_point(ray: RaySegment, t: f64) -> Point3 {
    let one_minus_t = 1.0 - t;
    Point3::new(
        ray.start.x.mul_add(one_minus_t, ray.end.x * t),
        ray.start.y.mul_add(one_minus_t, ray.end.y * t),
        ray.start.z.mul_add(one_minus_t, ray.end.z * t),
    )
}

fn midpoint_of(a: Point3, b: Point3) -> Point3 {
    Point3::new(
        f64::midpoint(a.x, b.x),
        f64::midpoint(a.y, b.y),
        f64::midpoint(a.z, b.z),
    )
}

fn triangle_centroid(c: [[f64; 3]; 3]) -> Point3 {
    Point3::new(
        (c[0][0] + c[1][0] + c[2][0]) / 3.0,
        (c[0][1] + c[1][1] + c[2][1]) / 3.0,
        (c[0][2] + c[1][2] + c[2][2]) / 3.0,
    )
}

fn triangle_aabb(c: [[f64; 3]; 3]) -> Aabb {
    Aabb::new(
        Point3::new(
            c[0][0].min(c[1][0]).min(c[2][0]),
            c[0][1].min(c[1][1]).min(c[2][1]),
            c[0][2].min(c[1][2]).min(c[2][2]),
        ),
        Point3::new(
            c[0][0].max(c[1][0]).max(c[2][0]),
            c[0][1].max(c[1][1]).max(c[2][1]),
            c[0][2].max(c[1][2]).max(c[2][2]),
        ),
    )
}

fn aabbs_overlap(a: &Aabb, b: &Aabb) -> bool {
    a.min.x <= b.max.x
        && a.max.x >= b.min.x
        && a.min.y <= b.max.y
        && a.max.y >= b.min.y
        && a.min.z <= b.max.z
        && a.max.z >= b.min.z
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

/// Deterministic dependency-free dual-lane 128-bit canonical content fingerprint.
struct DualHasher {
    h0: u64,
    h1: u64,
}

impl DualHasher {
    fn new(domain: &str) -> Self {
        let mut h = Self {
            h0: 0xcbf2_9ce4_8422_2325,
            h1: 0x8422_2325_cbf2_9ce4,
        };
        h.write_str(domain);
        h
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.h0 ^= u64::from(b);
            self.h0 = self.h0.wrapping_mul(0x0000_0100_0000_01b3);
            self.h1 = self.h1.wrapping_add(u64::from(b)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            self.h1 ^= self.h1 >> 31;
        }
    }

    fn write_str(&mut self, s: &str) {
        self.write_u64(s.len() as u64);
        self.write_bytes(s.as_bytes());
    }

    fn write_u32(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn write_f64(&mut self, v: f64) {
        // Canonicalize -0.0 to +0.0.
        let bits = if v == 0.0 { 0.0_f64.to_bits() } else { v.to_bits() };
        self.write_u64(bits);
    }

    fn write_point(&mut self, p: Point3) {
        self.write_f64(p.x);
        self.write_f64(p.y);
        self.write_f64(p.z);
    }

    fn write_vec(&mut self, v: Vec3) {
        self.write_f64(v.x);
        self.write_f64(v.y);
        self.write_f64(v.z);
    }

    fn finish_hex(self) -> String {
        format!("{:016x}{:016x}", self.h0, self.h1)
    }
}

fn fingerprint_mesh(label: &str, vertices: &[Point3], triangles: &[OrientedTriangle]) -> String {
    let mut h = DualHasher::new("oriented-boundary-mesh-v1");
    h.write_str(label);
    h.write_u64(vertices.len() as u64);
    for &p in vertices {
        h.write_point(p);
    }
    h.write_u64(triangles.len() as u64);
    for t in triangles {
        for &idx in &t.vertices {
            h.write_u64(idx as u64);
        }
        h.write_u32(t.material_sides.inside.0);
        h.write_u32(t.material_sides.outside.0);
        h.write_u32(t.patch_id);
    }
    h.finish_hex()
}

fn fingerprint_chart(index: usize, chart: &dyn Chart) -> SourcePresentationId {
    let mut h = DualHasher::new("implicit-chart-v1");
    h.write_u64(index as u64);
    h.write_str(chart.name());
    let s = chart.support();
    h.write_point(s.min);
    h.write_point(s.max);
    h.write_u32(match chart.trace_step_claim() {
        TraceStepClaim::NoClaim => 0,
        TraceStepClaim::ExactDistance => 1,
        TraceStepClaim::LipschitzImplicit => 2,
    });
    SourcePresentationId {
        representation: RepresentationKind::ImplicitChart,
        label: chart.name().to_string(),
        fingerprint_hex: h.finish_hex(),
    }
}

fn fingerprint_sheaf_verdict(verdict: &SheafVerdict) -> SourcePresentationId {
    let mut h = DualHasher::new("sheaf-verdict-target-v1");
    let label = match verdict {
        SheafVerdict::Pass {
            worst_mismatch,
            margins,
        } => {
            h.write_u32(1);
            h.write_f64(*worst_mismatch);
            h.write_u64(margins.len() as u64);
            "sheaf-verdict:pass"
        }
        SheafVerdict::Fail {
            interface_violations,
            ..
        } => {
            h.write_u32(2);
            h.write_u64(interface_violations.len() as u64);
            "sheaf-verdict:fail"
        }
        SheafVerdict::Unknown { reported_bounds } => {
            h.write_u32(3);
            h.write_u64(reported_bounds.len() as u64);
            "sheaf-verdict:unknown"
        }
    };
    SourcePresentationId {
        representation: RepresentationKind::SheafVerdictTarget,
        label: label.to_string(),
        fingerprint_hex: h.finish_hex(),
    }
}
