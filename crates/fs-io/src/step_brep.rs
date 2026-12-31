//! Native pure-Rust CAD/STEP AP203/AP214/AP242 `ADVANCED_BREP` interchange
//! (`frankensim-ext-cad-step-interchange-8uxb`):
//!
//! 1. **Import lane (`[S]`):** Parses ISO 10303-21 Part-21 `ADVANCED_BREP_SHAPE_REPRESENTATION`
//!    / `MANIFOLD_SOLID_BREP` solids (exported by OpenCASCADE, SolidWorks, Fusion 360,
//!    Onshape, FreeCAD, Siemens NX, CATIA, Creo) with automatic length-unit scaling
//!    (`SI_UNIT` mm/cm/m/um and `CONVERSION_BASED_UNIT` inch/foot, or any name for one
//!    of these six lengths -> SI metres),
//!    analytic & NURBS curves (`LINE`, `CIRCLE`, `ELLIPSE`, `B_SPLINE_CURVE_WITH_KNOTS`,
//!    `RATIONAL_B_SPLINE_CURVE`, `SURFACE_CURVE`, `SEAM_CURVE`), and analytic & NURBS
//!    surfaces (`PLANE`, `CYLINDRICAL_SURFACE`, `CONICAL_SURFACE`, `SPHERICAL_SURFACE`,
//!    `TOROIDAL_SURFACE`, `B_SPLINE_SURFACE_WITH_KNOTS`, `RATIONAL_B_SPLINE_SURFACE`).
//!    Meshes every face within a stated chord bound (trimmed round and spline faces in
//!    `round_face`).
//!    Performs crack-free shared-edge adaptive tessellation with exact hole bridging
//!    and routes through [`crate::import_step_tessellation`] to produce a receipt-backed
//!    `Evidence<TiledSdf>` while refusing leaky or non-manifold solids with localized
//!    defects.
//! 2. **Export lane (`[F]`):** Emits standards-compliant pure-Rust ISO 10303-21
//!    AP214 (`AUTOMOTIVE_DESIGN`) and AP203 (`CONFIG_CONTROL_DESIGN`) `ADVANCED_BREP`
//!    STEP files from analytic/NURBS B-reps or from any [`fs_geom::Chart`] / `TiledSdf`
//!    via either G⁰-watertight 6-patch bicubic `B_SPLINE_SURFACE_WITH_KNOTS` refit
//!    (star-shaped genus-0 shapes) or topology-preserving B-rep extraction (arbitrary
//!    genus-`g` topology-optimized parts preserving Betti numbers `(b0, b1, b2)`),
//!    carrying a measured Hausdorff deviation receipt (`NumericalKind::Estimate`),
//!    optional built-in export -> re-import round-trip verification, and supplier
//!    manufacturing predicate receipts (minimum wall thickness, casting/molding draft
//!    angle & undercut detection, and drainability).
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`), deterministic (`BTreeMap`/`BTreeSet`
//! only, [`fs_math::det`] transcendentals), resource-bounded, and cancellation-aware
//! via [`fs_exec::Cx`].

use crate::IoError;
use crate::step::{
    ParsedStep, StepDocument, StepEntity, StepHeader, StepInstance, StepLimits,
    StepStructureReceipt, StepValue, parse_step_with_limits, write_step_with_limits,
};
use crate::step_import::{
    StepImportOutcome, StepImportRefusal, StepTessellatorIdentity, import_step_tessellation,
};
use fs_blake3::hash_bytes;
use fs_evidence::{NumericalCertificate, vv::UnitId};
use fs_exec::{Cx, ExecMode};
use fs_geom::router::{ConverterSpec, ErrorModel};
use fs_geom::{Aabb, Chart, Point3, Vec3};
use fs_math::det;
use fs_rep_mesh::{
    Bvh, DcOptions, HalfEdgeMesh, Soup, dual_contour, repair, signed_enclosed_volume,
    triangulate_polygon, winding_exact,
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::f64::consts::{PI, TAU};
use std::fmt::Write as _;

mod round_face;
mod spline_sheet;

use spline_sheet::SplineSheet;

/// Versioned semantics label for the native STEP `ADVANCED_BREP` decoder & tessellator.
pub const STEP_BREP_DECODER_VERSION: &str = "step-advanced-brep-v3";
/// Stable materializer identity stamped on STEP import receipts.
pub const STEP_BREP_MATERIALIZER_NAME: &str = "fs-io-native-step-brep";
/// Versioned semantics label for the pure-Rust STEP `ADVANCED_BREP` exporter.
pub const STEP_BREP_EXPORT_VERSION: &str = "step-advanced-brep-export-v1";
/// Versioned semantics label for the SDF-to-STEP NURBS/B-rep refit pipeline.
pub const STEP_NURBS_REFIT_VERSION: &str = "sdf-to-step-nurbs-brep-v1";
/// Versioned semantics label for supplier manufacturing predicate receipts.
pub const STEP_MANUFACTURING_RECEIPT_VERSION: &str = "step-manufacturing-predicates-v1";

const POLL_STRIDE: usize = 256;
const HARD_MAX_BREP_FACES: usize = 200_000;
const HARD_MAX_BREP_EDGES: usize = 600_000;
const HARD_MAX_BREP_VERTICES: usize = 600_000;
const HARD_MAX_BREP_CONTROL_POINTS: usize = 1_000_000;
const HARD_MAX_BREP_TRIANGLES: usize = 1_000_000;
const HARD_MAX_CURVE_SEGMENTS: usize = 8_192;
const HARD_MAX_SURFACE_GRID: usize = 128;

// ---------------------------------------------------------------------------
// Section 1: Profiles, Units, Rep Router Specs, Limits & Typed Refusals
// ---------------------------------------------------------------------------

/// STEP Application Protocol schema profile supported for native B-rep interchange.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepBrepProfile {
    /// ISO 10303-203 (`CONFIG_CONTROL_DESIGN`).
    Ap203,
    /// ISO 10303-214 (`AUTOMOTIVE_DESIGN`).
    Ap214,
    /// ISO 10303-242 (`AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF`).
    Ap242,
}

impl StepBrepProfile {
    /// Canonical `FILE_SCHEMA` identifier string.
    #[must_use]
    pub const fn schema_identifier(self) -> &'static str {
        match self {
            Self::Ap203 => "CONFIG_CONTROL_DESIGN",
            Self::Ap214 => "AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }",
            Self::Ap242 => "AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF",
        }
    }

    /// Canonical `APPLICATION_PROTOCOL_DEFINITION` protocol name.
    #[must_use]
    pub const fn protocol_name(self) -> &'static str {
        match self {
            Self::Ap203 => "config_control_design",
            Self::Ap214 => "automotive_design",
            Self::Ap242 => "ap242_managed_model_based_3d_engineering",
        }
    }

    /// Standard publication year for `APPLICATION_PROTOCOL_DEFINITION`.
    #[must_use]
    pub const fn protocol_year(self) -> u32 {
        match self {
            Self::Ap203 => 1994,
            Self::Ap214 => 2000,
            Self::Ap242 => 2014,
        }
    }

    /// Stable machine label for receipts.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Ap203 => "ap203",
            Self::Ap214 => "ap214",
            Self::Ap242 => "ap242",
        }
    }
}

/// Linear length unit recognized in STEP `GLOBAL_UNIT_ASSIGNED_CONTEXT`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepLengthUnit {
    /// Micrometre (`1e-6 m`).
    Micrometre,
    /// Millimetre (`1e-3 m`, default for OpenCASCADE/SolidWorks/Fusion 360).
    Millimetre,
    /// Centimetre (`1e-2 m`).
    Centimetre,
    /// SI Metre (`1.0 m`).
    Metre,
    /// International inch (`0.0254 m`).
    Inch,
    /// International foot (`0.3048 m`).
    Foot,
}

impl StepLengthUnit {
    /// Exact multiplicative conversion factor from this unit into SI metres.
    #[must_use]
    pub const fn to_metres(self) -> f64 {
        match self {
            Self::Micrometre => 1e-6,
            Self::Millimetre => 1e-3,
            Self::Centimetre => 1e-2,
            Self::Metre => 1.0,
            Self::Inch => 0.0254,
            Self::Foot => 0.3048,
        }
    }

    /// Stable short symbol for receipts and logs.
    #[must_use]
    pub const fn symbol(self) -> &'static str {
        match self {
            Self::Micrometre => "um",
            Self::Millimetre => "mm",
            Self::Centimetre => "cm",
            Self::Metre => "m",
            Self::Inch => "in",
            Self::Foot => "ft",
        }
    }
}

/// Rep Router edge for `STEP B-rep -> SDF`, including the SDF sampling charge.
#[must_use]
pub fn step_brep_import_converter_spec(combined_error_m: f64) -> ConverterSpec {
    ConverterSpec {
        from: "step-brep".to_string(),
        to: "sdf".to_string(),
        name: "step-brep->sdf/adaptive-tessellate-v2".to_string(),
        base_cost_s: 0.05,
        error: ErrorModel::AdditiveAbs(combined_error_m.max(0.0)),
        certified: false,
    }
}

/// Canonical Rep Router conversion-edge specification for `SDF -> STEP NURBS B-rep`.
#[must_use]
pub fn step_nurbs_refit_export_converter_spec(target_tol_m: f64) -> ConverterSpec {
    ConverterSpec {
        from: "sdf".to_string(),
        to: "step-nurbs-brep".to_string(),
        name: "sdf->step-nurbs-brep/measured-refit-v1".to_string(),
        base_cost_s: 0.15,
        error: ErrorModel::AdditiveAbs(target_tol_m.max(0.0)),
        certified: false,
    }
}

/// Defensive resource and tessellation bounds for STEP `ADVANCED_BREP` decoding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepBrepLimits {
    /// Maximum `ADVANCED_FACE` entities admitted in a single solid.
    pub max_faces: usize,
    /// Maximum unique `EDGE_CURVE` entities admitted in a single solid.
    pub max_edges: usize,
    /// Maximum unique `VERTEX_POINT` entities admitted in a single solid.
    pub max_vertices: usize,
    /// Maximum total B-spline control points across all curves and surfaces.
    pub max_control_points: usize,
    /// Maximum tessellated output triangles admitted.
    pub max_output_triangles: usize,
    /// Maximum allowable chordal sagitta deviation in SI metres for curved
    /// edge and surface tessellation.
    pub chord_tol_m: f64,
    /// Minimum polyline segments around a full `2*pi` closed circle/ellipse.
    pub min_circle_segments: usize,
    /// Maximum polyline segments along any single curved edge.
    pub max_curve_segments: usize,
    /// Maximum interior UV subdivisions per axis on a single curved surface patch.
    pub max_surface_grid: usize,
    /// Underlying Part-21 syntax limits.
    pub syntax_limits: StepLimits,
}

impl Default for StepBrepLimits {
    fn default() -> Self {
        Self {
            max_faces: 50_000,
            max_edges: 150_000,
            max_vertices: 150_000,
            max_control_points: 250_000,
            max_output_triangles: 500_000,
            chord_tol_m: 1e-4,
            min_circle_segments: 24,
            max_curve_segments: 256,
            max_surface_grid: 64,
            syntax_limits: StepLimits::default(),
        }
    }
}

impl StepBrepLimits {
    fn validate(&self, source_fingerprint: u64) -> Result<(), StepBrepRefusal> {
        if self.max_faces == 0 || self.max_faces > HARD_MAX_BREP_FACES {
            return Err(StepBrepRefusal::Resource {
                source_fingerprint,
                stage: "limits",
                what: format!("max_faces {} outside 1..={HARD_MAX_BREP_FACES}", self.max_faces),
            });
        }
        if self.max_edges == 0 || self.max_edges > HARD_MAX_BREP_EDGES {
            return Err(StepBrepRefusal::Resource {
                source_fingerprint,
                stage: "limits",
                what: format!("max_edges {} outside 1..={HARD_MAX_BREP_EDGES}", self.max_edges),
            });
        }
        if self.max_vertices == 0 || self.max_vertices > HARD_MAX_BREP_VERTICES {
            return Err(StepBrepRefusal::Resource {
                source_fingerprint,
                stage: "limits",
                what: format!(
                    "max_vertices {} outside 1..={HARD_MAX_BREP_VERTICES}",
                    self.max_vertices
                ),
            });
        }
        if self.max_control_points == 0 || self.max_control_points > HARD_MAX_BREP_CONTROL_POINTS {
            return Err(StepBrepRefusal::Resource {
                source_fingerprint,
                stage: "limits",
                what: format!(
                    "max_control_points {} outside 1..={HARD_MAX_BREP_CONTROL_POINTS}",
                    self.max_control_points
                ),
            });
        }
        if self.max_output_triangles == 0 || self.max_output_triangles > HARD_MAX_BREP_TRIANGLES {
            return Err(StepBrepRefusal::Resource {
                source_fingerprint,
                stage: "limits",
                what: format!(
                    "max_output_triangles {} outside 1..={HARD_MAX_BREP_TRIANGLES}",
                    self.max_output_triangles
                ),
            });
        }
        if !(self.chord_tol_m.is_finite() && self.chord_tol_m > 0.0) {
            return Err(StepBrepRefusal::Resource {
                source_fingerprint,
                stage: "limits",
                what: format!("chord_tol_m {} must be finite and positive", self.chord_tol_m),
            });
        }
        if self.min_circle_segments < 8 || self.min_circle_segments > HARD_MAX_CURVE_SEGMENTS {
            return Err(StepBrepRefusal::Resource {
                source_fingerprint,
                stage: "limits",
                what: format!(
                    "min_circle_segments {} outside 8..={HARD_MAX_CURVE_SEGMENTS}",
                    self.min_circle_segments
                ),
            });
        }
        if self.max_curve_segments < self.min_circle_segments
            || self.max_curve_segments > HARD_MAX_CURVE_SEGMENTS
        {
            return Err(StepBrepRefusal::Resource {
                source_fingerprint,
                stage: "limits",
                what: format!(
                    "max_curve_segments {} outside {}..={HARD_MAX_CURVE_SEGMENTS}",
                    self.max_curve_segments, self.min_circle_segments
                ),
            });
        }
        if self.max_surface_grid < 2 || self.max_surface_grid > HARD_MAX_SURFACE_GRID {
            return Err(StepBrepRefusal::Resource {
                source_fingerprint,
                stage: "limits",
                what: format!(
                    "max_surface_grid {} outside 2..={HARD_MAX_SURFACE_GRID}",
                    self.max_surface_grid
                ),
            });
        }
        Ok(())
    }
}

/// Structured fail-closed error surface for native STEP B-rep import, refit, and export.
#[derive(Debug, Clone, PartialEq)]
pub enum StepBrepRefusal {
    /// Underlying Part-21 syntax parser or writer failed.
    Syntax(IoError),
    /// `FILE_SCHEMA` is missing, unrecognized, or ambiguous.
    Schema {
        /// Exact-source syntax fingerprint.
        source_fingerprint: u64,
        /// Actionable diagnosis.
        what: String,
    },
    /// Unit declaration in `GLOBAL_UNIT_ASSIGNED_CONTEXT` is missing, inconsistent, or unsupported.
    Unit {
        /// Exact-source syntax fingerprint.
        source_fingerprint: u64,
        /// Actionable diagnosis.
        what: String,
    },
    /// A root-reachable STEP entity has an invalid or unsupported shape.
    Entity {
        /// Exact-source syntax fingerprint.
        source_fingerprint: u64,
        /// Offending Part-21 instance ID.
        instance_id: u64,
        /// Stable relationship path from the solid root.
        relationship: &'static str,
        /// Actionable diagnosis.
        what: String,
    },
    /// Geometric degeneracy, non-manifold trim loop, or tessellation failure.
    Geometry {
        /// Exact-source syntax fingerprint.
        source_fingerprint: u64,
        /// Pipeline stage.
        stage: &'static str,
        /// Actionable diagnosis.
        what: String,
    },
    /// Resource, iteration, or memory cap refused the operation.
    Resource {
        /// Exact-source syntax fingerprint.
        source_fingerprint: u64,
        /// Pipeline stage.
        stage: &'static str,
        /// Actionable diagnosis.
        what: String,
    },
    /// Downstream quarantined STEP-to-SDF handoff refused the tessellation.
    Import(Box<StepImportRefusal>),
    /// SDF refit or round-trip verification failed.
    Refit {
        /// Refit stage.
        stage: &'static str,
        /// Actionable diagnosis.
        what: String,
    },
    /// Caller execution context observed cancellation before publication.
    Cancelled {
        /// Pipeline stage.
        stage: &'static str,
    },
}

impl core::fmt::Display for StepBrepRefusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Syntax(err) => write!(f, "STEP B-rep syntax error: {err}"),
            Self::Schema { what, .. } => write!(f, "STEP B-rep schema refused: {what}"),
            Self::Unit { what, .. } => write!(f, "STEP B-rep unit refused: {what}"),
            Self::Entity {
                instance_id,
                relationship,
                what,
                ..
            } => write!(
                f,
                "STEP B-rep entity #{instance_id} at {relationship} refused: {what}"
            ),
            Self::Geometry { stage, what, .. } => {
                write!(f, "STEP B-rep geometry failed at {stage}: {what}")
            }
            Self::Resource { stage, what, .. } => {
                write!(f, "STEP B-rep resource cap exceeded at {stage}: {what}")
            }
            Self::Import(err) => write!(f, "STEP B-rep SDF import refused: {err}"),
            Self::Refit { stage, what } => write!(f, "STEP B-rep refit failed at {stage}: {what}"),
            Self::Cancelled { stage } => write!(f, "STEP B-rep cancelled at {stage}"),
        }
    }
}

impl std::error::Error for StepBrepRefusal {}

impl From<IoError> for StepBrepRefusal {
    fn from(value: IoError) -> Self {
        Self::Syntax(value)
    }
}

fn check_cx(cx: &Cx<'_>, stage: &'static str) -> Result<(), StepBrepRefusal> {
    if cx.checkpoint().is_err() {
        return Err(StepBrepRefusal::Cancelled { stage });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Section 2: Native Analytic + Rational B-Spline B-Rep Data Model
// ---------------------------------------------------------------------------

/// Clamped or general rational B-spline 3D curve (`B_SPLINE_CURVE_WITH_KNOTS`).
#[derive(Debug, Clone, PartialEq)]
pub struct StepBSplineCurve {
    /// Polynomial degree `p >= 1`.
    pub degree: usize,
    /// Control points in SI metres (`len >= degree + 1`).
    pub control_points: Vec<Point3>,
    /// Positive rational weights (same length as `control_points`; all `1.0` if non-rational).
    pub weights: Vec<f64>,
    /// Full expanded non-decreasing knot vector (`len == control_points.len() + degree + 1`).
    pub knots: Vec<f64>,
    /// Whether the curve is closed (`CLOSED_CURVE`).
    pub closed: bool,
}

impl StepBSplineCurve {
    /// Validate invariants (`degree >= 1`, finite positive weights, valid non-decreasing knot vector).
    ///
    /// # Errors
    /// Returns [`StepBrepRefusal::Geometry`] on invalid B-spline parameters.
    pub fn validate(&self, source_fingerprint: u64) -> Result<(), StepBrepRefusal> {
        if self.degree == 0 || self.control_points.len() <= self.degree {
            return Err(StepBrepRefusal::Geometry {
                source_fingerprint,
                stage: "bspline_curve_validate",
                what: format!(
                    "degree {} requires at least {} control points, got {}",
                    self.degree,
                    self.degree + 1,
                    self.control_points.len()
                ),
            });
        }
        if self.weights.len() != self.control_points.len() {
            return Err(StepBrepRefusal::Geometry {
                source_fingerprint,
                stage: "bspline_curve_validate",
                what: "B-spline curve weights length mismatches control_points length".to_string(),
            });
        }
        let expected_knots = self.control_points.len() + self.degree + 1;
        if self.knots.len() != expected_knots {
            return Err(StepBrepRefusal::Geometry {
                source_fingerprint,
                stage: "bspline_curve_validate",
                what: format!(
                    "B-spline curve knot count {} != control_points + degree + 1 ({expected_knots})",
                    self.knots.len()
                ),
            });
        }
        for &p in &self.control_points {
            if !point_is_finite(p) {
                return Err(StepBrepRefusal::Geometry {
                    source_fingerprint,
                    stage: "bspline_curve_validate",
                    what: "B-spline curve contains non-finite control point".to_string(),
                });
            }
        }
        for &w in &self.weights {
            if !(w.is_finite() && w > 0.0) {
                return Err(StepBrepRefusal::Geometry {
                    source_fingerprint,
                    stage: "bspline_curve_validate",
                    what: "B-spline curve weights must be finite and strictly positive".to_string(),
                });
            }
        }
        for k in 0..self.knots.len() {
            if !self.knots[k].is_finite() {
                return Err(StepBrepRefusal::Geometry {
                    source_fingerprint,
                    stage: "bspline_curve_validate",
                    what: "B-spline curve knot vector contains non-finite value".to_string(),
                });
            }
            if k > 0 && self.knots[k] < self.knots[k - 1] {
                return Err(StepBrepRefusal::Geometry {
                    source_fingerprint,
                    stage: "bspline_curve_validate",
                    what: "B-spline curve knot vector is not non-decreasing".to_string(),
                });
            }
        }
        if self.domain().1 <= self.domain().0 {
            return Err(StepBrepRefusal::Geometry {
                source_fingerprint,
                stage: "bspline_curve_validate",
                what: "B-spline curve has empty parameter domain".to_string(),
            });
        }
        Ok(())
    }

    /// Valid active parameter domain `[t_min, t_max]`.
    #[must_use]
    pub fn domain(&self) -> (f64, f64) {
        let n = self.control_points.len();
        (self.knots[self.degree], self.knots[n])
    }

    /// Whether any rational weight differs from `1.0`.
    #[must_use]
    pub fn is_rational(&self) -> bool {
        self.weights.iter().any(|&w| (w - 1.0).abs() > 1e-14)
    }

    /// Evaluate the rational B-spline curve at parameter `t` using exact Cox-de Boor basis.
    #[must_use]
    pub fn eval(&self, t: f64) -> Point3 {
        let (t0, t1) = self.domain();
        let tc = t.clamp(t0, t1);
        let n = self.control_points.len();
        let p = self.degree;
        let span = find_knot_span(n, p, tc, &self.knots);
        let basis = eval_bspline_basis(span, tc, p, &self.knots);
        let mut x = 0.0_f64;
        let mut y = 0.0_f64;
        let mut z = 0.0_f64;
        let mut w_sum = 0.0_f64;
        for (j, &nj) in basis.iter().enumerate() {
            let idx = span - p + j;
            let w = self.weights[idx] * nj;
            let cp = self.control_points[idx];
            x += w * cp.x;
            y += w * cp.y;
            z += w * cp.z;
            w_sum += w;
        }
        if w_sum > 0.0 {
            Point3::new(x / w_sum, y / w_sum, z / w_sum)
        } else {
            self.control_points[0]
        }
    }
}

/// Tensor-product rational B-spline surface (`B_SPLINE_SURFACE_WITH_KNOTS` / `RATIONAL_B_SPLINE_SURFACE`).
#[derive(Debug, Clone, PartialEq)]
pub struct StepBSplineSurface {
    /// Polynomial degree in `u` (`>= 1`).
    pub degree_u: usize,
    /// Polynomial degree in `v` (`>= 1`).
    pub degree_v: usize,
    /// Row-major grid of control points `control_points[iu][iv]` in SI metres (`nu x nv`).
    pub control_points: Vec<Vec<Point3>>,
    /// Row-major grid of strictly positive rational weights `weights[iu][iv]` (`nu x nv`).
    pub weights: Vec<Vec<f64>>,
    /// Expanded non-decreasing `u` knot vector (`len == nu + degree_u + 1`).
    pub knots_u: Vec<f64>,
    /// Expanded non-decreasing `v` knot vector (`len == nv + degree_v + 1`).
    pub knots_v: Vec<f64>,
    /// Whether the surface closes in `u`.
    pub u_closed: bool,
    /// Whether the surface closes in `v`.
    pub v_closed: bool,
}

impl StepBSplineSurface {
    /// Validate invariants of the tensor-product rational B-spline surface.
    ///
    /// # Errors
    /// Returns [`StepBrepRefusal::Geometry`] if dimensions, weights, or knots are invalid.
    pub fn validate(&self, source_fingerprint: u64) -> Result<(), StepBrepRefusal> {
        let nu = self.control_points.len();
        let nv = self.control_points.first().map_or(0, Vec::len);
        if self.degree_u == 0 || self.degree_v == 0 || nu <= self.degree_u || nv <= self.degree_v {
            return Err(StepBrepRefusal::Geometry {
                source_fingerprint,
                stage: "bspline_surface_validate",
                what: format!(
                    "B-spline surface degrees ({}, {}) incompatible with control grid ({nu} x {nv})",
                    self.degree_u, self.degree_v
                ),
            });
        }
        if self.weights.len() != nu {
            return Err(StepBrepRefusal::Geometry {
                source_fingerprint,
                stage: "bspline_surface_validate",
                what: "B-spline surface weights row count mismatches control_points".to_string(),
            });
        }
        for (row_cp, row_w) in self.control_points.iter().zip(self.weights.iter()) {
            if row_cp.len() != nv || row_w.len() != nv {
                return Err(StepBrepRefusal::Geometry {
                    source_fingerprint,
                    stage: "bspline_surface_validate",
                    what: "B-spline surface has ragged control_points or weights rows".to_string(),
                });
            }
            for &p in row_cp {
                if !point_is_finite(p) {
                    return Err(StepBrepRefusal::Geometry {
                        source_fingerprint,
                        stage: "bspline_surface_validate",
                        what: "B-spline surface contains non-finite control point".to_string(),
                    });
                }
            }
            for &w in row_w {
                if !(w.is_finite() && w > 0.0) {
                    return Err(StepBrepRefusal::Geometry {
                        source_fingerprint,
                        stage: "bspline_surface_validate",
                        what: "B-spline surface weights must be finite and strictly positive"
                            .to_string(),
                    });
                }
            }
        }
        if self.knots_u.len() != nu + self.degree_u + 1
            || self.knots_v.len() != nv + self.degree_v + 1
        {
            return Err(StepBrepRefusal::Geometry {
                source_fingerprint,
                stage: "bspline_surface_validate",
                what: "B-spline surface knot vector length mismatches control grid and degree"
                    .to_string(),
            });
        }
        for knots in [&self.knots_u, &self.knots_v] {
            for k in 0..knots.len() {
                if !knots[k].is_finite() || (k > 0 && knots[k] < knots[k - 1]) {
                    return Err(StepBrepRefusal::Geometry {
                        source_fingerprint,
                        stage: "bspline_surface_validate",
                        what: "B-spline surface knot vector must be finite and non-decreasing"
                            .to_string(),
                    });
                }
            }
        }
        let ((u0, u1), (v0, v1)) = self.domain();
        if u1 <= u0 || v1 <= v0 {
            return Err(StepBrepRefusal::Geometry {
                source_fingerprint,
                stage: "bspline_surface_validate",
                what: "B-spline surface has empty parameter domain".to_string(),
            });
        }
        Ok(())
    }

    /// Control grid dimensions `(nu, nv)`.
    #[must_use]
    pub fn dims(&self) -> (usize, usize) {
        (
            self.control_points.len(),
            self.control_points.first().map_or(0, Vec::len),
        )
    }

    /// Active parameter domain `((u_min, u_max), (v_min, v_max))`.
    #[must_use]
    pub fn domain(&self) -> ((f64, f64), (f64, f64)) {
        let (nu, nv) = self.dims();
        (
            (self.knots_u[self.degree_u], self.knots_u[nu]),
            (self.knots_v[self.degree_v], self.knots_v[nv]),
        )
    }

    /// Whether any control-point weight differs from `1.0`.
    #[must_use]
    pub fn is_rational(&self) -> bool {
        self.weights
            .iter()
            .flat_map(|row| row.iter())
            .any(|&w| (w - 1.0).abs() > 1e-14)
    }

    /// Evaluate the tensor-product rational B-spline surface at `(u, v)`.
    #[must_use]
    pub fn eval(&self, u: f64, v: f64) -> Point3 {
        let ((u0, u1), (v0, v1)) = self.domain();
        let uc = u.clamp(u0, u1);
        let vc = v.clamp(v0, v1);
        let (nu, nv) = self.dims();
        let pu = self.degree_u;
        let pv = self.degree_v;
        let su = find_knot_span(nu, pu, uc, &self.knots_u);
        let sv = find_knot_span(nv, pv, vc, &self.knots_v);
        let bu = eval_bspline_basis(su, uc, pu, &self.knots_u);
        let bv = eval_bspline_basis(sv, vc, pv, &self.knots_v);

        let mut x = 0.0_f64;
        let mut y = 0.0_f64;
        let mut z = 0.0_f64;
        let mut w_sum = 0.0_f64;
        for (i, &bi) in bu.iter().enumerate() {
            let iu = su - pu + i;
            let row_cp = &self.control_points[iu];
            let row_w = &self.weights[iu];
            for (j, &bj) in bv.iter().enumerate() {
                let iv = sv - pv + j;
                let w = bi * bj * row_w[iv];
                let cp = row_cp[iv];
                x += w * cp.x;
                y += w * cp.y;
                z += w * cp.z;
                w_sum += w;
            }
        }
        if w_sum > 0.0 {
            Point3::new(x / w_sum, y / w_sum, z / w_sum)
        } else {
            self.control_points[0][0]
        }
    }

    /// Evaluate surface point and approximate unit outward normal `dS/du x dS/dv` at `(u, v)`.
    #[must_use]
    pub fn eval_with_normal(&self, u: f64, v: f64) -> (Point3, Vec3) {
        let ((u0, u1), (v0, v1)) = self.domain();
        let eps_u = ((u1 - u0) * 1e-6).max(1e-9);
        let eps_v = ((v1 - v0) * 1e-6).max(1e-9);
        let uc = u.clamp(u0, u1);
        let vc = v.clamp(v0, v1);
        let p = self.eval(uc, vc);
        let du = if uc + eps_u <= u1 && uc - eps_u >= u0 {
            self.eval(uc + eps_u, vc)
                .delta_from(self.eval(uc - eps_u, vc))
                .scale(0.5 / eps_u)
        } else if uc + eps_u <= u1 {
            self.eval(uc + eps_u, vc).delta_from(p).scale(1.0 / eps_u)
        } else {
            p.delta_from(self.eval(uc - eps_u, vc)).scale(1.0 / eps_u)
        };
        let dv = if vc + eps_v <= v1 && vc - eps_v >= v0 {
            self.eval(uc, vc + eps_v)
                .delta_from(self.eval(uc, vc - eps_v))
                .scale(0.5 / eps_v)
        } else if vc + eps_v <= v1 {
            self.eval(uc, vc + eps_v).delta_from(p).scale(1.0 / eps_v)
        } else {
            p.delta_from(self.eval(uc, vc - eps_v)).scale(1.0 / eps_v)
        };
        let n = cross(du, dv);
        let len = det::sqrt(n.dot(n));
        let unit = if len > 0.0 {
            n.scale(1.0 / len)
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        };
        (p, unit)
    }
}

/// 3D curve geometry admitted on STEP `EDGE_CURVE` entities (coordinates in SI metres).
#[derive(Debug, Clone, PartialEq)]
pub enum StepBrepCurve {
    /// Straight line segment (`LINE`).
    Line {
        /// Reference point on the line.
        origin: Point3,
        /// Unit direction vector.
        dir: Vec3,
    },
    /// Circular arc or full closed circle (`CIRCLE`).
    Circle {
        /// Circle center.
        center: Point3,
        /// Unit normal axis of circle plane.
        axis: Vec3,
        /// Unit local X direction (`theta = 0`).
        x_dir: Vec3,
        /// Unit local Y direction (`axis x x_dir`, `theta = pi/2`).
        y_dir: Vec3,
        /// Strictly positive radius in SI metres.
        radius: f64,
    },
    /// Elliptical arc or full closed ellipse (`ELLIPSE`).
    Ellipse {
        /// Ellipse center.
        center: Point3,
        /// Unit normal axis.
        axis: Vec3,
        /// Unit semi-axis-1 direction (`theta = 0`).
        x_dir: Vec3,
        /// Unit semi-axis-2 direction (`theta = pi/2`).
        y_dir: Vec3,
        /// Semi-axis length along `x_dir` (metres).
        semi_axis_1: f64,
        /// Semi-axis length along `y_dir` (metres).
        semi_axis_2: f64,
    },
    /// Rational or polynomial B-spline curve (`B_SPLINE_CURVE_WITH_KNOTS`).
    BSpline(StepBSplineCurve),
}

/// 3D surface geometry admitted on STEP `ADVANCED_FACE` entities (coordinates in SI metres).
#[derive(Debug, Clone, PartialEq)]
pub enum StepBrepSurface {
    /// Infinite plane (`PLANE`).
    Plane {
        /// Placement origin.
        origin: Point3,
        /// Unit surface normal (`x_dir x y_dir`).
        normal: Vec3,
        /// Unit local X basis vector.
        x_dir: Vec3,
        /// Unit local Y basis vector.
        y_dir: Vec3,
    },
    /// Right circular cylinder (`CYLINDRICAL_SURFACE`).
    Cylinder {
        /// Placement origin on cylinder axis.
        origin: Point3,
        /// Unit cylinder axis.
        axis: Vec3,
        /// Unit radial X direction (`theta = 0`).
        x_dir: Vec3,
        /// Unit radial Y direction (`theta = pi/2`).
        y_dir: Vec3,
        /// Strictly positive radius in SI metres.
        radius: f64,
    },
    /// Right circular cone (`CONICAL_SURFACE`).
    Cone {
        /// Reference circle center on cone axis (`v = 0`).
        origin: Point3,
        /// Unit cone axis.
        axis: Vec3,
        /// Unit radial X direction.
        x_dir: Vec3,
        /// Unit radial Y direction.
        y_dir: Vec3,
        /// Base radius at `v = 0` in SI metres (`>= 0`).
        radius: f64,
        /// Half-apex angle in radians (`radius(v) = radius + v * tan(semi_angle_rad)`).
        semi_angle_rad: f64,
    },
    /// Sphere (`SPHERICAL_SURFACE`).
    Sphere {
        /// Sphere center.
        center: Point3,
        /// Unit polar Z axis.
        axis: Vec3,
        /// Unit equatorial X direction (`theta = 0, phi = 0`).
        x_dir: Vec3,
        /// Unit equatorial Y direction.
        y_dir: Vec3,
        /// Strictly positive radius in SI metres.
        radius: f64,
    },
    /// Torus (`TOROIDAL_SURFACE`).
    Torus {
        /// Torus center.
        center: Point3,
        /// Unit symmetry axis.
        axis: Vec3,
        /// Unit X direction in major circle plane.
        x_dir: Vec3,
        /// Unit Y direction in major circle plane.
        y_dir: Vec3,
        /// Major radius (center to tube centerline) in SI metres.
        major_radius: f64,
        /// Minor tube radius in SI metres.
        minor_radius: f64,
    },
    /// Rational or polynomial tensor-product B-spline surface (`B_SPLINE_SURFACE_WITH_KNOTS`).
    BSpline(StepBSplineSurface),
}

impl StepBrepSurface {
    /// Stable surface-kind label for receipts and diagnostics.
    #[must_use]
    pub const fn kind_label(&self) -> &'static str {
        match self {
            Self::Plane { .. } => "plane",
            Self::Cylinder { .. } => "cylinder",
            Self::Cone { .. } => "cone",
            Self::Sphere { .. } => "sphere",
            Self::Torus { .. } => "torus",
            Self::BSpline(_) => "bspline",
        }
    }

    /// Evaluate a point on the surface at `(u, v)`.
    #[must_use]
    pub fn eval_uv(&self, u: f64, v: f64) -> Point3 {
        match self {
            Self::Plane {
                origin,
                x_dir,
                y_dir,
                ..
            } => origin.offset(x_dir.scale(u)).offset(y_dir.scale(v)),
            Self::Cylinder {
                origin,
                axis,
                x_dir,
                y_dir,
                radius,
            } => {
                let (s, c) = det::sin_cos(u);
                let radial = vec_add(x_dir.scale(c * *radius), y_dir.scale(s * *radius));
                origin.offset(radial).offset(axis.scale(v))
            }
            Self::Cone {
                origin,
                axis,
                x_dir,
                y_dir,
                radius,
                semi_angle_rad,
            } => {
                let r = (*radius + v * det::tan(*semi_angle_rad)).max(0.0);
                let (s, c) = det::sin_cos(u);
                let radial = vec_add(x_dir.scale(c * r), y_dir.scale(s * r));
                origin.offset(radial).offset(axis.scale(v))
            }
            Self::Sphere {
                center,
                axis,
                x_dir,
                y_dir,
                radius,
            } => {
                let (su, cu) = det::sin_cos(u);
                let (sv, cv) = det::sin_cos(v);
                let eq = vec_add(
                    x_dir.scale(cu * cv * *radius),
                    y_dir.scale(su * cv * *radius),
                );
                center.offset(eq).offset(axis.scale(sv * *radius))
            }
            Self::Torus {
                center,
                axis,
                x_dir,
                y_dir,
                major_radius,
                minor_radius,
            } => {
                let (su, cu) = det::sin_cos(u);
                let (sv, cv) = det::sin_cos(v);
                let r = *major_radius + *minor_radius * cv;
                let radial = vec_add(x_dir.scale(cu * r), y_dir.scale(su * r));
                center.offset(radial).offset(axis.scale(*minor_radius * sv))
            }
            Self::BSpline(surf) => surf.eval(u, v),
        }
    }

    /// Evaluate the natural unit surface normal at `(u, v)` before applying `face.same_sense`.
    #[must_use]
    pub fn natural_normal_uv(&self, u: f64, v: f64) -> Vec3 {
        match self {
            Self::Plane { normal, .. } => *normal,
            Self::Cylinder { x_dir, y_dir, .. } => {
                let (s, c) = det::sin_cos(u);
                vec_add(x_dir.scale(c), y_dir.scale(s))
            }
            Self::Cone {
                axis,
                x_dir,
                y_dir,
                semi_angle_rad,
                ..
            } => {
                let (s, c) = det::sin_cos(u);
                let (sa, ca) = det::sin_cos(*semi_angle_rad);
                let radial = vec_add(x_dir.scale(c), y_dir.scale(s));
                vec_add(radial.scale(ca), axis.scale(-sa))
            }
            Self::Sphere {
                axis, x_dir, y_dir, ..
            } => {
                let (su, cu) = det::sin_cos(u);
                let (sv, cv) = det::sin_cos(v);
                vec_add(
                    vec_add(x_dir.scale(cu * cv), y_dir.scale(su * cv)),
                    axis.scale(sv),
                )
            }
            Self::Torus {
                axis, x_dir, y_dir, ..
            } => {
                let (su, cu) = det::sin_cos(u);
                let (sv, cv) = det::sin_cos(v);
                let radial = vec_add(x_dir.scale(cu), y_dir.scale(su));
                vec_add(radial.scale(cv), axis.scale(sv))
            }
            Self::BSpline(surf) => surf.eval_with_normal(u, v).1,
        }
    }
}

/// Topological vertex in a STEP B-rep solid (position in SI metres).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepBrepVertex {
    /// Source STEP instance ID (or synthetic export ID).
    pub step_id: u64,
    /// 3D coordinates in SI metres.
    pub position: Point3,
}

/// Topological edge in a STEP B-rep solid (`EDGE_CURVE`).
#[derive(Debug, Clone, PartialEq)]
pub struct StepBrepEdge {
    /// Source STEP instance ID (or synthetic export ID).
    pub step_id: u64,
    /// Start vertex index into `StepBrepSolid::vertices`.
    pub start_vertex: usize,
    /// End vertex index into `StepBrepSolid::vertices`.
    pub end_vertex: usize,
    /// Underlying 3D curve geometry.
    pub curve: StepBrepCurve,
    /// STEP `same_sense` flag relating edge direction to curve parameterization.
    pub same_sense: bool,
}

/// Oriented edge reference inside an `EDGE_LOOP`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepBrepOrientedEdge {
    /// Edge index into `StepBrepSolid::edges`.
    pub edge_index: usize,
    /// `true` traverses `start_vertex -> end_vertex`; `false` reverses it.
    pub forward: bool,
}

/// Closed boundary loop on an `ADVANCED_FACE` (`FACE_OUTER_BOUND` or `FACE_BOUND`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepBrepLoop {
    /// Whether explicitly tagged `FACE_OUTER_BOUND` in STEP (`false` for generic `FACE_BOUND`).
    pub is_explicit_outer: bool,
    /// STEP `orientation` flag on the `FACE_BOUND`.
    pub orientation: bool,
    /// Ordered oriented edges forming a closed loop.
    pub edges: Vec<StepBrepOrientedEdge>,
}

/// Trimmed B-rep face (`ADVANCED_FACE`).
#[derive(Debug, Clone, PartialEq)]
pub struct StepBrepFace {
    /// Source STEP instance ID (or synthetic export ID).
    pub step_id: u64,
    /// Underlying geometric surface.
    pub surface: StepBrepSurface,
    /// STEP `same_sense` flag (`true`: outward normal matches natural surface normal).
    pub same_sense: bool,
    /// Boundary loops (outer boundary plus any inner hole loops).
    pub loops: Vec<StepBrepLoop>,
}

/// Pure-Rust representation of a closed STEP `MANIFOLD_SOLID_BREP` or `BREP_WITH_VOIDS` in SI metres.
#[derive(Debug, Clone, PartialEq)]
pub struct StepBrepSolid {
    /// Product/solid name.
    pub name: String,
    /// Topological vertices.
    pub vertices: Vec<StepBrepVertex>,
    /// Unique topological edges.
    pub edges: Vec<StepBrepEdge>,
    /// Trimmed faces forming the closed shell, then those round each enclosed cavity.
    pub faces: Vec<StepBrepFace>,
    /// Where the faces of each cavity begin among `faces`, in order. They look out of the cavity, like
    /// those of a solid of its shape.
    pub voids: Vec<usize>,
}

/// Receipt emitted alongside a decoded native STEP `ADVANCED_BREP`.
#[derive(Debug, Clone, PartialEq)]
pub struct StepBrepDecodeReceipt {
    /// Exact-source syntax fingerprint.
    pub source_fingerprint: u64,
    /// Recognized STEP AP profile.
    pub profile: StepBrepProfile,
    /// Original length unit declared in STEP before conversion to SI metres.
    pub source_unit: StepLengthUnit,
    /// Selected `MANIFOLD_SOLID_BREP` or `BREP_WITH_VOIDS` Part-21 instance ID.
    pub solid_step_id: u64,
    /// Part-21 instance ID of the outer `CLOSED_SHELL`.
    pub shell_step_id: u64,
    /// Counts of vertices, unique edges, and faces.
    pub vertex_count: usize,
    /// Unique edge count.
    pub edge_count: usize,
    /// Face count.
    pub face_count: usize,
    /// Deterministic count of faces per geometric surface kind.
    pub face_counts_by_kind: BTreeMap<String, usize>,
}

/// Decoded native STEP `ADVANCED_BREP` solid bound to its decode receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedStepBrep {
    /// Decoded closed B-rep solid in SI metres.
    pub solid: StepBrepSolid,
    /// Decode provenance and entity summary.
    pub receipt: StepBrepDecodeReceipt,
}

// ---------------------------------------------------------------------------
// Section 3: Native STEP AP203/AP214/AP242 ADVANCED_BREP Decoder
// ---------------------------------------------------------------------------

/// Decode a STEP `MANIFOLD_SOLID_BREP` or `BREP_WITH_VOIDS` from a parsed Part-21 document into SI metres.
///
/// If `solid_id` is `None`, selects the first of them (ordered deterministically
/// by Part-21 instance ID, preferring solids referenced by `ADVANCED_BREP_SHAPE_REPRESENTATION`).
///
/// # Errors
/// Returns [`StepBrepRefusal`] on unsupported schema, missing/unsupported units,
/// malformed entity graphs, unsupported surface/curve types, resource caps, or cancellation.
#[allow(clippy::too_many_lines)]
pub fn decode_step_brep(
    parsed: &ParsedStep,
    solid_id: Option<u64>,
    limits: StepBrepLimits,
    cx: &Cx<'_>,
) -> Result<DecodedStepBrep, StepBrepRefusal> {
    let source_fingerprint = parsed.receipt().source_fingerprint();
    check_cx(cx, "decode_step_brep")?;
    limits.validate(source_fingerprint)?;

    let doc = parsed.document();
    let profile = detect_brep_profile(parsed.receipt().schema_identifiers(), source_fingerprint)?;

    // Build deterministic ID -> &StepInstance index.
    let mut by_id: BTreeMap<u64, &StepInstance> = BTreeMap::new();
    for (idx, inst) in doc.instances.iter().enumerate() {
        if idx.is_multiple_of(POLL_STRIDE) {
            check_cx(cx, "index_instances")?;
        }
        by_id.insert(inst.id, inst);
    }

    // Locate target MANIFOLD_SOLID_BREP and its representation context (for length unit).
    let (target_solid_id, context_id) =
        find_manifold_solid_and_context(&by_id, solid_id, source_fingerprint)?;
    let source_unit = detect_length_unit(&by_id, context_id, source_fingerprint)?;
    let unit_scale = source_unit.to_metres();
    let angle_scale = detect_angle_scale(&by_id, context_id);

    let solid_inst = get_inst(&by_id, target_solid_id, "solid", source_fingerprint)?;
    let hollow = component(solid_inst, "BREP_WITH_VOIDS");
    let solid_is: &[StepValue] = match hollow {
        Some(parameters) => parameters,
        None => &find_component(solid_inst, "MANIFOLD_SOLID_BREP", "solid", source_fingerprint)?.parameters,
    };
    let solid_name = match solid_is.first() {
        Some(StepValue::String(s)) if !s.is_empty() => s.clone(),
        _ => format!("solid_{target_solid_id}"),
    };
    let shell_id = expect_ref(solid_is, 1, target_solid_id, "solid.outer", source_fingerprint)?;
    // Each shell, and whether its faces have to be turned round to look out of what it encloses. Round
    // a cavity the solid uses them backwards, which is what the orientation .F. says.
    let mut shells = vec![(shell_id, false)];
    if hollow.is_some() {
        for void in expect_ref_list(solid_is, 2, target_solid_id, "solid.voids", source_fingerprint)? {
            let inst = get_inst(&by_id, void, "solid.voids", source_fingerprint)?;
            shells.push(match component(inst, "ORIENTED_CLOSED_SHELL") {
                Some(shell) => (
                    expect_ref(shell, 2, void, "oriented_closed_shell.closed_shell_element", source_fingerprint)?,
                    expect_bool(shell, 3, void, "oriented_closed_shell.orientation", source_fingerprint)?,
                ),
                None => (void, true),
            });
        }
    }

    let (mut face_refs, mut voids) = (Vec::new(), Vec::new());
    for (shell_id, turned) in shells {
        let shell_inst = get_inst(&by_id, shell_id, "closed_shell", source_fingerprint)?;
        let shell_ent = find_component(shell_inst, "CLOSED_SHELL", "closed_shell", source_fingerprint)?;
        let refs = expect_ref_list(&shell_ent.parameters, 1, shell_id, "closed_shell.cfs_faces", source_fingerprint)?;
        if refs.is_empty() {
            return Err(StepBrepRefusal::Entity {
                source_fingerprint,
                instance_id: shell_id,
                relationship: "closed_shell.cfs_faces",
                what: "CLOSED_SHELL has zero faces".to_string(),
            });
        }
        if !face_refs.is_empty() {
            voids.push(face_refs.len());
        }
        face_refs.extend(refs.into_iter().map(|id| (id, turned)));
    }
    if face_refs.len() > limits.max_faces {
        return Err(StepBrepRefusal::Resource {
            source_fingerprint,
            stage: "decode_faces",
            what: format!(
                "CLOSED_SHELL face count {} exceeds max_faces {}",
                face_refs.len(),
                limits.max_faces
            ),
        });
    }

    let mut decoder = BrepDecoder {
        by_id: &by_id,
        source_fingerprint,
        unit_scale,
        angle_scale,
        limits,
        vertices: Vec::new(),
        vertex_map: BTreeMap::new(),
        edges: Vec::new(),
        edge_map: BTreeMap::new(),
        total_control_points: 0,
    };

    let mut faces = Vec::with_capacity(face_refs.len());
    let mut face_counts_by_kind: BTreeMap<String, usize> = BTreeMap::new();
    for (fi, &(fid, turned)) in face_refs.iter().enumerate() {
        if fi.is_multiple_of(POLL_STRIDE) {
            check_cx(cx, "decode_faces")?;
        }
        let mut face = decoder.decode_face(fid, cx)?;
        if turned {
            face.same_sense = !face.same_sense;
            for lp in &mut face.loops {
                lp.orientation = !lp.orientation;
            }
        }
        *face_counts_by_kind
            .entry(face.surface.kind_label().to_string())
            .or_insert(0) += 1;
        faces.push(face);
    }

    let receipt = StepBrepDecodeReceipt {
        source_fingerprint,
        profile,
        source_unit,
        solid_step_id: target_solid_id,
        shell_step_id: shell_id,
        vertex_count: decoder.vertices.len(),
        edge_count: decoder.edges.len(),
        face_count: faces.len(),
        face_counts_by_kind,
    };

    Ok(DecodedStepBrep {
        solid: StepBrepSolid {
            name: solid_name,
            vertices: decoder.vertices,
            edges: decoder.edges,
            faces,
            voids,
        },
        receipt,
    })
}

/// Whether an instance is a solid that [`decode_step_brep`] reads.
fn is_solid(inst: &StepInstance) -> bool {
    component(inst, "MANIFOLD_SOLID_BREP").is_some() || component(inst, "BREP_WITH_VOIDS").is_some()
}

/// Solids that a file may hold beside those.
const OTHER_SOLIDS: [&str; 8] = [
    "FACETED_BREP",
    "TESSELLATED_SOLID",
    "CSG_SOLID",
    "EXTRUDED_AREA_SOLID",
    "REVOLVED_AREA_SOLID",
    "EXTRUDED_FACE_SOLID",
    "REVOLVED_FACE_SOLID",
    "SWEPT_DISK_SOLID",
];

/// More places than this are refused: a product used ten times in each of five levels already has 100,000.
const MOST_PLACES: usize = 20_000;

/// A turn and then a shift [m], from where a solid is drawn to its place in the assembly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepPlace {
    turn: [Vec3; 3],
    shift: Vec3,
}

impl StepPlace {
    /// Where the solid is drawn.
    pub const HERE: Self = Self {
        turn: [
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ],
        shift: Vec3::new(0.0, 0.0, 0.0),
    };

    /// The motion that carries one frame (its origin and its three unit axes) into the other.
    fn between(from: (Point3, [Vec3; 3]), to: (Point3, [Vec3; 3])) -> Self {
        if from == to {
            return Self::HERE;
        }
        let row = |of: fn(Vec3) -> f64| {
            let axes = from.1.iter().zip(to.1);
            axes.fold(Vec3::new(0.0, 0.0, 0.0), |sum, (&a, b)| {
                vec_add(sum, a.scale(of(b)))
            })
        };
        let turned = Self {
            turn: [row(|v| v.x), row(|v| v.y), row(|v| v.z)],
            shift: Vec3::new(0.0, 0.0, 0.0),
        };
        Self {
            shift: to.0.delta_from(turned.of(from.0)),
            ..turned
        }
    }

    fn turned(&self, v: Vec3) -> Vec3 {
        let [x, y, z] = self.turn;
        Vec3::new(x.dot(v), y.dot(v), z.dot(v))
    }

    /// Where this point of the drawn solid stands in the assembly [m].
    #[must_use]
    pub fn of(&self, point: Point3) -> Point3 {
        if *self == Self::HERE {
            return point;
        }
        let zero = Point3::new(0.0, 0.0, 0.0);
        let turned = self.turned(point.delta_from(zero));
        zero.offset(vec_add(turned, self.shift))
    }

    /// This place inside a group of parts that has its own place.
    fn inside(&self, group: &Self) -> Self {
        // The columns of the product are the turned columns of the inner turn.
        let [x, y, z] = self.turn;
        let columns = [
            Vec3::new(x.x, y.x, z.x),
            Vec3::new(x.y, y.y, z.y),
            Vec3::new(x.z, y.z, z.z),
        ]
        .map(|column| group.turned(column));
        let row = |of: fn(Vec3) -> f64| Vec3::new(of(columns[0]), of(columns[1]), of(columns[2]));
        Self {
            turn: [row(|v| v.x), row(|v| v.y), row(|v| v.z)],
            shift: vec_add(group.turned(self.shift), group.shift),
        }
    }
}

/// A solid of a file at one of the places where the file puts it.
#[derive(Debug, Clone, PartialEq)]
pub struct StepPlacedSolid {
    /// The `MANIFOLD_SOLID_BREP` or `BREP_WITH_VOIDS`, for [`decode_step_brep`].
    pub solid_step_id: u64,
    /// The name of its product. Empty where the file gives none.
    pub product: String,
    /// Its place in the assembly.
    pub place: StepPlace,
}

/// The items and the context of a shape representation of any kind.
fn representation(inst: &StepInstance) -> Option<(&[StepValue], u64)> {
    inst.components
        .iter()
        .find_map(|c| match c.parameters.as_slice() {
            [
                _,
                StepValue::Aggregate(items),
                StepValue::Reference(context),
            ] if c.name.to_ascii_uppercase().ends_with("REPRESENTATION") => {
                Some((items.as_slice(), *context))
            }
            _ => None,
        })
}

/// What a file says about which product stands where inside which.
struct Places<'a> {
    by_id: &'a BTreeMap<u64, &'a StepInstance>,
    source_fingerprint: u64,
    /// Representations that are joined without a transformation are drawn in one space: representation to space.
    space: BTreeMap<u64, u64>,
}

impl Places<'_> {
    fn refused(&self, instance_id: u64, what: &str) -> StepBrepRefusal {
        StepBrepRefusal::Entity {
            source_fingerprint: self.source_fingerprint,
            instance_id,
            relationship: "root",
            what: what.to_string(),
        }
    }

    fn reference(&self, id: u64, name: &str, at: usize) -> Option<u64> {
        match component(self.by_id.get(&id)?, name)?.get(at)? {
            StepValue::Reference(to) => Some(*to),
            _ => None,
        }
    }

    /// The two representations that an instance relates.
    fn related(&self, id: u64) -> Option<(u64, u64)> {
        let names = [
            "REPRESENTATION_RELATIONSHIP",
            "SHAPE_REPRESENTATION_RELATIONSHIP",
        ];
        names
            .iter()
            .find_map(|name| Some((self.reference(id, name, 2)?, self.reference(id, name, 3)?)))
    }

    fn join(&mut self, one: u64, other: u64) {
        if let (Some(&a), Some(&b)) = (self.space.get(&one), self.space.get(&other)) {
            for space in self.space.values_mut().filter(|space| **space == a.max(b)) {
                *space = a.min(b);
            }
        }
    }

    /// Whether the item is drawn in the space of this representation.
    fn holds(&self, representation_id: u64, item: u64) -> bool {
        let Some(space) = self.space.get(&representation_id) else {
            return false;
        };
        let alike = self.space.iter().filter(|(_, other)| *other == space);
        alike
            .filter_map(|(id, _)| representation(self.by_id.get(id)?))
            .any(|(items, _)| items.contains(&StepValue::Reference(item)))
    }

    /// An axis placement in metres, in the unit of the representation that holds it.
    fn frame(
        &self,
        representation_id: u64,
        item: u64,
    ) -> Result<(Point3, [Vec3; 3]), StepBrepRefusal> {
        let inst = get_inst(
            self.by_id,
            representation_id,
            "root",
            self.source_fingerprint,
        )?;
        let context = representation(inst).map(|(_, context)| context);
        let unit = detect_length_unit(self.by_id, context, self.source_fingerprint)?;
        self.frame_in(unit.to_metres(), item)
    }

    fn frame_in(&self, unit_scale: f64, item: u64) -> Result<(Point3, [Vec3; 3]), StepBrepRefusal> {
        let reader = BrepDecoder {
            by_id: self.by_id,
            source_fingerprint: self.source_fingerprint,
            unit_scale,
            angle_scale: None,
            limits: StepBrepLimits::default(),
            vertices: Vec::new(),
            vertex_map: BTreeMap::new(),
            edges: Vec::new(),
            edge_map: BTreeMap::new(),
            total_control_points: 0,
        };
        let (origin, z, x, y) = reader.decode_axis2_placement_3d(item)?;
        Ok((origin, [x, y, z]))
    }

    /// The space of the group, the space of the part in it, and the part's place in the group.
    ///
    /// `use_of` is the group and the part by the product structure. Exporters differ in which of the two they write
    /// first, so its word goes before the order in the relation, where the part comes first.
    fn link(
        &self,
        relation: u64,
        use_of: Option<(u64, u64)>,
    ) -> Result<(u64, u64, StepPlace), StepBrepRefusal> {
        let unclear = || {
            self.refused(
                relation,
                "a placement whose part or group is not in the file",
            )
        };
        let name = "REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION";
        let turn = self.reference(relation, name, 0).ok_or_else(unclear)?;
        let kind = "ITEM_DEFINED_TRANSFORMATION";
        let (Some((first, second)), Some(one), Some(other)) = (
            self.related(relation),
            self.reference(turn, kind, 2),
            self.reference(turn, kind, 3),
        ) else {
            let what = "a placement by something else than two axis placements is not read yet";
            return Err(self.refused(relation, what));
        };
        let spaces = (self.space.get(&second), self.space.get(&first));
        let (Some(&group), Some(&part)) = spaces else {
            return Err(unclear());
        };
        let turned_round = match use_of {
            None => false,
            Some(said) if said == (group, part) => false,
            Some(said) if said == (part, group) => true,
            Some(_) => return Err(unclear()),
        };
        // Each axis placement belongs to the representation that lists it, else to the one of its own rank.
        let crossed = self.holds(first, other)
            && self.holds(second, one)
            && !(self.holds(first, one) && self.holds(second, other));
        let (at_first, at_second) = if crossed { (other, one) } else { (one, other) };
        let (first, second) = (self.frame(first, at_first)?, self.frame(second, at_second)?);
        Ok(if turned_round {
            (part, group, StepPlace::between(second, first))
        } else {
            (group, part, StepPlace::between(first, second))
        })
    }
}

/// Every solid of a file, hollow or not, in each of its places, ordered by its ID. A solid of a product that an assembly
/// uses five times comes five times.
///
/// # Errors
/// Returns [`StepBrepRefusal`] for a file without a solid, for a solid of another
/// kind, which would be missing from the list, and for a place that is not clear: a part would
/// stand elsewhere or be missing.
#[allow(clippy::too_many_lines)] // The product structure is read once, from top to bottom.
pub fn step_brep_solids(parsed: &ParsedStep) -> Result<Vec<StepPlacedSolid>, StepBrepRefusal> {
    let by_id: BTreeMap<u64, &StepInstance> = parsed
        .document()
        .instances
        .iter()
        .map(|inst| (inst.id, inst))
        .collect();
    let mut places = Places {
        by_id: &by_id,
        source_fingerprint: parsed.receipt().source_fingerprint(),
        space: BTreeMap::new(),
    };
    let mut solids = BTreeSet::new();
    // A mapped item that no representation holds, only a style, places nothing. One in a drawing shows the part again beside its
    // dimensions and tolerances.
    let held: BTreeSet<u64> = by_id
        .values()
        .filter(|inst| component(inst, "DRAUGHTING_MODEL").is_none())
        .filter_map(|inst| representation(inst))
        .flat_map(|(items, _)| items)
        .filter_map(|item| match item {
            StepValue::Reference(id) => Some(*id),
            _ => None,
        })
        .collect();
    // The part that an assembly uses, by the instance that says so.
    let mut uses: BTreeMap<u64, (u64, u64)> = BTreeMap::new();
    for (&id, inst) in &by_id {
        if component(inst, "MAPPED_ITEM").is_some() && held.contains(&id) {
            return Err(
                places.refused(id, "a part that is placed as a mapped item is not read yet")
            );
        }
        // The other way to place a part. It can also scale or mirror it.
        if component(inst, "CARTESIAN_TRANSFORMATION_OPERATOR").is_some()
            || component(inst, "CARTESIAN_TRANSFORMATION_OPERATOR_3D").is_some()
        {
            return Err(places.refused(id, "an assembly that moves a part by an operator, which can also scale or mirror it, is not read yet"));
        }
        for kind in OTHER_SOLIDS {
            if component(inst, kind).is_some() {
                return Err(places.refused(id, &format!("a solid of kind {kind} is not read here")));
            }
        }
        if is_solid(inst) {
            solids.insert(id);
        }
        if representation(inst).is_some() {
            places.space.insert(id, id);
        }
        let used = "NEXT_ASSEMBLY_USAGE_OCCURRENCE";
        if let (Some(group), Some(part)) =
            (places.reference(id, used, 3), places.reference(id, used, 4))
        {
            uses.insert(id, (group, part));
        }
    }
    if solids.is_empty() {
        return Err(places.refused(0, "STEP document contains no MANIFOLD_SOLID_BREP entity"));
    }

    let moved = |inst: &StepInstance| {
        component(inst, "REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION").is_some()
    };
    for (&id, inst) in &by_id {
        if !moved(inst)
            && let Some((one, other)) = places.related(id)
        {
            places.join(one, other);
        }
    }
    // The space in which a product is drawn, and its name.
    let mut drawn: BTreeMap<u64, u64> = BTreeMap::new();
    let mut names: BTreeMap<u64, String> = BTreeMap::new();
    for &id in by_id.keys() {
        let shape = "SHAPE_DEFINITION_REPRESENTATION";
        let of = places.reference(id, shape, 0);
        let product = of.and_then(|of| places.reference(of, "PRODUCT_DEFINITION_SHAPE", 2));
        let space = places
            .reference(id, shape, 1)
            .and_then(|to| places.space.get(&to));
        if let (Some(product), Some(&space)) = (product, space)
            && !uses.contains_key(&product)
        {
            drawn.insert(product, space);
            let next = |id: u64| {
                let inst = by_id.get(&id)?;
                match inst.components.first()?.parameters.get(2)? {
                    StepValue::Reference(to) => Some(*to),
                    _ => None,
                }
            };
            let named = next(product).and_then(next).and_then(|id| by_id.get(&id));
            if let Some([StepValue::String(id), StepValue::String(name), ..]) =
                named.and_then(|inst| component(inst, "PRODUCT"))
            {
                names.insert(
                    space,
                    if name.is_empty() {
                        id.clone()
                    } else {
                        name.clone()
                    },
                );
            }
        }
    }

    // The parts of every group, each at its place.
    let mut parts: BTreeMap<u64, Vec<(u64, StepPlace)>> = BTreeMap::new();
    let mut of_use: BTreeMap<u64, u64> = BTreeMap::new();
    for &id in by_id.keys() {
        let name = "CONTEXT_DEPENDENT_SHAPE_REPRESENTATION";
        let used = places
            .reference(id, name, 1)
            .and_then(|of| places.reference(of, "PRODUCT_DEFINITION_SHAPE", 2));
        if let (Some(relation), Some(used)) = (places.reference(id, name, 0), used) {
            of_use.insert(relation, used);
        }
    }
    let mut read = BTreeSet::new();
    for (&id, inst) in &by_id {
        if !moved(inst) {
            continue;
        }
        let used = of_use.get(&id).and_then(|used| uses.get(used));
        let used = used.and_then(|(group, part)| Some((*drawn.get(group)?, *drawn.get(part)?)));
        let (group, part, place) = places.link(id, used)?;
        parts.entry(group).or_default().push((part, place));
        read.extend(places.reference(id, "REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION", 0));
    }
    let placed: BTreeSet<u64> = of_use.values().copied().collect();
    if let Some((id, _)) = uses.iter().find(|(id, _)| !placed.contains(id)) {
        return Err(places.refused(
            *id,
            "an assembly that does not say where a part stands is not read",
        ));
    }
    for (&id, inst) in &by_id {
        let kind = "ITEM_DEFINED_TRANSFORMATION";
        if component(inst, kind).is_none() || read.contains(&id) {
            continue;
        }
        // No representation says in which unit it is. That does not matter where nothing moves.
        let frame = |at| {
            places
                .reference(id, kind, at)
                .map(|item| places.frame_in(1.0, item))
                .transpose()
        };
        if frame(2)? != frame(3)? {
            return Err(places.refused(
                id,
                "a placement that moves a part without saying which is not read",
            ));
        }
    }

    // Each solid stands in the space of its product. A second list of the same solids, without a product, says nothing new.
    let mut held: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    let mut found = Vec::new();
    for &solid in &solids {
        let mut homes = BTreeSet::new();
        for (id, space) in &places.space {
            let lists =
                |(items, _): (&[StepValue], u64)| items.contains(&StepValue::Reference(solid));
            if by_id
                .get(id)
                .and_then(|inst| representation(inst))
                .is_some_and(lists)
            {
                homes.insert(*space);
            }
        }
        let known: BTreeSet<u64> = drawn
            .values()
            .copied()
            .filter(|space| homes.contains(space))
            .collect();
        let homes = if known.is_empty() { homes } else { known };
        match (homes.len(), homes.first()) {
            (1, Some(&home)) => held.entry(home).or_default().push(solid),
            (0, _) => found.push(StepPlacedSolid {
                solid_step_id: solid,
                product: String::new(),
                place: StepPlace::HERE,
            }),
            _ => {
                return Err(
                    places.refused(solid, "a solid that belongs to two products is not read")
                );
            }
        }
    }

    // From every group that is no part of another down to the solids.
    let inner: BTreeSet<u64> = parts.values().flatten().map(|(part, _)| *part).collect();
    let tops = held
        .keys()
        .chain(parts.keys())
        .filter(|space| !inner.contains(space));
    let tops: BTreeSet<u64> = tops.copied().collect();
    let mut open: Vec<(u64, StepPlace, usize)> = tops
        .into_iter()
        .map(|top| (top, StepPlace::HERE, 0))
        .collect();
    while let Some((space, place, depth)) = open.pop() {
        if depth > places.space.len() {
            return Err(places.refused(space, "an assembly that contains itself is not read"));
        }
        for &solid in held.get(&space).into_iter().flatten() {
            found.push(StepPlacedSolid {
                solid_step_id: solid,
                product: names.get(&space).cloned().unwrap_or_default(),
                place,
            });
        }
        for (part, within) in parts.get(&space).into_iter().flatten().rev() {
            open.push((*part, within.inside(&place), depth + 1));
        }
        if found.len() + open.len() > MOST_PLACES {
            return Err(StepBrepRefusal::Resource {
                source_fingerprint: places.source_fingerprint,
                stage: "place_solids",
                what: format!("the assembly holds more than {MOST_PLACES} parts"),
            });
        }
    }
    found.sort_by_key(|solid| solid.solid_step_id);
    let reached: BTreeSet<u64> = found.iter().map(|solid| solid.solid_step_id).collect();
    if let Some(&lost) = solids.difference(&reached).next() {
        return Err(places.refused(lost, "an assembly that contains itself is not read"));
    }
    Ok(found)
}

fn detect_brep_profile(
    schemas: &[String],
    source_fingerprint: u64,
) -> Result<StepBrepProfile, StepBrepRefusal> {
    if schemas.is_empty() {
        return Err(StepBrepRefusal::Schema {
            source_fingerprint,
            what: "FILE_SCHEMA is empty".to_string(),
        });
    }
    let mut found: Option<StepBrepProfile> = None;
    for s in schemas {
        let up = s.to_ascii_uppercase();
        let candidate = if up.starts_with("AP242") {
            Some(StepBrepProfile::Ap242)
        } else if up.starts_with("AUTOMOTIVE_DESIGN") || up.contains("214") {
            Some(StepBrepProfile::Ap214)
        } else if up.starts_with("CONFIG_CONTROL_DESIGN") || up.contains("203") {
            Some(StepBrepProfile::Ap203)
        } else {
            None
        };
        if let Some(p) = candidate {
            if let Some(prev) = found && prev != p {
                return Err(StepBrepRefusal::Schema {
                    source_fingerprint,
                    what: format!("ambiguous STEP schema declarations: {schemas:?}"),
                });
            }
            found = Some(p);
        }
    }
    found.ok_or_else(|| StepBrepRefusal::Schema {
        source_fingerprint,
        what: format!(
            "unsupported STEP FILE_SCHEMA {schemas:?}; expected AP203, AP214, or AP242"
        ),
    })
}

fn find_manifold_solid_and_context(
    by_id: &BTreeMap<u64, &StepInstance>,
    solid_id: Option<u64>,
    source_fingerprint: u64,
) -> Result<(u64, Option<u64>), StepBrepRefusal> {
    // Map each MANIFOLD_SOLID_BREP referenced by an ADVANCED_BREP_SHAPE_REPRESENTATION
    // (or SHAPE_REPRESENTATION) to its context_of_items ID.
    let mut rep_context_by_solid: BTreeMap<u64, u64> = BTreeMap::new();
    let mut fallback_context: Option<u64> = None;
    for (&id, inst) in by_id {
        if let Some(ent) = inst.components.iter().find(|c| {
            c.name.eq_ignore_ascii_case("ADVANCED_BREP_SHAPE_REPRESENTATION")
                || c.name.eq_ignore_ascii_case("SHAPE_REPRESENTATION")
        }) && let Some(StepValue::Reference(ctx_id)) = ent.parameters.get(2)
        {
            if fallback_context.is_none() {
                fallback_context = Some(*ctx_id);
            }
            if let Some(StepValue::Aggregate(items)) = ent.parameters.get(1) {
                for item in items {
                    if let StepValue::Reference(item_id) = item
                        && by_id.get(item_id).is_some_and(|&target| is_solid(target))
                    {
                        rep_context_by_solid.entry(*item_id).or_insert(*ctx_id);
                    }
                }
            }
        }
        if fallback_context.is_none()
            && inst
                .components
                .iter()
                .any(|c| c.name.eq_ignore_ascii_case("GLOBAL_UNIT_ASSIGNED_CONTEXT"))
        {
            fallback_context = Some(id);
        }
    }

    if let Some(requested) = solid_id {
        let inst = get_inst(by_id, requested, "solid", source_fingerprint)?;
        if !is_solid(inst) {
            find_component(inst, "MANIFOLD_SOLID_BREP", "solid", source_fingerprint)?;
        }
        let ctx = rep_context_by_solid.get(&requested).copied().or(fallback_context);
        return Ok((requested, ctx));
    }

    if let Some((&sid, &ctx)) = rep_context_by_solid.iter().next() {
        return Ok((sid, Some(ctx)));
    }
    for (&id, inst) in by_id {
        if is_solid(inst) {
            return Ok((id, fallback_context));
        }
    }
    Err(StepBrepRefusal::Entity {
        source_fingerprint,
        instance_id: 0,
        relationship: "root",
        what: "STEP document contains no MANIFOLD_SOLID_BREP entity".to_string(),
    })
}

#[allow(clippy::too_many_lines)] // Single STEP GLOBAL_UNIT_ASSIGNED_CONTEXT unit decoder.
fn detect_length_unit(
    by_id: &BTreeMap<u64, &StepInstance>,
    context_id: Option<u64>,
    source_fingerprint: u64,
) -> Result<StepLengthUnit, StepBrepRefusal> {
    let mut candidate_unit_ids: Vec<u64> = Vec::new();
    if let Some(cid) = context_id
        && let Some(ctx_inst) = by_id.get(&cid)
        && let Some(gua) = ctx_inst
            .components
            .iter()
            .find(|c| c.name.eq_ignore_ascii_case("GLOBAL_UNIT_ASSIGNED_CONTEXT"))
        && let Some(StepValue::Aggregate(units)) = gua.parameters.first()
    {
        for u in units {
            if let StepValue::Reference(uid) = u {
                candidate_unit_ids.push(*uid);
            }
        }
    }
    if candidate_unit_ids.is_empty() {
        for (&id, inst) in by_id {
            if inst
                .components
                .iter()
                .any(|c| c.name.eq_ignore_ascii_case("LENGTH_UNIT"))
            {
                candidate_unit_ids.push(id);
            }
        }
    }

    let mut detected: Option<StepLengthUnit> = None;
    for uid in candidate_unit_ids {
        let Some(inst) = by_id.get(&uid) else {
            continue;
        };
        let is_length = inst
            .components
            .iter()
            .any(|c| c.name.eq_ignore_ascii_case("LENGTH_UNIT"));
        if !is_length {
            continue;
        }
        if let Some(si) = inst
            .components
            .iter()
            .find(|c| c.name.eq_ignore_ascii_case("SI_UNIT"))
        {
            let prefix = match si.parameters.first() {
                Some(StepValue::Enumeration(e)) => Some(e.to_ascii_uppercase()),
                Some(StepValue::Omitted) | None => None,
                other => {
                    return Err(StepBrepRefusal::Unit {
                        source_fingerprint,
                        what: format!("unexpected SI_UNIT prefix {other:?} in #{uid}"),
                    });
                }
            };
            let name = match si.parameters.get(1) {
                Some(StepValue::Enumeration(e)) => e.to_ascii_uppercase(),
                other => {
                    return Err(StepBrepRefusal::Unit {
                        source_fingerprint,
                        what: format!("unexpected SI_UNIT name {other:?} in #{uid}"),
                    });
                }
            };
            if name != "METRE" {
                return Err(StepBrepRefusal::Unit {
                    source_fingerprint,
                    what: format!("unsupported SI length unit name {name:?} in #{uid}"),
                });
            }
            let unit = match prefix.as_deref() {
                None => StepLengthUnit::Metre,
                Some("MILLI") => StepLengthUnit::Millimetre,
                Some("CENTI") => StepLengthUnit::Centimetre,
                Some("MICRO") => StepLengthUnit::Micrometre,
                Some(other) => {
                    return Err(StepBrepRefusal::Unit {
                        source_fingerprint,
                        what: format!("unsupported SI length prefix {other:?} in #{uid}"),
                    });
                }
            };
            if let Some(prev) = detected && prev != unit {
                return Err(StepBrepRefusal::Unit {
                    source_fingerprint,
                    what: format!("conflicting LENGTH_UNIT declarations: {prev:?} vs {unit:?}"),
                });
            }
            detected = Some(unit);
        } else if let Some(conv) = inst
            .components
            .iter()
            .find(|c| c.name.eq_ignore_ascii_case("CONVERSION_BASED_UNIT"))
        {
            let name = match conv.parameters.first() {
                Some(StepValue::String(s)) => s.to_ascii_uppercase(),
                other => {
                    return Err(StepBrepRefusal::Unit {
                        source_fingerprint,
                        what: format!("unexpected CONVERSION_BASED_UNIT name {other:?} in #{uid}"),
                    });
                }
            };
            let unit = if name.contains("INCH") {
                StepLengthUnit::Inch
            } else if name.contains("FOOT") || name.contains("FEET") {
                StepLengthUnit::Foot
            } else if let Some(unit) = converted_unit(by_id, conv.parameters.get(1)) {
                unit
            } else {
                return Err(StepBrepRefusal::Unit {
                    source_fingerprint,
                    what: format!("unsupported CONVERSION_BASED_UNIT {name:?} in #{uid}"),
                });
            };
            if let Some(prev) = detected && prev != unit {
                return Err(StepBrepRefusal::Unit {
                    source_fingerprint,
                    what: format!("conflicting LENGTH_UNIT declarations: {prev:?} vs {unit:?}"),
                });
            }
            detected = Some(unit);
        }
    }

    detected.ok_or_else(|| StepBrepRefusal::Unit {
        source_fingerprint,
        what: "STEP document declares no LENGTH_UNIT in representation context".to_string(),
    })
}

/// The unit that so many of an SI unit are. Some exporters call the millimetre `1.0` times the SI millimetre. `None` for a
/// length that is none of [`StepLengthUnit`].
fn converted_unit(
    by_id: &BTreeMap<u64, &StepInstance>,
    factor: Option<&StepValue>,
) -> Option<StepLengthUnit> {
    let Some(StepValue::Reference(id)) = factor else {
        return None;
    };
    let measure = by_id.get(id)?;
    let Some(
        [
            StepValue::Typed { parameters, .. },
            StepValue::Reference(unit),
        ],
    ) = component(measure, "LENGTH_MEASURE_WITH_UNIT")
        .filter(|parameters| !parameters.is_empty())
        .or_else(|| component(measure, "MEASURE_WITH_UNIT"))
    else {
        return None;
    };
    let [StepValue::Number(times)] = parameters.as_slice() else {
        return None;
    };
    let Some([prefix, StepValue::Enumeration(name)]) = component(by_id.get(unit)?, "SI_UNIT")
    else {
        return None;
    };
    let metres = match prefix {
        StepValue::Omitted => 1.0,
        StepValue::Enumeration(prefix) => match prefix.to_ascii_uppercase().as_str() {
            "MILLI" => 1e-3,
            "CENTI" => 1e-2,
            "MICRO" => 1e-6,
            _ => return None,
        },
        _ => return None,
    } * times.parse::<f64>().ok()?;
    [
        StepLengthUnit::Micrometre,
        StepLengthUnit::Millimetre,
        StepLengthUnit::Centimetre,
        StepLengthUnit::Metre,
        StepLengthUnit::Inch,
        StepLengthUnit::Foot,
    ]
    .into_iter()
    .find(|unit| {
        name.eq_ignore_ascii_case("METRE") && (metres / unit.to_metres() - 1.0).abs() < 1e-9
    })
}

/// The parameters of one component of an instance.
fn component<'a>(inst: &'a StepInstance, name: &str) -> Option<&'a [StepValue]> {
    inst.components
        .iter()
        .find(|c| c.name.eq_ignore_ascii_case(name))
        .map(|c| c.parameters.as_slice())
}

/// Radians per unit of plane angle, `None` for a unit this reader does not know. A file that names
/// no unit means radians.
fn detect_angle_scale(
    by_id: &BTreeMap<u64, &StepInstance>,
    context_id: Option<u64>,
) -> Option<f64> {
    let context = context_id.and_then(|id| by_id.get(&id));
    let units = context.and_then(|inst| component(inst, "GLOBAL_UNIT_ASSIGNED_CONTEXT"));
    let Some(StepValue::Aggregate(units)) = units.and_then(<[StepValue]>::first) else {
        return Some(1.0);
    };
    let angle = units
        .iter()
        .filter_map(|unit| match unit {
            StepValue::Reference(id) => by_id.get(id),
            _ => None,
        })
        .find(|inst| component(inst, "PLANE_ANGLE_UNIT").is_some());
    let Some(angle) = angle else {
        return Some(1.0);
    };
    if let Some([StepValue::String(name), ..]) = component(angle, "CONVERSION_BASED_UNIT") {
        let degrees = name.to_ascii_uppercase().starts_with("DEG");
        return degrees.then_some(PI / 180.0);
    }
    match component(angle, "SI_UNIT") {
        Some([StepValue::Omitted, StepValue::Enumeration(name)])
            if name.eq_ignore_ascii_case("RADIAN") =>
        {
            Some(1.0)
        }
        _ => None,
    }
}

struct BrepDecoder<'a> {
    by_id: &'a BTreeMap<u64, &'a StepInstance>,
    source_fingerprint: u64,
    unit_scale: f64,
    /// Radians per unit of angle, `None` if the file's unit is not known here.
    angle_scale: Option<f64>,
    limits: StepBrepLimits,
    vertices: Vec<StepBrepVertex>,
    vertex_map: BTreeMap<u64, usize>,
    edges: Vec<StepBrepEdge>,
    edge_map: BTreeMap<u64, usize>,
    total_control_points: usize,
}

impl BrepDecoder<'_> {
    fn decode_face(&mut self, face_id: u64, cx: &Cx<'_>) -> Result<StepBrepFace, StepBrepRefusal> {
        check_cx(cx, "decode_face")?;
        let inst = get_inst(self.by_id, face_id, "advanced_face", self.source_fingerprint)?;
        let ent = inst
            .components
            .iter()
            .find(|c| {
                c.name.eq_ignore_ascii_case("ADVANCED_FACE")
                    || c.name.eq_ignore_ascii_case("FACE_SURFACE")
            })
            .ok_or_else(|| StepBrepRefusal::Entity {
                source_fingerprint: self.source_fingerprint,
                instance_id: face_id,
                relationship: "closed_shell.cfs_faces",
                what: "expected ADVANCED_FACE or FACE_SURFACE".to_string(),
            })?;

        let bound_ids = expect_ref_list(
            &ent.parameters,
            1,
            face_id,
            "advanced_face.bounds",
            self.source_fingerprint,
        )?;
        let surf_id = expect_ref(
            &ent.parameters,
            2,
            face_id,
            "advanced_face.face_geometry",
            self.source_fingerprint,
        )?;
        let same_sense = expect_bool(
            &ent.parameters,
            3,
            face_id,
            "advanced_face.same_sense",
            self.source_fingerprint,
        )?;

        if bound_ids.is_empty() {
            return Err(StepBrepRefusal::Entity {
                source_fingerprint: self.source_fingerprint,
                instance_id: face_id,
                relationship: "advanced_face.bounds",
                what: "ADVANCED_FACE has zero bounds".to_string(),
            });
        }

        let surface = self.decode_surface(surf_id)?;
        let mut loops = Vec::with_capacity(bound_ids.len());
        for bid in bound_ids {
            loops.push(self.decode_bound(bid, cx)?);
        }

        Ok(StepBrepFace {
            step_id: face_id,
            surface,
            same_sense,
            loops,
        })
    }

    #[allow(clippy::too_many_lines)] // Single FACE_OUTER_BOUND / FACE_BOUND loop decoder.
    fn decode_bound(&mut self, bound_id: u64, cx: &Cx<'_>) -> Result<StepBrepLoop, StepBrepRefusal> {
        check_cx(cx, "decode_bound")?;
        let inst = get_inst(self.by_id, bound_id, "face_bound", self.source_fingerprint)?;
        let (is_explicit_outer, ent) = if let Some(e) = inst
            .components
            .iter()
            .find(|c| c.name.eq_ignore_ascii_case("FACE_OUTER_BOUND"))
        {
            (true, e)
        } else if let Some(e) = inst
            .components
            .iter()
            .find(|c| c.name.eq_ignore_ascii_case("FACE_BOUND"))
        {
            (false, e)
        } else {
            return Err(StepBrepRefusal::Entity {
                source_fingerprint: self.source_fingerprint,
                instance_id: bound_id,
                relationship: "advanced_face.bounds",
                what: "expected FACE_OUTER_BOUND or FACE_BOUND".to_string(),
            });
        };

        let loop_id = expect_ref(
            &ent.parameters,
            1,
            bound_id,
            "face_bound.bound",
            self.source_fingerprint,
        )?;
        let orientation = expect_bool(
            &ent.parameters,
            2,
            bound_id,
            "face_bound.orientation",
            self.source_fingerprint,
        )?;

        let loop_inst = get_inst(self.by_id, loop_id, "edge_loop", self.source_fingerprint)?;
        if let Some(el) = loop_inst
            .components
            .iter()
            .find(|c| c.name.eq_ignore_ascii_case("EDGE_LOOP"))
        {
            let oe_ids = expect_ref_list(
                &el.parameters,
                1,
                loop_id,
                "edge_loop.edge_list",
                self.source_fingerprint,
            )?;
            if oe_ids.is_empty() {
                return Err(StepBrepRefusal::Entity {
                    source_fingerprint: self.source_fingerprint,
                    instance_id: loop_id,
                    relationship: "edge_loop.edge_list",
                    what: "EDGE_LOOP has zero edges".to_string(),
                });
            }
            let mut edges = Vec::with_capacity(oe_ids.len());
            for oe_id in oe_ids {
                let oe_inst =
                    get_inst(self.by_id, oe_id, "oriented_edge", self.source_fingerprint)?;
                let oe_ent = find_component(
                    oe_inst,
                    "ORIENTED_EDGE",
                    "edge_loop.edge_list",
                    self.source_fingerprint,
                )?;
                let edge_id = expect_ref(
                    &oe_ent.parameters,
                    3,
                    oe_id,
                    "oriented_edge.edge_element",
                    self.source_fingerprint,
                )?;
                let forward = expect_bool(
                    &oe_ent.parameters,
                    4,
                    oe_id,
                    "oriented_edge.orientation",
                    self.source_fingerprint,
                )?;
                let edge_index = self.decode_edge(edge_id)?;
                edges.push(StepBrepOrientedEdge {
                    edge_index,
                    forward,
                });
            }
            Ok(StepBrepLoop {
                is_explicit_outer,
                orientation,
                edges,
            })
        } else if let Some(vl) = loop_inst
            .components
            .iter()
            .find(|c| c.name.eq_ignore_ascii_case("VERTEX_LOOP"))
        {
            // Degenerate pole loop (e.g. apex of cone or pole of sphere).
            let vid = expect_ref(
                &vl.parameters,
                1,
                loop_id,
                "vertex_loop.loop_vertex",
                self.source_fingerprint,
            )?;
            let _ = self.decode_vertex(vid)?;
            Ok(StepBrepLoop {
                is_explicit_outer,
                orientation,
                edges: Vec::new(),
            })
        } else {
            Err(StepBrepRefusal::Entity {
                source_fingerprint: self.source_fingerprint,
                instance_id: loop_id,
                relationship: "face_bound.bound",
                what: "expected EDGE_LOOP or VERTEX_LOOP".to_string(),
            })
        }
    }

    fn decode_vertex(&mut self, vertex_id: u64) -> Result<usize, StepBrepRefusal> {
        if let Some(&idx) = self.vertex_map.get(&vertex_id) {
            return Ok(idx);
        }
        if self.vertices.len() >= self.limits.max_vertices {
            return Err(StepBrepRefusal::Resource {
                source_fingerprint: self.source_fingerprint,
                stage: "decode_vertex",
                what: format!("vertex count exceeds max_vertices {}", self.limits.max_vertices),
            });
        }
        let inst = get_inst(self.by_id, vertex_id, "vertex_point", self.source_fingerprint)?;
        let ent = find_component(
            inst,
            "VERTEX_POINT",
            "edge_curve.vertex",
            self.source_fingerprint,
        )?;
        let pt_id = expect_ref(
            &ent.parameters,
            1,
            vertex_id,
            "vertex_point.vertex_geometry",
            self.source_fingerprint,
        )?;
        let position = self.decode_point3(pt_id)?;
        let idx = self.vertices.len();
        self.vertices.push(StepBrepVertex {
            step_id: vertex_id,
            position,
        });
        self.vertex_map.insert(vertex_id, idx);
        Ok(idx)
    }

    fn decode_edge(&mut self, edge_id: u64) -> Result<usize, StepBrepRefusal> {
        if let Some(&idx) = self.edge_map.get(&edge_id) {
            return Ok(idx);
        }
        if self.edges.len() >= self.limits.max_edges {
            return Err(StepBrepRefusal::Resource {
                source_fingerprint: self.source_fingerprint,
                stage: "decode_edge",
                what: format!("edge count exceeds max_edges {}", self.limits.max_edges),
            });
        }
        let inst = get_inst(self.by_id, edge_id, "edge_curve", self.source_fingerprint)?;
        let ent = find_component(
            inst,
            "EDGE_CURVE",
            "oriented_edge.edge_element",
            self.source_fingerprint,
        )?;
        let v1_id = expect_ref(
            &ent.parameters,
            1,
            edge_id,
            "edge_curve.edge_start",
            self.source_fingerprint,
        )?;
        let v2_id = expect_ref(
            &ent.parameters,
            2,
            edge_id,
            "edge_curve.edge_end",
            self.source_fingerprint,
        )?;
        let curve_id = expect_ref(
            &ent.parameters,
            3,
            edge_id,
            "edge_curve.edge_geometry",
            self.source_fingerprint,
        )?;
        let same_sense = expect_bool(
            &ent.parameters,
            4,
            edge_id,
            "edge_curve.same_sense",
            self.source_fingerprint,
        )?;

        let start_vertex = self.decode_vertex(v1_id)?;
        let end_vertex = self.decode_vertex(v2_id)?;
        let curve = self.decode_curve(curve_id, 0)?;

        let idx = self.edges.len();
        self.edges.push(StepBrepEdge {
            step_id: edge_id,
            start_vertex,
            end_vertex,
            curve,
            same_sense,
        });
        self.edge_map.insert(edge_id, idx);
        Ok(idx)
    }

    #[allow(clippy::too_many_lines)] // Single STEP curve entity dispatcher.
    fn decode_curve(&mut self, curve_id: u64, depth: usize) -> Result<StepBrepCurve, StepBrepRefusal> {
        if depth > 8 {
            return Err(StepBrepRefusal::Entity {
                source_fingerprint: self.source_fingerprint,
                instance_id: curve_id,
                relationship: "edge_curve.edge_geometry",
                what: "curve wrapper nesting exceeded maximum depth".to_string(),
            });
        }
        let inst = get_inst(self.by_id, curve_id, "curve", self.source_fingerprint)?;

        // Unwrap SURFACE_CURVE / SEAM_CURVE / INTERSECTION_CURVE -> curve_3d.
        if let Some(wrapper) = inst.components.iter().find(|c| {
            c.name.eq_ignore_ascii_case("SURFACE_CURVE")
                || c.name.eq_ignore_ascii_case("SEAM_CURVE")
                || c.name.eq_ignore_ascii_case("INTERSECTION_CURVE")
        }) {
            let inner = expect_ref(
                &wrapper.parameters,
                1,
                curve_id,
                "surface_curve.curve_3d",
                self.source_fingerprint,
            )?;
            return self.decode_curve(inner, depth + 1);
        }

        if let Some(line) = inst
            .components
            .iter()
            .find(|c| c.name.eq_ignore_ascii_case("LINE"))
        {
            let pt_id = expect_ref(&line.parameters, 1, curve_id, "line.pnt", self.source_fingerprint)?;
            let vec_id = expect_ref(&line.parameters, 2, curve_id, "line.dir", self.source_fingerprint)?;
            let origin = self.decode_point3(pt_id)?;
            let dir = self.decode_vector_unit(vec_id)?;
            return Ok(StepBrepCurve::Line { origin, dir });
        }

        if let Some(circle) = inst
            .components
            .iter()
            .find(|c| c.name.eq_ignore_ascii_case("CIRCLE"))
        {
            let pos_id =
                expect_ref(&circle.parameters, 1, curve_id, "circle.position", self.source_fingerprint)?;
            let radius =
                expect_f64(&circle.parameters, 2, curve_id, "circle.radius", self.source_fingerprint)?
                    * self.unit_scale;
            if !(radius.is_finite() && radius > 0.0) {
                return Err(StepBrepRefusal::Entity {
                    source_fingerprint: self.source_fingerprint,
                    instance_id: curve_id,
                    relationship: "circle.radius",
                    what: format!("circle radius must be finite and positive, got {radius}"),
                });
            }
            let (center, axis, x_dir, y_dir) = self.decode_axis2_placement_3d(pos_id)?;
            return Ok(StepBrepCurve::Circle {
                center,
                axis,
                x_dir,
                y_dir,
                radius,
            });
        }

        if let Some(ellipse) = inst
            .components
            .iter()
            .find(|c| c.name.eq_ignore_ascii_case("ELLIPSE"))
        {
            let pos_id = expect_ref(
                &ellipse.parameters,
                1,
                curve_id,
                "ellipse.position",
                self.source_fingerprint,
            )?;
            let a = expect_f64(
                &ellipse.parameters,
                2,
                curve_id,
                "ellipse.semi_axis_1",
                self.source_fingerprint,
            )? * self.unit_scale;
            let b = expect_f64(
                &ellipse.parameters,
                3,
                curve_id,
                "ellipse.semi_axis_2",
                self.source_fingerprint,
            )? * self.unit_scale;
            if !(a.is_finite() && a > 0.0 && b.is_finite() && b > 0.0) {
                return Err(StepBrepRefusal::Entity {
                    source_fingerprint: self.source_fingerprint,
                    instance_id: curve_id,
                    relationship: "ellipse.semi_axes",
                    what: "ellipse semi-axes must be finite and positive".to_string(),
                });
            }
            let (center, axis, x_dir, y_dir) = self.decode_axis2_placement_3d(pos_id)?;
            return Ok(StepBrepCurve::Ellipse {
                center,
                axis,
                x_dir,
                y_dir,
                semi_axis_1: a,
                semi_axis_2: b,
            });
        }

        if inst.components.iter().any(|c| {
            c.name.eq_ignore_ascii_case("B_SPLINE_CURVE_WITH_KNOTS")
                || c.name.eq_ignore_ascii_case("B_SPLINE_CURVE")
        }) {
            return Ok(StepBrepCurve::BSpline(self.decode_bspline_curve(inst)?));
        }

        let names: Vec<&str> = inst.components.iter().map(|c| c.name.as_str()).collect();
        Err(StepBrepRefusal::Entity {
            source_fingerprint: self.source_fingerprint,
            instance_id: curve_id,
            relationship: "edge_curve.edge_geometry",
            what: format!("unsupported STEP curve entity {names:?}"),
        })
    }

    fn decode_bspline_curve(&mut self, inst: &StepInstance) -> Result<StepBSplineCurve, StepBrepRefusal> {
        let id = inst.id;
        // Support both simple B_SPLINE_CURVE_WITH_KNOTS(...) and complex
        // (BOUNDED_CURVE() B_SPLINE_CURVE(...) B_SPLINE_CURVE_WITH_KNOTS(...) RATIONAL_B_SPLINE_CURVE(...)).
        let (degree, cp_ids, closed, mults, knots) = if inst.components.len() == 1 {
            let ent = &inst.components[0];
            let deg = expect_usize(&ent.parameters, 1, id, "bspline_curve.degree", self.source_fingerprint)?;
            let cps = expect_ref_list(
                &ent.parameters,
                2,
                id,
                "bspline_curve.control_points_list",
                self.source_fingerprint,
            )?;
            let closed = expect_logical(&ent.parameters, 4, id, "bspline_curve.closed_curve", self.source_fingerprint)?;
            let mults = expect_usize_list(
                &ent.parameters,
                6,
                id,
                "bspline_curve.knot_multiplicities",
                self.source_fingerprint,
            )?;
            let knots = expect_f64_list(&ent.parameters, 7, id, "bspline_curve.knots", self.source_fingerprint)?;
            (deg, cps, closed, mults, knots)
        } else {
            let base = find_component(inst, "B_SPLINE_CURVE", "bspline_curve", self.source_fingerprint)?;
            let with_knots = find_component(
                inst,
                "B_SPLINE_CURVE_WITH_KNOTS",
                "bspline_curve",
                self.source_fingerprint,
            )?;
            let deg = expect_usize(&base.parameters, 0, id, "bspline_curve.degree", self.source_fingerprint)?;
            let cps = expect_ref_list(
                &base.parameters,
                1,
                id,
                "bspline_curve.control_points_list",
                self.source_fingerprint,
            )?;
            let closed = expect_logical(&base.parameters, 3, id, "bspline_curve.closed_curve", self.source_fingerprint)?;
            let mults = expect_usize_list(
                &with_knots.parameters,
                0,
                id,
                "bspline_curve.knot_multiplicities",
                self.source_fingerprint,
            )?;
            let knots = expect_f64_list(
                &with_knots.parameters,
                1,
                id,
                "bspline_curve.knots",
                self.source_fingerprint,
            )?;
            (deg, cps, closed, mults, knots)
        };

        self.charge_control_points(cp_ids.len())?;
        let mut control_points = Vec::with_capacity(cp_ids.len());
        for pid in cp_ids {
            control_points.push(self.decode_point3(pid)?);
        }
        let weights = if let Some(rat) = inst
            .components
            .iter()
            .find(|c| c.name.eq_ignore_ascii_case("RATIONAL_B_SPLINE_CURVE"))
        {
            expect_f64_list(
                &rat.parameters,
                0,
                id,
                "rational_bspline_curve.weights_data",
                self.source_fingerprint,
            )?
        } else {
            vec![1.0; control_points.len()]
        };
        let expanded_knots = expand_knots(&mults, &knots, id, self.source_fingerprint)?;
        let closed = closed.unwrap_or_else(|| control_points.first() == control_points.last());
        let curve = StepBSplineCurve {
            degree,
            control_points,
            weights,
            knots: expanded_knots,
            closed,
        };
        curve.validate(self.source_fingerprint)?;
        Ok(curve)
    }

    #[allow(clippy::too_many_lines)] // Single STEP surface entity dispatcher.
    fn decode_surface(&mut self, surf_id: u64) -> Result<StepBrepSurface, StepBrepRefusal> {
        let inst = get_inst(self.by_id, surf_id, "surface", self.source_fingerprint)?;

        if let Some(plane) = inst
            .components
            .iter()
            .find(|c| c.name.eq_ignore_ascii_case("PLANE"))
        {
            let pos_id =
                expect_ref(&plane.parameters, 1, surf_id, "plane.position", self.source_fingerprint)?;
            let (origin, normal, x_dir, y_dir) = self.decode_axis2_placement_3d(pos_id)?;
            return Ok(StepBrepSurface::Plane {
                origin,
                normal,
                x_dir,
                y_dir,
            });
        }

        if let Some(cyl) = inst
            .components
            .iter()
            .find(|c| c.name.eq_ignore_ascii_case("CYLINDRICAL_SURFACE"))
        {
            let pos_id = expect_ref(
                &cyl.parameters,
                1,
                surf_id,
                "cylindrical_surface.position",
                self.source_fingerprint,
            )?;
            let radius = expect_f64(
                &cyl.parameters,
                2,
                surf_id,
                "cylindrical_surface.radius",
                self.source_fingerprint,
            )? * self.unit_scale;
            if !(radius.is_finite() && radius > 0.0) {
                return Err(StepBrepRefusal::Entity {
                    source_fingerprint: self.source_fingerprint,
                    instance_id: surf_id,
                    relationship: "cylindrical_surface.radius",
                    what: format!("cylinder radius must be finite and positive, got {radius}"),
                });
            }
            let (origin, axis, x_dir, y_dir) = self.decode_axis2_placement_3d(pos_id)?;
            return Ok(StepBrepSurface::Cylinder {
                origin,
                axis,
                x_dir,
                y_dir,
                radius,
            });
        }

        if let Some(cone) = inst
            .components
            .iter()
            .find(|c| c.name.eq_ignore_ascii_case("CONICAL_SURFACE"))
        {
            let pos_id = expect_ref(
                &cone.parameters,
                1,
                surf_id,
                "conical_surface.position",
                self.source_fingerprint,
            )?;
            let radius = expect_f64(
                &cone.parameters,
                2,
                surf_id,
                "conical_surface.radius",
                self.source_fingerprint,
            )? * self.unit_scale;
            let semi_angle_rad = expect_f64(
                &cone.parameters,
                3,
                surf_id,
                "conical_surface.semi_angle",
                self.source_fingerprint,
            )? * self.angle_scale.ok_or_else(|| StepBrepRefusal::Unit {
                source_fingerprint: self.source_fingerprint,
                what: format!("cone #{surf_id} has its angle in neither radians nor degrees"),
            })?;
            if !(radius.is_finite()
                && radius >= 0.0
                && semi_angle_rad.is_finite()
                && semi_angle_rad.abs() < 0.49 * PI)
            {
                return Err(StepBrepRefusal::Entity {
                    source_fingerprint: self.source_fingerprint,
                    instance_id: surf_id,
                    relationship: "conical_surface",
                    what: "invalid cone radius or semi_angle".to_string(),
                });
            }
            let (origin, axis, x_dir, y_dir) = self.decode_axis2_placement_3d(pos_id)?;
            return Ok(StepBrepSurface::Cone {
                origin,
                axis,
                x_dir,
                y_dir,
                radius,
                semi_angle_rad,
            });
        }

        if let Some(sphere) = inst
            .components
            .iter()
            .find(|c| c.name.eq_ignore_ascii_case("SPHERICAL_SURFACE"))
        {
            let pos_id = expect_ref(
                &sphere.parameters,
                1,
                surf_id,
                "spherical_surface.position",
                self.source_fingerprint,
            )?;
            let radius = expect_f64(
                &sphere.parameters,
                2,
                surf_id,
                "spherical_surface.radius",
                self.source_fingerprint,
            )? * self.unit_scale;
            if !(radius.is_finite() && radius > 0.0) {
                return Err(StepBrepRefusal::Entity {
                    source_fingerprint: self.source_fingerprint,
                    instance_id: surf_id,
                    relationship: "spherical_surface.radius",
                    what: "sphere radius must be finite and positive".to_string(),
                });
            }
            let (center, axis, x_dir, y_dir) = self.decode_axis2_placement_3d(pos_id)?;
            return Ok(StepBrepSurface::Sphere {
                center,
                axis,
                x_dir,
                y_dir,
                radius,
            });
        }

        if let Some(torus) = inst
            .components
            .iter()
            .find(|c| c.name.eq_ignore_ascii_case("TOROIDAL_SURFACE"))
        {
            let pos_id = expect_ref(
                &torus.parameters,
                1,
                surf_id,
                "toroidal_surface.position",
                self.source_fingerprint,
            )?;
            let major_radius = expect_f64(
                &torus.parameters,
                2,
                surf_id,
                "toroidal_surface.major_radius",
                self.source_fingerprint,
            )? * self.unit_scale;
            let minor_radius = expect_f64(
                &torus.parameters,
                3,
                surf_id,
                "toroidal_surface.minor_radius",
                self.source_fingerprint,
            )? * self.unit_scale;
            if !(major_radius.is_finite()
                && major_radius > 0.0
                && minor_radius.is_finite()
                && minor_radius > 0.0)
            {
                return Err(StepBrepRefusal::Entity {
                    source_fingerprint: self.source_fingerprint,
                    instance_id: surf_id,
                    relationship: "toroidal_surface",
                    what: "torus radii must be finite and positive".to_string(),
                });
            }
            let (center, axis, x_dir, y_dir) = self.decode_axis2_placement_3d(pos_id)?;
            return Ok(StepBrepSurface::Torus {
                center,
                axis,
                x_dir,
                y_dir,
                major_radius,
                minor_radius,
            });
        }

        if inst.components.iter().any(|c| {
            c.name.eq_ignore_ascii_case("B_SPLINE_SURFACE_WITH_KNOTS")
                || c.name.eq_ignore_ascii_case("B_SPLINE_SURFACE")
        }) {
            return Ok(StepBrepSurface::BSpline(self.decode_bspline_surface(inst)?));
        }

        let names: Vec<&str> = inst.components.iter().map(|c| c.name.as_str()).collect();
        Err(StepBrepRefusal::Entity {
            source_fingerprint: self.source_fingerprint,
            instance_id: surf_id,
            relationship: "advanced_face.face_geometry",
            what: format!("unsupported STEP surface entity {names:?}"),
        })
    }

    #[allow(clippy::too_many_lines)] // Simple and complex RATIONAL_B_SPLINE_SURFACE decoder.
    fn decode_bspline_surface(
        &mut self,
        inst: &StepInstance,
    ) -> Result<StepBSplineSurface, StepBrepRefusal> {
        let id = inst.id;
        let (degree_u, degree_v, cp_grid_ids, u_closed, v_closed, u_mults, v_mults, u_knots, v_knots) =
            if inst.components.len() == 1 {
                let ent = &inst.components[0];
                let du = expect_usize(&ent.parameters, 1, id, "bspline_surface.u_degree", self.source_fingerprint)?;
                let dv = expect_usize(&ent.parameters, 2, id, "bspline_surface.v_degree", self.source_fingerprint)?;
                let grid = expect_ref_grid(
                    &ent.parameters,
                    3,
                    id,
                    "bspline_surface.control_points_list",
                    self.source_fingerprint,
                )?;
                let uc = expect_logical(&ent.parameters, 5, id, "bspline_surface.u_closed", self.source_fingerprint)?;
                let vc = expect_logical(&ent.parameters, 6, id, "bspline_surface.v_closed", self.source_fingerprint)?;
                let um = expect_usize_list(
                    &ent.parameters,
                    8,
                    id,
                    "bspline_surface.u_multiplicities",
                    self.source_fingerprint,
                )?;
                let vm = expect_usize_list(
                    &ent.parameters,
                    9,
                    id,
                    "bspline_surface.v_multiplicities",
                    self.source_fingerprint,
                )?;
                let uk = expect_f64_list(&ent.parameters, 10, id, "bspline_surface.u_knots", self.source_fingerprint)?;
                let vk = expect_f64_list(&ent.parameters, 11, id, "bspline_surface.v_knots", self.source_fingerprint)?;
                (du, dv, grid, uc, vc, um, vm, uk, vk)
            } else {
                let base = find_component(inst, "B_SPLINE_SURFACE", "bspline_surface", self.source_fingerprint)?;
                let with_knots = find_component(
                    inst,
                    "B_SPLINE_SURFACE_WITH_KNOTS",
                    "bspline_surface",
                    self.source_fingerprint,
                )?;
                let du = expect_usize(&base.parameters, 0, id, "bspline_surface.u_degree", self.source_fingerprint)?;
                let dv = expect_usize(&base.parameters, 1, id, "bspline_surface.v_degree", self.source_fingerprint)?;
                let grid = expect_ref_grid(
                    &base.parameters,
                    2,
                    id,
                    "bspline_surface.control_points_list",
                    self.source_fingerprint,
                )?;
                let uc = expect_logical(&base.parameters, 4, id, "bspline_surface.u_closed", self.source_fingerprint)?;
                let vc = expect_logical(&base.parameters, 5, id, "bspline_surface.v_closed", self.source_fingerprint)?;
                let um = expect_usize_list(
                    &with_knots.parameters,
                    0,
                    id,
                    "bspline_surface.u_multiplicities",
                    self.source_fingerprint,
                )?;
                let vm = expect_usize_list(
                    &with_knots.parameters,
                    1,
                    id,
                    "bspline_surface.v_multiplicities",
                    self.source_fingerprint,
                )?;
                let uk = expect_f64_list(
                    &with_knots.parameters,
                    2,
                    id,
                    "bspline_surface.u_knots",
                    self.source_fingerprint,
                )?;
                let vk = expect_f64_list(
                    &with_knots.parameters,
                    3,
                    id,
                    "bspline_surface.v_knots",
                    self.source_fingerprint,
                )?;
                (du, dv, grid, uc, vc, um, vm, uk, vk)
            };

        let total_cps: usize = cp_grid_ids.iter().map(Vec::len).sum();
        self.charge_control_points(total_cps)?;
        let mut control_points = Vec::with_capacity(cp_grid_ids.len());
        for row in &cp_grid_ids {
            let mut pt_row = Vec::with_capacity(row.len());
            for &pid in row {
                pt_row.push(self.decode_point3(pid)?);
            }
            control_points.push(pt_row);
        }

        let weights = if let Some(rat) = inst
            .components
            .iter()
            .find(|c| c.name.eq_ignore_ascii_case("RATIONAL_B_SPLINE_SURFACE"))
        {
            expect_f64_grid(
                &rat.parameters,
                0,
                id,
                "rational_bspline_surface.weights_data",
                self.source_fingerprint,
            )?
        } else {
            control_points
                .iter()
                .map(|row| vec![1.0; row.len()])
                .collect()
        };

        let knots_u = expand_knots(&u_mults, &u_knots, id, self.source_fingerprint)?;
        let knots_v = expand_knots(&v_mults, &v_knots, id, self.source_fingerprint)?;
        let u_closed = u_closed.unwrap_or_else(|| control_points.first() == control_points.last());
        let v_closed =
            v_closed.unwrap_or_else(|| control_points.iter().all(|row| row.first() == row.last()));
        let surf = StepBSplineSurface {
            degree_u,
            degree_v,
            control_points,
            weights,
            knots_u,
            knots_v,
            u_closed,
            v_closed,
        };
        surf.validate(self.source_fingerprint)?;
        Ok(surf)
    }

    fn charge_control_points(&mut self, count: usize) -> Result<(), StepBrepRefusal> {
        self.total_control_points = self.total_control_points.saturating_add(count);
        if self.total_control_points > self.limits.max_control_points {
            return Err(StepBrepRefusal::Resource {
                source_fingerprint: self.source_fingerprint,
                stage: "decode_bspline",
                what: format!(
                    "B-spline control-point total {} exceeds max_control_points {}",
                    self.total_control_points, self.limits.max_control_points
                ),
            });
        }
        Ok(())
    }

    fn decode_point3(&self, pt_id: u64) -> Result<Point3, StepBrepRefusal> {
        let inst = get_inst(self.by_id, pt_id, "cartesian_point", self.source_fingerprint)?;
        let ent = find_component(
            inst,
            "CARTESIAN_POINT",
            "cartesian_point",
            self.source_fingerprint,
        )?;
        let coords = expect_f64_list(
            &ent.parameters,
            1,
            pt_id,
            "cartesian_point.coordinates",
            self.source_fingerprint,
        )?;
        if coords.len() != 3 {
            return Err(StepBrepRefusal::Entity {
                source_fingerprint: self.source_fingerprint,
                instance_id: pt_id,
                relationship: "cartesian_point.coordinates",
                what: format!("expected 3D CARTESIAN_POINT, got {} coordinates", coords.len()),
            });
        }
        let p = Point3::new(
            coords[0] * self.unit_scale,
            coords[1] * self.unit_scale,
            coords[2] * self.unit_scale,
        );
        if !point_is_finite(p) {
            return Err(StepBrepRefusal::Entity {
                source_fingerprint: self.source_fingerprint,
                instance_id: pt_id,
                relationship: "cartesian_point.coordinates",
                what: "CARTESIAN_POINT produced non-finite coordinates".to_string(),
            });
        }
        Ok(p)
    }

    fn decode_direction(&self, dir_id: u64) -> Result<Vec3, StepBrepRefusal> {
        let inst = get_inst(self.by_id, dir_id, "direction", self.source_fingerprint)?;
        let ent = find_component(inst, "DIRECTION", "direction", self.source_fingerprint)?;
        let ratios = expect_f64_list(
            &ent.parameters,
            1,
            dir_id,
            "direction.direction_ratios",
            self.source_fingerprint,
        )?;
        if ratios.len() != 3 {
            return Err(StepBrepRefusal::Entity {
                source_fingerprint: self.source_fingerprint,
                instance_id: dir_id,
                relationship: "direction.direction_ratios",
                what: format!("expected 3D DIRECTION, got {} ratios", ratios.len()),
            });
        }
        let v = Vec3::new(ratios[0], ratios[1], ratios[2]);
        normalize_vec(v, dir_id, "direction", self.source_fingerprint)
    }

    fn decode_vector_unit(&self, vec_id: u64) -> Result<Vec3, StepBrepRefusal> {
        let inst = get_inst(self.by_id, vec_id, "vector", self.source_fingerprint)?;
        let ent = find_component(inst, "VECTOR", "vector", self.source_fingerprint)?;
        let dir_id = expect_ref(
            &ent.parameters,
            1,
            vec_id,
            "vector.orientation",
            self.source_fingerprint,
        )?;
        let mag = expect_f64(
            &ent.parameters,
            2,
            vec_id,
            "vector.magnitude",
            self.source_fingerprint,
        )?;
        let unit = self.decode_direction(dir_id)?;
        if mag < 0.0 {
            Ok(Vec3::new(-unit.x, -unit.y, -unit.z))
        } else {
            Ok(unit)
        }
    }

    fn decode_axis2_placement_3d(
        &self,
        pos_id: u64,
    ) -> Result<(Point3, Vec3, Vec3, Vec3), StepBrepRefusal> {
        let inst = get_inst(self.by_id, pos_id, "axis2_placement_3d", self.source_fingerprint)?;
        let ent = find_component(
            inst,
            "AXIS2_PLACEMENT_3D",
            "axis2_placement_3d",
            self.source_fingerprint,
        )?;
        let loc_id = expect_ref(
            &ent.parameters,
            1,
            pos_id,
            "axis2_placement_3d.location",
            self.source_fingerprint,
        )?;
        let origin = self.decode_point3(loc_id)?;
        let z_dir = match ent.parameters.get(2) {
            Some(StepValue::Reference(id)) => self.decode_direction(*id)?,
            Some(StepValue::Omitted) | None => Vec3::new(0.0, 0.0, 1.0),
            other => {
                return Err(StepBrepRefusal::Entity {
                    source_fingerprint: self.source_fingerprint,
                    instance_id: pos_id,
                    relationship: "axis2_placement_3d.axis",
                    what: format!("unexpected axis value {other:?}"),
                });
            }
        };
        let x_cand = match ent.parameters.get(3) {
            Some(StepValue::Reference(id)) => Some(self.decode_direction(*id)?),
            Some(StepValue::Omitted) | None => None,
            other => {
                return Err(StepBrepRefusal::Entity {
                    source_fingerprint: self.source_fingerprint,
                    instance_id: pos_id,
                    relationship: "axis2_placement_3d.ref_direction",
                    what: format!("unexpected ref_direction value {other:?}"),
                });
            }
        };
        let (x_dir, y_dir) = complete_orthonormal_frame(z_dir, x_cand);
        Ok((origin, z_dir, x_dir, y_dir))
    }
}

// ---------------------------------------------------------------------------
// Section 4: Crack-Free Adaptive B-Rep Tessellator & STEP-to-SDF Pipeline
// ---------------------------------------------------------------------------

/// Receipt recording tessellation quality, deviation bound, and topological invariants.
#[derive(Debug, Clone, PartialEq)]
pub struct StepBrepTessellationReceipt {
    /// Underlying STEP decode summary.
    pub decode: StepBrepDecodeReceipt,
    /// Conservative upper bound on chordal sagitta deviation in SI metres.
    pub max_chordal_deviation_m: f64,
    /// Tessellated vertex count.
    pub vertex_count: usize,
    /// Tessellated triangle count.
    pub triangle_count: usize,
    /// Signed enclosed volume in cubic metres.
    pub volume_m3: f64,
    /// Total wetted surface area in square metres.
    pub surface_area_m2: f64,
    /// Axis-aligned bounding box in SI metres.
    pub aabb_m: Aabb,
    /// Whether `HalfEdgeMesh::from_triangles` + `check_invariants()` passed cleanly.
    pub halfedge_manifold: bool,
    /// Euler characteristic `chi = V - E + F`.
    pub euler_characteristic: i64,
    /// Betti numbers `[b0, b1, b2]` (`b0` = shells, `b1 = 2*g`, `b2 = b0` for closed shells).
    pub betti_numbers: [usize; 3],
    /// Deterministic BLAKE3 hash of canonical tessellated positions and triangle indices.
    pub mesh_blake3: [u8; 32],
}

/// Output of crack-free adaptive tessellation of a decoded STEP B-rep solid.
#[derive(Debug, Clone)]
pub struct StepBrepTessellation {
    /// Closed outward-oriented triangle soup in SI metres.
    pub soup: Soup,
    /// Per-triangle source `ADVANCED_FACE` index into `StepBrepSolid::faces`.
    pub face_ids: Vec<usize>,
    /// Tessellation receipt with chordal deviation, volume, and Betti numbers.
    pub receipt: StepBrepTessellationReceipt,
}

/// Complete outcome of importing a native STEP AP203/AP214/AP242 `ADVANCED_BREP`
/// solid directly into a quarantined `Evidence<TiledSdf>`.
#[derive(Debug)]
pub struct StepBrepImportOutcome {
    /// Decoded native B-rep solid in SI metres.
    pub brep: DecodedStepBrep,
    /// Crack-free adaptive tessellation and topological invariants.
    pub tessellation: StepBrepTessellation,
    /// Quarantined SDF evidence and composed import receipt.
    pub sdf: StepImportOutcome,
    /// Rep Router edge spec governing this import conversion.
    pub router_edge: ConverterSpec,
}

// Factors multiplying forward differences in the first and second derivative
// control nets, in coordinates normalized to [0,1]. A zero second denominator
// means a kink is possible, so a bounded second derivative cannot be assumed.
fn spline_factors(
    knots: &[f64],
    degree: usize,
    id: u64,
    source_fingerprint: u64,
    cx: &Cx<'_>,
) -> Result<Vec<[f64; 2]>, StepBrepRefusal> {
    let count = knots.len() - degree - 1;
    let span = knots[count] - knots[degree];
    let mut factors = Vec::with_capacity(count - 1);
    for i in 0..count - 1 {
        if i.is_multiple_of(POLL_STRIDE) {
            check_cx(cx, "spline_derivatives")?;
        }
        let end = knots[i + degree + 1];
        let first = degree as f64 * span / (end - knots[i + 1]);
        let second = if i + 2 < count {
            (degree - 1) as f64 * span / (end - knots[i + 2])
        } else {
            0.0
        };
        if !first.is_finite()
            || !second.is_finite()
            || first <= 0.0
            || (i + 2 < count && second <= 0.0)
        {
            return Err(StepBrepRefusal::Geometry {
                source_fingerprint,
                stage: "spline_derivatives",
                what: format!(
                    "STEP #{id} requires regular C1 spans. Split at repeated knots or supply a faceted surface."
                ),
            });
        }
        factors.push([first, second]);
    }
    Ok(factors)
}

fn second_difference(a: Point3, b: Point3, c: Point3, factors: &[[f64; 2]], i: usize) -> f64 {
    let before = b.delta_from(a).scale(factors[i][0]);
    let after = c.delta_from(b).scale(factors[i + 1][0]);
    let value = vec_sub(after, before).scale(factors[i][1]).norm();
    if value.is_finite() {
        value
    } else {
        f64::INFINITY
    }
}

/// An upper bound of |c''| on a rational spline whose parameter runs from 0 to 1.
///
/// With A = w (P - o) the curve is c = o + A / w, and it stays within R = max |P - o| of o. For the
/// least weight w0 that gives |c'| <= (|A'| + R |w'|) / w0 and
/// |c''| <= (|A''| + 2 |c'| |w'| + R |w''|) / w0. The factors are those of `spline_factors`.
fn rational_bend(bs: &StepBSplineCurve, factors: &[[f64; 2]]) -> f64 {
    let (first, last) = (
        bs.control_points[0],
        bs.control_points[bs.control_points.len() - 1],
    );
    let middle = first.offset(last.delta_from(first).scale(0.5));
    let least = bs.weights.iter().copied().fold(f64::INFINITY, f64::min);
    let reach = bs
        .control_points
        .iter()
        .map(|p| p.delta_from(middle).norm())
        .fold(0.0, f64::max);
    // First differences of A and w, each times its factor.
    let slopes: Vec<(Vec3, f64)> = factors
        .iter()
        .enumerate()
        .map(|(i, factor)| {
            let [a, b] =
                [i, i + 1].map(|k| bs.control_points[k].delta_from(middle).scale(bs.weights[k]));
            (
                vec_sub(b, a).scale(factor[0]),
                (bs.weights[i + 1] - bs.weights[i]) * factor[0],
            )
        })
        .collect();
    let (mut a1, mut w1, mut a2, mut w2) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for &(a, w) in &slopes {
        a1 = a1.max(a.norm());
        w1 = w1.max(w.abs());
    }
    for (pair, factor) in slopes.windows(2).zip(factors) {
        a2 = a2.max(vec_sub(pair[1].0, pair[0].0).scale(factor[1]).norm());
        w2 = w2.max(((pair[1].1 - pair[0].1) * factor[1]).abs());
    }
    let speed = (a1 + reach * w1) / least;
    let bend = (a2 + 2.0 * speed * w1 + reach * w2) / least;
    if bend.is_finite() { bend } else { f64::INFINITY }
}

// Nonnegative spline bases sum to one. Maxima of derivative control-vector
// norms therefore bound derivatives everywhere, including between samples.
// On an n by n grid the two linear interpolations cost (Muu+Mvv)/(8 n²).
// Splitting each bilinear cell on its diagonal adds at most Muv/(4 n²):
// its corner cross difference multiplies min(s,t) - st, in [0,1/4].
fn spline_chord_factor(
    bs: &StepBSplineSurface,
    id: u64,
    source_fingerprint: u64,
    cx: &Cx<'_>,
) -> Result<f64, StepBrepRefusal> {
    bs.validate(source_fingerprint)?;
    if bs.u_closed || bs.v_closed || bs.weights.iter().flatten().any(|&w| w != 1.0) {
        return Err(StepBrepRefusal::Geometry {
            source_fingerprint,
            stage: "spline_chord_bound",
            what: format!("face #{id} needs an open, unit-weight spline patch for a chord bound"),
        });
    }
    let u = spline_factors(&bs.knots_u, bs.degree_u, id, source_fingerprint, cx)?;
    let v = spline_factors(&bs.knots_v, bs.degree_v, id, source_fingerprint, cx)?;
    let p = &bs.control_points;
    let (mut uu, mut uv, mut vv) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (i, row) in p.iter().enumerate() {
        for (j, &a) in row.iter().enumerate() {
            if (i * row.len() + j).is_multiple_of(POLL_STRIDE) {
                check_cx(cx, "spline_chord_bound")?;
            }
            if i + 2 < p.len() {
                uu = uu.max(second_difference(a, p[i + 1][j], p[i + 2][j], &u, i));
            }
            if j + 2 < row.len() {
                vv = vv.max(second_difference(a, row[j + 1], row[j + 2], &v, j));
            }
            if i < u.len() && j < v.len() {
                let du = p[i + 1][j].delta_from(a);
                let next = p[i + 1][j + 1].delta_from(row[j + 1]);
                let mixed = vec_sub(next, du).norm() * u[i][0] * v[j][0];
                if !mixed.is_finite() {
                    return Err(StepBrepRefusal::Geometry {
                        source_fingerprint,
                        stage: "spline_chord_bound",
                        what: format!("face #{id} has a non-finite mixed derivative"),
                    });
                }
                uv = uv.max(mixed);
            }
        }
    }
    Ok(((uu + vv + 2.0 * uv) / 8.0).next_up())
}

// Select the shared subdivision count *before* emitting any boundary
// vertices. Straight edges of a bowed face need the same samples on the
// adjoining planar face. Other edges retain their own sampling policy.
fn spline_grid(
    solid: &StepBrepSolid,
    limits: StepBrepLimits,
    source_fingerprint: u64,
    cx: &Cx<'_>,
) -> Result<(Vec<usize>, Vec<f64>), StepBrepRefusal> {
    let mut edges = vec![0; solid.edges.len()];
    let mut bounds = vec![0.0; solid.faces.len()];
    let cap = limits.max_surface_grid.min(limits.max_curve_segments);
    let mut n = 1;
    let mut count = 0;
    for (fi, face) in solid.faces.iter().enumerate() {
        let StepBrepSurface::BSpline(bs) = &face.surface else {
            continue;
        };
        check_cx(cx, "spline_grid")?;
        if face.loops.len() != 1 || face.loops[0].edges.len() != 4 {
            return Err(StepBrepRefusal::Geometry {
                source_fingerprint,
                stage: "spline_grid",
                what: format!(
                    "face #{} needs four rectangular isoline trims for a chord bound",
                    face.step_id
                ),
            });
        }
        let factor = spline_chord_factor(bs, face.step_id, source_fingerprint, cx)?;
        let required = det::sqrt(factor / limits.chord_tol_m).ceil();
        if !required.is_finite() || required > cap as f64 {
            return Err(StepBrepRefusal::Resource {
                source_fingerprint,
                stage: "spline_grid",
                what: format!(
                    "face #{} needs {required} subdivisions for {} m, grid/edge cap {cap}",
                    face.step_id, limits.chord_tol_m
                ),
            });
        }
        n = n.max(required as usize);
        count += 1;
        bounds[fi] = factor;
        for oe in &face.loops[0].edges {
            if !matches!(
                solid.edges.get(oe.edge_index).map(|edge| &edge.curve),
                Some(StepBrepCurve::Line { .. } | StepBrepCurve::BSpline(_))
            ) {
                return Err(StepBrepRefusal::Geometry {
                    source_fingerprint,
                    stage: "spline_grid",
                    what: format!("face #{} needs line or spline isoline trims", face.step_id),
                });
            }
            edges[oe.edge_index] = 1;
        }
    }
    if count > limits.max_output_triangles / (2 * n * n) {
        return Err(StepBrepRefusal::Resource {
            source_fingerprint,
            stage: "spline_grid",
            what: format!("{count} spline faces at {n} subdivisions exceed the triangle budget"),
        });
    }
    for segments in &mut edges {
        *segments *= n;
    }
    for bound in &mut bounds {
        *bound /= (n * n) as f64;
    }
    Ok((edges, bounds))
}

fn is_round(surface: &StepBrepSurface) -> bool {
    !matches!(
        surface,
        StepBrepSurface::Plane { .. } | StepBrepSurface::BSpline(_)
    )
}

fn edges_of(face: &StepBrepFace) -> impl Iterator<Item = usize> + '_ {
    face.loops
        .iter()
        .flat_map(|lp| lp.edges.iter().map(|oe| oe.edge_index))
}

/// Whether a round face is bounded by anything but two whole circles and straight lines. Those two
/// circles can be joined directly on a cylinder or cone.
fn is_trimmed_round(solid: &StepBrepSolid, face: &StepBrepFace) -> bool {
    let mut circles = BTreeSet::new();
    let mut other = !matches!(
        face.surface,
        StepBrepSurface::Cylinder { .. } | StepBrepSurface::Cone { .. }
    );
    for index in edges_of(face) {
        let edge = &solid.edges[index];
        match edge.curve {
            StepBrepCurve::Circle { .. } if edge.start_vertex == edge.end_vertex => {
                circles.insert(index);
            }
            StepBrepCurve::Line { .. } => {}
            _ => other = true,
        }
    }
    is_round(&face.surface) && (other || circles.len() != 2)
}

struct MeshedFaces {
    positions: Vec<Point3>,
    triangles: Vec<[u32; 3]>,
    face_ids: Vec<usize>,
    max_dev_m: f64,
}

/// How the spline faces of a solid are meshed.
enum Splines {
    /// Each is a plain patch between its own four sides, so one grid does for all: how many parts
    /// each edge has, and how far each face may be from its surface between the grid points.
    Grid {
        segments: Vec<usize>,
        bounds: Vec<f64>,
    },
    /// At least one is trimmed, weighted or closed. Each is meshed like a trimmed round face.
    Sheets(Vec<Option<SplineSheet>>),
}

fn spline_sheets(
    solid: &StepBrepSolid,
    source_fingerprint: u64,
    cx: &Cx<'_>,
) -> Result<Splines, StepBrepRefusal> {
    let sheets = solid.faces.iter().map(|face| match &face.surface {
        StepBrepSurface::BSpline(bs) => {
            SplineSheet::new(bs, face.step_id, source_fingerprint, cx).map(Some)
        }
        _ => Ok(None),
    });
    Ok(Splines::Sheets(sheets.collect::<Result<_, _>>()?))
}

/// Raise `parts` where a spline face needs more samples on an edge than it has. Returns whether
/// any did.
fn split_spline_edges(
    solid: &StepBrepSolid,
    sheets: &[Option<SplineSheet>],
    (edge_samples, positions): (&[Vec<u32>], &[Point3]),
    limits: StepBrepLimits,
    parts: &mut [usize],
    source_fingerprint: u64,
    cx: &Cx<'_>,
) -> Result<bool, StepBrepRefusal> {
    let mut wanted = vec![1_usize; parts.len()];
    for (face, sheet) in solid.faces.iter().zip(sheets) {
        let Some(sheet) = sheet else {
            continue;
        };
        check_cx(cx, "spline_edges")?;
        let finer =
            round_face::finer_edges(face, sheet, edge_samples, positions, limits.chord_tol_m)
                .map_err(|what| StepBrepRefusal::Geometry {
                    source_fingerprint,
                    stage: "spline_edges",
                    what: format!("face #{} is a spline surface, and {what}", face.step_id),
                })?;
        for (edge, times) in finer {
            let segments = (edge_samples[edge].len() - 1).saturating_mul(times);
            if segments > limits.max_curve_segments {
                return Err(StepBrepRefusal::Resource {
                    source_fingerprint,
                    stage: "spline_edges",
                    what: format!(
                        "edge #{} on the spline face #{} needs {segments} segments for {} m, more than {}",
                        solid.edges[edge].step_id,
                        face.step_id,
                        limits.chord_tol_m,
                        limits.max_curve_segments
                    ),
                });
            }
            wanted[edge] = wanted[edge].max(times);
        }
    }
    for (part, times) in parts.iter_mut().zip(&wanted) {
        *part *= times;
    }
    Ok(wanted.iter().any(|&times| times > 1))
}

/// Sample every edge once and mesh every face between its samples. Returns `None` if a round face
/// needs finer edges, which are then marked in `fine`, or a spline face more of them, which is
/// then written in `parts`.
fn mesh_faces(
    solid: &StepBrepSolid,
    limits: StepBrepLimits,
    splines: &Splines,
    (fine, parts): (&mut [bool], &mut [usize]),
    source_fingerprint: u64,
    cx: &Cx<'_>,
) -> Result<Option<MeshedFaces>, StepBrepRefusal> {
    let mut positions: Vec<Point3> = solid.vertices.iter().map(|v| v.position).collect();
    let mut max_dev_m: f64 = 0.0;

    // Step 1: Discretize every unique EDGE_CURVE once into the shared vertex pool.
    // `edge_samples[ei]` lists shared vertex indices from `start_vertex` to `end_vertex`
    // inclusive. For a closed single-vertex circle (`start == end`), the last element
    // equals `start_vertex`.
    let mut edge_samples: Vec<Vec<u32>> = Vec::with_capacity(solid.edges.len());
    for (ei, edge) in solid.edges.iter().enumerate() {
        if ei.is_multiple_of(POLL_STRIDE) {
            check_cx(cx, "tessellate_edges")?;
        }
        let mut sampling = limits;
        if fine[ei] {
            sampling.chord_tol_m *= round_face::EDGE_SHARE;
        }
        let segments = match splines {
            Splines::Grid { segments, .. } => segments[ei],
            Splines::Sheets(_) => 0,
        };
        let (pts, dev) = sample_edge_curve(
            solid,
            edge,
            sampling,
            (segments, parts[ei]),
            &mut positions,
            source_fingerprint,
            cx,
        )?;
        if !dev.is_finite() || dev > limits.chord_tol_m {
            return Err(StepBrepRefusal::Resource {
                source_fingerprint,
                stage: "tessellate_edges",
                what: format!("edge #{} deviation {dev} m exceeds {} m at {} segments", edge.step_id, limits.chord_tol_m, pts.len() - 1),
            });
        }
        max_dev_m = max_dev_m.max(dev);
        edge_samples.push(pts);
    }
    if let Splines::Sheets(sheets) = splines
        && split_spline_edges(
            solid,
            sheets,
            (&edge_samples, &positions),
            limits,
            parts,
            source_fingerprint,
            cx,
        )?
    {
        return Ok(None);
    }

    // Step 2: Tessellate each ADVANCED_FACE respecting exact shared edge vertices.
    let mut triangles: Vec<[u32; 3]> = Vec::new();
    let mut face_ids: Vec<usize> = Vec::new();
    let mut again = false;

    for (fi, face) in solid.faces.iter().enumerate() {
        if fi.is_multiple_of(POLL_STRIDE) {
            check_cx(cx, "tessellate_faces")?;
        }
        let (sheet, spline_bound) = match splines {
            Splines::Grid { bounds, .. } => (None, bounds[fi]),
            Splines::Sheets(sheets) => (sheets[fi].as_ref(), 0.0),
        };
        let made = tessellate_face(
            solid,
            face,
            sheet,
            &edge_samples,
            &mut positions,
            limits,
            source_fingerprint,
            cx,
        );
        if is_round(&face.surface)
            && matches!(made, Err(StepBrepRefusal::Geometry { .. }))
            && edges_of(face).any(|edge| !fine[edge])
        {
            for edge in edges_of(face) {
                fine[edge] = true;
            }
            again = true;
            continue;
        }
        let (ft, surf_dev) = made?;
        // The spline term bounds interpolation at exact surface vertices.
        // The convex combination of actual vertex offsets costs at most
        // the largest such offset, including at shared trims.
        let dev = surf_dev + spline_bound;
        if !dev.is_finite() || dev > limits.chord_tol_m {
            return Err(StepBrepRefusal::Geometry {
                source_fingerprint,
                stage: "tessellate_faces",
                what: format!("face #{} bound {dev} m exceeds {} m. Refine the trim or relax chord_tol_m.", face.step_id, limits.chord_tol_m),
            });
        }
        max_dev_m = max_dev_m.max(dev);
        if triangles.len() + ft.len() > limits.max_output_triangles {
            return Err(StepBrepRefusal::Resource {
                source_fingerprint,
                stage: "tessellate_faces",
                what: format!(
                    "tessellation triangle count exceeds max_output_triangles {}",
                    limits.max_output_triangles
                ),
            });
        }
        for tri in ft {
            triangles.push(tri);
            face_ids.push(fi);
        }
    }

    Ok((!again).then_some(MeshedFaces {
        positions,
        triangles,
        face_ids,
        max_dev_m,
    }))
}

/// Turn the triangles round each cavity to look into it. That it is one says the list it stands in, so
/// a file whose faces look the wrong way there is read right too.
fn turn_voids(
    solid: &StepBrepSolid,
    positions: &[Point3],
    triangles: &mut [[u32; 3]],
    face_ids: &[usize],
    source_fingerprint: u64,
    cx: &Cx<'_>,
) -> Result<(), StepBrepRefusal> {
    let Some(&first) = solid.voids.first() else {
        return Ok(());
    };
    let start = |face: usize| face_ids.partition_point(|&id| id < face);
    let outer = Soup {
        positions: positions.to_vec(),
        triangles: triangles[..start(first)].to_vec(),
    };
    for (n, &face) in solid.voids.iter().enumerate() {
        check_cx(cx, "voids")?;
        let end = solid.voids.get(n + 1).map_or(face_ids.len(), |&next| start(next));
        let shell = &mut triangles[start(face)..end];
        let within = |t: &[u32; 3]| winding_exact(&outer, positions[t[0] as usize]).abs() > 0.5;
        if !shell.first().is_some_and(within) {
            return Err(StepBrepRefusal::Geometry {
                source_fingerprint,
                stage: "voids",
                what: format!(
                    "the cavity with face #{} is not inside its solid",
                    solid.faces[face].step_id
                ),
            });
        }
        if signed_enclosed_volume(positions, shell) > 0.0 {
            for triangle in shell {
                triangle.swap(1, 2);
            }
        }
    }
    Ok(())
}

/// Crack-free adaptive tessellation of a decoded STEP `ADVANCED_BREP` solid.
///
/// Every unique `EDGE_CURVE` is sampled once into a shared vertex pool so adjacent
/// faces share bitwise-identical boundary vertices with zero T-junctions or seam cracks.
///
/// # Errors
/// Returns [`StepBrepRefusal`] on degenerate trim loops, resource limit exhaustion,
/// or cancellation.
#[allow(clippy::too_many_lines)]
pub fn tessellate_step_brep(
    decoded: &DecodedStepBrep,
    limits: StepBrepLimits,
    cx: &Cx<'_>,
) -> Result<StepBrepTessellation, StepBrepRefusal> {
    let source_fingerprint = decoded.receipt.source_fingerprint;
    check_cx(cx, "tessellate_step_brep")?;
    limits.validate(source_fingerprint)?;

    let solid = &decoded.solid;
    let mut splines = match spline_grid(solid, limits, source_fingerprint, cx) {
        Ok((segments, bounds)) => Splines::Grid { segments, bounds },
        Err(StepBrepRefusal::Geometry { .. }) => spline_sheets(solid, source_fingerprint, cx)?,
        Err(other) => return Err(other),
    };
    // The edges of a trimmed round face are sampled finer from the start, those of any other round
    // face once it asks for it. Then the solid is meshed again. Edges only get finer, so this ends.
    let mut fine = vec![false; solid.edges.len()];
    for face in solid.faces.iter().filter(|face| is_trimmed_round(solid, face)) {
        for edge in edges_of(face) {
            fine[edge] = true;
        }
    }
    let mut parts = vec![1_usize; solid.edges.len()];
    let MeshedFaces {
        positions,
        mut triangles,
        face_ids,
        max_dev_m,
    } = loop {
        match mesh_faces(
            solid,
            limits,
            &splines,
            (&mut fine, &mut parts),
            source_fingerprint,
            cx,
        ) {
            Ok(Some(meshed)) => break meshed,
            Ok(None) => {}
            // It has four sides, but they are not those of the patch.
            Err(StepBrepRefusal::Geometry {
                stage: "spline_grid",
                ..
            }) if matches!(splines, Splines::Grid { .. }) => {
                splines = spline_sheets(solid, source_fingerprint, cx)?;
            }
            Err(other) => return Err(other),
        }
    };

    if triangles.is_empty() {
        return Err(StepBrepRefusal::Geometry {
            source_fingerprint,
            stage: "tessellate_step_brep",
            what: "STEP B-rep tessellation produced zero triangles".to_string(),
        });
    }
    turn_voids(solid, &positions, &mut triangles, &face_ids, source_fingerprint, cx)?;

    // Compact any unused vertices deterministically.
    let (compact_pos, compact_tris) = compact_mesh(&positions, &triangles);
    let soup = Soup {
        positions: compact_pos,
        triangles: compact_tris,
    };

    let (volume_m3, surface_area_m2, aabb_m) = soup_metrics(&soup);
    let (halfedge_manifold, euler_characteristic, betti_numbers) =
        compute_mesh_topology(&soup);
    let mesh_blake3 = hash_soup_blake3(&soup);

    let receipt = StepBrepTessellationReceipt {
        decode: decoded.receipt.clone(),
        max_chordal_deviation_m: max_dev_m,
        vertex_count: soup.positions.len(),
        triangle_count: soup.triangles.len(),
        volume_m3,
        surface_area_m2,
        aabb_m,
        halfedge_manifold,
        euler_characteristic,
        betti_numbers,
        mesh_blake3,
    };

    Ok(StepBrepTessellation {
        soup,
        face_ids,
        receipt,
    })
}

/// End-to-end native STEP AP203/AP214/AP242 `ADVANCED_BREP` import directly to a
/// receipt-backed `Evidence<TiledSdf>`.
///
/// # Errors
/// Returns [`StepBrepRefusal`] on syntax, schema, unit, entity, tessellation,
/// watertightness/manifold, SDF build, or cancellation failures.
pub fn import_step_brep_to_sdf(
    step_bytes: &[u8],
    solid_id: Option<u64>,
    limits: StepBrepLimits,
    target_h_m: f64,
    cx: &Cx<'_>,
) -> Result<StepBrepImportOutcome, StepBrepRefusal> {
    check_cx(cx, "import_step_brep_to_sdf")?;
    let parsed = parse_step_with_limits(step_bytes, limits.syntax_limits)?;
    let brep = decode_step_brep(&parsed, solid_id, limits, cx)?;
    let tessellation = tessellate_step_brep(&brep, limits, cx)?;

    let dev_hi = tessellation
        .receipt
        .max_chordal_deviation_m
        .max(1e-12)
        .next_up();
    let deviation = NumericalCertificate::estimate(0.0, dev_hi);
    let unit_m = UnitId::try_new("m").map_err(|err| StepBrepRefusal::Unit {
        source_fingerprint: parsed.receipt().source_fingerprint(),
        what: format!("failed to construct SI metre UnitId: {err}"),
    })?;

    let mut cfg_hash = 0xcbf2_9ce4_8422_2325_u64;
    for b in limits.chord_tol_m.to_bits().to_le_bytes() {
        cfg_hash ^= u64::from(b);
        cfg_hash = cfg_hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let tessellator = StepTessellatorIdentity {
        name: STEP_BREP_MATERIALIZER_NAME.to_string(),
        version: STEP_BREP_DECODER_VERSION.to_string(),
        configuration_fingerprint: cfg_hash,
    };

    let sdf = import_step_tessellation(
        &parsed,
        tessellation.soup.clone(),
        tessellator,
        deviation,
        unit_m,
        target_h_m,
        cx,
    )
    .map_err(|err| StepBrepRefusal::Import(Box::new(err)))?;

    let router_edge = step_brep_import_converter_spec(sdf.receipt().combined_numerical().hi);
    Ok(StepBrepImportOutcome {
        brep,
        tessellation,
        sdf,
        router_edge,
    })
}

/// `spline_segments` is the number of segments on a grid of plain spline patches, or 0. Otherwise the
/// edge has `parts` times as many as its own bend asks for.
#[allow(clippy::too_many_lines)] // Adaptive chord-bounded curve sampler across all curve kinds.
fn sample_edge_curve(
    solid: &StepBrepSolid,
    edge: &StepBrepEdge,
    limits: StepBrepLimits,
    (spline_segments, parts): (usize, usize),
    positions: &mut Vec<Point3>,
    source_fingerprint: u64,
    cx: &Cx<'_>,
) -> Result<(Vec<u32>, f64), StepBrepRefusal> {
    let v_start = edge.start_vertex as u32;
    let v_end = edge.end_vertex as u32;
    let p_start = solid.vertices[edge.start_vertex].position;
    let p_end = solid.vertices[edge.end_vertex].position;
    let closed_loop = edge.start_vertex == edge.end_vertex;

    match &edge.curve {
        StepBrepCurve::Line { .. } => {
            let mut verts = vec![v_start];
            let segments = spline_segments.max(parts);
            for i in 1..segments {
                let t = i as f64 / segments as f64;
                verts.push(positions.len() as u32);
                positions.push(p_start.offset(p_end.delta_from(p_start).scale(t)));
            }
            verts.push(v_end);
            Ok((verts, 0.0))
        }
        StepBrepCurve::Circle {
            center,
            x_dir,
            y_dir,
            radius,
            ..
        } => {
            let theta_start = angle_in_frame(p_start, *center, *x_dir, *y_dir);
            let sweep = if closed_loop {
                if edge.same_sense { TAU } else { -TAU }
            } else {
                let theta_end = angle_in_frame(p_end, *center, *x_dir, *y_dir);
                arc_sweep(theta_start, theta_end, edge.same_sense)
            };
            let abs_sweep = sweep.abs();
            let ratio = (1.0 - limits.chord_tol_m / (*radius).max(1e-12)).clamp(-1.0, 1.0);
            let dtheta_max = (2.0 * det::acos(ratio)).max(1e-4);
            let min_for_arc = if closed_loop {
                limits.min_circle_segments
            } else {
                ((abs_sweep / TAU) * limits.min_circle_segments as f64)
                    .ceil()
                    .max(2.0) as usize
            };
            let needed = (abs_sweep / dtheta_max).ceil().max(min_for_arc as f64) as usize;
            let n = needed.clamp(min_for_arc.max(2), limits.max_curve_segments) * parts;
            let mut verts = Vec::with_capacity(n + 1);
            verts.push(v_start);
            for k in 1..n {
                let th = theta_start + sweep * (k as f64 / n as f64);
                let (s, c) = det::sin_cos(th);
                let pt = center
                    .offset(x_dir.scale(c * *radius))
                    .offset(y_dir.scale(s * *radius));
                let id = positions.len() as u32;
                positions.push(pt);
                verts.push(id);
            }
            verts.push(v_end);
            let half_step = abs_sweep / (2.0 * n as f64);
            let chord_dev = *radius * (1.0 - det::cos(half_step)).max(0.0);
            Ok((verts, chord_dev))
        }
        StepBrepCurve::Ellipse {
            center,
            x_dir,
            y_dir,
            semi_axis_1,
            semi_axis_2,
            ..
        } => {
            let theta_start = ellipse_angle_in_frame(
                p_start,
                *center,
                *x_dir,
                *y_dir,
                *semi_axis_1,
                *semi_axis_2,
            );
            let sweep = if closed_loop {
                if edge.same_sense { TAU } else { -TAU }
            } else {
                let theta_end = ellipse_angle_in_frame(
                    p_end,
                    *center,
                    *x_dir,
                    *y_dir,
                    *semi_axis_1,
                    *semi_axis_2,
                );
                arc_sweep(theta_start, theta_end, edge.same_sense)
            };
            let abs_sweep = sweep.abs();
            let r_max = semi_axis_1.max(*semi_axis_2);
            let ratio = (1.0 - limits.chord_tol_m / r_max.max(1e-12)).clamp(-1.0, 1.0);
            let dtheta_max = (2.0 * det::acos(ratio)).max(1e-4);
            let min_for_arc = if closed_loop {
                limits.min_circle_segments
            } else {
                ((abs_sweep / TAU) * limits.min_circle_segments as f64)
                    .ceil()
                    .max(2.0) as usize
            };
            let needed = (abs_sweep / dtheta_max).ceil().max(min_for_arc as f64) as usize;
            let n = needed.clamp(min_for_arc.max(2), limits.max_curve_segments) * parts;
            let mut verts = Vec::with_capacity(n + 1);
            verts.push(v_start);
            for k in 1..n {
                let th = theta_start + sweep * (k as f64 / n as f64);
                let (s, c) = det::sin_cos(th);
                let pt = center
                    .offset(x_dir.scale(c * *semi_axis_1))
                    .offset(y_dir.scale(s * *semi_axis_2));
                let id = positions.len() as u32;
                positions.push(pt);
                verts.push(id);
            }
            verts.push(v_end);
            let half_step = abs_sweep / (2.0 * n as f64);
            let chord_dev = r_max * (1.0 - det::cos(half_step)).max(0.0);
            Ok((verts, chord_dev))
        }
        StepBrepCurve::BSpline(bs) => {
            bs.validate(source_fingerprint)?;
            let (t0, t1) = bs.domain();
            let factors =
                spline_factors(&bs.knots, bs.degree, edge.step_id, source_fingerprint, cx);
            let (mut curvature, mut kink) = (0.0_f64, 0.0_f64);
            match factors {
                Ok(factors) => {
                    for (i, p) in bs.control_points.windows(3).enumerate() {
                        if i.is_multiple_of(POLL_STRIDE) {
                            check_cx(cx, "spline_edge_bound")?;
                        }
                        curvature = curvature.max(second_difference(p[0], p[1], p[2], &factors, i));
                    }
                    if bs.weights.iter().any(|&w| w != 1.0) {
                        curvature = rational_bend(bs, &factors);
                    }
                }
                // Arcs joined at knots of full multiplicity: bounded arc by arc.
                Err(StepBrepRefusal::Geometry { .. }) => {
                    [curvature, kink] =
                        SplineSheet::bend_of_curve(bs, edge.step_id, source_fingerprint, cx)?;
                }
                Err(other) => return Err(other),
            }
            let n = if spline_segments == 0 {
                (det::sqrt(curvature / (8.0 * limits.chord_tol_m)).ceil() as usize)
                    .clamp(8, limits.max_curve_segments)
                    * parts
            } else {
                spline_segments
            };
            let (mut start, mut end) = if edge.same_sense { (t0, t1) } else { (t1, t0) };
            let off = |start: f64, end: f64| {
                let gaps = [(p_start, start), (p_end, end)].map(|(p, t)| p.delta_from(bs.eval(t)));
                gaps[0].norm().max(gaps[1].norm())
            };
            let mut offset = off(start, end);
            let chord = curvature / (8.0 * (n * n) as f64) + kink / (4.0 * n as f64);
            if spline_segments == 0 && offset + chord > limits.chord_tol_m {
                if closed_loop {
                    let vertex = (v_start, p_start);
                    return round_from_its_vertex(bs, edge, vertex, n, chord, positions, cx);
                }
                // The curve of an edge may go on beyond its vertices.
                let from = t0 + (t1 - t0) * nearest_share(bs, p_start, cx)?;
                let to = t0 + (t1 - t0) * nearest_share(bs, p_end, cx)?;
                let onward = if edge.same_sense {
                    from < to
                } else {
                    to < from
                };
                if onward {
                    (start, end) = (from, to);
                    offset = off(start, end);
                }
            }
            let mut verts = Vec::with_capacity(n + 1);
            verts.push(v_start);
            for k in 1..n {
                if k.is_multiple_of(POLL_STRIDE) {
                    check_cx(cx, "spline_edge_samples")?;
                }
                let t = start + (end - start) * (k as f64 / n as f64);
                let id = positions.len() as u32;
                positions.push(bs.eval(t));
                verts.push(id);
            }
            verts.push(v_end);
            Ok((verts, (offset + chord).next_up()))
        }
    }
}

/// Where a curve comes nearest to a point, as a share of its range: the nearest of many samples, then thirds
/// between its neighbours.
fn nearest_share(bs: &StepBSplineCurve, p: Point3, cx: &Cx<'_>) -> Result<f64, StepBrepRefusal> {
    let (t0, t1) = bs.domain();
    let far = |share: f64| bs.eval(t0 + (t1 - t0) * share).delta_from(p).norm();
    let tries = 8 * bs.control_points.len();
    let (mut nearest, mut least) = (0, f64::INFINITY);
    for k in 0..=tries {
        if k.is_multiple_of(POLL_STRIDE) {
            check_cx(cx, "spline_edge_samples")?;
        }
        let distance = far(k as f64 / tries as f64);
        if distance < least {
            (nearest, least) = (k, distance);
        }
    }
    let (mut low, mut high) = (
        nearest.saturating_sub(1) as f64 / tries as f64,
        (nearest + 1).min(tries) as f64 / tries as f64,
    );
    for _ in 0..80 {
        let third = (high - low) / 3.0;
        if far(low + third) < far(high - third) {
            high -= third;
        } else {
            low += third;
        }
    }
    Ok(0.5 * (low + high))
}

/// The samples of a closed spline edge whose one vertex lies elsewhere than where the curve begins. They go
/// round from the vertex. One stands where the curve begins, so that no chord, which costs at most `chord`,
/// goes over that joint.
fn round_from_its_vertex(
    bs: &StepBSplineCurve,
    edge: &StepBrepEdge,
    (vertex, p): (u32, Point3),
    n: usize,
    chord: f64,
    positions: &mut Vec<Point3>,
    cx: &Cx<'_>,
) -> Result<(Vec<u32>, f64), StepBrepRefusal> {
    let (t0, t1) = bs.domain();
    let whole = t1 - t0;
    let from = nearest_share(bs, p, cx)?;

    // How far round from the vertex each sample is, as a share of the whole.
    let joint = if edge.same_sense { 1.0 - from } else { from };
    let mut shares: Vec<f64> = (1..n)
        .map(|k| k as f64 / n as f64)
        .filter(|share| (share - joint).abs() > 1e-3 / n as f64)
        .collect();
    if joint > 0.0 && joint < 1.0 {
        shares.push(joint);
    }
    shares.sort_by(f64::total_cmp);
    let mut verts = vec![vertex];
    for (k, share) in shares.into_iter().enumerate() {
        if k.is_multiple_of(POLL_STRIDE) {
            check_cx(cx, "spline_edge_samples")?;
        }
        let over = if share > joint { 1.0 } else { 0.0 };
        let at = if edge.same_sense {
            from + share - over
        } else {
            from - share + over
        };
        verts.push(positions.len() as u32);
        positions.push(bs.eval(t0 + whole * at));
    }
    verts.push(vertex);
    // Beside the joint a chord can be longer by the thousandth above.
    let gap = bs.eval(t0).delta_from(bs.eval(t1)).norm();
    let off = bs.eval(t0 + whole * from).delta_from(p).norm();
    Ok((verts, (off + gap + 1.01 * chord).next_up()))
}

// Triangulate the straight outline first. Projecting dozens of collinear
// samples into a rotated plane can turn roundoff into spurious ears.
// Split the boundary triangle instead, preserving every adjoining grid ID.
fn split_planar_edges(
    mut pending: Vec<[u32; 3]>,
    mut splits: BTreeMap<(u32, u32), &[u32]>,
    source_fingerprint: u64,
    cx: &Cx<'_>,
) -> Result<Vec<[u32; 3]>, StepBrepRefusal> {
    if splits.is_empty() {
        return Ok(pending);
    }
    let mut out = Vec::with_capacity(pending.len());
    pending.reverse();
    'triangle: while let Some([a, b, c]) = pending.pop() {
        check_cx(cx, "split_planar_edges")?;
        for [u, v, tip] in [[a, b, c], [b, c, a], [c, a, b]] {
            if let Some(line) = splits.remove(&(u.min(v), u.max(v))) {
                for span in line.windows(2).rev() {
                    let [x, y] = [span[0], span[1]];
                    pending.push(if line[0] == u {
                        [x, y, tip]
                    } else {
                        [y, x, tip]
                    });
                }
                continue 'triangle;
            }
        }
        out.push([a, b, c]);
    }
    if !splits.is_empty() {
        return Err(StepBrepRefusal::Geometry {
            source_fingerprint,
            stage: "split_planar_edges",
            what: "a shared straight trim is missing from the planar mesh".into(),
        });
    }
    Ok(out)
}

#[allow(clippy::too_many_lines)]
fn tessellate_face(
    solid: &StepBrepSolid,
    face: &StepBrepFace,
    sheet: Option<&SplineSheet>,
    edge_samples: &[Vec<u32>],
    positions: &mut Vec<Point3>,
    limits: StepBrepLimits,
    source_fingerprint: u64,
    cx: &Cx<'_>,
) -> Result<(Vec<[u32; 3]>, f64), StepBrepRefusal> {
    check_cx(cx, "tessellate_face")?;
    match &face.surface {
        StepBrepSurface::Plane {
            origin,
            normal,
            x_dir,
            y_dir,
        } => {
            let (e1, e2) = if face.same_sense {
                (*x_dir, *y_dir)
            } else {
                // Flip 2D frame so `e1 x e2 == -normal` (outward normal).
                (*y_dir, *x_dir)
            };
            let mut offset = 0.0_f64;
            let mut splits = BTreeMap::new();
            let mut loops_verts: Vec<Vec<u32>> = Vec::with_capacity(face.loops.len());
            for lp in &face.loops {
                let mut ring = assemble_loop_vertices(lp, edge_samples, true);
                let mut interior = BTreeSet::new();
                for oe in &lp.edges {
                    let line = &edge_samples[oe.edge_index];
                    if line.len() > 2
                        && matches!(solid.edges[oe.edge_index].curve, StepBrepCurve::Line { .. })
                    {
                        let (a, b) = (line[0], line[line.len() - 1]);
                        splits.insert((a.min(b), a.max(b)), line.as_slice());
                        interior.extend(line[1..line.len() - 1].iter().copied());
                    }
                }
                if ring.len() >= 3 {
                    // Signed distance to the plane is affine over each triangle.
                    for (i, &vi) in ring.iter().enumerate() {
                        if i.is_multiple_of(POLL_STRIDE) {
                            check_cx(cx, "plane_offset")?;
                        }
                        let d = positions[vi as usize].delta_from(*origin).dot(*normal);
                        offset = offset.max(d.abs());
                    }
                    ring.retain(|vi| !interior.contains(vi));
                    loops_verts.push(ring);
                }
            }
            let project = |vi: u32| -> [f64; 2] {
                let d = positions[vi as usize].delta_from(*origin);
                [d.dot(e1), d.dot(e2)]
            };
            let tris = triangulate_2d_loops(
                positions,
                &loops_verts,
                &project,
                source_fingerprint,
                cx,
            )?;
            let tris = split_planar_edges(tris, splits, source_fingerprint, cx)?;
            Ok((tris, offset))
        }
        StepBrepSurface::Cylinder {
            origin,
            axis,
            x_dir,
            y_dir,
            radius,
        } => tessellate_cylinder_face(
            solid,
            face,
            *origin,
            *axis,
            *x_dir,
            *y_dir,
            *radius,
            edge_samples,
            positions,
            limits,
            source_fingerprint,
            cx,
        ),
        StepBrepSurface::Cone {
            origin,
            axis,
            x_dir,
            y_dir,
            radius,
            semi_angle_rad,
        } => tessellate_cone_face(
            solid,
            face,
            *origin,
            *axis,
            *x_dir,
            *y_dir,
            *radius,
            *semi_angle_rad,
            edge_samples,
            positions,
            limits,
            source_fingerprint,
            cx,
        ),
        StepBrepSurface::BSpline(_) if sheet.is_some() => round_face::mesh_round_face(
            face,
            sheet,
            edge_samples,
            positions,
            limits,
            source_fingerprint,
            cx,
        ),
        StepBrepSurface::BSpline(bs) => tessellate_bspline_face(
            face,
            bs,
            edge_samples,
            positions,
            limits,
            source_fingerprint,
            cx,
        ),
        StepBrepSurface::Sphere { .. } | StepBrepSurface::Torus { .. } => {
            round_face::mesh_round_face(
                face,
                None,
                edge_samples,
                positions,
                limits,
                source_fingerprint,
                cx,
            )
        }
    }
}

/// Assemble the ordered ring of shared vertex indices around a STEP `StepBrepLoop`.
fn assemble_loop_vertices(
    lp: &StepBrepLoop,
    edge_samples: &[Vec<u32>],
    respect_bound_orientation: bool,
) -> Vec<u32> {
    let mut ring: Vec<u32> = Vec::new();
    let emit_edge = |ring: &mut Vec<u32>, oe: StepBrepOrientedEdge, flip: bool| {
        let samples = &edge_samples[oe.edge_index];
        if samples.len() < 2 {
            return;
        }
        let go_forward = oe.forward ^ flip;
        if go_forward {
            for &vid in &samples[..samples.len() - 1] {
                if ring.last().copied() != Some(vid) {
                    ring.push(vid);
                }
            }
        } else {
            for &vid in samples[1..].iter().rev() {
                if ring.last().copied() != Some(vid) {
                    ring.push(vid);
                }
            }
        }
    };

    if respect_bound_orientation && !lp.orientation {
        for &oe in lp.edges.iter().rev() {
            emit_edge(&mut ring, oe, true);
        }
    } else {
        for &oe in &lp.edges {
            emit_edge(&mut ring, oe, false);
        }
    }
    while ring.len() > 1 && ring.first() == ring.last() {
        ring.pop();
    }
    ring
}

// A diagonal can sweep farther than one ring segment when the two trims
// start at different angles. At each triangle height the ideal radius is
// affine. Projecting the triangle onto the arc bisector bounds the radial
// shortfall by r_max * (1 - cos(span/2)) plus the vertex residual.
// Three directions with pairwise chords below sqrt(3) fit in the minor
// arc of the farthest pair. Wider or degenerate wraps need another mesh.
fn ring_chord_bound(
    tris: &[[u32; 3]],
    positions: &[Point3],
    origin: Point3,
    axis: Vec3,
    radius: f64,
    slope: f64,
    cx: &Cx<'_>,
) -> Result<f64, StepBrepRefusal> {
    let mut worst = 0.0_f64;
    for (i, tri) in tris.iter().enumerate() {
        if i.is_multiple_of(POLL_STRIDE) {
            check_cx(cx, "ring_chord_bound")?;
        }
        let mut directions = [None::<Vec3>; 3];
        let (mut r_max, mut offset, mut chord_sq) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (j, &id) in tri.iter().enumerate() {
            let d = positions[id as usize].delta_from(origin);
            let z = d.dot(axis);
            let radial = vec_sub(d, axis.scale(z));
            let r = radial.norm();
            let ideal = radius + slope * z;
            if !r.is_finite() || !ideal.is_finite() {
                return Ok(f64::INFINITY);
            }
            if r <= f64::EPSILON * z.abs().max(radius.abs()) {
                // At a cone tip the azimuth is undefined. Charge the
                // full offset from the axis instead of normalizing noise.
                offset = offset.max(r + ideal.abs());
                continue;
            }
            offset = offset.max((r - ideal).abs());
            r_max = r_max.max(r);
            let dir = radial.scale(r.recip());
            for &other in directions[..j].iter().flatten() {
                let diff = vec_sub(dir, other);
                chord_sq = chord_sq.max(diff.dot(diff));
            }
            directions[j] = Some(dir);
        }
        if chord_sq >= 3.0 {
            return Ok(f64::INFINITY);
        }
        let sin_sq = 0.25 * chord_sq;
        let sag = r_max * sin_sq / (1.0 + det::sqrt(1.0 - sin_sq));
        worst = worst.max((offset + sag).next_up());
    }
    Ok(worst)
}

/// Tessellate a `CYLINDRICAL_SURFACE` face.
///
/// Fast-paths exact closed cylindrical rings (e.g. drilled holes, shafts, pipes with
/// two full circular loops or one seam-split loop containing two circles) so 100% of
/// boundary vertices match the adjacent cap faces bitwise with zero seam cracks.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn tessellate_cylinder_face(
    solid: &StepBrepSolid,
    face: &StepBrepFace,
    origin: Point3,
    axis: Vec3,
    x_dir: Vec3,
    y_dir: Vec3,
    radius: f64,
    edge_samples: &[Vec<u32>],
    positions: &mut Vec<Point3>,
    limits: StepBrepLimits,
    source_fingerprint: u64,
    cx: &Cx<'_>,
) -> Result<(Vec<[u32; 3]>, f64), StepBrepRefusal> {
    // Check if the face is bounded by exactly two full coaxial circular edges
    // (either on one seam-split loop like OpenCASCADE's holed_block.step #402, or on
    // two separate circular loops).
    let mut full_circles: Vec<(f64, Vec<u32>)> = Vec::new();
    let mut non_seam_other = false;
    let mut seen_edges: BTreeSet<usize> = BTreeSet::new();
    for lp in &face.loops {
        for oe in &lp.edges {
            if !seen_edges.insert(oe.edge_index) {
                continue;
            }
            let edge = &solid.edges[oe.edge_index];
            match &edge.curve {
                StepBrepCurve::Circle { center, axis: ca, .. }
                    if edge.start_vertex == edge.end_vertex
                        && ca.dot(axis).abs() > 0.999_999 =>
                {
                    let z = center.delta_from(origin).dot(axis);
                    let samples = &edge_samples[oe.edge_index];
                    // Strip duplicated closing vertex.
                    let ring = if samples.len() > 2 && samples.first() == samples.last() {
                        samples[..samples.len() - 1].to_vec()
                    } else {
                        samples.clone()
                    };
                    full_circles.push((z, ring));
                }
                StepBrepCurve::Line { dir, .. } if dir.dot(axis).abs() > 0.999_999 => {
                    // Axial seam edge connecting the two circles.
                }
                _ => {
                    non_seam_other = true;
                }
            }
        }
    }

    if !non_seam_other && full_circles.len() == 2 {
        // Order rings by axial coordinate z_lo < z_hi.
        if full_circles[0].0 > full_circles[1].0 {
            full_circles.swap(0, 1);
        }
        let (_z_lo, ring_lo_raw) = &full_circles[0];
        let (_z_hi, ring_hi_raw) = &full_circles[1];
        let ring_lo = sort_ring_by_theta(ring_lo_raw, positions, origin, x_dir, y_dir);
        let ring_hi = sort_ring_by_theta(ring_hi_raw, positions, origin, x_dir, y_dir);
        let tris = stitch_two_rings_cylinder(
            &ring_lo,
            &ring_hi,
            positions,
            origin,
            x_dir,
            y_dir,
            face.same_sense,
        );
        let dev = ring_chord_bound(&tris, positions, origin, axis, radius, 0.0, cx)?;
        if dev <= limits.chord_tol_m {
            return Ok((tris, dev));
        }
    }

    // Any other outline (a fillet, a slot, a hole in the side), or rings too coarse to join directly.
    round_face::mesh_round_face(
        face,
        None,
        edge_samples,
        positions,
        limits,
        source_fingerprint,
        cx,
    )
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)] // Coherent cone-face ring/apex stitcher.
fn tessellate_cone_face(
    solid: &StepBrepSolid,
    face: &StepBrepFace,
    origin: Point3,
    axis: Vec3,
    x_dir: Vec3,
    y_dir: Vec3,
    radius: f64,
    semi_angle_rad: f64,
    edge_samples: &[Vec<u32>],
    positions: &mut Vec<Point3>,
    limits: StepBrepLimits,
    source_fingerprint: u64,
    cx: &Cx<'_>,
) -> Result<(Vec<[u32; 3]>, f64), StepBrepRefusal> {
    let mut full_circles: Vec<(f64, Vec<u32>)> = Vec::new();
    let mut apex_vertex: Option<(f64, u32)> = None;
    let mut non_seam_other = false;
    let mut seen_edges: BTreeSet<usize> = BTreeSet::new();

    for lp in &face.loops {
        for oe in &lp.edges {
            if !seen_edges.insert(oe.edge_index) {
                continue;
            }
            let edge = &solid.edges[oe.edge_index];
            match &edge.curve {
                StepBrepCurve::Circle {
                    center,
                    axis: ca,
                    ..
                } if edge.start_vertex == edge.end_vertex && ca.dot(axis).abs() > 0.999_999 => {
                    let z = center.delta_from(origin).dot(axis);
                    let samples = &edge_samples[oe.edge_index];
                    let ring = if samples.len() > 2 && samples.first() == samples.last() {
                        samples[..samples.len() - 1].to_vec()
                    } else {
                        samples.clone()
                    };
                    full_circles.push((z, ring));
                }
                StepBrepCurve::Line { .. } => {
                    // Check if one endpoint lies on the cone axis (apex).
                    for vi in [edge.start_vertex, edge.end_vertex] {
                        let p = solid.vertices[vi].position;
                        let d = p.delta_from(origin);
                        let z = d.dot(axis);
                        let radial_sq = d.dot(d) - z * z;
                        if radial_sq <= 1e-16 {
                            apex_vertex = Some((z, vi as u32));
                        }
                    }
                }
                _ => {
                    non_seam_other = true;
                }
            }
        }
    }

    if !non_seam_other && full_circles.len() == 2 {
        if full_circles[0].0 > full_circles[1].0 {
            full_circles.swap(0, 1);
        }
        let (_, ring_lo_raw) = &full_circles[0];
        let (_, ring_hi_raw) = &full_circles[1];
        let ring_lo = sort_ring_by_theta(ring_lo_raw, positions, origin, x_dir, y_dir);
        let ring_hi = sort_ring_by_theta(ring_hi_raw, positions, origin, x_dir, y_dir);
        let tris = stitch_two_rings_cylinder(
            &ring_lo,
            &ring_hi,
            positions,
            origin,
            x_dir,
            y_dir,
            face.same_sense,
        );
        let dev = ring_chord_bound(
            &tris, positions, origin, axis, radius, det::tan(semi_angle_rad), cx,
        )?;
        if dev <= limits.chord_tol_m {
            return Ok((tris, dev));
        }
    }

    if !non_seam_other && full_circles.len() == 1 && let Some((z_apex, apex_vid)) = apex_vertex {
        let (z_base, ring_raw) = &full_circles[0];
        let ring = sort_ring_by_theta(ring_raw, positions, origin, x_dir, y_dir);
        let n = ring.len();
        let mut tris = Vec::with_capacity(n);
        let apex_above = z_apex > *z_base;
        for k in 0..n {
            let a = ring[k];
            let b = ring[(k + 1) % n];
            let flip = face.same_sense ^ apex_above;
            if flip {
                tris.push([a, apex_vid, b]);
            } else {
                tris.push([a, b, apex_vid]);
            }
        }
        let dev = ring_chord_bound(
            &tris, positions, origin, axis, radius, det::tan(semi_angle_rad), cx,
        )?;
        if dev <= limits.chord_tol_m {
            return Ok((tris, dev));
        }
    }

    round_face::mesh_round_face(
        face,
        None,
        edge_samples,
        positions,
        limits,
        source_fingerprint,
        cx,
    )
}

/// Tessellate a tensor-product `B_SPLINE_SURFACE_WITH_KNOTS` face.
///
/// Fast-paths standard 4-edge rectangular isoline patches (matching both industrial CAD
/// NURBS patches and FrankenSim's own exported 6-patch NURBS solids) so interior `(u, v)`
/// quads stitch directly onto the exact shared boundary edge vertices with zero cracks.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn tessellate_bspline_face(
    face: &StepBrepFace,
    bs: &StepBSplineSurface,
    edge_samples: &[Vec<u32>],
    positions: &mut Vec<Point3>,
    limits: StepBrepLimits,
    source_fingerprint: u64,
    cx: &Cx<'_>,
) -> Result<(Vec<[u32; 3]>, f64), StepBrepRefusal> {
    let ((u0, u1), (v0, v1)) = bs.domain();
    let corners = [
        bs.eval(u0, v0),
        bs.eval(u1, v0),
        bs.eval(u1, v1),
        bs.eval(u0, v1),
    ];
    let diag = corners[0]
        .delta_from(corners[2])
        .norm()
        .max(corners[1].delta_from(corners[3]).norm())
        .max(1e-6);
    let corner_tol = (diag * 1e-4).max(1e-8);

    // Detect clean 4-edge rectangular patch matching the 4 surface corners.
    if face.loops.len() == 1 && face.loops[0].edges.len() == 4 {
        // Gather each oriented edge's full sample chain `[first ..= last]`.
        let mut chains: Vec<Vec<u32>> = Vec::with_capacity(4);
        let lp = &face.loops[0];
        let iter_edges: Vec<(StepBrepOrientedEdge, bool)> = if lp.orientation {
            lp.edges.iter().map(|&oe| (oe, false)).collect()
        } else {
            lp.edges.iter().rev().map(|&oe| (oe, true)).collect()
        };
        for (oe, flip) in iter_edges {
            let samples = &edge_samples[oe.edge_index];
            let chain: Vec<u32> = if oe.forward ^ flip {
                samples.clone()
            } else {
                samples.iter().rev().copied().collect()
            };
            chains.push(chain);
        }

        // Map each chain to one of the 4 isolines:
        // 0: bottom (u: u0->u1, v=v0), 1: right (u=u1, v: v0->v1),
        // 2: top    (u: u0->u1, v=v1), 3: left  (u=u0, v: v0->v1).
        let mut bottom: Option<Vec<u32>> = None;
        let mut right: Option<Vec<u32>> = None;
        let mut top: Option<Vec<u32>> = None;
        let mut left: Option<Vec<u32>> = None;

        for ch in &chains {
            if ch.len() < 2 {
                continue;
            }
            let ps = positions[ch[0] as usize];
            let pe = positions[*ch.last().expect("non-empty") as usize];
            if ps.delta_from(corners[0]).norm() <= corner_tol
                && pe.delta_from(corners[1]).norm() <= corner_tol
            {
                bottom = Some(ch.clone());
            } else if ps.delta_from(corners[1]).norm() <= corner_tol
                && pe.delta_from(corners[0]).norm() <= corner_tol
            {
                bottom = Some(ch.iter().rev().copied().collect());
            } else if ps.delta_from(corners[1]).norm() <= corner_tol
                && pe.delta_from(corners[2]).norm() <= corner_tol
            {
                right = Some(ch.clone());
            } else if ps.delta_from(corners[2]).norm() <= corner_tol
                && pe.delta_from(corners[1]).norm() <= corner_tol
            {
                right = Some(ch.iter().rev().copied().collect());
            } else if ps.delta_from(corners[3]).norm() <= corner_tol
                && pe.delta_from(corners[2]).norm() <= corner_tol
            {
                top = Some(ch.clone());
            } else if ps.delta_from(corners[2]).norm() <= corner_tol
                && pe.delta_from(corners[3]).norm() <= corner_tol
            {
                top = Some(ch.iter().rev().copied().collect());
            } else if ps.delta_from(corners[0]).norm() <= corner_tol
                && pe.delta_from(corners[3]).norm() <= corner_tol
            {
                left = Some(ch.clone());
            } else if ps.delta_from(corners[3]).norm() <= corner_tol
                && pe.delta_from(corners[0]).norm() <= corner_tol
            {
                left = Some(ch.iter().rev().copied().collect());
            }
        }

        if let (Some(bot), Some(rgt), Some(tp), Some(lft)) = (bottom, right, top, left)
            && bot.len() == tp.len()
            && lft.len() == rgt.len()
            && bot.len() == lft.len()
            && bot.len() <= limits.max_surface_grid + 1
            && bot.len() >= 2
        {
            let nu = bot.len();
            let nv = lft.len();
            let mut grid: Vec<Vec<u32>> = vec![vec![0u32; nv]; nu];
            for iu in 0..nu {
                grid[iu][0] = bot[iu];
                grid[iu][nv - 1] = tp[iu];
            }
            grid[0].copy_from_slice(&lft);
            grid[nu - 1].copy_from_slice(&rgt);
            let mut offset = 0.0_f64;
            for (iu, row) in grid.iter_mut().enumerate() {
                check_cx(cx, "spline_grid")?;
                let u = u0 + (u1 - u0) * (iu as f64 / (nu - 1) as f64);
                for (iv, slot) in row.iter_mut().enumerate() {
                    let v = v0 + (v1 - v0) * (iv as f64 / (nv - 1) as f64);
                    let ideal = bs.eval(u, v);
                    if !point_is_finite(ideal) {
                        return Err(StepBrepRefusal::Geometry {
                            source_fingerprint,
                            stage: "spline_grid",
                            what: format!("face #{} has a non-finite grid point", face.step_id),
                        });
                    }
                    if iu == 0 || iv == 0 || iu + 1 == nu || iv + 1 == nv {
                        offset = offset.max(ideal.delta_from(positions[*slot as usize]).norm());
                    } else {
                        *slot = positions.len() as u32;
                        positions.push(ideal);
                    }
                }
            }
            let mut tris = Vec::with_capacity((nu - 1) * (nv - 1) * 2);
            for iu in 0..(nu - 1) {
                for iv in 0..(nv - 1) {
                    let a = grid[iu][iv];
                    let b = grid[iu + 1][iv];
                    let c = grid[iu + 1][iv + 1];
                    let d = grid[iu][iv + 1];
                    if face.same_sense {
                        tris.push([a, b, c]);
                        tris.push([a, c, d]);
                    } else {
                        tris.push([a, c, b]);
                        tris.push([a, d, c]);
                    }
                }
            }
            return Ok((tris, offset));
        }
    }

    Err(StepBrepRefusal::Geometry {
        source_fingerprint,
        stage: "spline_grid",
        what: format!("face #{} trims do not match the four spline isolines", face.step_id),
    })
}

fn sort_ring_by_theta(
    ring: &[u32],
    positions: &[Point3],
    origin: Point3,
    x_dir: Vec3,
    y_dir: Vec3,
) -> Vec<u32> {
    let mut keyed: Vec<(f64, u32)> = ring
        .iter()
        .map(|&vid| {
            let mut th = angle_in_frame(positions[vid as usize], origin, x_dir, y_dir);
            if th < 0.0 {
                th += TAU;
            }
            (th, vid)
        })
        .collect();
    keyed.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut out = Vec::with_capacity(keyed.len());
    for (_, vid) in keyed {
        if out.last().copied() != Some(vid) {
            out.push(vid);
        }
    }
    out
}

fn stitch_two_rings_cylinder(
    ring_lo: &[u32],
    ring_hi: &[u32],
    positions: &[Point3],
    origin: Point3,
    x_dir: Vec3,
    y_dir: Vec3,
    same_sense: bool,
) -> Vec<[u32; 3]> {
    let n_lo = ring_lo.len();
    let n_hi = ring_hi.len();
    if n_lo < 3 || n_hi < 3 {
        return Vec::new();
    }
    let theta_lo: Vec<f64> = ring_lo
        .iter()
        .map(|&v| {
            let mut th = angle_in_frame(positions[v as usize], origin, x_dir, y_dir);
            if th < 0.0 {
                th += TAU;
            }
            th
        })
        .collect();
    let theta_hi: Vec<f64> = ring_hi
        .iter()
        .map(|&v| {
            let mut th = angle_in_frame(positions[v as usize], origin, x_dir, y_dir);
            if th < 0.0 {
                th += TAU;
            }
            th
        })
        .collect();

    // Find starting offset in `ring_hi` closest in angle to `theta_lo[0]`.
    let mut start_hi = 0usize;
    let mut best_diff = f64::INFINITY;
    for (j, &th) in theta_hi.iter().enumerate() {
        let mut d = (th - theta_lo[0]).abs();
        if d > PI {
            d = TAU - d;
        }
        if d < best_diff {
            best_diff = d;
            start_hi = j;
        }
    }

    let mut tris = Vec::with_capacity(n_lo + n_hi);
    if n_lo == n_hi {
        for k in 0..n_lo {
            let a = ring_lo[k];
            let b = ring_lo[(k + 1) % n_lo];
            let c = ring_hi[(start_hi + k + 1) % n_hi];
            let d = ring_hi[(start_hi + k) % n_hi];
            // Natural cylinder normal points radially outward: `(a -> b)` is +theta,
            // `(a -> d)` is +axis, so `(b - a) x (d - a)` points radially OUTWARD (`+r`).
            if same_sense {
                tris.push([a, b, c]);
                tris.push([a, c, d]);
            } else {
                tris.push([a, c, b]);
                tris.push([a, d, c]);
            }
        }
    } else {
        // Advancing-front stitching for unequal sample counts around the two rings.
        let mut i = 0usize;
        let mut j = 0usize;
        while i < n_lo || j < n_hi {
            let a = ring_lo[i % n_lo];
            let d = ring_hi[(start_hi + j) % n_hi];
            let advance_lo = if i >= n_lo {
                false
            } else if j >= n_hi {
                true
            } else {
                let frac_lo = (i + 1) as f64 / n_lo as f64;
                let frac_hi = (j + 1) as f64 / n_hi as f64;
                frac_lo <= frac_hi
            };
            if advance_lo {
                let b = ring_lo[(i + 1) % n_lo];
                if same_sense {
                    tris.push([a, b, d]);
                } else {
                    tris.push([a, d, b]);
                }
                i += 1;
            } else {
                let c = ring_hi[(start_hi + j + 1) % n_hi];
                if same_sense {
                    tris.push([a, c, d]);
                } else {
                    tris.push([a, d, c]);
                }
                j += 1;
            }
        }
    }
    tris
}

// ---------------------------------------------------------------------------
// Section 5: Pure-Rust STEP AP203/AP214/AP242 ADVANCED_BREP Writer
// ---------------------------------------------------------------------------

/// Configuration for emitting a standards-compliant STEP `ADVANCED_BREP` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepBrepExportConfig {
    /// Target Application Protocol (`Ap214`, `Ap203`, or `Ap242`).
    pub profile: StepBrepProfile,
    /// Output length unit written in `SI_UNIT` (`Millimetre` or `Metre` recommended).
    pub output_unit: StepLengthUnit,
    /// Product / file name recorded in `FILE_NAME` and `PRODUCT`.
    pub product_name: String,
    /// Author recorded in `FILE_NAME`.
    pub author: String,
    /// Organization recorded in `FILE_NAME`.
    pub organization: String,
    /// Deterministic ISO-8601 timestamp string recorded in `FILE_NAME`.
    pub timestamp: String,
    /// Underlying Part-21 syntax validation limits.
    pub syntax_limits: StepLimits,
}

impl Default for StepBrepExportConfig {
    fn default() -> Self {
        Self {
            profile: StepBrepProfile::Ap214,
            output_unit: StepLengthUnit::Millimetre,
            product_name: "frankensim-part".to_string(),
            author: "FrankenSim".to_string(),
            organization: "FrankenSim".to_string(),
            timestamp: "2026-12-18T00:00:00".to_string(),
            syntax_limits: StepLimits::default(),
        }
    }
}

/// Receipt bound to an exported pure-Rust STEP `ADVANCED_BREP` artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepBrepExportReceipt {
    /// Export schema semantics version.
    pub export_version: &'static str,
    /// Emitted STEP AP profile.
    pub profile: StepBrepProfile,
    /// Output length unit written in the STEP representation context.
    pub output_unit: StepLengthUnit,
    /// Number of exported faces.
    pub face_count: usize,
    /// Number of exported unique edges.
    pub edge_count: usize,
    /// Number of exported unique vertices.
    pub vertex_count: usize,
    /// Exact byte length of canonical STEP output.
    pub byte_len: usize,
    /// Deterministic BLAKE3 digest of emitted STEP bytes.
    pub step_blake3: [u8; 32],
    /// Self-verified Part-21 structure receipt from re-parsing the emitted bytes.
    pub structure_receipt: StepStructureReceipt,
}

/// Self-verified pure-Rust STEP `ADVANCED_BREP` output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportedStepBrep {
    /// Standards-compliant ISO 10303-21 clear-text STEP bytes.
    pub bytes: Vec<u8>,
    /// Export receipt and self-verified structure receipt.
    pub receipt: StepBrepExportReceipt,
}

/// Emit a standards-compliant ISO 10303-21 AP203/AP214/AP242 `ADVANCED_BREP` STEP file
/// from a [`StepBrepSolid`] (analytic surfaces and/or rational NURBS B-spline patches),
/// self-verifying the emitted bytes through [`parse_step_with_limits`] before publication.
///
/// # Errors
/// Returns [`StepBrepRefusal`] on non-deterministic execution mode, empty/invalid solid,
/// syntax/limit failure, or cancellation.
#[allow(clippy::too_many_lines)]
pub fn export_step_brep(
    solid: &StepBrepSolid,
    config: &StepBrepExportConfig,
    cx: &Cx<'_>,
) -> Result<ExportedStepBrep, StepBrepRefusal> {
    check_cx(cx, "export_step_brep")?;
    if cx.mode() != ExecMode::Deterministic {
        return Err(StepBrepRefusal::Geometry {
            source_fingerprint: 0,
            stage: "export_step_brep",
            what: format!(
                "STEP B-rep export requires deterministic mode; got {}",
                cx.mode().name()
            ),
        });
    }
    if solid.faces.is_empty() || solid.vertices.is_empty() || solid.edges.is_empty() {
        return Err(StepBrepRefusal::Geometry {
            source_fingerprint: 0,
            stage: "export_step_brep",
            what: "StepBrepSolid must contain at least one vertex, edge, and face".to_string(),
        });
    }

    let inv_scale = 1.0 / config.output_unit.to_metres();
    let mut b = StepBuilder::new(inv_scale);

    // 1. Standard AP203/AP214/AP242 product definition & 3D SI representation context.
    let app_ctx = b.push_simple(
        "APPLICATION_CONTEXT",
        vec![StepValue::String(
            "core data for automotive mechanical design processes".to_string(),
        )],
    );
    let _apd = b.push_simple(
        "APPLICATION_PROTOCOL_DEFINITION",
        vec![
            StepValue::String("international standard".to_string()),
            StepValue::String(config.profile.protocol_name().to_string()),
            StepValue::Number(config.profile.protocol_year().to_string()),
            StepValue::Reference(app_ctx),
        ],
    );
    let prod_ctx = b.push_simple(
        "PRODUCT_CONTEXT",
        vec![
            StepValue::String(String::new()),
            StepValue::Reference(app_ctx),
            StepValue::String("mechanical".to_string()),
        ],
    );
    let product = b.push_simple(
        "PRODUCT",
        vec![
            StepValue::String(config.product_name.clone()),
            StepValue::String(config.product_name.clone()),
            StepValue::String(String::new()),
            StepValue::Aggregate(vec![StepValue::Reference(prod_ctx)]),
        ],
    );
    let formation = b.push_simple(
        "PRODUCT_DEFINITION_FORMATION",
        vec![
            StepValue::String(String::new()),
            StepValue::String(String::new()),
            StepValue::Reference(product),
        ],
    );
    let pd_ctx = b.push_simple(
        "PRODUCT_DEFINITION_CONTEXT",
        vec![
            StepValue::String("part definition".to_string()),
            StepValue::Reference(app_ctx),
            StepValue::String("design".to_string()),
        ],
    );
    let prod_def = b.push_simple(
        "PRODUCT_DEFINITION",
        vec![
            StepValue::String("design".to_string()),
            StepValue::String(String::new()),
            StepValue::Reference(formation),
            StepValue::Reference(pd_ctx),
        ],
    );
    let pds = b.push_simple(
        "PRODUCT_DEFINITION_SHAPE",
        vec![
            StepValue::String(String::new()),
            StepValue::String(String::new()),
            StepValue::Reference(prod_def),
        ],
    );
    let _cat = b.push_simple(
        "PRODUCT_RELATED_PRODUCT_CATEGORY",
        vec![
            StepValue::String("part".to_string()),
            StepValue::Omitted,
            StepValue::Aggregate(vec![StepValue::Reference(product)]),
        ],
    );

    let len_unit = emit_length_unit(&mut b, config.output_unit);
    let ang_unit = b.push_complex(vec![
        StepEntity {
            name: "NAMED_UNIT".to_string(),
            parameters: vec![StepValue::Derived],
        },
        StepEntity {
            name: "PLANE_ANGLE_UNIT".to_string(),
            parameters: Vec::new(),
        },
        StepEntity {
            name: "SI_UNIT".to_string(),
            parameters: vec![StepValue::Omitted, StepValue::Enumeration("RADIAN".to_string())],
        },
    ]);
    let solid_ang_unit = b.push_complex(vec![
        StepEntity {
            name: "NAMED_UNIT".to_string(),
            parameters: vec![StepValue::Derived],
        },
        StepEntity {
            name: "SI_UNIT".to_string(),
            parameters: vec![
                StepValue::Omitted,
                StepValue::Enumeration("STERADIAN".to_string()),
            ],
        },
        StepEntity {
            name: "SOLID_ANGLE_UNIT".to_string(),
            parameters: Vec::new(),
        },
    ]);
    let uncertainty = b.push_simple(
        "UNCERTAINTY_MEASURE_WITH_UNIT",
        vec![
            StepValue::Typed {
                name: "LENGTH_MEASURE".to_string(),
                parameters: vec![StepValue::Number("1.E-07".to_string())],
            },
            StepValue::Reference(len_unit),
            StepValue::String("distance_accuracy_value".to_string()),
            StepValue::String("confusion accuracy".to_string()),
        ],
    );
    let rep_ctx = b.push_complex(vec![
        StepEntity {
            name: "GEOMETRIC_REPRESENTATION_CONTEXT".to_string(),
            parameters: vec![StepValue::Number("3".to_string())],
        },
        StepEntity {
            name: "GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT".to_string(),
            parameters: vec![StepValue::Aggregate(vec![StepValue::Reference(uncertainty)])],
        },
        StepEntity {
            name: "GLOBAL_UNIT_ASSIGNED_CONTEXT".to_string(),
            parameters: vec![StepValue::Aggregate(vec![
                StepValue::Reference(len_unit),
                StepValue::Reference(ang_unit),
                StepValue::Reference(solid_ang_unit),
            ])],
        },
        StepEntity {
            name: "REPRESENTATION_CONTEXT".to_string(),
            parameters: vec![
                StepValue::String("Context #1".to_string()),
                StepValue::String("3D Context with UNIT and UNCERTAINTY".to_string()),
            ],
        },
    ]);

    let world_axis = b.emit_axis2_placement_3d(
        Point3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(1.0, 0.0, 0.0),
    );

    // 2. Emit unique VERTEX_POINT instances.
    let mut vertex_step_ids = Vec::with_capacity(solid.vertices.len());
    for (vi, v) in solid.vertices.iter().enumerate() {
        if vi.is_multiple_of(POLL_STRIDE) {
            check_cx(cx, "export_vertices")?;
        }
        let cp_id = b.emit_cartesian_point(v.position);
        let vp_id = b.push_simple(
            "VERTEX_POINT",
            vec![StepValue::String(String::new()), StepValue::Reference(cp_id)],
        );
        vertex_step_ids.push(vp_id);
    }

    // 3. Emit unique EDGE_CURVE instances.
    let mut edge_step_ids = Vec::with_capacity(solid.edges.len());
    for (ei, e) in solid.edges.iter().enumerate() {
        if ei.is_multiple_of(POLL_STRIDE) {
            check_cx(cx, "export_edges")?;
        }
        if e.start_vertex >= vertex_step_ids.len() || e.end_vertex >= vertex_step_ids.len() {
            return Err(StepBrepRefusal::Geometry {
                source_fingerprint: 0,
                stage: "export_edges",
                what: format!("edge {ei} references out-of-range vertex"),
            });
        }
        let geom_id = b.emit_curve(&e.curve)?;
        let ec_id = b.push_simple(
            "EDGE_CURVE",
            vec![
                StepValue::String(String::new()),
                StepValue::Reference(vertex_step_ids[e.start_vertex]),
                StepValue::Reference(vertex_step_ids[e.end_vertex]),
                StepValue::Reference(geom_id),
                step_bool(e.same_sense),
            ],
        );
        edge_step_ids.push(ec_id);
    }

    // 4. Emit ADVANCED_FACE instances and their bounds.
    let mut face_step_ids = Vec::with_capacity(solid.faces.len());
    for (fi, f) in solid.faces.iter().enumerate() {
        if fi.is_multiple_of(POLL_STRIDE) {
            check_cx(cx, "export_faces")?;
        }
        let surf_id = b.emit_surface(&f.surface)?;
        let mut bound_refs = Vec::with_capacity(f.loops.len());
        for lp in &f.loops {
            let mut oe_refs = Vec::with_capacity(lp.edges.len());
            for oe in &lp.edges {
                if oe.edge_index >= edge_step_ids.len() {
                    return Err(StepBrepRefusal::Geometry {
                        source_fingerprint: 0,
                        stage: "export_faces",
                        what: format!("face {fi} references out-of-range edge {}", oe.edge_index),
                    });
                }
                let oe_id = b.push_simple(
                    "ORIENTED_EDGE",
                    vec![
                        StepValue::String(String::new()),
                        StepValue::Derived,
                        StepValue::Derived,
                        StepValue::Reference(edge_step_ids[oe.edge_index]),
                        step_bool(oe.forward),
                    ],
                );
                oe_refs.push(StepValue::Reference(oe_id));
            }
            let el_id = b.push_simple(
                "EDGE_LOOP",
                vec![
                    StepValue::String(String::new()),
                    StepValue::Aggregate(oe_refs),
                ],
            );
            let bound_name = if lp.is_explicit_outer {
                "FACE_OUTER_BOUND"
            } else {
                "FACE_BOUND"
            };
            let fb_id = b.push_simple(
                bound_name,
                vec![
                    StepValue::String(String::new()),
                    StepValue::Reference(el_id),
                    step_bool(lp.orientation),
                ],
            );
            bound_refs.push(StepValue::Reference(fb_id));
        }
        let af_id = b.push_simple(
            "ADVANCED_FACE",
            vec![
                StepValue::String(String::new()),
                StepValue::Aggregate(bound_refs),
                StepValue::Reference(surf_id),
                step_bool(f.same_sense),
            ],
        );
        face_step_ids.push(StepValue::Reference(af_id));
    }

    let mut voids = Vec::new();
    for &first in solid.voids.iter().rev() {
        let faces = face_step_ids.split_off(first.min(face_step_ids.len()));
        let shell = b.push_simple(
            "CLOSED_SHELL",
            vec![
                StepValue::String(String::new()),
                StepValue::Aggregate(faces),
            ],
        );
        let turned = b.push_simple(
            "ORIENTED_CLOSED_SHELL",
            vec![
                StepValue::String(String::new()),
                StepValue::Derived,
                StepValue::Reference(shell),
                step_bool(false),
            ],
        );
        voids.insert(0, StepValue::Reference(turned));
    }
    let shell_id = b.push_simple(
        "CLOSED_SHELL",
        vec![
            StepValue::String(String::new()),
            StepValue::Aggregate(face_step_ids),
        ],
    );
    let mut solid_is = vec![
        StepValue::String(solid.name.clone()),
        StepValue::Reference(shell_id),
    ];
    let kind = if voids.is_empty() {
        "MANIFOLD_SOLID_BREP"
    } else {
        solid_is.push(StepValue::Aggregate(voids));
        "BREP_WITH_VOIDS"
    };
    let solid_id = b.push_simple(kind, solid_is);
    let absr_id = b.push_simple(
        "ADVANCED_BREP_SHAPE_REPRESENTATION",
        vec![
            StepValue::String(config.product_name.clone()),
            StepValue::Aggregate(vec![
                StepValue::Reference(world_axis),
                StepValue::Reference(solid_id),
            ]),
            StepValue::Reference(rep_ctx),
        ],
    );
    let _sdr = b.push_simple(
        "SHAPE_DEFINITION_REPRESENTATION",
        vec![StepValue::Reference(pds), StepValue::Reference(absr_id)],
    );

    let file_name = if std::path::Path::new(&config.product_name)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("step") || ext.eq_ignore_ascii_case("stp"))
    {
        config.product_name.clone()
    } else {
        format!("{}.step", config.product_name)
    };
    let doc = StepDocument {
        header: StepHeader {
            file_description: vec![
                StepValue::Aggregate(vec![StepValue::String(format!(
                    "FrankenSim pure-Rust STEP B-rep ({STEP_BREP_EXPORT_VERSION})"
                ))]),
                StepValue::String("2;1".to_string()),
            ],
            file_name: vec![
                StepValue::String(file_name),
                StepValue::String(config.timestamp.clone()),
                StepValue::Aggregate(vec![StepValue::String(config.author.clone())]),
                StepValue::Aggregate(vec![StepValue::String(config.organization.clone())]),
                StepValue::String(STEP_BREP_EXPORT_VERSION.to_string()),
                StepValue::String(format!("FrankenSim fs-io {}", crate::VERSION)),
                StepValue::String(String::new()),
            ],
            file_schema: vec![StepValue::Aggregate(vec![StepValue::String(
                config.profile.schema_identifier().to_string(),
            )])],
        },
        instances: b.instances,
    };

    let bytes = write_step_with_limits(&doc, config.syntax_limits)?;
    // Self-verify emitted Part-21 bytes before publication.
    let reparsed = parse_step_with_limits(&bytes, config.syntax_limits)?;
    let step_blake3 = *hash_bytes(&bytes).as_bytes();

    Ok(ExportedStepBrep {
        receipt: StepBrepExportReceipt {
            export_version: STEP_BREP_EXPORT_VERSION,
            profile: config.profile,
            output_unit: config.output_unit,
            face_count: solid.faces.len(),
            edge_count: solid.edges.len(),
            vertex_count: solid.vertices.len(),
            byte_len: bytes.len(),
            step_blake3,
            structure_receipt: reparsed.receipt().clone(),
        },
        bytes,
    })
}

#[allow(clippy::too_many_lines)] // ISO 10303-21 SI/conversion length-unit entity emitter.
fn emit_length_unit(b: &mut StepBuilder, unit: StepLengthUnit) -> u64 {
    match unit {
        StepLengthUnit::Metre => b.push_complex(vec![
            StepEntity {
                name: "LENGTH_UNIT".to_string(),
                parameters: Vec::new(),
            },
            StepEntity {
                name: "NAMED_UNIT".to_string(),
                parameters: vec![StepValue::Derived],
            },
            StepEntity {
                name: "SI_UNIT".to_string(),
                parameters: vec![StepValue::Omitted, StepValue::Enumeration("METRE".to_string())],
            },
        ]),
        StepLengthUnit::Millimetre => b.push_complex(vec![
            StepEntity {
                name: "LENGTH_UNIT".to_string(),
                parameters: Vec::new(),
            },
            StepEntity {
                name: "NAMED_UNIT".to_string(),
                parameters: vec![StepValue::Derived],
            },
            StepEntity {
                name: "SI_UNIT".to_string(),
                parameters: vec![
                    StepValue::Enumeration("MILLI".to_string()),
                    StepValue::Enumeration("METRE".to_string()),
                ],
            },
        ]),
        StepLengthUnit::Centimetre => b.push_complex(vec![
            StepEntity {
                name: "LENGTH_UNIT".to_string(),
                parameters: Vec::new(),
            },
            StepEntity {
                name: "NAMED_UNIT".to_string(),
                parameters: vec![StepValue::Derived],
            },
            StepEntity {
                name: "SI_UNIT".to_string(),
                parameters: vec![
                    StepValue::Enumeration("CENTI".to_string()),
                    StepValue::Enumeration("METRE".to_string()),
                ],
            },
        ]),
        StepLengthUnit::Micrometre => b.push_complex(vec![
            StepEntity {
                name: "LENGTH_UNIT".to_string(),
                parameters: Vec::new(),
            },
            StepEntity {
                name: "NAMED_UNIT".to_string(),
                parameters: vec![StepValue::Derived],
            },
            StepEntity {
                name: "SI_UNIT".to_string(),
                parameters: vec![
                    StepValue::Enumeration("MICRO".to_string()),
                    StepValue::Enumeration("METRE".to_string()),
                ],
            },
        ]),
        StepLengthUnit::Inch | StepLengthUnit::Foot => {
            let mm_id = emit_length_unit(b, StepLengthUnit::Millimetre);
            let (name, mm_per_unit) = match unit {
                StepLengthUnit::Inch => ("INCH", "25.4"),
                StepLengthUnit::Foot => ("FOOT", "304.8"),
                _ => unreachable!(),
            };
            let dim_exp = b.push_simple(
                "DIMENSIONAL_EXPONENTS",
                vec![
                    StepValue::Number("1.".to_string()),
                    StepValue::Number("0.".to_string()),
                    StepValue::Number("0.".to_string()),
                    StepValue::Number("0.".to_string()),
                    StepValue::Number("0.".to_string()),
                    StepValue::Number("0.".to_string()),
                    StepValue::Number("0.".to_string()),
                ],
            );
            let factor = b.push_simple(
                "LENGTH_MEASURE_WITH_UNIT",
                vec![
                    StepValue::Typed {
                        name: "LENGTH_MEASURE".to_string(),
                        parameters: vec![StepValue::Number(mm_per_unit.to_string())],
                    },
                    StepValue::Reference(mm_id),
                ],
            );
            b.push_complex(vec![
                StepEntity {
                    name: "CONVERSION_BASED_UNIT".to_string(),
                    parameters: vec![
                        StepValue::String(name.to_string()),
                        StepValue::Reference(factor),
                    ],
                },
                StepEntity {
                    name: "LENGTH_UNIT".to_string(),
                    parameters: Vec::new(),
                },
                StepEntity {
                    name: "NAMED_UNIT".to_string(),
                    parameters: vec![StepValue::Reference(dim_exp)],
                },
            ])
        }
    }
}

struct StepBuilder {
    next_id: u64,
    inv_scale: f64,
    instances: Vec<StepInstance>,
}

impl StepBuilder {
    fn new(inv_scale: f64) -> Self {
        Self {
            next_id: 1,
            inv_scale,
            instances: Vec::new(),
        }
    }

    fn push_simple(&mut self, name: &str, parameters: Vec<StepValue>) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.instances.push(StepInstance {
            id,
            components: vec![StepEntity {
                name: name.to_string(),
                parameters,
            }],
        });
        id
    }

    fn push_complex(&mut self, components: Vec<StepEntity>) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.instances.push(StepInstance { id, components });
        id
    }

    fn emit_cartesian_point(&mut self, p: Point3) -> u64 {
        self.push_simple(
            "CARTESIAN_POINT",
            vec![
                StepValue::String(String::new()),
                StepValue::Aggregate(vec![
                    step_real(p.x * self.inv_scale),
                    step_real(p.y * self.inv_scale),
                    step_real(p.z * self.inv_scale),
                ]),
            ],
        )
    }

    fn emit_direction(&mut self, v: Vec3) -> u64 {
        self.push_simple(
            "DIRECTION",
            vec![
                StepValue::String(String::new()),
                StepValue::Aggregate(vec![step_real(v.x), step_real(v.y), step_real(v.z)]),
            ],
        )
    }

    fn emit_axis2_placement_3d(&mut self, origin: Point3, axis: Vec3, ref_dir: Vec3) -> u64 {
        let loc = self.emit_cartesian_point(origin);
        let ax = self.emit_direction(axis);
        let rd = self.emit_direction(ref_dir);
        self.push_simple(
            "AXIS2_PLACEMENT_3D",
            vec![
                StepValue::String(String::new()),
                StepValue::Reference(loc),
                StepValue::Reference(ax),
                StepValue::Reference(rd),
            ],
        )
    }

    #[allow(clippy::too_many_lines)] // Single STEP curve entity emitter.
    fn emit_curve(&mut self, curve: &StepBrepCurve) -> Result<u64, StepBrepRefusal> {
        match curve {
            StepBrepCurve::Line { origin, dir } => {
                let pt = self.emit_cartesian_point(*origin);
                let d = self.emit_direction(*dir);
                let vec_id = self.push_simple(
                    "VECTOR",
                    vec![
                        StepValue::String(String::new()),
                        StepValue::Reference(d),
                        step_real(1.0),
                    ],
                );
                Ok(self.push_simple(
                    "LINE",
                    vec![
                        StepValue::String(String::new()),
                        StepValue::Reference(pt),
                        StepValue::Reference(vec_id),
                    ],
                ))
            }
            StepBrepCurve::Circle {
                center,
                axis,
                x_dir,
                radius,
                ..
            } => {
                let pos = self.emit_axis2_placement_3d(*center, *axis, *x_dir);
                Ok(self.push_simple(
                    "CIRCLE",
                    vec![
                        StepValue::String(String::new()),
                        StepValue::Reference(pos),
                        step_real(*radius * self.inv_scale),
                    ],
                ))
            }
            StepBrepCurve::Ellipse {
                center,
                axis,
                x_dir,
                semi_axis_1,
                semi_axis_2,
                ..
            } => {
                let pos = self.emit_axis2_placement_3d(*center, *axis, *x_dir);
                Ok(self.push_simple(
                    "ELLIPSE",
                    vec![
                        StepValue::String(String::new()),
                        StepValue::Reference(pos),
                        step_real(*semi_axis_1 * self.inv_scale),
                        step_real(*semi_axis_2 * self.inv_scale),
                    ],
                ))
            }
            StepBrepCurve::BSpline(bs) => {
                bs.validate(0)?;
                let mut cp_refs = Vec::with_capacity(bs.control_points.len());
                for &p in &bs.control_points {
                    cp_refs.push(StepValue::Reference(self.emit_cartesian_point(p)));
                }
                let (mults, unique_knots) = compress_knots(&bs.knots);
                let mult_vals: Vec<StepValue> = mults
                    .into_iter()
                    .map(|m| StepValue::Number(m.to_string()))
                    .collect();
                let knot_vals: Vec<StepValue> =
                    unique_knots.into_iter().map(step_real).collect();
                if bs.is_rational() {
                    let w_vals: Vec<StepValue> =
                        bs.weights.iter().copied().map(step_real).collect();
                    Ok(self.push_complex(vec![
                        StepEntity {
                            name: "BOUNDED_CURVE".to_string(),
                            parameters: Vec::new(),
                        },
                        StepEntity {
                            name: "B_SPLINE_CURVE".to_string(),
                            parameters: vec![
                                StepValue::Number(bs.degree.to_string()),
                                StepValue::Aggregate(cp_refs),
                                StepValue::Enumeration("UNSPECIFIED".to_string()),
                                step_bool(bs.closed),
                                step_bool(false),
                            ],
                        },
                        StepEntity {
                            name: "B_SPLINE_CURVE_WITH_KNOTS".to_string(),
                            parameters: vec![
                                StepValue::Aggregate(mult_vals),
                                StepValue::Aggregate(knot_vals),
                                StepValue::Enumeration("UNSPECIFIED".to_string()),
                            ],
                        },
                        StepEntity {
                            name: "CURVE".to_string(),
                            parameters: Vec::new(),
                        },
                        StepEntity {
                            name: "GEOMETRIC_REPRESENTATION_ITEM".to_string(),
                            parameters: Vec::new(),
                        },
                        StepEntity {
                            name: "RATIONAL_B_SPLINE_CURVE".to_string(),
                            parameters: vec![StepValue::Aggregate(w_vals)],
                        },
                        StepEntity {
                            name: "REPRESENTATION_ITEM".to_string(),
                            parameters: vec![StepValue::String(String::new())],
                        },
                    ]))
                } else {
                    Ok(self.push_simple(
                        "B_SPLINE_CURVE_WITH_KNOTS",
                        vec![
                            StepValue::String(String::new()),
                            StepValue::Number(bs.degree.to_string()),
                            StepValue::Aggregate(cp_refs),
                            StepValue::Enumeration("UNSPECIFIED".to_string()),
                            step_bool(bs.closed),
                            step_bool(false),
                            StepValue::Aggregate(mult_vals),
                            StepValue::Aggregate(knot_vals),
                            StepValue::Enumeration("UNSPECIFIED".to_string()),
                        ],
                    ))
                }
            }
        }
    }

    #[allow(clippy::too_many_lines)] // Single STEP surface entity emitter.
    fn emit_surface(&mut self, surf: &StepBrepSurface) -> Result<u64, StepBrepRefusal> {
        match surf {
            StepBrepSurface::Plane {
                origin,
                normal,
                x_dir,
                ..
            } => {
                let pos = self.emit_axis2_placement_3d(*origin, *normal, *x_dir);
                Ok(self.push_simple(
                    "PLANE",
                    vec![StepValue::String(String::new()), StepValue::Reference(pos)],
                ))
            }
            StepBrepSurface::Cylinder {
                origin,
                axis,
                x_dir,
                radius,
                ..
            } => {
                let pos = self.emit_axis2_placement_3d(*origin, *axis, *x_dir);
                Ok(self.push_simple(
                    "CYLINDRICAL_SURFACE",
                    vec![
                        StepValue::String(String::new()),
                        StepValue::Reference(pos),
                        step_real(*radius * self.inv_scale),
                    ],
                ))
            }
            StepBrepSurface::Cone {
                origin,
                axis,
                x_dir,
                radius,
                semi_angle_rad,
                ..
            } => {
                let pos = self.emit_axis2_placement_3d(*origin, *axis, *x_dir);
                Ok(self.push_simple(
                    "CONICAL_SURFACE",
                    vec![
                        StepValue::String(String::new()),
                        StepValue::Reference(pos),
                        step_real(*radius * self.inv_scale),
                        step_real(*semi_angle_rad),
                    ],
                ))
            }
            StepBrepSurface::Sphere {
                center,
                axis,
                x_dir,
                radius,
                ..
            } => {
                let pos = self.emit_axis2_placement_3d(*center, *axis, *x_dir);
                Ok(self.push_simple(
                    "SPHERICAL_SURFACE",
                    vec![
                        StepValue::String(String::new()),
                        StepValue::Reference(pos),
                        step_real(*radius * self.inv_scale),
                    ],
                ))
            }
            StepBrepSurface::Torus {
                center,
                axis,
                x_dir,
                major_radius,
                minor_radius,
                ..
            } => {
                let pos = self.emit_axis2_placement_3d(*center, *axis, *x_dir);
                Ok(self.push_simple(
                    "TOROIDAL_SURFACE",
                    vec![
                        StepValue::String(String::new()),
                        StepValue::Reference(pos),
                        step_real(*major_radius * self.inv_scale),
                        step_real(*minor_radius * self.inv_scale),
                    ],
                ))
            }
            StepBrepSurface::BSpline(bs) => {
                bs.validate(0)?;
                let mut cp_rows = Vec::with_capacity(bs.control_points.len());
                for row in &bs.control_points {
                    let mut row_refs = Vec::with_capacity(row.len());
                    for &p in row {
                        row_refs.push(StepValue::Reference(self.emit_cartesian_point(p)));
                    }
                    cp_rows.push(StepValue::Aggregate(row_refs));
                }
                let (u_mults, u_knots) = compress_knots(&bs.knots_u);
                let (v_mults, v_knots) = compress_knots(&bs.knots_v);
                let um_vals: Vec<StepValue> = u_mults
                    .into_iter()
                    .map(|m| StepValue::Number(m.to_string()))
                    .collect();
                let vm_vals: Vec<StepValue> = v_mults
                    .into_iter()
                    .map(|m| StepValue::Number(m.to_string()))
                    .collect();
                let uk_vals: Vec<StepValue> = u_knots.into_iter().map(step_real).collect();
                let vk_vals: Vec<StepValue> = v_knots.into_iter().map(step_real).collect();

                if bs.is_rational() {
                    let w_rows: Vec<StepValue> = bs
                        .weights
                        .iter()
                        .map(|r| StepValue::Aggregate(r.iter().copied().map(step_real).collect()))
                        .collect();
                    Ok(self.push_complex(vec![
                        StepEntity {
                            name: "BOUNDED_SURFACE".to_string(),
                            parameters: Vec::new(),
                        },
                        StepEntity {
                            name: "B_SPLINE_SURFACE".to_string(),
                            parameters: vec![
                                StepValue::Number(bs.degree_u.to_string()),
                                StepValue::Number(bs.degree_v.to_string()),
                                StepValue::Aggregate(cp_rows),
                                StepValue::Enumeration("UNSPECIFIED".to_string()),
                                step_bool(bs.u_closed),
                                step_bool(bs.v_closed),
                                step_bool(false),
                            ],
                        },
                        StepEntity {
                            name: "B_SPLINE_SURFACE_WITH_KNOTS".to_string(),
                            parameters: vec![
                                StepValue::Aggregate(um_vals),
                                StepValue::Aggregate(vm_vals),
                                StepValue::Aggregate(uk_vals),
                                StepValue::Aggregate(vk_vals),
                                StepValue::Enumeration("UNSPECIFIED".to_string()),
                            ],
                        },
                        StepEntity {
                            name: "GEOMETRIC_REPRESENTATION_ITEM".to_string(),
                            parameters: Vec::new(),
                        },
                        StepEntity {
                            name: "RATIONAL_B_SPLINE_SURFACE".to_string(),
                            parameters: vec![StepValue::Aggregate(w_rows)],
                        },
                        StepEntity {
                            name: "REPRESENTATION_ITEM".to_string(),
                            parameters: vec![StepValue::String(String::new())],
                        },
                        StepEntity {
                            name: "SURFACE".to_string(),
                            parameters: Vec::new(),
                        },
                    ]))
                } else {
                    Ok(self.push_simple(
                        "B_SPLINE_SURFACE_WITH_KNOTS",
                        vec![
                            StepValue::String(String::new()),
                            StepValue::Number(bs.degree_u.to_string()),
                            StepValue::Number(bs.degree_v.to_string()),
                            StepValue::Aggregate(cp_rows),
                            StepValue::Enumeration("UNSPECIFIED".to_string()),
                            step_bool(bs.u_closed),
                            step_bool(bs.v_closed),
                            step_bool(false),
                            StepValue::Aggregate(um_vals),
                            StepValue::Aggregate(vm_vals),
                            StepValue::Aggregate(uk_vals),
                            StepValue::Aggregate(vk_vals),
                            StepValue::Enumeration("UNSPECIFIED".to_string()),
                        ],
                    ))
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Section 6: Supplier Manufacturing Constraint Predicates
// ---------------------------------------------------------------------------

/// Supplier manufacturability check specifications attached to an exported STEP package.
#[derive(Debug, Clone, PartialEq)]
pub struct ManufacturingCheckConfig {
    /// Minimum required wall thickness in SI metres (`<= 0.0` disables pass/fail gating).
    pub min_required_thickness_m: f64,
    /// Molding/casting pull axis (unit vector; defaults to `+Z`).
    pub pull_direction: Vec3,
    /// Minimum required draft angle in degrees on non-horizontal walls.
    pub min_draft_deg: f64,
    /// Gravity/drain direction for resin/coolant/powder escape (unit vector; defaults to `-Z`).
    pub drain_direction: Vec3,
    /// Optional keep-in bounding envelope in SI metres.
    pub envelope_aabb: Option<Aabb>,
}

impl Default for ManufacturingCheckConfig {
    fn default() -> Self {
        Self {
            min_required_thickness_m: 1e-3,
            pull_direction: Vec3::new(0.0, 0.0, 1.0),
            min_draft_deg: 2.0,
            drain_direction: Vec3::new(0.0, 0.0, -1.0),
            envelope_aabb: None,
        }
    }
}

/// Minimum wall-thickness receipt computed by opposite-normal watertight BVH raycasting.
#[derive(Debug, Clone, PartialEq)]
pub struct MinThicknessReceipt {
    /// Minimum observed wall thickness in SI metres.
    pub min_thickness_m: f64,
    /// Surface location where the thinnest wall was observed.
    pub min_thickness_location_m: Point3,
    /// Required minimum wall thickness threshold in SI metres.
    pub required_min_thickness_m: f64,
    /// Number of sampled triangles with thickness below threshold.
    pub thin_face_count: usize,
    /// Total triangles probed.
    pub probed_face_count: usize,
    /// `true` iff `min_thickness_m >= required_min_thickness_m`.
    pub passes: bool,
}

/// Casting/molding draft angle and undercut receipt along `pull_direction`.
#[derive(Debug, Clone, PartialEq)]
pub struct DraftUndercutReceipt {
    /// Normalized pull direction.
    pub pull_direction: Vec3,
    /// Required minimum draft angle in degrees.
    pub min_draft_deg: f64,
    /// Smallest observed draft angle on side walls (degrees).
    pub min_observed_draft_deg: f64,
    /// Surface area (`m^2`) violating the minimum draft angle.
    pub draft_violating_area_m2: f64,
    /// Count of faces shadowed by an opposing overhang along `pull_direction` (undercuts).
    pub undercut_face_count: usize,
    /// Total undercut surface area (`m^2`).
    pub undercut_area_m2: f64,
    /// `true` iff zero undercuts and zero draft-violating area.
    pub passes: bool,
}

/// Gravity/resin/coolant drainability receipt along `drain_direction`.
#[derive(Debug, Clone, PartialEq)]
pub struct DrainabilityReceipt {
    /// Normalized drain direction (direction liquid flows).
    pub drain_direction: Vec3,
    /// Count of upward-facing concave local-minimum vertices that trap fluid.
    pub trapped_pocket_count: usize,
    /// Approximate trapped basin surface area (`m^2`).
    pub trapped_area_m2: f64,
    /// `true` iff `trapped_pocket_count == 0`.
    pub passes: bool,
}

/// Complete supplier-ready manufacturing constraint receipt packaged with exported CAD.
#[derive(Debug, Clone, PartialEq)]
pub struct ManufacturingPredicateReceipt {
    /// Schema semantics version.
    pub version: &'static str,
    /// Minimum wall thickness report.
    pub min_thickness: MinThicknessReceipt,
    /// Casting/molding draft angle and undercut report.
    pub draft_and_undercut: DraftUndercutReceipt,
    /// Fluid/powder drainability report.
    pub drainability: DrainabilityReceipt,
    /// Maximum positive protrusion outside `envelope_aabb` (`0.0` if inside or unchecked).
    pub max_envelope_violation_m: f64,
    /// Whether the geometry stays within `envelope_aabb` (or no envelope was configured).
    pub envelope_passes: bool,
    /// Enclosed solid volume (`m^3`).
    pub volume_m3: f64,
    /// Total wetted surface area (`m^2`).
    pub surface_area_m2: f64,
    /// Axis-aligned bounding box (`m`).
    pub aabb_m: Aabb,
    /// Topological Betti numbers `[b0, b1, b2]`.
    pub betti_numbers: [usize; 3],
    /// Aggregate manufacturability verdict (`true` iff all predicates pass).
    pub all_pass: bool,
}

/// Evaluate supplier manufacturing constraints (minimum wall thickness, draft angle &
/// undercut shadowing, drainability, and envelope clearance) on a closed mesh in SI metres.
///
/// # Errors
/// Returns [`StepBrepRefusal`] on empty mesh, invalid direction vectors, or cancellation.
#[allow(clippy::too_many_lines)]
pub fn evaluate_manufacturing_predicates(
    soup: &Soup,
    config: &ManufacturingCheckConfig,
    cx: &Cx<'_>,
) -> Result<ManufacturingPredicateReceipt, StepBrepRefusal> {
    check_cx(cx, "evaluate_manufacturing_predicates")?;
    if soup.positions.is_empty() || soup.triangles.is_empty() {
        return Err(StepBrepRefusal::Geometry {
            source_fingerprint: 0,
            stage: "manufacturing_predicates",
            what: "cannot evaluate manufacturing predicates on an empty mesh".to_string(),
        });
    }
    let pull = normalize_vec(config.pull_direction, 0, "pull_direction", 0)?;
    let drain = normalize_vec(config.drain_direction, 0, "drain_direction", 0)?;
    if !(config.min_required_thickness_m.is_finite() && config.min_required_thickness_m >= 0.0) {
        return Err(StepBrepRefusal::Geometry {
            source_fingerprint: 0,
            stage: "manufacturing_predicates",
            what: "min_required_thickness_m must be finite and non-negative".to_string(),
        });
    }
    if !(config.min_draft_deg.is_finite() && (0.0..90.0).contains(&config.min_draft_deg)) {
        return Err(StepBrepRefusal::Geometry {
            source_fingerprint: 0,
            stage: "manufacturing_predicates",
            what: "min_draft_deg must lie in [0, 90)".to_string(),
        });
    }

    let (volume_m3, surface_area_m2, aabb_m) = soup_metrics(soup);
    let (_, _, betti_numbers) = compute_mesh_topology(soup);
    let diag = aabb_m.max.delta_from(aabb_m.min).norm().max(1e-9);
    let ray_eps = diag * 1e-5;
    let bvh = Bvh::build(soup);

    let min_draft_sin = det::sin(config.min_draft_deg * PI / 180.0);
    let mut min_thickness = f64::INFINITY;
    let mut min_thickness_loc = soup.positions[0];
    let mut thin_face_count = 0usize;
    let mut probed_face_count = 0usize;

    let mut min_observed_draft_deg = 90.0_f64;
    let mut draft_violating_area_m2 = 0.0_f64;
    let mut undercut_face_count = 0usize;
    let mut undercut_area_m2 = 0.0_f64;

    // Precompute per-triangle geometry and probe thickness + draft/undercuts.
    for (ti, &[ia, ib, ic]) in soup.triangles.iter().enumerate() {
        if ti.is_multiple_of(POLL_STRIDE) {
            check_cx(cx, "manufacturing_face_probes")?;
        }
        let a = soup.positions[ia as usize];
        let b = soup.positions[ib as usize];
        let c = soup.positions[ic as usize];
        let n_raw = cross(b.delta_from(a), c.delta_from(a));
        let n_norm = det::sqrt(n_raw.dot(n_raw));
        if !(n_norm.is_finite() && n_norm > 0.0) {
            continue;
        }
        let area = 0.5 * n_norm;
        let n = n_raw.scale(1.0 / n_norm);
        let centroid = Point3::new(
            (a.x + b.x + c.x) / 3.0,
            (a.y + b.y + c.y) / 3.0,
            (a.z + b.z + c.z) / 3.0,
        );

        // 1. Wall thickness: shoot inward ray `-n` from slightly inside the wall.
        let inward = Vec3::new(-n.x, -n.y, -n.z);
        let start_in = centroid.offset(inward.scale(ray_eps));
        if let Some(hit_t) = bvh.raycast(soup, start_in, inward, diag * 2.0) {
            let thickness = hit_t + ray_eps;
            probed_face_count += 1;
            if thickness < min_thickness {
                min_thickness = thickness;
                min_thickness_loc = centroid;
            }
            if thickness + 1e-12 < config.min_required_thickness_m {
                thin_face_count += 1;
            }
        }

        // 2. Draft angle & undercut visibility along +/- pull direction.
        let np = n.dot(pull);
        let abs_np = np.abs().clamp(0.0, 1.0);
        // Side-wall draft angle is arcsin(|n . pull|); horizontal faces (|n . pull| ~ 1) have 90 deg draft.
        let draft_deg = det::asin(abs_np) * 180.0 / PI;
        if abs_np < 0.999 {
            min_observed_draft_deg = min_observed_draft_deg.min(draft_deg);
        }
        if abs_np < min_draft_sin - 1e-9 {
            draft_violating_area_m2 += area;
        }
        // Undercut check (two-part mold split): an outward face visible along `+pull`
        // (when `np > 1e-4`) or `-pull` (when `np < -1e-4`) is an undercut if the solid
        // re-occludes its escape ray in that mold-half pull direction!
        let escape_dir = if np > 1e-4 {
            Some(pull)
        } else if np < -1e-4 {
            Some(Vec3::new(-pull.x, -pull.y, -pull.z))
        } else {
            None
        };
        if let Some(edir) = escape_dir {
            let start_out = centroid.offset(n.scale(ray_eps));
            if bvh.raycast(soup, start_out, edir, diag * 2.0).is_some() {
                undercut_face_count += 1;
                undercut_area_m2 += area;
            }
        }
    }

    if !min_thickness.is_finite() {
        min_thickness = 0.0;
    }

    // 3. Drainability: detect concave local-minimum vertices along `drain` where
    // an exterior surface faces opposite to `drain` (`n . drain < -0.1`, i.e., a bowl/cup)
    // and NO incident surface edge goes downhill along `drain` AND a ray along `drain`
    // immediately enters solid (trapping liquid/resin/powder).
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); soup.positions.len()];
    let mut vert_normal: Vec<Vec3> = vec![Vec3::new(0.0, 0.0, 0.0); soup.positions.len()];
    let mut vert_area: Vec<f64> = vec![0.0; soup.positions.len()];
    for &[ia, ib, ic] in &soup.triangles {
        let a = soup.positions[ia as usize];
        let b = soup.positions[ib as usize];
        let c = soup.positions[ic as usize];
        let n_raw = cross(b.delta_from(a), c.delta_from(a));
        let area = 0.5 * det::sqrt(n_raw.dot(n_raw));
        for &(u, v) in &[(ia, ib), (ib, ic), (ic, ia)] {
            adj[u as usize].push(v);
            adj[v as usize].push(u);
        }
        for vi in [ia as usize, ib as usize, ic as usize] {
            vert_normal[vi] = vec_add(vert_normal[vi], n_raw);
            vert_area[vi] += area / 3.0;
        }
    }

    let drain_tol = diag * 1e-6;
    let mut trapped_pocket_count = 0usize;
    let mut trapped_area_m2 = 0.0_f64;
    for (vi, &p) in soup.positions.iter().enumerate() {
        if vi.is_multiple_of(POLL_STRIDE) {
            check_cx(cx, "manufacturing_drainability")?;
        }
        let vn = vert_normal[vi];
        let vn_len = det::sqrt(vn.dot(vn));
        if vn_len <= 0.0 {
            continue;
        }
        let unit_vn = vn.scale(1.0 / vn_len);
        // Must be an upward-facing surface (normal opposing gravity/drain direction).
        if unit_vn.dot(drain) >= -0.15 {
            continue;
        }
        let p_dot = p.delta_from(aabb_m.min).dot(drain);
        let has_downhill_nbr = adj[vi]
            .iter()
            .any(|&nbr| soup.positions[nbr as usize].delta_from(aabb_m.min).dot(drain) > p_dot + drain_tol);
        if !has_downhill_nbr {
            // Confirm it's an actual concave basin (solid directly underneath along `drain`),
            // not a flat top face of a solid convex plate whose neighbors are coplanar at the same height:
            // require at least one strictly HIGHER neighbor (`< p_dot - drain_tol`) forming a bowl rim!
            let has_uphill_rim = adj[vi].iter().any(|&nbr| {
                soup.positions[nbr as usize].delta_from(aabb_m.min).dot(drain) < p_dot - drain_tol
            });
            if has_uphill_rim {
                trapped_pocket_count += 1;
                trapped_area_m2 += vert_area[vi];
            }
        }
    }

    // 4. Envelope keep-in check.
    let mut max_env_viol = 0.0_f64;
    if let Some(env) = config.envelope_aabb {
        for &p in &soup.positions {
            let vx = (env.min.x - p.x).max(0.0).max((p.x - env.max.x).max(0.0));
            let vy = (env.min.y - p.y).max(0.0).max((p.y - env.max.y).max(0.0));
            let vz = (env.min.z - p.z).max(0.0).max((p.z - env.max.z).max(0.0));
            max_env_viol = max_env_viol.max(det::sqrt(vx * vx + vy * vy + vz * vz));
        }
    }
    let envelope_passes = max_env_viol <= 1e-9;

    let min_thickness_receipt = MinThicknessReceipt {
        min_thickness_m: min_thickness,
        min_thickness_location_m: min_thickness_loc,
        required_min_thickness_m: config.min_required_thickness_m,
        thin_face_count,
        probed_face_count,
        passes: thin_face_count == 0
            && (config.min_required_thickness_m <= 0.0
                || min_thickness + 1e-12 >= config.min_required_thickness_m),
    };
    let draft_receipt = DraftUndercutReceipt {
        pull_direction: pull,
        min_draft_deg: config.min_draft_deg,
        min_observed_draft_deg,
        draft_violating_area_m2,
        undercut_face_count,
        undercut_area_m2,
        passes: undercut_face_count == 0 && draft_violating_area_m2 <= 1e-12,
    };
    let drain_receipt = DrainabilityReceipt {
        drain_direction: drain,
        trapped_pocket_count,
        trapped_area_m2,
        passes: trapped_pocket_count == 0,
    };

    let all_pass = min_thickness_receipt.passes
        && draft_receipt.passes
        && drain_receipt.passes
        && envelope_passes;

    Ok(ManufacturingPredicateReceipt {
        version: STEP_MANUFACTURING_RECEIPT_VERSION,
        min_thickness: min_thickness_receipt,
        draft_and_undercut: draft_receipt,
        drainability: drain_receipt,
        max_envelope_violation_m: max_env_viol,
        envelope_passes,
        volume_m3,
        surface_area_m2,
        aabb_m,
        betti_numbers,
        all_pass,
    })
}

// ---------------------------------------------------------------------------
// Section 7: Winning Level-Set / SDF -> NURBS B-Rep STEP Export & Round-Trip
// ---------------------------------------------------------------------------

/// Strategy for refitting a [`fs_geom::Chart`] / `TiledSdf` to a CAD B-rep STEP solid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SdfRefitStrategy {
    /// Fit a G⁰-watertight 6-patch bicubic `B_SPLINE_SURFACE_WITH_KNOTS` cube-sphere shell
    /// with bitwise-shared cubic `B_SPLINE_CURVE_WITH_KNOTS` boundary edges (best for smooth
    /// star-shaped / genus-0 parts).
    SixPatchNurbs,
    /// Extract a sharp-feature topology-preserving B-rep via QEF dual contouring +
    /// zero-set Newton projection + shared-edge planar `ADVANCED_FACE` assembly
    /// (preserves arbitrary genus-`g` holes, tunnels, and Betti numbers `(b0, b1, b2)`).
    TopologyPreservingBrep,
    /// Automatic selection: inspects Betti numbers via dual contouring; uses
    /// `SixPatchNurbs` when genus 0 and cleanly star-shaped from its interior anchor,
    /// otherwise promotes to `TopologyPreservingBrep` so holes/tunnels are never lost.
    Auto,
}

/// Configuration for SDF -> STEP B-rep refit, export, manufacturing checks, and round-trip.
#[derive(Debug, Clone, PartialEq)]
pub struct SdfToStepExportConfig {
    /// Refit strategy (`Auto`, `SixPatchNurbs`, or `TopologyPreservingBrep`).
    pub strategy: SdfRefitStrategy,
    /// Control-point grid count per axis (`>= 5`) for each `SixPatchNurbs` bicubic patch.
    pub nurbs_control_points: usize,
    /// Regularization weight for thin-plate smoothing in `SixPatchNurbs`.
    pub thin_plate_lambda: f64,
    /// Dual-contouring cell edge length in SI metres (for `TopologyPreservingBrep` & `Auto`).
    pub contour_h_m: f64,
    /// Dense probe samples per patch axis for measured Hausdorff deviation.
    pub deviation_probe_grid: usize,
    /// STEP export metadata, AP profile, and output units.
    pub export: StepBrepExportConfig,
    /// Optional supplier manufacturing constraint check configuration.
    pub manufacturing: Option<ManufacturingCheckConfig>,
    /// Whether to re-import the emitted STEP bytes and verify round-trip agreement + Betti numbers.
    pub verify_roundtrip: bool,
    /// Tessellation limits used when verifying round-trip re-import.
    pub roundtrip_limits: StepBrepLimits,
}

impl Default for SdfToStepExportConfig {
    fn default() -> Self {
        Self {
            strategy: SdfRefitStrategy::Auto,
            nurbs_control_points: 7,
            thin_plate_lambda: 1e-4,
            contour_h_m: 0.05,
            deviation_probe_grid: 16,
            export: StepBrepExportConfig::default(),
            manufacturing: Some(ManufacturingCheckConfig::default()),
            verify_roundtrip: true,
            roundtrip_limits: StepBrepLimits::default(),
        }
    }
}

/// Honest measured surface-to-SDF deviation report (`NumericalKind::Estimate`).
#[derive(Debug, Clone, PartialEq)]
pub struct StepExportDeviationReceipt {
    /// Strategy actually executed (`SixPatchNurbs` or `TopologyPreservingBrep`).
    pub strategy_used: SdfRefitStrategy,
    /// Maximum observed `|chart.eval(p).signed_distance|` across all surface probes (m).
    pub max_abs_sdf_residual_m: f64,
    /// Root-mean-square `|chart.eval(p).signed_distance|` across all surface probes (m).
    pub rms_sdf_residual_m: f64,
    /// Number of surface probes evaluated.
    pub probe_count: usize,
    /// Conservative estimate certificate (`NumericalKind::Estimate`, never over-claimed).
    pub numerical_certificate: NumericalCertificate,
}

/// Round-trip verification receipt proving exported STEP re-imports cleanly and agrees
/// with the source SDF and topological invariants.
#[derive(Debug, Clone, PartialEq)]
pub struct StepRoundTripReceipt {
    /// Enclosed volume of the re-imported STEP tessellation (`m^3`).
    pub reimport_volume_m3: f64,
    /// Source mesh/refit enclosed volume (`m^3`).
    pub source_volume_m3: f64,
    /// Relative volume difference `|V_reimport - V_source| / V_source`.
    pub volume_rel_diff: f64,
    /// Source Betti numbers `[b0, b1, b2]`.
    pub source_betti: [usize; 3],
    /// Re-imported Betti numbers `[b0, b1, b2]`.
    pub reimport_betti: [usize; 3],
    /// `true` iff `source_betti == reimport_betti`.
    pub betti_preserved: bool,
    /// Maximum `|chart.eval(p).signed_distance|` over all re-imported STEP vertices (m).
    pub max_reimport_sdf_residual_m: f64,
    /// Whether the re-imported tessellation passed `HalfEdgeMesh` manifold invariants.
    pub reimport_manifold: bool,
}

/// Full outcome of converting a [`fs_geom::Chart`] / `TiledSdf` to a supplier-ready
/// pure-Rust STEP `ADVANCED_BREP` package.
#[derive(Debug, Clone)]
pub struct SdfToStepExportOutcome {
    /// Constructed B-rep solid in SI metres.
    pub brep: StepBrepSolid,
    /// Standards-compliant exported STEP AP203/AP214/AP242 bytes + self-parse receipt.
    pub exported: ExportedStepBrep,
    /// Measured surface-to-SDF deviation receipt.
    pub deviation: StepExportDeviationReceipt,
    /// Optional supplier manufacturing predicate receipt.
    pub manufacturing: Option<ManufacturingPredicateReceipt>,
    /// Optional export -> re-import round-trip receipt.
    pub roundtrip: Option<StepRoundTripReceipt>,
    /// Rep Router edge spec governing this SDF -> STEP export.
    pub router_edge: ConverterSpec,
}

/// Convert a winning level-set / `TiledSdf` [`fs_geom::Chart`] to a pure-Rust STEP
/// AP203/AP214/AP242 `ADVANCED_BREP` solid with measured Hausdorff deviation, optional
/// supplier manufacturing predicate receipts, and optional round-trip verification.
///
/// # Errors
/// Returns [`StepBrepRefusal`] on invalid config, empty zero-set, refit failure,
/// STEP export failure, round-trip failure, or cancellation.
#[allow(clippy::too_many_lines)]
pub fn refit_sdf_to_step_brep(
    chart: &dyn Chart,
    config: &SdfToStepExportConfig,
    cx: &Cx<'_>,
) -> Result<SdfToStepExportOutcome, StepBrepRefusal> {
    check_cx(cx, "refit_sdf_to_step_brep")?;
    if cx.mode() != ExecMode::Deterministic {
        return Err(StepBrepRefusal::Refit {
            stage: "admission",
            what: format!(
                "SDF-to-STEP refit requires deterministic mode; got {}",
                cx.mode().name()
            ),
        });
    }
    if config.nurbs_control_points < 5 || config.nurbs_control_points > 32 {
        return Err(StepBrepRefusal::Refit {
            stage: "admission",
            what: format!(
                "nurbs_control_points {} outside 5..=32",
                config.nurbs_control_points
            ),
        });
    }
    if !(config.contour_h_m.is_finite() && config.contour_h_m > 0.0) {
        return Err(StepBrepRefusal::Refit {
            stage: "admission",
            what: format!("contour_h_m {} must be finite and positive", config.contour_h_m),
        });
    }
    if !(config.thin_plate_lambda.is_finite() && config.thin_plate_lambda >= 0.0) {
        return Err(StepBrepRefusal::Refit {
            stage: "admission",
            what: "thin_plate_lambda must be finite and non-negative".to_string(),
        });
    }

    let (strategy_used, brep, reference_soup) = match config.strategy {
        SdfRefitStrategy::SixPatchNurbs => {
            let solid = fit_six_patch_nurbs_brep(chart, config, cx)?;
            let decoded = synthetic_decoded_brep(&solid, config.export.profile, config.export.output_unit);
            let tess = tessellate_step_brep(&decoded, config.roundtrip_limits, cx)?;
            (SdfRefitStrategy::SixPatchNurbs, solid, tess.soup)
        }
        SdfRefitStrategy::TopologyPreservingBrep => {
            let (solid, soup) = extract_topology_preserving_brep(chart, config, cx)?;
            (SdfRefitStrategy::TopologyPreservingBrep, solid, soup)
        }
        SdfRefitStrategy::Auto => {
            // Inspect topology first via dual contouring so genus > 0 parts never get
            // forced into a genus-0 star-shaped cube-sphere.
            let (topo_solid, topo_soup) = extract_topology_preserving_brep(chart, config, cx)?;
            let (_, _, betti) = compute_mesh_topology(&topo_soup);
            if betti == [1, 0, 1]
                && let Ok(nurbs_solid) = fit_six_patch_nurbs_brep(chart, config, cx)
            {
                let dev_nurbs = measure_brep_sdf_deviation(
                    chart,
                    &nurbs_solid,
                    config.deviation_probe_grid.max(6),
                    cx,
                )?;
                let diag = chart.support().max.delta_from(chart.support().min).norm().max(1e-6);
                if dev_nurbs.0 <= diag * 0.02 {
                    let decoded = synthetic_decoded_brep(
                        &nurbs_solid,
                        config.export.profile,
                        config.export.output_unit,
                    );
                    let tess = tessellate_step_brep(&decoded, config.roundtrip_limits, cx)?;
                    (SdfRefitStrategy::SixPatchNurbs, nurbs_solid, tess.soup)
                } else {
                    (SdfRefitStrategy::TopologyPreservingBrep, topo_solid, topo_soup)
                }
            } else {
                (SdfRefitStrategy::TopologyPreservingBrep, topo_solid, topo_soup)
            }
        }
    };

    // Measure dense surface-to-SDF deviation across the exported B-rep geometry.
    let (max_res, rms_res, probe_count) =
        measure_brep_sdf_deviation(chart, &brep, config.deviation_probe_grid.max(4), cx)?;
    let cert_hi = max_res.max(1e-12).next_up();
    let deviation = StepExportDeviationReceipt {
        strategy_used,
        max_abs_sdf_residual_m: max_res,
        rms_sdf_residual_m: rms_res,
        probe_count,
        numerical_certificate: NumericalCertificate::estimate(0.0, cert_hi),
    };

    // Emit standards-compliant STEP AP203/AP214/AP242 bytes.
    let exported = export_step_brep(&brep, &config.export, cx)?;

    // Evaluate supplier manufacturing predicates on the reference tessellation.
    let manufacturing = if let Some(mfg_cfg) = &config.manufacturing {
        Some(evaluate_manufacturing_predicates(&reference_soup, mfg_cfg, cx)?)
    } else {
        None
    };

    // Optional built-in round-trip check: re-parse + re-decode + re-tessellate our own STEP bytes.
    let roundtrip = if config.verify_roundtrip {
        let reparsed = parse_step_with_limits(&exported.bytes, config.roundtrip_limits.syntax_limits)?;
        let redecoded = decode_step_brep(&reparsed, None, config.roundtrip_limits, cx)?;
        let retess = tessellate_step_brep(&redecoded, config.roundtrip_limits, cx)?;

        let (src_vol, _, _) = soup_metrics(&reference_soup);
        let (_, _, src_betti) = compute_mesh_topology(&reference_soup);
        let re_vol = retess.receipt.volume_m3;
        let volume_rel_diff = if src_vol.abs() > 1e-18 {
            (re_vol - src_vol).abs() / src_vol.abs()
        } else {
            (re_vol - src_vol).abs()
        };
        let mut max_re_res = 0.0_f64;
        for (vi, &p) in retess.soup.positions.iter().enumerate() {
            if vi.is_multiple_of(POLL_STRIDE) {
                check_cx(cx, "roundtrip_sdf_probe")?;
            }
            let r = chart.eval(p, cx).signed_distance.abs();
            if r.is_finite() {
                max_re_res = max_re_res.max(r);
            }
        }
        Some(StepRoundTripReceipt {
            reimport_volume_m3: re_vol,
            source_volume_m3: src_vol,
            volume_rel_diff,
            source_betti: src_betti,
            reimport_betti: retess.receipt.betti_numbers,
            betti_preserved: src_betti == retess.receipt.betti_numbers,
            max_reimport_sdf_residual_m: max_re_res,
            reimport_manifold: retess.receipt.halfedge_manifold,
        })
    } else {
        None
    };

    let router_edge = step_nurbs_refit_export_converter_spec(cert_hi);
    Ok(SdfToStepExportOutcome {
        brep,
        exported,
        deviation,
        manufacturing,
        roundtrip,
        router_edge,
    })
}

fn synthetic_decoded_brep(
    solid: &StepBrepSolid,
    profile: StepBrepProfile,
    unit: StepLengthUnit,
) -> DecodedStepBrep {
    let mut face_counts_by_kind = BTreeMap::new();
    for f in &solid.faces {
        *face_counts_by_kind
            .entry(f.surface.kind_label().to_string())
            .or_insert(0) += 1;
    }
    DecodedStepBrep {
        solid: solid.clone(),
        receipt: StepBrepDecodeReceipt {
            source_fingerprint: 0,
            profile,
            source_unit: unit,
            solid_step_id: 1,
            shell_step_id: 2,
            vertex_count: solid.vertices.len(),
            edge_count: solid.edges.len(),
            face_count: solid.faces.len(),
            face_counts_by_kind,
        },
    }
}

/// Fit an exact G⁰-watertight 6-patch bicubic (`degree 3 x 3`) `B_SPLINE_SURFACE_WITH_KNOTS`
/// cube-sphere B-rep shell to a star-shaped `Chart`, locking all 8 corners and 12 cubic
/// `B_SPLINE_CURVE_WITH_KNOTS` boundary edges bitwise-identically across adjacent faces.
#[allow(clippy::too_many_lines)]
fn fit_six_patch_nurbs_brep(
    chart: &dyn Chart,
    config: &SdfToStepExportConfig,
    cx: &Cx<'_>,
) -> Result<StepBrepSolid, StepBrepRefusal> {
    check_cx(cx, "fit_six_patch_nurbs")?;
    let support = chart.support();
    let center = find_interior_anchor(chart, support, cx)?;
    let r_max = support.max.delta_from(support.min).norm() * 1.1;

    let n_ctrl = config.nurbs_control_points;
    let deg = 3usize;
    let knots = clamped_uniform_knots(n_ctrl, deg);
    let n_samp = (n_ctrl * 2).max(12);
    let sample_params: Vec<f64> = (0..n_samp)
        .map(|i| i as f64 / (n_samp - 1) as f64)
        .collect();

    // 8 canonical cube corners in `[-1, 1]^3`, ray-projected onto `f = 0`.
    let corner_dirs: [Vec3; 8] = [
        unit_vec(Vec3::new(-1.0, -1.0, -1.0)), // 0: (-,-,-)
        unit_vec(Vec3::new(1.0, -1.0, -1.0)),  // 1: (+,-,-)
        unit_vec(Vec3::new(1.0, 1.0, -1.0)),   // 2: (+,+,-)
        unit_vec(Vec3::new(-1.0, 1.0, -1.0)),  // 3: (-,+,-)
        unit_vec(Vec3::new(-1.0, -1.0, 1.0)),  // 4: (-,-,+)
        unit_vec(Vec3::new(1.0, -1.0, 1.0)),   // 5: (+,-,+)
        unit_vec(Vec3::new(1.0, 1.0, 1.0)),    // 6: (+,+,+)
        unit_vec(Vec3::new(-1.0, 1.0, 1.0)),   // 7: (-,+,+)
    ];
    let mut corner_pts = [Point3::new(0.0, 0.0, 0.0); 8];
    for i in 0..8 {
        corner_pts[i] = ray_intersect_zero(chart, center, corner_dirs[i], r_max, cx)?;
    }

    // 6 faces of the cube with outward orientation `(u_dir x v_dir == face_normal)`:
    // Each face is defined by its 4 corners `[c00, c10, c11, c01]` where:
    //   c00 = (u=0, v=0), c10 = (u=1, v=0), c11 = (u=1, v=1), c01 = (u=0, v=1).
    let face_corners: [[usize; 4]; 6] = [
        [1, 2, 6, 5], // +X: u=+Y, v=+Z -> +Y x +Z = +X
        [3, 0, 4, 7], // -X: u=-Y, v=+Z -> -Y x +Z = -X
        [2, 3, 7, 6], // +Y: u=-X, v=+Z -> -X x +Z = +Y
        [0, 1, 5, 4], // -Y: u=+X, v=+Z -> +X x +Z = -Y
        [4, 5, 6, 7], // +Z: u=+X, v=+Y -> +X x +Y = +Z
        [3, 2, 1, 0], // -Z: u=+X, v=-Y -> +X x -Y = -Z
    ];

    // 12 canonical undirected cube edges `(a, b)` with `a < b`: fit each boundary curve ONCE!
    let mut edge_index_map: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    let mut edge_ctrl_pts: Vec<Vec<Point3>> = Vec::new();
    let mut edge_defs: Vec<(usize, usize)> = Vec::new();

    for corners in &face_corners {
        for &(a, b) in &[
            (corners[0], corners[1]),
            (corners[1], corners[2]),
            (corners[2], corners[3]),
            (corners[3], corners[0]),
        ] {
            let key = (a.min(b), a.max(b));
            if edge_index_map.contains_key(&key) {
                continue;
            }
            let (ca, cb) = key;
            let da = corner_dirs[ca];
            let db = corner_dirs[cb];
            let mut targets = Vec::with_capacity(n_samp);
            for (k, &t) in sample_params.iter().enumerate() {
                if k == 0 {
                    targets.push(corner_pts[ca]);
                } else if k + 1 == n_samp {
                    targets.push(corner_pts[cb]);
                } else {
                    let d = unit_vec(Vec3::new(
                        da.x * (1.0 - t) + db.x * t,
                        da.y * (1.0 - t) + db.y * t,
                        da.z * (1.0 - t) + db.z * t,
                    ));
                    targets.push(ray_intersect_zero(chart, center, d, r_max, cx)?);
                }
            }
            let fitted = fit_clamped_bspline_curve_pinned(
                &sample_params,
                &targets,
                n_ctrl,
                deg,
                &knots,
                config.thin_plate_lambda,
            )?;
            let ei = edge_defs.len();
            edge_index_map.insert(key, ei);
            edge_defs.push(key);
            edge_ctrl_pts.push(fitted);
        }
    }

    let vertices: Vec<StepBrepVertex> = corner_pts
        .iter()
        .enumerate()
        .map(|(i, &position)| StepBrepVertex {
            step_id: (i + 1) as u64,
            position,
        })
        .collect();

    let edges: Vec<StepBrepEdge> = edge_defs
        .iter()
        .enumerate()
        .map(|(ei, &(ca, cb))| StepBrepEdge {
            step_id: (100 + ei) as u64,
            start_vertex: ca,
            end_vertex: cb,
            curve: StepBrepCurve::BSpline(StepBSplineCurve {
                degree: deg,
                control_points: edge_ctrl_pts[ei].clone(),
                weights: vec![1.0; n_ctrl],
                knots: knots.clone(),
                closed: false,
            }),
            same_sense: true,
        })
        .collect();

    // Precompute 1D B-spline basis matrix at `sample_params` (`n_samp x n_ctrl`).
    let basis_1d: Vec<Vec<f64>> = sample_params
        .iter()
        .map(|&t| full_bspline_basis_row(n_ctrl, deg, t, &knots))
        .collect();

    // Fit each of the 6 bicubic patches with exact boundary control-point locking!
    let mut faces = Vec::with_capacity(6);
    for (fi, &fc) in face_corners.iter().enumerate() {
        check_cx(cx, "fit_six_patch_face")?;
        let [c00, c10, c11, c01] = fc;
        let d00 = corner_dirs[c00];
        let d10 = corner_dirs[c10];
        let d11 = corner_dirs[c11];
        let d01 = corner_dirs[c01];

        // Retrieve exact boundary control points oriented along the face's (u, v) axes.
        let get_edge_oriented = |a: usize, b: usize| -> (StepBrepOrientedEdge, Vec<Point3>) {
            let key = (a.min(b), a.max(b));
            let ei = edge_index_map[&key];
            let forward = a == key.0;
            let cps = if forward {
                edge_ctrl_pts[ei].clone()
            } else {
                edge_ctrl_pts[ei].iter().rev().copied().collect()
            };
            (
                StepBrepOrientedEdge {
                    edge_index: ei,
                    forward,
                },
                cps,
            )
        };

        let (oe_bot, bot_cps) = get_edge_oriented(c00, c10);
        let (oe_rgt, rgt_cps) = get_edge_oriented(c10, c11);
        let (oe_top_rev, top_cps_rev) = get_edge_oriented(c11, c01);
        let (oe_lft_rev, lft_cps_rev) = get_edge_oriented(c01, c00);
        let top_cps: Vec<Point3> = top_cps_rev.into_iter().rev().collect();
        let lft_cps: Vec<Point3> = lft_cps_rev.into_iter().rev().collect();

        // Sample interior targets on the face via exact ray bisection onto `f = 0`.
        let mut target_grid = vec![vec![Point3::new(0.0, 0.0, 0.0); n_samp]; n_samp];
        for (iu, &u) in sample_params.iter().enumerate() {
            for (iv, &v) in sample_params.iter().enumerate() {
                let b00 = (1.0 - u) * (1.0 - v);
                let b10 = u * (1.0 - v);
                let b11 = u * v;
                let b01 = (1.0 - u) * v;
                let dir = unit_vec(Vec3::new(
                    b00 * d00.x + b10 * d10.x + b11 * d11.x + b01 * d01.x,
                    b00 * d00.y + b10 * d10.y + b11 * d11.y + b01 * d01.y,
                    b00 * d00.z + b10 * d10.z + b11 * d11.z + b01 * d01.z,
                ));
                target_grid[iu][iv] = ray_intersect_zero(chart, center, dir, r_max, cx)?;
            }
        }

        // Assemble Coons-locked interior least-squares fit:
        // Boundary control points `(iu == 0 || iu == n_ctrl - 1 || iv == 0 || iv == n_ctrl - 1)`
        // are FIXED to the exact shared edge control points so all 6 patches meet with
        // ZERO G⁰ gap; only the `(n_ctrl - 2)^2` interior control points are solved!
        let mut ctrl_grid = vec![vec![Point3::new(0.0, 0.0, 0.0); n_ctrl]; n_ctrl];
        for iu in 0..n_ctrl {
            ctrl_grid[iu][0] = bot_cps[iu];
            ctrl_grid[iu][n_ctrl - 1] = top_cps[iu];
        }
        ctrl_grid[0].copy_from_slice(&lft_cps);
        ctrl_grid[n_ctrl - 1].copy_from_slice(&rgt_cps);

        let m_int = n_ctrl - 2;
        let n_unk = m_int * m_int;
        let mut ata = vec![vec![0.0_f64; n_unk]; n_unk];
        let mut atb_x = vec![0.0_f64; n_unk];
        let mut atb_y = vec![0.0_f64; n_unk];
        let mut atb_z = vec![0.0_f64; n_unk];

        for iu in 0..n_samp {
            let bu = &basis_1d[iu];
            for iv in 0..n_samp {
                let bv = &basis_1d[iv];
                // Subtract known boundary control-point contribution from target.
                let mut rx = target_grid[iu][iv].x;
                let mut ry = target_grid[iu][iv].y;
                let mut rz = target_grid[iu][iv].z;
                for ci in 0..n_ctrl {
                    for cj in 0..n_ctrl {
                        if ci == 0 || ci + 1 == n_ctrl || cj == 0 || cj + 1 == n_ctrl {
                            let w = bu[ci] * bv[cj];
                            let cp = ctrl_grid[ci][cj];
                            rx -= w * cp.x;
                            ry -= w * cp.y;
                            rz -= w * cp.z;
                        }
                    }
                }
                let mut row_w = vec![0.0_f64; n_unk];
                for i in 0..m_int {
                    for j in 0..m_int {
                        row_w[i * m_int + j] = bu[i + 1] * bv[j + 1];
                    }
                }
                for p in 0..n_unk {
                    let wp = row_w[p];
                    if wp == 0.0 {
                        continue;
                    }
                    atb_x[p] += wp * rx;
                    atb_y[p] += wp * ry;
                    atb_z[p] += wp * rz;
                    for q in 0..n_unk {
                        ata[p][q] += wp * row_w[q];
                    }
                }
            }
        }

        // Add discrete Laplacian (thin-plate) regularization on interior control lattice.
        let lam = config.thin_plate_lambda.max(1e-10);
        for i in 0..m_int {
            for j in 0..m_int {
                let ci = i + 1;
                let cj = j + 1;
                let idx = i * m_int + j;
                // Stencil: 4*P(ci,cj) - P(ci-1,cj) - P(ci+1,cj) - P(ci,cj-1) - P(ci,cj+1) = 0
                let mut coeffs: Vec<(usize, f64)> = vec![(idx, 4.0)];
                let mut rhs_x = 0.0_f64;
                let mut rhs_y = 0.0_f64;
                let mut rhs_z = 0.0_f64;
                for (ni, nj) in [(ci - 1, cj), (ci + 1, cj), (ci, cj - 1), (ci, cj + 1)] {
                    if ni == 0 || ni + 1 == n_ctrl || nj == 0 || nj + 1 == n_ctrl {
                        let cp = ctrl_grid[ni][nj];
                        rhs_x += cp.x;
                        rhs_y += cp.y;
                        rhs_z += cp.z;
                    } else {
                        coeffs.push(((ni - 1) * m_int + (nj - 1), -1.0));
                    }
                }
                for &(p, vp) in &coeffs {
                    atb_x[p] += lam * vp * rhs_x;
                    atb_y[p] += lam * vp * rhs_y;
                    atb_z[p] += lam * vp * rhs_z;
                    for &(q, vq) in &coeffs {
                        ata[p][q] += lam * vp * vq;
                    }
                }
            }
        }

        let sol_x = solve_linear_system(&ata, &atb_x)?;
        let sol_y = solve_linear_system(&ata, &atb_y)?;
        let sol_z = solve_linear_system(&ata, &atb_z)?;
        for i in 0..m_int {
            for j in 0..m_int {
                let idx = i * m_int + j;
                ctrl_grid[i + 1][j + 1] = Point3::new(sol_x[idx], sol_y[idx], sol_z[idx]);
            }
        }

        let surf = StepBSplineSurface {
            degree_u: deg,
            degree_v: deg,
            control_points: ctrl_grid,
            weights: vec![vec![1.0; n_ctrl]; n_ctrl],
            knots_u: knots.clone(),
            knots_v: knots.clone(),
            u_closed: false,
            v_closed: false,
        };
        faces.push(StepBrepFace {
            step_id: (200 + fi) as u64,
            surface: StepBrepSurface::BSpline(surf),
            same_sense: true,
            loops: vec![StepBrepLoop {
                is_explicit_outer: true,
                orientation: true,
                edges: vec![oe_bot, oe_rgt, oe_top_rev, oe_lft_rev],
            }],
        });
    }

    Ok(StepBrepSolid {
        name: config.export.product_name.clone(),
        vertices,
        edges,
        faces,
        voids: Vec::new(),
    })
}

/// Extract a topology-preserving planar `ADVANCED_BREP` solid from an arbitrary-genus
/// [`fs_geom::Chart`] (e.g., topology-optimized part with holes/tunnels/trusses) using
/// QEF dual contouring + zero-set Newton projection + shared-edge B-rep assembly.
#[allow(clippy::too_many_lines)]
fn extract_topology_preserving_brep(
    chart: &dyn Chart,
    config: &SdfToStepExportConfig,
    cx: &Cx<'_>,
) -> Result<(StepBrepSolid, Soup), StepBrepRefusal> {
    check_cx(cx, "extract_topology_preserving_brep")?;
    let (mut soup, _stats) =
        dual_contour(chart, DcOptions::sharp(config.contour_h_m), cx).map_err(|err| {
            StepBrepRefusal::Refit {
                stage: "dual_contour",
                what: format!("dual contouring failed: {err}"),
            }
        })?;

    // Guarded Newton projection of every vertex onto `f(p) = 0` (bounded step <= 0.4 * h
    // so manifold connectivity is never folded).
    let max_step = 0.4 * config.contour_h_m;
    let fd_h = (config.contour_h_m * 1e-3).max(1e-7);
    for (vi, p) in soup.positions.iter_mut().enumerate() {
        if vi.is_multiple_of(POLL_STRIDE) {
            check_cx(cx, "newton_project_zero")?;
        }
        let orig = *p;
        let mut cur = orig;
        for _ in 0..3 {
            let s = chart.eval(cur, cx);
            let f = s.signed_distance;
            if !f.is_finite() || f.abs() <= 1e-12 {
                break;
            }
            let grad = s.gradient.unwrap_or_else(|| {
                let fx = chart.eval(cur.offset(Vec3::new(fd_h, 0.0, 0.0)), cx).signed_distance
                    - chart.eval(cur.offset(Vec3::new(-fd_h, 0.0, 0.0)), cx).signed_distance;
                let fy = chart.eval(cur.offset(Vec3::new(0.0, fd_h, 0.0)), cx).signed_distance
                    - chart.eval(cur.offset(Vec3::new(0.0, -fd_h, 0.0)), cx).signed_distance;
                let fz = chart.eval(cur.offset(Vec3::new(0.0, 0.0, fd_h)), cx).signed_distance
                    - chart.eval(cur.offset(Vec3::new(0.0, 0.0, -fd_h)), cx).signed_distance;
                Vec3::new(fx / (2.0 * fd_h), fy / (2.0 * fd_h), fz / (2.0 * fd_h))
            });
            let g2 = grad.dot(grad);
            if !(g2.is_finite() && g2 > 1e-16) {
                break;
            }
            let delta = grad.scale(-f / g2);
            let cand = cur.offset(delta);
            if cand.delta_from(orig).norm() <= max_step
                && chart.eval(cand, cx).signed_distance.abs() < f.abs()
            {
                cur = cand;
            } else {
                break;
            }
        }
        *p = cur;
    }

    let repaired = repair(soup, 0).soup;
    let (vol, _, _) = soup_metrics(&repaired);
    let final_soup = if vol < 0.0 {
        Soup {
            positions: repaired.positions,
            triangles: repaired
                .triangles
                .into_iter()
                .map(|[a, b, c]| [a, c, b])
                .collect(),
        }
    } else {
        repaired
    };

    let solid = soup_to_planar_step_brep(&final_soup, &config.export.product_name, cx)?;
    Ok((solid, final_soup))
}

/// Convert a closed outward-oriented triangle [`Soup`] into a valid planar
/// `ADVANCED_BREP` [`StepBrepSolid`] with deduplicated shared `EDGE_CURVE`s (`LINE`)
/// and exact `PLANE` faces.
///
/// # Errors
/// Returns [`StepBrepRefusal`] on empty/degenerate soup or cancellation.
pub fn soup_to_planar_step_brep(
    soup: &Soup,
    name: &str,
    cx: &Cx<'_>,
) -> Result<StepBrepSolid, StepBrepRefusal> {
    check_cx(cx, "soup_to_planar_step_brep")?;
    if soup.positions.is_empty() || soup.triangles.is_empty() {
        return Err(StepBrepRefusal::Geometry {
            source_fingerprint: 0,
            stage: "soup_to_planar_step_brep",
            what: "cannot build STEP B-rep from empty mesh".to_string(),
        });
    }
    let vertices: Vec<StepBrepVertex> = soup
        .positions
        .iter()
        .enumerate()
        .map(|(i, &position)| StepBrepVertex {
            step_id: (i + 1) as u64,
            position,
        })
        .collect();

    let mut edge_map: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    let mut edges: Vec<StepBrepEdge> = Vec::new();
    let mut faces: Vec<StepBrepFace> = Vec::with_capacity(soup.triangles.len());

    let mut get_or_insert_edge = |u: usize, v: usize| -> Result<StepBrepOrientedEdge, StepBrepRefusal> {
        let (lo, hi, forward) = if u < v { (u, v, true) } else { (v, u, false) };
        let edge_index = if let Some(&idx) = edge_map.get(&(lo, hi)) {
            idx
        } else {
            let p0 = soup.positions[lo];
            let p1 = soup.positions[hi];
            let dir = normalize_vec(p1.delta_from(p0), lo as u64, "edge_line", 0)?;
            let idx = edges.len();
            edges.push(StepBrepEdge {
                step_id: (10_000 + idx) as u64,
                start_vertex: lo,
                end_vertex: hi,
                curve: StepBrepCurve::Line { origin: p0, dir },
                same_sense: true,
            });
            edge_map.insert((lo, hi), idx);
            idx
        };
        Ok(StepBrepOrientedEdge {
            edge_index,
            forward,
        })
    };

    for (ti, &[ia, ib, ic]) in soup.triangles.iter().enumerate() {
        if ti.is_multiple_of(POLL_STRIDE) {
            check_cx(cx, "soup_to_planar_faces")?;
        }
        let a = soup.positions[ia as usize];
        let b = soup.positions[ib as usize];
        let c = soup.positions[ic as usize];
        let n_raw = cross(b.delta_from(a), c.delta_from(a));
        let n_len = det::sqrt(n_raw.dot(n_raw));
        if !(n_len.is_finite() && n_len > 1e-18) {
            continue;
        }
        let normal = n_raw.scale(1.0 / n_len);
        let x_cand = b.delta_from(a);
        let x_len = det::sqrt(x_cand.dot(x_cand));
        let x_opt = if x_len > 0.0 {
            Some(x_cand.scale(1.0 / x_len))
        } else {
            None
        };
        let (x_dir, y_dir) = complete_orthonormal_frame(normal, x_opt);
        let oe0 = get_or_insert_edge(ia as usize, ib as usize)?;
        let oe1 = get_or_insert_edge(ib as usize, ic as usize)?;
        let oe2 = get_or_insert_edge(ic as usize, ia as usize)?;
        faces.push(StepBrepFace {
            step_id: (1_000_000 + ti) as u64,
            surface: StepBrepSurface::Plane {
                origin: a,
                normal,
                x_dir,
                y_dir,
            },
            same_sense: true,
            loops: vec![StepBrepLoop {
                is_explicit_outer: true,
                orientation: true,
                edges: vec![oe0, oe1, oe2],
            }],
        });
    }

    Ok(StepBrepSolid {
        name: name.to_string(),
        vertices,
        edges,
        faces,
        voids: Vec::new(),
    })
}

fn measure_brep_sdf_deviation(
    chart: &dyn Chart,
    solid: &StepBrepSolid,
    probe_grid: usize,
    cx: &Cx<'_>,
) -> Result<(f64, f64, usize), StepBrepRefusal> {
    let mut max_abs = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut count = 0usize;

    let mut observe = |p: Point3| {
        let r = chart.eval(p, cx).signed_distance.abs();
        if r.is_finite() {
            max_abs = max_abs.max(r);
            sum_sq += r * r;
            count += 1;
        }
    };

    for (vi, v) in solid.vertices.iter().enumerate() {
        if vi.is_multiple_of(POLL_STRIDE) {
            check_cx(cx, "measure_deviation_verts")?;
        }
        observe(v.position);
    }

    for (fi, f) in solid.faces.iter().enumerate() {
        if fi.is_multiple_of(POLL_STRIDE) {
            check_cx(cx, "measure_deviation_faces")?;
        }
        match &f.surface {
            StepBrepSurface::BSpline(bs) => {
                let ((u0, u1), (v0, v1)) = bs.domain();
                let n = probe_grid.max(2);
                for iu in 0..n {
                    let u = u0 + (u1 - u0) * (iu as f64 / (n - 1) as f64);
                    for iv in 0..n {
                        let v = v0 + (v1 - v0) * (iv as f64 / (n - 1) as f64);
                        observe(bs.eval(u, v));
                    }
                }
            }
            StepBrepSurface::Plane { .. } => {
                // Evaluate centroid of the face's outer boundary loop vertices.
                if let Some(lp) = f.loops.first()
                    && !lp.edges.is_empty()
                {
                    let mut sx = 0.0;
                    let mut sy = 0.0;
                    let mut sz = 0.0;
                    let m = lp.edges.len() as f64;
                    for oe in &lp.edges {
                        let e = &solid.edges[oe.edge_index];
                        let vi = if oe.forward { e.start_vertex } else { e.end_vertex };
                        let p = solid.vertices[vi].position;
                        sx += p.x;
                        sy += p.y;
                        sz += p.z;
                    }
                    observe(Point3::new(sx / m, sy / m, sz / m));
                }
            }
            _ => {}
        }
    }

    let rms = if count > 0 {
        det::sqrt(sum_sq / count as f64)
    } else {
        0.0
    };
    Ok((max_abs, rms, count))
}

fn find_interior_anchor(
    chart: &dyn Chart,
    support: Aabb,
    cx: &Cx<'_>,
) -> Result<Point3, StepBrepRefusal> {
    let mid = Point3::new(
        0.5 * (support.min.x + support.max.x),
        0.5 * (support.min.y + support.max.y),
        0.5 * (support.min.z + support.max.z),
    );
    if chart.eval(mid, cx).signed_distance < -1e-9 {
        return Ok(mid);
    }
    // Search a deterministic 7x7x7 interior lattice for the deepest point `f < 0`.
    let mut best: Option<(f64, Point3)> = None;
    for ix in 1..=7 {
        let fx = f64::from(ix) / 8.0;
        let x = support.min.x + (support.max.x - support.min.x) * fx;
        for iy in 1..=7 {
            let fy = f64::from(iy) / 8.0;
            let y = support.min.y + (support.max.y - support.min.y) * fy;
            for iz in 1..=7 {
                check_cx(cx, "find_interior_anchor")?;
                let fz = f64::from(iz) / 8.0;
                let z = support.min.z + (support.max.z - support.min.z) * fz;
                let p = Point3::new(x, y, z);
                let d = chart.eval(p, cx).signed_distance;
                if d.is_finite() && d < -1e-9 {
                    let better = match best {
                        None => true,
                        Some((bd, _)) => d < bd,
                    };
                    if better {
                        best = Some((d, p));
                    }
                }
            }
        }
    }
    best.map(|(_, p)| p).ok_or_else(|| StepBrepRefusal::Refit {
        stage: "find_interior_anchor",
        what: "no interior point (f < 0) found within chart support".to_string(),
    })
}

fn ray_intersect_zero(
    chart: &dyn Chart,
    origin: Point3,
    dir: Vec3,
    r_max: f64,
    cx: &Cx<'_>,
) -> Result<Point3, StepBrepRefusal> {
    let f0 = chart.eval(origin, cx).signed_distance;
    if !(f0.is_finite() && f0 < 0.0) {
        return Err(StepBrepRefusal::Refit {
            stage: "ray_intersect_zero",
            what: "ray origin is not strictly inside the SDF solid".to_string(),
        });
    }
    let steps = 64usize;
    let mut r_lo = 0.0_f64;
    let mut r_hi = None;
    for k in 1..=steps {
        let r = r_max * (k as f64 / steps as f64);
        let f = chart.eval(origin.offset(dir.scale(r)), cx).signed_distance;
        if f.is_finite() && f >= 0.0 {
            r_hi = Some(r);
            break;
        }
        r_lo = r;
    }
    let Some(mut hi) = r_hi else {
        return Err(StepBrepRefusal::Refit {
            stage: "ray_intersect_zero",
            what: "ray did not exit the SDF zero level-set within support extent".to_string(),
        });
    };
    let mut lo = r_lo;
    for _ in 0..48 {
        let mid = 0.5 * (lo + hi);
        let fm = chart.eval(origin.offset(dir.scale(mid)), cx).signed_distance;
        if fm <= 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(origin.offset(dir.scale(0.5 * (lo + hi))))
}

// ---------------------------------------------------------------------------
// Section 8: B-Spline Basis, Linear Solver, Hole-Bridging 2D Triangulator & Helpers
// ---------------------------------------------------------------------------

fn clamped_uniform_knots(n_ctrl: usize, degree: usize) -> Vec<f64> {
    let n_knots = n_ctrl + degree + 1;
    let mut knots = Vec::with_capacity(n_knots);
    let n_spans = n_ctrl - degree;
    for i in 0..n_knots {
        if i <= degree {
            knots.push(0.0);
        } else if i >= n_ctrl {
            knots.push(1.0);
        } else {
            knots.push((i - degree) as f64 / n_spans as f64);
        }
    }
    knots
}

fn find_knot_span(n_ctrl: usize, degree: usize, u: f64, knots: &[f64]) -> usize {
    let last = n_ctrl - 1;
    if u >= knots[n_ctrl] {
        return last;
    }
    if u <= knots[degree] {
        return degree;
    }
    let mut lo = degree;
    let mut hi = n_ctrl;
    let mut mid = (lo + hi) / 2;
    while u < knots[mid] || u >= knots[mid + 1] {
        if u < knots[mid] {
            hi = mid;
        } else {
            lo = mid;
        }
        mid = (lo + hi) / 2;
        if hi - lo <= 1 {
            break;
        }
    }
    mid.clamp(degree, last)
}

fn eval_bspline_basis(span: usize, u: f64, degree: usize, knots: &[f64]) -> Vec<f64> {
    let mut n = vec![0.0_f64; degree + 1];
    let mut left = vec![0.0_f64; degree + 1];
    let mut right = vec![0.0_f64; degree + 1];
    n[0] = 1.0;
    for j in 1..=degree {
        left[j] = u - knots[span + 1 - j];
        right[j] = knots[span + j] - u;
        let mut saved = 0.0_f64;
        for r in 0..j {
            let denom = right[r + 1] + left[j - r];
            let temp = if denom.abs() > 0.0 {
                n[r] / denom
            } else {
                0.0
            };
            n[r] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        n[j] = saved;
    }
    n
}

fn full_bspline_basis_row(n_ctrl: usize, degree: usize, u: f64, knots: &[f64]) -> Vec<f64> {
    let span = find_knot_span(n_ctrl, degree, u, knots);
    let local = eval_bspline_basis(span, u, degree, knots);
    let mut row = vec![0.0_f64; n_ctrl];
    for (j, &val) in local.iter().enumerate() {
        row[span - degree + j] = val;
    }
    row
}

/// Fit a clamped 1D B-spline curve with endpoints pinned exactly to `targets[0]` and
/// `targets[last]` so shared solid corners remain bitwise-identical.
fn fit_clamped_bspline_curve_pinned(
    params: &[f64],
    targets: &[Point3],
    n_ctrl: usize,
    degree: usize,
    knots: &[f64],
    lambda: f64,
) -> Result<Vec<Point3>, StepBrepRefusal> {
    let m = n_ctrl - 2;
    let p_start = targets[0];
    let p_end = *targets.last().expect("non-empty targets");
    let mut ata = vec![vec![0.0_f64; m]; m];
    let mut atb_x = vec![0.0_f64; m];
    let mut atb_y = vec![0.0_f64; m];
    let mut atb_z = vec![0.0_f64; m];

    for (&t, &pt) in params.iter().zip(targets.iter()) {
        let row = full_bspline_basis_row(n_ctrl, degree, t, knots);
        let rx = pt.x - row[0] * p_start.x - row[n_ctrl - 1] * p_end.x;
        let ry = pt.y - row[0] * p_start.y - row[n_ctrl - 1] * p_end.y;
        let rz = pt.z - row[0] * p_start.z - row[n_ctrl - 1] * p_end.z;
        for i in 0..m {
            let wi = row[i + 1];
            atb_x[i] += wi * rx;
            atb_y[i] += wi * ry;
            atb_z[i] += wi * rz;
            for j in 0..m {
                ata[i][j] += wi * row[j + 1];
            }
        }
    }

    // Second-difference smoothness regularization on interior curve control points.
    let lam = lambda.max(1e-10);
    for c in 1..(n_ctrl - 1) {
        let mut coeffs: Vec<(usize, f64)> = vec![(c - 1, -2.0)];
        let mut rx = 0.0_f64;
        let mut ry = 0.0_f64;
        let mut rz = 0.0_f64;
        for nbr in [c - 1, c + 1] {
            if nbr == 0 {
                rx -= p_start.x;
                ry -= p_start.y;
                rz -= p_start.z;
            } else if nbr + 1 == n_ctrl {
                rx -= p_end.x;
                ry -= p_end.y;
                rz -= p_end.z;
            } else {
                coeffs.push((nbr - 1, 1.0));
            }
        }
        for &(i, vi) in &coeffs {
            atb_x[i] += lam * vi * rx;
            atb_y[i] += lam * vi * ry;
            atb_z[i] += lam * vi * rz;
            for &(j, vj) in &coeffs {
                ata[i][j] += lam * vi * vj;
            }
        }
    }

    let sx = solve_linear_system(&ata, &atb_x)?;
    let sy = solve_linear_system(&ata, &atb_y)?;
    let sz = solve_linear_system(&ata, &atb_z)?;
    let mut cps = Vec::with_capacity(n_ctrl);
    cps.push(p_start);
    for i in 0..m {
        cps.push(Point3::new(sx[i], sy[i], sz[i]));
    }
    cps.push(p_end);
    Ok(cps)
}

/// Deterministic Gaussian elimination with partial pivoting for small dense systems.
fn solve_linear_system(a: &[Vec<f64>], b: &[f64]) -> Result<Vec<f64>, StepBrepRefusal> {
    let n = b.len();
    let mut mat: Vec<Vec<f64>> = a.to_vec();
    let mut rhs: Vec<f64> = b.to_vec();
    for col in 0..n {
        let mut piv = col;
        let mut max_val = mat[col][col].abs();
        for (r, row) in mat.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > max_val {
                max_val = v;
                piv = r;
            }
        }
        if !(max_val.is_finite() && max_val > 1e-18) {
            return Err(StepBrepRefusal::Refit {
                stage: "solve_linear_system",
                what: "singular B-spline least-squares normal matrix".to_string(),
            });
        }
        if piv != col {
            mat.swap(col, piv);
            rhs.swap(col, piv);
        }
        let diag = mat[col][col];
        let (head, tail) = mat.split_at_mut(col + 1);
        let piv_row = &head[col];
        let rhs_col = rhs[col];
        for (row, rhs_r) in tail.iter_mut().zip(&mut rhs[col + 1..]) {
            let factor = row[col] / diag;
            if factor == 0.0 {
                continue;
            }
            for (m, &p) in row[col..].iter_mut().zip(&piv_row[col..]) {
                *m -= factor * p;
            }
            *rhs_r -= factor * rhs_col;
        }
    }
    let mut x = vec![0.0_f64; n];
    for r in (0..n).rev() {
        let mut sum = rhs[r];
        for c in (r + 1)..n {
            sum -= mat[r][c] * x[c];
        }
        x[r] = sum / mat[r][r];
    }
    Ok(x)
}

fn expand_knots(
    mults: &[usize],
    knots: &[f64],
    instance_id: u64,
    source_fingerprint: u64,
) -> Result<Vec<f64>, StepBrepRefusal> {
    if mults.len() != knots.len() || mults.is_empty() {
        return Err(StepBrepRefusal::Entity {
            source_fingerprint,
            instance_id,
            relationship: "bspline.knots",
            what: "knot multiplicities and knot values length mismatch or empty".to_string(),
        });
    }
    let total: usize = mults.iter().copied().sum();
    if total > 100_000 {
        return Err(StepBrepRefusal::Resource {
            source_fingerprint,
            stage: "expand_knots",
            what: format!("expanded knot count {total} exceeds defensive ceiling"),
        });
    }
    let mut out = Vec::with_capacity(total);
    for (&m, &k) in mults.iter().zip(knots.iter()) {
        if m == 0 || !k.is_finite() {
            return Err(StepBrepRefusal::Entity {
                source_fingerprint,
                instance_id,
                relationship: "bspline.knots",
                what: "zero knot multiplicity or non-finite knot value".to_string(),
            });
        }
        for _ in 0..m {
            out.push(k);
        }
    }
    Ok(out)
}

fn compress_knots(knots: &[f64]) -> (Vec<usize>, Vec<f64>) {
    let mut mults = Vec::new();
    let mut vals: Vec<f64> = Vec::new();
    for &k in knots {
        if let Some(&last) = vals.last()
            && (k - last).abs() <= 1e-14
        {
            if let Some(m) = mults.last_mut() {
                *m += 1;
            }
        } else {
            vals.push(k);
            mults.push(1usize);
        }
    }
    (mults, vals)
}

/// Exact 2D loop triangulation supporting multiple outer loops and nested holes via
/// Eberly visibility-diagonal bridging + deterministic ear clipping.
#[allow(clippy::too_many_lines)]
fn triangulate_2d_loops<F>(
    positions: &[Point3],
    loops: &[Vec<u32>],
    project: &F,
    source_fingerprint: u64,
    cx: &Cx<'_>,
) -> Result<Vec<[u32; 3]>, StepBrepRefusal>
where
    F: Fn(u32) -> [f64; 2],
{
    let mut outers: Vec<(Vec<u32>, f64)> = Vec::new();
    let mut holes: Vec<(Vec<u32>, f64)> = Vec::new();
    for lp in loops {
        if lp.len() < 3 {
            continue;
        }
        let pts: Vec<[f64; 2]> = lp.iter().map(|&v| project(v)).collect();
        let area2 = signed_area_2d(&pts);
        if area2 > 0.0 {
            outers.push((lp.clone(), area2));
        } else if area2 < 0.0 {
            holes.push((lp.clone(), area2));
        }
    }
    if outers.is_empty() && !holes.is_empty() {
        // Handle STEP faces whose outer bound was authored with reversed loop orientation
        // (some CAD kernels store `FACE_BOUND(..., .F.)` on `same_sense = .F.` faces with
        // opposite loop winding): promote largest-magnitude loop to outer by reversing it.
        holes.sort_by(|a, b| a.1.total_cmp(&b.1)); // most negative = largest area first
        let (outer_rev, area_neg) = holes.remove(0);
        let outer: Vec<u32> = outer_rev.into_iter().rev().collect();
        outers.push((outer, -area_neg));
        // Remaining holes were inside the same face; ensure they stay CW (negative area).
    }
    if outers.is_empty() {
        return Ok(Vec::new());
    }

    let mut outer_holes: Vec<Vec<Vec<u32>>> = vec![Vec::new(); outers.len()];
    for (hole, _) in holes {
        let probe = project(hole[0]);
        let mut best: Option<(usize, f64)> = None;
        for (oi, (outer, area2)) in outers.iter().enumerate() {
            let outer_pts: Vec<[f64; 2]> = outer.iter().map(|&v| project(v)).collect();
            if point_in_polygon_2d(probe, &outer_pts) {
                match best {
                    None => best = Some((oi, *area2)),
                    Some((_, ba)) if *area2 < ba => best = Some((oi, *area2)),
                    _ => {}
                }
            }
        }
        let oi = best.map_or(0, |(idx, _)| idx);
        outer_holes[oi].push(hole);
    }

    let mut out_tris = Vec::new();
    for (oi, (outer, _)) in outers.into_iter().enumerate() {
        check_cx(cx, "triangulate_2d_loops")?;
        let assigned = &outer_holes[oi];
        if assigned.is_empty() {
            if let Ok(tris) = triangulate_polygon(positions, &outer)
                && tris
                    .iter()
                    .all(|&[a, b, c]| orient2d_f64(project(a), project(b), project(c)) > 0.0)
            {
                out_tris.extend(tris);
                continue;
            }
            out_tris.extend(ear_clip_2d(&outer, project, source_fingerprint, cx)?);
        } else {
            let merged = bridge_holes_2d(outer, assigned, project, source_fingerprint, cx)?;
            out_tris.extend(ear_clip_2d(&merged, project, source_fingerprint, cx)?);
        }
    }
    Ok(out_tris)
}

#[allow(clippy::too_many_lines)]
fn bridge_holes_2d<F>(
    mut outer: Vec<u32>,
    holes: &[Vec<u32>],
    project: &F,
    source_fingerprint: u64,
    cx: &Cx<'_>,
) -> Result<Vec<u32>, StepBrepRefusal>
where
    F: Fn(u32) -> [f64; 2],
{
    let mut order: Vec<(usize, usize, [f64; 2], u32)> = Vec::with_capacity(holes.len());
    for (hi, hole) in holes.iter().enumerate() {
        let mut best_idx = 0usize;
        let mut best_pt = project(hole[0]);
        let mut best_vid = hole[0];
        for (idx, &vid) in hole.iter().enumerate().skip(1) {
            let pt = project(vid);
            if pt[0]
                .total_cmp(&best_pt[0])
                .then_with(|| pt[1].total_cmp(&best_pt[1]))
                .then_with(|| best_vid.cmp(&vid))
                == std::cmp::Ordering::Greater
            {
                best_idx = idx;
                best_pt = pt;
                best_vid = vid;
            }
        }
        order.push((hi, best_idx, best_pt, best_vid));
    }
    order.sort_by(|a, b| {
        b.2[0]
            .total_cmp(&a.2[0])
            .then_with(|| b.2[1].total_cmp(&a.2[1]))
            .then_with(|| a.3.cmp(&b.3))
    });

    for (hi, m_idx, m_pt, m_vid) in order {
        check_cx(cx, "bridge_holes_2d")?;
        let hole = &holes[hi];
        let n = outer.len();
        let outer_pts: Vec<[f64; 2]> = outer.iter().map(|&v| project(v)).collect();

        let mut best_hit: Option<(f64, usize, bool)> = None;
        for i in 0..n {
            let j = (i + 1) % n;
            let a = outer_pts[i];
            let b = outer_pts[j];
            if (a[1] - m_pt[1]).abs() <= 1e-13 && a[0] >= m_pt[0] {
                let prev = outer_pts[(i + n - 1) % n];
                if in_cone_2d_inclusive(prev, a, b, m_pt) && (b[1] > m_pt[1] || prev[1] < m_pt[1]) {
                    let replace = match best_hit {
                        None => true,
                        Some((bu, _, _)) => a[0] < bu,
                    };
                    if replace {
                        best_hit = Some((a[0], i, true));
                    }
                }
            }
            if a[1] <= m_pt[1] && b[1] > m_pt[1] && orient2d_f64(a, b, m_pt) >= 0.0 {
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
        let Some((hit_u, hit_edge, direct)) = best_hit else {
            return Err(StepBrepRefusal::Geometry {
                source_fingerprint,
                stage: "bridge_holes_2d",
                what: "hole-bridging ray found no visible outer boundary edge".to_string(),
            });
        };

        let visible_slot = if direct {
            hit_edge
        } else {
            let j = (hit_edge + 1) % n;
            let p_slot = if outer_pts[hit_edge][0] >= outer_pts[j][0] {
                hit_edge
            } else {
                j
            };
            let p_pt = outer_pts[p_slot];
            let i_pt = [hit_u, m_pt[1]];
            let mut chosen = p_slot;
            let mut best_slope = f64::INFINITY;
            let mut best_d2 = f64::INFINITY;
            for r in 0..n {
                if r == p_slot || outer[r] == outer[p_slot] || outer[r] == m_vid {
                    continue;
                }
                let r_pt = outer_pts[r];
                let prev = outer_pts[(r + n - 1) % n];
                let next = outer_pts[(r + 1) % n];
                if orient2d_f64(prev, r_pt, next) > 0.0 {
                    continue;
                }
                if !in_cone_2d_inclusive(prev, r_pt, next, m_pt) {
                    continue;
                }
                if point_in_tri_2d_inclusive(r_pt, m_pt, i_pt, p_pt) {
                    let dx = r_pt[0] - m_pt[0];
                    let dy = (r_pt[1] - m_pt[1]).abs();
                    let slope = if dx > 0.0 { dy / dx } else { f64::INFINITY };
                    let d2 = dx * dx + dy * dy;
                    if slope < best_slope
                        || (slope.total_cmp(&best_slope) == std::cmp::Ordering::Equal
                            && d2 < best_d2)
                    {
                        best_slope = slope;
                        best_d2 = d2;
                        chosen = r;
                    }
                }
            }
            chosen
        };

        let mut merged = Vec::with_capacity(outer.len() + hole.len() + 2);
        merged.extend_from_slice(&outer[..=visible_slot]);
        let hm = hole.len();
        for off in 0..=hm {
            merged.push(hole[(m_idx + off) % hm]);
        }
        merged.push(outer[visible_slot]);
        if visible_slot + 1 < outer.len() {
            merged.extend_from_slice(&outer[visible_slot + 1..]);
        }
        outer = merged;
    }
    Ok(outer)
}

#[allow(clippy::too_many_lines)] // Exact 2D ear-clipping triangulator with degeneracy fallback.
fn ear_clip_2d<F>(
    polygon: &[u32],
    project: &F,
    source_fingerprint: u64,
    cx: &Cx<'_>,
) -> Result<Vec<[u32; 3]>, StepBrepRefusal>
where
    F: Fn(u32) -> [f64; 2],
{
    if polygon.len() < 3 {
        return Ok(Vec::new());
    }
    let mut rem_ids = polygon.to_vec();
    let mut rem_pts: Vec<[f64; 2]> = polygon.iter().map(|&v| project(v)).collect();
    let mut tris = Vec::with_capacity(polygon.len() - 2);

    while rem_ids.len() > 3 {
        check_cx(cx, "ear_clip_2d")?;
        // Collapse consecutive duplicates `[a, a]` left by bridge spike cancellation.
        let mut collapsed = false;
        let m_pre = rem_ids.len();
        for idx in 0..m_pre {
            let nxt = (idx + 1) % m_pre;
            if rem_ids[idx] == rem_ids[nxt] {
                rem_ids.remove(nxt);
                rem_pts.remove(nxt);
                collapsed = true;
                break;
            }
        }
        if collapsed {
            continue;
        }

        let m = rem_ids.len();
        let mut found: Option<(usize, [u32; 3])> = None;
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
            if orient2d_f64(pa, pb, pc) <= 0.0 {
                continue;
            }
            let pp = rem_pts[(prev_i + m - 1) % m];
            let nn = rem_pts[(next_i + 1) % m];
            if !in_cone_2d_inclusive(pp, pa, pb, pc) || !in_cone_2d_inclusive(pb, pc, nn, pa) {
                continue;
            }
            let mut blocked = false;
            for k in 0..m {
                if k == prev_i || k == idx || k == next_i {
                    continue;
                }
                let q = rem_ids[k];
                if q == a || q == b || q == c {
                    continue;
                }
                let pq = rem_pts[k];
                if (pq[0] - pa[0]).abs() + (pq[1] - pa[1]).abs() <= 1e-14
                    || (pq[0] - pb[0]).abs() + (pq[1] - pb[1]).abs() <= 1e-14
                    || (pq[0] - pc[0]).abs() + (pq[1] - pc[1]).abs() <= 1e-14
                {
                    continue;
                }
                if orient2d_f64(pa, pb, pq) >= 0.0
                    && orient2d_f64(pb, pc, pq) >= 0.0
                    && orient2d_f64(pc, pa, pq) >= 0.0
                {
                    blocked = true;
                    break;
                }
            }
            if !blocked {
                found = Some((idx, [a, b, c]));
                break;
            }
        }
        if let Some((at, tri)) = found {
            tris.push(tri);
            rem_ids.remove(at);
            rem_pts.remove(at);
        } else {
            let mut fixed = false;
            for idx in 0..m {
                let prev_i = (idx + m - 1) % m;
                let next_i = (idx + 1) % m;
                if rem_ids[prev_i] == rem_ids[next_i] {
                    rem_ids.remove(idx);
                    rem_pts.remove(idx);
                    fixed = true;
                    break;
                }
            }
            if !fixed {
                // Stitch zero-area collinear boundary vertex without breaking manifoldness.
                for idx in 0..m {
                    let prev_i = (idx + m - 1) % m;
                    let next_i = (idx + 1) % m;
                    let a = rem_ids[prev_i];
                    let b = rem_ids[idx];
                    let c = rem_ids[next_i];
                    if a != b
                        && b != c
                        && c != a
                        && orient2d_f64(rem_pts[prev_i], rem_pts[idx], rem_pts[next_i]).abs()
                            <= 1e-14
                    {
                        tris.push([a, b, c]);
                        rem_ids.remove(idx);
                        rem_pts.remove(idx);
                        fixed = true;
                        break;
                    }
                }
            }
            if !fixed {
                return Err(StepBrepRefusal::Geometry {
                    source_fingerprint,
                    stage: "ear_clip_2d",
                    what: "no valid ear found in 2D trimmed face loop".to_string(),
                });
            }
        }
    }

    if rem_ids.len() == 3 {
        let [a, b, c] = [rem_ids[0], rem_ids[1], rem_ids[2]];
        if a != b && b != c && c != a && orient2d_f64(rem_pts[0], rem_pts[1], rem_pts[2]) >= 0.0 {
            tris.push([a, b, c]);
        }
    }
    Ok(tris)
}

#[inline]
fn orient2d_f64(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn signed_area_2d(pts: &[[f64; 2]]) -> f64 {
    let n = pts.len();
    let mut sum = 0.0_f64;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        sum += a[0] * b[1] - a[1] * b[0];
    }
    sum
}

fn point_in_polygon_2d(p: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let n = poly.len();
    let mut winding = 0i32;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        if a[1] <= p[1] {
            if b[1] > p[1] && orient2d_f64(a, b, p) > 0.0 {
                winding += 1;
            }
        } else if b[1] <= p[1] && orient2d_f64(a, b, p) < 0.0 {
            winding -= 1;
        }
    }
    winding != 0
}

fn point_in_tri_2d_inclusive(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    let o = orient2d_f64(a, b, c);
    if o > 0.0 {
        orient2d_f64(a, b, p) >= 0.0 && orient2d_f64(b, c, p) >= 0.0 && orient2d_f64(c, a, p) >= 0.0
    } else if o < 0.0 {
        orient2d_f64(a, b, p) <= 0.0 && orient2d_f64(b, c, p) <= 0.0 && orient2d_f64(c, a, p) <= 0.0
    } else {
        false
    }
}

fn is_reflex_2d(prev: [f64; 2], v: [f64; 2], next: [f64; 2]) -> bool {
    let o = orient2d_f64(prev, v, next);
    if o < 0.0 {
        true
    } else if o > 0.0 {
        false
    } else {
        let d1 = [v[0] - prev[0], v[1] - prev[1]];
        let d2 = [next[0] - v[0], next[1] - v[1]];
        d1[0] * d2[0] + d1[1] * d2[1] < 0.0
    }
}

fn in_cone_2d_inclusive(prev: [f64; 2], v: [f64; 2], next: [f64; 2], target: [f64; 2]) -> bool {
    if is_reflex_2d(prev, v, next) {
        !(orient2d_f64(prev, v, target) < 0.0 && orient2d_f64(v, next, target) < 0.0)
    } else {
        orient2d_f64(prev, v, target) >= 0.0 && orient2d_f64(v, next, target) >= 0.0
    }
}

fn angle_in_frame(p: Point3, center: Point3, x_dir: Vec3, y_dir: Vec3) -> f64 {
    let d = p.delta_from(center);
    det::atan2(d.dot(y_dir), d.dot(x_dir))
}

fn ellipse_angle_in_frame(
    p: Point3,
    center: Point3,
    x_dir: Vec3,
    y_dir: Vec3,
    a: f64,
    b: f64,
) -> f64 {
    let d = p.delta_from(center);
    det::atan2(d.dot(y_dir) / b.max(1e-12), d.dot(x_dir) / a.max(1e-12))
}

fn arc_sweep(theta_start: f64, theta_end: f64, same_sense: bool) -> f64 {
    let mut delta = theta_end - theta_start;
    if same_sense {
        while delta <= 1e-12 {
            delta += TAU;
        }
        while delta > TAU + 1e-12 {
            delta -= TAU;
        }
    } else {
        while delta >= -1e-12 {
            delta -= TAU;
        }
        while delta < -TAU - 1e-12 {
            delta += TAU;
        }
    }
    delta
}

fn unwrap_angle(angle: f64, reference: f64) -> f64 {
    let mut a = angle;
    while a - reference > PI {
        a -= TAU;
    }
    while a - reference < -PI {
        a += TAU;
    }
    a
}

fn compact_mesh(positions: &[Point3], triangles: &[[u32; 3]]) -> (Vec<Point3>, Vec<[u32; 3]>) {
    let mut remap = vec![u32::MAX; positions.len()];
    let mut out_pos = Vec::new();
    let mut out_tris = Vec::with_capacity(triangles.len());
    for &[a, b, c] in triangles {
        if a == b || b == c || c == a {
            continue;
        }
        let mut tri = [a, b, c];
        for vi in &mut tri {
            let old = *vi as usize;
            let new_id = if remap[old] == u32::MAX {
                let id = out_pos.len() as u32;
                out_pos.push(positions[old]);
                remap[old] = id;
                id
            } else {
                remap[old]
            };
            *vi = new_id;
        }
        out_tris.push(tri);
    }
    (out_pos, out_tris)
}

fn soup_metrics(soup: &Soup) -> (f64, f64, Aabb) {
    let mut min = Point3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut max = Point3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for &p in &soup.positions {
        min.x = min.x.min(p.x);
        min.y = min.y.min(p.y);
        min.z = min.z.min(p.z);
        max.x = max.x.max(p.x);
        max.y = max.y.max(p.y);
        max.z = max.z.max(p.z);
    }
    let anchor = if soup.positions.is_empty() {
        Point3::new(0.0, 0.0, 0.0)
    } else {
        min
    };
    let mut vol6 = 0.0_f64;
    let mut area2 = 0.0_f64;
    for &[ia, ib, ic] in &soup.triangles {
        let a = soup.positions[ia as usize].delta_from(anchor);
        let b = soup.positions[ib as usize].delta_from(anchor);
        let c = soup.positions[ic as usize].delta_from(anchor);
        vol6 += a.dot(cross(b, c));
        let n = cross(vec_sub(b, a), vec_sub(c, a));
        area2 += det::sqrt(n.dot(n));
    }
    (vol6 / 6.0, 0.5 * area2, Aabb { min, max })
}

fn compute_mesh_topology(soup: &Soup) -> (bool, i64, [usize; 3]) {
    let v = soup.positions.len();
    let f = soup.triangles.len();
    let mut edges: BTreeSet<(u32, u32)> = BTreeSet::new();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); v];
    for &[a, b, c] in &soup.triangles {
        for (u, w) in [(a, b), (b, c), (c, a)] {
            edges.insert((u.min(w), u.max(w)));
            adj[u as usize].push(w as usize);
            adj[w as usize].push(u as usize);
        }
    }
    // Count connected components `b0`.
    let mut seen = vec![false; v];
    let mut b0 = 0usize;
    let mut q = VecDeque::new();
    for start in 0..v {
        if seen[start] || adj[start].is_empty() {
            continue;
        }
        b0 += 1;
        seen[start] = true;
        q.push_back(start);
        while let Some(u) = q.pop_front() {
            for &w in &adj[u] {
                if !seen[w] {
                    seen[w] = true;
                    q.push_back(w);
                }
            }
        }
    }

    let halfedge_ok = HalfEdgeMesh::from_triangles(soup.positions.clone(), &soup.triangles)
        .is_ok_and(|he| he.check_invariants().is_none());
    let chi = v as i64 - edges.len() as i64 + f as i64;
    let b2 = if halfedge_ok { b0 } else { 0 };
    let b1 = if halfedge_ok {
        (2 * b0 as i64 - chi).max(0) as usize
    } else {
        0
    };
    (halfedge_ok, chi, [b0, b1, b2])
}

fn hash_soup_blake3(soup: &Soup) -> [u8; 32] {
    let mut buf = Vec::with_capacity(16 + soup.positions.len() * 24 + soup.triangles.len() * 12);
    buf.extend_from_slice(&(soup.positions.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(soup.triangles.len() as u64).to_le_bytes());
    for &p in &soup.positions {
        buf.extend_from_slice(&p.x.to_bits().to_le_bytes());
        buf.extend_from_slice(&p.y.to_bits().to_le_bytes());
        buf.extend_from_slice(&p.z.to_bits().to_le_bytes());
    }
    for &[a, b, c] in &soup.triangles {
        buf.extend_from_slice(&a.to_le_bytes());
        buf.extend_from_slice(&b.to_le_bytes());
        buf.extend_from_slice(&c.to_le_bytes());
    }
    *hash_bytes(&buf).as_bytes()
}

fn point_is_finite(p: Point3) -> bool {
    p.x.is_finite() && p.y.is_finite() && p.z.is_finite()
}

fn vec_add(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(a.x + b.x, a.y + b.y, a.z + b.z)
}

fn vec_sub(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(a.x - b.x, a.y - b.y, a.z - b.z)
}

fn cross(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )
}

fn unit_vec(v: Vec3) -> Vec3 {
    let n = det::sqrt(v.dot(v));
    if n > 0.0 {
        v.scale(1.0 / n)
    } else {
        Vec3::new(1.0, 0.0, 0.0)
    }
}

fn normalize_vec(
    v: Vec3,
    instance_id: u64,
    relationship: &'static str,
    source_fingerprint: u64,
) -> Result<Vec3, StepBrepRefusal> {
    if !(v.x.is_finite() && v.y.is_finite() && v.z.is_finite()) {
        return Err(StepBrepRefusal::Entity {
            source_fingerprint,
            instance_id,
            relationship,
            what: "vector contains non-finite component".to_string(),
        });
    }
    let n2 = v.dot(v);
    if !(n2.is_finite() && n2 > 0.0) {
        return Err(StepBrepRefusal::Entity {
            source_fingerprint,
            instance_id,
            relationship,
            what: "vector has zero length".to_string(),
        });
    }
    Ok(v.scale(1.0 / det::sqrt(n2)))
}

fn complete_orthonormal_frame(z_dir: Vec3, x_cand: Option<Vec3>) -> (Vec3, Vec3) {
    let x_raw = if let Some(xc) = x_cand {
        let proj = vec_sub(xc, z_dir.scale(xc.dot(z_dir)));
        if proj.dot(proj) > 1e-12 {
            proj
        } else {
            fallback_perp(z_dir)
        }
    } else {
        fallback_perp(z_dir)
    };
    let x_dir = unit_vec(x_raw);
    let y_dir = unit_vec(cross(z_dir, x_dir));
    (x_dir, y_dir)
}

/// The first axis of a frame that states only its z axis: x, turned into the plane, or y where z runs along x
/// (ISO 10303-42, `first_proj_axis`). A part that an assembly places by such a frame stands turned with any other choice.
fn fallback_perp(z_dir: Vec3) -> Vec3 {
    let in_plane = |axis: Vec3| vec_sub(axis, z_dir.scale(axis.dot(z_dir)));
    let x = in_plane(Vec3::new(1.0, 0.0, 0.0));
    if x.dot(x) > 1e-12 {
        x
    } else {
        in_plane(Vec3::new(0.0, 1.0, 0.0))
    }
}

// ---------------------------------------------------------------------------
// STEP Parameter Extraction & Formatting Helpers
// ---------------------------------------------------------------------------

fn get_inst<'a>(
    by_id: &'a BTreeMap<u64, &'a StepInstance>,
    id: u64,
    relationship: &'static str,
    source_fingerprint: u64,
) -> Result<&'a StepInstance, StepBrepRefusal> {
    by_id.get(&id).copied().ok_or_else(|| StepBrepRefusal::Entity {
        source_fingerprint,
        instance_id: id,
        relationship,
        what: format!("referenced STEP instance #{id} does not exist"),
    })
}

fn find_component<'a>(
    inst: &'a StepInstance,
    name: &str,
    relationship: &'static str,
    source_fingerprint: u64,
) -> Result<&'a StepEntity, StepBrepRefusal> {
    inst.components
        .iter()
        .find(|c| c.name.eq_ignore_ascii_case(name))
        .ok_or_else(|| StepBrepRefusal::Entity {
            source_fingerprint,
            instance_id: inst.id,
            relationship,
            what: format!("expected STEP entity component {name}"),
        })
}

fn expect_ref(
    params: &[StepValue],
    idx: usize,
    instance_id: u64,
    relationship: &'static str,
    source_fingerprint: u64,
) -> Result<u64, StepBrepRefusal> {
    match params.get(idx) {
        Some(StepValue::Reference(r)) => Ok(*r),
        other => Err(StepBrepRefusal::Entity {
            source_fingerprint,
            instance_id,
            relationship,
            what: format!("expected entity reference at param {idx}, got {other:?}"),
        }),
    }
}

fn expect_bool(
    params: &[StepValue],
    idx: usize,
    instance_id: u64,
    relationship: &'static str,
    source_fingerprint: u64,
) -> Result<bool, StepBrepRefusal> {
    match params.get(idx) {
        Some(StepValue::Enumeration(e)) if e.eq_ignore_ascii_case("T") => Ok(true),
        Some(StepValue::Enumeration(e)) if e.eq_ignore_ascii_case("F") => Ok(false),
        other => Err(StepBrepRefusal::Entity {
            source_fingerprint,
            instance_id,
            relationship,
            what: format!("expected boolean .T./.F. at param {idx}, got {other:?}"),
        }),
    }
}

/// A `LOGICAL`: `None` where the file leaves it open with `.U.`.
fn expect_logical(
    params: &[StepValue],
    idx: usize,
    instance_id: u64,
    relationship: &'static str,
    source_fingerprint: u64,
) -> Result<Option<bool>, StepBrepRefusal> {
    match params.get(idx) {
        Some(StepValue::Enumeration(e)) if e.eq_ignore_ascii_case("U") => Ok(None),
        _ => expect_bool(params, idx, instance_id, relationship, source_fingerprint).map(Some),
    }
}

fn expect_f64(
    params: &[StepValue],
    idx: usize,
    instance_id: u64,
    relationship: &'static str,
    source_fingerprint: u64,
) -> Result<f64, StepBrepRefusal> {
    match params.get(idx) {
        Some(StepValue::Number(s)) => s.parse::<f64>().map_err(|_| StepBrepRefusal::Entity {
            source_fingerprint,
            instance_id,
            relationship,
            what: format!("invalid numeric literal {s:?}"),
        }),
        other => Err(StepBrepRefusal::Entity {
            source_fingerprint,
            instance_id,
            relationship,
            what: format!("expected numeric literal at param {idx}, got {other:?}"),
        }),
    }
}

fn expect_usize(
    params: &[StepValue],
    idx: usize,
    instance_id: u64,
    relationship: &'static str,
    source_fingerprint: u64,
) -> Result<usize, StepBrepRefusal> {
    match params.get(idx) {
        Some(StepValue::Number(s)) => s.parse::<usize>().map_err(|_| StepBrepRefusal::Entity {
            source_fingerprint,
            instance_id,
            relationship,
            what: format!("invalid integer literal {s:?}"),
        }),
        other => Err(StepBrepRefusal::Entity {
            source_fingerprint,
            instance_id,
            relationship,
            what: format!("expected integer literal at param {idx}, got {other:?}"),
        }),
    }
}

fn expect_ref_list(
    params: &[StepValue],
    idx: usize,
    instance_id: u64,
    relationship: &'static str,
    source_fingerprint: u64,
) -> Result<Vec<u64>, StepBrepRefusal> {
    let Some(StepValue::Aggregate(items)) = params.get(idx) else {
        return Err(StepBrepRefusal::Entity {
            source_fingerprint,
            instance_id,
            relationship,
            what: format!("expected reference aggregate at param {idx}"),
        });
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        if let StepValue::Reference(r) = item {
            out.push(*r);
        } else {
            return Err(StepBrepRefusal::Entity {
                source_fingerprint,
                instance_id,
                relationship,
                what: format!("non-reference item {item:?} in reference aggregate"),
            });
        }
    }
    Ok(out)
}

fn expect_ref_grid(
    params: &[StepValue],
    idx: usize,
    instance_id: u64,
    relationship: &'static str,
    source_fingerprint: u64,
) -> Result<Vec<Vec<u64>>, StepBrepRefusal> {
    let Some(StepValue::Aggregate(rows)) = params.get(idx) else {
        return Err(StepBrepRefusal::Entity {
            source_fingerprint,
            instance_id,
            relationship,
            what: format!("expected 2D reference aggregate at param {idx}"),
        });
    };
    let mut grid = Vec::with_capacity(rows.len());
    for row in rows {
        let StepValue::Aggregate(items) = row else {
            return Err(StepBrepRefusal::Entity {
                source_fingerprint,
                instance_id,
                relationship,
                what: "expected row aggregate in 2D reference grid".to_string(),
            });
        };
        let mut r = Vec::with_capacity(items.len());
        for item in items {
            if let StepValue::Reference(id) = item {
                r.push(*id);
            } else {
                return Err(StepBrepRefusal::Entity {
                    source_fingerprint,
                    instance_id,
                    relationship,
                    what: format!("non-reference item {item:?} in 2D reference grid"),
                });
            }
        }
        grid.push(r);
    }
    Ok(grid)
}

fn expect_f64_list(
    params: &[StepValue],
    idx: usize,
    instance_id: u64,
    relationship: &'static str,
    source_fingerprint: u64,
) -> Result<Vec<f64>, StepBrepRefusal> {
    let Some(StepValue::Aggregate(items)) = params.get(idx) else {
        return Err(StepBrepRefusal::Entity {
            source_fingerprint,
            instance_id,
            relationship,
            what: format!("expected numeric aggregate at param {idx}"),
        });
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let StepValue::Number(s) = item else {
            return Err(StepBrepRefusal::Entity {
                source_fingerprint,
                instance_id,
                relationship,
                what: format!("non-numeric item {item:?} in numeric aggregate"),
            });
        };
        let val = s.parse::<f64>().map_err(|_| StepBrepRefusal::Entity {
            source_fingerprint,
            instance_id,
            relationship,
            what: format!("invalid float literal {s:?}"),
        })?;
        out.push(val);
    }
    Ok(out)
}

fn expect_f64_grid(
    params: &[StepValue],
    idx: usize,
    instance_id: u64,
    relationship: &'static str,
    source_fingerprint: u64,
) -> Result<Vec<Vec<f64>>, StepBrepRefusal> {
    let Some(StepValue::Aggregate(rows)) = params.get(idx) else {
        return Err(StepBrepRefusal::Entity {
            source_fingerprint,
            instance_id,
            relationship,
            what: format!("expected 2D numeric aggregate at param {idx}"),
        });
    };
    let mut grid = Vec::with_capacity(rows.len());
    for row in rows {
        let StepValue::Aggregate(items) = row else {
            return Err(StepBrepRefusal::Entity {
                source_fingerprint,
                instance_id,
                relationship,
                what: "expected row aggregate in 2D numeric grid".to_string(),
            });
        };
        let mut r = Vec::with_capacity(items.len());
        for item in items {
            let StepValue::Number(s) = item else {
                return Err(StepBrepRefusal::Entity {
                    source_fingerprint,
                    instance_id,
                    relationship,
                    what: format!("non-numeric item {item:?} in 2D numeric grid"),
                });
            };
            let val = s.parse::<f64>().map_err(|_| StepBrepRefusal::Entity {
                source_fingerprint,
                instance_id,
                relationship,
                what: format!("invalid float literal {s:?}"),
            })?;
            r.push(val);
        }
        grid.push(r);
    }
    Ok(grid)
}

fn expect_usize_list(
    params: &[StepValue],
    idx: usize,
    instance_id: u64,
    relationship: &'static str,
    source_fingerprint: u64,
) -> Result<Vec<usize>, StepBrepRefusal> {
    let Some(StepValue::Aggregate(items)) = params.get(idx) else {
        return Err(StepBrepRefusal::Entity {
            source_fingerprint,
            instance_id,
            relationship,
            what: format!("expected integer aggregate at param {idx}"),
        });
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let StepValue::Number(s) = item else {
            return Err(StepBrepRefusal::Entity {
                source_fingerprint,
                instance_id,
                relationship,
                what: format!("non-integer item {item:?} in integer aggregate"),
            });
        };
        let val = s.parse::<usize>().map_err(|_| StepBrepRefusal::Entity {
            source_fingerprint,
            instance_id,
            relationship,
            what: format!("invalid integer literal {s:?}"),
        })?;
        out.push(val);
    }
    Ok(out)
}

fn step_bool(v: bool) -> StepValue {
    StepValue::Enumeration(if v { "T" } else { "F" }.to_string())
}

fn step_real(v: f64) -> StepValue {
    let clean = if v == 0.0 { 0.0 } else { v };
    let mut s = String::new();
    let _ = write!(s, "{clean:.15E}");
    StepValue::Number(s)
}
