//! End-to-end certified least-weight planar truss synthesis study.
//!
//! Connects the crate's ground-structure generator, plastic-design LP,
//! outward-verified interval optimality certificate, catalog/Euler sizing, and
//! compatible elastic re-analysis into one deterministic pipeline supporting:
//! - single-load and multi-load plastic layout optimization;
//! - Gilbert–Tyas member adding for large candidate grids;
//! - outward-verified interval lower bounds on minimum ideal truss weight over
//!   every truss on the grid (checked with [`fs_ivl::Interval`]);
//! - catalog section sizing with Euler buckling floors and iterative elastic
//!   bar enlargement so every surviving member satisfies elastic stress and
//!   buckling limits across all load cases;
//! - cut-list generation and self-contained SVG engineering drawing export.
//!
//! The proven optimality floor covers the ideal plastic truss on the declared
//! grid and does not cover Euler buckling or discrete catalog snapping; all
//! three weights (ideal plastic, proven floor, elastic-verified catalog) are
//! kept distinct in every report.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt::Write as _;

use fs_blake3::Blake3;
use fs_exec::Cx;
use fs_ivl::Interval;

use crate::certificate::{
    LayoutCertificateError, LayoutCertificateLimits, LayoutCertificateProblem,
    LayoutCertificateStatus, LayoutOptimalityCertificate,
};
use crate::elastic::{self, ElasticControls, ElasticError, ElasticResponse};
use crate::ground::{GroundLimits, GroundRules, GroundStructure, TrussConstructionError};
use crate::lp::{LayoutCase, LayoutLimits, LayoutLp, PdhgError, PdhgSettings};
use crate::sizing::{HomotheticSection, SectionFamily, SizedMember};

const POLL_STRIDE: usize = 256;
const DUAL_CERT_DOMAIN: &str = "frankensim.fs-truss.multi-load-dual-certificate.v1";

/// Planar design domain outline from which grid nodes and candidate bars are built.
#[derive(Debug, Clone, PartialEq)]
pub enum TrussOutline {
    /// Axis-aligned rectangle `[0, width_m] x [0, height_m]`.
    Rectangle {
        /// Horizontal extent [m].
        width_m: f64,
        /// Vertical extent [m].
        height_m: f64,
    },
    /// Simple closed polygon (vertices in order; last connects to first).
    Polygon {
        /// Polygon boundary vertices `[x, y]` in meters.
        vertices: Vec<[f64; 2]>,
    },
}

/// One named applied nodal load case (global `[Fx, Fy]` in newtons per node).
#[derive(Debug, Clone, PartialEq)]
pub struct NamedLoadCase {
    /// Human-readable load case identifier (e.g. `"dead-plus-live"`).
    pub name: String,
    /// Per-node applied external forces `[Fx, Fy]` [N], length = `ground.nodes().len()`.
    pub loads: Vec<[f64; 2]>,
}

/// One discrete standard catalogue cross-section.
#[derive(Debug, Clone, PartialEq)]
pub struct CatalogSection {
    /// Section designation (e.g. `"HSS-40x3"` or `"bar-500mm2"`).
    pub name: String,
    /// Cross-sectional material area [m²].
    pub area_m2: f64,
}

/// Complete specification for a certified least-weight truss study.
pub struct TrussStudySpec {
    /// Ground structure (nodes and candidate bars on the design grid).
    pub ground: GroundStructure,
    /// Representative grid spacing [m] (for reporting and member-adding seeding).
    pub grid_spacing_m: f64,
    /// Per-node support flags `[fix_x, fix_y]`, length = `ground.nodes().len()`.
    pub supports: Vec<[bool; 2]>,
    /// One or more applied load cases sharing the same support set.
    pub load_cases: Vec<NamedLoadCase>,
    /// Material density [kg/m³].
    pub density_kg_m3: f64,
    /// Axial Young's modulus [Pa].
    pub youngs_pa: f64,
    /// Allowable tensile stress [Pa].
    pub tensile_limit_pa: f64,
    /// Allowable compressive stress magnitude [Pa].
    pub compressive_limit_pa: f64,
    /// Admitted homothetic cross-section family for Euler buckling checks.
    pub section: HomotheticSection,
    /// Euler effective-length factor `K` (`1.0` for pinned ends).
    pub buckling_length_factor: f64,
    /// Standard discrete catalogue sections sorted by ascending `area_m2`.
    pub catalog: Vec<CatalogSection>,
    /// Relative force/area threshold below which candidate bars are pruned.
    pub prune_frac: f64,
    /// PDHG solver settings.
    pub pdhg_settings: PdhgSettings,
    /// Bounds for the single-load full primal+dual certificate path.
    pub certificate_limits: LayoutCertificateLimits,
    /// Candidate member count above which Gilbert–Tyas member adding is used.
    pub member_adding_threshold: usize,
    /// Maximum outer Gilbert–Tyas member-adding rounds.
    pub max_member_adding_rounds: usize,
    /// Maximum iterative elastic enlargement passes after catalog sizing.
    pub max_elastic_resize_iters: usize,
    /// Controls for compatible elastic re-analysis.
    pub elastic_controls: ElasticControls,
}

/// Structured error from truss study setup, solving, certification, or elastic checking.
#[derive(Debug)]
pub enum TrussStudyError {
    /// Invalid study specification or geometry admission failure.
    InvalidInput(String),
    /// Ground-structure or LP construction error.
    Construction(TrussConstructionError),
    /// PDHG solver failure.
    Pdhg(PdhgError),
    /// Certificate kernel hard error (cancellation, malformed input).
    Certificate(LayoutCertificateError),
    /// Elastic re-analysis failed (e.g. unstable mechanism after pruning).
    Elastic(ElasticError),
    /// Largest catalogue section cannot satisfy elastic stress/buckling limits.
    CatalogExhausted {
        /// Member index in the ground structure.
        member_index: usize,
        /// Required area [m²].
        required_area_m2: f64,
        /// Largest available catalogue area [m²].
        max_catalog_area_m2: f64,
    },
    /// Elastic enlargement loop did not converge within the iteration limit.
    ElasticResizeDidNotConverge {
        /// Iterations executed.
        iterations: usize,
        /// Peak utilization observed at termination.
        max_utilization: f64,
    },
}

impl core::fmt::Display for TrussStudyError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "truss study invalid input: {msg}"),
            Self::Construction(e) => write!(f, "truss study construction: {e}"),
            Self::Pdhg(e) => write!(f, "truss study PDHG: {e}"),
            Self::Certificate(e) => write!(f, "truss study certificate: {e}"),
            Self::Elastic(e) => write!(f, "truss study elastic check: {e}"),
            Self::CatalogExhausted {
                member_index,
                required_area_m2,
                max_catalog_area_m2,
            } => write!(
                f,
                "truss study catalog exhausted on member {member_index}: requires {required_area_m2:.6e} m^2 > max catalog {max_catalog_area_m2:.6e} m^2"
            ),
            Self::ElasticResizeDidNotConverge {
                iterations,
                max_utilization,
            } => write!(
                f,
                "truss study elastic resize did not converge after {iterations} passes (max utilization {max_utilization:.4})"
            ),
        }
    }
}

impl std::error::Error for TrussStudyError {}

impl From<TrussConstructionError> for TrussStudyError {
    fn from(value: TrussConstructionError) -> Self {
        Self::Construction(value)
    }
}

impl From<PdhgError> for TrussStudyError {
    fn from(value: PdhgError) -> Self {
        Self::Pdhg(value)
    }
}

impl From<LayoutCertificateError> for TrussStudyError {
    fn from(value: LayoutCertificateError) -> Self {
        Self::Certificate(value)
    }
}

impl From<ElasticError> for TrussStudyError {
    fn from(value: ElasticError) -> Self {
        Self::Elastic(value)
    }
}

/// Outward-verified dual optimality witness over the full ground structure.
#[derive(Debug, Clone)]
pub struct DualFloorCertificate {
    /// Scaled virtual displacement fields `w[load_case][2*node + comp]` [m/N * m = m²/N or m/Pa],
    /// strictly zero on supported coordinates.
    pub scaled_dual_displacements: Vec<Vec<f64>>,
    /// Outward-rounded dual lower bound on minimum ideal truss volume [m³].
    pub volume_floor_m3: f64,
    /// Outward-rounded dual lower bound on minimum ideal truss mass [kg].
    pub mass_floor_kg: f64,
    /// Maximum interval upper bound of `S_i(w) / l_i` across all candidate bars (`<= 1.0`).
    pub max_dual_ratio_hi: f64,
    /// Optional outward-verified primal upper bound on mass [kg] (populated when the
    /// single-load Neumann primal repair succeeds).
    pub mass_ceiling_kg: Option<f64>,
    /// BLAKE3 digest binding problem, scaled duals, and bounds.
    pub digest_hex: String,
    /// Retained single-load full primal+dual certificate when available.
    pub single_load_certificate: Option<LayoutOptimalityCertificate>,
}

/// Status of the optimality proof on the declared ground structure.
#[derive(Debug, Clone)]
pub enum OptimalityProofStatus {
    /// Outward interval arithmetic proved every feasible ideal truss on the grid
    /// weighs at least `cert.mass_floor_kg`.
    Proven(Box<DualFloorCertificate>),
    /// Proof could not be established; solver reports the design honestly without a floor.
    Unproven {
        /// Plain explanation of why no proof was produced.
        reason: String,
    },
}

/// One surviving sized bar after elastic verification.
#[derive(Debug, Clone, PartialEq)]
pub struct StudyMember {
    /// Ground-structure member index.
    pub member_index: usize,
    /// Endpoint node indices `(a, b)`.
    pub ends: (usize, usize),
    /// Physical center-to-center length [m].
    pub length_m: f64,
    /// Ideal plastic continuous area [m²].
    pub ideal_area_m2: f64,
    /// Catalog area after plastic sizing + Euler buckling [m²].
    pub plastic_catalog_area_m2: f64,
    /// Final catalog area after elastic re-analysis + enlargement [m²].
    pub elastic_catalog_area_m2: f64,
    /// Final catalogue section name.
    pub section_name: String,
    /// Final member mass [kg].
    pub mass_kg: f64,
    /// Elastic axial force per load case [N] (positive = tension).
    pub elastic_forces_n: Vec<f64>,
    /// Elastic axial stress per load case [Pa].
    pub elastic_stresses_pa: Vec<f64>,
    /// Peak axial stress utilization across all load cases (`<= 1.0`).
    pub max_stress_utilization: f64,
    /// Peak Euler buckling utilization across all load cases (`<= 1.0`, `0.0` if never compressed).
    pub max_buckling_utilization: f64,
}

/// One grouped cut-list row for fabrication.
#[derive(Debug, Clone, PartialEq)]
pub struct CutListEntry {
    /// Catalogue section name.
    pub section_name: String,
    /// Section area [m²].
    pub area_m2: f64,
    /// Cut length [m] (grouped to nearest 0.1 mm).
    pub length_m: f64,
    /// Quantity of identical bars.
    pub quantity: usize,
    /// Mass of one bar [kg].
    pub unit_mass_kg: f64,
    /// Total mass of this cut-list line [kg].
    pub subtotal_mass_kg: f64,
}

/// Complete certified truss synthesis report.
#[derive(Debug, Clone)]
pub struct TrussStudyReport {
    /// Number of nodes on the design grid.
    pub node_count: usize,
    /// Total candidate bars on the full ground structure.
    pub candidate_bar_count: usize,
    /// Active bars in the final LP solve (`== candidate_bar_count` unless member adding ran).
    pub active_bar_count: usize,
    /// Outer Gilbert–Tyas member-adding rounds executed (`0` when solved directly).
    pub member_adding_rounds: usize,
    /// Total PDHG iterations accumulated across all LP solves.
    pub pdhg_iterations: usize,
    /// Worst relative plastic nodal equilibrium residual across load cases.
    pub plastic_eq_residual: f64,
    /// Ideal continuous plastic truss volume [m³].
    pub ideal_volume_m3: f64,
    /// Numerical continuous-area mass [kg]. Residual equilibrium error can
    /// put this estimate on either side of the optimum.
    pub ideal_mass_kg: f64,
    /// Outward-verified optimality floor over all ideal trusses on the grid.
    pub proof: OptimalityProofStatus,
    /// Outward upper bound on 100 × (ceiling − floor) / ceiling, when both exist.
    pub optimality_gap_pct: Option<f64>,
    /// Catalog-sized mass before elastic re-analysis [kg].
    pub plastic_sized_mass_kg: f64,
    /// Final catalog-sized mass after elastic stress and Euler buckling pass [kg].
    pub elastic_sized_mass_kg: f64,
    /// Additional mass required by elastic load redistribution [kg] (`>= 0`).
    pub elastic_redistribution_mass_kg: f64,
    /// Number of elastic enlargement iterations required (`0` if plastic sizing passed directly).
    pub elastic_resize_iterations: usize,
    /// Peak elastic stress utilization across all surviving bars and load cases.
    pub max_elastic_stress_utilization: f64,
    /// Peak Euler buckling utilization across all surviving bars and load cases.
    pub max_elastic_buckling_utilization: f64,
    /// Surviving sized members (in ascending ground-member order).
    pub members: Vec<StudyMember>,
    /// Compatible elastic response per load case on the final sized truss.
    pub elastic_responses: Vec<ElasticResponse>,
    /// Grouped fabrication cut list.
    pub cut_list: Vec<CutListEntry>,
    /// Grid spacing [m].
    pub grid_spacing_m: f64,
    /// Section family description.
    pub section_family_name: String,
}

impl TrussStudyReport {
    /// Outward-verified mass lower bound [kg], if proven.
    #[must_use]
    pub fn proven_floor_kg(&self) -> Option<f64> {
        match &self.proof {
            OptimalityProofStatus::Proven(c) => Some(c.mass_floor_kg),
            OptimalityProofStatus::Unproven { .. } => None,
        }
    }

    /// Upper bound from an equilibrium repair over the original free loads.
    #[must_use]
    pub fn proven_ceiling_kg(&self) -> Option<f64> {
        match &self.proof {
            OptimalityProofStatus::Proven(c) => c.mass_ceiling_kg,
            OptimalityProofStatus::Unproven { .. } => None,
        }
    }

    /// Plain one-paragraph summary answering weight, proven floor, and sized weight.
    #[must_use]
    pub fn summary_sentence(&self) -> String {
        let spacing_cm = self.grid_spacing_m * 100.0;
        let floor_part = match &self.proof {
            OptimalityProofStatus::Proven(c) => {
                let floor = c.mass_floor_kg;
                if let Some(ceiling) = c.mass_ceiling_kg {
                    format!(
                        "The ideal minimum on this {spacing_cm:.1} cm grid lies between {floor} and {ceiling} kg."
                    )
                } else {
                    format!(
                        "The proven floor on this {spacing_cm:.1} cm grid is {floor} kg. No upper bound was proven."
                    )
                }
            }
            OptimalityProofStatus::Unproven { reason } => {
                format!("No optimality floor was proven on this grid ({reason}).")
            }
        };
        format!(
            "The ideal layout estimate is {:.2} kg. {floor_part} Standard {} sections weigh {:.2} kg after the elastic check (+{:.2} kg for redistribution).",
            self.ideal_mass_kg,
            self.section_family_name,
            self.elastic_sized_mass_kg,
            self.elastic_redistribution_mass_kg,
        )
    }
}

/// Build a ground structure inside a rectangular or polygonal outline at `grid_spacing_m`,
/// guaranteeing that all `extra_points` (such as supports and load application points) are
/// present as grid nodes and that every candidate bar stays inside the outline.
///
/// # Errors
/// Refuses invalid dimensions, degenerate polygons, or violated ground limits.
#[allow(clippy::too_many_lines)]
pub fn build_outline_ground_structure(
    outline: &TrussOutline,
    grid_spacing_m: f64,
    extra_points: &[[f64; 2]],
    rules: &GroundRules,
    limits: GroundLimits,
    cx: &Cx<'_>,
) -> Result<GroundStructure, TrussStudyError> {
    if !grid_spacing_m.is_finite() || grid_spacing_m <= 0.0 {
        return Err(TrussStudyError::InvalidInput(
            "grid_spacing_m must be finite and positive".into(),
        ));
    }
    let (bbox_min, bbox_max, polygon): ([f64; 2], [f64; 2], Option<&[[f64; 2]]>) = match outline {
        TrussOutline::Rectangle { width_m, height_m } => {
            if !width_m.is_finite() || *width_m <= 0.0 || !height_m.is_finite() || *height_m <= 0.0
            {
                return Err(TrussStudyError::InvalidInput(
                    "rectangle width_m and height_m must be finite and positive".into(),
                ));
            }
            ([0.0, 0.0], [*width_m, *height_m], None)
        }
        TrussOutline::Polygon { vertices } => {
            if vertices.len() < 3 {
                return Err(TrussStudyError::InvalidInput(
                    "polygon outline needs at least 3 vertices".into(),
                ));
            }
            let mut min_x = f64::INFINITY;
            let mut min_y = f64::INFINITY;
            let mut max_x = f64::NEG_INFINITY;
            let mut max_y = f64::NEG_INFINITY;
            for &[x, y] in vertices {
                if !x.is_finite() || !y.is_finite() {
                    return Err(TrussStudyError::InvalidInput(
                        "polygon vertices must be finite".into(),
                    ));
                }
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
            if max_x <= min_x || max_y <= min_y {
                return Err(TrussStudyError::InvalidInput(
                    "polygon outline must have nonzero area".into(),
                ));
            }
            ([min_x, min_y], [max_x, max_y], Some(vertices.as_slice()))
        }
    };

    let nx = (((bbox_max[0] - bbox_min[0]) / grid_spacing_m).round() as usize).max(1) + 1;
    let ny = (((bbox_max[1] - bbox_min[1]) / grid_spacing_m).round() as usize).max(1) + 1;
    if nx > 200 || ny > 200 {
        return Err(TrussStudyError::InvalidInput(format!(
            "grid {nx}x{ny} exceeds safe 200x200 node cap"
        )));
    }

    // Fast path for exact rectangle with no extra off-grid points.
    if polygon.is_none() && extra_points.is_empty() {
        let gs = GroundStructure::try_grid(nx, ny, bbox_max[0], bbox_max[1], rules, limits, cx)?;
        return Ok(gs);
    }

    let tol = 1e-9 * grid_spacing_m.max(1.0);
    let mut nodes: Vec<[f64; 2]> = Vec::new();
    for j in 0..ny {
        let y = bbox_min[1] + (bbox_max[1] - bbox_min[1]) * (j as f64) / ((ny - 1) as f64);
        for i in 0..nx {
            let x = bbox_min[0] + (bbox_max[0] - bbox_min[0]) * (i as f64) / ((nx - 1) as f64);
            let p = [x, y];
            if polygon.is_none_or(|poly| point_in_or_on_polygon(p, poly, tol)) {
                nodes.push(p);
            }
        }
    }
    for &pt in extra_points {
        if !pt[0].is_finite() || !pt[1].is_finite() {
            return Err(TrussStudyError::InvalidInput(
                "extra point coordinates must be finite".into(),
            ));
        }
        let exists = nodes
            .iter()
            .any(|q| (q[0] - pt[0]).hypot(q[1] - pt[1]) <= tol);
        if !exists {
            if let Some(poly) = polygon
                && !point_in_or_on_polygon(pt, poly, tol)
            {
                return Err(TrussStudyError::InvalidInput(format!(
                    "support/load point ({:.4}, {:.4}) lies outside polygon outline",
                    pt[0], pt[1]
                )));
            }
            nodes.push(pt);
        }
    }

    let n = nodes.len();
    if n < 2 {
        return Err(TrussStudyError::InvalidInput(
            "outline contains fewer than 2 grid nodes".into(),
        ));
    }
    let min_len = rules.min_len();
    let max_len = rules.max_len();
    let angles = rules.angles();
    let angle_tol = rules.angle_tol();

    let mut members: Vec<(usize, usize)> = Vec::new();
    let mut lengths: Vec<f64> = Vec::new();
    for a in 0..n {
        for b in (a + 1)..n {
            if (a * n + b) % POLL_STRIDE == 0 {
                cx.checkpoint()
                    .map_err(|_| TrussConstructionError::Cancelled {
                        stage: "outline ground structure",
                    })?;
            }
            let dx = nodes[b][0] - nodes[a][0];
            let dy = nodes[b][1] - nodes[a][1];
            let len = dx.hypot(dy);
            if len < min_len || len > max_len {
                continue;
            }
            if !angles.is_empty() {
                let ang = dy.atan2(dx).to_degrees().rem_euclid(180.0);
                let ok = angles.iter().any(|&target| {
                    let d = (ang - target).abs();
                    d.min(180.0 - d) <= angle_tol
                });
                if !ok {
                    continue;
                }
            }
            if let Some(poly) = polygon
                && !segment_inside_polygon(nodes[a], nodes[b], poly, tol)
            {
                continue;
            }
            // Omit collinear bars that pass strictly through another grid node.
            let mut through = false;
            for (c, node) in nodes.iter().enumerate() {
                if c == a || c == b {
                    continue;
                }
                let cx_off = node[0] - nodes[a][0];
                let cy_off = node[1] - nodes[a][1];
                let cross = cx_off * dy - cy_off * dx;
                let dot = cx_off * dx + cy_off * dy;
                if cross.abs() < 1e-9 * len && dot > 1e-12 && dot < len * len - 1e-12 {
                    through = true;
                    break;
                }
            }
            if through {
                continue;
            }
            members.push((a, b));
            lengths.push(len);
        }
    }
    let gs = GroundStructure::try_from_parts(&nodes, &members, &lengths, limits, cx)?;
    Ok(gs)
}

fn point_on_segment(p: [f64; 2], a: [f64; 2], b: [f64; 2], tol: f64) -> bool {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len = dx.hypot(dy);
    if len <= tol {
        return (p[0] - a[0]).hypot(p[1] - a[1]) <= tol;
    }
    let cross = ((p[0] - a[0]) * dy - (p[1] - a[1]) * dx).abs() / len;
    if cross > tol {
        return false;
    }
    let dot = (p[0] - a[0]) * dx + (p[1] - a[1]) * dy;
    dot >= -tol * len && dot <= len * len + tol * len
}

fn point_in_or_on_polygon(p: [f64; 2], poly: &[[f64; 2]], tol: f64) -> bool {
    let m = poly.len();
    for i in 0..m {
        if point_on_segment(p, poly[i], poly[(i + 1) % m], tol) {
            return true;
        }
    }
    let mut inside = false;
    let mut j = m - 1;
    for i in 0..m {
        let (xi, yi) = (poly[i][0], poly[i][1]);
        let (xj, yj) = (poly[j][0], poly[j][1]);
        if ((yi > p[1]) != (yj > p[1]))
            && (p[0] < (xj - xi) * (p[1] - yi) / (yj - yi) + xi)
        {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn segments_strictly_cross(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2], tol: f64) -> bool {
    let orient = |p: [f64; 2], q: [f64; 2], r: [f64; 2]| {
        (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    };
    let o1 = orient(a, b, c);
    let o2 = orient(a, b, d);
    let o3 = orient(c, d, a);
    let o4 = orient(c, d, b);
    let eps = tol * tol;
    ((o1 > eps && o2 < -eps) || (o1 < -eps && o2 > eps))
        && ((o3 > eps && o4 < -eps) || (o3 < -eps && o4 > eps))
}

fn segment_inside_polygon(a: [f64; 2], b: [f64; 2], poly: &[[f64; 2]], tol: f64) -> bool {
    let mid = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
    if !point_in_or_on_polygon(mid, poly, tol) {
        return false;
    }
    let q1 = [0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1]];
    let q3 = [0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1]];
    if !point_in_or_on_polygon(q1, poly, tol) || !point_in_or_on_polygon(q3, poly, tol) {
        return false;
    }
    let m = poly.len();
    for i in 0..m {
        if segments_strictly_cross(a, b, poly[i], poly[(i + 1) % m], tol) {
            return false;
        }
    }
    true
}

/// Independently verify a scaled dual displacement witness over the full ground
/// structure using outward [`Interval`] arithmetic.
///
/// Refuses if any supported DOF has a nonzero virtual displacement, if any
/// candidate bar violates `sum_k [sigma_t * max((B^T w_k)_i, 0) + sigma_c * max(-(B^T w_k)_i, 0)] <= l_i`,
/// or if `claimed_floor_kg` exceeds the outward-verified mass lower bound.
#[allow(clippy::too_many_arguments)]
pub fn verify_truss_dual_certificate(
    ground: &GroundStructure,
    supports: &[[bool; 2]],
    load_cases: &[NamedLoadCase],
    density_kg_m3: f64,
    tensile_limit_pa: f64,
    compressive_limit_pa: f64,
    scaled_dual_displacements: &[Vec<f64>],
    claimed_floor_kg: f64,
    cx: &Cx<'_>,
) -> Result<bool, TrussStudyError> {
    let n = ground.nodes().len();
    let m = ground.members().len();
    let l_cases = load_cases.len();
    if supports.len() != n
        || l_cases == 0
        || scaled_dual_displacements.len() != l_cases
        || !density_kg_m3.is_finite()
        || density_kg_m3 <= 0.0
        || !tensile_limit_pa.is_finite()
        || tensile_limit_pa <= 0.0
        || !compressive_limit_pa.is_finite()
        || compressive_limit_pa <= 0.0
        || !claimed_floor_kg.is_finite()
    {
        return Ok(false);
    }
    for (k, w) in scaled_dual_displacements.iter().enumerate() {
        if w.len() != 2 * n || load_cases[k].loads.len() != n {
            return Ok(false);
        }
        for node in 0..n {
            for comp in 0..2 {
                let val = w[2 * node + comp];
                if !val.is_finite() {
                    return Ok(false);
                }
                if supports[node][comp] && val != 0.0 {
                    return Ok(false);
                }
            }
        }
    }

    let nodes = ground.nodes();
    let members = ground.members();
    let lengths = ground.lengths();
    let st_iv = Interval::point(tensile_limit_pa);
    let sc_iv = Interval::point(compressive_limit_pa);

    for i in 0..m {
        if i % POLL_STRIDE == 0 {
            cx.checkpoint()
                .map_err(|_| TrussConstructionError::Cancelled {
                    stage: "dual certificate verification",
                })?;
        }
        let (a, b) = members[i];
        let len = lengths[i];
        let dx = (nodes[b][0] - nodes[a][0]) / len;
        let dy = (nodes[b][1] - nodes[a][1]) / len;
        let dx_iv = Interval::point(dx);
        let dy_iv = Interval::point(dy);

        let mut s_iv = Interval::point(0.0);
        for w in scaled_dual_displacements {
            let dwx = Interval::point(w[2 * b]) - Interval::point(w[2 * a]);
            let dwy = Interval::point(w[2 * b + 1]) - Interval::point(w[2 * a + 1]);
            let elong = dx_iv * dwx + dy_iv * dwy;
            if !elong.lo().is_finite() || !elong.hi().is_finite() {
                return Ok(false);
            }
            let pos = Interval::new(0.0, elong.hi().max(0.0));
            let neg = Interval::new(0.0, (-elong.lo()).max(0.0));
            s_iv = s_iv + st_iv * pos + sc_iv * neg;
        }
        if !s_iv.hi().is_finite() || s_iv.hi() > len {
            return Ok(false);
        }
    }

    let mut vol_iv = Interval::point(0.0);
    for (k, w) in scaled_dual_displacements.iter().enumerate() {
        for node in 0..n {
            for comp in 0..2 {
                if !supports[node][comp] {
                    vol_iv = vol_iv
                        + Interval::point(w[2 * node + comp])
                            * Interval::point(load_cases[k].loads[node][comp]);
                }
            }
        }
    }
    if !vol_iv.lo().is_finite() {
        return Ok(false);
    }
    let mass_iv = Interval::point(density_kg_m3) * Interval::new(vol_iv.lo().max(0.0), vol_iv.hi().max(0.0));
    Ok(mass_iv.lo().is_finite() && claimed_floor_kg <= mass_iv.lo())
}

/// Outward-scale raw dual displacements `raw_w` over the ENTIRE ground structure
/// so every bar strictly passes the interval dual feasibility check, and return
/// a sealed [`DualFloorCertificate`].
#[allow(clippy::too_many_arguments)]
fn build_dual_floor_certificate(
    ground: &GroundStructure,
    supports: &[[bool; 2]],
    load_cases: &[NamedLoadCase],
    density_kg_m3: f64,
    tensile_limit_pa: f64,
    compressive_limit_pa: f64,
    raw_w: &[Vec<f64>],
    mass_ceiling_kg: Option<f64>,
    single_load_certificate: Option<LayoutOptimalityCertificate>,
    cx: &Cx<'_>,
) -> Result<OptimalityProofStatus, TrussStudyError> {
    let n = ground.nodes().len();
    let m = ground.members().len();
    let nodes = ground.nodes();
    let members = ground.members();
    let lengths = ground.lengths();
    let st_iv = Interval::point(tensile_limit_pa);
    let sc_iv = Interval::point(compressive_limit_pa);

    // Zero any supported coordinates defensively.
    let clean_w: Vec<Vec<f64>> = raw_w
        .iter()
        .map(|w| {
            let mut v = w.clone();
            for node in 0..n {
                for comp in 0..2 {
                    if supports[node][comp] {
                        v[2 * node + comp] = 0.0;
                    }
                }
            }
            v
        })
        .collect();

    // Compute worst-case interval dual ratio S_i.hi / l_i across all candidate bars.
    let mut max_ratio_hi = 0.0_f64;
    for i in 0..m {
        if i % POLL_STRIDE == 0 {
            cx.checkpoint()
                .map_err(|_| TrussConstructionError::Cancelled {
                    stage: "dual certificate scaling",
                })?;
        }
        let (a, b) = members[i];
        let len = lengths[i];
        let dx = (nodes[b][0] - nodes[a][0]) / len;
        let dy = (nodes[b][1] - nodes[a][1]) / len;
        let dx_iv = Interval::point(dx);
        let dy_iv = Interval::point(dy);

        let mut s_iv = Interval::point(0.0);
        for w in &clean_w {
            let dwx = Interval::point(w[2 * b]) - Interval::point(w[2 * a]);
            let dwy = Interval::point(w[2 * b + 1]) - Interval::point(w[2 * a + 1]);
            let elong = dx_iv * dwx + dy_iv * dwy;
            let pos = Interval::new(0.0, elong.hi().max(0.0));
            let neg = Interval::new(0.0, (-elong.lo()).max(0.0));
            s_iv = s_iv + st_iv * pos + sc_iv * neg;
        }
        let ratio = Interval::point(s_iv.hi()) / Interval::point(len);
        if !ratio.hi().is_finite() {
            return Ok(OptimalityProofStatus::Unproven {
                reason: "non-finite dual strain ratio encountered during interval check".into(),
            });
        }
        max_ratio_hi = max_ratio_hi.max(ratio.hi());
    }

    if max_ratio_hi <= 0.0 {
        return Ok(OptimalityProofStatus::Unproven {
            reason: "zero dual displacement field produced trivial floor".into(),
        });
    }

    // Scale strictly into the dual-feasible region with outward safety margin.
    let mut alpha = if max_ratio_hi > 1.0 {
        (Interval::point(1.0) / Interval::point(max_ratio_hi)).lo()
    } else {
        1.0
    };
    let mut scaled_w = clean_w.clone();
    let mut verified_ratio_hi = f64::INFINITY;

    for backoff in 0..8 {
        if backoff > 0 {
            alpha *= 1.0 - 1e-12 * f64::from(1u32 << backoff);
        }
        for (k, w) in clean_w.iter().enumerate() {
            for (dst, &src) in scaled_w[k].iter_mut().zip(w.iter()) {
                *dst = alpha * src;
            }
        }
        let mut worst = 0.0_f64;
        let mut ok = true;
        for i in 0..m {
            let (a, b) = members[i];
            let len = lengths[i];
            let dx_iv = Interval::point((nodes[b][0] - nodes[a][0]) / len);
            let dy_iv = Interval::point((nodes[b][1] - nodes[a][1]) / len);
            let mut s_iv = Interval::point(0.0);
            for w in &scaled_w {
                let dwx = Interval::point(w[2 * b]) - Interval::point(w[2 * a]);
                let dwy = Interval::point(w[2 * b + 1]) - Interval::point(w[2 * a + 1]);
                let elong = dx_iv * dwx + dy_iv * dwy;
                let pos = Interval::new(0.0, elong.hi().max(0.0));
                let neg = Interval::new(0.0, (-elong.lo()).max(0.0));
                s_iv = s_iv + st_iv * pos + sc_iv * neg;
            }
            if !s_iv.hi().is_finite() || s_iv.hi() > len {
                ok = false;
                break;
            }
            worst = worst.max(s_iv.hi() / len);
        }
        if ok {
            verified_ratio_hi = worst;
            break;
        }
    }

    if !(verified_ratio_hi <= 1.0) {
        return Ok(OptimalityProofStatus::Unproven {
            reason: "interval dual scaling did not converge inside dual feasibility".into(),
        });
    }

    let mut vol_iv = Interval::point(0.0);
    for (k, w) in scaled_w.iter().enumerate() {
        for node in 0..n {
            for comp in 0..2 {
                if !supports[node][comp] {
                    vol_iv = vol_iv
                        + Interval::point(w[2 * node + comp])
                            * Interval::point(load_cases[k].loads[node][comp]);
                }
            }
        }
    }
    let vol_floor = vol_iv.lo().max(0.0);
    let mass_floor = (Interval::point(density_kg_m3) * Interval::point(vol_floor)).lo().max(0.0);
    if !vol_floor.is_finite() || !mass_floor.is_finite() {
        return Ok(OptimalityProofStatus::Unproven {
            reason: "dual objective interval overflowed".into(),
        });
    }

    // Seal digest over problem geometry, duals, and bounds.
    let mut h = Blake3::new();
    h.update(DUAL_CERT_DOMAIN.as_bytes());
    h.update(&(n as u64).to_le_bytes());
    h.update(&(m as u64).to_le_bytes());
    h.update(&(load_cases.len() as u64).to_le_bytes());
    h.update(&density_kg_m3.to_le_bytes());
    h.update(&tensile_limit_pa.to_le_bytes());
    h.update(&compressive_limit_pa.to_le_bytes());
    for w in &scaled_w {
        for &val in w {
            h.update(&val.to_le_bytes());
        }
    }
    h.update(&vol_floor.to_le_bytes());
    h.update(&mass_floor.to_le_bytes());
    let digest_hex = h.finalize().to_hex();

    // Self-check through the independent verifier before publishing.
    let self_ok = verify_truss_dual_certificate(
        ground,
        supports,
        load_cases,
        density_kg_m3,
        tensile_limit_pa,
        compressive_limit_pa,
        &scaled_w,
        mass_floor,
        cx,
    )?;
    if !self_ok {
        return Ok(OptimalityProofStatus::Unproven {
            reason: "independent dual verifier rejected scaled witness".into(),
        });
    }

    Ok(OptimalityProofStatus::Proven(Box::new(DualFloorCertificate {
        scaled_dual_displacements: scaled_w,
        volume_floor_m3: vol_floor,
        mass_floor_kg: mass_floor,
        max_dual_ratio_hi: verified_ratio_hi,
        mass_ceiling_kg: mass_ceiling_kg.filter(|&v| v.is_finite() && v >= mass_floor),
        digest_hex,
        single_load_certificate,
    })))
}

struct MultiLoadPdhgResult {
    areas_m2: Vec<f64>,
    forces_n: Vec<Vec<f64>>,
    dual_w: Vec<Vec<f64>>,
    iters: usize,
    eq_residual: f64,
}

/// Nondimensionalized Chambolle–Pock PDHG for the multi-load plastic-design LP
/// over an active subset `active_indices` of `ground.members()`.
///
/// Minimizes `sum_{i in active} l_i a_i` subject to:
/// - `B_active q_k = f_k` on free DOFs for every load case `k = 0..L`,
/// - `-sigma_c a_i <= q_{k,i} <= sigma_t a_i`, `a_i >= 0`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn solve_multi_load_pdhg_subset(
    ground: &GroundStructure,
    supports: &[[bool; 2]],
    load_cases: &[NamedLoadCase],
    active_indices: &[usize],
    tensile_limit_pa: f64,
    compressive_limit_pa: f64,
    settings: PdhgSettings,
    warm_w: Option<&[Vec<f64>]>,
    cx: &Cx<'_>,
) -> Result<MultiLoadPdhgResult, TrussStudyError> {
    let nodes = ground.nodes();
    let all_members = ground.members();
    let all_lengths = ground.lengths();
    let n = nodes.len();
    let m_act = active_indices.len();
    let l_cases = load_cases.len();
    if m_act == 0 {
        return Err(TrussStudyError::InvalidInput(
            "active member subset must be nonempty".into(),
        ));
    }

    // Build free DOF map.
    let mut dof_map: Vec<Option<usize>> = Vec::with_capacity(2 * n);
    let mut n_free = 0_usize;
    for node in 0..n {
        for comp in 0..2 {
            if supports[node][comp] {
                dof_map.push(None);
            } else {
                dof_map.push(Some(n_free));
                n_free += 1;
            }
        }
    }
    if n_free == 0 {
        return Err(TrussStudyError::InvalidInput(
            "supports leave zero free DOFs".into(),
        ));
    }

    // Precompute active member geometry + scales.
    let mut l_scale = 0.0_f64;
    let mut dirs: Vec<([Option<usize>; 4], [f64; 4], f64)> = Vec::with_capacity(m_act);
    for &idx in active_indices {
        let (a, b) = all_members[idx];
        let len = all_lengths[idx];
        l_scale = l_scale.max(len);
        let dx = (nodes[b][0] - nodes[a][0]) / len;
        let dy = (nodes[b][1] - nodes[a][1]) / len;
        let rows = [
            dof_map[2 * a],
            dof_map[2 * a + 1],
            dof_map[2 * b],
            dof_map[2 * b + 1],
        ];
        dirs.push((rows, [-dx, -dy, dx, dy], len));
    }
    let sigma_scale = tensile_limit_pa.max(compressive_limit_pa);
    let st_hat = tensile_limit_pa / sigma_scale;
    let sc_hat = compressive_limit_pa / sigma_scale;

    let mut f_hat: Vec<Vec<f64>> = Vec::with_capacity(l_cases);
    let mut f_scale_sq = 0.0_f64;
    for lc in load_cases {
        let mut fv = vec![0.0; n_free];
        for node in 0..n {
            for comp in 0..2 {
                if let Some(r) = dof_map[2 * node + comp] {
                    fv[r] = lc.loads[node][comp];
                    f_scale_sq = f_scale_sq.max(fv[r] * fv[r]);
                }
            }
        }
        f_hat.push(fv);
    }
    let f_scale = f_hat
        .iter()
        .map(|fv| fv.iter().map(|v| v * v).sum::<f64>().sqrt())
        .fold(0.0_f64, f64::max);
    if !(f_scale.is_finite() && f_scale > 1e-30 && f_scale_sq > 0.0) {
        return Err(TrussStudyError::InvalidInput(
            "loads have zero norm on free DOFs".into(),
        ));
    }
    for fv in &mut f_hat {
        for v in fv.iter_mut() {
            *v /= f_scale;
        }
    }
    let c_hat: Vec<f64> = dirs.iter().map(|(_, _, len)| len / l_scale).collect();

    // Estimate ||B||_2 via power iteration (deterministic).
    let mut pv = vec![0.0_f64; n_free];
    for (i, v) in pv.iter_mut().enumerate() {
        *v = if i % 2 == 0 { 1.0 } else { -0.7 };
    }
    let pnorm = pv.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-30);
    for v in &mut pv {
        *v /= pnorm;
    }
    let mut bt_v = vec![0.0_f64; m_act];
    let mut b_norm_sq = 1.0_f64;
    for _ in 0..25 {
        for (j, (rows, d, _)) in dirs.iter().enumerate() {
            let mut acc = 0.0;
            for t in 0..4 {
                if let Some(r) = rows[t] {
                    acc += d[t] * pv[r];
                }
            }
            bt_v[j] = acc;
        }
        pv.fill(0.0);
        for (j, (rows, d, _)) in dirs.iter().enumerate() {
            let qv = bt_v[j];
            for t in 0..4 {
                if let Some(r) = rows[t] {
                    pv[r] += d[t] * qv;
                }
            }
        }
        let nrm = pv.iter().map(|v| v * v).sum::<f64>().sqrt();
        if nrm <= 1e-30 {
            break;
        }
        b_norm_sq = nrm;
        for v in &mut pv {
            *v /= nrm;
        }
    }

    // Operator norm bound for K(a, q) = (B q_k, q_{k,i} - st a_i, -q_{k,i} - sc a_i).
    let k_norm_sq = (b_norm_sq + 4.0).max(2.0 * (l_cases as f64) * (st_hat * st_hat + sc_hat * sc_hat));
    let step = 0.90 / k_norm_sq.sqrt().max(1.0);
    let tau = step;
    let sigma = step;

    let mut a = vec![0.0_f64; m_act];
    let mut a_prev = vec![0.0_f64; m_act];
    let mut q: Vec<Vec<f64>> = vec![vec![0.0; m_act]; l_cases];
    let mut q_prev: Vec<Vec<f64>> = vec![vec![0.0; m_act]; l_cases];
    let mut u: Vec<Vec<f64>> = vec![vec![0.0; n_free]; l_cases];
    let mut lam_p: Vec<Vec<f64>> = vec![vec![0.0; m_act]; l_cases];
    let mut lam_m: Vec<Vec<f64>> = vec![vec![0.0; m_act]; l_cases];

    if let Some(ww) = warm_w
        && ww.len() == l_cases
    {
        let inv_w = sigma_scale / l_scale;
        for k in 0..l_cases {
            if ww[k].len() == 2 * n {
                for node in 0..n {
                    for comp in 0..2 {
                        if let Some(r) = dof_map[2 * node + comp] {
                            u[k][r] = -ww[k][2 * node + comp] * inv_w;
                        }
                    }
                }
            }
        }
    }

    let mut bq = vec![0.0_f64; n_free];
    let mut iters_done = 0_usize;
    let mut final_eq_res = f64::INFINITY;

    for it in 0..settings.max_iters {
        if it % POLL_STRIDE == 0 {
            cx.checkpoint()
                .map_err(|_| TrussConstructionError::Cancelled {
                    stage: "multi-load PDHG",
                })?;
        }

        // Primal update for a_i >= 0.
        a_prev.copy_from_slice(&a);
        for i in 0..m_act {
            let mut dual_a = 0.0;
            for k in 0..l_cases {
                dual_a += st_hat * lam_p[k][i] + sc_hat * lam_m[k][i];
            }
            a[i] = (a[i] - tau * (c_hat[i] - dual_a)).max(0.0);
        }

        // Primal update for q_{k,i} and dual updates for u_k, lam_p, lam_m.
        for k in 0..l_cases {
            q_prev[k].copy_from_slice(&q[k]);
            let uk = &u[k];
            let lpk = &lam_p[k];
            let lmk = &lam_m[k];
            for (i, (rows, d, _)) in dirs.iter().enumerate() {
                let mut btu = 0.0;
                for t in 0..4 {
                    if let Some(r) = rows[t] {
                        btu += d[t] * uk[r];
                    }
                }
                q[k][i] -= tau * (btu + lpk[i] - lmk[i]);
            }

            // Extrapolated B q_bar_k - f_hat_k.
            bq.fill(0.0);
            for (i, (rows, d, _)) in dirs.iter().enumerate() {
                let q_bar = 2.0 * q[k][i] - q_prev[k][i];
                for t in 0..4 {
                    if let Some(r) = rows[t] {
                        bq[r] += d[t] * q_bar;
                    }
                }
            }
            for r in 0..n_free {
                u[k][r] += sigma * (bq[r] - f_hat[k][r]);
            }
            for i in 0..m_act {
                let a_bar = 2.0 * a[i] - a_prev[i];
                let q_bar = 2.0 * q[k][i] - q_prev[k][i];
                lam_p[k][i] = (lam_p[k][i] + sigma * (q_bar - st_hat * a_bar)).max(0.0);
                lam_m[k][i] = (lam_m[k][i] + sigma * (-q_bar - sc_hat * a_bar)).max(0.0);
            }
        }

        iters_done = it + 1;
        if iters_done % settings.check_every == 0 || iters_done == settings.max_iters {
            // Compute exact feasibility & relative primal-dual gap.
            let mut max_eq = 0.0_f64;
            for k in 0..l_cases {
                bq.fill(0.0);
                for (i, (rows, d, _)) in dirs.iter().enumerate() {
                    let qi = q[k][i];
                    for t in 0..4 {
                        if let Some(r) = rows[t] {
                            bq[r] += d[t] * qi;
                        }
                    }
                }
                let mut r2 = 0.0;
                let mut f2 = 0.0;
                for r in 0..n_free {
                    let diff = bq[r] - f_hat[k][r];
                    r2 += diff * diff;
                    f2 += f_hat[k][r] * f_hat[k][r];
                }
                max_eq = max_eq.max((r2 / f2.max(1e-30)).sqrt());
            }
            // Primal objective using exact capacity-enveloping areas.
            let mut primal = 0.0_f64;
            for i in 0..m_act {
                let mut a_need = 0.0_f64;
                for k in 0..l_cases {
                    let qi = q[k][i];
                    let req = if qi >= 0.0 {
                        qi / st_hat
                    } else {
                        -qi / sc_hat
                    };
                    a_need = a_need.max(req);
                }
                primal += c_hat[i] * a_need;
            }
            // Scaled dual objective from -u.
            let mut max_ratio = 0.0_f64;
            for (i, (rows, d, _)) in dirs.iter().enumerate() {
                let mut s_i = 0.0;
                for k in 0..l_cases {
                    let mut btw = 0.0;
                    for t in 0..4 {
                        if let Some(r) = rows[t] {
                            btw += d[t] * (-u[k][r]);
                        }
                    }
                    s_i += st_hat * btw.max(0.0) + sc_hat * (-btw).max(0.0);
                }
                max_ratio = max_ratio.max(s_i / c_hat[i].max(1e-30));
            }
            let mut dual_raw = 0.0_f64;
            for k in 0..l_cases {
                for r in 0..n_free {
                    dual_raw += (-u[k][r]) * f_hat[k][r];
                }
            }
            let dual_feas = if max_ratio > 1.0 {
                dual_raw / max_ratio
            } else {
                dual_raw
            };
            let gap = (primal - dual_feas).abs() / primal.abs().max(1e-30);
            final_eq_res = max_eq;
            if gap < settings.gap_tol && max_eq < settings.gap_tol {
                break;
            }
        }
    }

    // Recover physical areas (enforcing exact capacity envelope over q), forces, and dual w.
    let mut areas_m2 = vec![0.0_f64; m_act];
    let mut forces_n = vec![vec![0.0_f64; m_act]; l_cases];
    for k in 0..l_cases {
        for i in 0..m_act {
            let f_phys = q[k][i] * f_scale;
            forces_n[k][i] = f_phys;
            let req = if f_phys >= 0.0 {
                f_phys / tensile_limit_pa
            } else {
                -f_phys / compressive_limit_pa
            };
            areas_m2[i] = areas_m2[i].max(req);
        }
    }
    let w_scale = l_scale / sigma_scale;
    let mut dual_w = vec![vec![0.0_f64; 2 * n]; l_cases];
    for k in 0..l_cases {
        for node in 0..n {
            for comp in 0..2 {
                if let Some(r) = dof_map[2 * node + comp] {
                    dual_w[k][2 * node + comp] = -u[k][r] * w_scale;
                }
            }
        }
    }

    Ok(MultiLoadPdhgResult {
        areas_m2,
        forces_n,
        dual_w,
        iters: iters_done,
        eq_residual: final_eq_res,
    })
}

/// Least-squares equilibrium refit on surviving bars for one load case (using normal equations CG).
fn refit_survivor_forces(
    ground: &GroundStructure,
    supports: &[[bool; 2]],
    loads: &[[f64; 2]],
    survivors: &[usize],
) -> (Vec<f64>, f64) {
    let nodes = ground.nodes();
    let members = ground.members();
    let lengths = ground.lengths();
    let n = nodes.len();
    let mut dof_map: Vec<Option<usize>> = Vec::with_capacity(2 * n);
    let mut n_free = 0_usize;
    for node in 0..n {
        for comp in 0..2 {
            if supports[node][comp] {
                dof_map.push(None);
            } else {
                dof_map.push(Some(n_free));
                n_free += 1;
            }
        }
    }
    let mut f = vec![0.0_f64; n_free];
    for node in 0..n {
        for comp in 0..2 {
            if let Some(r) = dof_map[2 * node + comp] {
                f[r] = loads[node][comp];
            }
        }
    }
    let f_norm = f.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-30);
    let ns = survivors.len();
    if ns == 0 {
        return (Vec::new(), 1.0);
    }

    let dirs: Vec<([Option<usize>; 4], [f64; 4])> = survivors
        .iter()
        .map(|&idx| {
            let (a, b) = members[idx];
            let len = lengths[idx];
            let dx = (nodes[b][0] - nodes[a][0]) / len;
            let dy = (nodes[b][1] - nodes[a][1]) / len;
            (
                [
                    dof_map[2 * a],
                    dof_map[2 * a + 1],
                    dof_map[2 * b],
                    dof_map[2 * b + 1],
                ],
                [-dx, -dy, dx, dy],
            )
        })
        .collect();

    let apply_b = |q: &[f64], out: &mut [f64]| {
        out.fill(0.0);
        for (i, (rows, d)) in dirs.iter().enumerate() {
            let qi = q[i];
            for t in 0..4 {
                if let Some(r) = rows[t] {
                    out[r] += d[t] * qi;
                }
            }
        }
    };
    let apply_bt = |v: &[f64], out: &mut [f64]| {
        for (i, (rows, d)) in dirs.iter().enumerate() {
            let mut acc = 0.0;
            for t in 0..4 {
                if let Some(r) = rows[t] {
                    acc += d[t] * v[r];
                }
            }
            out[i] = acc;
        }
    };

    // Solve (B^T B) q = B^T f via CG (minimum-norm least-squares solution).
    let mut rhs = vec![0.0_f64; ns];
    apply_bt(&f, &mut rhs);
    let mut q = vec![0.0_f64; ns];
    let mut r = rhs;
    let mut p = r.clone();
    let mut rs_old: f64 = r.iter().map(|v| v * v).sum();
    let mut bp = vec![0.0_f64; n_free];
    let mut ap = vec![0.0_f64; ns];
    let max_cg = (4 * ns).max(200);
    for _ in 0..max_cg {
        if rs_old.sqrt() <= 1e-13 * f_norm {
            break;
        }
        apply_b(&p, &mut bp);
        apply_bt(&bp, &mut ap);
        let p_ap: f64 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
        if p_ap <= 1e-30 {
            break;
        }
        let alpha = rs_old / p_ap;
        for i in 0..ns {
            q[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        let rs_new: f64 = r.iter().map(|v| v * v).sum();
        let beta = rs_new / rs_old.max(1e-30);
        for i in 0..ns {
            p[i] = r[i] + beta * p[i];
        }
        rs_old = rs_new;
    }

    let mut bq = vec![0.0_f64; n_free];
    apply_b(&q, &mut bq);
    let err = bq
        .iter()
        .zip(&f)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt();
    (q, err / f_norm)
}

fn required_euler_area(
    comp_force_n: f64,
    length_m: f64,
    k_factor: f64,
    youngs_pa: f64,
    section: HomotheticSection,
) -> f64 {
    if comp_force_n <= 0.0 {
        return 0.0;
    }
    let eff_len = k_factor * length_m;
    if section.family() == SectionFamily::SolidSquare {
        (12.0 * comp_force_n * eff_len * eff_len / (std::f64::consts::PI.powi(2) * youngs_pa))
            .sqrt()
    } else {
        eff_len * (comp_force_n / youngs_pa).sqrt()
            / (std::f64::consts::PI * section.weak_axis_inertia_coefficient().sqrt())
    }
}

fn euler_capacity_n(
    area_m2: f64,
    length_m: f64,
    k_factor: f64,
    youngs_pa: f64,
    section: HomotheticSection,
) -> f64 {
    let eff_len = k_factor * length_m;
    let inertia = section
        .minimum_second_moment_m4(area_m2)
        .unwrap_or(0.0);
    std::f64::consts::PI.powi(2) * youngs_pa * inertia / (eff_len * eff_len)
}

fn snap_catalog(catalog: &[CatalogSection], need_m2: f64) -> Option<usize> {
    catalog.iter().position(|sec| sec.area_m2 >= need_m2)
}

/// Run the full certified least-weight truss study:
/// 1. Solve single- or multi-load plastic-design LP (using Gilbert–Tyas member
///    adding automatically when `ground.members().len() > member_adding_threshold`).
/// 2. Compute and independently verify the outward interval optimality floor.
/// 3. Prune negligible bars (verifying equilibrium on survivors), size for yield
///    + Euler buckling, and snap up to the catalogue.
/// 4. Run compatible elastic re-analysis across all load cases and enlarge any
///    overloaded or buckling-violating bars until every surviving bar passes.
/// 5. Assemble the fabrication cut list and report ideal, proven-floor, plastic-sized,
///    and elastic-verified weights distinctly.
///
/// # Errors
/// Returns [`TrussStudyError`] on malformed specification, solver refusal,
/// unstable pruned topology, exhausted catalogue, or cancellation.
#[allow(clippy::too_many_lines)]
pub fn solve_truss_study(
    spec: &TrussStudySpec,
    cx: &Cx<'_>,
) -> Result<TrussStudyReport, TrussStudyError> {
    let n = spec.ground.nodes().len();
    let m = spec.ground.members().len();
    if n < 2 || m == 0 {
        return Err(TrussStudyError::InvalidInput(
            "ground structure must have at least 2 nodes and 1 member".into(),
        ));
    }
    if spec.supports.len() != n {
        return Err(TrussStudyError::InvalidInput(
            "supports length must match ground node count".into(),
        ));
    }
    if spec.load_cases.is_empty() {
        return Err(TrussStudyError::InvalidInput(
            "at least one load case is required".into(),
        ));
    }
    for lc in &spec.load_cases {
        if lc.loads.len() != n {
            return Err(TrussStudyError::InvalidInput(format!(
                "load case `{}` length {} does not match node count {n}",
                lc.name,
                lc.loads.len()
            )));
        }
    }
    for (name, val) in [
        ("density_kg_m3", spec.density_kg_m3),
        ("youngs_pa", spec.youngs_pa),
        ("tensile_limit_pa", spec.tensile_limit_pa),
        ("compressive_limit_pa", spec.compressive_limit_pa),
        ("buckling_length_factor", spec.buckling_length_factor),
        ("grid_spacing_m", spec.grid_spacing_m),
    ] {
        if !val.is_finite() || val <= 0.0 {
            return Err(TrussStudyError::InvalidInput(format!(
                "{name} must be finite and positive"
            )));
        }
    }
    if !spec.prune_frac.is_finite() || !(0.0..1.0).contains(&spec.prune_frac) {
        return Err(TrussStudyError::InvalidInput(
            "prune_frac must lie in [0, 1)".into(),
        ));
    }
    if spec.catalog.is_empty() {
        return Err(TrussStudyError::InvalidInput(
            "catalog must contain at least one section".into(),
        ));
    }
    for i in 0..spec.catalog.len() {
        let a = spec.catalog[i].area_m2;
        if !a.is_finite() || a <= 0.0 {
            return Err(TrussStudyError::InvalidInput(
                "catalog areas must be finite and positive".into(),
            ));
        }
        if i > 0 && a <= spec.catalog[i - 1].area_m2 {
            return Err(TrussStudyError::InvalidInput(
                "catalog sections must be sorted in strictly ascending area order".into(),
            ));
        }
    }

    let lengths = spec.ground.lengths();
    let l_cases = spec.load_cases.len();

    // -------------------------------------------------------------------------
    // Stage 1: Ideal plastic LP solve (direct single-load, multi-load, or Gilbert-Tyas)
    // -------------------------------------------------------------------------
    let use_member_adding = m > spec.member_adding_threshold;
    let mut full_areas_m2 = vec![0.0_f64; m];
    let mut full_forces_n = vec![vec![0.0_f64; m]; l_cases];
    let mut pdhg_iterations = 0_usize;
    let mut member_adding_rounds = 0_usize;
    let mut active_bar_count = m;
    let mut plastic_eq_residual = 0.0_f64;
    let proof: OptimalityProofStatus;

    if l_cases == 1 && !use_member_adding {
        // Direct single-load path using the existing LayoutLp + outward Neumann certificate.
        // Nondimensionalize loads, lengths, and strengths to O(1) so PDHG's unscaled
        // step sizes converge rapidly regardless of physical stress/force magnitudes.
        let sigma_scale = spec.tensile_limit_pa.max(spec.compressive_limit_pa);
        let l_scale = lengths.iter().copied().fold(0.0_f64, f64::max).max(1e-30);
        let f_scale = spec.load_cases[0]
            .loads
            .iter()
            .enumerate()
            .map(|(node, load)| {
                let fx = if spec.supports[node][0] { 0.0 } else { load[0] };
                let fy = if spec.supports[node][1] { 0.0 } else { load[1] };
                fx * fx + fy * fy
            })
            .sum::<f64>()
            .sqrt();
        if !(f_scale.is_finite() && f_scale > 1e-30) {
            return Err(TrussStudyError::InvalidInput(
                "load case has zero norm on free DOFs".into(),
            ));
        }
        let loads_hat: Vec<[f64; 2]> = spec.load_cases[0]
            .loads
            .iter()
            .map(|&[fx, fy]| [fx / f_scale, fy / f_scale])
            .collect();
        let st_hat = spec.tensile_limit_pa / sigma_scale;
        let sc_hat = spec.compressive_limit_pa / sigma_scale;
        let inv_l_scale = 1.0 / l_scale;

        let case = LayoutCase::try_new(spec.supports.clone(), loads_hat, n)?;
        let lp = LayoutLp::assemble_member_limits(
            &spec.ground,
            &case,
            |_| (st_hat, sc_hat),
            |_| inv_l_scale,
            LayoutLimits::default(),
            cx,
        )?;
        let (mut x, y, report) = lp.solve(None, None, spec.pdhg_settings)?;
        pdhg_iterations = report.iters;
        plastic_eq_residual = report.eq_residual;
        for i in 0..m {
            let q = (x[i] - x[m + i]) * f_scale;
            full_forces_n[0][i] = q;
            full_areas_m2[i] = if q >= 0.0 {
                q / spec.tensile_limit_pa
            } else {
                -q / spec.compressive_limit_pa
            };
        }

        // Extract physical dual displacements w = (-y_hat) * (l_scale / sigma_scale) on free DOFs.
        let w_scale = l_scale / sigma_scale;
        let mut raw_w = vec![0.0_f64; 2 * n];
        let mut loads_n = vec![0.0; lp.b().len()];
        for (dof, maybe_row) in lp.dof_map().iter().enumerate() {
            if let Some(row) = maybe_row {
                raw_w[dof] = -y[*row] * w_scale;
                loads_n[*row] = spec.load_cases[0].loads[dof / 2][dof % 2];
            }
        }

        // Repair against the original loads. An exactly balanced normalized
        // problem need not balance the original right hand side after rounding.
        for force in &mut x {
            *force *= f_scale;
        }
        let cert_status = LayoutCertificateProblem::try_new(lp.a(), lp.c(), &loads_n)?
            .certify_optimum(&x, &y, spec.pdhg_settings, spec.certificate_limits, cx)?;
        let (ceiling_kg, single_cert) = match cert_status {
            LayoutCertificateStatus::Certified(cert) => {
                // Enclose the physical mass of the feasible force vector
                // directly, including the two different allowable stresses.
                let mut volume = Interval::point(0.0);
                for (i, q) in cert.repaired_member_forces().iter().enumerate() {
                    if i % POLL_STRIDE == 0 {
                        cx.checkpoint()
                            .map_err(|_| TrussConstructionError::Cancelled {
                                stage: "truss mass enclosure",
                            })?;
                    }
                    let tension =
                        Interval::point(q.hi().max(0.0)) / Interval::point(spec.tensile_limit_pa);
                    let compression = Interval::point((-q.lo()).max(0.0))
                        / Interval::point(spec.compressive_limit_pa);
                    let area = tension.hi().max(compression.hi());
                    volume = volume + Interval::point(lengths[i]) * Interval::point(area);
                }
                let hi_mass = (Interval::point(spec.density_kg_m3) * volume).hi();
                // Use the certified scaled dual directly for maximum tightness.
                for (dof, maybe_row) in lp.dof_map().iter().enumerate() {
                    if let Some(row) = maybe_row {
                        raw_w[dof] = -cert.scaled_dual()[*row] * w_scale;
                    }
                }
                (Some(hi_mass), Some(cert))
            }
            LayoutCertificateStatus::Unavailable(_) => (None, None),
        };
        proof = build_dual_floor_certificate(
            &spec.ground,
            &spec.supports,
            &spec.load_cases,
            spec.density_kg_m3,
            spec.tensile_limit_pa,
            spec.compressive_limit_pa,
            &[raw_w],
            ceiling_kg,
            single_cert,
            cx,
        )?;
    } else if !use_member_adding {
        // Multi-load direct solve on the full ground structure.
        let active: Vec<usize> = (0..m).collect();
        let res = solve_multi_load_pdhg_subset(
            &spec.ground,
            &spec.supports,
            &spec.load_cases,
            &active,
            spec.tensile_limit_pa,
            spec.compressive_limit_pa,
            spec.pdhg_settings,
            None,
            cx,
        )?;
        pdhg_iterations = res.iters;
        plastic_eq_residual = res.eq_residual;
        full_areas_m2 = res.areas_m2;
        full_forces_n = res.forces_n;
        proof = build_dual_floor_certificate(
            &spec.ground,
            &spec.supports,
            &spec.load_cases,
            spec.density_kg_m3,
            spec.tensile_limit_pa,
            spec.compressive_limit_pa,
            &res.dual_w,
            None,
            None,
            cx,
        )?;
    } else {
        // Gilbert-Tyas member-adding loop for large grids.
        let mut by_len: Vec<usize> = (0..m).collect();
        by_len.sort_by(|&i, &j| {
            lengths[i]
                .total_cmp(&lengths[j])
                .then_with(|| i.cmp(&j))
        });
        let init_target = (4 * n).max(256).min(m);
        let init_len_cap = lengths[by_len[init_target - 1]] * (1.0 + 1e-9);
        let mut in_active = vec![false; m];
        let mut active: Vec<usize> = Vec::new();
        for i in 0..m {
            if lengths[i] <= init_len_cap {
                in_active[i] = true;
                active.push(i);
            }
        }
        let mut warm_w: Option<Vec<Vec<f64>>> = None;
        let mut last_res: Option<MultiLoadPdhgResult> = None;
        let max_rounds = spec.max_member_adding_rounds.max(1);
        let nodes = spec.ground.nodes();
        let members = spec.ground.members();

        for round in 0..max_rounds {
            member_adding_rounds = round + 1;
            let res = solve_multi_load_pdhg_subset(
                &spec.ground,
                &spec.supports,
                &spec.load_cases,
                &active,
                spec.tensile_limit_pa,
                spec.compressive_limit_pa,
                spec.pdhg_settings,
                warm_w.as_deref(),
                cx,
            )?;
            pdhg_iterations += res.iters;
            plastic_eq_residual = res.eq_residual;

            // Scan inactive candidate bars for dual violations S_i(w) > l_i * (1 + tol).
            let mut violators: Vec<(f64, usize)> = Vec::new();
            for i in 0..m {
                if in_active[i] {
                    continue;
                }
                let (a, b) = members[i];
                let len = lengths[i];
                let dx = (nodes[b][0] - nodes[a][0]) / len;
                let dy = (nodes[b][1] - nodes[a][1]) / len;
                let mut s_i = 0.0;
                for w in &res.dual_w {
                    let elong = dx * (w[2 * b] - w[2 * a]) + dy * (w[2 * b + 1] - w[2 * a + 1]);
                    s_i += spec.tensile_limit_pa * elong.max(0.0)
                        + spec.compressive_limit_pa * (-elong).max(0.0);
                }
                let ratio = s_i / len;
                if ratio > 1.0 + 1e-4 {
                    violators.push((ratio, i));
                }
            }
            warm_w = Some(res.dual_w.clone());
            last_res = Some(res);

            if violators.is_empty() || active.len() == m {
                break;
            }
            violators.sort_by(|x, y| y.0.total_cmp(&x.0).then_with(|| x.1.cmp(&y.1)));
            let add_n = violators.len().min(512);
            for &(_, idx) in &violators[..add_n] {
                in_active[idx] = true;
                active.push(idx);
            }
            active.sort_unstable();
        }

        let res = last_res.expect("at least one member-adding round ran");
        active_bar_count = active.len();
        for (pos, &idx) in active.iter().enumerate() {
            full_areas_m2[idx] = res.areas_m2[pos];
            for k in 0..l_cases {
                full_forces_n[k][idx] = res.forces_n[k][pos];
            }
        }
        proof = build_dual_floor_certificate(
            &spec.ground,
            &spec.supports,
            &spec.load_cases,
            spec.density_kg_m3,
            spec.tensile_limit_pa,
            spec.compressive_limit_pa,
            &res.dual_w,
            None,
            None,
            cx,
        )?;
    }

    let ideal_volume_m3: f64 = full_areas_m2
        .iter()
        .zip(lengths)
        .map(|(&a, &l)| a * l)
        .sum();
    let ideal_mass_kg = ideal_volume_m3 * spec.density_kg_m3;
    let optimality_gap_pct = match &proof {
        OptimalityProofStatus::Proven(c) => c.mass_ceiling_kg.filter(|&v| v > 0.0).and_then(|v| {
            let upper = Interval::point(v);
            let gap =
                ((upper - Interval::point(c.mass_floor_kg)) / upper * Interval::point(100.0)).hi();
            gap.is_finite().then_some(gap)
        }),
        _ => None,
    };

    // -------------------------------------------------------------------------
    // Stage 2: Pruning + equilibrium refit + plastic/Euler catalog sizing
    // -------------------------------------------------------------------------
    let a_max = full_areas_m2
        .iter()
        .copied()
        .fold(0.0_f64, f64::max)
        .max(1e-30);
    let mut thresh = spec.prune_frac;
    let mut survivors: Vec<usize> = Vec::new();
    let mut refit_per_case: Vec<Vec<f64>> = Vec::new();
    for attempt in 0..5 {
        survivors = (0..m)
            .filter(|&i| full_areas_m2[i] >= thresh * a_max && full_areas_m2[i] > 0.0)
            .collect();
        if survivors.is_empty() {
            thresh *= 0.1;
            continue;
        }
        let mut worst_res = 0.0_f64;
        let mut per_case = Vec::with_capacity(l_cases);
        for lc in &spec.load_cases {
            let (q_refit, eq_res) =
                refit_survivor_forces(&spec.ground, &spec.supports, &lc.loads, &survivors);
            worst_res = worst_res.max(eq_res);
            per_case.push(q_refit);
        }
        refit_per_case = per_case;
        if worst_res <= 1e-3 || attempt == 4 {
            break;
        }
        thresh *= 0.1;
    }
    if survivors.is_empty() {
        return Err(TrussStudyError::InvalidInput(
            "pruning left zero surviving members".into(),
        ));
    }

    let ns = survivors.len();
    let mut plastic_cat_idx = vec![0_usize; ns];
    let mut plastic_sized_mass_kg = 0.0_f64;
    for (si, &idx) in survivors.iter().enumerate() {
        let len = lengths[idx];
        let mut need = 0.0_f64;
        for q_case in &refit_per_case {
            let q = q_case[si];
            if q >= 0.0 {
                need = need.max(q / spec.tensile_limit_pa);
            } else {
                let comp = -q;
                need = need.max(comp / spec.compressive_limit_pa);
                need = need.max(required_euler_area(
                    comp,
                    len,
                    spec.buckling_length_factor,
                    spec.youngs_pa,
                    spec.section,
                ));
            }
        }
        let cat_i = snap_catalog(&spec.catalog, need).ok_or(TrussStudyError::CatalogExhausted {
            member_index: idx,
            required_area_m2: need,
            max_catalog_area_m2: spec.catalog.last().map_or(0.0, |c| c.area_m2),
        })?;
        plastic_cat_idx[si] = cat_i;
        plastic_sized_mass_kg += spec.catalog[cat_i].area_m2 * len * spec.density_kg_m3;
    }

    // -------------------------------------------------------------------------
    // Stage 3: Compatible elastic re-analysis + iterative bar enlargement
    // -------------------------------------------------------------------------
    let youngs_vec = vec![spec.youngs_pa; m];
    let layout_cases: Vec<LayoutCase> = spec
        .load_cases
        .iter()
        .map(|lc| LayoutCase::try_new(spec.supports.clone(), lc.loads.clone(), n))
        .collect::<Result<_, _>>()?;

    let mut cat_idx = plastic_cat_idx.clone();
    let mut elastic_resize_iterations = 0_usize;
    let mut elastic_responses: Vec<ElasticResponse> = Vec::new();
    let mut member_stress_util = vec![0.0_f64; ns];
    let mut member_buck_util = vec![0.0_f64; ns];
    let max_resize = spec.max_elastic_resize_iters.max(1);

    for pass in 0..=max_resize {
        let mut areas_full = vec![0.0_f64; m];
        for (si, &idx) in survivors.iter().enumerate() {
            areas_full[idx] = spec.catalog[cat_idx[si]].area_m2;
        }
        elastic_responses.clear();
        for case in &layout_cases {
            let resp = elastic::solve(
                &spec.ground,
                case,
                &areas_full,
                &youngs_vec,
                spec.elastic_controls,
                cx,
            )?;
            elastic_responses.push(resp);
        }

        let mut any_over = false;
        let mut peak_util = 0.0_f64;
        for (si, &idx) in survivors.iter().enumerate() {
            let area = spec.catalog[cat_idx[si]].area_m2;
            let len = lengths[idx];
            let n_cr = euler_capacity_n(
                area,
                len,
                spec.buckling_length_factor,
                spec.youngs_pa,
                spec.section,
            );
            let mut max_s_u = 0.0_f64;
            let mut max_b_u = 0.0_f64;
            let mut need = area;
            for resp in &elastic_responses {
                let f_n = resp.member_force_n[idx];
                let s_pa = resp.member_stress_pa[idx];
                if f_n >= 0.0 {
                    max_s_u = max_s_u.max(s_pa / spec.tensile_limit_pa);
                    need = need.max(f_n / spec.tensile_limit_pa);
                } else {
                    let comp = -f_n;
                    max_s_u = max_s_u.max((-s_pa) / spec.compressive_limit_pa);
                    max_b_u = max_b_u.max(if n_cr > 0.0 { comp / n_cr } else { f64::INFINITY });
                    need = need.max(comp / spec.compressive_limit_pa);
                    need = need.max(required_euler_area(
                        comp,
                        len,
                        spec.buckling_length_factor,
                        spec.youngs_pa,
                        spec.section,
                    ));
                }
            }
            member_stress_util[si] = max_s_u;
            member_buck_util[si] = max_b_u;
            let u = max_s_u.max(max_b_u);
            peak_util = peak_util.max(u);
            if u > 1.0 + 1e-6 {
                any_over = true;
                let target_i = snap_catalog(&spec.catalog, need * (1.0 + 1e-9)).ok_or(
                    TrussStudyError::CatalogExhausted {
                        member_index: idx,
                        required_area_m2: need,
                        max_catalog_area_m2: spec.catalog.last().map_or(0.0, |c| c.area_m2),
                    },
                )?;
                let next_i = target_i.max(cat_idx[si] + 1);
                if next_i >= spec.catalog.len() {
                    return Err(TrussStudyError::CatalogExhausted {
                        member_index: idx,
                        required_area_m2: need,
                        max_catalog_area_m2: spec.catalog.last().map_or(0.0, |c| c.area_m2),
                    });
                }
                cat_idx[si] = next_i;
            }
        }

        if !any_over {
            elastic_resize_iterations = pass;
            break;
        }
        if pass == max_resize {
            return Err(TrussStudyError::ElasticResizeDidNotConverge {
                iterations: pass,
                max_utilization: peak_util,
            });
        }
    }

    // Assemble final surviving member list, totals, and grouped cut list.
    let mut members_out = Vec::with_capacity(ns);
    let mut elastic_sized_mass_kg = 0.0_f64;
    let mut max_s_all = 0.0_f64;
    let mut max_b_all = 0.0_f64;
    let mut cut_groups: BTreeMap<(usize, i64), (String, f64, f64, usize)> = BTreeMap::new();

    for (si, &idx) in survivors.iter().enumerate() {
        let len = lengths[idx];
        let ends = spec.ground.members()[idx];
        let p_area = spec.catalog[plastic_cat_idx[si]].area_m2;
        let e_sec = &spec.catalog[cat_idx[si]];
        let mass = e_sec.area_m2 * len * spec.density_kg_m3;
        elastic_sized_mass_kg += mass;
        max_s_all = max_s_all.max(member_stress_util[si]);
        max_b_all = max_b_all.max(member_buck_util[si]);

        let forces: Vec<f64> = elastic_responses
            .iter()
            .map(|r| r.member_force_n[idx])
            .collect();
        let stresses: Vec<f64> = elastic_responses
            .iter()
            .map(|r| r.member_stress_pa[idx])
            .collect();

        members_out.push(StudyMember {
            member_index: idx,
            ends,
            length_m: len,
            ideal_area_m2: full_areas_m2[idx],
            plastic_catalog_area_m2: p_area,
            elastic_catalog_area_m2: e_sec.area_m2,
            section_name: e_sec.name.clone(),
            mass_kg: mass,
            elastic_forces_n: forces,
            elastic_stresses_pa: stresses,
            max_stress_utilization: member_stress_util[si],
            max_buckling_utilization: member_buck_util[si],
        });

        let len_key = (len * 10_000.0).round() as i64;
        cut_groups
            .entry((cat_idx[si], len_key))
            .and_modify(|entry| entry.3 += 1)
            .or_insert_with(|| (e_sec.name.clone(), e_sec.area_m2, len, 1));
    }

    let cut_list: Vec<CutListEntry> = cut_groups
        .into_values()
        .map(|(section_name, area_m2, length_m, quantity)| {
            let unit_mass_kg = area_m2 * length_m * spec.density_kg_m3;
            CutListEntry {
                section_name,
                area_m2,
                length_m,
                quantity,
                unit_mass_kg,
                subtotal_mass_kg: unit_mass_kg * (quantity as f64),
            }
        })
        .collect();

    Ok(TrussStudyReport {
        node_count: n,
        candidate_bar_count: m,
        active_bar_count,
        member_adding_rounds,
        pdhg_iterations,
        plastic_eq_residual,
        ideal_volume_m3,
        ideal_mass_kg,
        proof,
        optimality_gap_pct,
        plastic_sized_mass_kg,
        elastic_sized_mass_kg,
        elastic_redistribution_mass_kg: (elastic_sized_mass_kg - plastic_sized_mass_kg).max(0.0),
        elastic_resize_iterations,
        max_elastic_stress_utilization: max_s_all,
        max_elastic_buckling_utilization: max_b_all,
        members: members_out,
        elastic_responses,
        cut_list,
        grid_spacing_m: spec.grid_spacing_m,
        section_family_name: section_family_label(spec.section.family()).to_owned(),
    })
}

fn section_family_label(family: SectionFamily) -> &'static str {
    match family {
        SectionFamily::SolidSquare => "solid-square",
        SectionFamily::SolidCircle => "solid-circle",
        SectionFamily::SolidRectangle { .. } => "solid-rectangle",
        SectionFamily::CircularTube { .. } => "circular-tube",
    }
}

/// Convert surviving sized bars into the crate's [`SizedMember`] list for downstream callers.
#[must_use]
pub fn to_sized_members(spec: &TrussStudySpec, report: &TrussStudyReport) -> Vec<SizedMember> {
    report
        .members
        .iter()
        .map(|m| {
            let dominant_force = m
                .elastic_forces_n
                .iter()
                .copied()
                .max_by(|a, b| a.abs().total_cmp(&b.abs()))
                .unwrap_or(0.0);
            let area_yield = if dominant_force >= 0.0 {
                dominant_force / spec.tensile_limit_pa
            } else {
                -dominant_force / spec.compressive_limit_pa
            };
            let area_buckling = if dominant_force < 0.0 {
                required_euler_area(
                    -dominant_force,
                    m.length_m,
                    spec.buckling_length_factor,
                    spec.youngs_pa,
                    spec.section,
                )
            } else {
                0.0
            };
            SizedMember {
                index: m.member_index,
                ends: m.ends,
                force: dominant_force,
                length: m.length_m,
                buckling_length_factor: spec.buckling_length_factor,
                effective_buckling_length: spec.buckling_length_factor * m.length_m,
                section: spec.section,
                area_yield,
                area_buckling,
                area_catalog: m.elastic_catalog_area_m2,
            }
        })
        .collect()
}

/// Render a self-contained SVG engineering drawing of the synthesized truss:
/// tension bars in blue, compression bars in red, line width proportional to
/// section area, pinned/roller support glyphs, load arrows, and a title block
/// carrying ideal mass, proven floor, and elastic-verified catalog mass.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn render_truss_svg(spec: &TrussStudySpec, report: &TrussStudyReport) -> String {
    let nodes = spec.ground.nodes();
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &[x, y] in nodes {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    let span_x = (max_x - min_x).max(1e-6);
    let span_y = (max_y - min_y).max(1e-6);
    let width_px = 960.0_f64;
    let pad = 70.0_f64;
    let title_h = 84.0_f64;
    let scale = (width_px - 2.0 * pad) / span_x;
    let plot_h = (span_y * scale).clamp(220.0, 560.0);
    let scale = scale.min(plot_h / span_y);
    let height_px = plot_h + 2.0 * pad + title_h;

    let tx = |x: f64| pad + (x - min_x) * scale;
    let ty = |y: f64| pad + plot_h - (y - min_y) * scale;

    let max_area = report
        .members
        .iter()
        .map(|m| m.elastic_catalog_area_m2)
        .fold(1e-12_f64, f64::max);

    let mut svg = String::with_capacity(4096);
    let _ = writeln!(
        svg,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {width_px:.0} {height_px:.0}\" width=\"{width_px:.0}\" height=\"{height_px:.0}\">"
    );
    svg.push_str("<rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>\n");

    // Faint grid nodes
    svg.push_str("<g fill=\"#d4d8e0\">\n");
    for &[x, y] in nodes {
        let _ = writeln!(
            svg,
            "  <circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"1.8\"/>",
            tx(x),
            ty(y)
        );
    }
    svg.push_str("</g>\n");

    // Surviving sized bars
    svg.push_str("<g stroke-linecap=\"round\">\n");
    for m in &report.members {
        let a = nodes[m.ends.0];
        let b = nodes[m.ends.1];
        let f_dom = m
            .elastic_forces_n
            .iter()
            .copied()
            .max_by(|x, y| x.abs().total_cmp(&y.abs()))
            .unwrap_or(0.0);
        let color = if f_dom > 1e-6 {
            "#1b5fa7"
        } else if f_dom < -1e-6 {
            "#c23b22"
        } else {
            "#555555"
        };
        let sw = 1.6 + 6.4 * (m.elastic_catalog_area_m2 / max_area).sqrt();
        let _ = writeln!(
            svg,
            "  <line x1=\"{:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" stroke=\"{color}\" stroke-width=\"{sw:.2}\"/>",
            tx(a[0]),
            ty(a[1]),
            tx(b[0]),
            ty(b[1])
        );
    }
    svg.push_str("</g>\n");

    // Supports
    svg.push_str("<g fill=\"none\" stroke=\"#1f2933\" stroke-width=\"2\">\n");
    for (i, &[fx, fy]) in spec.supports.iter().enumerate() {
        if !fx && !fy {
            continue;
        }
        let cx = tx(nodes[i][0]);
        let cy = ty(nodes[i][1]);
        let _ = writeln!(
            svg,
            "  <polygon points=\"{cx:.1},{cy:.1} {:.1},{:.1} {:.1},{:.1}\" fill=\"#e2e8f0\"/>",
            cx - 9.0,
            cy + 14.0,
            cx + 9.0,
            cy + 14.0
        );
    }
    svg.push_str("</g>\n");

    // Load arrows (load case 0)
    if let Some(lc0) = spec.load_cases.first() {
        let f_max = lc0
            .loads
            .iter()
            .map(|f| f[0].hypot(f[1]))
            .fold(0.0_f64, f64::max)
            .max(1e-30);
        svg.push_str("<g stroke=\"#0f766e\" stroke-width=\"2.4\">\n");
        for (i, &f) in lc0.loads.iter().enumerate() {
            let mag = f[0].hypot(f[1]);
            if mag <= 1e-12 * f_max {
                continue;
            }
            let len_px = 38.0 * (mag / f_max).sqrt().clamp(0.4, 1.0);
            let ux = f[0] / mag;
            let uy = -f[1] / mag; // SVG y points downward
            let x2 = tx(nodes[i][0]);
            let y2 = ty(nodes[i][1]);
            let x1 = x2 - ux * len_px;
            let y1 = y2 - uy * len_px;
            let _ = writeln!(
                svg,
                "  <line x1=\"{x1:.1}\" y1=\"{y1:.1}\" x2=\"{x2:.1}\" y2=\"{y2:.1}\"/>"
            );
            let _ = writeln!(
                svg,
                "  <circle cx=\"{x2:.1}\" cy=\"{y2:.1}\" r=\"3.5\" fill=\"#0f766e\"/>"
            );
        }
        svg.push_str("</g>\n");
    }

    // Title block
    let ty0 = height_px - title_h + 22.0;
    let floor_str = match &report.proof {
        OptimalityProofStatus::Proven(c) => {
            let gap = report.optimality_gap_pct.map_or_else(
                || "no proven gap".to_owned(),
                |g| format!("gap bound {g:.3e}%"),
            );
            format!("Proven floor ~{:.4} kg ({gap})", c.mass_floor_kg)
        }
        OptimalityProofStatus::Unproven { .. } => "Proven floor: unproven".to_owned(),
    };
    let _ = writeln!(
        svg,
        "<text x=\"24\" y=\"{ty0:.1}\" font-family=\"monospace\" font-size=\"14\" fill=\"#111827\">FrankenSim Truss Study | Ideal: {:.2} kg | {floor_str}</text>",
        report.ideal_mass_kg
    );
    let _ = writeln!(
        svg,
        "<text x=\"24\" y=\"{:.1}\" font-family=\"monospace\" font-size=\"13\" fill=\"#374151\">Sized ({}): {:.2} kg (elastic delta +{:.2} kg) | Bars: {} / {} | Max util: stress {:.3}, buckling {:.3} | Blue=tension, Red=compression</text>",
        ty0 + 24.0,
        report.section_family_name,
        report.elastic_sized_mass_kg,
        report.elastic_redistribution_mass_kg,
        report.members.len(),
        report.candidate_bar_count,
        report.max_elastic_stress_utilization,
        report.max_elastic_buckling_utilization,
    );
    svg.push_str("</svg>\n");
    svg
}

/// Format the fabrication cut list as CSV text.
#[must_use]
pub fn format_cut_list_csv(report: &TrussStudyReport) -> String {
    let mut out = String::from("section,area_mm2,length_mm,quantity,unit_mass_kg,subtotal_mass_kg\n");
    for row in &report.cut_list {
        let _ = writeln!(
            out,
            "{},{:.3},{:.2},{},{:.4},{:.4}",
            row.section_name,
            row.area_m2 * 1e6,
            row.length_m * 1e3,
            row.quantity,
            row.unit_mass_kg,
            row.subtotal_mass_kg
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_exec::{Budget, CancelGate, ExecMode, StreamKey};

    fn run_with_cx<T>(f: impl FnOnce(&Cx<'_>) -> T) -> T {
        let gate = CancelGate::new_clock_free();
        let pool = ArenaPool::new(ArenaConfig::default());
        pool.scope(|arena| {
            let cx = Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 29_067,
                    kernel_id: 29,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            );
            f(&cx)
        })
    }

    fn standard_tube_catalog() -> Vec<CatalogSection> {
        let areas_mm2 = [
            25.0, 40.0, 60.0, 90.0, 130.0, 180.0, 250.0, 350.0, 500.0, 700.0, 1_000.0, 1_400.0,
            2_000.0, 2_800.0, 4_000.0, 6_000.0, 9_000.0, 14_000.0,
        ];
        areas_mm2
            .into_iter()
            .map(|a| CatalogSection {
                name: format!("TUBE-{a:.0}mm2"),
                area_m2: a * 1e-6,
            })
            .collect()
    }

    #[test]
    fn hand_solved_two_bar_truss_matches_analytic_weight_and_floor() {
        run_with_cx(|cx| {
            // Two bars from supports (0, 0) and (0, 2) meeting at tip (1, 1) under F_y = -10 kN.
            // Symmetry: each bar is at 45 deg, length = sqrt(2) m, axial force magnitude = F / sqrt(2).
            // Exact minimum volume V* = 2 * sqrt(2) * (F / sqrt(2)) / sigma = 2 F / sigma.
            let nodes = vec![[0.0, 0.0], [0.0, 2.0], [1.0, 1.0]];
            let members = vec![(0, 2), (1, 2)];
            let len = 2.0_f64.sqrt();
            let lengths = vec![len, len];
            let gs = GroundStructure::try_from_parts(
                &nodes,
                &members,
                &lengths,
                GroundLimits::default(),
                cx,
            )
            .expect("two-bar ground");
            let load_n = 10_000.0;
            let sigma_y = 250e6;
            let rho = 7_850.0;
            let exact_mass_kg = rho * (2.0 * load_n / sigma_y);

            let spec = TrussStudySpec {
                ground: gs,
                grid_spacing_m: 1.0,
                supports: vec![[true, true], [true, true], [false, false]],
                load_cases: vec![NamedLoadCase {
                    name: "tip-down".into(),
                    loads: vec![[0.0, 0.0], [0.0, 0.0], [0.0, -load_n]],
                }],
                density_kg_m3: rho,
                youngs_pa: 200e9,
                tensile_limit_pa: sigma_y,
                compressive_limit_pa: sigma_y,
                section: HomotheticSection::try_new(SectionFamily::CircularTube {
                    inner_diameter_ratio: 0.85,
                })
                .expect("tube"),
                buckling_length_factor: 1.0,
                catalog: standard_tube_catalog(),
                prune_frac: 1e-3,
                pdhg_settings: PdhgSettings {
                    max_iters: 20_000,
                    check_every: 200,
                    gap_tol: 1e-6,
                },
                certificate_limits: LayoutCertificateLimits::default(),
                member_adding_threshold: 2_048,
                max_member_adding_rounds: 16,
                max_elastic_resize_iters: 32,
                elastic_controls: ElasticControls::default(),
            };

            let report = solve_truss_study(&spec, cx).expect("solve two-bar truss");
            let floor = report.proven_floor_kg().expect("proven floor");
            assert!(
                (report.ideal_mass_kg - exact_mass_kg).abs() / exact_mass_kg < 1e-3,
                "ideal={} exact={exact_mass_kg}",
                report.ideal_mass_kg
            );
            assert!(
                floor <= exact_mass_kg * (1.0 + 1e-12) && floor >= exact_mass_kg * 0.995,
                "floor={floor} exact={exact_mass_kg}"
            );
            assert!(report.max_elastic_stress_utilization <= 1.0 + 1e-6);
            assert!(report.max_elastic_buckling_utilization <= 1.0 + 1e-6);

            // Tampering with the dual witness or raising the claimed floor must be refused.
            let OptimalityProofStatus::Proven(cert) = &report.proof else {
                panic!("expected proven floor");
            };
            assert!(
                !verify_truss_dual_certificate(
                    &spec.ground,
                    &spec.supports,
                    &spec.load_cases,
                    spec.density_kg_m3,
                    spec.tensile_limit_pa,
                    spec.compressive_limit_pa,
                    &cert.scaled_dual_displacements,
                    cert.mass_floor_kg * 1.01,
                    cx,
                )
                .expect("verify tampered floor")
            );
            let mut bad_dual = cert.scaled_dual_displacements.clone();
            bad_dual[0][5] *= 1.05;
            assert!(
                !verify_truss_dual_certificate(
                    &spec.ground,
                    &spec.supports,
                    &spec.load_cases,
                    spec.density_kg_m3,
                    spec.tensile_limit_pa,
                    spec.compressive_limit_pa,
                    &bad_dual,
                    cert.mass_floor_kg,
                    cx,
                )
                .expect("verify tampered dual")
            );

            // Removing one selected bar makes the truss unable to carry the load, while the floor stays valid.
            let mut broken_areas = vec![0.0; spec.ground.members().len()];
            broken_areas[0] = report.members[0].elastic_catalog_area_m2;
            let case0 = LayoutCase::try_new(
                spec.supports.clone(),
                spec.load_cases[0].loads.clone(),
                3,
            )
            .expect("case");
            let elastic_err = elastic::solve(
                &spec.ground,
                &case0,
                &broken_areas,
                &[spec.youngs_pa; 2],
                ElasticControls::default(),
                cx,
            );
            assert!(elastic_err.is_err(), "removing a bar must fail equilibrium");
            assert!(
                verify_truss_dual_certificate(
                    &spec.ground,
                    &spec.supports,
                    &spec.load_cases,
                    spec.density_kg_m3,
                    spec.tensile_limit_pa,
                    spec.compressive_limit_pa,
                    &cert.scaled_dual_displacements,
                    cert.mass_floor_kg,
                    cx,
                )
                .expect("floor remains valid")
            );
        });
    }

    #[test]
    fn cantilever_doubles_with_load_refines_toward_michell_and_handles_two_loads_and_member_adding()
    {
        run_with_cx(|cx| {
            let make_cantilever = |nx: usize, ny: usize, load_n: f64, two_loads: bool, ma_thresh: usize| {
                let w = 2.0;
                let h = 1.0;
                let rules = GroundRules::try_new(1e-4, 2.5, vec![], 0.0).expect("rules");
                let gs = GroundStructure::try_grid(nx, ny, w, h, &rules, GroundLimits::default(), cx)
                    .expect("grid");
                let n = gs.nodes().len();
                let mut supports = vec![[false, false]; n];
                for j in 0..ny {
                    supports[j * nx] = [true, true];
                }
                let tip = (ny / 2) * nx + (nx - 1);
                let mut loads1 = vec![[0.0, 0.0]; n];
                loads1[tip] = [0.0, -load_n];
                let mut load_cases = vec![NamedLoadCase {
                    name: "down".into(),
                    loads: loads1,
                }];
                if two_loads {
                    let mut loads2 = vec![[0.0, 0.0]; n];
                    loads2[tip] = [load_n, 0.5 * load_n];
                    load_cases.push(NamedLoadCase {
                        name: "push-up".into(),
                        loads: loads2,
                    });
                }
                TrussStudySpec {
                    ground: gs,
                    grid_spacing_m: w / ((nx - 1) as f64),
                    supports,
                    load_cases,
                    density_kg_m3: 7_850.0,
                    youngs_pa: 200e9,
                    tensile_limit_pa: 250e6,
                    compressive_limit_pa: 250e6,
                    section: HomotheticSection::try_new(SectionFamily::CircularTube {
                        inner_diameter_ratio: 0.85,
                    })
                    .expect("tube"),
                    buckling_length_factor: 1.0,
                    catalog: standard_tube_catalog(),
                    prune_frac: 1e-3,
                    pdhg_settings: PdhgSettings {
                        max_iters: 40_000,
                        check_every: 400,
                        gap_tol: 1e-4,
                    },
                    certificate_limits: LayoutCertificateLimits::default(),
                    member_adding_threshold: ma_thresh,
                    max_member_adding_rounds: 16,
                    max_elastic_resize_iters: 32,
                    elastic_controls: ElasticControls::default(),
                }
            };

            // 1. Coarse vs finer cantilever decreases ideal weight toward the Michell optimum.
            let s_coarse = make_cantilever(5, 3, 20_000.0, false, 2_048);
            let r_coarse = solve_truss_study(&s_coarse, cx).expect("coarse cantilever");
            let s_fine = make_cantilever(9, 5, 20_000.0, false, 2_048);
            let r_fine = solve_truss_study(&s_fine, cx).expect("fine cantilever");
            assert!(
                r_fine.ideal_mass_kg <= r_coarse.ideal_mass_kg * (1.0 + 1e-3),
                "finer grid should not be heavier: fine={} coarse={}",
                r_fine.ideal_mass_kg,
                r_coarse.ideal_mass_kg
            );
            let f_coarse = r_coarse.proven_floor_kg().expect("coarse floor");
            let f_fine = r_fine.proven_floor_kg().expect("fine floor");
            // The ideal mass is the PDHG primal, which stops once its relative gap to the
            // feasible dual is below `gap_tol`; the floor is that dual, outward-verified. So
            // the floor may stand above the ideal mass by up to the solver's own gap.
            let gap = s_coarse.pdhg_settings.gap_tol;
            for (floor, ideal) in [
                (f_coarse, r_coarse.ideal_mass_kg),
                (f_fine, r_fine.ideal_mass_kg),
            ] {
                assert!(
                    floor <= ideal * (1.0 + gap),
                    "proven floor {floor} kg above ideal {ideal} kg by more than the gap {gap}"
                );
            }

            // 2. Doubling the load doubles both ideal weight and proven floor.
            let s_double = make_cantilever(5, 3, 40_000.0, false, 2_048);
            let r_double = solve_truss_study(&s_double, cx).expect("double load");
            assert!(
                (r_double.ideal_mass_kg - 2.0 * r_coarse.ideal_mass_kg).abs()
                    / r_double.ideal_mass_kg
                    < 1e-3
            );
            let f_double = r_double.proven_floor_kg().expect("double floor");
            assert!((f_double - 2.0 * f_coarse).abs() / f_double < 2e-3);

            // 3. Two load cases weigh at least as much as either alone, and pass elastic check.
            let s_two = make_cantilever(5, 3, 20_000.0, true, 2_048);
            let r_two = solve_truss_study(&s_two, cx).expect("two-load cantilever");
            let f_two = r_two.proven_floor_kg().expect("two-load floor");
            assert!(
                r_two.ideal_mass_kg >= r_coarse.ideal_mass_kg * (1.0 - 1e-3),
                "two loads {} < single load {}",
                r_two.ideal_mass_kg,
                r_coarse.ideal_mass_kg
            );
            assert!(f_two <= r_two.ideal_mass_kg * (1.0 + 1e-4));
            assert!(r_two.max_elastic_stress_utilization <= 1.0 + 1e-6);
            assert!(r_two.max_elastic_buckling_utilization <= 1.0 + 1e-6);

            // 4. Gilbert-Tyas member adding matches full-grid optimum and certifies over full grid.
            let s_ma = make_cantilever(5, 3, 20_000.0, false, 16);
            let r_ma = solve_truss_study(&s_ma, cx).expect("member-adding cantilever");
            assert!(r_ma.member_adding_rounds >= 1);
            let f_ma = r_ma.proven_floor_kg().expect("member-adding floor");
            assert!(f_ma <= r_ma.ideal_mass_kg * (1.0 + 1e-4));
            assert!(
                (r_ma.ideal_mass_kg - r_coarse.ideal_mass_kg).abs() / r_coarse.ideal_mass_kg < 2e-2,
                "member adding {} vs full {}",
                r_ma.ideal_mass_kg,
                r_coarse.ideal_mass_kg
            );

            // 5. Drawing and cut list render cleanly. The title block shows the proven
            // floor itself; "Proven floor: unproven" is what it shows without one.
            let svg = render_truss_svg(&s_two, &r_two);
            let shown = format!("Proven floor ~{f_two:.4} kg");
            assert!(
                svg.contains("<svg") && svg.contains(&shown),
                "no `{shown}` in the drawing"
            );
            let csv = format_cut_list_csv(&r_two);
            assert!(csv.lines().count() >= 2);
        });
    }
}
