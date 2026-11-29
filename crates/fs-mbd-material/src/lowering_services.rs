//! Geometry services required by assembly lowering (`frankensim-rc-1109-root-3gc12.11.3`).
//!
//! Supplies geometry-derived quantities so device assemblies state geometry once
//! instead of hand-typing areas, lever arms, gear ratios, or clearances:
//! - [`SurfacePatch`] & [`InterfaceGeometry`]: triangulated surface area,
//!   centroid, unit normal, alignment, and normal gap from named surface pairs.
//! - [`TransformerRatio`]: piston bore/annular/patch areas, gear tooth/pitch
//!   ratios, and 3D signed lever arms derived directly from geometry.
//! - [`PositionedConvexPart`], [`contact_candidates`], and [`part_clearance`]:
//!   broad-phase candidate generation wrapping [`fs_contact::broad_phase::sweep_candidates`]
//!   and certified convex separation wrapping [`fs_query::convex_separation`],
//!   with uniform thermal dilation (`1 + ε_th`) changing clearances at rigid fidelity.

use fs_contact::broad_phase::{SweepConfig, SweepError, SweepItem, SweepReport, sweep_candidates};
use fs_exec::Cx;
use fs_ga::{Se3, Vec3};
use fs_geom::{Aabb, Point3};
use fs_query::{ConvexSeparation, ConvexSupportMap, QueryError, convex_separation};

use crate::{MaterialInertiaError, positive};

/// Errors from geometry lowering services (surface pairs, transformer ratios,
/// broad-phase contact candidates, and certified clearances).
#[derive(Debug)]
pub enum LoweringGeometryError {
    /// Invalid geometry input (degenerate patch, zero-norm axis, bad ratio, etc.).
    Invalid(&'static str),
    /// Broad-phase candidate sweep refused.
    BroadPhase(SweepError),
    /// Certified convex separation query refused.
    Query(QueryError),
    /// Material inertia or dilation failure.
    Inertia(MaterialInertiaError),
}

impl core::fmt::Display for LoweringGeometryError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Invalid(msg) => write!(f, "lowering geometry: {msg}"),
            Self::BroadPhase(err) => write!(f, "lowering broad phase: {err}"),
            Self::Query(err) => write!(f, "lowering clearance query: {err}"),
            Self::Inertia(err) => write!(f, "lowering inertia: {err}"),
        }
    }
}

impl std::error::Error for LoweringGeometryError {}

impl From<SweepError> for LoweringGeometryError {
    fn from(value: SweepError) -> Self {
        Self::BroadPhase(value)
    }
}

impl From<QueryError> for LoweringGeometryError {
    fn from(value: QueryError) -> Self {
        Self::Query(value)
    }
}

impl From<MaterialInertiaError> for LoweringGeometryError {
    fn from(value: MaterialInertiaError) -> Self {
        Self::Inertia(value)
    }
}

fn finite_vec3(v: Vec3) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

fn unit_vec3(v: Vec3, msg: &'static str) -> Result<Vec3, LoweringGeometryError> {
    if !finite_vec3(v) {
        return Err(LoweringGeometryError::Invalid(msg));
    }
    let n = v.norm();
    if !positive(n) {
        return Err(LoweringGeometryError::Invalid(msg));
    }
    Ok(v.scale(1.0 / n))
}

/// Named oriented triangulated surface patch with exact area, centroid, and
/// area-averaged unit normal.
#[derive(Clone, Debug, PartialEq)]
pub struct SurfacePatch {
    name: String,
    area_m2: f64,
    centroid_m: Vec3,
    unit_normal: Vec3,
    planarity_defect_rad: f64,
}

impl SurfacePatch {
    /// Compute exact area, area-weighted centroid, unit normal, and maximum
    /// normal deviation from an indexed triangle list in metres.
    ///
    /// Triangle winding sets the positive normal direction (`(v1 - v0) × (v2 - v0)`).
    pub fn from_triangles(
        name: impl Into<String>,
        vertices_m: &[Vec3],
        triangles: &[[usize; 3]],
    ) -> Result<Self, LoweringGeometryError> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(LoweringGeometryError::Invalid(
                "surface patch name must be nonblank",
            ));
        }
        if vertices_m.len() < 3 || triangles.is_empty() {
            return Err(LoweringGeometryError::Invalid(
                "surface patch requires at least 3 vertices and 1 triangle",
            ));
        }
        if !vertices_m.iter().copied().all(finite_vec3) {
            return Err(LoweringGeometryError::Invalid(
                "surface patch vertices must be finite",
            ));
        }

        let mut total_area = 0.0;
        let mut area_vec = Vec3::new(0.0, 0.0, 0.0);
        let mut weighted_centroid = Vec3::new(0.0, 0.0, 0.0);
        let mut tri_normals: Vec<Vec3> = Vec::with_capacity(triangles.len());

        for &tri in triangles {
            if tri[0] >= vertices_m.len()
                || tri[1] >= vertices_m.len()
                || tri[2] >= vertices_m.len()
                || tri[0] == tri[1]
                || tri[1] == tri[2]
                || tri[0] == tri[2]
            {
                return Err(LoweringGeometryError::Invalid(
                    "triangle needs three distinct valid vertex indices",
                ));
            }
            let a = vertices_m[tri[0]];
            let b = vertices_m[tri[1]];
            let c = vertices_m[tri[2]];
            let cross = (b - a).cross(c - a);
            let twice_area = cross.norm();
            if !positive(twice_area) {
                return Err(LoweringGeometryError::Invalid(
                    "surface patch contains a degenerate triangle",
                ));
            }
            let tri_area = 0.5 * twice_area;
            let tri_center = (a + b + c).scale(1.0 / 3.0);
            total_area += tri_area;
            area_vec = area_vec + cross.scale(0.5);
            weighted_centroid = weighted_centroid + tri_center.scale(tri_area);
            tri_normals.push(cross.scale(1.0 / twice_area));
        }

        if !positive(total_area) || !finite_vec3(weighted_centroid) {
            return Err(LoweringGeometryError::Invalid(
                "surface patch area or centroid overflowed",
            ));
        }
        let unit_normal = unit_vec3(
            area_vec,
            "surface patch net vector area is zero (closed or folded surface)",
        )?;
        let centroid_m = weighted_centroid.scale(1.0 / total_area);
        if !finite_vec3(centroid_m) {
            return Err(LoweringGeometryError::Invalid(
                "surface patch centroid is not finite",
            ));
        }
        let mut max_defect = 0.0f64;
        for tn in tri_normals {
            let cos_theta = tn.dot(unit_normal).clamp(-1.0, 1.0);
            let angle = cos_theta.acos();
            if angle > max_defect {
                max_defect = angle;
            }
        }
        Ok(Self {
            name,
            area_m2: total_area,
            centroid_m,
            unit_normal,
            planarity_defect_rad: max_defect,
        })
    }

    /// Stable surface name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Total scalar area [m²].
    #[must_use]
    pub const fn area_m2(&self) -> f64 {
        self.area_m2
    }

    /// Area-weighted centroid in the patch's frame [m].
    #[must_use]
    pub const fn centroid_m(&self) -> Vec3 {
        self.centroid_m
    }

    /// Area-averaged outward unit normal.
    #[must_use]
    pub const fn unit_normal(&self) -> Vec3 {
        self.unit_normal
    }

    /// Maximum angle [rad] between any triangle normal and `unit_normal`.
    #[must_use]
    pub const fn planarity_defect_rad(&self) -> f64 {
        self.planarity_defect_rad
    }

    /// Rigidly transform this surface patch by `world_from_local`.
    /// Area and planarity defect are strictly invariant.
    #[must_use]
    pub fn transformed(&self, world_from_local: Se3) -> Self {
        let r = world_from_local.rotation().matrix();
        Self {
            name: self.name.clone(),
            area_m2: self.area_m2,
            centroid_m: r.apply(self.centroid_m) + world_from_local.translation(),
            unit_normal: r.apply(self.unit_normal),
            planarity_defect_rad: self.planarity_defect_rad,
        }
    }

    /// Apply uniform isotropic free thermal strain `linear_strain = ∫ α(T) dT`
    /// about `fixed_point_m`: area scales by `(1 + ε)²`, centroid translates
    /// radially from `fixed_point_m`, unit normal is unchanged.
    pub fn dilated(
        &self,
        fixed_point_m: Vec3,
        linear_strain: f64,
    ) -> Result<Self, LoweringGeometryError> {
        let scale = 1.0 + linear_strain;
        if !(finite_vec3(fixed_point_m) && positive(scale)) {
            return Err(LoweringGeometryError::Invalid(
                "thermal dilation requires finite fixed point and 1 + strain > 0",
            ));
        }
        let area_m2 = self.area_m2 * scale * scale;
        let centroid_m = fixed_point_m + (self.centroid_m - fixed_point_m).scale(scale);
        if !(positive(area_m2) && finite_vec3(centroid_m)) {
            return Err(LoweringGeometryError::Invalid(
                "dilated surface patch overflowed",
            ));
        }
        Ok(Self {
            name: self.name.clone(),
            area_m2,
            centroid_m,
            unit_normal: self.unit_normal,
            planarity_defect_rad: self.planarity_defect_rad,
        })
    }
}

/// Geometry derived from a named pair of mating or facing surfaces `(A, B)`.
#[derive(Clone, Debug, PartialEq)]
pub struct InterfaceGeometry {
    /// Name of surface A.
    pub surface_a: String,
    /// Name of surface B.
    pub surface_b: String,
    /// Conservative overlapping interface area `min(area_a, area_b)` [m²].
    pub effective_area_m2: f64,
    /// Area of surface A [m²].
    pub area_a_m2: f64,
    /// Area of surface B [m²].
    pub area_b_m2: f64,
    /// Midpoint centroid `0.5 * (centroid_a + centroid_b)` [m].
    pub centroid_m: Vec3,
    /// Shared interface unit normal oriented along A's outward normal (averaging
    /// `n_a` and `-n_b` for opposing faces, or `n_a` and `n_b` if co-oriented).
    pub unit_normal: Vec3,
    /// Normal cosine `n_a · n_b` (`-1.0` for perfectly opposed mating faces).
    pub normal_alignment_cos: f64,
    /// Signed normal gap `(centroid_b - centroid_a) · unit_normal` [m].
    pub normal_gap_m: f64,
}

impl InterfaceGeometry {
    /// Derive interface area, centroid, unit normal, alignment, and normal gap
    /// from two positioned [`SurfacePatch`]es in the same coordinate frame.
    pub fn from_surface_pair(
        a: &SurfacePatch,
        b: &SurfacePatch,
    ) -> Result<Self, LoweringGeometryError> {
        let cos_ab = a.unit_normal.dot(b.unit_normal).clamp(-1.0, 1.0);
        // Opposing mating faces have n_a · n_b < 0 -> average n_a and -n_b;
        // co-oriented faces average n_a and n_b.
        let combined = if cos_ab <= 0.0 {
            a.unit_normal - b.unit_normal
        } else {
            a.unit_normal + b.unit_normal
        };
        let unit_normal = if positive(combined.norm()) {
            unit_vec3(combined, "degenerate interface normal")?
        } else {
            a.unit_normal
        };
        let centroid_m = (a.centroid_m + b.centroid_m).scale(0.5);
        let normal_gap_m = (b.centroid_m - a.centroid_m).dot(unit_normal);
        Ok(Self {
            surface_a: a.name.clone(),
            surface_b: b.name.clone(),
            effective_area_m2: a.area_m2.min(b.area_m2),
            area_a_m2: a.area_m2,
            area_b_m2: b.area_m2,
            centroid_m,
            unit_normal,
            normal_alignment_cos: cos_ab,
            normal_gap_m,
        })
    }
}

/// Mechanical/fluid transformer ratio derived directly from geometry so
/// assemblies never hand-type areas, gear ratios, or lever arms.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransformerRatio {
    /// Numeric ratio in canonical SI units (`m²` for piston area, dimensionless
    /// `ω_in / ω_out = τ_out / τ_in` for gears, signed `m` for lever arms).
    pub ratio: f64,
    /// Origin kind for provenance inspection.
    pub kind: TransformerKind,
}

/// Geometric provenance class of a [`TransformerRatio`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransformerKind {
    /// Hydraulic/pneumatic piston bore area `A = π r²` [m²].
    PistonAreaM2,
    /// Annular piston area `A = π (R² - r²)` [m²].
    AnnularPistonAreaM2,
    /// Triangulated piston/diaphragm face area [m²].
    SurfacePatchAreaM2,
    /// Gear speed/torque ratio `Z_driven / Z_driver` [dimensionless].
    GearToothRatio,
    /// Gear pitch-radius ratio `r_driven / r_driver` [dimensionless].
    GearPitchRadiusRatio,
    /// Signed 3D lever arm `((p_attach - p_pivot) × f_hat) · axis_hat` [m].
    LeverArmM,
}

impl TransformerRatio {
    /// Piston cross-sectional area `π r²` [m²] from bore radius [m].
    pub fn piston_from_bore_radius(bore_radius_m: f64) -> Result<Self, LoweringGeometryError> {
        if !positive(bore_radius_m) {
            return Err(LoweringGeometryError::Invalid(
                "piston bore radius must be finite and positive",
            ));
        }
        let area = core::f64::consts::PI * bore_radius_m * bore_radius_m;
        if !positive(area) {
            return Err(LoweringGeometryError::Invalid("piston area overflowed"));
        }
        Ok(Self {
            ratio: area,
            kind: TransformerKind::PistonAreaM2,
        })
    }

    /// Annular piston area `π (R² - r²)` [m²] (e.g. rod-side hydraulic cylinder).
    pub fn annular_piston(
        inner_radius_m: f64,
        outer_radius_m: f64,
    ) -> Result<Self, LoweringGeometryError> {
        if !(inner_radius_m.is_finite()
            && inner_radius_m >= 0.0
            && positive(outer_radius_m)
            && inner_radius_m < outer_radius_m)
        {
            return Err(LoweringGeometryError::Invalid(
                "annular piston requires 0 <= inner_radius < outer_radius",
            ));
        }
        let area = core::f64::consts::PI
            * (outer_radius_m - inner_radius_m)
            * (outer_radius_m + inner_radius_m);
        if !positive(area) {
            return Err(LoweringGeometryError::Invalid(
                "annular piston area overflowed",
            ));
        }
        Ok(Self {
            ratio: area,
            kind: TransformerKind::AnnularPistonAreaM2,
        })
    }

    /// Piston/diaphragm effective area [m²] directly from a [`SurfacePatch`].
    #[must_use]
    pub const fn piston_from_surface(patch: &SurfacePatch) -> Self {
        Self {
            ratio: patch.area_m2,
            kind: TransformerKind::SurfacePatchAreaM2,
        }
    }

    /// Exact gear ratio `driven_teeth / driver_teeth` (`τ_driven / τ_driver = ω_driver / ω_driven`).
    pub fn gear_from_tooth_counts(
        driver_teeth: u32,
        driven_teeth: u32,
    ) -> Result<Self, LoweringGeometryError> {
        if driver_teeth == 0 || driven_teeth == 0 {
            return Err(LoweringGeometryError::Invalid(
                "gear tooth counts must be positive",
            ));
        }
        Ok(Self {
            ratio: f64::from(driven_teeth) / f64::from(driver_teeth),
            kind: TransformerKind::GearToothRatio,
        })
    }

    /// Gear ratio `driven_pitch_radius / driver_pitch_radius` (unit-rescaling invariant).
    pub fn gear_from_pitch_radii(
        driver_pitch_radius_m: f64,
        driven_pitch_radius_m: f64,
    ) -> Result<Self, LoweringGeometryError> {
        if !(positive(driver_pitch_radius_m) && positive(driven_pitch_radius_m)) {
            return Err(LoweringGeometryError::Invalid(
                "gear pitch radii must be finite and positive",
            ));
        }
        let ratio = driven_pitch_radius_m / driver_pitch_radius_m;
        if !positive(ratio) {
            return Err(LoweringGeometryError::Invalid("gear ratio overflowed"));
        }
        Ok(Self {
            ratio,
            kind: TransformerKind::GearPitchRadiusRatio,
        })
    }

    /// Exact signed 3D lever arm `((attachment - pivot) × force_unit) · axis_unit` [m].
    ///
    /// Strictly invariant under arbitrary rigid SE(3) transforms of all four
    /// inputs, and scales linearly under uniform coordinate rescaling.
    pub fn lever_arm(
        pivot_m: Vec3,
        axis_dir: Vec3,
        attachment_m: Vec3,
        force_dir: Vec3,
    ) -> Result<Self, LoweringGeometryError> {
        if !(finite_vec3(pivot_m) && finite_vec3(attachment_m)) {
            return Err(LoweringGeometryError::Invalid(
                "lever pivot and attachment points must be finite",
            ));
        }
        let axis_hat = unit_vec3(axis_dir, "lever axis direction must be finite and nonzero")?;
        let force_hat = unit_vec3(
            force_dir,
            "lever force direction must be finite and nonzero",
        )?;
        let r = attachment_m - pivot_m;
        let arm = r.cross(force_hat).dot(axis_hat);
        if !arm.is_finite() {
            return Err(LoweringGeometryError::Invalid("lever arm overflowed"));
        }
        Ok(Self {
            ratio: arm,
            kind: TransformerKind::LeverArmM,
        })
    }
}

/// Positioned convex rigid part for broad-phase contact candidate generation
/// and certified narrow-phase clearance queries, supporting uniform thermal
/// dilation `1 + linear_strain` about an explicit body-frame fixed point.
#[derive(Clone, Debug)]
pub struct PositionedConvexPart {
    id: u64,
    name: &'static str,
    world_vertices: Vec<Point3>,
    interior: Point3,
    slack: f64,
}

impl PositionedConvexPart {
    /// Construct a positioned convex hull from local-frame vertices, an SE(3)
    /// world pose, a local thermal fixed point, and uniform linear thermal strain
    /// `linear_strain = ∫ α(T) dT` (`0.0` at reference temperature).
    pub fn new(
        id: u64,
        name: &'static str,
        local_vertices_m: &[Vec3],
        world_from_body: Se3,
        thermal_fixed_point_m: Vec3,
        linear_strain: f64,
    ) -> Result<Self, LoweringGeometryError> {
        let scale = 1.0 + linear_strain;
        if local_vertices_m.is_empty() || !finite_vec3(thermal_fixed_point_m) || !positive(scale) {
            return Err(LoweringGeometryError::Invalid(
                "convex part requires nonempty vertices, finite fixed point, and 1 + strain > 0",
            ));
        }
        let rot = world_from_body.rotation().matrix();
        let trans = world_from_body.translation();
        let mut world_vertices = Vec::with_capacity(local_vertices_m.len());
        let mut sum = Vec3::new(0.0, 0.0, 0.0);
        let mut max_coord = 0.0f64;

        for &v in local_vertices_m {
            if !finite_vec3(v) {
                return Err(LoweringGeometryError::Invalid(
                    "convex part vertex must be finite",
                ));
            }
            let dilated = thermal_fixed_point_m + (v - thermal_fixed_point_m).scale(scale);
            let w = rot.apply(dilated) + trans;
            if !finite_vec3(w) {
                return Err(LoweringGeometryError::Invalid(
                    "transformed convex part vertex overflowed",
                ));
            }
            max_coord = max_coord.max(w.x.abs()).max(w.y.abs()).max(w.z.abs());
            sum = sum + w;
            world_vertices.push(Point3::new(w.x, w.y, w.z));
        }
        let c = sum.scale(1.0 / (world_vertices.len() as f64));
        // Conservative support slack covering finite vertex dot products.
        let slack = (max_coord.max(1.0) * 2f64.powi(-44)).next_up();
        Ok(Self {
            id,
            name,
            world_vertices,
            interior: Point3::new(c.x, c.y, c.z),
            slack,
        })
    }

    /// Stable object identifier for canonical broad-phase pair ordering.
    #[must_use]
    pub const fn id(&self) -> u64 {
        self.id
    }

    /// Conservative world-frame AABB padded outward by `padding_m >= 0`.
    pub fn world_aabb(&self, padding_m: f64) -> Result<Aabb, LoweringGeometryError> {
        if !(padding_m.is_finite() && padding_m >= 0.0) {
            return Err(LoweringGeometryError::Invalid(
                "AABB padding must be finite and nonnegative",
            ));
        }
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut min_z = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        let mut max_z = f64::NEG_INFINITY;
        for &p in &self.world_vertices {
            min_x = min_x.min(p.x);
            min_y = min_y.min(p.y);
            min_z = min_z.min(p.z);
            max_x = max_x.max(p.x);
            max_y = max_y.max(p.y);
            max_z = max_z.max(p.z);
        }
        let lo = Point3::new(min_x - padding_m, min_y - padding_m, min_z - padding_m);
        let hi = Point3::new(max_x + padding_m, max_y + padding_m, max_z + padding_m);
        if !([lo.x, lo.y, lo.z, hi.x, hi.y, hi.z]
            .into_iter()
            .all(f64::is_finite))
        {
            return Err(LoweringGeometryError::Invalid("padded AABB overflowed"));
        }
        Ok(Aabb::new(lo, hi))
    }
}

impl ConvexSupportMap for PositionedConvexPart {
    fn support_point(&self, direction: fs_geom::Vec3) -> Point3 {
        let mut best = self.world_vertices[0];
        let mut best_dot = best.x * direction.x + best.y * direction.y + best.z * direction.z;
        for &p in &self.world_vertices[1..] {
            let d = p.x * direction.x + p.y * direction.y + p.z * direction.z;
            if d > best_dot {
                best_dot = d;
                best = p;
            }
        }
        best
    }

    fn interior_point(&self) -> Point3 {
        self.interior
    }

    fn support_slack(&self) -> f64 {
        self.slack
    }

    fn name(&self) -> &'static str {
        self.name
    }
}

/// Certified clearance verdict wrapping [`fs_query::ConvexSeparation`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClearanceVerdict {
    /// Certified lower bound on Euclidean clearance [m] (`>= 0`).
    pub gap_lo_m: f64,
    /// Certified upper bound on Euclidean clearance [m].
    pub gap_hi_m: f64,
    /// True iff `gap_lo_m > 0` proves the two parts are strictly separated.
    pub separation_proven: bool,
    /// Closest witness point on part A [m].
    pub witness_a_m: Vec3,
    /// Closest witness point on part B [m].
    pub witness_b_m: Vec3,
    /// Frank–Wolfe iterations spent in `fs-query`.
    pub iterations: u32,
}

impl From<ConvexSeparation> for ClearanceVerdict {
    fn from(s: ConvexSeparation) -> Self {
        Self {
            gap_lo_m: s.lo,
            gap_hi_m: s.hi,
            separation_proven: s.separation_proven,
            witness_a_m: Vec3::new(s.witness_a[0], s.witness_a[1], s.witness_a[2]),
            witness_b_m: Vec3::new(s.witness_b[0], s.witness_b[1], s.witness_b[2]),
            iterations: s.iterations,
        }
    }
}

/// Generate all deterministic broad-phase contact candidates among positioned
/// parts within `clearance_padding_m` by delegating to
/// [`fs_contact::broad_phase::sweep_candidates`].
pub fn contact_candidates(
    parts: &[PositionedConvexPart],
    clearance_padding_m: f64,
    config: SweepConfig,
    cancelled: impl FnMut() -> bool,
) -> Result<SweepReport, LoweringGeometryError> {
    let mut items = Vec::with_capacity(parts.len());
    for part in parts {
        items.push(SweepItem {
            id: part.id(),
            bounds: part.world_aabb(clearance_padding_m)?,
        });
    }
    Ok(sweep_candidates(&items, config, cancelled)?)
}

/// Compute a certified Euclidean clearance enclosure between two positioned
/// convex parts by delegating to [`fs_query::convex_separation`].
pub fn part_clearance(
    a: &PositionedConvexPart,
    b: &PositionedConvexPart,
    max_iterations: u32,
    cx: &Cx<'_>,
) -> Result<ClearanceVerdict, LoweringGeometryError> {
    let sep = convex_separation(a, b, max_iterations, cx)?;
    Ok(ClearanceVerdict::from(sep))
}
