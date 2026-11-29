//! Material-independent volume moments; no named shape implies a material.
use std::collections::BTreeMap;

use fs_ga::{Mat3, Se3, Vec3};
use fs_mbd::articulated::SpatialInertia;
use crate::{MaterialInertiaError, positive};

/// Conservative geometric error bounds for tetrahedral mesh mass-property
/// integration, derived from the actual exterior boundary mesh and a supplied
/// surface Hausdorff error bound `ε_h >= 0` [m].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshMomentBounds {
    /// Total exterior surface area `∫_∂Ω dA` [m²] of the tetrahedral mesh.
    pub boundary_area_m2: f64,
    /// Exterior second-moment surface integral `∫_∂Ω |r - c|² dA` [m⁴] about
    /// the mesh centroid `c`.
    pub boundary_second_moment_m4: f64,
    /// Supplied surface Hausdorff bound `ε_h` [m].
    pub surface_hausdorff_m: f64,
    /// Conservative first-order volume error bound `boundary_area_m2 * ε_h` [m³].
    pub volume_error_bound_m3: f64,
    /// Conservative inertia trace/component error bound
    /// `boundary_second_moment_m4 * ε_h` [m⁵].
    pub inertia_error_bound_m5: f64,
}

/// Integral geometry of a uniform region, expressed in an explicit body frame.
/// The tensor is integral (|r-c|² 1 - (r-c)(r-c)^T) dV [m5], NOT kg m2.
/// Multiplication by source density yields the existing centroidal mass inertia.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VolumeMoments {
    volume_m3: f64,
    centroid_m: Vec3,
    inertia_m5: Mat3,
}
impl VolumeMoments {
    /// Admit geometry supplied by an analytic shape or a mesh integration owner.
    /// Numeric inertia consistency is checked by the existing dynamics owner;
    /// this does not prove mesh coverage, absence of overlap or geometric accuracy.
    pub fn new(volume_m3: f64, centroid_m: Vec3, inertia_m5: Mat3)
        -> Result<Self, MaterialInertiaError> {
        let checked = SpatialInertia::new(volume_m3, centroid_m, inertia_m5)?;
        Ok(Self { volume_m3, centroid_m, inertia_m5: checked.inertia_com() })
    }
    /// Volume [m3].
    pub const fn volume_m3(self) -> f64 { self.volume_m3 }
    /// Geometric centroid in the body frame [m].
    pub const fn centroid_m(self) -> Vec3 { self.centroid_m }
    /// Centroidal volume-inertia tensor in the body frame [m5].
    pub const fn inertia_m5(self) -> Mat3 { self.inertia_m5 }

    /// Centered solid sphere with explicit radius [m]. The volume and all three
    /// centroidal moments come from this SAME geometry, before material density.
    pub fn sphere(radius_m: f64) -> Result<Self, MaterialInertiaError> {
        if !positive(radius_m) {
            return Err(MaterialInertiaError::Invalid("sphere radius must be finite and positive"));
        }
        let volume = (4.0 * core::f64::consts::PI / 3.0) * radius_m * radius_m * radius_m;
        let moment = (2.0 / 5.0) * volume * radius_m * radius_m;
        Self::new(volume, Vec3::new(0.0, 0.0, 0.0), Mat3 { m: [
            moment, 0.0, 0.0, 0.0, moment, 0.0, 0.0, 0.0, moment,
        ] })
    }

    /// Centered solid ellipsoid with positive semiaxes [m]. Principal volume
    /// moments are V*(b²+c²)/5 and cyclic permutations. Use `transformed` to
    /// express the SAME geometry and its complete tensor in another body frame.
    pub fn ellipsoid(semiaxes_m: Vec3) -> Result<Self, MaterialInertiaError> {
        let [a, b, c] = [semiaxes_m.x, semiaxes_m.y, semiaxes_m.z];
        if ![a, b, c].into_iter().all(positive) {
            return Err(MaterialInertiaError::Invalid(
                "ellipsoid semiaxes must be finite and positive",
            ));
        }
        let volume = (4.0 * core::f64::consts::PI / 3.0) * a * b * c;
        Self::new(
            volume,
            Vec3::new(0.0, 0.0, 0.0),
            Mat3 {
                m: [
                    (volume / 5.0) * (b * b + c * c),
                    0.0,
                    0.0,
                    0.0,
                    (volume / 5.0) * (a * a + c * c),
                    0.0,
                    0.0,
                    0.0,
                    (volume / 5.0) * (a * a + b * b),
                ],
            },
        )
    }

    /// Centered axis-aligned solid cuboid with explicit full side lengths [m].
    pub fn cuboid(sides_m: Vec3) -> Result<Self, MaterialInertiaError> {
        let [x, y, z] = [sides_m.x, sides_m.y, sides_m.z];
        if ![x, y, z].into_iter().all(positive) {
            return Err(MaterialInertiaError::Invalid("cuboid side lengths must be finite and positive"));
        }
        let v = x*y*z;
        Self::new(v, Vec3::new(0.0, 0.0, 0.0), Mat3 { m: [
            (v/12.0)*(y*y+z*z), 0.0, 0.0,
            0.0, (v/12.0)*(x*x+z*z), 0.0,
            0.0, 0.0, (v/12.0)*(x*x+y*y),
        ] })
    }

    /// Centered solid circular cylinder with its axis along body z [m].
    pub fn cylinder(radius_m: f64, length_m: f64) -> Result<Self, MaterialInertiaError> {
        Self::hollow_cylinder(0.0, radius_m, length_m)
    }

    /// Centered circular tube with its axis along body z: the region between
    /// radii `inner_radius_m` (zero gives the solid cylinder) and
    /// `outer_radius_m`, over the full `length_m` [m]. V = pi (R² - r²) L,
    /// axial moment V (R² + r²) / 2, transverse moments V (3 (R² + r²) + L²) / 12.
    pub fn hollow_cylinder(
        inner_radius_m: f64,
        outer_radius_m: f64,
        length_m: f64,
    ) -> Result<Self, MaterialInertiaError> {
        let [r, big_r, l] = [inner_radius_m, outer_radius_m, length_m];
        if !(positive(big_r) && positive(l) && r.is_finite() && r >= 0.0 && r < big_r) {
            return Err(MaterialInertiaError::Invalid(
                "cylinder needs finite positive outer radius and length and 0 <= inner < outer",
            ));
        }
        let squares = big_r * big_r + r * r;
        let volume = core::f64::consts::PI * (big_r - r) * (big_r + r) * l;
        let transverse = (volume / 12.0) * (3.0 * squares + l * l);
        let axial = (volume / 2.0) * squares;
        let tensor = [transverse, 0.0, 0.0, 0.0, transverse, 0.0, 0.0, 0.0, axial];
        Self::new(volume, Vec3::new(0.0, 0.0, 0.0), Mat3 { m: tensor })
    }

    /// Exact polynomial volume moments of a nondegenerate straight tetrahedron.
    /// Vertex order does not choose mass sign. Vertices are in metres in the
    /// destination body frame. A tetrahedral partition may assign different
    /// material cards to different cells without changing a dynamics equation.
    /// Integration is analytic; floating-point geometry is not certified exact.
    pub fn tetrahedron(vertices_m: [Vec3; 4]) -> Result<Self, MaterialInertiaError> {
        if vertices_m.iter().any(|v| ![v.x, v.y, v.z].into_iter().all(f64::is_finite)) {
            return Err(MaterialInertiaError::Invalid("tetrahedron vertices must be finite"));
        }
        let origin = vertices_m[0];
        let offsets = vertices_m.map(|v| v - origin);
        let volume = offsets[1].dot(offsets[2].cross(offsets[3])).abs() / 6.0;
        let offset_center = (offsets[1] + offsets[2] + offsets[3]).scale(0.25);
        let center = origin + offset_center;
        let mut inertia = Mat3 { m: [0.0; 9] };
        // E[(r-c)(r-c)^T] = sum_i (v_i-c)(v_i-c)^T / 20.
        for offset in offsets {
            let d = offset - offset_center;
            let [x, y, z] = [d.x, d.y, d.z];
            let terms = [y*y+z*z, -x*y, -x*z, -x*y, x*x+z*z, -y*z, -x*z, -y*z, x*x+y*y];
            for (entry, term) in inertia.m.iter_mut().zip(terms) { *entry += (volume/20.0)*term; }
        }
        Self::new(volume, center, inertia)
    }

    /// Combine an exact partition of nondegenerate straight tetrahedra into one
    /// uniform-density [`VolumeMoments`] via exact per-cell simplex moments and
    /// centroidal parallel-axis shifts (no origin-tensor subtraction).
    ///
    /// Canonical sorted cell order ensures permutation invariance across input
    /// tetrahedron orderings. Non-overlapping coverage remains a caller obligation.
    pub fn tetrahedral_mesh(
        vertices_m: &[Vec3],
        tetrahedra: &[[usize; 4]],
    ) -> Result<Self, MaterialInertiaError> {
        if vertices_m.len() < 4 || tetrahedra.is_empty() {
            return Err(MaterialInertiaError::Invalid(
                "tetrahedral mesh requires at least 4 vertices and 1 tetrahedron",
            ));
        }
        for &v in vertices_m {
            if ![v.x, v.y, v.z].into_iter().all(f64::is_finite) {
                return Err(MaterialInertiaError::Invalid(
                    "tetrahedral mesh vertices must be finite",
                ));
            }
        }
        let mut cells: Vec<[usize; 4]> = Vec::with_capacity(tetrahedra.len());
        for &tet in tetrahedra {
            let mut sorted = tet;
            sorted.sort_unstable();
            if sorted[3] >= vertices_m.len()
                || sorted.windows(2).any(|w| w[0] == w[1])
            {
                return Err(MaterialInertiaError::Invalid(
                    "tetrahedron needs four distinct valid vertex indices",
                ));
            }
            cells.push(sorted);
        }
        cells.sort_unstable();
        if cells.windows(2).any(|w| w[0] == w[1]) {
            return Err(MaterialInertiaError::Invalid(
                "tetrahedral mesh contains duplicate tetrahedra",
            ));
        }

        let mut parts: Vec<Self> = Vec::with_capacity(cells.len());
        let mut total_vol = 0.0;
        let mut weighted_c = Vec3::new(0.0, 0.0, 0.0);
        for tet in &cells {
            let part = Self::tetrahedron(tet.map(|idx| vertices_m[idx]))?;
            let v = part.volume_m3();
            total_vol += v;
            weighted_c = weighted_c + part.centroid_m().scale(v);
            parts.push(part);
        }
        if !positive(total_vol) {
            return Err(MaterialInertiaError::Invalid(
                "tetrahedral mesh total volume is not positive",
            ));
        }
        let center = weighted_c.scale(1.0 / total_vol);
        let mut inertia = Mat3 { m: [0.0; 9] };
        for part in parts {
            let v = part.volume_m3();
            let d = part.centroid_m() - center;
            let [x, y, z] = [d.x, d.y, d.z];
            let shift = [
                y * y + z * z, -x * y, -x * z,
                -x * y, x * x + z * z, -y * z,
                -x * z, -y * z, x * x + y * y,
            ];
            for ((dst, own), s) in inertia.m.iter_mut().zip(part.inertia_m5().m).zip(shift) {
                *dst += own + v * s;
            }
        }
        Self::new(total_vol, center, inertia)
    }

    /// Integrate a tetrahedral mesh via [`Self::tetrahedral_mesh`] and compute
    /// conservative surface-shell geometric error bounds from the exterior
    /// boundary triangles and a supplied Hausdorff surface error `surface_hausdorff_m >= 0`.
    pub fn tetrahedral_mesh_with_error_bound(
        vertices_m: &[Vec3],
        tetrahedra: &[[usize; 4]],
        surface_hausdorff_m: f64,
    ) -> Result<(Self, MeshMomentBounds), MaterialInertiaError> {
        if !(surface_hausdorff_m.is_finite() && surface_hausdorff_m >= 0.0) {
            return Err(MaterialInertiaError::Invalid(
                "surface Hausdorff error bound must be finite and nonnegative",
            ));
        }
        let moments = Self::tetrahedral_mesh(vertices_m, tetrahedra)?;
        let c = moments.centroid_m();

        // Count face incidences across all tetrahedra; exterior boundary faces
        // appear exactly once.
        let mut face_counts: BTreeMap<[usize; 3], usize> = BTreeMap::new();
        for &tet in tetrahedra {
            let mut s = tet;
            s.sort_unstable();
            for face in [
                [s[0], s[1], s[2]],
                [s[0], s[1], s[3]],
                [s[0], s[2], s[3]],
                [s[1], s[2], s[3]],
            ] {
                *face_counts.entry(face).or_insert(0) += 1;
            }
        }

        let mut boundary_area = 0.0;
        let mut boundary_r2_area = 0.0;
        let mut boundary_shell_r2_area = 0.0;
        for (face, count) in face_counts {
            if count > 2 {
                return Err(MaterialInertiaError::Invalid(
                    "tetrahedral mesh has a non-manifold face shared by more than two tetrahedra",
                ));
            }
            if count != 1 {
                continue;
            }
            let a = vertices_m[face[0]];
            let b = vertices_m[face[1]];
            let d = vertices_m[face[2]];
            let area = 0.5 * (b - a).cross(d - a).norm();
            if !(area.is_finite() && area > 0.0) {
                continue;
            }
            // Exact integral of |r - c|^2 over triangle (a, b, d):
            // area * (|da|^2 + |db|^2 + |dd|^2 + da·db + db·dd + dd·da) / 6.
            let da = a - c;
            let db = b - c;
            let dd = d - c;
            let r2_mean = ((da.dot(da)
                + db.dot(db)
                + dd.dot(dd)
                + da.dot(db)
                + db.dot(dd)
                + dd.dot(da))
                / 6.0)
                .max(0.0);
            let r_rms = r2_mean.sqrt();
            // By triangle inequality + Cauchy-Schwarz, a point displaced outward by
            // at most δ = surface_hausdorff_m satisfies ∫(|r-c|+δ)² dA <= A*(r_rms + δ)².
            let r_shell = r_rms + surface_hausdorff_m;
            boundary_area += area;
            boundary_r2_area += area * r2_mean;
            boundary_shell_r2_area += area * r_shell * r_shell;
        }
        let volume_error_bound_m3 = boundary_area * surface_hausdorff_m;
        let inertia_error_bound_m5 = boundary_shell_r2_area * surface_hausdorff_m;
        if !(volume_error_bound_m3.is_finite() && inertia_error_bound_m5.is_finite()) {
            return Err(MaterialInertiaError::Invalid(
                "mesh error bound arithmetic overflowed",
            ));
        }
        Ok((
            moments,
            MeshMomentBounds {
                boundary_area_m2: boundary_area,
                boundary_second_moment_m4: boundary_r2_area,
                surface_hausdorff_m,
                volume_error_bound_m3,
                inertia_error_bound_m5,
            },
        ))
    }

    /// Place the geometry using the same validated SE(3) owner as dynamics.
    /// Rotation acts on the complete tensor; translation acts on the centroid.
    /// No parallel-axis shift is added to a tensor that is still centroidal.
    pub fn transformed(self, body_from_region: Se3) -> Result<Self, MaterialInertiaError> {
        let r = body_from_region.rotation().matrix();
        Self::new(self.volume_m3,
            r.apply(self.centroid_m) + body_from_region.translation(),
            r.compose(self.inertia_m5).compose(r.transpose()))
    }

    pub(crate) fn with_density(self, density: f64) -> Result<SpatialInertia, MaterialInertiaError> {
        if !positive(density) { return Err(MaterialInertiaError::Invalid("density must be finite and positive")); }
        let mut tensor = self.inertia_m5;
        for entry in &mut tensor.m { *entry *= density; }
        Ok(SpatialInertia::new(self.volume_m3*density, self.centroid_m, tensor)?)
    }
}
