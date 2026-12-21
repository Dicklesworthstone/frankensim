//! 3D exterior potential flow: constant SOURCE panels with collocation
//! Neumann conditions. The influence matrix row is
//! `A_ij = n_i · ∇_x G(x_i, y_j) · area_j` with the flat-panel
//! centroid approximation for well-separated pairs and the outside-limit
//! jump `-σ/2` on the diagonal — a documented screening-grade
//! discretization whose measured convergence on the sphere IS the
//! gate. The GMRES matvec runs three fs-fmm passes (the gradient's
//! components are each a smooth kernel) dotted with target normals;
//! the dense assembly is the oracle it must match.

use crate::BemError;
use fs_exec::Cx;
use fs_fmm::{Fmm, Kernel};
use fs_geom::Point3;
use fs_rep_mesh::shapes::icosphere;
use fs_solver::gcro_dr::{
    GcroDrConfig, GcroDrError, GcroDrFallibleError, GcroDrState, RecycledSubspace,
};
use fs_solver::hmatrix::{
    HMatrixBuildBudget, HMatrixCertificate, HMatrixError, HMatrixInverse, HMatrixWorkspace,
    RefinedSolveReport,
};
use fs_solver::krylov::{GmresState, ResidualClaim, SolveReport};
use fs_solver::op::LinearOp;
use std::cell::RefCell;

/// Largest generated sphere panelization admitted by the v1 constructors.
pub const MAX_SURFACE_PANELS: usize = 81_920;
/// Largest dense influence matrix admitted by the v1 oracle path.
pub const MAX_DENSE_PANELS: usize = 2_048;
/// Largest subdivision count whose 20 * 4^s triangle count is admitted.
pub const MAX_ICOSPHERE_SUBDIVISIONS: u32 = 6;
const FMM_LEAF_CAPACITY: usize = 40;
const MIN_SPHERE_RADIUS: f64 = 1.0e-12;
const MAX_SPHERE_RADIUS: f64 = 1.0e50;
const MAX_ABS_SURFACE_COORDINATE: f64 = 1.0e100;
const MAX_PANEL_AREA: f64 = 1.0e200;

/// Greatest distance between points on a triangle is its longest edge.
/// Keep this geometric scale shared by closed panels and open screens.
pub(crate) fn triangle_diameter(triangle: [[f64; 3]; 3]) -> f64 {
    let mut maximum_squared = 0.0_f64;
    for edge in 0..3 {
        let a = triangle[edge];
        let b = triangle[(edge + 1) % 3];
        let delta = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        // Admitted coordinates are bounded by 1e100 (1e9 for open panels),
        // so these squared distances cannot overflow. One square root avoids
        // platform libm hypot and its repeated work during geometry import.
        let squared = delta[0].mul_add(delta[0], delta[1].mul_add(delta[1], delta[2] * delta[2]));
        maximum_squared = maximum_squared.max(squared);
    }
    maximum_squared.sqrt()
}

/// A converged exterior solve and its full Krylov evidence.
#[derive(Debug, Clone)]
pub struct ExteriorSolution {
    /// Source density per surface panel.
    pub sigma: Vec<f64>,
    /// Full convergence report, including residual history.
    pub report: SolveReport,
}

/// Exterior solve refusal. Unconverged iterates remain inspectable evidence,
/// but cannot be mistaken for an ordinary successful solution.
#[derive(Debug, Clone)]
pub enum ExteriorSolveError {
    /// Invalid input or an inadmissible BEM/FMM work request.
    Input(BemError),
    /// GMRES exhausted or broke down before satisfying the tolerance.
    NotConverged {
        /// Last iterate, exposed for diagnosis only.
        sigma: Vec<f64>,
        /// Full solver report and stall diagnosis.
        report: SolveReport,
    },
    /// The fallible FMM-backed operator refused an application during GMRES.
    OperatorRefused {
        /// First operator error.
        source: BemError,
        /// Last iterate, exposed for diagnosis only.
        sigma: Vec<f64>,
        /// Solver state at refusal.
        report: SolveReport,
    },
}

impl core::fmt::Display for ExteriorSolveError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Input(source) => write!(f, "exterior solve input rejected: {source}"),
            Self::NotConverged { report, .. } => write!(
                f,
                "exterior GMRES did not converge after {} iterations (relative residual {}, diagnosis {:?})",
                report.iters, report.rel_residual, report.diagnosis
            ),
            Self::OperatorRefused { source, report, .. } => write!(
                f,
                "exterior FMM operator refused after {} iterations: {source}",
                report.iters
            ),
        }
    }
}

impl std::error::Error for ExteriorSolveError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Input(source) | Self::OperatorRefused { source, .. } => Some(source),
            Self::NotConverged { .. } => None,
        }
    }
}

impl From<BemError> for ExteriorSolveError {
    fn from(source: BemError) -> Self {
        Self::Input(source)
    }
}

/// One TRUE gradient component of the Laplace kernel:
/// `∂G/∂x_c = −(x_c − y_c)/(4π|x−y|³)` — sign conventions verified by
/// the uniform-sphere Gauss identity in the battery (row action on
/// ones ≈ −1).
struct GradKernel {
    c: usize,
}

static GRAD_KERNELS: [GradKernel; 3] = [GradKernel { c: 0 }, GradKernel { c: 1 }, GradKernel { c: 2 }];

impl Kernel for GradKernel {
    fn eval(&self, x: [f64; 3], y: [f64; 3]) -> f64 {
        let d = [x[0] - y[0], x[1] - y[1], x[2] - y[2]];
        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if r2 < 1e-300 {
            return 0.0;
        }
        let r = r2.sqrt();
        -d[self.c] / (4.0 * std::f64::consts::PI * r2 * r)
    }
}

/// A panelized closed surface: centroids, outward normals, areas, and optional
/// exact triangle geometry.
#[derive(Debug, Clone)]
pub struct SpherePanels {
    /// Panel centroids.
    centroids: Vec<[f64; 3]>,
    /// Outward unit normals.
    normals: Vec<[f64; 3]>,
    /// Panel areas.
    areas: Vec<f64>,
    /// Exact oriented triangle vertices when the producer retained them.
    ///
    /// The legacy centroid constructor leaves this absent. Helmholtz radiation
    /// uses it for singular and near-singular panel integration when present.
    triangles: Option<Vec<[[f64; 3]; 3]>>,
    /// Computed once from immutable geometry for repeated frequency queries.
    resolution_length: f64,
}

impl SpherePanels {
    /// Construct a panel surface from parallel centroid/normal/area vectors.
    pub fn new(
        centroids: Vec<[f64; 3]>,
        normals: Vec<[f64; 3]>,
        areas: Vec<f64>,
    ) -> Result<Self, BemError> {
        let resolution_length = areas.iter().copied().fold(0.0_f64, f64::max).sqrt();
        let panels = Self {
            centroids,
            normals,
            areas,
            triangles: None,
            resolution_length,
        };
        panels.validate()?;
        Ok(panels)
    }

    /// Sample the six sides of a structured volume grid. Return each oriented
    /// triangle's original node indices in panel order for field transfer.
    ///
    /// `counts` are cell counts, with the last index varying fastest. Each
    /// stride must divide its count. The supplied coordinates may be rotated
    /// or deformed. The caller supplies a right-handed grid whose sampled
    /// faces remain unfolded. Winding follows the logical axes. Each quad
    /// uses its shorter physical diagonal (first to third vertex on ties).
    pub fn from_structured_grid(
        nodes: &[[f64; 3]],
        counts: [usize; 3],
        stride: [usize; 3],
    ) -> Result<(Self, Vec<[usize; 3]>), BemError> {
        for (count, step) in counts.into_iter().zip(stride) {
            if count == 0 || step == 0 || !count.is_multiple_of(step) {
                return Err(BemError::InvalidScalar {
                    name: "grid stride",
                    value: step as f64,
                    requirement: "positive divisor of a positive cell count",
                });
            }
        }
        let expected = counts
            .into_iter()
            .try_fold(1_usize, |n, m| n.checked_mul(m.checked_add(1)?))
            .ok_or(BemError::WorkEnvelopeExceeded {
                operation: "structured grid nodes",
                requested: usize::MAX,
                max: nodes.len(),
            })?;
        if nodes.len() != expected {
            return Err(BemError::VectorLength {
                field: "structured grid nodes",
                expected,
                actual: nodes.len(),
            });
        }
        let cells = core::array::from_fn(|a| counts[a] / stride[a]);
        let [x, y, z] = cells;
        // The sum is bounded by (x+1)(y+1)(z+1), checked above.
        let panels = (x * y + y * z + z * x).saturating_mul(4);
        if panels > MAX_SURFACE_PANELS {
            return Err(BemError::WorkEnvelopeExceeded {
                operation: "structured grid panels",
                requested: panels,
                max: MAX_SURFACE_PANELS,
            });
        }
        let index = |[i, j, k]: [usize; 3]| {
            (i * stride[0] * (counts[1] + 1) + j * stride[1]) * (counts[2] + 1) + k * stride[2]
        };
        let squared = |i: usize, j: usize| {
            let (p, q) = (nodes[i], nodes[j]);
            (0..3).map(|k| (p[k] - q[k]) * (p[k] - q[k])).sum::<f64>()
        };
        let mut faces = Vec::new();
        let mut triangles = Vec::new();
        let allocation = |_| BemError::AllocationFailed {
            operation: "structured grid boundary",
        };
        faces.try_reserve_exact(panels).map_err(allocation)?;
        triangles.try_reserve_exact(panels).map_err(allocation)?;
        for (axis, [u, v]) in [[1, 2], [0, 2], [0, 1]].into_iter().enumerate() {
            for high in [false, true] {
                for i in 0..cells[u] {
                    for j in 0..cells[v] {
                        let mut q = [0; 3];
                        q[axis] = if high { cells[axis] } else { 0 };
                        q[u] = i;
                        q[v] = j;
                        let a = index(q);
                        q[u] += 1;
                        let b = index(q);
                        q[v] += 1;
                        let c = index(q);
                        q[u] -= 1;
                        let d = index(q);
                        let pair = if squared(b, d) < squared(a, c) {
                            [[a, b, d], [b, c, d]]
                        } else {
                            [[a, b, c], [a, c, d]]
                        };
                        for mut face in pair {
                            // e_y × e_z = e_x, e_x × e_z = -e_y, e_x × e_y = e_z.
                            if high != (axis != 1) {
                                face.swap(1, 2);
                            }
                            faces.push(face);
                            triangles.push(face.map(|id| nodes[id]));
                        }
                    }
                }
            }
        }
        Ok((Self::from_triangles(triangles)?, faces))
    }

    /// Construct a panel surface from exact outward-oriented triangles.
    ///
    /// Centroids, unit normals, and areas are derived once from the supplied
    /// geometry so the integral operator and its panel metadata cannot drift.
    pub fn from_triangles(triangles: Vec<[[f64; 3]; 3]>) -> Result<Self, BemError> {
        if triangles.is_empty() || triangles.len() > MAX_SURFACE_PANELS {
            return Err(BemError::InvalidPanelCount {
                count: triangles.len(),
                min: 1,
                max: MAX_SURFACE_PANELS,
                even_required: false,
            });
        }
        let mut centroids = Vec::new();
        let mut normals = Vec::new();
        let mut areas = Vec::new();
        for (values, operation) in [
            (&mut centroids, "triangle centroids"),
            (&mut normals, "triangle normals"),
        ] {
            values
                .try_reserve_exact(triangles.len())
                .map_err(|_| BemError::AllocationFailed { operation })?;
        }
        areas
            .try_reserve_exact(triangles.len())
            .map_err(|_| BemError::AllocationFailed {
                operation: "triangle areas",
            })?;
        let mut resolution_length = 0.0_f64;
        for (index, &[a, b, c]) in triangles.iter().enumerate() {
            if a.into_iter()
                .chain(b)
                .chain(c)
                .any(|value| !value.is_finite() || value.abs() > MAX_ABS_SURFACE_COORDINATE)
            {
                return Err(BemError::InvalidSurfacePanel {
                    index,
                    field: "triangle vertex",
                });
            }
            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let cross = [
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0],
            ];
            let double_area = cross[0]
                .mul_add(cross[0], cross[1].mul_add(cross[1], cross[2] * cross[2]))
                .sqrt();
            if !(double_area.is_finite() && double_area > 0.0) {
                return Err(BemError::InvalidSurfacePanel {
                    index,
                    field: "nondegenerate triangle",
                });
            }
            resolution_length = resolution_length.max(triangle_diameter([a, b, c]));
            centroids.push([
                (a[0] + b[0] + c[0]) / 3.0,
                (a[1] + b[1] + c[1]) / 3.0,
                (a[2] + b[2] + c[2]) / 3.0,
            ]);
            normals.push([
                cross[0] / double_area,
                cross[1] / double_area,
                cross[2] / double_area,
            ]);
            areas.push(0.5 * double_area);
        }
        let panels = Self {
            centroids,
            normals,
            areas,
            triangles: Some(triangles),
            resolution_length,
        };
        panels.validate()?;
        Ok(panels)
    }

    /// Panel centroids.
    #[must_use]
    pub fn centroids(&self) -> &[[f64; 3]] {
        &self.centroids
    }

    /// Outward unit normals.
    #[must_use]
    pub fn normals(&self) -> &[[f64; 3]] {
        &self.normals
    }

    /// Panel areas.
    #[must_use]
    pub fn areas(&self) -> &[f64] {
        &self.areas
    }

    /// Exact oriented triangle vertices, when retained by the producer.
    #[must_use]
    pub fn triangles(&self) -> Option<&[[[f64; 3]; 3]]> {
        self.triangles.as_deref()
    }

    /// Spatial scale used by wavelength admission, in the geometry's units.
    ///
    /// Retained triangles use their greatest edge length: small area cannot
    /// hide a long unresolved direction. Legacy centroid-only panels retain
    /// `sqrt(maximum area)`, which is an estimate for shape-regular cells and
    /// cannot establish resolution for unknown aspect ratios. The immutable
    /// geometry caches this value, so frequency sweeps need no panel scan.
    #[must_use]
    pub const fn resolution_length(&self) -> f64 {
        self.resolution_length
    }

    /// Panelize an icosphere (fs-rep-mesh) of given radius/subdivisions.
    pub fn icosphere(radius: f64, subdivisions: u32) -> Result<SpherePanels, BemError> {
        if !radius.is_finite() || !(MIN_SPHERE_RADIUS..=MAX_SPHERE_RADIUS).contains(&radius) {
            return Err(BemError::InvalidScalar {
                name: "sphere radius",
                value: radius,
                requirement: "finite and in [1e-12, 1e50]",
            });
        }
        if subdivisions > MAX_ICOSPHERE_SUBDIVISIONS {
            return Err(BemError::WorkEnvelopeExceeded {
                operation: "icosphere subdivisions",
                requested: subdivisions as usize,
                max: MAX_ICOSPHERE_SUBDIVISIONS as usize,
            });
        }
        let panel_count = 20usize.checked_mul(4usize.pow(subdivisions)).ok_or(
            BemError::WorkEnvelopeExceeded {
                operation: "icosphere panels",
                requested: usize::MAX,
                max: MAX_SURFACE_PANELS,
            },
        )?;
        if panel_count > MAX_SURFACE_PANELS {
            return Err(BemError::WorkEnvelopeExceeded {
                operation: "icosphere panels",
                requested: panel_count,
                max: MAX_SURFACE_PANELS,
            });
        }
        let soup = icosphere(Point3::new(0.0, 0.0, 0.0), radius, subdivisions);
        let mut triangles = Vec::new();
        triangles
            .try_reserve_exact(panel_count)
            .map_err(|_| BemError::AllocationFailed {
                operation: "sphere triangles",
            })?;
        for t in 0..soup.triangles.len() {
            let [a, b, c] = soup.tri(t);
            let mut triangle = [[a.x, a.y, a.z], [b.x, b.y, b.z], [c.x, c.y, c.z]];
            let cx = [
                (a.x + b.x + c.x) / 3.0,
                (a.y + b.y + c.y) / 3.0,
                (a.z + b.z + c.z) / 3.0,
            ];
            let u = [b.x - a.x, b.y - a.y, b.z - a.z];
            let v = [c.x - a.x, c.y - a.y, c.z - a.z];
            let n = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            // Outward (sphere centered at origin): flip if pointing in.
            if n[0] * cx[0] + n[1] * cx[1] + n[2] * cx[2] < 0.0 {
                triangle.swap(1, 2);
            }
            triangles.push(triangle);
        }
        SpherePanels::from_triangles(triangles)
    }

    /// Validate panel shape, finiteness, normal length, and work bounds.
    pub fn validate(&self) -> Result<(), BemError> {
        let n = self.centroids.len();
        if n == 0 || n > MAX_SURFACE_PANELS {
            return Err(BemError::InvalidPanelCount {
                count: n,
                min: 1,
                max: MAX_SURFACE_PANELS,
                even_required: false,
            });
        }
        if self.normals.len() != n {
            return Err(BemError::PanelDataLength {
                field: "panel normals",
                expected: n,
                actual: self.normals.len(),
            });
        }
        if self.areas.len() != n {
            return Err(BemError::PanelDataLength {
                field: "panel areas",
                expected: n,
                actual: self.areas.len(),
            });
        }
        if self
            .triangles
            .as_ref()
            .is_some_and(|triangles| triangles.len() != n)
        {
            return Err(BemError::PanelDataLength {
                field: "panel triangles",
                expected: n,
                actual: self.triangles.as_ref().map_or(0, Vec::len),
            });
        }
        for (i, ((centroid, normal), area)) in self
            .centroids
            .iter()
            .zip(&self.normals)
            .zip(&self.areas)
            .enumerate()
        {
            if centroid
                .iter()
                .any(|x| !x.is_finite() || x.abs() > MAX_ABS_SURFACE_COORDINATE)
            {
                return Err(BemError::InvalidSurfacePanel {
                    index: i,
                    field: "centroid",
                });
            }
            if normal.iter().any(|x| !x.is_finite()) {
                return Err(BemError::InvalidSurfacePanel {
                    index: i,
                    field: "normal",
                });
            }
            let norm2 = normal[0].mul_add(
                normal[0],
                normal[1].mul_add(normal[1], normal[2] * normal[2]),
            );
            if (norm2 - 1.0).abs() > 1e-8 {
                return Err(BemError::InvalidSurfacePanel {
                    index: i,
                    field: "unit normal",
                });
            }
            if !area.is_finite() || *area <= 0.0 || *area > MAX_PANEL_AREA {
                return Err(BemError::InvalidSurfacePanel {
                    index: i,
                    field: "area",
                });
            }
        }
        Ok(())
    }

    /// Dense influence matrix (row-major n×n): normal velocity at
    /// centroid i induced by unit source density on panel j.
    pub fn dense_matrix(&self) -> Result<Vec<f64>, BemError> {
        self.validate()?;
        let n = self.centroids.len();
        if n > MAX_DENSE_PANELS {
            return Err(BemError::WorkEnvelopeExceeded {
                operation: "dense 3D BEM panels",
                requested: n,
                max: MAX_DENSE_PANELS,
            });
        }
        let entries = n.checked_mul(n).ok_or(BemError::WorkEnvelopeExceeded {
            operation: "dense 3D BEM matrix",
            requested: usize::MAX,
            max: MAX_DENSE_PANELS * MAX_DENSE_PANELS,
        })?;
        let gk = [
            GradKernel { c: 0 },
            GradKernel { c: 1 },
            GradKernel { c: 2 },
        ];
        let mut a = zeroed_f64(entries, "dense 3D BEM matrix")?;
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    a[i * n + j] = -0.5; // outside-limit jump −σ/2
                    continue;
                }
                let mut v = 0.0;
                for (c, k) in gk.iter().enumerate() {
                    v += self.normals[i][c] * k.eval(self.centroids[i], self.centroids[j]);
                }
                a[i * n + j] = v * self.areas[j];
            }
        }
        if a.iter().any(|value| !value.is_finite()) {
            return Err(BemError::NonFiniteResult {
                operation: "dense 3D BEM matrix",
            });
        }
        Ok(a)
    }

    /// FMM-accelerated matvec of the SAME operator (three gradient
    /// passes dotted with target normals; the P2P near field inside
    /// fs-fmm keeps close pairs exact at centroid resolution).
    pub fn fmm_matvec(&self, sigma: &[f64], order: usize) -> Result<Vec<f64>, BemError> {
        self.validate()?;
        let n = self.centroids.len();
        validate_vector("source densities", sigma, n)?;
        Fmm::validate_request(&self.centroids, order, FMM_LEAF_CAPACITY)?;
        let weighted = weighted_charges(sigma, &self.areas)?;
        let mut out = zeroed_f64(n, "3D FMM panel output")?;
        for c in 0..3 {
            let k = GradKernel { c };
            let fmm = Fmm::new(
                &k,
                copied_points(&self.centroids, "3D FMM panel points")?,
                order,
                FMM_LEAF_CAPACITY,
            )?;
            let comp = fmm.potentials(&weighted)?;
            for i in 0..n {
                out[i] += self.normals[i][c] * comp[i];
            }
        }
        for i in 0..n {
            out[i] += -0.5 * sigma[i];
        }
        if out.iter().any(|value| !value.is_finite()) {
            return Err(BemError::NonFiniteResult {
                operation: "3D FMM panel matvec",
            });
        }
        Ok(out)
    }

    /// FMM-accelerated transpose matvec for the same nonsymmetric
    /// collocation operator. The panel area belongs to the column
    /// index, so the transpose uses normal-weighted source charges and
    /// applies the area at the target after swapping kernel arguments.
    pub fn fmm_transpose_matvec(&self, x: &[f64], order: usize) -> Result<Vec<f64>, BemError> {
        self.validate()?;
        let n = self.centroids.len();
        validate_vector("transpose values", x, n)?;
        Fmm::validate_request(&self.centroids, order, FMM_LEAF_CAPACITY)?;
        let mut out = zeroed_f64(n, "3D FMM transpose output")?;
        for c in 0..3 {
            let mut charges = Vec::new();
            charges
                .try_reserve_exact(n)
                .map_err(|_| BemError::AllocationFailed {
                    operation: "3D transpose charges",
                })?;
            charges.extend(
                x.iter()
                    .zip(&self.normals)
                    .map(|(xi, normal)| xi * normal[c]),
            );
            let k = GradKernel { c };
            let fmm = Fmm::new(
                &k,
                copied_points(&self.centroids, "3D FMM transpose points")?,
                order,
                FMM_LEAF_CAPACITY,
            )?;
            let comp = fmm.potentials(&charges)?;
            for (oi, (ci, area)) in out.iter_mut().zip(comp.iter().zip(&self.areas)) {
                *oi -= area * ci;
            }
        }
        for (oi, xi) in out.iter_mut().zip(x) {
            *oi += -0.5 * xi;
        }
        if out.iter().any(|value| !value.is_finite()) {
            return Err(BemError::NonFiniteResult {
                operation: "3D FMM transpose matvec",
            });
        }
        Ok(out)
    }
}

fn validate_vector(field: &'static str, values: &[f64], expected: usize) -> Result<(), BemError> {
    if values.len() != expected {
        return Err(BemError::VectorLength {
            field,
            expected,
            actual: values.len(),
        });
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(BemError::NonFiniteResult { operation: field });
    }
    Ok(())
}

fn weighted_charges(values: &[f64], areas: &[f64]) -> Result<Vec<f64>, BemError> {
    let mut weighted = Vec::new();
    weighted
        .try_reserve_exact(values.len())
        .map_err(|_| BemError::AllocationFailed {
            operation: "3D weighted source densities",
        })?;
    weighted.extend(values.iter().zip(areas).map(|(value, area)| value * area));
    if weighted.iter().any(|value| !value.is_finite()) {
        return Err(BemError::NonFiniteResult {
            operation: "3D weighted source densities",
        });
    }
    Ok(weighted)
}

fn zeroed_f64(len: usize, operation: &'static str) -> Result<Vec<f64>, BemError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| BemError::AllocationFailed { operation })?;
    values.resize(len, 0.0);
    Ok(values)
}

fn copied_points(points: &[[f64; 3]], operation: &'static str) -> Result<Vec<[f64; 3]>, BemError> {
    let mut copy = Vec::new();
    copy.try_reserve_exact(points.len())
        .map_err(|_| BemError::AllocationFailed { operation })?;
    copy.extend_from_slice(points);
    Ok(copy)
}

/// Reusable prepared 3D FMM exterior Laplace operator.
///
/// Builds the three gradient-component [`Fmm`] octrees (`x`, `y`, `z`) **once**
/// for a fixed [`SpherePanels`] surface and reuses them across every GMRES /
/// GCRO-DR / H-matrix-oracle matvec, transpose matvec, and surface-velocity
/// query without changing a single arithmetic operation.
pub struct PreparedExteriorFmm<'a> {
    panels: &'a SpherePanels,
    order: usize,
    fmm: [Fmm<'static>; 3],
}

impl<'a> PreparedExteriorFmm<'a> {
    /// Validate `panels` and construct the three reusable gradient FMM trees once.
    pub fn try_new(panels: &'a SpherePanels, order: usize) -> Result<Self, BemError> {
        panels.validate()?;
        Fmm::validate_request(&panels.centroids, order, FMM_LEAF_CAPACITY)?;
        let fmm_x = Fmm::new(
            &GRAD_KERNELS[0],
            copied_points(&panels.centroids, "3D prepared FMM points x")?,
            order,
            FMM_LEAF_CAPACITY,
        )?;
        let fmm_y = Fmm::new(
            &GRAD_KERNELS[1],
            copied_points(&panels.centroids, "3D prepared FMM points y")?,
            order,
            FMM_LEAF_CAPACITY,
        )?;
        let fmm_z = Fmm::new(
            &GRAD_KERNELS[2],
            copied_points(&panels.centroids, "3D prepared FMM points z")?,
            order,
            FMM_LEAF_CAPACITY,
        )?;
        Ok(Self {
            panels,
            order,
            fmm: [fmm_x, fmm_y, fmm_z],
        })
    }

    /// Underlying panel surface.
    #[must_use]
    pub const fn panels(&self) -> &'a SpherePanels {
        self.panels
    }

    /// Configured FMM Chebyshev interpolation order.
    #[must_use]
    pub const fn order(&self) -> usize {
        self.order
    }

    /// Number of surface panels.
    #[must_use]
    pub fn len(&self) -> usize {
        self.panels.centroids.len()
    }

    /// Returns `true` if there are no panels.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.panels.centroids.is_empty()
    }

    /// Matrix-vector product `A * sigma` bit-identical to [`SpherePanels::fmm_matvec`]
    /// using the prebuilt FMM octrees.
    pub fn apply(&self, sigma: &[f64]) -> Result<Vec<f64>, BemError> {
        let n = self.panels.centroids.len();
        validate_vector("source densities", sigma, n)?;
        let weighted = weighted_charges(sigma, &self.panels.areas)?;
        let mut out = zeroed_f64(n, "3D prepared FMM panel output")?;
        for c in 0..3 {
            let comp = self.fmm[c].potentials(&weighted)?;
            for i in 0..n {
                out[i] += self.panels.normals[i][c] * comp[i];
            }
        }
        for i in 0..n {
            out[i] += -0.5 * sigma[i];
        }
        if out.iter().any(|value| !value.is_finite()) {
            return Err(BemError::NonFiniteResult {
                operation: "3D prepared FMM panel matvec",
            });
        }
        Ok(out)
    }

    /// Transpose matrix-vector product `A^T * x` bit-identical to
    /// [`SpherePanels::fmm_transpose_matvec`] using the prebuilt FMM octrees.
    pub fn apply_transpose(&self, x: &[f64]) -> Result<Vec<f64>, BemError> {
        let n = self.panels.centroids.len();
        validate_vector("transpose values", x, n)?;
        let mut out = zeroed_f64(n, "3D prepared FMM transpose output")?;
        let mut charges = Vec::new();
        charges
            .try_reserve_exact(n)
            .map_err(|_| BemError::AllocationFailed {
                operation: "3D prepared transpose charges",
            })?;
        for c in 0..3 {
            charges.clear();
            charges.extend(
                x.iter()
                    .zip(&self.panels.normals)
                    .map(|(xi, normal)| xi * normal[c]),
            );
            let comp = self.fmm[c].potentials(&charges)?;
            for (oi, (ci, area)) in out.iter_mut().zip(comp.iter().zip(&self.panels.areas)) {
                *oi -= area * ci;
            }
        }
        for (oi, xi) in out.iter_mut().zip(x) {
            *oi += -0.5 * xi;
        }
        if out.iter().any(|value| !value.is_finite()) {
            return Err(BemError::NonFiniteResult {
                operation: "3D prepared FMM transpose matvec",
            });
        }
        Ok(out)
    }

    /// Solve `A * sigma = rhs` (or `A^T * sigma = rhs` when `transposed == true`)
    /// via restarted GMRES reusing the prebuilt FMM trees.
    #[expect(
        clippy::result_large_err,
        reason = "ExteriorSolveError preserves the last iterate and full SolveReport"
    )]
    pub fn solve_rhs(
        &self,
        rhs: &[f64],
        tol: f64,
        transposed: bool,
    ) -> Result<ExteriorSolution, ExteriorSolveError> {
        validate_tol(tol)?;
        let n = self.panels.centroids.len();
        validate_vector("exterior RHS", rhs, n)?;
        if rhs.iter().all(|value| *value == 0.0) {
            return Ok(ExteriorSolution {
                sigma: zeroed_f64(n, "zero-flow exterior solution")?,
                report: SolveReport::from_claim(
                    0,
                    ResidualClaim::TrueEuclidean(0.0),
                    tol,
                    Vec::new(),
                ),
            });
        }
        let op = PreparedFmmOp {
            prepared: self,
            first_error: RefCell::new(None),
        };
        let mut st = GmresState::new(rhs, 60.min(n));
        let report = st.run(&op, rhs, tol, 8, transposed);
        let sigma = st.x;
        if let Some(source) = op.first_error.into_inner() {
            return Err(ExteriorSolveError::OperatorRefused {
                source,
                sigma,
                report,
            });
        }
        if report.converged && sigma.iter().all(|value| value.is_finite()) {
            Ok(ExteriorSolution { sigma, report })
        } else {
            Err(ExteriorSolveError::NotConverged { sigma, report })
        }
    }

    /// Solve exterior Neumann flow for freestream `u_inf` reusing the prebuilt
    /// FMM trees (bit-identical to [`solve_exterior`]).
    #[expect(
        clippy::result_large_err,
        reason = "ExteriorSolveError preserves the last iterate and full SolveReport"
    )]
    pub fn solve_onset(
        &self,
        u_inf: [f64; 3],
        tol: f64,
    ) -> Result<ExteriorSolution, ExteriorSolveError> {
        validate_u_inf(u_inf)?;
        validate_tol(tol)?;
        let rhs = onset_rhs(self.panels, u_inf)?;
        self.solve_rhs(&rhs, tol, false)
    }

    /// Solve exterior Neumann flow for freestream `u_inf` using GCRO-DR
    /// recycled GMRES ([`GcroDrState::run_fallible_fn`]) with cooperative [`Cx`]
    /// cancellation and cross-solve [`RecycledSubspace`] deflation (ideal for
    /// angle-of-attack sweeps and multi-condition aerodynamic polar runs).
    #[expect(
        clippy::result_large_err,
        reason = "ExteriorSolveError preserves the last iterate and full SolveReport"
    )]
    pub fn solve_onset_recycled(
        &self,
        u_inf: [f64; 3],
        tol: f64,
        gcro_config: GcroDrConfig,
        subspace: &mut RecycledSubspace,
        cx: &Cx<'_>,
    ) -> Result<ExteriorSolution, ExteriorSolveError> {
        validate_u_inf(u_inf)?;
        validate_tol(tol)?;
        if cx.checkpoint().is_err() {
            return Err(BemError::Cancelled {
                operation: "3D recycled exterior BEM solve",
            }
            .into());
        }
        let rhs = onset_rhs(self.panels, u_inf)?;
        self.solve_rhs_recycled(&rhs, tol, false, gcro_config, subspace, cx)
    }

    /// Solve a general primal or transposed RHS using GCRO-DR recycled GMRES
    /// with cooperative [`Cx`] cancellation and verbatim [`BemError`]
    /// propagation (no `NaN` error smuggling).
    #[expect(
        clippy::result_large_err,
        reason = "ExteriorSolveError preserves the last iterate and full SolveReport"
    )]
    pub fn solve_rhs_recycled(
        &self,
        rhs: &[f64],
        tol: f64,
        transposed: bool,
        gcro_config: GcroDrConfig,
        subspace: &mut RecycledSubspace,
        cx: &Cx<'_>,
    ) -> Result<ExteriorSolution, ExteriorSolveError> {
        validate_tol(tol)?;
        let n = self.panels.centroids.len();
        validate_vector("exterior RHS", rhs, n)?;
        if cx.checkpoint().is_err() {
            return Err(BemError::Cancelled {
                operation: "3D recycled exterior BEM solve",
            }
            .into());
        }
        if rhs.iter().all(|value| *value == 0.0) {
            return Ok(ExteriorSolution {
                sigma: zeroed_f64(n, "zero-flow exterior solution")?,
                report: SolveReport::from_claim(
                    0,
                    ResidualClaim::TrueEuclidean(0.0),
                    tol,
                    Vec::new(),
                ),
            });
        }
        let mut gcro = GcroDrState::new(rhs, gcro_config).map_err(|err| match err {
            GcroDrError::MemoryBudgetExceeded { .. } => BemError::AllocationFailed {
                operation: "3D GCRO-DR exterior BEM subspace",
            },
            GcroDrError::InvalidDimensions | GcroDrError::DimensionMismatch => {
                BemError::InvalidScalar {
                    name: "GCRO-DR restart/recycle dimension",
                    value: gcro_config.restart as f64,
                    requirement: "1 <= restart <= 40, recycle_dim <= 16",
                }
            }
            GcroDrError::InvalidTolerance => BemError::InvalidScalar {
                name: "GCRO-DR tolerance",
                value: tol,
                requirement: "finite and strictly positive",
            },
        })?;
        let report = match gcro.run_fallible_fn(n, rhs, subspace, tol, 16, cx, |v, out, _cx| {
            let applied = if transposed {
                self.apply_transpose(v)?
            } else {
                self.apply(v)?
            };
            out.copy_from_slice(&applied);
            Ok::<(), BemError>(())
        }) {
            Ok(report) => report,
            Err(GcroDrFallibleError::Cancelled) => {
                return Err(BemError::Cancelled {
                    operation: "3D recycled exterior BEM solve",
                }
                .into());
            }
            Err(GcroDrFallibleError::Operator(source)) => {
                let report = SolveReport::from_claim(
                    gcro.iters,
                    gcro.residual_claim(),
                    tol,
                    gcro.history,
                );
                return Err(ExteriorSolveError::OperatorRefused {
                    source,
                    sigma: gcro.x,
                    report,
                });
            }
            Err(GcroDrFallibleError::NonFiniteOperator) => {
                let report = SolveReport::from_claim(
                    gcro.iters,
                    gcro.residual_claim(),
                    tol,
                    gcro.history,
                );
                return Err(ExteriorSolveError::OperatorRefused {
                    source: BemError::NonFiniteResult {
                        operation: "3D recycled FMM matvec",
                    },
                    sigma: gcro.x,
                    report,
                });
            }
            Err(GcroDrFallibleError::GcroDr(_)) => {
                return Err(BemError::InvalidScalar {
                    name: "GCRO-DR tolerance",
                    value: tol,
                    requirement: "finite and strictly positive",
                }
                .into());
            }
        };
        let sigma = gcro.x;
        if report.converged && sigma.iter().all(|value| value.is_finite()) {
            Ok(ExteriorSolution { sigma, report })
        } else {
            Err(ExteriorSolveError::NotConverged { sigma, report })
        }
    }

    /// Surface velocity at panel centroids reusing the prebuilt FMM trees
    /// (bit-identical to [`surface_velocity`]).
    pub fn surface_velocity(&self, sigma: &[f64], u_inf: [f64; 3]) -> Result<Vec<[f64; 3]>, BemError> {
        validate_u_inf(u_inf)?;
        let n = self.panels.centroids.len();
        validate_vector("source densities", sigma, n)?;
        let weighted = weighted_charges(sigma, &self.panels.areas)?;
        let mut out = Vec::new();
        out.try_reserve_exact(n)
            .map_err(|_| BemError::AllocationFailed {
                operation: "3D surface velocities",
            })?;
        out.resize(n, u_inf);
        for c in 0..3 {
            let comp = self.fmm[c].potentials(&weighted)?;
            for (o, ci) in out.iter_mut().zip(&comp) {
                o[c] += ci;
            }
        }
        for (o, nrm) in out.iter_mut().zip(&self.panels.normals) {
            let vn = o[0] * nrm[0] + o[1] * nrm[1] + o[2] * nrm[2];
            for (oc, nc) in o.iter_mut().zip(nrm) {
                *oc -= vn * nc;
            }
        }
        if out.iter().flatten().any(|component| !component.is_finite()) {
            return Err(BemError::NonFiniteResult {
                operation: "3D surface velocity",
            });
        }
        Ok(out)
    }
}

/// Failure returned when building or applying an [`ExteriorHMatrix`].
#[derive(Debug)]
pub enum ExteriorHMatrixError {
    /// Invalid geometry, tolerance, or freestream input.
    Bem(BemError),
    /// Hierarchical-matrix compression or refinement refusal.
    HMatrix(HMatrixError),
    /// FMM operator failed during iterative refinement.
    OperatorRefused(BemError),
}

impl core::fmt::Display for ExteriorHMatrixError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Bem(e) => write!(f, "exterior H-matrix BEM input error: {e}"),
            Self::HMatrix(e) => write!(f, "exterior H-matrix error: {e}"),
            Self::OperatorRefused(e) => write!(f, "exterior H-matrix FMM refinement refused: {e}"),
        }
    }
}

impl std::error::Error for ExteriorHMatrixError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Bem(e) | Self::OperatorRefused(e) => Some(e),
            Self::HMatrix(e) => Some(e),
        }
    }
}

impl From<BemError> for ExteriorHMatrixError {
    fn from(e: BemError) -> Self {
        Self::Bem(e)
    }
}

impl From<HMatrixError> for ExteriorHMatrixError {
    fn from(e: HMatrixError) -> Self {
        Self::HMatrix(e)
    }
}

/// Compressed quadtree Hierarchical Matrix approximation `G_H ≈ A^{-1}` of the
/// 3D exterior Laplace BEM collocation operator over a fixed [`SpherePanels`]
/// geometry.
///
/// Built once via [`HMatrixInverse::build_general`] over the 3D panel centroids
/// using [`PreparedExteriorFmm`] as its primal/transpose oracle, then reused
/// across arbitrary onset directions and RHS vectors via zero-allocation
/// iterative refinement (`x <- x + G_H (b - A x)`) or as a Krylov `Precond`.
#[derive(Debug, Clone)]
pub struct ExteriorHMatrix {
    hmat: HMatrixInverse,
    certificate: HMatrixCertificate,
}

impl ExteriorHMatrix {
    /// Compress `A^{-1}` for `prepared` using `HMatrixInverse::build_general`.
    pub fn build(
        prepared: &PreparedExteriorFmm<'_>,
        oracle_tol: f64,
        budget: HMatrixBuildBudget,
    ) -> Result<(Self, HMatrixCertificate), ExteriorHMatrixError> {
        validate_tol(oracle_tol)?;
        let (hmat, certificate) = HMatrixInverse::build_general(
            &prepared.panels.centroids,
            budget,
            |rhs, out| {
                let sol = prepared
                    .solve_rhs(rhs, oracle_tol, false)
                    .map_err(|_| "primal FMM-GMRES oracle failed")?;
                out.copy_from_slice(&sol.sigma);
                Ok(())
            },
            |rhs, out| {
                let sol = prepared
                    .solve_rhs(rhs, oracle_tol, true)
                    .map_err(|_| "transpose FMM-GMRES oracle failed")?;
                out.copy_from_slice(&sol.sigma);
                Ok(())
            },
        )?;
        Ok((Self { hmat, certificate }, certificate))
    }

    /// Borrow the underlying [`HMatrixInverse`] (which also implements
    /// `fs_sparse::precond::Precond` for direct Krylov composition).
    #[must_use]
    pub const fn hmatrix(&self) -> &HMatrixInverse {
        &self.hmat
    }

    /// Compression, rank, and byte-footprint certificate from construction.
    #[must_use]
    pub const fn certificate(&self) -> HMatrixCertificate {
        self.certificate
    }

    /// Allocate a reusable zero-allocation refinement workspace sized to this
    /// surface's panel count.
    #[must_use]
    pub fn new_workspace(&self) -> HMatrixWorkspace {
        self.hmat.new_workspace()
    }

    /// Solve exterior Neumann flow for freestream `u_inf` using iterative
    /// refinement `x <- x + G_H (b - A x)` with caller-owned `ws`.
    pub fn solve_onset_refined(
        &self,
        prepared: &PreparedExteriorFmm<'_>,
        u_inf: [f64; 3],
        target_tol: f64,
        max_refine_steps: usize,
        ws: &mut HMatrixWorkspace,
    ) -> Result<(Vec<f64>, RefinedSolveReport), ExteriorHMatrixError> {
        validate_u_inf(u_inf)?;
        validate_tol(target_tol)?;
        let n = prepared.len();
        let rhs = onset_rhs(prepared.panels, u_inf)?;
        let mut sigma = zeroed_f64(n, "3D H-matrix refined exterior solution")?;
        if rhs.iter().all(|v| *v == 0.0) {
            return Ok((
                sigma,
                RefinedSolveReport {
                    initial_relative_residual: 0.0,
                    final_relative_residual: 0.0,
                    refinement_steps: 0,
                    converged: true,
                },
            ));
        }
        let op = PreparedFmmOp {
            prepared,
            first_error: RefCell::new(None),
        };
        let report =
            self.hmat
                .solve_refined(&op, &rhs, &mut sigma, ws, max_refine_steps, target_tol)?;
        if let Some(err) = op.first_error.into_inner() {
            return Err(ExteriorHMatrixError::OperatorRefused(err));
        }
        Ok((sigma, report))
    }
}

fn validate_u_inf(u_inf: [f64; 3]) -> Result<(), BemError> {
    if u_inf.iter().any(|value| !value.is_finite()) {
        return Err(BemError::InvalidScalar {
            name: "exterior freestream component",
            value: u_inf
                .iter()
                .copied()
                .find(|value| !value.is_finite())
                .unwrap_or(f64::NAN),
            requirement: "finite",
        });
    }
    Ok(())
}

fn validate_tol(tol: f64) -> Result<(), BemError> {
    if !tol.is_finite() || tol <= 0.0 || tol >= 1.0 {
        return Err(BemError::InvalidScalar {
            name: "GMRES relative tolerance",
            value: tol,
            requirement: "finite and in (0, 1)",
        });
    }
    Ok(())
}

fn onset_rhs(panels: &SpherePanels, u_inf: [f64; 3]) -> Result<Vec<f64>, BemError> {
    let n = panels.centroids.len();
    let mut rhs = Vec::new();
    rhs.try_reserve_exact(n)
        .map_err(|_| BemError::AllocationFailed {
            operation: "3D exterior RHS",
        })?;
    rhs.extend((0..n).map(|i| {
        -(u_inf[0] * panels.normals[i][0]
            + u_inf[1] * panels.normals[i][1]
            + u_inf[2] * panels.normals[i][2])
    }));
    Ok(rhs)
}

/// LinearOp adapter over a prebuilt [`PreparedExteriorFmm`].
struct PreparedFmmOp<'a, 'p> {
    prepared: &'a PreparedExteriorFmm<'p>,
    first_error: RefCell<Option<BemError>>,
}

impl PreparedFmmOp<'_, '_> {
    fn apply_fallible(
        &self,
        y: &mut [f64],
        operation: impl FnOnce() -> Result<Vec<f64>, BemError>,
    ) {
        if self.first_error.borrow().is_some() {
            y.fill(f64::NAN);
            return;
        }
        match operation() {
            Ok(values) => y.copy_from_slice(&values),
            Err(error) => {
                *self.first_error.borrow_mut() = Some(error);
                y.fill(f64::NAN);
            }
        }
    }
}

impl LinearOp for PreparedFmmOp<'_, '_> {
    fn n(&self) -> usize {
        self.prepared.len()
    }
    fn apply(&self, x: &[f64], y: &mut [f64]) {
        self.apply_fallible(y, || self.prepared.apply(x));
    }
    fn apply_transpose(&self, x: &[f64], y: &mut [f64]) {
        self.apply_fallible(y, || self.prepared.apply_transpose(x));
    }
}

/// The GMRES operator wrapping the FMM matvec.
struct FmmOp<'a> {
    panels: &'a SpherePanels,
    order: usize,
    first_error: RefCell<Option<BemError>>,
}

impl FmmOp<'_> {
    fn apply_fallible(
        &self,
        y: &mut [f64],
        operation: impl FnOnce() -> Result<Vec<f64>, BemError>,
    ) {
        if self.first_error.borrow().is_some() {
            y.fill(f64::NAN);
            return;
        }
        match operation() {
            Ok(values) => y.copy_from_slice(&values),
            Err(error) => {
                *self.first_error.borrow_mut() = Some(error);
                y.fill(f64::NAN);
            }
        }
    }
}

impl LinearOp for FmmOp<'_> {
    fn n(&self) -> usize {
        self.panels.centroids.len()
    }
    fn apply(&self, x: &[f64], y: &mut [f64]) {
        self.apply_fallible(y, || self.panels.fmm_matvec(x, self.order));
    }
    fn apply_transpose(&self, x: &[f64], y: &mut [f64]) {
        self.apply_fallible(y, || self.panels.fmm_transpose_matvec(x, self.order));
    }
}

/// Solve the exterior Neumann problem for uniform onset flow `u_inf`:
/// source densities σ with `A·σ = −u_inf·n`.
///
/// A successful value always has `report.converged == true`. Budget
/// exhaustion and breakdown return [`ExteriorSolveError::NotConverged`] with
/// both the last iterate and complete [`SolveReport`] preserved. A fallible
/// operator application returns [`ExteriorSolveError::OperatorRefused`] with
/// its first error and the same diagnostic state.
#[expect(
    clippy::result_large_err,
    reason = "ExteriorSolveError deliberately preserves the last iterate and full \
              SolveReport as diagnostic state; boxing it is an API break outside \
              this lane (nightly clippy drift, bead go7a class)"
)]
pub fn solve_exterior(
    panels: &SpherePanels,
    u_inf: [f64; 3],
    order: usize,
    tol: f64,
) -> Result<ExteriorSolution, ExteriorSolveError> {
    panels.validate()?;
    if u_inf.iter().any(|value| !value.is_finite()) {
        return Err(BemError::InvalidScalar {
            name: "exterior freestream component",
            value: u_inf
                .iter()
                .copied()
                .find(|value| !value.is_finite())
                .unwrap_or(f64::NAN),
            requirement: "finite",
        }
        .into());
    }
    if !tol.is_finite() || tol <= 0.0 || tol >= 1.0 {
        return Err(BemError::InvalidScalar {
            name: "GMRES relative tolerance",
            value: tol,
            requirement: "finite and in (0, 1)",
        }
        .into());
    }
    Fmm::validate_request(&panels.centroids, order, FMM_LEAF_CAPACITY).map_err(BemError::from)?;
    let n = panels.centroids.len();
    let rhs = onset_rhs(panels, u_inf)?;
    if rhs.iter().all(|value| *value == 0.0) {
        return Ok(ExteriorSolution {
            sigma: zeroed_f64(n, "zero-flow exterior solution")?,
            // b = 0 with x = 0: ‖b − Ax‖₂ is EXACTLY zero, so this is a
            // TrueEuclidean claim and not a courtesy zero. The report is
            // built through the constructor for the same reason every
            // other producer is — a `SolveReport` cannot exist without
            // naming which quantity its number is.
            report: SolveReport::from_claim(0, ResidualClaim::TrueEuclidean(0.0), tol, Vec::new()),
        });
    }
    let prepared = PreparedExteriorFmm::try_new(panels, order)?;
    prepared.solve_rhs(&rhs, tol, false)
}

/// Surface velocity at panel centroids for a solved σ (onset +
/// induced; the tangential projection is the physical speed on the
/// body since the normal component vanishes by construction).
pub fn surface_velocity(
    panels: &SpherePanels,
    sigma: &[f64],
    u_inf: [f64; 3],
    order: usize,
) -> Result<Vec<[f64; 3]>, BemError> {
    panels.validate()?;
    if u_inf.iter().any(|value| !value.is_finite()) {
        return Err(BemError::InvalidScalar {
            name: "exterior freestream component",
            value: u_inf
                .iter()
                .copied()
                .find(|value| !value.is_finite())
                .unwrap_or(f64::NAN),
            requirement: "finite",
        });
    }
    let n = panels.centroids.len();
    validate_vector("source densities", sigma, n)?;
    Fmm::validate_request(&panels.centroids, order, FMM_LEAF_CAPACITY)?;
    let weighted = weighted_charges(sigma, &panels.areas)?;
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|_| BemError::AllocationFailed {
            operation: "3D surface velocities",
        })?;
    out.resize(n, u_inf);
    for c in 0..3 {
        let k = GradKernel { c };
        let fmm = Fmm::new(
            &k,
            copied_points(&panels.centroids, "3D surface-velocity points")?,
            order,
            FMM_LEAF_CAPACITY,
        )?;
        let comp = fmm.potentials(&weighted)?;
        for (o, ci) in out.iter_mut().zip(&comp) {
            o[c] += ci;
        }
    }
    // Project out the (small residual) normal component.
    for (o, nrm) in out.iter_mut().zip(&panels.normals) {
        let vn = o[0] * nrm[0] + o[1] * nrm[1] + o[2] * nrm[2];
        for (oc, nc) in o.iter_mut().zip(nrm) {
            *oc -= vn * nc;
        }
    }
    if out.iter().flatten().any(|component| !component.is_finite()) {
        return Err(BemError::NonFiniteResult {
            operation: "3D surface velocity",
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{FmmOp, SpherePanels};
    use fs_solver::op::LinearOp;
    use std::cell::RefCell;

    #[test]
    fn g1_g3_nested_surface_preserves_rotated_sheared_tank_volume_and_vertex_ids() {
        let mut nodes = Vec::new();
        for i in 0..=2 {
            for j in 0..=3 {
                for k in 0..=4 {
                    nodes.push([
                        10.0 - f64::from(j) + 0.25 * f64::from(k),
                        2.0 + f64::from(i),
                        -4.0 + f64::from(k),
                    ]);
                }
            }
        }
        let counts = [2, 3, 4];
        let (surface, ids) = SpherePanels::from_structured_grid(&nodes, counts, [2, 1, 2]).unwrap();
        assert_eq!(ids.len(), 44);
        let center = [9.0, 3.0, -2.0];
        let mut volume = 0.0;
        for (p, face) in ids.iter().enumerate() {
            assert_eq!(surface.triangles().unwrap()[p], face.map(|v| nodes[v]));
            assert!(face.iter().all(|&v| (v / 20) % 2 == 0 && (v % 5) % 2 == 0));
            let outward: f64 = (0..3)
                .map(|a| (surface.centroids[p][a] - center[a]) * surface.normals[p][a])
                .sum();
            assert!(outward > 0.0);
            volume += outward * surface.areas[p] / 3.0;
        }
        assert!((volume - 24.0).abs() < 1e-12);
        for stride in [[0, 1, 1], [1, 2, 1]] {
            assert!(SpherePanels::from_structured_grid(&nodes, counts, stride).is_err());
        }
        assert!(SpherePanels::from_structured_grid(&nodes[1..], counts, [1; 3]).is_err());
        assert!(SpherePanels::from_structured_grid(&nodes, [usize::MAX; 3], [1; 3]).is_err());
    }

    #[test]
    fn fmm_operator_transpose_path_matches_dense_oracle() {
        let panels = SpherePanels::icosphere(1.0, 2).expect("valid fixture");
        let n = panels.centroids.len();
        let op = FmmOp {
            panels: &panels,
            order: 6,
            first_error: RefCell::new(None),
        };
        #[allow(clippy::cast_precision_loss)]
        let x: Vec<f64> = (0..n)
            .map(|i| fs_math::det::cos((i as f64) * 0.19))
            .collect();
        let mut got = vec![0.0; n];
        op.apply_transpose(&x, &mut got);

        let dense = panels.dense_matrix().expect("admitted dense fixture");
        let mut want = vec![0.0; n];
        for i in 0..n {
            for j in 0..n {
                want[j] += dense[i * n + j] * x[i];
            }
        }
        let scale = want.iter().map(|v| v * v).sum::<f64>().sqrt();
        let rel = want
            .iter()
            .zip(&got)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt()
            / scale;
        assert!(
            rel < 1e-4,
            "LinearOp::apply_transpose must match dense transpose; rel={rel:.3e}"
        );
    }

    #[test]
    fn invalid_panel_vectors_are_refused_before_fmm_math() {
        let panels = SpherePanels::icosphere(1.0, 1).expect("valid fixture");
        let mut areas = panels.areas.clone();
        areas.pop();

        assert!(SpherePanels::new(panels.centroids, panels.normals, areas).is_err());
    }

    #[test]
    fn fmm_operator_retains_the_first_fallible_error() {
        let panels = SpherePanels::icosphere(1.0, 1).expect("valid fixture");
        let op = FmmOp {
            panels: &panels,
            order: 4,
            first_error: RefCell::new(None),
        };
        let mut input = vec![0.0; panels.centroids.len()];
        input[0] = f64::NAN;
        let mut output = vec![0.0; input.len()];

        op.apply(&input, &mut output);

        assert!(output.iter().all(|value| value.is_nan()));
        assert!(op.first_error.into_inner().is_some());
    }

    #[test]
    fn prepared_fmm_matches_stateless_matvec_transpose_and_solve_bit_identically() {
        use super::{PreparedExteriorFmm, solve_exterior, surface_velocity};
        let panels = SpherePanels::icosphere(1.0, 1).expect("valid icosphere");
        let n = panels.centroids.len();
        let prepared = PreparedExteriorFmm::try_new(&panels, 4).expect("prepared FMM");
        #[allow(clippy::cast_precision_loss)]
        let x: Vec<f64> = (0..n)
            .map(|i| fs_math::det::sin((i as f64) * 0.23 + 0.1))
            .collect();

        let a_stateless = panels.fmm_matvec(&x, 4).expect("stateless matvec");
        let a_prepared = prepared.apply(&x).expect("prepared matvec");
        for (s, p) in a_stateless.iter().zip(&a_prepared) {
            assert_eq!(s.to_bits(), p.to_bits());
        }

        let at_stateless = panels.fmm_transpose_matvec(&x, 4).expect("stateless transpose");
        let at_prepared = prepared.apply_transpose(&x).expect("prepared transpose");
        for (s, p) in at_stateless.iter().zip(&at_prepared) {
            assert_eq!(s.to_bits(), p.to_bits());
        }

        let u_inf = [1.0, 0.25, -0.15];
        let sol_a = solve_exterior(&panels, u_inf, 4, 1e-9).expect("solve_exterior");
        let sol_b = prepared.solve_onset(u_inf, 1e-9).expect("prepared solve_onset");
        for (a, b) in sol_a.sigma.iter().zip(&sol_b.sigma) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        let vel_a = surface_velocity(&panels, &sol_a.sigma, u_inf, 4).expect("vel_a");
        let vel_b = prepared.surface_velocity(&sol_b.sigma, u_inf).expect("vel_b");
        for (va, vb) in vel_a.iter().zip(&vel_b) {
            for c in 0..3 {
                assert_eq!(va[c].to_bits(), vb[c].to_bits());
            }
        }
    }

    #[test]
    fn prepared_fmm_recycled_gcro_dr_matches_gmres_across_onset_sweep_and_cancels() {
        use super::{ExteriorSolveError, PreparedExteriorFmm};
        use crate::BemError;
        use fs_alloc::{ArenaConfig, ArenaPool};
        use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
        use fs_solver::gcro_dr::{GcroDrConfig, RecycledSubspace};

        let panels = SpherePanels::icosphere(1.0, 1).expect("valid icosphere");
        let prepared = PreparedExteriorFmm::try_new(&panels, 4).expect("prepared FMM");
        let gate = CancelGate::new_clock_free();
        let pool = ArenaPool::new(ArenaConfig::default());

        let onsets = [[1.0, 0.0, 0.0], [0.95, 0.31, 0.0], [0.85, 0.50, 0.15]];
        let gcro_cfg = GcroDrConfig {
            restart: 16,
            recycle_dim: 6,
            ..GcroDrConfig::default()
        };

        pool.scope(|arena| {
            let cx = Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 31,
                    kernel_id: 41,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            );
            let mut subspace = RecycledSubspace::new(panels.centroids.len());
            for &u_inf in &onsets {
                let ref_sol = prepared.solve_onset(u_inf, 1e-9).expect("GMRES ref");
                let rec_sol = prepared
                    .solve_onset_recycled(u_inf, 1e-9, gcro_cfg, &mut subspace, &cx)
                    .expect("GCRO-DR recycled solve");
                assert!(rec_sol.report.converged);
                let max_diff = ref_sol
                    .sigma
                    .iter()
                    .zip(&rec_sol.sigma)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_diff < 1e-7,
                    "GCRO-DR mismatch on onset {u_inf:?}: max_diff={max_diff:.3e}"
                );
            }
            assert!(!subspace.is_empty(), "GCRO-DR must retain deflation directions");

            gate.request();
            let err = prepared
                .solve_onset_recycled(onsets[0], 1e-9, gcro_cfg, &mut subspace, &cx)
                .expect_err("cancelled Cx must abort");
            assert!(matches!(
                err,
                ExteriorSolveError::Input(BemError::Cancelled { .. })
            ));
        });
    }

    #[test]
    fn exterior_hmatrix_compresses_3d_laplace_bem_and_refines_onset_flows() {
        let sphere = SpherePanels::icosphere(1.0, 1).expect("80-panel icosphere");
        // G1: on one small sphere even admissible patches can cost less
        // stored dense than factored. Retain the single-body flow check.
        check_refined_onsets(&sphere);

        // G3: two closed bodies give the spatial bisection two entire
        // 80-panel clusters separated by a gap of at least 14 radii.
        // Both directions of the nonsymmetric interaction must compress.
        let faces = sphere.triangles().expect("oriented sphere triangles");
        let mut pair = Vec::with_capacity(2 * faces.len());
        for offset in [-8.0, 8.0] {
            for &face in faces {
                pair.push(face.map(|[x, y, z]| [x + offset, y, z]));
            }
        }
        let panels = SpherePanels::from_triangles(pair).expect("two disjoint spheres");
        let cert = check_refined_onsets(&panels);
        eprintln!("two-sphere exterior inverse: {cert:?}");
        assert!(
            cert.low_rank_blocks >= 2 && cert.max_block_rank > 0,
            "expected compressed far-field blocks: {cert:?}"
        );
        assert!(
            cert.compression_ratio < 1.0,
            "no net storage saving: {cert:?}"
        );
    }

    fn check_refined_onsets(panels: &SpherePanels) -> fs_solver::hmatrix::HMatrixCertificate {
        use super::{ExteriorHMatrix, PreparedExteriorFmm};
        use fs_solver::hmatrix::HMatrixBuildBudget;

        let prepared = PreparedExteriorFmm::try_new(panels, 4).expect("prepared FMM");
        let budget = HMatrixBuildBudget {
            leaf_size: 16,
            eta: 1.5,
            eps: 1e-6,
            max_rank: 16,
            max_bytes: 8 * 1024 * 1024,
            max_oracle_solves: 512,
            allow_dense_demotion: true,
            ..HMatrixBuildBudget::default()
        };
        let (ehmat, cert) =
            ExteriorHMatrix::build(&prepared, 1e-11, budget).expect("ExteriorHMatrix build");
        assert!(cert.total_bytes > 0 && cert.total_bytes <= budget.max_bytes);

        let mut ws = ehmat.new_workspace();
        for u_inf in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.6, -0.5, 0.62]] {
            let ref_sol = prepared.solve_onset(u_inf, 1e-10).expect("GMRES reference");
            let (sigma, rep) = ehmat
                .solve_onset_refined(&prepared, u_inf, 1e-9, 8, &mut ws)
                .expect("H-matrix refined solve");
            assert!(rep.converged, "H-matrix refinement did not converge: {rep:?}");
            assert!(
                rep.refinement_steps <= 4,
                "expected fast iterative refinement, took {} steps",
                rep.refinement_steps
            );
            let ref_norm = ref_sol.sigma.iter().map(|v| v * v).sum::<f64>().sqrt();
            let err_norm = ref_sol
                .sigma
                .iter()
                .zip(&sigma)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            assert!(
                err_norm / ref_norm < 1e-8,
                "H-matrix refined flow error {:.3e} on {u_inf:?}",
                err_norm / ref_norm
            );
        }
        cert
    }
}
