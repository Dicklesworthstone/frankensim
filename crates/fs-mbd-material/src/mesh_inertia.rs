#![forbid(unsafe_code)]
//! Exact closed-mesh (`C = 20`), thin-shell (`C = 12`), and convex-hull (`C = 20`)
//! rigid-body inertia integration matching MuJoCo `user_mesh.cc:1271-1336, 1476-1778`.
//!
//! Determinism & safety guarantees:
//! - `#![forbid(unsafe_code)]`, zero `.mul_add` / FMA, zero `HashMap`/`HashSet`.
//! - Uses deterministic `fs_math::det::sqrt` in the 3×3 cyclic Jacobi eigensolver
//!   so eigenvalues, principal axes, and quaternions are cross-ISA reproducible.
//! - **`MeshInertiaMode::Exact`**: verifies strict closed, consistently oriented
//!   directed half-edge manifoldness (refusing any duplicate directed half-edge
//!   `u -> v` AND any open boundary edge missing its twin `v -> u`), flips
//!   triangle winding when `scale[0] * scale[1] * scale[2] < 0`, sums signed
//!   tetrahedra about the area-weighted face centroid `c0` (`dot(c - c0, n) * area / 3`),
//!   refuses non-positive net volume, and integrates the exact centroidal covariance
//!   with denominator `C = 20`.
//! - **`MeshInertiaMode::Shell { thickness_m }`**: integrates triangle areas with
//!   areal density `density_kg_m3 * thickness_m` and exact denominator `C = 12`
//!   (open thin surfaces permitted).
//! - **`MeshInertiaMode::Convex`**: builds the deterministic 3D convex hull of
//!   the scaled vertices via [`fs_query::hull::ConvexHull::from_points`] and runs
//!   [`MeshInertiaMode::Exact`] (`C = 20`).
//! - Verifies strict positivity (`I_k > 0`) and triangle inequality
//!   `I_0 + I_1 >= I_2` on the sorted principal moments.

use core::fmt;
use fs_ga::{GaError, Mat3, Quat, So3, Vec3};
use fs_math::det;
use fs_mbd::articulated::{ArticulatedError, SpatialInertia};
use fs_query::hull::{ConvexHull, HullError};
use fs_rep_mesh::Soup;
use std::collections::BTreeSet;

/// Minimum admitted geometric surface area or volume magnitude (matching MuJoCo `mjMINVAL`).
pub const MIN_MESH_MEASURE: f64 = 1.0e-15;
/// Default relative tolerance for the inertia triangle inequality `I_0 + I_1 >= I_2`.
pub const DEFAULT_TRIANGLE_RTOL: f64 = 1.0e-12;
/// Default absolute symmetry tolerance scaled by `max_abs(tensor)`.
const SYMMETRY_RTOL: f64 = 64.0 * f64::EPSILON;
/// Maximum cyclic sweeps for the 3×3 symmetric Jacobi eigensolver.
const JACOBI_MAX_SWEEPS: usize = 64;

/// Mesh inertia integration mode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MeshInertiaMode {
    /// Exact closed solid integration via signed tetrahedra (`C = 20`).
    /// Refuses open boundaries, duplicate directed half-edges, and negative volume.
    Exact,
    /// Exact thin surface shell integration (`C = 12`) with declared wall thickness `[m]`.
    /// Areal mass density is `density_kg_m3 * thickness_m`. Open shells are permitted.
    Shell {
        /// Strictly positive uniform shell thickness `[m]`.
        thickness_m: f64,
    },
    /// Exact closed solid integration (`C = 20`) over the 3D convex hull of scaled vertices.
    Convex,
}

/// Principal-axes decomposition of a symmetric 3×3 rotational inertia tensor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrincipalInertia {
    /// Sorted principal moments in ascending order `moments[0] <= moments[1] <= moments[2]`.
    pub moments: [f64; 3],
    /// Right-handed orthonormal 3×3 matrix (`det = +1`) whose columns are the principal axes.
    pub axes: Mat3,
    /// Validated `SO(3)` rotation mapping principal-frame coordinates to body-frame coordinates.
    pub rotation: So3,
    /// Maximum entrywise reconstruction residual `|axes * diag(moments) * axes^T - I| / max_abs(I)`.
    pub relative_residual: f64,
}

/// Complete validated output of [`compute_mesh_inertia`] / [`compute_soup_inertia`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshInertiaResult {
    /// Mode used to integrate the mesh.
    pub mode: MeshInertiaMode,
    /// Geometric measure: enclosed volume `[m³]` (`Exact`/`Convex`) or surface area `[m²]` (`Shell`).
    pub measure: f64,
    /// Total mass `[kg]`.
    pub mass_kg: f64,
    /// Center of mass expressed in the mesh frame `[m]`.
    pub center_of_mass_m: Vec3,
    /// Symmetric 3×3 centroidal rotational inertia `[kg·m²]` in the mesh frame.
    pub inertia_com: Mat3,
    /// Ascending principal moments and right-handed principal axes frame.
    pub principal: PrincipalInertia,
    /// Validated `fs-mbd` spatial inertia ready for [`fs_mbd::articulated::Link::new`].
    pub spatial_inertia: SpatialInertia,
    /// `true` when triangle winding was reversed due to negative `scale[0] * scale[1] * scale[2]`.
    pub winding_flipped: bool,
    /// Number of triangles actually integrated (`hull.triangles().len()` for `Convex`).
    pub triangle_count: usize,
    /// Exact covariance denominator constant (`20` for `Exact`/`Convex`, `12` for `Shell`).
    pub denominator_c: u8,
}

/// Structured refusal from mesh inertia computation or eigendecomposition.
#[derive(Debug, Clone, PartialEq)]
pub enum MeshInertiaError {
    /// Input mesh had zero vertices or zero triangles (or `< 4` vertices for solid modes).
    EmptyMesh {
        /// Short explanation.
        reason: &'static str,
    },
    /// Material density was non-finite or `<= 0`.
    InvalidDensity(f64),
    /// Shell thickness was non-finite or `<= 0`.
    InvalidThickness(f64),
    /// Scale contained a non-finite or zero component.
    InvalidScale([f64; 3]),
    /// A vertex contained `NaN` or infinity.
    NonFiniteVertex {
        /// Zero-based vertex index.
        index: usize,
    },
    /// Triangle vertex index exceeded `vertices.len()`.
    IndexOutOfBounds {
        /// Zero-based triangle index.
        triangle: usize,
        /// Corner index `0..3`.
        corner: usize,
        /// Out-of-bounds vertex index.
        index: u32,
        /// Available vertex count.
        vertex_count: usize,
    },
    /// Triangle repeated a vertex index or collapsed to zero area.
    DegenerateTriangle {
        /// Zero-based triangle index.
        triangle: usize,
    },
    /// Two faces shared the same directed half-edge `u -> v` (flipped orientation or non-manifold).
    DuplicateDirectedHalfEdge {
        /// Edge start vertex index.
        u: u32,
        /// Edge end vertex index.
        v: u32,
    },
    /// Directed half-edge `u -> v` lacked its opposite twin `v -> u` (open mesh / boundary hole).
    OpenBoundaryEdge {
        /// Edge start vertex index.
        u: u32,
        /// Edge end vertex index.
        v: u32,
    },
    /// Total surface area was zero, non-finite, or below [`MIN_MESH_MEASURE`].
    ZeroSurfaceArea {
        /// Observed area.
        area: f64,
    },
    /// Enclosed signed volume was strictly negative (inward-facing triangles).
    NegativeVolume {
        /// Observed signed volume `[m³]`.
        volume: f64,
    },
    /// Enclosed signed volume was zero or below [`MIN_MESH_MEASURE`].
    ZeroVolume {
        /// Observed volume `[m³]`.
        volume: f64,
    },
    /// Convex hull construction failed under [`MeshInertiaMode::Convex`].
    ConvexHullFailed(HullError),
    /// Inertia matrix was non-finite or asymmetric beyond tolerance.
    NonSymmetricTensor {
        /// Largest mirrored entry disagreement.
        defect: f64,
    },
    /// One or more principal inertia moments were `<= 0` or non-finite.
    NonPositivePrincipalInertia {
        /// Sorted principal moments `[I0, I1, I2]`.
        moments: [f64; 3],
    },
    /// Principal moments violated the physical triangle inequality `I_0 + I_1 >= I_2`.
    TriangleInequalityViolation {
        /// Sorted principal moments `[I0, I1, I2]`.
        moments: [f64; 3],
        /// Positive violation magnitude `I_2 - (I_0 + I_1)`.
        deficit: f64,
    },
    /// 3×3 symmetric Jacobi solver failed to converge or reconstruct accurately.
    EigendecompositionFailed {
        /// Short explanation.
        reason: &'static str,
    },
    /// Underlying `fs-mbd` spatial inertia validation failed.
    Dynamics(ArticulatedError),
    /// Underlying `fs-ga` rotation validation failed.
    Geometry(GaError),
}

impl From<HullError> for MeshInertiaError {
    fn from(err: HullError) -> Self {
        Self::ConvexHullFailed(err)
    }
}

impl From<ArticulatedError> for MeshInertiaError {
    fn from(err: ArticulatedError) -> Self {
        Self::Dynamics(err)
    }
}

impl From<GaError> for MeshInertiaError {
    fn from(err: GaError) -> Self {
        Self::Geometry(err)
    }
}

impl fmt::Display for MeshInertiaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyMesh { reason } => write!(f, "empty/insufficient mesh: {reason}"),
            Self::InvalidDensity(d) => write!(f, "density must be finite and positive, got {d}"),
            Self::InvalidThickness(t) => {
                write!(f, "shell thickness must be finite and positive, got {t}")
            }
            Self::InvalidScale(s) => {
                write!(f, "mesh scale components must be finite and nonzero: {s:?}")
            }
            Self::NonFiniteVertex { index } => {
                write!(f, "mesh vertex {index} has non-finite coordinate")
            }
            Self::IndexOutOfBounds {
                triangle,
                corner,
                index,
                vertex_count,
            } => write!(
                f,
                "mesh triangle {triangle} corner {corner} references vertex {index} >= {vertex_count}"
            ),
            Self::DegenerateTriangle { triangle } => {
                write!(f, "mesh triangle {triangle} is degenerate")
            }
            Self::DuplicateDirectedHalfEdge { u, v } => write!(
                f,
                "mesh faces have inconsistent orientation or non-manifold duplicate half-edge {u} -> {v}"
            ),
            Self::OpenBoundaryEdge { u, v } => write!(
                f,
                "mesh is not closed: directed half-edge {u} -> {v} has no opposite twin {v} -> {u}"
            ),
            Self::ZeroSurfaceArea { area } => {
                write!(f, "mesh surface area too small or non-finite ({area})")
            }
            Self::NegativeVolume { volume } => {
                write!(f, "mesh signed volume is negative ({volume}); check triangle winding")
            }
            Self::ZeroVolume { volume } => {
                write!(f, "mesh enclosed volume too small or non-finite ({volume})")
            }
            Self::ConvexHullFailed(e) => write!(f, "convex hull failed: {e}"),
            Self::NonSymmetricTensor { defect } => {
                write!(f, "inertia tensor is non-symmetric (max defect {defect})")
            }
            Self::NonPositivePrincipalInertia { moments } => {
                write!(f, "principal inertia moments must be strictly positive: {moments:?}")
            }
            Self::TriangleInequalityViolation { moments, deficit } => write!(
                f,
                "principal inertia moments {moments:?} violate triangle inequality I_0 + I_1 >= I_2 (deficit {deficit})"
            ),
            Self::EigendecompositionFailed { reason } => {
                write!(f, "3x3 Jacobi eigendecomposition failed: {reason}")
            }
            Self::Dynamics(e) => write!(f, "spatial inertia admission failed: {e}"),
            Self::Geometry(e) => write!(f, "rotation admission failed: {e}"),
        }
    }
}

impl std::error::Error for MeshInertiaError {}

/// Compute exact rigid-body mass properties from an `fs-rep-mesh` [`Soup`].
pub fn compute_soup_inertia(
    soup: &Soup,
    scale: [f64; 3],
    density_kg_m3: f64,
    mode: MeshInertiaMode,
) -> Result<MeshInertiaResult, MeshInertiaError> {
    let vertices: Vec<[f64; 3]> = soup.positions.iter().map(|p| [p.x, p.y, p.z]).collect();
    compute_mesh_inertia(&vertices, &soup.triangles, scale, density_kg_m3, mode)
}

/// Compute exact rigid-body mass properties from indexed triangles using
/// `C = 20` (`Exact` / `Convex`) or `C = 12` (`Shell`).
#[allow(clippy::too_many_lines)]
pub fn compute_mesh_inertia(
    vertices: &[[f64; 3]],
    triangles: &[[u32; 3]],
    scale: [f64; 3],
    density_kg_m3: f64,
    mode: MeshInertiaMode,
) -> Result<MeshInertiaResult, MeshInertiaError> {
    compute_mesh_inertia_capped(vertices, triangles, scale, density_kg_m3, mode, None)
}

/// Compute exact rigid-body mass properties from indexed triangles with an
/// optional `max_hull_vert` vertex cap applied when `mode == MeshInertiaMode::Convex`
/// (matching MuJoCo `mesh/maxhullvert` / Qhull `Q9 TA(max-4)` furthest-vertex stopping).
#[allow(clippy::too_many_lines)]
pub fn compute_mesh_inertia_capped(
    vertices: &[[f64; 3]],
    triangles: &[[u32; 3]],
    scale: [f64; 3],
    density_kg_m3: f64,
    mode: MeshInertiaMode,
    max_hull_vert: Option<usize>,
) -> Result<MeshInertiaResult, MeshInertiaError> {
    if !density_kg_m3.is_finite() || density_kg_m3 <= 0.0 {
        return Err(MeshInertiaError::InvalidDensity(density_kg_m3));
    }
    if let MeshInertiaMode::Shell { thickness_m } = mode
        && (!thickness_m.is_finite() || thickness_m <= 0.0)
    {
        return Err(MeshInertiaError::InvalidThickness(thickness_m));
    }
    if !scale.iter().all(|s| s.is_finite() && *s != 0.0) {
        return Err(MeshInertiaError::InvalidScale(scale));
    }
    if vertices.is_empty() {
        return Err(MeshInertiaError::EmptyMesh {
            reason: "mesh has zero vertices",
        });
    }
    let mut scaled = Vec::with_capacity(vertices.len());
    for (index, &v) in vertices.iter().enumerate() {
        if !(v[0].is_finite() && v[1].is_finite() && v[2].is_finite()) {
            return Err(MeshInertiaError::NonFiniteVertex { index });
        }
        let sv = [v[0] * scale[0], v[1] * scale[1], v[2] * scale[2]];
        if !(sv[0].is_finite() && sv[1].is_finite() && sv[2].is_finite()) {
            return Err(MeshInertiaError::NonFiniteVertex { index });
        }
        scaled.push(sv);
    }

    let scale_det = scale[0] * scale[1] * scale[2];
    if !scale_det.is_finite() || scale_det == 0.0 {
        return Err(MeshInertiaError::InvalidScale(scale));
    }
    let winding_flipped = scale_det < 0.0;

    match mode {
        MeshInertiaMode::Convex => {
            if scaled.len() < 4 {
                return Err(MeshInertiaError::EmptyMesh {
                    reason: "convex mesh inertia requires at least 4 vertices",
                });
            }
            let hull = ConvexHull::from_points_capped(
                &scaled,
                max_hull_vert,
                fs_query::hull::DEFAULT_COPLANAR_ANGLE_TOL_RAD,
            )?;
            let mut res = integrate_closed_exact(
                hull.vertices(),
                hull.triangles(),
                density_kg_m3,
                false,
            )?;
            res.mode = MeshInertiaMode::Convex;
            res.winding_flipped = winding_flipped;
            Ok(res)
        }
        MeshInertiaMode::Exact => {
            if scaled.len() < 4 || triangles.len() < 4 {
                return Err(MeshInertiaError::EmptyMesh {
                    reason: "closed exact mesh requires at least 4 vertices and 4 triangles",
                });
            }
            let oriented = validate_and_orient_triangles(scaled.len(), triangles, winding_flipped)?;
            verify_closed_oriented_manifold(&oriented)?;
            integrate_closed_exact(&scaled, &oriented, density_kg_m3, winding_flipped)
        }
        MeshInertiaMode::Shell { thickness_m } => {
            if triangles.is_empty() {
                return Err(MeshInertiaError::EmptyMesh {
                    reason: "shell mesh requires at least 1 triangle",
                });
            }
            let oriented = validate_and_orient_triangles(scaled.len(), triangles, winding_flipped)?;
            integrate_shell(
                &scaled,
                &oriented,
                density_kg_m3,
                thickness_m,
                winding_flipped,
            )
        }
    }
}

fn validate_and_orient_triangles(
    vertex_count: usize,
    triangles: &[[u32; 3]],
    flip_winding: bool,
) -> Result<Vec<[u32; 3]>, MeshInertiaError> {
    let mut out = Vec::with_capacity(triangles.len());
    for (ti, &[a, b, c]) in triangles.iter().enumerate() {
        for (corner, idx) in [a, b, c].into_iter().enumerate() {
            if (idx as usize) >= vertex_count {
                return Err(MeshInertiaError::IndexOutOfBounds {
                    triangle: ti,
                    corner,
                    index: idx,
                    vertex_count,
                });
            }
        }
        if a == b || b == c || c == a {
            return Err(MeshInertiaError::DegenerateTriangle { triangle: ti });
        }
        if flip_winding {
            out.push([a, c, b]);
        } else {
            out.push([a, b, c]);
        }
    }
    Ok(out)
}

fn verify_closed_oriented_manifold(triangles: &[[u32; 3]]) -> Result<(), MeshInertiaError> {
    let mut directed: BTreeSet<(u32, u32)> = BTreeSet::new();
    for &[a, b, c] in triangles {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            if !directed.insert((u, v)) {
                return Err(MeshInertiaError::DuplicateDirectedHalfEdge { u, v });
            }
        }
    }
    for &(u, v) in &directed {
        if !directed.contains(&(v, u)) {
            return Err(MeshInertiaError::OpenBoundaryEdge { u, v });
        }
    }
    Ok(())
}

fn face_centroid_and_area(
    vertices: &[[f64; 3]],
    triangles: &[[u32; 3]],
) -> Result<([f64; 3], f64), MeshInertiaError> {
    let mut total_area = 0.0_f64;
    let mut sum_c = [0.0_f64; 3];
    for &[ia, ib, ic] in triangles {
        let a = vertices[ia as usize];
        let b = vertices[ib as usize];
        let c = vertices[ic as usize];
        let ab = sub3(b, a);
        let ac = sub3(c, a);
        let cr = cross3(ab, ac);
        let area = 0.5 * det::sqrt(dot3(cr, cr));
        let center = [
            (a[0] + b[0] + c[0]) / 3.0,
            (a[1] + b[1] + c[1]) / 3.0,
            (a[2] + b[2] + c[2]) / 3.0,
        ];
        total_area += area;
        sum_c[0] += area * center[0];
        sum_c[1] += area * center[1];
        sum_c[2] += area * center[2];
    }
    if !total_area.is_finite() || total_area < MIN_MESH_MEASURE {
        return Err(MeshInertiaError::ZeroSurfaceArea { area: total_area });
    }
    let facecen = [
        sum_c[0] / total_area,
        sum_c[1] / total_area,
        sum_c[2] / total_area,
    ];
    if !facecen.iter().all(|v| v.is_finite()) {
        return Err(MeshInertiaError::ZeroSurfaceArea { area: total_area });
    }
    Ok((facecen, total_area))
}

fn integrate_closed_exact(
    vertices: &[[f64; 3]],
    triangles: &[[u32; 3]],
    density_kg_m3: f64,
    winding_flipped: bool,
) -> Result<MeshInertiaResult, MeshInertiaError> {
    let (facecen, _area) = face_centroid_and_area(vertices, triangles)?;

    // Signed tetrahedron volume & centroid offset relative to area-weighted face centroid c0.
    // Using offsets dk = vk - c0 prevents orbital cancellation on far-from-origin meshes.
    let mut total_volume = 0.0_f64;
    let mut weighted_offset = [0.0_f64; 3];
    for &[ia, ib, ic] in triangles {
        let d0 = sub3(vertices[ia as usize], facecen);
        let d1 = sub3(vertices[ib as usize], facecen);
        let d2 = sub3(vertices[ic as usize], facecen);
        // Equivalent identically to dot(tri_center - facecen, unit_normal) * area / 3.
        let vol = dot3(d0, cross3(d1, d2)) / 6.0;
        total_volume += vol;
        weighted_offset[0] += vol * 0.25 * (d0[0] + d1[0] + d2[0]);
        weighted_offset[1] += vol * 0.25 * (d0[1] + d1[1] + d2[1]);
        weighted_offset[2] += vol * 0.25 * (d0[2] + d1[2] + d2[2]);
    }
    if !total_volume.is_finite() {
        return Err(MeshInertiaError::ZeroVolume {
            volume: total_volume,
        });
    }
    if total_volume < 0.0 {
        return Err(MeshInertiaError::NegativeVolume {
            volume: total_volume,
        });
    }
    if total_volume < MIN_MESH_MEASURE {
        return Err(MeshInertiaError::ZeroVolume {
            volume: total_volume,
        });
    }

    let com = [
        facecen[0] + weighted_offset[0] / total_volume,
        facecen[1] + weighted_offset[1] / total_volume,
        facecen[2] + weighted_offset[2] / total_volume,
    ];

    // Exact covariance about CoM with denominator C = 20 (user_mesh.cc:1756-1767).
    let mut p_cov = [0.0_f64; 6];
    let mut volume_recheck = 0.0_f64;
    for &[ia, ib, ic] in triangles {
        let d = sub3(vertices[ia as usize], com);
        let e = sub3(vertices[ib as usize], com);
        let f = sub3(vertices[ic as usize], com);
        let vol = dot3(d, cross3(e, f)) / 6.0;
        volume_recheck += vol;
        accumulate_covariance(&mut p_cov, vol / 20.0, d, e, f);
    }
    if !volume_recheck.is_finite() || volume_recheck < MIN_MESH_MEASURE {
        return Err(MeshInertiaError::ZeroVolume {
            volume: volume_recheck,
        });
    }
    let mass_kg = density_kg_m3 * volume_recheck;
    finalize_inertia(
        MeshInertiaMode::Exact,
        volume_recheck,
        mass_kg,
        com,
        p_cov,
        density_kg_m3,
        winding_flipped,
        triangles.len(),
        20,
    )
}

fn integrate_shell(
    vertices: &[[f64; 3]],
    triangles: &[[u32; 3]],
    density_kg_m3: f64,
    thickness_m: f64,
    winding_flipped: bool,
) -> Result<MeshInertiaResult, MeshInertiaError> {
    let (com, total_area) = face_centroid_and_area(vertices, triangles)?;
    let areal_density = density_kg_m3 * thickness_m;
    if !areal_density.is_finite() || areal_density <= 0.0 {
        return Err(MeshInertiaError::InvalidDensity(areal_density));
    }

    // Exact surface covariance about CoM with denominator C = 12 (user_mesh.cc:1756-1767).
    let mut p_cov = [0.0_f64; 6];
    for &[ia, ib, ic] in triangles {
        let d = sub3(vertices[ia as usize], com);
        let e = sub3(vertices[ib as usize], com);
        let f = sub3(vertices[ic as usize], com);
        let cr = cross3(sub3(e, d), sub3(f, d));
        let area = 0.5 * det::sqrt(dot3(cr, cr));
        accumulate_covariance(&mut p_cov, area / 12.0, d, e, f);
    }
    let mass_kg = areal_density * total_area;
    finalize_inertia(
        MeshInertiaMode::Shell { thickness_m },
        total_area,
        mass_kg,
        com,
        p_cov,
        areal_density,
        winding_flipped,
        triangles.len(),
        12,
    )
}

#[inline]
fn accumulate_covariance(p: &mut [f64; 6], w: f64, d: [f64; 3], e: [f64; 3], f: [f64; 3]) {
    const PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];
    for (j, (a, b)) in PAIRS.into_iter().enumerate() {
        let sym = 2.0 * (d[a] * d[b] + e[a] * e[b] + f[a] * f[b])
            + d[a] * e[b]
            + d[b] * e[a]
            + d[a] * f[b]
            + d[b] * f[a]
            + e[a] * f[b]
            + e[b] * f[a];
        p[j] += w * sym;
    }
}

#[allow(clippy::too_many_arguments)]
fn finalize_inertia(
    mode: MeshInertiaMode,
    measure: f64,
    mass_kg: f64,
    com: [f64; 3],
    p_cov: [f64; 6],
    scale_factor: f64,
    winding_flipped: bool,
    triangle_count: usize,
    denominator_c: u8,
) -> Result<MeshInertiaResult, MeshInertiaError> {
    if !mass_kg.is_finite() || mass_kg <= 0.0 {
        return Err(MeshInertiaError::InvalidDensity(mass_kg));
    }
    let ixx = scale_factor * (p_cov[1] + p_cov[2]);
    let iyy = scale_factor * (p_cov[0] + p_cov[2]);
    let izz = scale_factor * (p_cov[0] + p_cov[1]);
    let ixy = -scale_factor * p_cov[3];
    let ixz = -scale_factor * p_cov[4];
    let iyz = -scale_factor * p_cov[5];
    let inertia_com = Mat3 {
        m: [ixx, ixy, ixz, ixy, iyy, iyz, ixz, iyz, izz],
    };
    let principal = jacobi_symmetric_3x3(inertia_com)?;
    check_inertia_triangle_inequality(principal.moments, DEFAULT_TRIANGLE_RTOL)?;
    let com_v = Vec3::new(com[0], com[1], com[2]);
    let spatial_inertia = SpatialInertia::new(mass_kg, com_v, inertia_com)?;
    Ok(MeshInertiaResult {
        mode,
        measure,
        mass_kg,
        center_of_mass_m: com_v,
        inertia_com,
        principal,
        spatial_inertia,
        winding_flipped,
        triangle_count,
        denominator_c,
    })
}

/// Deterministic, zero-FMA, stack-only 3×3 cyclic Jacobi symmetric eigensolver.
///
/// Returns principal moments sorted ascending `I_0 <= I_1 <= I_2` alongside a
/// right-handed orthonormal axis matrix (`det = +1`) and validated [`So3`].
#[allow(clippy::too_many_lines)]
pub fn jacobi_symmetric_3x3(tensor: Mat3) -> Result<PrincipalInertia, MeshInertiaError> {
    if !tensor.m.iter().all(|v| v.is_finite()) {
        return Err(MeshInertiaError::EigendecompositionFailed {
            reason: "tensor contains non-finite entries",
        });
    }
    let scale = tensor.max_abs();
    if scale == 0.0 {
        return Ok(PrincipalInertia {
            moments: [0.0, 0.0, 0.0],
            axes: Mat3::identity(),
            rotation: So3::identity(),
            relative_residual: 0.0,
        });
    }
    let defect = (tensor.m[1] - tensor.m[3])
        .abs()
        .max((tensor.m[2] - tensor.m[6]).abs())
        .max((tensor.m[5] - tensor.m[7]).abs());
    if defect > SYMMETRY_RTOL * scale {
        return Err(MeshInertiaError::NonSymmetricTensor { defect });
    }

    // Work in scale-normalized coordinates to eliminate overflow/underflow.
    let inv_scale = 1.0 / scale;
    let s01 = 0.5 * (tensor.m[1] + tensor.m[3]) * inv_scale;
    let s02 = 0.5 * (tensor.m[2] + tensor.m[6]) * inv_scale;
    let s12 = 0.5 * (tensor.m[5] + tensor.m[7]) * inv_scale;
    let orig = [
        tensor.m[0] * inv_scale,
        s01,
        s02,
        s01,
        tensor.m[4] * inv_scale,
        s12,
        s02,
        s12,
        tensor.m[8] * inv_scale,
    ];
    let mut a = [
        [orig[0], orig[1], orig[2]],
        [orig[3], orig[4], orig[5]],
        [orig[6], orig[7], orig[8]],
    ];
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    for _ in 0..JACOBI_MAX_SWEEPS {
        let off = a[0][1].abs().max(a[0][2].abs()).max(a[1][2].abs());
        if off <= 1.0e-15 {
            break;
        }
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            let apq = a[p][q];
            if apq.abs() <= 1.0e-16 {
                continue;
            }
            let diff = a[q][q] - a[p][p];
            let t = if apq.abs() < 1.0e-15 * diff.abs() {
                apq / diff
            } else {
                let tau = diff / (2.0 * apq);
                let denom = tau.abs() + det::sqrt(1.0 + tau * tau);
                if tau >= 0.0 { 1.0 / denom } else { -1.0 / denom }
            };
            let c = 1.0 / det::sqrt(1.0 + t * t);
            let s = t * c;
            let app = a[p][p];
            let aqq = a[q][q];
            a[p][p] = app - t * apq;
            a[q][q] = aqq + t * apq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;
            for r in 0..3 {
                if r != p && r != q {
                    let arp = a[r][p];
                    let arq = a[r][q];
                    a[r][p] = c * arp - s * arq;
                    a[p][r] = a[r][p];
                    a[r][q] = s * arp + c * arq;
                    a[q][r] = a[r][q];
                }
            }
            for row in &mut v {
                let vrp = row[p];
                let vrq = row[q];
                row[p] = c * vrp - s * vrq;
                row[q] = s * vrp + c * vrq;
            }
        }
    }

    let off_after = a[0][1].abs().max(a[0][2].abs()).max(a[1][2].abs());
    if !off_after.is_finite() || off_after > 1.0e-10 {
        return Err(MeshInertiaError::EigendecompositionFailed {
            reason: "off-diagonal norm did not converge",
        });
    }

    // Sort eigenvalues ascending while keeping columns aligned.
    let mut vals = [a[0][0], a[1][1], a[2][2]];
    let mut cols = [
        [v[0][0], v[1][0], v[2][0]],
        [v[0][1], v[1][1], v[2][1]],
        [v[0][2], v[1][2], v[2][2]],
    ];
    for (i, j) in [(0usize, 1usize), (1, 2), (0, 1)] {
        if vals[i] > vals[j] {
            vals.swap(i, j);
            cols.swap(i, j);
        }
    }

    // Enforce right-handed orientation det(cols) = +1.
    let det_v = dot3(cols[0], cross3(cols[1], cols[2]));
    if !det_v.is_finite() || (det_v.abs() - 1.0).abs() > 1.0e-10 {
        return Err(MeshInertiaError::EigendecompositionFailed {
            reason: "eigenvector basis is not orthonormal",
        });
    }
    if det_v < 0.0 {
        cols[0] = [-cols[0][0], -cols[0][1], -cols[0][2]];
    }

    let axes = Mat3 {
        m: [
            cols[0][0], cols[1][0], cols[2][0], cols[0][1], cols[1][1], cols[2][1], cols[0][2],
            cols[1][2], cols[2][2],
        ],
    };
    let rotation = so3_from_mat3(axes)?;
    let r = rotation.matrix();
    let diag = Mat3 {
        m: [vals[0], 0.0, 0.0, 0.0, vals[1], 0.0, 0.0, 0.0, vals[2]],
    };
    let recon = r.compose(diag).compose(r.transpose());
    let mut residual = 0.0_f64;
    for (got, want) in recon.m.into_iter().zip(orig) {
        let err = (got - want).abs();
        if !err.is_finite() {
            return Err(MeshInertiaError::EigendecompositionFailed {
                reason: "non-finite reconstruction residual",
            });
        }
        residual = residual.max(err);
    }
    if residual > 1.0e-9 {
        return Err(MeshInertiaError::EigendecompositionFailed {
            reason: "eigendecomposition reconstruction residual exceeded 1e-9",
        });
    }

    Ok(PrincipalInertia {
        moments: [vals[0] * scale, vals[1] * scale, vals[2] * scale],
        axes: r,
        rotation,
        relative_residual: residual,
    })
}

/// Verify strict positivity (`I_k > 0`) and triangle inequality `I_0 + I_1 >= I_2`
/// on sorted ascending principal moments `[I_0, I_1, I_2]`.
pub fn check_inertia_triangle_inequality(
    moments: [f64; 3],
    rtol: f64,
) -> Result<(), MeshInertiaError> {
    if !moments.iter().all(|m| m.is_finite() && *m > 0.0) {
        return Err(MeshInertiaError::NonPositivePrincipalInertia { moments });
    }
    let mut sorted = moments;
    sorted.sort_by(f64::total_cmp);
    let tol = rtol.max(0.0) * sorted[2];
    let deficit = sorted[2] - (sorted[0] + sorted[1]);
    if deficit > tol {
        return Err(MeshInertiaError::TriangleInequalityViolation {
            moments: sorted,
            deficit,
        });
    }
    Ok(())
}

/// Repair an invalid inertia tensor by replacing its principal moments with
/// their arithmetic mean `(I_0 + I_1 + I_2) / 3` (`BalanceToMean`).
///
/// Since `R * diag(mean, mean, mean) * R^T == mean * I_3`, the repaired tensor
/// is isotropic and strictly satisfies the triangle inequality (`2*mean >= mean`)
/// whenever `mean > 0`. Returns `(repaired_tensor, original_sorted, repaired_sorted)`.
pub fn balance_inertia_to_mean(
    tensor: Mat3,
) -> Result<(Mat3, [f64; 3], [f64; 3]), MeshInertiaError> {
    let eig = jacobi_symmetric_3x3(tensor)?;
    let mean = (eig.moments[0] + eig.moments[1] + eig.moments[2]) / 3.0;
    if !mean.is_finite() || mean <= 0.0 {
        return Err(MeshInertiaError::NonPositivePrincipalInertia {
            moments: eig.moments,
        });
    }
    let repaired = Mat3 {
        m: [mean, 0.0, 0.0, 0.0, mean, 0.0, 0.0, 0.0, mean],
    };
    Ok((repaired, eig.moments, [mean, mean, mean]))
}

/// Convert a proper orthogonal row-major 3×3 matrix into a validated [`So3`].
pub fn so3_from_mat3(matrix: Mat3) -> Result<So3, GaError> {
    let m = matrix.m;
    let candidates = [
        1.0 + m[0] + m[4] + m[8],
        1.0 + m[0] - m[4] - m[8],
        1.0 - m[0] + m[4] - m[8],
        1.0 - m[0] - m[4] + m[8],
    ];
    let mut index = 0usize;
    for i in 1..4 {
        if candidates[i] > candidates[index] {
            index = i;
        }
    }
    let s = 2.0 * det::sqrt(candidates[index].max(0.0));
    let [w, x, y, z] = match index {
        0 => [
            0.25 * s,
            (m[7] - m[5]) / s,
            (m[2] - m[6]) / s,
            (m[3] - m[1]) / s,
        ],
        1 => [
            (m[7] - m[5]) / s,
            0.25 * s,
            (m[1] + m[3]) / s,
            (m[2] + m[6]) / s,
        ],
        2 => [
            (m[2] - m[6]) / s,
            (m[1] + m[3]) / s,
            0.25 * s,
            (m[5] + m[7]) / s,
        ],
        _ => [
            (m[3] - m[1]) / s,
            (m[2] + m[6]) / s,
            (m[5] + m[7]) / s,
            0.25 * s,
        ],
    };
    let n2 = w * w + x * x + y * y + z * z;
    let inv = if n2 > 0.0 && n2.is_finite() {
        1.0 / det::sqrt(n2)
    } else {
        1.0
    };
    So3::try_from_quat(Quat {
        w: w * inv,
        x: x * inv,
        y: y * inv,
        z: z * inv,
    })
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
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
