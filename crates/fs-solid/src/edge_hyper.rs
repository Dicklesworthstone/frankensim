//! Inversion-safe edge-length-squared hyperelasticity (Stable Neo-Hookean 3D
//! tetrahedra and St. Venant–Kirchhoff 2D triangles / 3D tetrahedra) with
//! Kharevych cancellation-free Rayleigh damping (MuJoCo 4.x `mj_snhCubic`,
//! `ComputeSNH`, `mj_flexPassiveStretch`).
//!
//! By rewriting Smith et al. (2018) Stable Neo-Hookean energy via the exact
//! Cayley–Hamilton identity on the Cauchy–Green tensor `C = Fᵀ F`:
//!
//! `Ψ(F) = V₀ [ (μ/2)(tr(Fᵀ F) - 3) - μ(J - 1) + ((λ + μ)/2)(J - 1)² ]`
//! `     ≡ (1/4) sᵀ K s + γ det(D(s)) + β (J - 1)²`
//!
//! in squared edge-length differences `s_e = L_e² - L₀_e²`, every energy and
//! force term is a **smooth polynomial** in vertex positions with **zero division
//! by current volume `J`**. Elements therefore survive complete tetrahedron
//! collapse (`J = 0`) and full inversion (`J < 0`) under hard robotic pinch
//! grasps, producing smooth restoring forces back toward `J = +1`.
//!
//! # Safety & Determinism
//! - `#![forbid(unsafe_code)]`, zero `.mul_add` / FMA, zero `HashMap`/`HashSet`.
//! - Uses `fs_math::det::sqrt` for bit-reproducible cross-ISA results.

#![forbid(unsafe_code)]

use core::fmt;

use fs_math::det;

const MIN_VOLUME: f64 = 1.0e-15;

/// Local triangle edge ordering matching `Stencil2D::edge`.
pub const TRI_EDGES: [[usize; 2]; 3] = [[1, 2], [2, 0], [0, 1]];
const TRI_EDGE_TO_FACE: [[usize; 2]; 3] = [[1, 2], [2, 0], [0, 1]];

/// Local tetrahedron edge ordering matching `Stencil3D::edge`.
pub const TET_EDGES: [[usize; 2]; 6] = [[0, 1], [1, 2], [2, 0], [2, 3], [0, 3], [1, 3]];
const TET_FACES: [[usize; 3]; 4] = [[2, 1, 0], [0, 1, 3], [1, 2, 3], [2, 0, 3]];
const TET_EDGE_TO_FACE: [[usize; 2]; 6] = [[2, 3], [1, 3], [2, 1], [1, 0], [0, 2], [0, 3]];

/// Refusal errors for edge-length-squared hyperelastic elements and meshes.
#[derive(Clone, Debug, PartialEq)]
pub enum EdgeHyperError {
    /// Empty vertex or element mesh.
    EmptyMesh,
    /// Invalid constitutive parameter.
    InvalidParameter {
        /// Parameter name.
        field: &'static str,
        /// Rejected value.
        value: f64,
    },
    /// Non-finite vertex coordinate or velocity.
    NonFinite {
        /// Diagnostic field name.
        field: &'static str,
        /// Vertex index.
        vertex: usize,
    },
    /// Out-of-range or degenerate rest element.
    InvalidElement {
        /// Element index.
        element: usize,
        /// Diagnostic reason.
        reason: &'static str,
    },
    /// Input/output slice length mismatch.
    LengthMismatch {
        /// Diagnostic field name.
        field: &'static str,
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },
}

impl fmt::Display for EdgeHyperError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyMesh => write!(f, "edge hyperelastic mesh must be non-empty"),
            Self::InvalidParameter { field, value } => {
                write!(f, "invalid edge hyperelastic parameter {field}={value}")
            }
            Self::NonFinite { field, vertex } => {
                write!(f, "non-finite value in {field}[{vertex}]")
            }
            Self::InvalidElement { element, reason } => {
                write!(f, "invalid element {element}: {reason}")
            }
            Self::LengthMismatch {
                field,
                expected,
                actual,
            } => write!(f, "{field}: expected length {expected}, got {actual}"),
        }
    }
}

impl std::error::Error for EdgeHyperError {}

/// Constitutive model for 3D edge-length-squared tetrahedra.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EdgeTetConstitutive {
    /// Inversion-safe Smith et al. (2018) Stable Neo-Hookean polynomial formulation.
    StableNeoHookean,
    /// Saint Venant–Kirchhoff quadratic Green–Lagrange strain energy.
    StVk,
}

/// Isotropic material parameters for edge-length-squared hyperelasticity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EdgeHyperMaterial {
    /// Young's modulus `E > 0` `[Pa]`.
    pub young_modulus: f64,
    /// Poisson's ratio `ν ∈ (-1, 0.5)` (dimensionless).
    pub poisson_ratio: f64,
    /// Rayleigh damping parameter `β >= 0` `[s]` (for StVK Kharevych edge damping).
    pub damping: f64,
}

impl EdgeHyperMaterial {
    /// Validate physical admissibility of isotropic elastic parameters.
    ///
    /// # Errors
    /// Refuses non-positive `young_modulus`, `poisson_ratio` outside `(-1, 0.5)`, or negative `damping`.
    pub fn validate(&self) -> Result<(), EdgeHyperError> {
        if !self.young_modulus.is_finite() || self.young_modulus <= 0.0 {
            return Err(EdgeHyperError::InvalidParameter {
                field: "young_modulus",
                value: self.young_modulus,
            });
        }
        if !self.poisson_ratio.is_finite()
            || self.poisson_ratio <= -1.0
            || self.poisson_ratio >= 0.5
        {
            return Err(EdgeHyperError::InvalidParameter {
                field: "poisson_ratio",
                value: self.poisson_ratio,
            });
        }
        if !self.damping.is_finite() || self.damping < 0.0 {
            return Err(EdgeHyperError::InvalidParameter {
                field: "damping",
                value: self.damping,
            });
        }
        Ok(())
    }

    /// 3D Lamé parameters `(μ, λ)`.
    #[must_use]
    pub fn lame_3d(&self) -> (f64, f64) {
        let e = self.young_modulus;
        let nu = self.poisson_ratio;
        let mu = e / (2.0 * (1.0 + nu));
        let lambda = (e * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu));
        (mu, lambda)
    }

    /// 2D plane-stress Lamé parameters `(μ, λ_ps)`.
    #[must_use]
    pub fn lame_plane_stress(&self) -> (f64, f64) {
        let e = self.young_modulus;
        let nu = self.poisson_ratio;
        let mu = e / (2.0 * (1.0 + nu));
        let lambda_ps = (e * nu) / (1.0 - nu * nu);
        (mu, lambda_ps)
    }
}

/// Precomputed per-tetrahedron edge-length-squared stiffness record.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EdgeTetElement {
    /// Vertex indices `[v0, v1, v2, v3]`.
    pub verts: [usize; 4],
    /// Rest edge lengths `L₀` in [`TET_EDGES`] order.
    pub rest_lengths: [f64; 6],
    /// Symmetric `6 × 6` quadratic edge metric `K` (row-major).
    pub metric: [[f64; 6]; 6],
    /// Guaranteed-SPD isotropic Lamé edge damping metric `K_damp = V₀ (μ tr(B_e B_f) + (λ/2) tr(B_e) tr(B_f))`
    /// ensuring strictly non-negative Rayleigh dissipation power under both StVK and SNH.
    pub damping_metric: [[f64; 6]; 6],
    /// Signed rest volume `V = det(Dm) / 6` (may be positive or negative; `|V| = V₀`).
    pub signed_rest_volume: f64,
    /// SNH cubic coefficient `γ = -μ / (72 V₀)` (`0.0` for StVK).
    pub snh_gamma: f64,
    /// SNH volumetric penalty coefficient `β = V₀ (λ + 2 μ) / 2` (`0.0` for StVK).
    pub snh_beta: f64,
    /// Reciprocal signed reference determinant `1 / det(Dm) = 1 / (6 V)`.
    pub inv_det_dm: f64,
}

/// Evaluation receipt for an edge-length-squared tetrahedral mesh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EdgeTetEvalReceipt {
    /// Total elastic strain energy `U` `[J]`.
    pub elastic_energy_j: f64,
    /// Minimum signed volume ratio `J = det(F)` across all elements (negative means inverted).
    pub min_volume_ratio: f64,
    /// Count of collapsed or inverted tetrahedra (`J <= 0`).
    pub inverted_elements: usize,
}

/// Per-tetrahedron irreversible plastic squared-edge-length offsets `s_plastic[t][0..6]`
/// constrained to the exact isochoric manifold `det(G(L₀² + s_plastic)) = det(G(L₀²))`.
#[derive(Clone, Debug, PartialEq)]
pub struct EdgeTetPlasticState {
    offsets: Vec<[f64; 6]>,
}

impl EdgeTetPlasticState {
    /// Initialize zero plastic stretch state for `mesh`.
    #[must_use]
    pub fn zero_for(mesh: &EdgeTetMesh) -> Self {
        Self {
            offsets: vec![[0.0; 6]; mesh.elements.len()],
        }
    }

    /// Per-element plastic squared-edge-length offsets `[m²]`.
    #[must_use]
    pub fn offsets(&self) -> &[[f64; 6]] {
        &self.offsets
    }

    /// Reset all plastic offsets to zero without reallocating.
    pub fn reset(&mut self) {
        for slot in &mut self.offsets {
            *slot = [0.0; 6];
        }
    }
}

/// Minimum triangle interior angle `[deg]` below which [`EdgeTriMesh::sliver_triangles`]
/// emits a sliver-mesh diagnostic warning (MuJoCo `Q3` `< 3 deg` check).
pub const SLIVER_ANGLE_WARN_DEG: f64 = 3.0;

/// Per-triangle irreversible 2D plastic squared-edge-length offsets `s_plastic[t][0..3]`
/// constrained to the exact area-preserving manifold `det(G_2D(L₀² + s_plastic)) = det(G_2D(L₀²))`
/// (`Q3` 2D membrane stretch plasticity).
#[derive(Clone, Debug, PartialEq)]
pub struct EdgeTriPlasticState {
    offsets: Vec<[f64; 3]>,
}

impl EdgeTriPlasticState {
    /// Initialize zero 2D plastic stretch state for `mesh`.
    #[must_use]
    pub fn zero_for(mesh: &EdgeTriMesh) -> Self {
        Self {
            offsets: vec![[0.0; 3]; mesh.elements.len()],
        }
    }

    /// Per-triangle plastic squared-edge-length offsets `[m²]`.
    #[must_use]
    pub fn offsets(&self) -> &[[f64; 3]] {
        &self.offsets
    }

    /// Reset all 2D plastic offsets to zero without reallocating.
    pub fn reset(&mut self) {
        for slot in &mut self.offsets {
            *slot = [0.0; 3];
        }
    }
}

/// Exact 2D triangle Gram determinant `16 * Area^2 = 2(q0*q1 + q1*q2 + q2*q0) - (q0^2 + q1^2 + q2^2)`
/// and its analytical gradient `∂det/∂q` for 3 squared edge lengths `q[0..3]`.
#[must_use]
pub fn gram_det_2d(q: [f64; 3]) -> (f64, [f64; 3]) {
    let [q0, q1, q2] = q;
    let det_val = 2.0 * (q0 * q1 + q1 * q2 + q2 * q0) - (q0 * q0 + q1 * q1 + q2 * q2);
    let grad = [
        2.0 * (q1 + q2 - q0),
        2.0 * (q0 + q2 - q1),
        2.0 * (q0 + q1 - q2),
    ];
    (det_val, grad)
}

/// First-Law-closed receipt from [`EdgeTetMesh::apply_stretch_plastic_return_map`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EdgePlasticReceipt {
    /// Elastic strain energy immediately before the return map `[J]`.
    pub energy_before_j: f64,
    /// Elastic strain energy immediately after the return map `[J]`.
    pub energy_after_j: f64,
    /// Net elastic strain energy dissipated into permanent plastic flow `U_before - U_after` `[J]`.
    pub plastic_dissipated_j: f64,
    /// Number of tetrahedra whose equivalent von Mises deviatoric strain exceeded `yield_strain`.
    pub yielded_elements: usize,
    /// Maximum relative rest-Gram-determinant drift `|det(G_new) - det(G_0)| / det(G_0)` across yielded tets.
    pub max_volume_sq_drift: f64,
}

/// Compute the 3D tetrahedron Gram determinant `det(G(q))` and optional gradient `∂det/∂q`
/// for 6 squared edge lengths `q[0..6]` in [`TET_EDGES`] order (MuJoCo `gramDet3D`).
#[inline]
#[must_use]
pub fn gram_det_3d(q: [f64; 6]) -> (f64, [f64; 6]) {
    let a = q[0];
    let b = q[2];
    let c = q[4];
    let d = 0.5 * (q[0] + q[2] - q[1]);
    let e = 0.5 * (q[0] + q[4] - q[5]);
    let f = 0.5 * (q[2] + q[4] - q[3]);
    let c0 = b * c - f * f;
    let c1 = a * c - e * e;
    let c2 = a * b - d * d;
    let c3 = e * f - c * d;
    let c4 = d * f - b * e;
    let c5 = d * e - a * f;
    let grad = [c0 + c3 + c4, -c3, c1 + c3 + c5, -c5, c2 + c4 + c5, -c4];
    (a * c0 + d * c3 + e * c4, grad)
}

/// Compiled edge-length-squared 3D tetrahedral mesh supporting both inversion-safe
/// Stable Neo-Hookean (`snh_cubic`) and StVK + Kharevych Rayleigh damping.
#[derive(Clone, Debug, PartialEq)]
pub struct EdgeTetMesh {
    constitutive: EdgeTetConstitutive,
    material: EdgeHyperMaterial,
    vertex_count: usize,
    elements: Vec<EdgeTetElement>,
}

/// Precomputed per-triangle 2D plane-stress StVK edge-length-squared record.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EdgeTriElement {
    /// Vertex indices `[v0, v1, v2]`.
    pub verts: [usize; 3],
    /// Rest edge lengths `L₀` in [`TRI_EDGES`] order.
    pub rest_lengths: [f64; 3],
    /// Symmetric `3 × 3` quadratic edge metric `K`.
    pub metric: [[f64; 3]; 3],
    /// Rest triangle area `A₀ > 0`.
    pub rest_area: f64,
}

/// Compiled 2D triangle membrane mesh with StVK edge elasticity and Kharevych
/// cancellation-free Rayleigh damping.
#[derive(Clone, Debug, PartialEq)]
pub struct EdgeTriMesh {
    material: EdgeHyperMaterial,
    thickness: f64,
    vertex_count: usize,
    elements: Vec<EdgeTriElement>,
}

/// Compute Gram-matrix difference determinant `P(s) = det(D(s))` and accumulate
/// `2 * γ * ∂P/∂s` into `tension[0..6]` (MuJoCo `mj_snhCubic`).
#[inline]
#[must_use]
pub fn snh_cubic_energy_and_tension(s: [f64; 6], gamma: f64, tension: &mut [f64; 6]) -> f64 {
    let a = s[0];
    let b = s[2];
    let c = s[4];
    let d = 0.5 * (s[0] + s[2] - s[1]);
    let e = 0.5 * (s[0] + s[4] - s[5]);
    let f = 0.5 * (s[2] + s[4] - s[3]);

    let cof0 = b * c - f * f;
    let cof1 = a * c - e * e;
    let cof2 = a * b - d * d;
    let cof3 = e * f - c * d;
    let cof4 = d * f - b * e;
    let cof5 = d * e - a * f;

    let det_d = a * cof0 + d * cof3 + e * cof4;
    let two_gamma = 2.0 * gamma;
    tension[0] += two_gamma * (cof0 + cof3 + cof4);
    tension[1] += two_gamma * (-cof3);
    tension[2] += two_gamma * (cof1 + cof3 + cof5);
    tension[3] += two_gamma * (-cof5);
    tension[4] += two_gamma * (cof2 + cof4 + cof5);
    tension[5] += two_gamma * (-cof4);

    gamma * det_d
}

/// Signed volume ratio `J = det(F)` and exact vertex gradients `∂J / ∂x_v` (`v = 0..4`)
/// for a tetrahedron with edge vectors `edgevec[e] = x[e.0] - x[e.1]` in [`TET_EDGES`] order.
#[inline]
#[must_use]
pub fn tet_volume_ratio_and_grad(
    edgevec: &[[f64; 3]; 6],
    inv_det_dm: f64,
) -> (f64, [[f64; 3]; 4]) {
    // Edges from v0 to v1, v2, v3 in TET_EDGES ordering:
    //   e0 = x0 - x1 => a = x1 - x0 = -e0
    //   e2 = x2 - x0 => b = x2 - x0 =  e2
    //   e4 = x0 - x3 => c = x3 - x0 = -e4
    let a = [-edgevec[0][0], -edgevec[0][1], -edgevec[0][2]];
    let b = edgevec[2];
    let c = [-edgevec[4][0], -edgevec[4][1], -edgevec[4][2]];

    let g1 = cross3(b, c);
    let g2 = cross3(c, a);
    let g3 = cross3(a, b);
    let j_ratio = inv_det_dm * dot3(a, g1);

    let mut grad = [[0.0; 3]; 4];
    for x in 0..3 {
        grad[1][x] = g1[x] * inv_det_dm;
        grad[2][x] = g2[x] * inv_det_dm;
        grad[3][x] = g3[x] * inv_det_dm;
        grad[0][x] = -(grad[1][x] + grad[2][x] + grad[3][x]);
    }
    (j_ratio, grad)
}

impl EdgeTetMesh {
    /// Compile an edge-length-squared tetrahedral mesh from rest positions and connectivity.
    ///
    /// # Errors
    /// Refuses empty meshes, invalid material parameters, non-finite coordinates, or
    /// degenerate zero-volume tetrahedra.
    pub fn from_rest_mesh(
        rest_positions: &[[f64; 3]],
        tets: &[[usize; 4]],
        material: EdgeHyperMaterial,
        constitutive: EdgeTetConstitutive,
    ) -> Result<Self, EdgeHyperError> {
        material.validate()?;
        if rest_positions.is_empty() || tets.is_empty() {
            return Err(EdgeHyperError::EmptyMesh);
        }
        check_positions("rest_positions", rest_positions)?;

        let nvert = rest_positions.len();
        let (mu, lambda) = material.lame_3d();
        let mut elements = Vec::with_capacity(tets.len());

        for (t, &verts) in tets.iter().enumerate() {
            for &v in &verts {
                if v >= nvert {
                    return Err(EdgeHyperError::InvalidElement {
                        element: t,
                        reason: "vertex index out of range",
                    });
                }
            }
            let p = [
                rest_positions[verts[0]],
                rest_positions[verts[1]],
                rest_positions[verts[2]],
                rest_positions[verts[3]],
            ];
            let signed_vol = tet_signed_volume(p);
            let vol0 = signed_vol.abs();
            if !vol0.is_finite() || vol0 <= MIN_VOLUME {
                return Err(EdgeHyperError::InvalidElement {
                    element: t,
                    reason: "degenerate tetrahedron with near-zero rest volume",
                });
            }

            let mut rest_lengths = [0.0; 6];
            for e in 0..6 {
                rest_lengths[e] = norm3(sub3(p[TET_EDGES[e][0]], p[TET_EDGES[e][1]]));
            }

            let mut basis = [[[0.0; 3]; 3]; 6];
            for e in 0..6 {
                basis[e] = tet_edge_basis(
                    p,
                    TET_FACES[TET_EDGE_TO_FACE[e][0]],
                    TET_FACES[TET_EDGE_TO_FACE[e][1]],
                    signed_vol,
                );
            }

            let (mu_k, la_k, snh_gamma, snh_beta) = match constitutive {
                EdgeTetConstitutive::StableNeoHookean => (
                    mu * vol0,
                    -mu * vol0,
                    -mu / (72.0 * vol0),
                    0.5 * vol0 * (lambda + 2.0 * mu),
                ),
                EdgeTetConstitutive::StVk => (mu * vol0, 0.5 * lambda * vol0, 0.0, 0.0),
            };
            let metric = build_metric_6x6(&basis, mu_k, la_k);
            let damping_metric = match constitutive {
                EdgeTetConstitutive::StVk => metric,
                EdgeTetConstitutive::StableNeoHookean => {
                    build_metric_6x6(&basis, mu * vol0, 0.5 * lambda * vol0)
                }
            };
            elements.push(EdgeTetElement {
                verts,
                rest_lengths,
                metric,
                damping_metric,
                signed_rest_volume: signed_vol,
                snh_gamma,
                snh_beta,
                inv_det_dm: 1.0 / (6.0 * signed_vol),
            });
        }

        Ok(Self {
            constitutive,
            material,
            vertex_count: nvert,
            elements,
        })
    }

    /// Constitutive model variant.
    #[must_use]
    pub const fn constitutive(&self) -> EdgeTetConstitutive {
        self.constitutive
    }

    /// Material parameters.
    #[must_use]
    pub const fn material(&self) -> EdgeHyperMaterial {
        self.material
    }

    /// Compiled tetrahedral elements.
    #[must_use]
    pub fn elements(&self) -> &[EdgeTetElement] {
        &self.elements
    }

    /// Evaluate exact elastic forces (`-∂U/∂x`), optional Kharevych cancellation-free
    /// Rayleigh damping forces (when `velocities` and `timestep > 0` are supplied in
    /// StVK mode, or exact continuous edge-rate damping in SNH mode), and strain energy
    /// into caller-allocated `forces_out` with zero heap allocations.
    ///
    /// `forces_out` is zeroed before accumulation.
    ///
    /// # Errors
    /// Refuses length mismatches, non-finite inputs, or invalid `timestep`.
    pub fn evaluate_into(
        &self,
        positions: &[[f64; 3]],
        velocities: Option<&[[f64; 3]]>,
        timestep: f64,
        forces_out: &mut [[f64; 3]],
    ) -> Result<EdgeTetEvalReceipt, EdgeHyperError> {
        self.evaluate_with_plastic_into(positions, velocities, None, timestep, forces_out)
    }

    /// Evaluate exact elastic forces (`-∂U/∂x`), optional Kharevych Rayleigh damping,
    /// and strain energy with optional per-element isochoric plastic offsets
    /// `s_el[e] = L_e² - L₀_e² - s_plastic[e]`, with zero heap allocations.
    ///
    /// # Errors
    /// Refuses length mismatches, non-finite inputs, or negative `timestep`.
    pub fn evaluate_with_plastic_into(
        &self,
        positions: &[[f64; 3]],
        velocities: Option<&[[f64; 3]]>,
        plastic: Option<&EdgeTetPlasticState>,
        timestep: f64,
        forces_out: &mut [[f64; 3]],
    ) -> Result<EdgeTetEvalReceipt, EdgeHyperError> {
        if positions.len() != self.vertex_count {
            return Err(EdgeHyperError::LengthMismatch {
                field: "positions",
                expected: self.vertex_count,
                actual: positions.len(),
            });
        }
        if forces_out.len() != self.vertex_count {
            return Err(EdgeHyperError::LengthMismatch {
                field: "forces_out",
                expected: self.vertex_count,
                actual: forces_out.len(),
            });
        }
        check_positions("positions", positions)?;
        if let Some(vels) = velocities {
            if vels.len() != self.vertex_count {
                return Err(EdgeHyperError::LengthMismatch {
                    field: "velocities",
                    expected: self.vertex_count,
                    actual: vels.len(),
                });
            }
            check_positions("velocities", vels)?;
        }
        if let Some(pl) = plastic {
            if pl.offsets.len() != self.elements.len() {
                return Err(EdgeHyperError::LengthMismatch {
                    field: "plastic.offsets",
                    expected: self.elements.len(),
                    actual: pl.offsets.len(),
                });
            }
        }
        if !timestep.is_finite() || timestep < 0.0 {
            return Err(EdgeHyperError::InvalidParameter {
                field: "timestep",
                value: timestep,
            });
        }

        forces_out.fill([0.0; 3]);
        let mut elastic_energy_j = 0.0_f64;
        let mut min_volume_ratio = f64::INFINITY;
        let mut inverted_elements = 0usize;

        let do_damp = velocities.is_some() && self.material.damping > 0.0;

        for (elem_idx, elem) in self.elements.iter().enumerate() {
            let pl_off = plastic.map_or([0.0; 6], |pl| pl.offsets[elem_idx]);
            let mut edgevec = [[0.0; 3]; 6];
            let mut cur_len = [0.0; 6];
            let mut s = [0.0; 6];
            for e in 0..6 {
                let va = elem.verts[TET_EDGES[e][0]];
                let vb = elem.verts[TET_EDGES[e][1]];
                let ev = sub3(positions[va], positions[vb]);
                edgevec[e] = ev;
                let l2 = dot3(ev, ev);
                cur_len[e] = det::sqrt(l2);
                let l0 = elem.rest_lengths[e];
                s[e] = l2 - l0 * l0 - pl_off[e];
            }

            let mut tension = [0.0; 6];
            for e in 0..6 {
                let mut sum = 0.0;
                for a in 0..6 {
                    sum += elem.metric[e][a] * s[a];
                }
                tension[e] = sum;
            }
            // Quadratic energy: 0.25 * s^T K s.
            let mut quad_e = 0.0;
            for e in 0..6 {
                quad_e += s[e] * tension[e];
            }
            elastic_energy_j += 0.25 * quad_e;

            let (j_ratio, j_grad) = tet_volume_ratio_and_grad(&edgevec, elem.inv_det_dm);
            min_volume_ratio = min_volume_ratio.min(j_ratio);
            if j_ratio <= 0.0 {
                inverted_elements += 1;
            }

            match self.constitutive {
                EdgeTetConstitutive::StableNeoHookean => {
                    elastic_energy_j +=
                        snh_cubic_energy_and_tension(s, elem.snh_gamma, &mut tension);
                    let jm1 = j_ratio - 1.0;
                    elastic_energy_j += elem.snh_beta * jm1 * jm1;
                    let pressure = 2.0 * elem.snh_beta * jm1;
                    for v_local in 0..4 {
                        let vi = elem.verts[v_local];
                        for x in 0..3 {
                            forces_out[vi][x] -= pressure * j_grad[v_local][x];
                        }
                    }
                }
                EdgeTetConstitutive::StVk => {}
            }

            scatter_tet_edge_forces(forces_out, &elem.verts, &tension, &edgevec);

            // Kharevych cancellation-free Rayleigh damping:
            // Δ(L²) = L² - L_prev² = dL * (2*L - dL), where dL = edge_vel * dt,
            // avoiding catastrophic cancellation and vanishing identically under rigid motion!
            if let Some(vels) = velocities {
                if do_damp {
                    let mut damp_elong = [0.0; 6];
                    for e in 0..6 {
                        let va = elem.verts[TET_EDGES[e][0]];
                        let vb = elem.verts[TET_EDGES[e][1]];
                        let dv = sub3(vels[va], vels[vb]);
                        // d(L^2)/dt = 2 * edgevec · dv.
                        if timestep > 0.0 && cur_len[e] > MIN_VOLUME {
                            let edge_vel = dot3(edgevec[e], dv) / cur_len[e];
                            let dl = edge_vel * timestep;
                            damp_elong[e] =
                                (self.material.damping / timestep) * dl * (2.0 * cur_len[e] - dl);
                        } else {
                            damp_elong[e] = self.material.damping * 2.0 * dot3(edgevec[e], dv);
                        }
                    }
                    let mut damp_tension = [0.0; 6];
                    for e in 0..6 {
                        let mut sum = 0.0;
                        for a in 0..6 {
                            sum += elem.damping_metric[e][a] * damp_elong[a];
                        }
                        damp_tension[e] = sum;
                    }
                    scatter_tet_edge_forces(forces_out, &elem.verts, &damp_tension, &edgevec);
                }
            }
        }

        Ok(EdgeTetEvalReceipt {
            elastic_energy_j,
            min_volume_ratio,
            inverted_elements,
        })
    }

    /// Compute the tensile-only SPD edge-geometric stiffness clamping
    /// `tension_spd[e] = max(tension[e], 0)` for one element (MuJoCo `mj_stretchStiffness`),
    /// guaranteeing a strictly positive-semidefinite geometric tangent for Newton/CG solvers.
    #[must_use]
    pub fn tensile_spd_tensions(&self, elem_idx: usize, positions: &[[f64; 3]]) -> [f64; 6] {
        let elem = &self.elements[elem_idx];
        let mut s = [0.0; 6];
        for e in 0..6 {
            let va = elem.verts[TET_EDGES[e][0]];
            let vb = elem.verts[TET_EDGES[e][1]];
            let ev = sub3(positions[va], positions[vb]);
            let l0 = elem.rest_lengths[e];
            s[e] = dot3(ev, ev) - l0 * l0;
        }
        let mut tension = [0.0; 6];
        for e in 0..6 {
            let mut sum = 0.0;
            for a in 0..6 {
                sum += elem.metric[e][a] * s[a];
            }
            tension[e] = sum;
        }
        if matches!(self.constitutive, EdgeTetConstitutive::StableNeoHookean) {
            let _ = snh_cubic_energy_and_tension(s, elem.snh_gamma, &mut tension);
        }
        for t in &mut tension {
            *t = t.max(0.0);
        }
        tension
    }

    /// Apply the von Mises (`J2`) deviatoric edge-metric stretch return map with exact
    /// closed-form depressed-cubic volume preservation `det(G(L₀² + s_plastic)) == det(G(L₀²))`
    /// (MuJoCo 4.x `engine_forward.c:1840-1948`), emitting First-Law-exact plastic
    /// energy dissipation `U_before - U_after` in [`EdgePlasticReceipt`].
    ///
    /// # Errors
    /// Refuses non-positive `yield_strain`, non-finite positions, or length mismatches.
    pub fn apply_stretch_plastic_return_map(
        &self,
        positions: &[[f64; 3]],
        yield_strain: f64,
        plastic: &mut EdgeTetPlasticState,
    ) -> Result<EdgePlasticReceipt, EdgeHyperError> {
        if !yield_strain.is_finite() || yield_strain <= 0.0 {
            return Err(EdgeHyperError::InvalidParameter {
                field: "yield_strain",
                value: yield_strain,
            });
        }
        if positions.len() != self.vertex_count {
            return Err(EdgeHyperError::LengthMismatch {
                field: "positions",
                expected: self.vertex_count,
                actual: positions.len(),
            });
        }
        check_positions("positions", positions)?;
        if plastic.offsets.len() != self.elements.len() {
            return Err(EdgeHyperError::LengthMismatch {
                field: "plastic.offsets",
                expected: self.elements.len(),
                actual: plastic.offsets.len(),
            });
        }

        let mut energy_before_j = 0.0_f64;
        let mut energy_after_j = 0.0_f64;
        let mut yielded_elements = 0usize;
        let mut max_volume_sq_drift = 0.0_f64;

        for (elem_idx, elem) in self.elements.iter().enumerate() {
            let mut g = [0.0; 6];
            let mut def_sq = [0.0; 6];
            let mut edgevec = [[0.0; 3]; 6];
            for e in 0..6 {
                let va = elem.verts[TET_EDGES[e][0]];
                let vb = elem.verts[TET_EDGES[e][1]];
                let ev = sub3(positions[va], positions[vb]);
                edgevec[e] = ev;
                def_sq[e] = dot3(ev, ev);
                g[e] = elem.rest_lengths[e] * elem.rest_lengths[e];
            }

            let sp = &mut plastic.offsets[elem_idx];
            let e_before = self.element_energy(elem, &edgevec, def_sq, g, *sp);
            energy_before_j += e_before;

            // Use the strictly SPD Lamé metric for deviatoric/hydrostatic splitting so
            // g^T K_lame g > 0 and mu_t > 0 hold identically for both StVK and SNH!
            let k = &elem.damping_metric;
            let mut s_el = [0.0; 6];
            for e in 0..6 {
                s_el[e] = def_sq[e] - g[e] - sp[e];
            }
            let f_vec = mul6(k, s_el);
            let h_vec = mul6(k, g);
            let g_h = dot6(g, h_vec);
            if g_h.abs() <= MIN_VOLUME {
                energy_after_j += e_before;
                continue;
            }
            let alpha = dot6(g, f_vec) / g_h;
            let mut s_dev = [0.0; 6];
            let mut f_dev = [0.0; 6];
            for e in 0..6 {
                s_dev[e] = s_el[e] - alpha * g[e];
                f_dev[e] = f_vec[e] - alpha * h_vec[e];
            }

            // Compute tr(P * K_t) where P_ab = (e0_a · e0_b)^2 for exact shear modulus mu_t.
            let mut tr_pk = 0.0;
            for a in 0..6 {
                tr_pk += g[a] * g[a] * k[a][a];
            }
            const FACE_TRIPLES: [[usize; 3]; 4] = [[0, 1, 2], [0, 4, 5], [1, 3, 5], [2, 3, 4]];
            for [a, b, c] in FACE_TRIPLES {
                let dab = g[a] + g[b] - g[c];
                let dac = g[a] + g[c] - g[b];
                let dbc = g[b] + g[c] - g[a];
                tr_pk += 0.5 * (dab * dab * k[a][b] + dac * dac * k[a][c] + dbc * dbc * k[b][c]);
            }
            let s0 = g[0] + g[3];
            let s1 = g[1] + g[4];
            let s2 = g[2] + g[5];
            let d03 = s1 - s2;
            let d14 = s2 - s0;
            let d25 = s0 - s1;
            tr_pk += 0.5 * (d03 * d03 * k[0][3] + d14 * d14 * k[1][4] + d25 * d25 * k[2][5]);

            let mu_t = (tr_pk - g_h / 3.0) / 5.0;
            if mu_t <= MIN_VOLUME {
                energy_after_j += e_before;
                continue;
            }

            let dev_norm_sq = (dot6(s_dev, f_dev) / (4.0 * mu_t)).max(0.0);
            let eps_eq = det::sqrt((2.0 * dev_norm_sq) / 3.0);

            if eps_eq > yield_strain * (1.0 + 16.0 * f64::EPSILON) {
                let scale = 1.0 - yield_strain / eps_eq;
                let mut sp_dev = [0.0; 6];
                for e in 0..6 {
                    sp_dev[e] = sp[e] + scale * s_dev[e];
                }
                let beta = dot6(h_vec, sp_dev) / g_h;
                for e in 0..6 {
                    sp_dev[e] -= beta * g[e];
                }

                // Exact depressed cubic: det(G(u*g + sp_dev)) = det(G(g))
                //   c3 * u^3 + c1 * u + c0 - c3 = 0.
                let (c3, _) = gram_det_3d(g);
                let (c0, grad_sp) = gram_det_3d(sp_dev);
                let c1 = dot6(grad_sp, g);
                let mut u = 1.0_f64;
                if c3 > MIN_VOLUME {
                    let m2 = (-c1 / (3.0 * c3)).max(0.0);
                    if m2 > MIN_VOLUME {
                        let m_val = det::sqrt(m2);
                        let r_val = (c3 - c0) / (2.0 * c3 * m_val * m2);
                        if r_val >= 1.0 {
                            let arg = r_val + det::sqrt((r_val * r_val - 1.0).max(0.0));
                            let w_cbrt = det::exp(det::ln(arg) / 3.0);
                            u = m_val * (w_cbrt + 1.0 / w_cbrt);
                        } else {
                            let rc = r_val.clamp(-1.0, 1.0);
                            let acos_r = det::atan2(det::sqrt((1.0 - rc * rc).max(0.0)), rc);
                            u = 2.0 * m_val * det::sin_cos(acos_r / 3.0).1;
                        }
                    }
                }
                let mut g_new = [0.0; 6];
                for e in 0..6 {
                    sp[e] = (sp_dev[e] + (u - 1.0) * g[e]).max(-0.99 * g[e]);
                    g_new[e] = g[e] + sp[e];
                }
                if c3 > MIN_VOLUME {
                    let (det_new, _) = gram_det_3d(g_new);
                    max_volume_sq_drift = max_volume_sq_drift.max((det_new - c3).abs() / c3);
                }
                yielded_elements += 1;
                energy_after_j += self.element_energy(elem, &edgevec, def_sq, g, *sp);
            } else {
                energy_after_j += e_before;
            }
        }

        Ok(EdgePlasticReceipt {
            energy_before_j,
            energy_after_j,
            plastic_dissipated_j: energy_before_j - energy_after_j,
            yielded_elements,
            max_volume_sq_drift,
        })
    }

    fn element_energy(
        &self,
        elem: &EdgeTetElement,
        edgevec: &[[f64; 3]; 6],
        def_sq: [f64; 6],
        g: [f64; 6],
        sp: [f64; 6],
    ) -> f64 {
        let mut s = [0.0; 6];
        for e in 0..6 {
            s[e] = def_sq[e] - g[e] - sp[e];
        }
        let mut tension = mul6(&elem.metric, s);
        let mut energy = 0.25 * dot6(s, tension);
        if matches!(self.constitutive, EdgeTetConstitutive::StableNeoHookean) {
            energy += snh_cubic_energy_and_tension(s, elem.snh_gamma, &mut tension);
            let (j_ratio, _) = tet_volume_ratio_and_grad(edgevec, elem.inv_det_dm);
            let jm1 = j_ratio - 1.0;
            energy += elem.snh_beta * jm1 * jm1;
        }
        energy
    }
}

impl EdgeTriMesh {
    /// Compile a 2D triangle membrane mesh with plane-stress StVK edge elasticity
    /// and Kharevych cancellation-free Rayleigh damping.
    ///
    /// # Errors
    /// Refuses empty meshes, invalid material/thickness, non-finite coordinates, or
    /// degenerate zero-area triangles.
    pub fn from_rest_mesh(
        rest_positions: &[[f64; 3]],
        tris: &[[usize; 3]],
        material: EdgeHyperMaterial,
        thickness: f64,
    ) -> Result<Self, EdgeHyperError> {
        material.validate()?;
        if !thickness.is_finite() || thickness <= 0.0 {
            return Err(EdgeHyperError::InvalidParameter {
                field: "thickness",
                value: thickness,
            });
        }
        if rest_positions.is_empty() || tris.is_empty() {
            return Err(EdgeHyperError::EmptyMesh);
        }
        check_positions("rest_positions", rest_positions)?;

        let nvert = rest_positions.len();
        let (mu, lambda_ps) = material.lame_plane_stress();
        let mut elements = Vec::with_capacity(tris.len());

        for (t, &verts) in tris.iter().enumerate() {
            for &v in &verts {
                if v >= nvert {
                    return Err(EdgeHyperError::InvalidElement {
                        element: t,
                        reason: "vertex index out of range",
                    });
                }
            }
            let p = [
                rest_positions[verts[0]],
                rest_positions[verts[1]],
                rest_positions[verts[2]],
            ];
            let area = 0.5 * norm3(cross3(sub3(p[1], p[0]), sub3(p[2], p[0])));
            if !area.is_finite() || area <= MIN_VOLUME {
                return Err(EdgeHyperError::InvalidElement {
                    element: t,
                    reason: "degenerate triangle with near-zero rest area",
                });
            }
            let mut rest_lengths = [0.0; 3];
            for e in 0..3 {
                rest_lengths[e] = norm3(sub3(p[TRI_EDGES[e][0]], p[TRI_EDGES[e][1]]));
            }
            let mut basis = [[[0.0; 3]; 3]; 3];
            for e in 0..3 {
                basis[e] = tri_edge_basis(
                    p,
                    TRI_EDGES[TRI_EDGE_TO_FACE[e][0]],
                    TRI_EDGES[TRI_EDGE_TO_FACE[e][1]],
                    area,
                );
            }
            let measure = area * thickness;
            let metric = build_metric_3x3(&basis, mu * measure, 0.5 * lambda_ps * measure);
            elements.push(EdgeTriElement {
                verts,
                rest_lengths,
                metric,
                rest_area: area,
            });
        }

        Ok(Self {
            material,
            thickness,
            vertex_count: nvert,
            elements,
        })
    }

    /// Compile a 2D triangle membrane mesh with optional independent orthotropic in-plane
    /// `shear_modulus_pa` (`el.shear` in MJCF, `Q3`) aligned with optional per-vertex UV
    /// `texcoords` (falling back to edge 0 + in-plane orthogonal when `texcoords` is `None`).
    ///
    /// When `shear_modulus_pa` is `None` (or `<= 0`), produces the exact isotropic plane-stress
    /// metric of [`Self::from_rest_mesh`]. When `Some(g_xy)` with `g_xy > 0`, compiles the exact
    /// orthotropic plane-stress tensor `(C_11, C_12, G_xy)` directly into each triangle's
    /// `3 × 3` edge metric with zero runtime overhead!
    ///
    /// # Errors
    /// Refuses empty meshes, invalid material/thickness/shear, non-finite coordinates, or
    /// degenerate zero-area triangles.
    pub fn from_rest_mesh_with_shear(
        rest_positions: &[[f64; 3]],
        tris: &[[usize; 3]],
        material: EdgeHyperMaterial,
        thickness: f64,
        shear_modulus_pa: Option<f64>,
        texcoords: Option<&[[f64; 2]]>,
    ) -> Result<Self, EdgeHyperError> {
        let Some(g_xy) = shear_modulus_pa else {
            return Self::from_rest_mesh(rest_positions, tris, material, thickness);
        };
        if !g_xy.is_finite() || g_xy <= 0.0 {
            return Err(EdgeHyperError::InvalidParameter {
                field: "shear_modulus_pa",
                value: g_xy,
            });
        }
        material.validate()?;
        if !thickness.is_finite() || thickness <= 0.0 {
            return Err(EdgeHyperError::InvalidParameter {
                field: "thickness",
                value: thickness,
            });
        }
        if rest_positions.is_empty() || tris.is_empty() {
            return Err(EdgeHyperError::EmptyMesh);
        }
        check_positions("rest_positions", rest_positions)?;
        if let Some(uvs) = texcoords
            && uvs.len() != rest_positions.len()
        {
            return Err(EdgeHyperError::LengthMismatch {
                field: "texcoords",
                expected: rest_positions.len(),
                actual: uvs.len(),
            });
        }

        let nvert = rest_positions.len();
        let e_mod = material.young_modulus;
        let nu = material.poisson_ratio;
        let denom_ps = 1.0 - nu * nu;
        let c11 = e_mod / denom_ps;
        let c12 = nu * c11;
        let c_mat = [[c11, c12, 0.0], [c12, c11, 0.0], [0.0, 0.0, g_xy]];

        let mut elements = Vec::with_capacity(tris.len());
        for (t, &verts) in tris.iter().enumerate() {
            for &v in &verts {
                if v >= nvert {
                    return Err(EdgeHyperError::InvalidElement {
                        element: t,
                        reason: "vertex index out of range",
                    });
                }
            }
            let p = [
                rest_positions[verts[0]],
                rest_positions[verts[1]],
                rest_positions[verts[2]],
            ];
            let e01 = sub3(p[1], p[0]);
            let e02 = sub3(p[2], p[0]);
            let cr = cross3(e01, e02);
            let n_len = norm3(cr);
            let area = 0.5 * n_len;
            if !area.is_finite() || area <= MIN_VOLUME {
                return Err(EdgeHyperError::InvalidElement {
                    element: t,
                    reason: "degenerate triangle with near-zero rest area",
                });
            }
            let n_hat = [cr[0] / n_len, cr[1] / n_len, cr[2] / n_len];
            // Build orthonormal in-plane warp/weft frame (e_u, e_v): align e_u with UV +u
            // gradient when non-degenerate texcoords are supplied, else edge (p1 - p0).
            let mut e_u = [0.0_f64; 3];
            if let Some(uvs) = texcoords {
                let du1 = uvs[verts[1]][0] - uvs[verts[0]][0];
                let dv1 = uvs[verts[1]][1] - uvs[verts[0]][1];
                let du2 = uvs[verts[2]][0] - uvs[verts[0]][0];
                let dv2 = uvs[verts[2]][1] - uvs[verts[0]][1];
                let det_uv = du1 * dv2 - dv1 * du2;
                if det_uv.is_finite() && det_uv.abs() > 1.0e-12 {
                    let raw = [
                        (dv2 * e01[0] - dv1 * e02[0]) / det_uv,
                        (dv2 * e01[1] - dv1 * e02[1]) / det_uv,
                        (dv2 * e01[2] - dv1 * e02[2]) / det_uv,
                    ];
                    let rn = norm3(raw);
                    if rn > MIN_VOLUME {
                        e_u = [raw[0] / rn, raw[1] / rn, raw[2] / rn];
                    }
                }
            }
            if norm3(e_u) < 0.5 {
                let l01 = norm3(e01);
                e_u = [e01[0] / l01, e01[1] / l01, e01[2] / l01];
            }
            let e_v = cross3(n_hat, e_u);

            let mut rest_lengths = [0.0; 3];
            let mut b_mat = [[0.0_f64; 3]; 3];
            for e in 0..3 {
                let d = sub3(p[TRI_EDGES[e][0]], p[TRI_EDGES[e][1]]);
                rest_lengths[e] = norm3(d);
                let ue = dot3(d, e_u);
                let ve = dot3(d, e_v);
                b_mat[e] = [2.0 * ue * ue, 2.0 * ve * ve, 2.0 * ue * ve];
            }
            let Some(b_inv) = inv3x3(b_mat) else {
                return Err(EdgeHyperError::InvalidElement {
                    element: t,
                    reason: "singular edge-to-strain transformation on degenerate triangle",
                });
            };
            // M = 2 * (area * thickness) * B^{-T} * C * B^{-1}
            let scale = 2.0 * area * thickness;
            let mut cb = [[0.0_f64; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    cb[i][j] = c_mat[i][0] * b_inv[0][j]
                        + c_mat[i][1] * b_inv[1][j]
                        + c_mat[i][2] * b_inv[2][j];
                }
            }
            let mut metric = [[0.0_f64; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    metric[i][j] = scale
                        * (b_inv[0][i] * cb[0][j]
                            + b_inv[1][i] * cb[1][j]
                            + b_inv[2][i] * cb[2][j]);
                }
            }
            elements.push(EdgeTriElement {
                verts,
                rest_lengths,
                metric,
                rest_area: area,
            });
        }

        Ok(Self {
            material,
            thickness,
            vertex_count: nvert,
            elements,
        })
    }

    /// Return all triangles whose minimum rest interior angle is strictly below
    /// [`SLIVER_ANGLE_WARN_DEG`] (`3°`), paired with `(triangle_idx, min_angle_deg)` (`Q3`).
    #[must_use]
    pub fn sliver_triangles(&self) -> Vec<(usize, f64)> {
        let mut out = Vec::new();
        for (idx, elem) in self.elements.iter().enumerate() {
            let [a, b, c] = elem.rest_lengths;
            let mut min_deg = 180.0_f64;
            for (opp, s1, s2) in [(a, b, c), (b, a, c), (c, a, b)] {
                let denom = 2.0 * s1 * s2;
                if denom > MIN_VOLUME {
                    let cos_a = ((s1 * s1 + s2 * s2 - opp * opp) / denom).clamp(-1.0, 1.0);
                    let sin_a = det::sqrt((1.0 - cos_a * cos_a).max(0.0));
                    let deg = det::atan2(sin_a, cos_a) * (180.0 / core::f64::consts::PI);
                    if deg < min_deg {
                        min_deg = deg;
                    }
                }
            }
            if min_deg < SLIVER_ANGLE_WARN_DEG {
                out.push((idx, min_deg));
            }
        }
        out
    }

    /// Compiled 2D triangle membrane elements.
    #[must_use]
    pub fn elements(&self) -> &[EdgeTriElement] {
        &self.elements
    }

    /// Constitutive material parameters.
    #[must_use]
    pub const fn material(&self) -> EdgeHyperMaterial {
        self.material
    }

    /// Shell membrane thickness `[m]`.
    #[must_use]
    pub const fn thickness(&self) -> f64 {
        self.thickness
    }

    /// Vertex count of the membrane mesh.
    #[must_use]
    pub const fn vertex_count(&self) -> usize {
        self.vertex_count
    }

    /// Evaluate 2D StVK elastic + Kharevych cancellation-free Rayleigh damping forces
    /// and total elastic membrane energy `[J]` without heap allocations.
    ///
    /// # Errors
    /// Refuses length mismatches, non-finite inputs, or negative `timestep`.
    pub fn evaluate_into(
        &self,
        positions: &[[f64; 3]],
        velocities: Option<&[[f64; 3]]>,
        timestep: f64,
        forces_out: &mut [[f64; 3]],
    ) -> Result<f64, EdgeHyperError> {
        self.evaluate_with_plastic_into(positions, velocities, None, timestep, forces_out)
    }

    /// Evaluate 2D StVK / orthotropic elastic + Kharevych Rayleigh damping forces with
    /// optional irreversible 2D stretch plastic offsets [`EdgeTriPlasticState`] (`Q3`).
    ///
    /// # Errors
    /// Refuses length mismatches, non-finite inputs, or negative `timestep`.
    pub fn evaluate_with_plastic_into(
        &self,
        positions: &[[f64; 3]],
        velocities: Option<&[[f64; 3]]>,
        plastic: Option<&EdgeTriPlasticState>,
        timestep: f64,
        forces_out: &mut [[f64; 3]],
    ) -> Result<f64, EdgeHyperError> {
        if positions.len() != self.vertex_count {
            return Err(EdgeHyperError::LengthMismatch {
                field: "positions",
                expected: self.vertex_count,
                actual: positions.len(),
            });
        }
        if forces_out.len() != self.vertex_count {
            return Err(EdgeHyperError::LengthMismatch {
                field: "forces_out",
                expected: self.vertex_count,
                actual: forces_out.len(),
            });
        }
        if let Some(pl) = plastic
            && pl.offsets.len() != self.elements.len()
        {
            return Err(EdgeHyperError::LengthMismatch {
                field: "plastic.offsets",
                expected: self.elements.len(),
                actual: pl.offsets.len(),
            });
        }
        check_positions("positions", positions)?;
        if let Some(vels) = velocities {
            if vels.len() != self.vertex_count {
                return Err(EdgeHyperError::LengthMismatch {
                    field: "velocities",
                    expected: self.vertex_count,
                    actual: vels.len(),
                });
            }
            check_positions("velocities", vels)?;
        }
        if !timestep.is_finite() || timestep < 0.0 {
            return Err(EdgeHyperError::InvalidParameter {
                field: "timestep",
                value: timestep,
            });
        }

        forces_out.fill([0.0; 3]);
        let mut energy = 0.0_f64;
        let do_damp = velocities.is_some() && self.material.damping > 0.0;

        for (elem_idx, elem) in self.elements.iter().enumerate() {
            let sp = plastic.map_or([0.0; 3], |pl| pl.offsets[elem_idx]);
            let mut edgevec = [[0.0; 3]; 3];
            let mut cur_len = [0.0; 3];
            let mut s = [0.0; 3];
            for e in 0..3 {
                let va = elem.verts[TRI_EDGES[e][0]];
                let vb = elem.verts[TRI_EDGES[e][1]];
                let ev = sub3(positions[va], positions[vb]);
                edgevec[e] = ev;
                let l2 = dot3(ev, ev);
                cur_len[e] = det::sqrt(l2);
                let l0 = elem.rest_lengths[e];
                s[e] = l2 - l0 * l0 - sp[e];
            }
            let mut tension = [0.0; 3];
            for e in 0..3 {
                let mut sum = 0.0;
                for a in 0..3 {
                    sum += elem.metric[e][a] * s[a];
                }
                tension[e] = sum;
                energy += 0.25 * s[e] * tension[e];
            }
            for e in 0..3 {
                let va = elem.verts[TRI_EDGES[e][0]];
                let vb = elem.verts[TRI_EDGES[e][1]];
                for x in 0..3 {
                    forces_out[va][x] -= tension[e] * edgevec[e][x];
                    forces_out[vb][x] += tension[e] * edgevec[e][x];
                }
            }
            if let Some(vels) = velocities {
                if do_damp {
                    let mut damp_elong = [0.0; 3];
                    for e in 0..3 {
                        let va = elem.verts[TRI_EDGES[e][0]];
                        let vb = elem.verts[TRI_EDGES[e][1]];
                        let dv = sub3(vels[va], vels[vb]);
                        if timestep > 0.0 && cur_len[e] > MIN_VOLUME {
                            let edge_vel = dot3(edgevec[e], dv) / cur_len[e];
                            let dl = edge_vel * timestep;
                            damp_elong[e] =
                                (self.material.damping / timestep) * dl * (2.0 * cur_len[e] - dl);
                        } else {
                            damp_elong[e] = self.material.damping * 2.0 * dot3(edgevec[e], dv);
                        }
                    }
                    for e in 0..3 {
                        let mut dtens = 0.0;
                        for a in 0..3 {
                            dtens += elem.metric[e][a] * damp_elong[a];
                        }
                        let va = elem.verts[TRI_EDGES[e][0]];
                        let vb = elem.verts[TRI_EDGES[e][1]];
                        for x in 0..3 {
                            forces_out[va][x] -= dtens * edgevec[e][x];
                            forces_out[vb][x] += dtens * edgevec[e][x];
                        }
                    }
                }
            }
        }

        let _ = self.thickness;
        Ok(energy)
    }

    /// Apply exact area-preserving 2D $J_2$ deviatoric membrane stretch plasticity
    /// return mapping (`Q3`, 4th of 5 MuJoCo plasticity families), emitting First-Law-exact
    /// `plastic_dissipated_j = U_before - U_after` in [`EdgePlasticReceipt`].
    ///
    /// # Errors
    /// Refuses non-positive `yield_strain`, non-finite positions, or length mismatches.
    pub fn apply_stretch_plastic_return_map(
        &self,
        positions: &[[f64; 3]],
        yield_strain: f64,
        plastic: &mut EdgeTriPlasticState,
    ) -> Result<EdgePlasticReceipt, EdgeHyperError> {
        if !yield_strain.is_finite() || yield_strain <= 0.0 {
            return Err(EdgeHyperError::InvalidParameter {
                field: "yield_strain",
                value: yield_strain,
            });
        }
        if positions.len() != self.vertex_count {
            return Err(EdgeHyperError::LengthMismatch {
                field: "positions",
                expected: self.vertex_count,
                actual: positions.len(),
            });
        }
        check_positions("positions", positions)?;
        if plastic.offsets.len() != self.elements.len() {
            return Err(EdgeHyperError::LengthMismatch {
                field: "plastic.offsets",
                expected: self.elements.len(),
                actual: plastic.offsets.len(),
            });
        }

        let mut energy_before_j = 0.0_f64;
        let mut energy_after_j = 0.0_f64;
        let mut yielded_elements = 0usize;
        let mut max_volume_sq_drift = 0.0_f64;

        let tri_energy = |k: &[[f64; 3]; 3], def_sq: [f64; 3], g: [f64; 3], sp: [f64; 3]| -> f64 {
            let s = [
                def_sq[0] - g[0] - sp[0],
                def_sq[1] - g[1] - sp[1],
                def_sq[2] - g[2] - sp[2],
            ];
            let mut e_val = 0.0;
            for i in 0..3 {
                let ti = k[i][0] * s[0] + k[i][1] * s[1] + k[i][2] * s[2];
                e_val += 0.25 * s[i] * ti;
            }
            e_val
        };

        for (elem_idx, elem) in self.elements.iter().enumerate() {
            let mut g = [0.0; 3];
            let mut def_sq = [0.0; 3];
            for e in 0..3 {
                let va = elem.verts[TRI_EDGES[e][0]];
                let vb = elem.verts[TRI_EDGES[e][1]];
                let ev = sub3(positions[va], positions[vb]);
                def_sq[e] = dot3(ev, ev);
                g[e] = elem.rest_lengths[e] * elem.rest_lengths[e];
            }
            let sp = &mut plastic.offsets[elem_idx];
            let k = &elem.metric;
            let e_before = tri_energy(k, def_sq, g, *sp);
            energy_before_j += e_before;

            let s_el = [
                def_sq[0] - g[0] - sp[0],
                def_sq[1] - g[1] - sp[1],
                def_sq[2] - g[2] - sp[2],
            ];
            let f_vec = [
                k[0][0] * s_el[0] + k[0][1] * s_el[1] + k[0][2] * s_el[2],
                k[1][0] * s_el[0] + k[1][1] * s_el[1] + k[1][2] * s_el[2],
                k[2][0] * s_el[0] + k[2][1] * s_el[1] + k[2][2] * s_el[2],
            ];
            let h_vec = [
                k[0][0] * g[0] + k[0][1] * g[1] + k[0][2] * g[2],
                k[1][0] * g[0] + k[1][1] * g[1] + k[1][2] * g[2],
                k[2][0] * g[0] + k[2][1] * g[1] + k[2][2] * g[2],
            ];
            let g_h = dot3(g, h_vec);
            if g_h.abs() <= MIN_VOLUME {
                energy_after_j += e_before;
                continue;
            }
            let alpha = dot3(g, f_vec) / g_h;
            let s_dev = [
                s_el[0] - alpha * g[0],
                s_el[1] - alpha * g[1],
                s_el[2] - alpha * g[2],
            ];
            let f_dev = [
                f_vec[0] - alpha * h_vec[0],
                f_vec[1] - alpha * h_vec[1],
                f_vec[2] - alpha * h_vec[2],
            ];

            let mut tr_pk = g[0] * g[0] * k[0][0] + g[1] * g[1] * k[1][1] + g[2] * g[2] * k[2][2];
            let d01 = g[0] + g[1] - g[2];
            let d02 = g[0] + g[2] - g[1];
            let d12 = g[1] + g[2] - g[0];
            tr_pk += 0.5 * (d01 * d01 * k[0][1] + d02 * d02 * k[0][2] + d12 * d12 * k[1][2]);

            let mu_t = 0.5 * (tr_pk - 0.5 * g_h);
            if mu_t <= MIN_VOLUME {
                energy_after_j += e_before;
                continue;
            }
            let dev_norm_sq = (dot3(s_dev, f_dev) / (4.0 * mu_t)).max(0.0);
            let eps_eq = det::sqrt(2.0 * dev_norm_sq);

            if eps_eq > yield_strain * (1.0 + 16.0 * f64::EPSILON) {
                let scale = 1.0 - yield_strain / eps_eq;
                let mut sp_dev = [
                    sp[0] + scale * s_dev[0],
                    sp[1] + scale * s_dev[1],
                    sp[2] + scale * s_dev[2],
                ];
                let beta = dot3(h_vec, sp_dev) / g_h;
                for e in 0..3 {
                    sp_dev[e] -= beta * g[e];
                }

                // Exact area-preserving quadratic: gram_det_2d(u*g + sp_dev) = gram_det_2d(g)
                //   c2 * u^2 + c1 * u + (c0 - c2) = 0.
                let (c2, _) = gram_det_2d(g);
                let (c0, grad_sp) = gram_det_2d(sp_dev);
                let c1 = dot3(grad_sp, g);
                let mut u = 1.0_f64;
                if c2 > MIN_VOLUME {
                    let disc = (c1 * c1 - 4.0 * c2 * (c0 - c2)).max(0.0);
                    u = (-c1 + det::sqrt(disc)) / (2.0 * c2);
                }
                let mut g_new = [0.0; 3];
                for e in 0..3 {
                    sp[e] = (sp_dev[e] + (u - 1.0) * g[e]).max(-0.99 * g[e]);
                    g_new[e] = g[e] + sp[e];
                }
                if c2 > MIN_VOLUME {
                    let (det_new, _) = gram_det_2d(g_new);
                    max_volume_sq_drift = max_volume_sq_drift.max((det_new - c2).abs() / c2);
                }
                yielded_elements += 1;
                energy_after_j += tri_energy(k, def_sq, g, *sp);
            } else {
                energy_after_j += e_before;
            }
        }

        Ok(EdgePlasticReceipt {
            energy_before_j,
            energy_after_j,
            plastic_dissipated_j: energy_before_j - energy_after_j,
            yielded_elements,
            max_volume_sq_drift,
        })
    }
}

fn inv3x3(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let det_m = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if !det_m.is_finite() || det_m.abs() < 1.0e-24 {
        return None;
    }
    let inv_d = 1.0 / det_m;
    Some([
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv_d,
            -(m[0][1] * m[2][2] - m[0][2] * m[2][1]) * inv_d,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv_d,
        ],
        [
            -(m[1][0] * m[2][2] - m[1][2] * m[2][0]) * inv_d,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv_d,
            -(m[0][0] * m[1][2] - m[0][2] * m[1][0]) * inv_d,
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv_d,
            -(m[0][0] * m[2][1] - m[0][1] * m[2][0]) * inv_d,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv_d,
        ],
    ])
}

fn check_positions(field: &'static str, pts: &[[f64; 3]]) -> Result<(), EdgeHyperError> {
    for (i, p) in pts.iter().enumerate() {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            return Err(EdgeHyperError::NonFinite { field, vertex: i });
        }
    }
    Ok(())
}

fn scatter_tet_edge_forces(
    forces_out: &mut [[f64; 3]],
    verts: &[usize; 4],
    tension: &[f64; 6],
    edgevec: &[[f64; 3]; 6],
) {
    for e in 0..6 {
        let va = verts[TET_EDGES[e][0]];
        let vb = verts[TET_EDGES[e][1]];
        let te = tension[e];
        for x in 0..3 {
            forces_out[va][x] -= te * edgevec[e][x];
            forces_out[vb][x] += te * edgevec[e][x];
        }
    }
}

fn tet_signed_volume(p: [[f64; 3]; 4]) -> f64 {
    let e1 = sub3(p[1], p[0]);
    let e2 = sub3(p[2], p[0]);
    let e3 = sub3(p[3], p[0]);
    dot3(cross3(e1, e2), e3) / 6.0
}

fn tet_edge_basis(
    p: [[f64; 3]; 4],
    face_l: [usize; 3],
    face_r: [usize; 3],
    signed_vol: f64,
) -> [[f64; 3]; 3] {
    let nl = cross3(
        sub3(p[face_l[1]], p[face_l[0]]),
        sub3(p[face_l[2]], p[face_l[0]]),
    );
    let nr = cross3(
        sub3(p[face_r[1]], p[face_r[0]]),
        sub3(p[face_r[2]], p[face_r[0]]),
    );
    let denom = 72.0 * signed_vol * signed_vol;
    let mut b = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            b[i][j] = (nl[i] * nr[j] + nr[i] * nl[j]) / denom;
        }
    }
    b
}

fn tri_edge_basis(
    p: [[f64; 3]; 3],
    face_l: [usize; 2],
    face_r: [usize; 2],
    area: f64,
) -> [[f64; 3]; 3] {
    let edge_l = sub3(p[face_l[0]], p[face_l[1]]);
    let edge_r = sub3(p[face_r[1]], p[face_r[0]]);
    let n_raw = cross3(edge_r, edge_l);
    let n_len = norm3(n_raw);
    let n = [n_raw[0] / n_len, n_raw[1] / n_len, n_raw[2] / n_len];
    let bl = cross3(n, edge_l);
    let br = cross3(edge_r, n);
    let denom = 8.0 * area * area;
    let mut b = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            b[i][j] = (bl[i] * br[j] + br[i] * bl[j]) / denom;
        }
    }
    b
}

fn build_metric_6x6(basis: &[[[f64; 3]; 3]; 6], mu_k: f64, la_k: f64) -> [[f64; 6]; 6] {
    let mut tr_e = [0.0; 6];
    for e in 0..6 {
        tr_e[e] = basis[e][0][0] + basis[e][1][1] + basis[e][2][2];
    }
    let mut k = [[0.0; 6]; 6];
    for e1 in 0..6 {
        for e2 in 0..6 {
            let mut tr_ee = 0.0;
            for i in 0..3 {
                for j in 0..3 {
                    tr_ee += basis[e1][i][j] * basis[e2][j][i];
                }
            }
            k[e1][e2] = mu_k * tr_ee + la_k * tr_e[e1] * tr_e[e2];
        }
    }
    k
}

fn build_metric_3x3(basis: &[[[f64; 3]; 3]; 3], mu_k: f64, la_k: f64) -> [[f64; 3]; 3] {
    let mut tr_e = [0.0; 3];
    for e in 0..3 {
        tr_e[e] = basis[e][0][0] + basis[e][1][1] + basis[e][2][2];
    }
    let mut k = [[0.0; 3]; 3];
    for e1 in 0..3 {
        for e2 in 0..3 {
            let mut tr_ee = 0.0;
            for i in 0..3 {
                for j in 0..3 {
                    tr_ee += basis[e1][i][j] * basis[e2][j][i];
                }
            }
            k[e1][e2] = mu_k * tr_ee + la_k * tr_e[e1] * tr_e[e2];
        }
    }
    k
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

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    det::sqrt(dot3(a, a))
}

#[inline]
fn dot6(a: [f64; 6], b: [f64; 6]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + a[4] * b[4] + a[5] * b[5]
}

#[inline]
fn mul6(m: &[[f64; 6]; 6], x: [f64; 6]) -> [f64; 6] {
    let mut y = [0.0; 6];
    for e in 0..6 {
        y[e] = dot6(m[e], x);
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;

    fn apply_f(f: &[[f64; 3]; 3], x: [f64; 3]) -> [f64; 3] {
        [
            f[0][0] * x[0] + f[0][1] * x[1] + f[0][2] * x[2],
            f[1][0] * x[0] + f[1][1] * x[1] + f[1][2] * x[2],
            f[2][0] * x[0] + f[2][1] * x[1] + f[2][2] * x[2],
        ]
    }

    fn det3(f: &[[f64; 3]; 3]) -> f64 {
        f[0][0] * (f[1][1] * f[2][2] - f[1][2] * f[2][1])
            - f[0][1] * (f[1][0] * f[2][2] - f[1][2] * f[2][0])
            + f[0][2] * (f[1][0] * f[2][1] - f[1][1] * f[2][0])
    }

    fn frob_sq(f: &[[f64; 3]; 3]) -> f64 {
        let mut s = 0.0;
        for row in f {
            for &v in row {
                s += v * v;
            }
        }
        s
    }

    #[test]
    fn edge_snh_matches_smith_2018_identically_through_collapse_and_inversion() {
        // Non-orthogonal general tetrahedron.
        let rest = [
            [0.1, -0.2, 0.05],
            [1.1, 0.1, -0.05],
            [0.3, 1.0, 0.2],
            [0.2, 0.3, 1.15],
        ];
        let tets = [[0, 1, 2, 3]];
        let mat = EdgeHyperMaterial {
            young_modulus: 5.0e5,
            poisson_ratio: 0.35,
            damping: 0.0,
        };
        let mesh = EdgeTetMesh::from_rest_mesh(
            &rest,
            &tets,
            mat,
            EdgeTetConstitutive::StableNeoHookean,
        )
        .expect("snh tet");
        let (mu, lambda) = mat.lame_3d();
        let v0 = mesh.elements()[0].signed_rest_volume.abs();

        // Test 3 extreme deformation gradients:
        //   1. Large finite stretch + shear (J > 0)
        //   2. Complete planar collapse (J == 0!)
        //   3. Complete inversion (J < 0!)
        let deformations = [
            [[1.35, 0.25, -0.15], [0.1, 0.85, 0.3], [-0.2, 0.15, 1.2]],
            [[1.2, 0.3, 0.0], [0.1, 0.9, 0.0], [0.0, 0.0, 0.0]],
            [[1.1, 0.2, 0.05], [-0.15, 0.95, 0.1], [0.1, -0.05, -0.8]],
        ];

        for (case_idx, f_mat) in deformations.iter().enumerate() {
            let def: Vec<[f64; 3]> = rest.iter().map(|&x| apply_f(f_mat, x)).collect();
            let mut forces = [[0.0; 3]; 4];
            let rec = mesh
                .evaluate_into(&def, None, 0.0, &mut forces)
                .expect("eval snh");

            let j = det3(f_mat);
            let ic = frob_sq(f_mat);
            let smith_energy =
                v0 * (0.5 * mu * (ic - 3.0) - mu * (j - 1.0) + 0.5 * (lambda + mu) * (j - 1.0) * (j - 1.0));
            let scale = smith_energy.abs().max(1.0);
            assert!(
                (rec.elastic_energy_j - smith_energy).abs() <= 1.0e-12 * scale,
                "case {case_idx}: edge SNH {} != Smith 2018 {smith_energy}",
                rec.elastic_energy_j
            );
            assert!((rec.min_volume_ratio - j).abs() < 1.0e-13);
            assert_eq!(rec.inverted_elements, usize::from(j <= 0.0));

            // Exact linear & angular momentum balance even at J = 0 and J < 0!
            let mut net_f = [0.0; 3];
            let mut net_t = [0.0; 3];
            for i in 0..4 {
                let ti = cross3(def[i], forces[i]);
                for k in 0..3 {
                    net_f[k] += forces[i][k];
                    net_t[k] += ti[k];
                }
            }
            assert!(norm3(net_f) < 1.0e-9, "case {case_idx} net_f = {net_f:?}");
            assert!(norm3(net_t) < 1.0e-9, "case {case_idx} net_t = {net_t:?}");

            // Exact force == -∂U/∂x vs central FD through collapse & inversion!
            let eps = 1.0e-7;
            let mut probe = def.clone();
            let mut dummy = [[0.0; 3]; 4];
            for i in 0..4 {
                for axis in 0..3 {
                    let orig = probe[i][axis];
                    probe[i][axis] = orig + eps;
                    let up = mesh.evaluate_into(&probe, None, 0.0, &mut dummy).unwrap().elastic_energy_j;
                    probe[i][axis] = orig - eps;
                    let um = mesh.evaluate_into(&probe, None, 0.0, &mut dummy).unwrap().elastic_energy_j;
                    probe[i][axis] = orig;
                    let f_fd = -(up - um) / (2.0 * eps);
                    let fscale = forces[i][axis].abs().max(f_fd.abs()).max(1.0);
                    assert!(
                        (forces[i][axis] - f_fd).abs() <= 1.0e-7 * fscale,
                        "case {case_idx} v{i}[{axis}]: analytic={} vs fd={f_fd}",
                        forces[i][axis]
                    );
                }
            }

            // Under full inversion (case 2), verify force on vertex 3 pushes it back toward +z!
            if case_idx == 2 {
                assert!(forces[3][2] > 0.0, "inverted tet must push vertex 3 back toward J > 0");
            }
        }
    }

    #[test]
    fn stvk_2d_and_3d_kharevych_rayleigh_damping_vanishes_under_rigid_spin_and_dissipates_stretch() {
        let rest_tri = [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.05, 0.18, 0.0]];
        let mat = EdgeHyperMaterial {
            young_modulus: 1.0e6,
            poisson_ratio: 0.25,
            damping: 0.02,
        };
        let tri_mesh = EdgeTriMesh::from_rest_mesh(&rest_tri, &[[0, 1, 2]], mat, 0.005).unwrap();
        let mut forces = [[0.0; 3]; 3];

        // Rigid-body spin at rest: both elastic AND Kharevych damping forces must vanish identically!
        let omega = [0.7, -1.4, 2.3];
        let v0 = [-0.5, 0.8, 0.2];
        let rigid_v: Vec<[f64; 3]> = rest_tri
            .iter()
            .map(|&p| {
                let wxp = cross3(omega, p);
                [wxp[0] + v0[0], wxp[1] + v0[1], wxp[2] + v0[2]]
            })
            .collect();
        let e_rest = tri_mesh
            .evaluate_into(&rest_tri, Some(&rigid_v), 0.005, &mut forces)
            .unwrap();
        assert!(e_rest.abs() < 1.0e-26);
        for f in &forces {
            assert!(norm3(*f) < 1.0e-12, "rigid spin must yield zero damping force: {f:?}");
        }

        // Pure expansion velocity at rest: damping force strictly opposes velocity (f · v < 0)!
        let expand_v: Vec<[f64; 3]> = rest_tri.iter().map(|&p| [p[0], p[1], p[2]]).collect();
        let _ = tri_mesh
            .evaluate_into(&rest_tri, Some(&expand_v), 0.005, &mut forces)
            .unwrap();
        let power: f64 = forces.iter().zip(expand_v.iter()).map(|(f, v)| dot3(*f, *v)).sum();
        assert!(power < -1.0e-4, "Kharevych damping must strictly dissipate stretch power: {power}");

        // 3D SNH isotropic expansion velocity at rest must ALSO be strictly dissipative (f · v < 0),
        // never anti-damping!
        let rest_tet = [
            [0.0, 0.0, 0.0],
            [0.2, 0.0, 0.0],
            [0.0, 0.2, 0.0],
            [0.0, 0.0, 0.2],
        ];
        let snh_mesh = EdgeTetMesh::from_rest_mesh(
            &rest_tet,
            &[[0, 1, 2, 3]],
            mat,
            EdgeTetConstitutive::StableNeoHookean,
        )
        .unwrap();
        let mut f_tet = [[0.0; 3]; 4];
        let expand_tet: Vec<[f64; 3]> = rest_tet.iter().map(|&p| [p[0], p[1], p[2]]).collect();
        let _ = snh_mesh
            .evaluate_into(&rest_tet, Some(&expand_tet), 0.005, &mut f_tet)
            .unwrap();
        let snh_power: f64 = f_tet
            .iter()
            .zip(expand_tet.iter())
            .map(|(f, v)| dot3(*f, *v))
            .sum();
        assert!(
            snh_power < -1.0e-5,
            "SNH damping must strictly dissipate isotropic expansion power: {snh_power}"
        );
    }

    #[test]
    fn volume_preserving_gram_cubic_plasticity_conserves_volume_and_closes_first_law() {
        let rest = [
            [0.0, 0.0, 0.0],
            [0.2, 0.0, 0.0],
            [0.05, 0.2, 0.0],
            [0.04, 0.03, 0.2],
        ];
        let mat = EdgeHyperMaterial {
            young_modulus: 2.0e5,
            poisson_ratio: 0.35,
            damping: 0.0,
        };
        let mesh = EdgeTetMesh::from_rest_mesh(
            &rest,
            &[[0, 1, 2, 3]],
            mat,
            EdgeTetConstitutive::StableNeoHookean,
        )
        .unwrap();
        let mut plastic = EdgeTetPlasticState::zero_for(&mesh);

        // 1. Pure hydrostatic compression F = 0.85 * I has zero deviatoric strain -> ZERO yield!
        let hydro: Vec<[f64; 3]> = rest
            .iter()
            .map(|&p| [0.85 * p[0], 0.85 * p[1], 0.85 * p[2]])
            .collect();
        let rec_h = mesh
            .apply_stretch_plastic_return_map(&hydro, 0.05, &mut plastic)
            .expect("hydrostatic");
        assert_eq!(rec_h.yielded_elements, 0);
        assert_eq!(rec_h.plastic_dissipated_j, 0.0);

        // 2. Large isochoric shear F = [[1, 0.45, 0], [0, 1, 0], [0, 0, 1]] (det = 1):
        //    yields permanently while preserving rest Gram determinant det(G) to < 1e-12!
        let sheared: Vec<[f64; 3]> = rest
            .iter()
            .map(|&p| [p[0] + 0.45 * p[1], p[1], p[2]])
            .collect();
        let rec_s = mesh
            .apply_stretch_plastic_return_map(&sheared, 0.05, &mut plastic)
            .expect("sheared plastic");
        assert_eq!(rec_s.yielded_elements, 1);
        assert!(
            rec_s.max_volume_sq_drift < 1.0e-12,
            "isochoric Gram cubic drift = {:e}",
            rec_s.max_volume_sq_drift
        );
        assert!(rec_s.plastic_dissipated_j > 0.0);
        assert!(
            ((rec_s.energy_before_j - rec_s.energy_after_j) - rec_s.plastic_dissipated_j).abs()
                < 1.0e-15
        );

        // 3. Re-applying at the same sheared pose is strictly idempotent (zero further yield).
        let rec_s2 = mesh
            .apply_stretch_plastic_return_map(&sheared, 0.05, &mut plastic)
            .expect("idempotent plastic");
        assert_eq!(rec_s2.yielded_elements, 0);
        assert_eq!(rec_s2.plastic_dissipated_j, 0.0);
    }

    #[test]
    fn q3_2d_stretch_plasticity_area_preserving_permanent_set_and_first_law() {
        let rest = [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]];
        let tris = [[0, 1, 2]];
        let mat = EdgeHyperMaterial {
            young_modulus: 1.0e5,
            poisson_ratio: 0.3,
            damping: 0.0,
        };
        let mesh = EdgeTriMesh::from_rest_mesh(&rest, &tris, mat, 0.002).expect("tri mesh");
        let mut plastic = EdgeTriPlasticState::zero_for(&mesh);

        // 1. Pure isotropic dilation (1.2x) has zero deviatoric strain -> zero plastic yield!
        let dilated: Vec<[f64; 3]> = rest.iter().map(|&p| [1.2 * p[0], 1.2 * p[1], 0.0]).collect();
        let r_iso = mesh
            .apply_stretch_plastic_return_map(&dilated, 0.05, &mut plastic)
            .unwrap();
        assert_eq!(r_iso.yielded_elements, 0);
        assert_eq!(r_iso.plastic_dissipated_j, 0.0);

        // 2. Pure area-preserving 2D shear (x' = x + 0.4*y): yields permanently with
        //    < 1e-12 area-squared drift and exact First-Law energy dissipation!
        let sheared: Vec<[f64; 3]> = rest
            .iter()
            .map(|&p| [p[0] + 0.4 * p[1], p[1], 0.0])
            .collect();
        let r_sh = mesh
            .apply_stretch_plastic_return_map(&sheared, 0.05, &mut plastic)
            .unwrap();
        assert_eq!(r_sh.yielded_elements, 1);
        assert!(r_sh.max_volume_sq_drift < 1.0e-12);
        assert!(r_sh.plastic_dissipated_j > 0.0);
        assert!(
            ((r_sh.energy_before_j - r_sh.energy_after_j) - r_sh.plastic_dissipated_j).abs()
                < 1.0e-15
        );
        // Idempotent re-application at the same state -> zero further yield.
        let r_idem = mesh
            .apply_stretch_plastic_return_map(&sheared, 0.05, &mut plastic)
            .unwrap();
        assert_eq!(r_idem.yielded_elements, 0);
    }

    #[test]
    fn q3_2d_orthotropic_cloth_45deg_bias_extension_and_sliver_diagnostic() {
        // Square woven cloth patch (2 triangles) with warp along +X and weft along +Y:
        let rest = [
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.1, 0.1, 0.0],
            [0.0, 0.1, 0.0],
        ];
        let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let tris = [[0, 1, 2], [0, 2, 3]];
        let mat = EdgeHyperMaterial {
            young_modulus: 1.0e5,
            poisson_ratio: 0.25,
            damping: 0.0,
        };
        let g_iso = mat.young_modulus / (2.0 * (1.0 + mat.poisson_ratio));
        let iso_mesh = EdgeTriMesh::from_rest_mesh(&rest, &tris, mat, 0.001).unwrap();
        let ortho_iso =
            EdgeTriMesh::from_rest_mesh_with_shear(&rest, &tris, mat, 0.001, Some(g_iso), Some(&uvs))
                .unwrap();
        // Verify orthotropic constructor with G_xy == G_iso matches isotropic metric to 1e-11!
        for (a, b) in iso_mesh.elements().iter().zip(ortho_iso.elements().iter()) {
            for r in 0..3 {
                for c in 0..3 {
                    assert!(
                        (a.metric[r][c] - b.metric[r][c]).abs() < 1.0e-11 * a.metric[r][c].abs().max(1.0),
                        "iso vs ortho(G_iso) mismatch at ({r},{c})"
                    );
                }
            }
        }
        // Woven cloth with low bias shear G_xy = 0.05 * G_iso:
        // - Under warp uniaxial stretch (x -> 1.02*x): energy matches isotropic!
        // - Under pure in-plane shear (x -> x + 0.02*y): energy is ~0.05x isotropic!
        let woven = EdgeTriMesh::from_rest_mesh_with_shear(
            &rest,
            &tris,
            mat,
            0.001,
            Some(0.05 * g_iso),
            Some(&uvs),
        )
        .unwrap();
        let mut f_tmp = [[0.0; 3]; 4];
        let warp_def: Vec<[f64; 3]> = rest.iter().map(|&p| [1.02 * p[0], p[1], 0.0]).collect();
        let e_iso_warp = iso_mesh.evaluate_into(&warp_def, None, 0.0, &mut f_tmp).unwrap();
        let e_wov_warp = woven.evaluate_into(&warp_def, None, 0.0, &mut f_tmp).unwrap();
        assert!((e_iso_warp - e_wov_warp).abs() / e_iso_warp < 1.0e-10);

        let bias_def: Vec<[f64; 3]> = rest
            .iter()
            .map(|&p| [p[0] + 0.02 * p[1], p[1], 0.0])
            .collect();
        let e_iso_bias = iso_mesh.evaluate_into(&bias_def, None, 0.0, &mut f_tmp).unwrap();
        let e_wov_bias = woven.evaluate_into(&bias_def, None, 0.0, &mut f_tmp).unwrap();
        assert!(
            (e_wov_bias / e_iso_bias - 0.05).abs() < 0.02,
            "woven bias shear energy ratio must track G_xy/G_iso=0.05, got {}",
            e_wov_bias / e_iso_bias
        );

        // < 3 degree sliver diagnostic check:
        assert!(woven.sliver_triangles().is_empty());
        let sliver_pts = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.01, 0.0]]; // ~1.15 deg!
        let sliver_mesh =
            EdgeTriMesh::from_rest_mesh(&sliver_pts, &[[0, 1, 2]], mat, 0.001).unwrap();
        let warns = sliver_mesh.sliver_triangles();
        assert_eq!(warns.len(), 1);
        assert!(warns[0].1 < SLIVER_ANGLE_WARN_DEG);
    }
}
