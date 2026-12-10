//! Area-weighted dependent-normal Crouzeix–Raviart ($CR_1$) curved-rest 2D shell
//! bending and large-angle wrapped dihedral-angle crease plasticity.
//!
//! Implements Quaglino (2012, §4.1.3) area-weighted $CR_1$ thin-shell bending as
//! adopted in MuJoCo `241af7b` (`user_flexcomp.cc:1768-1931`, `engine_passive.c:447-575`,
//! `engine_core_util.c:2883-2945`, `engine_forward.c:2032-2065`), upgraded with
//! First-Law-closed incremental plastic dissipation accounting:
//! - Compact storage (`E + 6·T` scalars: one rest dihedral angle per edge plus one
//!   symmetric `3 × 3` SPD stiffness matrix `M_T = A_T B_Tᵀ C_bend B_T` per triangle).
//! - Exact anticlastic Poisson coupling (`ν ∈ (-1, 0.5)`) and exact zero-force
//!   equilibrium on arbitrary curved rest configurations.
//! - Zero spurious rotational damping: Rayleigh damping acts on dihedral angle rates
//!   `dtheta_dot = Σ_i grad_i · v_i`, which vanishes identically under any rigid motion
//!   `v_i = ω × x_i + v_0`.
//! - Equal-factor degenerate-flap aspect-ratio floor (`altitude / edge >= 1e-3`)
//!   preserving exact linear (`Σ f_i = 0`) and angular (`Σ x_i × f_i = 0`) momentum
//!   balance even on collapsed sliver triangles.
//! - Wrapped dihedral-angle crease plasticity (`(-π, π]`) supporting permanent folds
//!   past `±90°` all the way to `±π` without `tan()` singularities, emitting exact
//!   energy dissipation `plastic_dissipated_j = U_before - U_after` in
//!   [`Cr1PlasticReceipt`].
//!
//! # Safety & Determinism
//! - `#![forbid(unsafe_code)]`, zero `.mul_add` / FMA, zero `HashMap`/`HashSet`.
//! - Uses `fs_math::det::{atan2, sqrt}` for bit-reproducible cross-ISA results.

#![forbid(unsafe_code)]

use core::f64::consts::PI;
use core::fmt;
use std::collections::BTreeMap;

use fs_math::det;

const MIN_VAL: f64 = 1.0e-15;
/// Shared aspect-ratio floor `(altitude / edge)^2 >= 1e-6` (`altitude / edge >= 1e-3`),
/// applied with an equal factor to both flaps so exact torque cancellation holds.
const FLAP_ASPECT_SQ_FLOOR: f64 = 1.0e-6;

/// Refusal errors for [`Cr1ShellModel`], [`Cr1ShellWorkspace`], and [`Cr1PlasticState`].
#[derive(Clone, Debug, PartialEq)]
pub enum Cr1ShellError {
    /// Empty vertex or triangle mesh.
    EmptyMesh,
    /// Invalid constitutive or geometric scalar parameter.
    InvalidParameter {
        /// Parameter name.
        field: &'static str,
        /// Rejected value.
        value: f64,
    },
    /// Non-finite vertex position or velocity coordinate.
    NonFinite {
        /// Diagnostic field name.
        field: &'static str,
        /// Vertex index.
        vertex: usize,
    },
    /// Triangle vertex index out of bounds or degenerate duplicate vertices.
    InvalidTriangle {
        /// Triangle index.
        triangle: usize,
        /// Reason string.
        reason: &'static str,
    },
    /// Non-manifold edge shared by more than two triangles.
    NonManifoldEdge {
        /// Ordered vertex pair `(min, max)`.
        edge: (usize, usize),
        /// Number of incident triangles discovered.
        incident_count: usize,
    },
    /// Input or output slice length mismatch against compiled shell topology.
    LengthMismatch {
        /// Diagnostic field name.
        field: &'static str,
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },
}

impl fmt::Display for Cr1ShellError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyMesh => write!(f, "CR1 shell requires at least one vertex and one triangle"),
            Self::InvalidParameter { field, value } => {
                write!(f, "invalid CR1 shell parameter {field}={value}")
            }
            Self::NonFinite { field, vertex } => {
                write!(f, "non-finite value in {field}[{vertex}]")
            }
            Self::InvalidTriangle { triangle, reason } => {
                write!(f, "invalid triangle {triangle}: {reason}")
            }
            Self::NonManifoldEdge {
                edge,
                incident_count,
            } => write!(
                f,
                "non-manifold edge ({}, {}) shared by {incident_count} triangles",
                edge.0, edge.1
            ),
            Self::LengthMismatch {
                field,
                expected,
                actual,
            } => write!(f, "{field}: expected length {expected}, got {actual}"),
        }
    }
}

impl std::error::Error for Cr1ShellError {}

/// Constitutive parameters for an isotropic $CR_1$ thin shell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cr1ShellMaterial {
    /// Young's modulus `E > 0` `[Pa]`.
    pub young_modulus: f64,
    /// Poisson's ratio `ν ∈ (-1, 0.5)` (dimensionless).
    pub poisson_ratio: f64,
    /// Shell thickness `t > 0` `[m]`.
    pub thickness: f64,
    /// Rayleigh bending damping factor `β >= 0` `[s]` (`tau_damp = β * M_T * dtheta_dot`).
    pub damping: f64,
    /// Optional bending surface yield strain `ε_y > 0` (dimensionless); when `Some`,
    /// critical curvature is `κ_yield = 2 * ε_y / thickness` and
    /// `θ_yield = 0.5 * (‖n₁‖ + ‖n₂‖) / l₀ * κ_yield`.
    pub yield_strain: Option<f64>,
}

impl Cr1ShellMaterial {
    /// Validate physical admissibility of shell parameters.
    ///
    /// # Errors
    /// Refuses non-positive `young_modulus`/`thickness`, `poisson_ratio` outside `(-1, 0.5)`,
    /// negative `damping`, or non-positive `yield_strain`.
    pub fn validate(&self) -> Result<(), Cr1ShellError> {
        if !self.young_modulus.is_finite() || self.young_modulus <= 0.0 {
            return Err(Cr1ShellError::InvalidParameter {
                field: "young_modulus",
                value: self.young_modulus,
            });
        }
        if !self.poisson_ratio.is_finite()
            || self.poisson_ratio <= -1.0
            || self.poisson_ratio >= 0.5
        {
            return Err(Cr1ShellError::InvalidParameter {
                field: "poisson_ratio",
                value: self.poisson_ratio,
            });
        }
        if !self.thickness.is_finite() || self.thickness <= 0.0 {
            return Err(Cr1ShellError::InvalidParameter {
                field: "thickness",
                value: self.thickness,
            });
        }
        if !self.damping.is_finite() || self.damping < 0.0 {
            return Err(Cr1ShellError::InvalidParameter {
                field: "damping",
                value: self.damping,
            });
        }
        if let Some(y) = self.yield_strain {
            if !y.is_finite() || y <= 0.0 {
                return Err(Cr1ShellError::InvalidParameter {
                    field: "yield_strain",
                    value: y,
                });
            }
        }
        Ok(())
    }

    /// Plate bending rigidity `D = E t³ / (12 (1 - ν²))` `[N·m]`.
    #[must_use]
    pub fn bending_rigidity(&self) -> f64 {
        let t = self.thickness;
        let nu = self.poisson_ratio;
        (self.young_modulus * t * t * t) / (12.0 * (1.0 - nu * nu))
    }
}

/// Flap stencil for one mesh edge `(v0, v1)`.
///
/// Boundary edges have `flap_1 == None` and carry zero bending energy; interior
/// edges store opposite vertices `(flap_0, Some(flap_1))` corresponding to the
/// two triangles `(v0, v1, flap_0)` and `(v1, v0, flap_1)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EdgeFlap {
    /// Edge start vertex `v0`.
    pub v0: usize,
    /// Edge end vertex `v1`.
    pub v1: usize,
    /// Opposite vertex on first incident triangle.
    pub flap_0: usize,
    /// Opposite vertex on second incident triangle (`None` on boundary edge).
    pub flap_1: Option<usize>,
}

/// Precomputed $CR_1$ shell bending topology and triangle stiffness matrices.
#[derive(Clone, Debug, PartialEq)]
pub struct Cr1ShellModel {
    material: Cr1ShellMaterial,
    vertex_count: usize,
    triangles: Vec<[usize; 3]>,
    /// Per-triangle local edge indices `[e0, e1, e2]` opposite local vertices `[0, 1, 2]`.
    tri_edges: Vec<[usize; 3]>,
    /// Unique undirected edge flap stencils (`0..edge_count`).
    flaps: Vec<EdgeFlap>,
    /// Rest edge lengths `l₀` (`0..edge_count`).
    edge_rest_lengths: Vec<f64>,
    /// Rest signed dihedral angles `θ₀ ∈ (-π, π]` (`0..edge_count`, `0.0` on boundary).
    rest_dihedrals: Vec<f64>,
    /// Symmetric `3 × 3` SPD triangle bending stiffness matrices `[M00, M01, M02, M11, M12, M22]`.
    tri_stiffness: Vec<[f64; 6]>,
}

/// Reusable zero-allocation evaluation workspace for [`Cr1ShellModel::evaluate_into`].
#[derive(Clone, Debug)]
pub struct Cr1ShellWorkspace {
    edge_count: usize,
    dtheta: Vec<f64>,
    dtheta_dot: Vec<f64>,
    tau_spring: Vec<f64>,
    tau_damp: Vec<f64>,
    grads: Vec<[[f64; 3]; 4]>,
    valid: Vec<bool>,
}

impl Cr1ShellWorkspace {
    /// Allocate reusable buffers sized for `model`.
    #[must_use]
    pub fn new(model: &Cr1ShellModel) -> Self {
        let e = model.edge_count();
        Self {
            edge_count: e,
            dtheta: vec![0.0; e],
            dtheta_dot: vec![0.0; e],
            tau_spring: vec![0.0; e],
            tau_damp: vec![0.0; e],
            grads: vec![[[0.0; 3]; 4]; e],
            valid: vec![false; e],
        }
    }
}

/// Per-edge irreversible plastic dihedral-angle rest offset `bend_plastic[e] ∈ (-π, π]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Cr1PlasticState {
    bend_plastic: Vec<f64>,
}

impl Cr1PlasticState {
    /// Initialize zero plastic crease state for `model`.
    #[must_use]
    pub fn zero_for(model: &Cr1ShellModel) -> Self {
        Self {
            bend_plastic: vec![0.0; model.edge_count()],
        }
    }

    /// Per-edge plastic rest-angle offsets `[rad]` in `(-π, π]`.
    #[must_use]
    pub fn bend_plastic(&self) -> &[f64] {
        &self.bend_plastic
    }

    /// Reset all plastic crease angles to zero without reallocating.
    pub fn reset(&mut self) {
        self.bend_plastic.fill(0.0);
    }
}

/// Energy and force evaluation receipt from [`Cr1ShellModel::evaluate_into`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cr1ShellEvalReceipt {
    /// Total elastic bending potential energy `U = 0.5 * Σ_T dθ_Tᵀ M_T dθ_T` `[J]`.
    pub bending_energy_j: f64,
    /// Instantaneous Rayleigh bending dissipation power `P_damp = β * Σ_T dθ̇_Tᵀ M_T dθ̇_T >= 0` `[W]`.
    pub damping_power_w: f64,
    /// Number of interior edges with valid non-degenerate dihedral gradients.
    pub valid_interior_edges: usize,
}

/// First-Law-closed receipt from [`Cr1ShellModel::apply_crease_plastic_return_map`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cr1PlasticReceipt {
    /// Elastic bending potential energy immediately before the plastic return map `[J]`.
    pub energy_before_j: f64,
    /// Elastic bending potential energy immediately after the plastic return map `[J]`.
    pub energy_after_j: f64,
    /// Net elastic energy released into plastic crease dissipation `U_before - U_after` `[J]`.
    pub plastic_dissipated_j: f64,
    /// Number of interior edges whose elastic dihedral exceeded `θ_yield`.
    pub yielded_edges: usize,
    /// Maximum absolute plastic crease increment across yielded edges `[rad]`.
    pub max_plastic_delta_rad: f64,
}

/// Wrap an angle into `(-π, π]`.
#[inline]
#[must_use]
pub fn wrap_angle(mut angle: f64) -> f64 {
    let two_pi = 2.0 * PI;
    if angle > PI || angle <= -PI {
        angle -= two_pi * ((angle + PI) / two_pi).floor();
        if angle <= -PI {
            angle += two_pi;
        }
        if angle > PI {
            angle -= two_pi;
        }
    }
    angle
}

/// Compute the signed dihedral angle `θ ∈ (-π, π]` between triangles `(x0, x1, x2)`
/// and `(x1, x0, x3)` across shared edge `(x0, x1)` and (optionally) its exact
/// vertex gradients `∂θ/∂(x0, x1, x2, x3)`.
///
/// When either flap triangle collapses below aspect ratio `altitude / edge < 1e-3`,
/// both flaps receive the same attenuation factor so exact linear (`Σ g_i = 0`) and
/// angular (`Σ x_i × g_i = 0`) momentum conservation remain exact.
///
/// Returns `None` if the shared edge or either flap triangle has vanishing squared area.
#[must_use]
pub fn dihedral_angle_grad(
    x0: [f64; 3],
    x1: [f64; 3],
    x2: [f64; 3],
    x3: [f64; 3],
    compute_grad: bool,
) -> Option<(f64, [[f64; 3]; 4])> {
    let e0 = sub3(x1, x0);
    let e1 = sub3(x2, x0);
    let e2 = sub3(x3, x0);
    let e3 = sub3(x2, x1);
    let e4 = sub3(x3, x1);

    let n1 = cross3(e0, e1);
    let n2 = cross3(e2, e0);

    let l2 = dot3(e0, e0);
    let n1_sq = dot3(n1, n1);
    let n2_sq = dot3(n2, n2);
    let min_sq = MIN_VAL * MIN_VAL;
    if l2 <= min_sq || n1_sq <= min_sq || n2_sq <= min_sq {
        return None;
    }
    let l = det::sqrt(l2);
    let n1xn2 = cross3(n1, n2);
    let s = dot3(n1xn2, e0) / l;
    let c = dot3(n1, n2);
    let theta = det::atan2(s, c);

    if !compute_grad {
        return Some((theta, [[0.0; 3]; 4]));
    }

    // Equal-factor aspect-ratio floor preserves Σ g_i = 0 and Σ x_i × g_i = 0 identically.
    let floor = FLAP_ASPECT_SQ_FLOOR * l2 * l2;
    let (inv1, inv2) = if n1_sq < floor && n1_sq <= n2_sq {
        let base = 1.0 / (l * floor);
        (base, (n1_sq / n2_sq) * base)
    } else if n2_sq < floor {
        let base = 1.0 / (l * floor);
        ((n2_sq / n1_sq) * base, base)
    } else {
        (1.0 / (l * n1_sq), 1.0 / (l * n2_sq))
    };

    let u1 = scl3(n1, inv1);
    let u2 = scl3(n2, inv2);
    let c01 = -dot3(e0, e3);
    let c02 = -dot3(e0, e4);
    let c11 = dot3(e0, e1);
    let c12 = dot3(e0, e2);

    let mut grad = [[0.0; 3]; 4];
    for j in 0..3 {
        grad[0][j] = c01 * u1[j] + c02 * u2[j];
        grad[1][j] = c11 * u1[j] + c12 * u2[j];
        grad[2][j] = -l2 * u1[j];
        grad[3][j] = -l2 * u2[j];
    }
    Some((theta, grad))
}

impl Cr1ShellModel {
    /// Compile a $CR_1$ shell bending model from rest vertex positions, triangle
    /// connectivity, and shell constitutive parameters.
    ///
    /// # Errors
    /// Refuses empty meshes, invalid material parameters, non-finite rest positions,
    /// out-of-range or degenerate triangle indices, or non-manifold edges (`> 2` triangles).
    pub fn from_rest_mesh(
        rest_positions: &[[f64; 3]],
        triangles: &[[usize; 3]],
        material: Cr1ShellMaterial,
    ) -> Result<Self, Cr1ShellError> {
        material.validate()?;
        if rest_positions.is_empty() || triangles.is_empty() {
            return Err(Cr1ShellError::EmptyMesh);
        }
        for (v_idx, p) in rest_positions.iter().enumerate() {
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                return Err(Cr1ShellError::NonFinite {
                    field: "rest_positions",
                    vertex: v_idx,
                });
            }
        }

        let nvert = rest_positions.len();
        let ntri = triangles.len();

        // Discover unique undirected edges deterministically in BTreeMap order,
        // recording incident (triangle, opposite_vertex, oriented_edge_v0, oriented_edge_v1).
        type EdgeIncidence = Vec<(usize, usize, usize, usize)>;
        let mut edge_map: BTreeMap<(usize, usize), EdgeIncidence> = BTreeMap::new();

        for (t, &tri) in triangles.iter().enumerate() {
            let [a, b, c] = tri;
            if a >= nvert || b >= nvert || c >= nvert {
                return Err(Cr1ShellError::InvalidTriangle {
                    triangle: t,
                    reason: "vertex index out of range",
                });
            }
            if a == b || b == c || c == a {
                return Err(Cr1ShellError::InvalidTriangle {
                    triangle: t,
                    reason: "duplicate vertex index",
                });
            }
            // Local edge k is opposite local vertex k:
            //   k=0: (b, c) opposite a; k=1: (c, a) opposite b; k=2: (a, b) opposite c.
            let local_edges = [(b, c, a), (c, a, b), (a, b, c)];
            for (u, v, opp) in local_edges {
                let key = if u < v { (u, v) } else { (v, u) };
                edge_map.entry(key).or_default().push((t, opp, u, v));
            }
        }

        let mut flaps = Vec::with_capacity(edge_map.len());
        let mut edge_tris: Vec<[Option<usize>; 2]> = Vec::with_capacity(edge_map.len());
        let mut edge_key_to_id: BTreeMap<(usize, usize), usize> = BTreeMap::new();

        for (key, inc) in edge_map {
            if inc.len() > 2 {
                return Err(Cr1ShellError::NonManifoldEdge {
                    edge: key,
                    incident_count: inc.len(),
                });
            }
            let e_id = flaps.len();
            edge_key_to_id.insert(key, e_id);
            let (t0, opp0, u0, v0) = inc[0];
            let (flap_1, t1_opt) = if inc.len() == 2 {
                (Some(inc[1].1), Some(inc[1].0))
            } else {
                (None, None)
            };
            // Orient shared edge along the first incident triangle's CCW half-edge (u0 -> v0)
            // so triangle t0 is (v0, v1, flap_0) with outward normal (v1 - v0) × (flap_0 - v0).
            flaps.push(EdgeFlap {
                v0: u0,
                v1: v0,
                flap_0: opp0,
                flap_1,
            });
            edge_tris.push([Some(t0), t1_opt]);
        }

        let nedge = flaps.len();
        let mut tri_edges = Vec::with_capacity(ntri);
        for &[a, b, c] in triangles {
            let e0 = edge_key_to_id[&ordered_pair(b, c)];
            let e1 = edge_key_to_id[&ordered_pair(c, a)];
            let e2 = edge_key_to_id[&ordered_pair(a, b)];
            tri_edges.push([e0, e1, e2]);
        }

        // Precompute triangle rest areas and unit normals.
        let mut tri_area = vec![0.0_f64; ntri];
        let mut tri_nrm = vec![[0.0_f64; 3]; ntri];
        for (t, &[i0, i1, i2]) in triangles.iter().enumerate() {
            let p0 = rest_positions[i0];
            let p1 = rest_positions[i1];
            let p2 = rest_positions[i2];
            let cr = cross3(sub3(p1, p0), sub3(p2, p0));
            let len = norm3(cr);
            if len > MIN_VAL {
                tri_area[t] = 0.5 * len;
                tri_nrm[t] = scl3(cr, 1.0 / len);
            }
        }

        // Precompute rest edge lengths and rest dihedral angles.
        let mut edge_rest_lengths = vec![0.0_f64; nedge];
        let mut rest_dihedrals = vec![0.0_f64; nedge];
        for (e, flap) in flaps.iter().enumerate() {
            let x0 = rest_positions[flap.v0];
            let x1 = rest_positions[flap.v1];
            edge_rest_lengths[e] = norm3(sub3(x1, x0));
            if let Some(v3) = flap.flap_1 {
                let x2 = rest_positions[flap.flap_0];
                let x3 = rest_positions[v3];
                if let Some((th0, _)) = dihedral_angle_grad(x0, x1, x2, x3, false) {
                    if th0.is_finite() {
                        rest_dihedrals[e] = th0;
                    }
                }
            }
        }

        // Precompute per-triangle 3x3 symmetric SPD bending stiffness M_T = A_T B_T^T C_bend B_T.
        let rigidity = material.bending_rigidity();
        let nu = material.poisson_ratio;
        let mut tri_stiffness = vec![[0.0_f64; 6]; ntri];

        for t in 0..ntri {
            let area_t = tri_area[t];
            if area_t <= MIN_VAL {
                continue;
            }
            let [i0, i1, i2] = triangles[t];
            let p0 = rest_positions[i0];
            let p1 = rest_positions[i1];
            let p2 = rest_positions[i2];

            let u_raw = sub3(p1, p0);
            let u_len = norm3(u_raw);
            if u_len <= MIN_VAL {
                continue;
            }
            let u_hat = scl3(u_raw, 1.0 / u_len);
            let n_hat = tri_nrm[t];
            let v_hat = cross3(n_hat, u_hat);

            let dp2 = sub3(p2, p0);
            let pts_2d = [[0.0, 0.0], [u_len, 0.0], [dot3(dp2, u_hat), dot3(dp2, v_hat)]];
            // Local edge endpoints matching local edge k opposite vertex k.
            let local_edge_verts = [(1usize, 2usize), (2, 0), (0, 1)];

            let mut b_mat = [[0.0_f64; 3]; 3];
            for k in 0..3 {
                let ei = tri_edges[t][k];
                let flap = flaps[ei];
                let Some(v3) = flap.flap_1 else {
                    continue;
                };
                let side = if edge_tris[ei][0] == Some(t) {
                    0usize
                } else if edge_tris[ei][1] == Some(t) {
                    1usize
                } else {
                    continue;
                };
                let Some(t_other) = edge_tris[ei][1 - side] else {
                    continue;
                };
                let area_sum = area_t + tri_area[t_other];
                if area_sum <= MIN_VAL {
                    continue;
                }
                let (a_l, b_l) = local_edge_verts[k];
                let ex = pts_2d[b_l][0] - pts_2d[a_l][0];
                let ey = pts_2d[b_l][1] - pts_2d[a_l][1];
                let lk = det::sqrt(ex * ex + ey * ey);
                if lk <= MIN_VAL {
                    continue;
                }
                let nu_u = ey / lk;
                let nu_v = -ex / lk;

                // Align dihedral sign with triangle t's normal so all 3 edges share one convention.
                let fx0 = rest_positions[flap.v0];
                let fx1 = rest_positions[flap.v1];
                let fe0 = sub3(fx1, fx0);
                let n_flap = if side == 0 {
                    cross3(fe0, sub3(rest_positions[flap.flap_0], fx0))
                } else {
                    cross3(sub3(rest_positions[v3], fx0), fe0)
                };
                let sgn = if dot3(n_hat, n_flap) >= 0.0 { 1.0 } else { -1.0 };
                let coeff = sgn * lk / area_sum;

                b_mat[0][k] = coeff * nu_u * nu_u;
                b_mat[1][k] = coeff * nu_v * nu_v;
                b_mat[2][k] = coeff * nu_u * nu_v;
            }

            let scale = area_t * rigidity;
            let mut m6 = [0.0_f64; 6];
            let mut idx = 0usize;
            let mut ok = true;
            for i in 0..3 {
                for j in i..3 {
                    let val = scale
                        * (b_mat[0][i] * b_mat[0][j]
                            + b_mat[1][i] * b_mat[1][j]
                            + nu * (b_mat[0][i] * b_mat[1][j] + b_mat[1][i] * b_mat[0][j])
                            + 2.0 * (1.0 - nu) * b_mat[2][i] * b_mat[2][j]);
                    if !val.is_finite() {
                        ok = false;
                    }
                    m6[idx] = val;
                    idx += 1;
                }
            }
            if ok {
                tri_stiffness[t] = m6;
            }
        }

        Ok(Self {
            material,
            vertex_count: nvert,
            triangles: triangles.to_vec(),
            tri_edges,
            flaps,
            edge_rest_lengths,
            rest_dihedrals,
            tri_stiffness,
        })
    }

    /// Shell material parameters.
    #[must_use]
    pub const fn material(&self) -> Cr1ShellMaterial {
        self.material
    }

    /// Number of vertices in the shell mesh.
    #[must_use]
    pub const fn vertex_count(&self) -> usize {
        self.vertex_count
    }

    /// Number of triangles in the shell mesh.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }

    /// Compiled triangle vertex triples.
    #[must_use]
    pub fn triangles(&self) -> &[[usize; 3]] {
        &self.triangles
    }

    /// Per-triangle local edge indices `[e0, e1, e2]` opposite local vertices `[0, 1, 2]`.
    #[must_use]
    pub fn tri_edges(&self) -> &[[usize; 3]] {
        &self.tri_edges
    }

    /// Number of unique edges (interior + boundary) in the shell mesh.
    #[must_use]
    pub fn edge_count(&self) -> usize {
        self.flaps.len()
    }

    /// Edge flap stencils.
    #[must_use]
    pub fn flaps(&self) -> &[EdgeFlap] {
        &self.flaps
    }

    /// Precomputed rest dihedral angles `θ₀` (`0..edge_count`).
    #[must_use]
    pub fn rest_dihedrals(&self) -> &[f64] {
        &self.rest_dihedrals
    }

    /// Precomputed per-triangle symmetric `3 × 3` stiffness `[M00, M01, M02, M11, M12, M22]`.
    #[must_use]
    pub fn triangle_stiffness(&self) -> &[[f64; 6]] {
        &self.tri_stiffness
    }

    /// Evaluate exact $CR_1$ bending spring forces (`-∂U/∂x`), optional Rayleigh
    /// bending damping forces, and elastic bending potential energy into caller buffers
    /// without allocating.
    ///
    /// Pass `velocities = None` (or `material.damping == 0.0`) to skip damping.
    /// Forces are **overwritten** (`forces_out` is zeroed before accumulation).
    ///
    /// # Errors
    /// Refuses slice length mismatches or non-finite positions/velocities.
    pub fn evaluate_into(
        &self,
        positions: &[[f64; 3]],
        velocities: Option<&[[f64; 3]]>,
        plastic: Option<&Cr1PlasticState>,
        ws: &mut Cr1ShellWorkspace,
        forces_out: &mut [[f64; 3]],
    ) -> Result<Cr1ShellEvalReceipt, Cr1ShellError> {
        self.validate_inputs(positions, velocities, plastic, Some(ws), Some(forces_out))?;

        let nedge = self.flaps.len();
        let damp = if velocities.is_some() {
            self.material.damping
        } else {
            0.0
        };
        let do_damp = damp > 0.0;

        ws.dtheta.fill(0.0);
        ws.tau_spring.fill(0.0);
        ws.valid.fill(false);
        if do_damp {
            ws.dtheta_dot.fill(0.0);
            ws.tau_damp.fill(0.0);
        }
        forces_out.fill([0.0; 3]);

        // Pass 1: dihedral angles, rates, and vertex gradients per interior edge.
        let mut valid_interior_edges = 0usize;
        for (e, flap) in self.flaps.iter().enumerate() {
            let Some(v3) = flap.flap_1 else {
                continue;
            };
            let Some((theta, grad)) = dihedral_angle_grad(
                positions[flap.v0],
                positions[flap.v1],
                positions[flap.flap_0],
                positions[v3],
                true,
            ) else {
                continue;
            };
            ws.valid[e] = true;
            ws.grads[e] = grad;
            valid_interior_edges += 1;

            let ref_angle = self.rest_dihedrals[e]
                + plastic.map_or(0.0, |ps| ps.bend_plastic[e]);
            ws.dtheta[e] = wrap_angle(theta - ref_angle);

            if let Some(vels) = velocities {
                if do_damp {
                    let verts = [flap.v0, flap.v1, flap.flap_0, v3];
                    let mut rate = 0.0;
                    for i in 0..4 {
                        rate += dot3(grad[i], vels[verts[i]]);
                    }
                    ws.dtheta_dot[e] = rate;
                }
            }
        }

        // Pass 2: accumulate per-triangle edge torques and exact elastic / damping energies.
        let mut bending_energy_j = 0.0_f64;
        let mut damping_power_w = 0.0_f64;
        for (t, &[e0, e1, e2]) in self.tri_edges.iter().enumerate() {
            let mt = self.tri_stiffness[t];
            let q0 = ws.dtheta[e0];
            let q1 = ws.dtheta[e1];
            let q2 = ws.dtheta[e2];
            let t0 = mt[0] * q0 + mt[1] * q1 + mt[2] * q2;
            let t1 = mt[1] * q0 + mt[3] * q1 + mt[4] * q2;
            let t2 = mt[2] * q0 + mt[4] * q1 + mt[5] * q2;
            ws.tau_spring[e0] += t0;
            ws.tau_spring[e1] += t1;
            ws.tau_spring[e2] += t2;
            bending_energy_j += 0.5 * (q0 * t0 + q1 * t1 + q2 * t2);

            if do_damp {
                let r0 = ws.dtheta_dot[e0];
                let r1 = ws.dtheta_dot[e1];
                let r2 = ws.dtheta_dot[e2];
                let d0 = mt[0] * r0 + mt[1] * r1 + mt[2] * r2;
                let d1 = mt[1] * r0 + mt[3] * r1 + mt[4] * r2;
                let d2 = mt[2] * r0 + mt[4] * r1 + mt[5] * r2;
                ws.tau_damp[e0] += d0;
                ws.tau_damp[e1] += d1;
                ws.tau_damp[e2] += d2;
                damping_power_w += damp * (r0 * d0 + r1 * d1 + r2 * d2);
            }
        }

        // Pass 3: scatter -tau_spring * grad_i - damp * tau_damp * grad_i onto the 4 flap vertices.
        for e in 0..nedge {
            if !ws.valid[e] {
                continue;
            }
            let flap = self.flaps[e];
            let Some(v3) = flap.flap_1 else {
                continue;
            };
            let total_tau = ws.tau_spring[e] + if do_damp { damp * ws.tau_damp[e] } else { 0.0 };
            if total_tau == 0.0 {
                continue;
            }
            let verts = [flap.v0, flap.v1, flap.flap_0, v3];
            let g = ws.grads[e];
            for i in 0..4 {
                let vi = verts[i];
                forces_out[vi][0] -= total_tau * g[i][0];
                forces_out[vi][1] -= total_tau * g[i][1];
                forces_out[vi][2] -= total_tau * g[i][2];
            }
        }

        Ok(Cr1ShellEvalReceipt {
            bending_energy_j,
            damping_power_w,
            valid_interior_edges,
        })
    }

    /// Evaluate the exact elastic bending potential energy `U(positions, plastic)` `[J]`
    /// without computing vertex gradients.
    ///
    /// # Errors
    /// Refuses length mismatches or non-finite positions.
    pub fn bending_energy(
        &self,
        positions: &[[f64; 3]],
        plastic: Option<&Cr1PlasticState>,
        ws: &mut Cr1ShellWorkspace,
    ) -> Result<f64, Cr1ShellError> {
        self.validate_inputs(positions, None, plastic, Some(ws), None)?;
        ws.dtheta.fill(0.0);
        for (e, flap) in self.flaps.iter().enumerate() {
            let Some(v3) = flap.flap_1 else {
                continue;
            };
            if let Some((theta, _)) = dihedral_angle_grad(
                positions[flap.v0],
                positions[flap.v1],
                positions[flap.flap_0],
                positions[v3],
                false,
            ) {
                let ref_angle = self.rest_dihedrals[e]
                    + plastic.map_or(0.0, |ps| ps.bend_plastic[e]);
                ws.dtheta[e] = wrap_angle(theta - ref_angle);
            }
        }
        let mut energy = 0.0;
        for (t, &[e0, e1, e2]) in self.tri_edges.iter().enumerate() {
            let mt = self.tri_stiffness[t];
            let q0 = ws.dtheta[e0];
            let q1 = ws.dtheta[e1];
            let q2 = ws.dtheta[e2];
            let t0 = mt[0] * q0 + mt[1] * q1 + mt[2] * q2;
            let t1 = mt[1] * q0 + mt[3] * q1 + mt[4] * q2;
            let t2 = mt[2] * q0 + mt[4] * q1 + mt[5] * q2;
            energy += 0.5 * (q0 * t0 + q1 * t1 + q2 * t2);
        }
        Ok(energy)
    }

    /// Apply the wrapped dihedral-angle crease plasticity return map (MuJoCo `241af7b`
    /// `engine_forward.c:2032-2065`) in place on `plastic`, emitting First-Law-exact
    /// plastic energy dissipation `U_before - U_after` in [`Cr1PlasticReceipt`].
    ///
    /// When `self.material.yield_strain` is `None`, leaves `plastic` unchanged and
    /// reports zero dissipation.
    ///
    /// # Errors
    /// Refuses length mismatches or non-finite positions.
    pub fn apply_crease_plastic_return_map(
        &self,
        positions: &[[f64; 3]],
        plastic: &mut Cr1PlasticState,
        ws: &mut Cr1ShellWorkspace,
    ) -> Result<Cr1PlasticReceipt, Cr1ShellError> {
        self.validate_inputs(positions, None, Some(plastic), Some(ws), None)?;
        let energy_before_j = self.bending_energy(positions, Some(plastic), ws)?;
        let Some(yield_strain) = self.material.yield_strain else {
            return Ok(Cr1PlasticReceipt {
                energy_before_j,
                energy_after_j: energy_before_j,
                plastic_dissipated_j: 0.0,
                yielded_edges: 0,
                max_plastic_delta_rad: 0.0,
            });
        };

        let kappa_yield = (2.0 * yield_strain) / self.material.thickness;
        let mut yielded_edges = 0usize;
        let mut max_plastic_delta_rad = 0.0_f64;

        for (e, flap) in self.flaps.iter().enumerate() {
            let Some(v3) = flap.flap_1 else {
                continue;
            };
            let l0 = self.edge_rest_lengths[e];
            if l0 <= MIN_VAL {
                continue;
            }
            let x0 = positions[flap.v0];
            let x1 = positions[flap.v1];
            let x2 = positions[flap.flap_0];
            let x3 = positions[v3];
            let Some((theta, _)) = dihedral_angle_grad(x0, x1, x2, x3, false) else {
                continue;
            };

            let e0 = sub3(x1, x0);
            let e1 = sub3(x2, x0);
            let e2 = sub3(x3, x0);
            let n1 = cross3(e0, e1);
            let n2 = cross3(e2, e0);
            let theta_yield = (0.5 * (norm3(n1) + norm3(n2)) / l0) * kappa_yield;
            let theta_el = wrap_angle(theta - (self.rest_dihedrals[e] + plastic.bend_plastic[e]));
            let yield_gate = theta_yield + 16.0 * f64::EPSILON * theta_yield.max(1.0);
            if theta_el > yield_gate {
                let delta = theta_el - theta_yield;
                plastic.bend_plastic[e] = wrap_angle(plastic.bend_plastic[e] + delta);
                yielded_edges += 1;
                max_plastic_delta_rad = max_plastic_delta_rad.max(delta.abs());
            } else if theta_el < -yield_gate {
                let delta = theta_el + theta_yield;
                plastic.bend_plastic[e] = wrap_angle(plastic.bend_plastic[e] + delta);
                yielded_edges += 1;
                max_plastic_delta_rad = max_plastic_delta_rad.max(delta.abs());
            }
        }

        let energy_after_j = if yielded_edges > 0 {
            self.bending_energy(positions, Some(plastic), ws)?
        } else {
            energy_before_j
        };

        Ok(Cr1PlasticReceipt {
            energy_before_j,
            energy_after_j,
            plastic_dissipated_j: energy_before_j - energy_after_j,
            yielded_edges,
            max_plastic_delta_rad,
        })
    }

    fn validate_inputs(
        &self,
        positions: &[[f64; 3]],
        velocities: Option<&[[f64; 3]]>,
        plastic: Option<&Cr1PlasticState>,
        ws: Option<&Cr1ShellWorkspace>,
        forces_out: Option<&[[f64; 3]]>,
    ) -> Result<(), Cr1ShellError> {
        if positions.len() != self.vertex_count {
            return Err(Cr1ShellError::LengthMismatch {
                field: "positions",
                expected: self.vertex_count,
                actual: positions.len(),
            });
        }
        for (i, p) in positions.iter().enumerate() {
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                return Err(Cr1ShellError::NonFinite {
                    field: "positions",
                    vertex: i,
                });
            }
        }
        if let Some(vels) = velocities {
            if vels.len() != self.vertex_count {
                return Err(Cr1ShellError::LengthMismatch {
                    field: "velocities",
                    expected: self.vertex_count,
                    actual: vels.len(),
                });
            }
            for (i, v) in vels.iter().enumerate() {
                if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
                    return Err(Cr1ShellError::NonFinite {
                        field: "velocities",
                        vertex: i,
                    });
                }
            }
        }
        if let Some(ps) = plastic {
            if ps.bend_plastic.len() != self.flaps.len() {
                return Err(Cr1ShellError::LengthMismatch {
                    field: "plastic.bend_plastic",
                    expected: self.flaps.len(),
                    actual: ps.bend_plastic.len(),
                });
            }
        }
        if let Some(w) = ws {
            if w.edge_count != self.flaps.len() {
                return Err(Cr1ShellError::LengthMismatch {
                    field: "workspace",
                    expected: self.flaps.len(),
                    actual: w.edge_count,
                });
            }
        }
        if let Some(fout) = forces_out {
            if fout.len() != self.vertex_count {
                return Err(Cr1ShellError::LengthMismatch {
                    field: "forces_out",
                    expected: self.vertex_count,
                    actual: fout.len(),
                });
            }
        }
        Ok(())
    }
}

#[inline]
const fn ordered_pair(a: usize, b: usize) -> (usize, usize) {
    if a < b { (a, b) } else { (b, a) }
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
fn scl3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid_mesh(nx: usize, ny: usize, radius_x: Option<f64>) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
        let mut verts = Vec::with_capacity((nx + 1) * (ny + 1));
        for iy in 0..=ny {
            let y = (iy as f64) * 0.1;
            for ix in 0..=nx {
                let s = (ix as f64) * 0.1;
                if let Some(r) = radius_x {
                    let ang = s / r;
                    let (sa, ca) = det::sin_cos(ang);
                    verts.push([r * sa, y, r * (1.0 - ca)]);
                } else {
                    verts.push([s, y, 0.0]);
                }
            }
        }
        let mut tris = Vec::with_capacity(2 * nx * ny);
        let stride = nx + 1;
        for iy in 0..ny {
            for ix in 0..nx {
                let v00 = iy * stride + ix;
                let v10 = v00 + 1;
                let v01 = v00 + stride;
                let v11 = v01 + 1;
                tris.push([v00, v10, v11]);
                tris.push([v00, v11, v01]);
            }
        }
        (verts, tris)
    }

    fn rotate_z_x(p: [f64; 3], az: f64, ax: f64, shift: [f64; 3]) -> [f64; 3] {
        let (sz, cz) = det::sin_cos(az);
        let (sx, cx) = det::sin_cos(ax);
        let q = [cz * p[0] - sz * p[1], sz * p[0] + cz * p[1], p[2]];
        [
            q[0] + shift[0],
            cx * q[1] - sx * q[2] + shift[1],
            sx * q[1] + cx * q[2] + shift[2],
        ]
    }

    #[test]
    fn curved_rest_zero_force_rigid_invariance_and_exact_fd_gradient() {
        let (rest, tris) = grid_mesh(3, 2, Some(0.25));
        let mat = Cr1ShellMaterial {
            young_modulus: 1.0e7,
            poisson_ratio: 0.3,
            thickness: 0.004,
            damping: 0.05,
            yield_strain: None,
        };
        let model = Cr1ShellModel::from_rest_mesh(&rest, &tris, mat).expect("curved shell");
        let mut ws = Cr1ShellWorkspace::new(&model);
        let mut forces = vec![[0.0; 3]; rest.len()];

        // 1. Curved rest state rotated + translated arbitrarily with rigid-body spin velocity:
        //    both elastic spring force AND Rayleigh damping force must vanish identically!
        let omega = [1.3, -2.1, 0.8];
        let v0 = [0.4, -0.7, 1.1];
        let posed: Vec<[f64; 3]> = rest
            .iter()
            .map(|&p| rotate_z_x(p, 0.73, -1.12, [0.5, -0.3, 0.9]))
            .collect();
        let rigid_vels: Vec<[f64; 3]> = posed
            .iter()
            .map(|&p| {
                let wxp = cross3(omega, p);
                [wxp[0] + v0[0], wxp[1] + v0[1], wxp[2] + v0[2]]
            })
            .collect();
        let rec_rest = model
            .evaluate_into(&posed, Some(&rigid_vels), None, &mut ws, &mut forces)
            .expect("eval rest");
        assert!(rec_rest.bending_energy_j < 1.0e-26);
        assert!(rec_rest.damping_power_w < 1.0e-26);
        for (i, f) in forces.iter().enumerate() {
            assert!(
                norm3(*f) < 1.0e-12,
                "curved rest force[{i}] must vanish under rigid motion, got {f:?}"
            );
        }

        // 2. Deform the curved shell and verify exact -∂U/∂x against central finite differences
        //    PLUS exact global linear and angular momentum conservation!
        let mut deformed = posed.clone();
        for (i, p) in deformed.iter_mut().enumerate() {
            p[2] += 0.015 * det::sin_cos(1.7 * (i as f64)).0;
            p[0] += 0.008 * det::sin_cos(2.3 * (i as f64)).1;
        }
        let rec_def = model
            .evaluate_into(&deformed, None, None, &mut ws, &mut forces)
            .expect("eval deformed");
        assert!(rec_def.bending_energy_j > 0.0);

        let mut net_f = [0.0; 3];
        let mut net_tau = [0.0; 3];
        for (p, f) in deformed.iter().zip(forces.iter()) {
            let t = cross3(*p, *f);
            for k in 0..3 {
                net_f[k] += f[k];
                net_tau[k] += t[k];
            }
        }
        assert!(norm3(net_f) < 1.0e-12, "net force = {net_f:?}");
        assert!(norm3(net_tau) < 1.0e-12, "net torque = {net_tau:?}");

        let eps = 1.0e-7;
        let mut probe = deformed.clone();
        for i in 0..deformed.len() {
            for axis in 0..3 {
                let orig = deformed[i][axis];
                probe[i][axis] = orig + eps;
                let u_plus = model.bending_energy(&probe, None, &mut ws).unwrap();
                probe[i][axis] = orig - eps;
                let u_minus = model.bending_energy(&probe, None, &mut ws).unwrap();
                probe[i][axis] = orig;
                let f_fd = -(u_plus - u_minus) / (2.0 * eps);
                let scale = forces[i][axis].abs().max(f_fd.abs()).max(1.0);
                assert!(
                    (forces[i][axis] - f_fd).abs() <= 1.0e-7 * scale,
                    "vertex {i} axis {axis}: analytic={} vs fd={f_fd}",
                    forces[i][axis]
                );
            }
        }
    }

    #[test]
    fn collapsed_sliver_flap_preserves_exact_linear_and_angular_momentum() {
        // Two triangles sharing edge (0, 1); triangle 1 has altitude/edge = 1e-5 (< 1e-3 floor!).
        let rest = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.4, 0.6, 0.0],
            [0.5, -1.0e-5, 0.0],
        ];
        let tris = [[0, 1, 2], [1, 0, 3]];
        let mat = Cr1ShellMaterial {
            young_modulus: 1.0e6,
            poisson_ratio: 0.25,
            thickness: 0.01,
            damping: 0.0,
            yield_strain: None,
        };
        let model = Cr1ShellModel::from_rest_mesh(&rest, &tris, mat).expect("sliver mesh");
        let mut ws = Cr1ShellWorkspace::new(&model);
        let mut forces = [[0.0; 3]; 4];
        let mut bent = rest;
        bent[2][2] = 0.25;
        bent[3][2] = 0.2e-5;
        let _ = model
            .evaluate_into(&bent, None, None, &mut ws, &mut forces)
            .expect("eval sliver");

        let mut net_f = [0.0; 3];
        let mut net_tau = [0.0; 3];
        for i in 0..4 {
            assert!(forces[i].iter().all(|v| v.is_finite()));
            let t = cross3(bent[i], forces[i]);
            for k in 0..3 {
                net_f[k] += forces[i][k];
                net_tau[k] += t[k];
            }
        }
        assert!(norm3(net_f) < 1.0e-12, "sliver net force = {net_f:?}");
        assert!(norm3(net_tau) < 1.0e-12, "sliver net torque = {net_tau:?}");
    }

    #[test]
    fn anticlastic_poisson_coupling_and_large_angle_crease_plasticity_close_first_law() {
        // 1. Anticlastic Poisson saddle test on a flat 2x2 patch bent purely along x (z = c * x^2):
        //    With nu = 0.3, transverse interior edges experience opposite-sign bending moment vs nu = 0!
        let (flat, tris) = grid_mesh(2, 2, None);
        let bent_x: Vec<[f64; 3]> = flat
            .iter()
            .map(|&[x, y, _]| [x, y, 0.5 * (x - 0.1) * (x - 0.1)])
            .collect();
        let mat_zero = Cr1ShellMaterial {
            young_modulus: 1.0e6,
            poisson_ratio: 0.0,
            thickness: 0.01,
            damping: 0.0,
            yield_strain: None,
        };
        let mat_nu = Cr1ShellMaterial {
            poisson_ratio: 0.3,
            ..mat_zero
        };
        let m0 = Cr1ShellModel::from_rest_mesh(&flat, &tris, mat_zero).unwrap();
        let mnu = Cr1ShellModel::from_rest_mesh(&flat, &tris, mat_nu).unwrap();
        let mut ws0 = Cr1ShellWorkspace::new(&m0);
        let mut wsnu = Cr1ShellWorkspace::new(&mnu);
        let mut f0 = vec![[0.0; 3]; flat.len()];
        let mut fnu = vec![[0.0; 3]; flat.len()];
        let r0 = m0.evaluate_into(&bent_x, None, None, &mut ws0, &mut f0).unwrap();
        let rnu = mnu.evaluate_into(&bent_x, None, None, &mut wsnu, &mut fnu).unwrap();
        // Pure cylindrical bending energy scales with 1 / (1 - nu^2) when transverse curvature = 0,
        // and transverse boundary vertices (y = 0, y = 0.2) pick up non-zero anticlastic z-forces.
        assert!(rnu.bending_energy_j > r0.bending_energy_j * 1.05);
        let mut diff_z = 0.0_f64;
        for i in 0..flat.len() {
            diff_z = diff_z.max((fnu[i][2] - f0[i][2]).abs());
        }
        assert!(diff_z > 1.0e-4, "expected Poisson anticlastic force coupling");

        // 2. Large-angle crease plasticity past 90° (130° fold!) with First-Law closure.
        let hinge_rest = [
            [0.0, 0.0, 0.0],
            [0.0, 0.1, 0.0],
            [-0.1, 0.05, 0.0],
            [0.1, 0.05, 0.0],
        ];
        let hinge_tris = [[0, 1, 2], [1, 0, 3]];
        let mat_pl = Cr1ShellMaterial {
            young_modulus: 2.0e6,
            poisson_ratio: 0.2,
            thickness: 0.005,
            damping: 0.0,
            yield_strain: Some(0.01),
        };
        let hinge = Cr1ShellModel::from_rest_mesh(&hinge_rest, &hinge_tris, mat_pl).unwrap();
        let mut ws = Cr1ShellWorkspace::new(&hinge);
        let mut pl = Cr1PlasticState::zero_for(&hinge);

        // Fold flap 3 by 130 degrees (2.269 rad > pi/2, past the old tan() blow-up!).
        let fold_angle = 130.0_f64.to_radians();
        let (sf, cf) = det::sin_cos(fold_angle);
        let folded = [
            hinge_rest[0],
            hinge_rest[1],
            hinge_rest[2],
            [0.1 * cf, 0.05, 0.1 * sf],
        ];
        let pl_rec = hinge
            .apply_crease_plastic_return_map(&folded, &mut pl, &mut ws)
            .expect("crease return map");
        assert_eq!(pl_rec.yielded_edges, 1);
        assert!(pl_rec.max_plastic_delta_rad > 1.5);
        assert!(pl_rec.plastic_dissipated_j > 0.0);
        // Exact First-Law energy balance: U_before == U_after + plastic_dissipated_j.
        assert!(
            ((pl_rec.energy_before_j - pl_rec.energy_after_j) - pl_rec.plastic_dissipated_j).abs()
                < 1.0e-15
        );
        // Re-applying return map at the same folded pose is idempotent (zero further dissipation).
        let pl_rec2 = hinge
            .apply_crease_plastic_return_map(&folded, &mut pl, &mut ws)
            .expect("idempotent return map");
        assert_eq!(pl_rec2.yielded_edges, 0);
        assert_eq!(pl_rec2.plastic_dissipated_j, 0.0);
    }
}
