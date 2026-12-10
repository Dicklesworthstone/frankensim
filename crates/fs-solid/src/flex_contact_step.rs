//! Coupled implicit deformable–rigid contact stepping wiring:
//! - **K3** (`edge_hyper`): inversion-safe edge-length-squared SNH / StVK tetrahedra
//!   with Kharevych Rayleigh damping and guaranteed-SPD elastic tangent assembly;
//! - **K5** (`flex_interp`): coarse Lagrange solid cages (`FlexInterpCage`) driving
//!   embedded high-resolution contact meshes via watertight 5-tet-per-hex tessellation;
//! - **K6** (`fs_contact::flex_passive_contact`): MuJoCo 4.1.1+ metric-carried
//!   augmented-Lagrangian normal + lagged Coulomb friction contact;
//! - **H2** (`fs_solver::precond::hybrid_rigid_block`): hybrid dense rigid-block +
//!   deformable 3×3 block Cholesky PCG solver (`HybridRigidBlockPrecond`).
//!
//! # Implicit System
//!
//! Each step solves the strictly symmetric positive-definite coupled velocity-acceleration
//! system:
//!
//! `(M + h (D_flex + D_rigid) + h² K_flex + ΔM_contact) a = f_total - h K_flex v - h K_con_n v`
//!
//! followed by `v_{n+1} = v_n + h a` and `x_{n+1} = x_n + h v_{n+1}` (pinned Dirichlet
//! nodes are eliminated with unit diagonal and zero RHS so their state never drifts).
//! Because `ΔM_contact` embeds `(h² k_active) n nᵀ + (h c_t)(I - n nᵀ)` directly into
//! the SPD metric, stiff contacts (`ω² = 5e7`) remain unconditionally stable without
//! phantom damping during free flight.
//!
//! # Safety & Determinism
//! - `#![forbid(unsafe_code)]`, zero FMA (`.mul_add`), zero `HashMap`/`HashSet`.
//! - Deterministic `BTreeMap` sparse CSR assembly and `fs_math::det::sqrt`.

#![forbid(unsafe_code)]

use core::fmt;
use std::collections::BTreeMap;

use fs_contact::flex_passive_contact::{
    FlexContactAssemblyReceipt, FlexContactError, FlexContactSide, FlexPassiveContactConfig,
    FlexPassiveContactEval, FlexPassiveContactSpec, WeightedNode3,
    assemble_flex_passive_contact_metric_and_rhs, flex_contact_al_multiplier_update,
};
use fs_math::det;
use fs_solver::precond::eisenstat_sgs::RawCsrView;
use fs_solver::precond::hybrid_rigid_block::{
    DofPartition, HybridPcgReport, HybridPcgWorkspace, HybridPrecondConfig, HybridPrecondError,
    HybridPrecondReceipt, HybridRigidBlockPrecond, pcg_hybrid_rigid_block,
};
use fs_sparse::Csr;

use crate::edge_hyper::{
    EdgeHyperError, EdgeHyperMaterial, EdgeTetConstitutive, EdgeTetEvalReceipt, EdgeTetMesh,
    EdgeTetPlasticState, TET_EDGES,
};
use crate::flex_interp::{FlexInterpCage, FlexInterpError, FlexInterpMode};

/// Refusal errors for coupled deformable–rigid implicit stepping.
#[derive(Clone, Debug, PartialEq)]
pub enum FlexContactStepError {
    /// Edge-hyperelastic mesh refusal.
    EdgeHyper(EdgeHyperError),
    /// Coarse-cage interpolation refusal.
    FlexInterp(FlexInterpError),
    /// Metric-carried contact refusal.
    Contact(FlexContactError),
    /// Hybrid preconditioner or PCG solver refusal.
    Precond(HybridPrecondError),
    /// Invalid scalar parameter (e.g. non-positive timestep or density).
    InvalidParameter {
        /// Diagnostic field name.
        field: &'static str,
        /// Rejected value.
        value: f64,
    },
    /// Slice or matrix dimension mismatch.
    LengthMismatch {
        /// Diagnostic field name.
        field: &'static str,
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },
    /// Non-finite state or input value.
    NonFinite {
        /// Diagnostic field name.
        field: &'static str,
        /// Flat element index.
        index: usize,
    },
    /// Structural or physical invariant violation (e.g. unsupported cage mode or non-SPD block).
    InvalidConfiguration {
        /// Human-readable reason.
        reason: &'static str,
    },
}

impl fmt::Display for FlexContactStepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EdgeHyper(e) => write!(f, "edge hyperelastic error: {e}"),
            Self::FlexInterp(e) => write!(f, "flex_interp error: {e}"),
            Self::Contact(e) => write!(f, "flex passive contact error: {e}"),
            Self::Precond(e) => write!(f, "hybrid rigid-block preconditioner error: {e}"),
            Self::InvalidParameter { field, value } => {
                write!(f, "invalid coupled flex-rigid parameter {field}={value}")
            }
            Self::LengthMismatch {
                field,
                expected,
                actual,
            } => write!(f, "{field}: expected length {expected}, got {actual}"),
            Self::NonFinite { field, index } => write!(f, "non-finite value at {field}[{index}]"),
            Self::InvalidConfiguration { reason } => {
                write!(f, "invalid coupled flex-rigid configuration: {reason}")
            }
        }
    }
}

impl std::error::Error for FlexContactStepError {}

impl From<EdgeHyperError> for FlexContactStepError {
    fn from(err: EdgeHyperError) -> Self {
        Self::EdgeHyper(err)
    }
}

impl From<FlexInterpError> for FlexContactStepError {
    fn from(err: FlexInterpError) -> Self {
        Self::FlexInterp(err)
    }
}

impl From<FlexContactError> for FlexContactStepError {
    fn from(err: FlexContactError) -> Self {
        Self::Contact(err)
    }
}

impl From<HybridPrecondError> for FlexContactStepError {
    fn from(err: HybridPrecondError) -> Self {
        Self::Precond(err)
    }
}

/// Build a watertight, positive-volume 5-tet-per-hex [`EdgeTetMesh`] directly on the
/// coarse lattice nodes of a `Solid` [`FlexInterpCage`] (using alternating cell parity
/// `(ix + iy + iz) & 1` so all shared interior faces split identically without T-junctions).
///
/// Only solid cages with `node_dims >= [2, 2, 2]` are accepted; for `ShellTfi` cages,
/// use a 2D shell model (`cr1_shell` / `EdgeTriMesh`).
///
/// # Errors
/// Refuses non-solid cages, degenerate lattice dimensions, or invalid material parameters.
pub fn hex_cage_to_tet_mesh(
    cage: &FlexInterpCage,
    material: EdgeHyperMaterial,
    constitutive: EdgeTetConstitutive,
) -> Result<(Vec<[f64; 3]>, EdgeTetMesh), FlexContactStepError> {
    if cage.mode().is_shell_tfi() {
        return Err(FlexContactStepError::InvalidConfiguration {
            reason: "hex_cage_to_tet_mesh requires FlexInterpMode::Solid (not ShellTfi)",
        });
    }
    let [nx, ny, nz] = cage.node_dims();
    if nx < 2 || ny < 2 || nz < 2 {
        return Err(FlexContactStepError::InvalidConfiguration {
            reason: "solid lattice requires at least 2 nodes per axis",
        });
    }
    let rest_nodes = cage.rest_lattice_nodes();
    let idx = |i: usize, j: usize, k: usize| -> usize { i * ny * nz + j * nz + k };

    let n_hex = (nx - 1) * (ny - 1) * (nz - 1);
    let mut tets = Vec::with_capacity(n_hex * 5);
    for ix in 0..(nx - 1) {
        for iy in 0..(ny - 1) {
            for iz in 0..(nz - 1) {
                let v000 = idx(ix, iy, iz);
                let v100 = idx(ix + 1, iy, iz);
                let v010 = idx(ix, iy + 1, iz);
                let v110 = idx(ix + 1, iy + 1, iz);
                let v001 = idx(ix, iy, iz + 1);
                let v101 = idx(ix + 1, iy, iz + 1);
                let v011 = idx(ix, iy + 1, iz + 1);
                let v111 = idx(ix + 1, iy + 1, iz + 1);
                if ((ix + iy + iz) & 1) == 0 {
                    // Alternating parity 0: central regular tet on even corners + 4 corner tets.
                    tets.push([v000, v110, v011, v101]);
                    tets.push([v100, v000, v101, v110]);
                    tets.push([v010, v000, v110, v011]);
                    tets.push([v001, v000, v011, v101]);
                    tets.push([v111, v110, v101, v011]);
                } else {
                    // Alternating parity 1: central regular tet on odd corners + 4 corner tets.
                    tets.push([v100, v010, v001, v111]);
                    tets.push([v000, v100, v010, v001]);
                    tets.push([v110, v010, v100, v111]);
                    tets.push([v101, v100, v001, v111]);
                    tets.push([v011, v001, v010, v111]);
                }
            }
        }
    }
    let mesh = EdgeTetMesh::from_rest_mesh(&rest_nodes, &tets, material, constitutive)?;
    Ok((rest_nodes, mesh))
}

/// Compute exact physical lumped nodal masses `m_i = Σ_{T ∋ i} (1/4) ρ |V_T|` `[kg]`
/// from the compiled tetrahedral mesh geometry and uniform mass density `density_kg_m3`.
///
/// The sum of all nodal masses equals `density_kg_m3 * Σ |V_T|` identically.
///
/// # Errors
/// Refuses non-positive/non-finite density or meshes with isolated zero-mass vertices.
pub fn lumped_tet_masses(
    mesh: &EdgeTetMesh,
    vertex_count: usize,
    density_kg_m3: f64,
) -> Result<Vec<f64>, FlexContactStepError> {
    if !density_kg_m3.is_finite() || density_kg_m3 <= 0.0 {
        return Err(FlexContactStepError::InvalidParameter {
            field: "density_kg_m3",
            value: density_kg_m3,
        });
    }
    if vertex_count == 0 {
        return Err(FlexContactStepError::InvalidConfiguration {
            reason: "vertex_count must be positive",
        });
    }
    let mut masses = vec![0.0_f64; vertex_count];
    for elem in mesh.elements() {
        let quarter_mass = 0.25 * density_kg_m3 * elem.signed_rest_volume.abs();
        for &vi in &elem.verts {
            if vi >= vertex_count {
                return Err(FlexContactStepError::InvalidConfiguration {
                    reason: "tet vertex index exceeds vertex_count",
                });
            }
            masses[vi] += quarter_mass;
        }
    }
    for (i, &m) in masses.iter().enumerate() {
        if !m.is_finite() || m <= 0.0 {
            return Err(FlexContactStepError::InvalidParameter {
                field: "lumped_node_mass",
                value: if m.is_finite() { i as f64 } else { m },
            });
        }
    }
    Ok(masses)
}

/// Convert a rest-configuration surface contact point inside a [`FlexInterpCage`]
/// into a K6 [`FlexContactSide::InterpolatedFlex`] stencil pointing into global DOFs
/// `[flex_dof_offset + 3 * node_idx .. +3]`.
///
/// # Errors
/// Refuses non-finite `rest_point`, mismatched `node_masses`, or invalid `quadrature_weight`.
pub fn cage_point_contact_side(
    cage: &FlexInterpCage,
    rest_point: [f64; 3],
    node_masses: &[f64],
    pinned_nodes: Option<&[bool]>,
    flex_dof_offset: usize,
    quadrature_weight: f64,
) -> Result<FlexContactSide, FlexContactStepError> {
    let n_indep = cage.independent_node_count();
    if node_masses.len() != n_indep {
        return Err(FlexContactStepError::LengthMismatch {
            field: "node_masses",
            expected: n_indep,
            actual: node_masses.len(),
        });
    }
    if let Some(pinned) = pinned_nodes {
        if pinned.len() != n_indep {
            return Err(FlexContactStepError::LengthMismatch {
                field: "pinned_nodes",
                expected: n_indep,
                actual: pinned.len(),
            });
        }
    }
    if !quadrature_weight.is_finite() || quadrature_weight <= 0.0 {
        return Err(FlexContactStepError::InvalidParameter {
            field: "quadrature_weight",
            value: quadrature_weight,
        });
    }
    let stencil = cage.contact_point_stencil(rest_point)?;
    let mut dynamic_node_count = 0usize;
    for i in 0..n_indep {
        let is_pinned = pinned_nodes.is_some_and(|p| p[i]);
        if !is_pinned && node_masses[i] > 0.0 {
            dynamic_node_count += 1;
        }
    }
    let mut nodes = Vec::with_capacity(stencil.len());
    for (node_idx, weight) in stencil {
        let is_pinned = pinned_nodes.is_some_and(|p| p[node_idx]);
        let mass_kg = if is_pinned {
            0.0
        } else {
            node_masses[node_idx]
        };
        nodes.push(WeightedNode3 {
            dof_start: flex_dof_offset + 3 * node_idx,
            weight,
            mass_kg,
        });
    }
    Ok(FlexContactSide::InterpolatedFlex {
        nodes,
        dynamic_node_count,
        quadrature_weight,
    })
}

/// Assemble the guaranteed symmetric positive-semidefinite (SPD/PSD) elastic tangent matrix
/// `K_el` (`3*N × 3*N` sparse [`Csr`]) of an [`EdgeTetMesh`] at `positions`:
///
/// `K_el = Σ_T [ 2 Σ_{e,f} K_damp[e,f] g_e g_fᵀ + Σ_e max(t_e, 0) E_e ⊗ I_3 ]`
///
/// At the rest configuration (`x = x₀`), `K_el` equals the exact analytical Hessian
/// `∂²U / ∂x²` of both `StVk` and `StableNeoHookean` energies; under arbitrary finite
/// strain or full element inversion (`J <= 0`), every element contribution remains
/// provably symmetric positive-semidefinite.
///
/// # Errors
/// Refuses length mismatches or non-finite coordinates.
pub fn assemble_edge_tet_spd_tangent(
    mesh: &EdgeTetMesh,
    positions: &[[f64; 3]],
) -> Result<Csr, FlexContactStepError> {
    let n_nodes = positions.len();
    for (i, p) in positions.iter().enumerate() {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            return Err(FlexContactStepError::NonFinite {
                field: "positions",
                index: i,
            });
        }
    }
    let n_dof = 3 * n_nodes;
    let mut entries: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    let mut dummy_kv = vec![0.0_f64; n_dof];
    accumulate_edge_tet_metric_entries(
        mesh,
        positions,
        None,
        1.0,
        1.0,
        0.0,
        &mut entries,
        &mut dummy_kv,
    )?;
    Ok(btreemap_to_csr(n_dof, &entries))
}

#[allow(clippy::too_many_arguments)]
fn accumulate_edge_tet_metric_entries(
    mesh: &EdgeTetMesh,
    positions: &[[f64; 3]],
    velocities_for_shift: Option<&[[f64; 3]]>,
    material_weight: f64,
    geom_weight: f64,
    rhs_k_vel_scale: f64,
    entries: &mut BTreeMap<(usize, usize), f64>,
    rhs_k_vel_out: &mut [f64],
) -> Result<(), FlexContactStepError> {
    let n_nodes = positions.len();
    let mut g_edges = [[0.0_f64; 12]; 6];
    let mut k_local = [[0.0_f64; 12]; 12];
    let mut k_mat_local = [[0.0_f64; 12]; 12];
    let mut v_local = [0.0_f64; 12];

    for (elem_idx, elem) in mesh.elements().iter().enumerate() {
        for &vi in &elem.verts {
            if vi >= n_nodes {
                return Err(FlexContactStepError::InvalidConfiguration {
                    reason: "tet vertex index exceeds positions.len()",
                });
            }
        }
        // Build the 6 edge gradient vectors g_e in R^12 (g_e = (1/2) ∂s_e/∂x).
        for e in 0..6 {
            g_edges[e].fill(0.0);
            let la = TET_EDGES[e][0];
            let lb = TET_EDGES[e][1];
            let pa = positions[elem.verts[la]];
            let pb = positions[elem.verts[lb]];
            let dx = pa[0] - pb[0];
            let dy = pa[1] - pb[1];
            let dz = pa[2] - pb[2];
            g_edges[e][3 * la] = dx;
            g_edges[e][3 * la + 1] = dy;
            g_edges[e][3 * la + 2] = dz;
            g_edges[e][3 * lb] = -dx;
            g_edges[e][3 * lb + 1] = -dy;
            g_edges[e][3 * lb + 2] = -dz;
        }

        // Material PSD stiffness: K_mat = 2 * Σ_{e,f} damping_metric[e][f] * g_e g_f^T.
        for row in &mut k_mat_local {
            row.fill(0.0);
        }
        for e in 0..6 {
            for f in 0..6 {
                let c = 2.0 * elem.damping_metric[e][f];
                if c == 0.0 {
                    continue;
                }
                for r in 0..12 {
                    let gr = c * g_edges[e][r];
                    if gr == 0.0 {
                        continue;
                    }
                    for col in 0..12 {
                        k_mat_local[r][col] += gr * g_edges[f][col];
                    }
                }
            }
        }

        // Tensile-only geometric PSD stiffness: K_geom^+ = Σ_e max(t_e, 0) * E_e ⊗ I_3.
        let t_pos = mesh.tensile_spd_tensions(elem_idx, positions);
        for r in 0..12 {
            for c in 0..12 {
                k_local[r][c] = material_weight * k_mat_local[r][c];
            }
        }
        if geom_weight != 0.0 {
            for e in 0..6 {
                let te = geom_weight * t_pos[e];
                if te <= 0.0 {
                    continue;
                }
                let la = TET_EDGES[e][0];
                let lb = TET_EDGES[e][1];
                for axis in 0..3 {
                    let ra = 3 * la + axis;
                    let rb = 3 * lb + axis;
                    k_local[ra][ra] += te;
                    k_local[rb][rb] += te;
                    k_local[ra][rb] -= te;
                    k_local[rb][ra] -= te;
                }
            }
        }

        // Scatter symmetric 12x12 local block into global BTreeMap.
        let mut global_dofs = [0usize; 12];
        for lv in 0..4 {
            let base = 3 * elem.verts[lv];
            global_dofs[3 * lv] = base;
            global_dofs[3 * lv + 1] = base + 1;
            global_dofs[3 * lv + 2] = base + 2;
        }
        for r in 0..12 {
            let gr = global_dofs[r];
            for c in 0..12 {
                let val = k_local[r][c];
                if val != 0.0 {
                    *entries.entry((gr, global_dofs[c])).or_insert(0.0) += val;
                }
            }
        }

        // Optional RHS backward-Euler elastic shift: rhs += rhs_k_vel_scale * (K_mat + K_geom^+) * v.
        if let Some(vels) = velocities_for_shift {
            if rhs_k_vel_scale != 0.0 {
                for lv in 0..4 {
                    let v = vels[elem.verts[lv]];
                    v_local[3 * lv] = v[0];
                    v_local[3 * lv + 1] = v[1];
                    v_local[3 * lv + 2] = v[2];
                }
                for r in 0..12 {
                    let mut sum = 0.0;
                    for c in 0..12 {
                        sum += k_mat_local[r][c] * v_local[c];
                    }
                    rhs_k_vel_out[global_dofs[r]] += rhs_k_vel_scale * sum;
                }
                for e in 0..6 {
                    let te = t_pos[e];
                    if te <= 0.0 {
                        continue;
                    }
                    let la = TET_EDGES[e][0];
                    let lb = TET_EDGES[e][1];
                    let va = vels[elem.verts[la]];
                    let vb = vels[elem.verts[lb]];
                    for axis in 0..3 {
                        let shift = rhs_k_vel_scale * te * (va[axis] - vb[axis]);
                        rhs_k_vel_out[global_dofs[3 * la + axis]] += shift;
                        rhs_k_vel_out[global_dofs[3 * lb + axis]] -= shift;
                    }
                }
            }
        }
    }

    Ok(())
}

fn btreemap_to_raw_csr(
    n_dof: usize,
    entries: &BTreeMap<(usize, usize), f64>,
) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let mut row_ptr = vec![0usize; n_dof + 1];
    let mut col_idx = Vec::with_capacity(entries.len());
    let mut vals = Vec::with_capacity(entries.len());
    for (&(r, c), &v) in entries {
        if v != 0.0 {
            row_ptr[r + 1] += 1;
            col_idx.push(c);
            vals.push(v);
        }
    }
    for r in 0..n_dof {
        row_ptr[r + 1] += row_ptr[r];
    }
    (row_ptr, col_idx, vals)
}

fn btreemap_to_csr(n_dof: usize, entries: &BTreeMap<(usize, usize), f64>) -> Csr {
    let (row_ptr, col_idx, vals) = btreemap_to_raw_csr(n_dof, entries);
    Csr::from_parts(n_dof, n_dof, row_ptr, col_idx, vals)
}

/// One coupled rigid body or articulated rigid-tree block in the global DOF vector.
///
/// The block occupies `d` contiguous DOFs immediately after the deformable DOFs (and any
/// preceding rigid blocks), with symmetric SPD mass matrix `mass_matrix` (`d × d` row-major)
/// and optional symmetric PSD linear damping matrix `damping_matrix` (`d × d` row-major, or
/// empty for zero linear damping).
#[derive(Clone, Debug, PartialEq)]
pub struct RigidBlockSpec {
    /// Number of DOFs `d >= 1` in this rigid block.
    pub dof_count: usize,
    /// Symmetric positive-definite `d × d` mass/inertia matrix (row-major).
    pub mass_matrix: Vec<f64>,
    /// Optional symmetric positive-semidefinite `d × d` viscous damping matrix (row-major).
    pub damping_matrix: Vec<f64>,
}

impl RigidBlockSpec {
    /// Construct a 3-DOF translating rigid point/body of isotropic mass `mass_kg > 0`
    /// and optional linear viscous drag `damping_n_s_m >= 0`.
    ///
    /// # Errors
    /// Refuses non-positive mass or negative/non-finite damping.
    pub fn translating_3dof(mass_kg: f64, damping_n_s_m: f64) -> Result<Self, FlexContactStepError> {
        if !mass_kg.is_finite() || mass_kg <= 0.0 {
            return Err(FlexContactStepError::InvalidParameter {
                field: "rigid_block.mass_kg",
                value: mass_kg,
            });
        }
        if !damping_n_s_m.is_finite() || damping_n_s_m < 0.0 {
            return Err(FlexContactStepError::InvalidParameter {
                field: "rigid_block.damping_n_s_m",
                value: damping_n_s_m,
            });
        }
        let mass_matrix = vec![mass_kg, 0.0, 0.0, 0.0, mass_kg, 0.0, 0.0, 0.0, mass_kg];
        let damping_matrix = if damping_n_s_m > 0.0 {
            vec![
                damping_n_s_m,
                0.0,
                0.0,
                0.0,
                damping_n_s_m,
                0.0,
                0.0,
                0.0,
                damping_n_s_m,
            ]
        } else {
            Vec::new()
        };
        Ok(Self {
            dof_count: 3,
            mass_matrix,
            damping_matrix,
        })
    }

    /// Validate block dimensions, finiteness, and symmetry.
    ///
    /// # Errors
    /// Refuses zero DOF count, length mismatches, non-finite entries, or asymmetric matrices.
    pub fn validate(&self) -> Result<(), FlexContactStepError> {
        if self.dof_count == 0 {
            return Err(FlexContactStepError::InvalidConfiguration {
                reason: "rigid block dof_count must be >= 1",
            });
        }
        let expected = self.dof_count * self.dof_count;
        if self.mass_matrix.len() != expected {
            return Err(FlexContactStepError::LengthMismatch {
                field: "rigid_block.mass_matrix",
                expected,
                actual: self.mass_matrix.len(),
            });
        }
        for (i, &v) in self.mass_matrix.iter().enumerate() {
            if !v.is_finite() {
                return Err(FlexContactStepError::NonFinite {
                    field: "rigid_block.mass_matrix",
                    index: i,
                });
            }
        }
        let d = self.dof_count;
        for r in 0..d {
            if self.mass_matrix[r * d + r] <= 0.0 {
                return Err(FlexContactStepError::InvalidConfiguration {
                    reason: "rigid block mass matrix diagonal must be strictly positive",
                });
            }
            for c in (r + 1)..d {
                let a = self.mass_matrix[r * d + c];
                let b = self.mass_matrix[c * d + r];
                if (a - b).abs() > 1.0e-12 * a.abs().max(b.abs()).max(1.0) {
                    return Err(FlexContactStepError::InvalidConfiguration {
                        reason: "rigid block mass matrix must be symmetric",
                    });
                }
            }
        }
        if !self.damping_matrix.is_empty() {
            if self.damping_matrix.len() != expected {
                return Err(FlexContactStepError::LengthMismatch {
                    field: "rigid_block.damping_matrix",
                    expected,
                    actual: self.damping_matrix.len(),
                });
            }
            for (i, &v) in self.damping_matrix.iter().enumerate() {
                if !v.is_finite() {
                    return Err(FlexContactStepError::NonFinite {
                        field: "rigid_block.damping_matrix",
                        index: i,
                    });
                }
            }
            for r in 0..d {
                for c in (r + 1)..d {
                    let a = self.damping_matrix[r * d + c];
                    let b = self.damping_matrix[c * d + r];
                    if (a - b).abs() > 1.0e-12 * a.abs().max(b.abs()).max(1.0) {
                        return Err(FlexContactStepError::InvalidConfiguration {
                            reason: "rigid block damping matrix must be symmetric",
                        });
                    }
                }
            }
        }
        Ok(())
    }
}

/// Configuration for one coupled deformable–rigid implicit contact step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoupledFlexRigidConfig {
    /// Metric-carried passive deformable contact configuration (`ω²`, `v_slip`, `c_max`).
    pub contact: FlexPassiveContactConfig,
    /// Hybrid rigid-block + 3×3 flex preconditioner configuration.
    pub precond: HybridPrecondConfig,
    /// Enable 3×3 block Cholesky preconditioning on deformable vertex triples (default `true`).
    pub enable_deformable_3x3_precond: bool,
    /// Relative PCG residual tolerance `‖A a - rhs‖ / ‖rhs‖ <= pcg_rel_tol`.
    pub pcg_rel_tol: f64,
    /// Maximum PCG iterations.
    pub pcg_max_iters: usize,
    /// Uniform gravity vector `[gx, gy, gz]` `[m/s²]` applied to unpinned deformable nodes.
    pub gravity_m_s2: [f64; 3],
}

impl Default for CoupledFlexRigidConfig {
    fn default() -> Self {
        Self {
            contact: FlexPassiveContactConfig::default(),
            precond: HybridPrecondConfig::default(),
            enable_deformable_3x3_precond: true,
            pcg_rel_tol: 1.0e-10,
            pcg_max_iters: 256,
            gravity_m_s2: [0.0, 0.0, 0.0],
        }
    }
}

/// Mutable state of a coupled deformable–rigid system.
#[derive(Clone, Debug, PartialEq)]
pub struct CoupledFlexRigidState {
    /// Deformable control-node positions `[x, y, z]` `[m]` (length `n_flex_nodes`).
    pub flex_pos: Vec<[f64; 3]>,
    /// Deformable control-node velocities `[vx, vy, vz]` `[m/s]` (length `n_flex_nodes`).
    pub flex_vel: Vec<[f64; 3]>,
    /// Rigid-block generalized coordinates `q_rigid` (length `n_rigid_dofs`).
    pub rigid_pos: Vec<f64>,
    /// Rigid-block generalized velocities `v_rigid` (length `n_rigid_dofs`).
    pub rigid_vel: Vec<f64>,
}

/// Reusable scratch buffers for [`step_coupled_flex_rigid_into`].
#[derive(Clone, Debug, Default)]
pub struct CoupledFlexRigidWorkspace {
    flex_forces: Vec<[f64; 3]>,
    qfrc_contact: Vec<f64>,
    rhs: Vec<f64>,
    acc: Vec<f64>,
    pcg_dim: usize,
    pcg_ws: HybridPcgWorkspace,
}

impl CoupledFlexRigidWorkspace {
    /// Allocate workspace sized for `n_flex_nodes` deformable nodes and `n_rigid_dofs` rigid DOFs.
    #[must_use]
    pub fn new(n_flex_nodes: usize, n_rigid_dofs: usize) -> Self {
        let total = 3 * n_flex_nodes + n_rigid_dofs;
        Self {
            flex_forces: vec![[0.0; 3]; n_flex_nodes],
            qfrc_contact: vec![0.0; total],
            rhs: vec![0.0; total],
            acc: vec![0.0; total],
            pcg_dim: total,
            pcg_ws: HybridPcgWorkspace::with_len(total),
        }
    }

    fn ensure_sized(&mut self, n_flex_nodes: usize, total_dofs: usize) {
        if self.flex_forces.len() != n_flex_nodes {
            self.flex_forces.resize(n_flex_nodes, [0.0; 3]);
        }
        if self.qfrc_contact.len() != total_dofs {
            self.qfrc_contact.resize(total_dofs, 0.0);
        }
        if self.rhs.len() != total_dofs {
            self.rhs.resize(total_dofs, 0.0);
        }
        if self.acc.len() != total_dofs {
            self.acc.resize(total_dofs, 0.0);
        }
        if self.pcg_dim != total_dofs {
            self.pcg_dim = total_dofs;
            self.pcg_ws = HybridPcgWorkspace::with_len(total_dofs);
        }
    }
}

/// Receipt emitted by [`step_coupled_flex_rigid_into`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoupledFlexRigidStepReceipt {
    /// Elastic evaluation receipt at the start of the step.
    pub elastic_before: EdgeTetEvalReceipt,
    /// Elastic evaluation receipt at the end of the step.
    pub elastic_after: EdgeTetEvalReceipt,
    /// Metric-carried contact assembly receipt.
    pub contact: FlexContactAssemblyReceipt,
    /// Hybrid preconditioner factorization receipt.
    pub precond: HybridPrecondReceipt,
    /// PCG linear solve convergence report.
    pub pcg: HybridPcgReport,
    /// Total kinetic energy `0.5 vᵀ M v` before the step `[J]`.
    pub kinetic_energy_before_j: f64,
    /// Total kinetic energy `0.5 vᵀ M v` after the step `[J]`.
    pub kinetic_energy_after_j: f64,
    /// Sum of active normal contact forces across all contacts `[N]`.
    pub total_normal_force_n: f64,
    /// Maximum absolute AL complementarity residual across all contacts `[m]`.
    pub max_al_residual_m: f64,
}

/// Advance a coupled deformable (`EdgeTetMesh`) + rigid-block (`RigidBlockSpec`) system by
/// one implicit backward-Euler step `dt_s > 0` with metric-carried K6 passive contacts and
/// H2 hybrid rigid-block + 3×3 deformable PCG preconditioning.
///
/// Global DOF ordering is `[flex_node_0 (3), ..., flex_node_{N-1} (3), rigid_block_0, ...]`.
/// Callers supply `contacts` referencing these global DOFs (e.g. built via
/// [`cage_point_contact_side`] for `FlexInterpCage` embedded surfaces and
/// [`FlexContactSide::RigidPoint`] for coupled rigid bodies).
///
/// # Errors
/// Refuses invalid timesteps, malformed rigid blocks, out-of-range contact DOFs, non-finite
/// states, or non-SPD metrics.
#[allow(clippy::too_many_arguments)]
pub fn step_coupled_flex_rigid_into(
    mesh: &EdgeTetMesh,
    node_masses: &[f64],
    pinned_nodes: Option<&[bool]>,
    plastic: Option<&EdgeTetPlasticState>,
    rigid_blocks: &[RigidBlockSpec],
    flex_ext_forces: Option<&[[f64; 3]]>,
    rigid_ext_forces: Option<&[f64]>,
    contacts: &[FlexPassiveContactSpec],
    dt_s: f64,
    config: CoupledFlexRigidConfig,
    state: &mut CoupledFlexRigidState,
    ws: &mut CoupledFlexRigidWorkspace,
    contact_evals_out: Option<&mut Vec<FlexPassiveContactEval>>,
) -> Result<CoupledFlexRigidStepReceipt, FlexContactStepError> {
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return Err(FlexContactStepError::InvalidParameter {
            field: "dt_s",
            value: dt_s,
        });
    }
    config.contact.validate()?;
    for axis in 0..3 {
        if !config.gravity_m_s2[axis].is_finite() {
            return Err(FlexContactStepError::NonFinite {
                field: "config.gravity_m_s2",
                index: axis,
            });
        }
    }

    let n_flex = state.flex_pos.len();
    if n_flex == 0 {
        return Err(FlexContactStepError::InvalidConfiguration {
            reason: "flex_pos must be non-empty",
        });
    }
    if state.flex_vel.len() != n_flex {
        return Err(FlexContactStepError::LengthMismatch {
            field: "state.flex_vel",
            expected: n_flex,
            actual: state.flex_vel.len(),
        });
    }
    if node_masses.len() != n_flex {
        return Err(FlexContactStepError::LengthMismatch {
            field: "node_masses",
            expected: n_flex,
            actual: node_masses.len(),
        });
    }
    if let Some(pinned) = pinned_nodes {
        if pinned.len() != n_flex {
            return Err(FlexContactStepError::LengthMismatch {
                field: "pinned_nodes",
                expected: n_flex,
                actual: pinned.len(),
            });
        }
    }
    if let Some(fext) = flex_ext_forces {
        if fext.len() != n_flex {
            return Err(FlexContactStepError::LengthMismatch {
                field: "flex_ext_forces",
                expected: n_flex,
                actual: fext.len(),
            });
        }
    }
    for (i, &m) in node_masses.iter().enumerate() {
        if !m.is_finite() || m <= 0.0 {
            return Err(FlexContactStepError::InvalidParameter {
                field: "node_masses",
                value: m,
            });
        }
        let p = state.flex_pos[i];
        let v = state.flex_vel[i];
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            return Err(FlexContactStepError::NonFinite {
                field: "state.flex_pos",
                index: i,
            });
        }
        if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
            return Err(FlexContactStepError::NonFinite {
                field: "state.flex_vel",
                index: i,
            });
        }
    }

    let mut n_rigid_dofs = 0usize;
    for blk in rigid_blocks {
        blk.validate()?;
        n_rigid_dofs += blk.dof_count;
    }
    if state.rigid_pos.len() != n_rigid_dofs {
        return Err(FlexContactStepError::LengthMismatch {
            field: "state.rigid_pos",
            expected: n_rigid_dofs,
            actual: state.rigid_pos.len(),
        });
    }
    if state.rigid_vel.len() != n_rigid_dofs {
        return Err(FlexContactStepError::LengthMismatch {
            field: "state.rigid_vel",
            expected: n_rigid_dofs,
            actual: state.rigid_vel.len(),
        });
    }
    if let Some(rext) = rigid_ext_forces {
        if rext.len() != n_rigid_dofs {
            return Err(FlexContactStepError::LengthMismatch {
                field: "rigid_ext_forces",
                expected: n_rigid_dofs,
                actual: rext.len(),
            });
        }
    }
    for (i, (&q, &v)) in state
        .rigid_pos
        .iter()
        .zip(state.rigid_vel.iter())
        .enumerate()
    {
        if !q.is_finite() {
            return Err(FlexContactStepError::NonFinite {
                field: "state.rigid_pos",
                index: i,
            });
        }
        if !v.is_finite() {
            return Err(FlexContactStepError::NonFinite {
                field: "state.rigid_vel",
                index: i,
            });
        }
    }

    let flex_dofs = 3 * n_flex;
    let total_dofs = flex_dofs + n_rigid_dofs;
    ws.ensure_sized(n_flex, total_dofs);

    // Zero velocities of pinned nodes upfront so kinetic energy & shifts stay consistent.
    if let Some(pinned) = pinned_nodes {
        for (i, &is_pinned) in pinned.iter().enumerate() {
            if is_pinned {
                state.flex_vel[i] = [0.0; 3];
            }
        }
    }

    let kinetic_energy_before_j = compute_kinetic_energy(
        node_masses,
        &state.flex_vel,
        rigid_blocks,
        &state.rigid_vel,
    );

    // 1. Evaluate elastic + Kharevych Rayleigh damping forces on deformable mesh.
    let elastic_before = mesh.evaluate_with_plastic_into(
        &state.flex_pos,
        Some(&state.flex_vel),
        plastic,
        dt_s,
        &mut ws.flex_forces,
    )?;

    // 2. Initialize RHS with external + gravity + elastic + damping forces.
    ws.rhs.fill(0.0);
    for i in 0..n_flex {
        let m = node_masses[i];
        let ext = flex_ext_forces.map_or([0.0; 3], |f| f[i]);
        for axis in 0..3 {
            ws.rhs[3 * i + axis] =
                ws.flex_forces[i][axis] + m * config.gravity_m_s2[axis] + ext[axis];
        }
    }
    // Rigid external forces and explicit rigid linear damping `-D_rigid * v_rigid`.
    let mut rigid_off = flex_dofs;
    for blk in rigid_blocks {
        let d = blk.dof_count;
        let local_off = rigid_off - flex_dofs;
        for r in 0..d {
            let mut f_r = rigid_ext_forces.map_or(0.0, |f| f[local_off + r]);
            if !blk.damping_matrix.is_empty() {
                for c in 0..d {
                    f_r -= blk.damping_matrix[r * d + c] * state.rigid_vel[local_off + c];
                }
            }
            ws.rhs[rigid_off + r] = f_r;
        }
        rigid_off += d;
    }

    // 3. Assemble SPD metric A = M + h (D_flex + D_rigid) + h^2 K_flex + ΔM_contact.
    let mut entries: BTreeMap<(usize, usize), f64> = BTreeMap::new();

    // 3a. Deformable lumped mass diagonal M_flex.
    for (i, &m) in node_masses.iter().enumerate() {
        for axis in 0..3 {
            let d = 3 * i + axis;
            entries.insert((d, d), m);
        }
    }

    // 3b. Rigid-block dense mass & damping: M_rigid + h D_rigid.
    let mut rigid_ranges = Vec::with_capacity(rigid_blocks.len());
    let mut r_start = flex_dofs;
    for blk in rigid_blocks {
        let d = blk.dof_count;
        rigid_ranges.push(r_start..(r_start + d));
        for r in 0..d {
            for c in 0..d {
                let mut val = blk.mass_matrix[r * d + c];
                if !blk.damping_matrix.is_empty() {
                    val += dt_s * blk.damping_matrix[r * d + c];
                }
                if val != 0.0 {
                    *entries.entry((r_start + r, r_start + c)).or_insert(0.0) += val;
                }
            }
        }
        r_start += d;
    }

    // 3c. Deformable SPD elastic tangent & Rayleigh damping:
    //     LHS += (h * beta_d + h^2) K_mat + h^2 K_geom^+,
    //     RHS += -h * (K_mat + K_geom^+) * v_flex.
    let beta_d = mesh.material().damping;
    let h2 = dt_s * dt_s;
    accumulate_edge_tet_metric_entries(
        mesh,
        &state.flex_pos,
        Some(&state.flex_vel),
        dt_s * beta_d + h2,
        h2,
        -dt_s,
        &mut entries,
        &mut ws.rhs,
    )?;

    // 3d. Metric-carried K6 passive contacts: ΔM_contact + explicit contact forces +
    //     backward-Euler normal contact shift `-h k_active (n · v_rel) n`.
    ws.qfrc_contact.fill(0.0);
    let mut local_evals = Vec::with_capacity(contacts.len());
    let (contact_csr, contact_receipt) = assemble_flex_passive_contact_metric_and_rhs(
        total_dofs,
        contacts,
        dt_s,
        config.contact,
        &mut ws.qfrc_contact,
        Some(&mut local_evals),
    )?;
    for d in 0..total_dofs {
        ws.rhs[d] += ws.qfrc_contact[d];
    }

    let mut total_normal_force_n = 0.0_f64;
    let mut max_al_residual_m = 0.0_f64;
    let mut stencil = Vec::new();
    for (spec, ev) in contacts.iter().zip(local_evals.iter()) {
        if ev.active {
            total_normal_force_n += ev.normal_force_n;
        }
        let res_abs = ev.residual_m.abs();
        if res_abs > max_al_residual_m {
            max_al_residual_m = res_abs;
        }
        // Apply exact backward-Euler normal stiffness shift `-h * k * (n · v_rel) * n`
        // for active contacts so end-of-step normal force evaluates at `g_{n+1} = g_n + h (n · v_{n+1})`.
        if ev.active && ev.stiffness_k > 0.0 {
            let n = spec.normal;
            let n_norm = det::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
            if n_norm > 0.0 {
                let nu = [n[0] / n_norm, n[1] / n_norm, n[2] / n_norm];
                let vn = spec.rel_vel_m_s[0] * nu[0]
                    + spec.rel_vel_m_s[1] * nu[1]
                    + spec.rel_vel_m_s[2] * nu[2];
                let shift_mag = -dt_s * ev.stiffness_k * vn;
                let shift_vec = [shift_mag * nu[0], shift_mag * nu[1], shift_mag * nu[2]];
                stencil.clear();
                push_side_stencil(&spec.side_a, -1.0, &mut stencil);
                push_side_stencil(&spec.side_b, 1.0, &mut stencil);
                for &(dof_start, s_p) in &stencil {
                    ws.rhs[dof_start] += s_p * shift_vec[0];
                    ws.rhs[dof_start + 1] += s_p * shift_vec[1];
                    ws.rhs[dof_start + 2] += s_p * shift_vec[2];
                }
            }
        }
    }

    // Merge contact CSR entries into global symmetric SPD metric map.
    for r in 0..contact_csr.nrows() {
        let (cols, vals) = contact_csr.row(r);
        for (&c, &v) in cols.iter().zip(vals.iter()) {
            if v != 0.0 {
                *entries.entry((r, c)).or_insert(0.0) += v;
            }
        }
    }

    // 3e. Apply Dirichlet pinned-node boundary conditions symmetrically (zero row/col, diag = 1, rhs = 0).
    if let Some(pinned) = pinned_nodes {
        let any_pinned = pinned.iter().any(|&p| p);
        if any_pinned {
            entries.retain(|&(r, c), _| {
                let r_pin = r < flex_dofs && pinned[r / 3];
                let c_pin = c < flex_dofs && pinned[c / 3];
                !r_pin && !c_pin
            });
            for (i, &is_pinned) in pinned.iter().enumerate() {
                if is_pinned {
                    for axis in 0..3 {
                        let d = 3 * i + axis;
                        entries.insert((d, d), 1.0);
                        ws.rhs[d] = 0.0;
                    }
                }
            }
        }
    }

    let (row_ptr, col_idx, values) = btreemap_to_raw_csr(total_dofs, &entries);
    let raw_csr = RawCsrView {
        nrows: total_dofs,
        ncols: total_dofs,
        row_ptr: &row_ptr,
        col_idx: &col_idx,
        values: &values,
    };

    // 4. Factor H2 hybrid rigid-block + 3x3 flex preconditioner and solve via PCG.
    let deformable_triples: Vec<usize> = if config.enable_deformable_3x3_precond {
        (0..n_flex).map(|i| 3 * i).collect()
    } else {
        Vec::new()
    };
    let partition = DofPartition {
        rigid_blocks: rigid_ranges,
        deformable_triples,
    };
    let precond = HybridRigidBlockPrecond::from_raw_csr(raw_csr, &partition, config.precond)?;
    let precond_receipt = precond.receipt();
    ws.acc.fill(0.0);
    let pcg_report = pcg_hybrid_rigid_block(
        raw_csr,
        &precond,
        &ws.rhs,
        &mut ws.acc,
        config.pcg_rel_tol,
        config.pcg_max_iters,
        &mut ws.pcg_ws,
    )?;

    // 5. Symplectic / backward-Euler velocity and position update.
    for i in 0..n_flex {
        if pinned_nodes.is_some_and(|p| p[i]) {
            state.flex_vel[i] = [0.0; 3];
            continue;
        }
        for axis in 0..3 {
            let v_next = state.flex_vel[i][axis] + dt_s * ws.acc[3 * i + axis];
            state.flex_vel[i][axis] = v_next;
            state.flex_pos[i][axis] += dt_s * v_next;
        }
    }
    for d in 0..n_rigid_dofs {
        let v_next = state.rigid_vel[d] + dt_s * ws.acc[flex_dofs + d];
        state.rigid_vel[d] = v_next;
        state.rigid_pos[d] += dt_s * v_next;
    }

    let kinetic_energy_after_j = compute_kinetic_energy(
        node_masses,
        &state.flex_vel,
        rigid_blocks,
        &state.rigid_vel,
    );
    let elastic_after = mesh.evaluate_with_plastic_into(
        &state.flex_pos,
        None,
        plastic,
        0.0,
        &mut ws.flex_forces,
    )?;

    if let Some(out) = contact_evals_out {
        *out = local_evals;
    }

    Ok(CoupledFlexRigidStepReceipt {
        elastic_before,
        elastic_after,
        contact: contact_receipt,
        precond: precond_receipt,
        pcg: pcg_report,
        kinetic_energy_before_j,
        kinetic_energy_after_j,
        total_normal_force_n,
        max_al_residual_m,
    })
}

fn push_side_stencil(side: &FlexContactSide, sign: f64, out: &mut Vec<(usize, f64)>) {
    match side {
        FlexContactSide::Static => {}
        FlexContactSide::RigidPoint { dof_start, .. } => out.push((*dof_start, sign)),
        FlexContactSide::StandardFlex { nodes, .. }
        | FlexContactSide::InterpolatedFlex { nodes, .. } => {
            for node in nodes {
                if node.weight != 0.0 {
                    out.push((node.dof_start, sign * node.weight));
                }
            }
        }
    }
}

fn compute_kinetic_energy(
    node_masses: &[f64],
    flex_vel: &[[f64; 3]],
    rigid_blocks: &[RigidBlockSpec],
    rigid_vel: &[f64],
) -> f64 {
    let mut ke = 0.0_f64;
    for (&m, v) in node_masses.iter().zip(flex_vel.iter()) {
        ke += 0.5 * m * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    }
    let mut off = 0usize;
    for blk in rigid_blocks {
        let d = blk.dof_count;
        for r in 0..d {
            let mut mv = 0.0_f64;
            for c in 0..d {
                mv += blk.mass_matrix[r * d + c] * rigid_vel[off + c];
            }
            ke += 0.5 * rigid_vel[off + r] * mv;
        }
        off += d;
    }
    ke
}

/// Kinematic DOF parameterization for compiling a 3D regular-grid `<flexcomp>` solid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FlexCompGridDof {
    /// Full lattice (`cell_counts = [nx - 1, ny - 1, nz - 1]`, order 1).
    #[default]
    Full,
    /// Coarse trilinear cage (`order = 1`, `cell_counts = cellcount.unwrap_or([1, 1, 1])`).
    Trilinear,
    /// Coarse triquadratic cage (`order = 2`, `cell_counts = cellcount.unwrap_or([1, 1, 1])`).
    Quadratic,
}

/// Pin selector specifying fixed Dirichlet nodes on a compiled 3D grid solid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlexCompPinSelector {
    /// Pin one linear node index.
    Id(usize),
    /// Pin inclusive linear node index range `[start, end]`.
    Range(usize, usize),
    /// Pin one 3D lattice coordinate `[ix, iy, iz]`.
    Grid([usize; 3]),
    /// Pin inclusive 3D lattice coordinate box `[i0, j0, k0]..=[i1, j1, k1]`.
    GridRange([usize; 3], [usize; 3]),
}

/// Pure-physics specification for compiling a 3D regular-grid `<flexcomp>` deformable solid
/// into an executable K5 + K3 + K6 + H2 coupled implicit stepper.
#[derive(Clone, Debug, PartialEq)]
pub struct FlexCompGridSpec {
    /// Procedural vertex counts `[nx, ny, nz]` (each `>= 2`).
    pub count: [usize; 3],
    /// Optional coarse cell counts `[cx, cy, cz]` for `Trilinear`/`Quadratic` DOFs.
    pub cellcount: Option<[usize; 3]>,
    /// Grid spacing `[dx, dy, dz]` `[m]` (each `> 0`).
    pub spacing_m: [f64; 3],
    /// World-frame center position `[m]`.
    pub pos_m: [f64; 3],
    /// World-frame orientation unit quaternion `[w, x, y, z]`.
    pub quat_wxyz: [f64; 4],
    /// Total solid mass `[kg]` (`> 0`); lumped nodal masses sum identically to this value.
    pub total_mass_kg: f64,
    /// Node contact capsule/sphere radius `[m]` (`>= 0`).
    pub contact_radius_m: f64,
    /// Additional contact activation margin `[m]` (`>= 0`).
    pub contact_margin_m: f64,
    /// Sliding Coulomb friction coefficient (`>= 0`).
    pub friction_coeff: f64,
    /// Kinematic DOF parameterization (`Full`, `Trilinear`, `Quadratic`).
    pub dof: FlexCompGridDof,
    /// Isotropic linear/hyperelastic continuum material parameters (`E`, `nu`, Rayleigh damping).
    pub material: EdgeHyperMaterial,
    /// Tetrahedral constitutive model (`StableNeoHookean` default).
    pub constitutive: EdgeTetConstitutive,
    /// Gravity acceleration vector `[m/s²]`.
    pub gravity_m_s2: [f64; 3],
    /// K6 metric-carried contact stiffness/AL configuration.
    pub contact_config: FlexPassiveContactConfig,
    /// Dirichlet pin selectors.
    pub pins: Vec<FlexCompPinSelector>,
}

impl Default for FlexCompGridSpec {
    fn default() -> Self {
        Self {
            count: [3, 3, 3],
            cellcount: None,
            spacing_m: [0.05, 0.05, 0.05],
            pos_m: [0.0, 0.0, 0.0],
            quat_wxyz: [1.0, 0.0, 0.0, 0.0],
            total_mass_kg: 1.0,
            contact_radius_m: 0.005,
            contact_margin_m: 0.0,
            friction_coeff: 0.6,
            dof: FlexCompGridDof::Full,
            material: EdgeHyperMaterial {
                young_modulus: 2.0e5,
                poisson_ratio: 0.3,
                damping: 0.02,
            },
            constitutive: EdgeTetConstitutive::StableNeoHookean,
            gravity_m_s2: [0.0, 0.0, -9.81],
            contact_config: FlexPassiveContactConfig::default(),
            pins: Vec::new(),
        }
    }
}

/// Ready-to-step 3D deformable solid compiled from a [`FlexCompGridSpec`] (or MJCF `<flexcomp>`).
#[derive(Clone, Debug)]
pub struct CompiledFlexCompSolid {
    /// Coarse/full Lagrange solid interpolation cage in local centered coordinates.
    pub cage: FlexInterpCage,
    /// Rest lattice node positions in local centered coordinates `[m]`.
    pub local_rest_nodes: Vec<[f64; 3]>,
    /// Rest lattice node positions transformed by `(pos_m, quat_wxyz)` into world coordinates `[m]`.
    pub world_rest_nodes: Vec<[f64; 3]>,
    /// Watertight alternating-parity 5-tet-per-hex hyperelastic tetrahedral mesh.
    pub mesh: EdgeTetMesh,
    /// Exact lumped nodal masses `[kg]` whose sum equals `spec.total_mass_kg`.
    pub node_masses: Vec<f64>,
    /// Per-node Dirichlet pin mask (`true` = fixed in world frame).
    pub pinned: Vec<bool>,
    /// Node contact collision radius `[m]`.
    pub contact_radius_m: f64,
    /// Contact activation margin `[m]`.
    pub contact_margin_m: f64,
    /// Sliding Coulomb friction coefficient.
    pub friction_coeff: f64,
    /// Per-node persistent augmented-Lagrangian ground-contact multipliers `[N]`.
    pub ground_al_multipliers_n: Vec<f64>,
    /// Live deformable (+ optional rigid) state.
    pub state: CoupledFlexRigidState,
    /// Per-tet plastic state (elastic when yield is inactive).
    pub plastic: EdgeTetPlasticState,
    /// Implicit solver + gravity + contact configuration.
    pub config: CoupledFlexRigidConfig,
    /// Reusable solver scratch workspace.
    pub workspace: CoupledFlexRigidWorkspace,
}

fn rotate_vec3_unit_quat(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let [w, qx, qy, qz] = q;
    let tx = 2.0 * (qy * v[2] - qz * v[1]);
    let ty = 2.0 * (qz * v[0] - qx * v[2]);
    let tz = 2.0 * (qx * v[1] - qy * v[0]);
    [
        v[0] + w * tx + (qy * tz - qz * ty),
        v[1] + w * ty + (qz * tx - qx * tz),
        v[2] + w * tz + (qx * ty - qy * tx),
    ]
}

/// Compile a 3D regular-grid [`FlexCompGridSpec`] into an executable [`CompiledFlexCompSolid`]
/// wired directly to K5 (`FlexInterpCage`), K3 (`EdgeTetMesh`), K6 (`flex_passive_contact`),
/// and H2 (`HybridRigidBlockPrecond`).
///
/// Matches MuJoCo `user_flexcomp.cc` grid centering (`[-L/2, +L/2]`), `GridID` ordering
/// (`ix * ny * nz + iy * nz + iz`), and `cellcount` defaulting (`[1, 1, 1]` when omitted
/// for `Trilinear`/`Quadratic` DOFs).
///
/// # Errors
/// Refuses degenerate counts/spacings, non-positive mass, zero-norm quaternions,
/// invalid material/contact parameters, or out-of-range pin selectors.
pub fn compile_flexcomp_grid_solid(
    spec: &FlexCompGridSpec,
) -> Result<CompiledFlexCompSolid, FlexContactStepError> {
    spec.contact_config.validate()?;
    for axis in 0..3 {
        if spec.count[axis] < 2 {
            return Err(FlexContactStepError::InvalidConfiguration {
                reason: "3D grid flexcomp requires count >= 2 on every axis",
            });
        }
        if !spec.spacing_m[axis].is_finite() || spec.spacing_m[axis] <= 0.0 {
            return Err(FlexContactStepError::InvalidParameter {
                field: "spacing_m",
                value: spec.spacing_m[axis],
            });
        }
        if !spec.pos_m[axis].is_finite() {
            return Err(FlexContactStepError::NonFinite {
                field: "pos_m",
                index: axis,
            });
        }
        if !spec.gravity_m_s2[axis].is_finite() {
            return Err(FlexContactStepError::NonFinite {
                field: "gravity_m_s2",
                index: axis,
            });
        }
    }
    if !spec.total_mass_kg.is_finite() || spec.total_mass_kg <= 0.0 {
        return Err(FlexContactStepError::InvalidParameter {
            field: "total_mass_kg",
            value: spec.total_mass_kg,
        });
    }
    if !spec.contact_radius_m.is_finite() || spec.contact_radius_m < 0.0 {
        return Err(FlexContactStepError::InvalidParameter {
            field: "contact_radius_m",
            value: spec.contact_radius_m,
        });
    }
    if !spec.contact_margin_m.is_finite() || spec.contact_margin_m < 0.0 {
        return Err(FlexContactStepError::InvalidParameter {
            field: "contact_margin_m",
            value: spec.contact_margin_m,
        });
    }
    if !spec.friction_coeff.is_finite() || spec.friction_coeff < 0.0 {
        return Err(FlexContactStepError::InvalidParameter {
            field: "friction_coeff",
            value: spec.friction_coeff,
        });
    }
    for (i, &c) in spec.quat_wxyz.iter().enumerate() {
        if !c.is_finite() {
            return Err(FlexContactStepError::NonFinite {
                field: "quat_wxyz",
                index: i,
            });
        }
    }
    let q_norm2 = spec.quat_wxyz[0] * spec.quat_wxyz[0]
        + spec.quat_wxyz[1] * spec.quat_wxyz[1]
        + spec.quat_wxyz[2] * spec.quat_wxyz[2]
        + spec.quat_wxyz[3] * spec.quat_wxyz[3];
    if q_norm2 <= 1.0e-24 {
        return Err(FlexContactStepError::InvalidConfiguration {
            reason: "quat_wxyz must have non-zero norm",
        });
    }
    let q_inv = 1.0 / det::sqrt(q_norm2);
    let quat = [
        spec.quat_wxyz[0] * q_inv,
        spec.quat_wxyz[1] * q_inv,
        spec.quat_wxyz[2] * q_inv,
        spec.quat_wxyz[3] * q_inv,
    ];

    let half_extents = [
        0.5 * ((spec.count[0] - 1) as f64) * spec.spacing_m[0],
        0.5 * ((spec.count[1] - 1) as f64) * spec.spacing_m[1],
        0.5 * ((spec.count[2] - 1) as f64) * spec.spacing_m[2],
    ];
    let bbox_min = [-half_extents[0], -half_extents[1], -half_extents[2]];
    let bbox_max = half_extents;

    let (mode, cell_counts) = match spec.dof {
        FlexCompGridDof::Full => (
            FlexInterpMode::Solid { order: 1 },
            [spec.count[0] - 1, spec.count[1] - 1, spec.count[2] - 1],
        ),
        FlexCompGridDof::Trilinear => (
            FlexInterpMode::Solid { order: 1 },
            spec.cellcount.unwrap_or([1, 1, 1]),
        ),
        FlexCompGridDof::Quadratic => (
            FlexInterpMode::Solid { order: 2 },
            spec.cellcount.unwrap_or([1, 1, 1]),
        ),
    };

    // Build cage in local centered coordinates over the nominal grid corners.
    let cage_corners = [
        [bbox_min[0], bbox_min[1], bbox_min[2]],
        [bbox_max[0], bbox_max[1], bbox_max[2]],
    ];
    let cage = FlexInterpCage::new(mode, cell_counts, bbox_min, bbox_max, None, &cage_corners)?;

    // Build watertight 5-tet-per-hex mesh on the rotated & translated world-frame lattice nodes.
    let (local_rest_nodes, local_mesh) = hex_cage_to_tet_mesh(&cage, spec.material, spec.constitutive)?;
    let world_rest_nodes: Vec<[f64; 3]> = local_rest_nodes
        .iter()
        .map(|&p| {
            let r = rotate_vec3_unit_quat(quat, p);
            [
                r[0] + spec.pos_m[0],
                r[1] + spec.pos_m[1],
                r[2] + spec.pos_m[2],
            ]
        })
        .collect();
    let tets: Vec<[usize; 4]> = local_mesh.elements().iter().map(|e| e.verts).collect();
    let mesh = EdgeTetMesh::from_rest_mesh(&world_rest_nodes, &tets, spec.material, spec.constitutive)?;

    let total_vol: f64 = mesh
        .elements()
        .iter()
        .map(|e| e.signed_rest_volume.abs())
        .sum();
    if !total_vol.is_finite() || total_vol <= 0.0 {
        return Err(FlexContactStepError::InvalidConfiguration {
            reason: "compiled tetrahedral volume must be strictly positive",
        });
    }
    let density_kg_m3 = spec.total_mass_kg / total_vol;
    let n_nodes = world_rest_nodes.len();
    let node_masses = lumped_tet_masses(&mesh, n_nodes, density_kg_m3)?;

    // Resolve Dirichlet pins onto lattice node indices using MuJoCo GridID ordering.
    let [nx, ny, nz] = cage.node_dims();
    let grid_id = |ix: usize, iy: usize, iz: usize| -> usize { ix * ny * nz + iy * nz + iz };
    let mut pinned = vec![false; n_nodes];
    for &pin in &spec.pins {
        match pin {
            FlexCompPinSelector::Id(id) => {
                if id >= n_nodes {
                    return Err(FlexContactStepError::InvalidConfiguration {
                        reason: "pin id out of range for compiled lattice node count",
                    });
                }
                pinned[id] = true;
            }
            FlexCompPinSelector::Range(start, end) => {
                if start > end || end >= n_nodes {
                    return Err(FlexContactStepError::InvalidConfiguration {
                        reason: "pin range out of range for compiled lattice node count",
                    });
                }
                for slot in &mut pinned[start..=end] {
                    *slot = true;
                }
            }
            FlexCompPinSelector::Grid([ix, iy, iz]) => {
                if ix >= nx || iy >= ny || iz >= nz {
                    return Err(FlexContactStepError::InvalidConfiguration {
                        reason: "pin grid coordinate out of range for compiled lattice dims",
                    });
                }
                pinned[grid_id(ix, iy, iz)] = true;
            }
            FlexCompPinSelector::GridRange([i0, j0, k0], [i1, j1, k1]) => {
                if i0 > i1 || j0 > j1 || k0 > k1 || i1 >= nx || j1 >= ny || k1 >= nz {
                    return Err(FlexContactStepError::InvalidConfiguration {
                        reason: "pin gridrange out of range for compiled lattice dims",
                    });
                }
                for ix in i0..=i1 {
                    for iy in j0..=j1 {
                        for iz in k0..=k1 {
                            pinned[grid_id(ix, iy, iz)] = true;
                        }
                    }
                }
            }
        }
    }

    let state = CoupledFlexRigidState {
        flex_pos: world_rest_nodes.clone(),
        flex_vel: vec![[0.0; 3]; n_nodes],
        rigid_pos: Vec::new(),
        rigid_vel: Vec::new(),
    };
    let plastic = EdgeTetPlasticState::zero_for(&mesh);
    let config = CoupledFlexRigidConfig {
        gravity_m_s2: spec.gravity_m_s2,
        contact: spec.contact_config,
        ..CoupledFlexRigidConfig::default()
    };
    let workspace = CoupledFlexRigidWorkspace::new(n_nodes, 0);

    Ok(CompiledFlexCompSolid {
        cage,
        local_rest_nodes,
        world_rest_nodes,
        mesh,
        node_masses,
        pinned,
        contact_radius_m: spec.contact_radius_m,
        contact_margin_m: spec.contact_margin_m,
        friction_coeff: spec.friction_coeff,
        ground_al_multipliers_n: vec![0.0; n_nodes],
        state,
        plastic,
        config,
        workspace,
    })
}

impl CompiledFlexCompSolid {
    /// Total lumped mass `[kg]` across all lattice nodes.
    #[must_use]
    pub fn total_mass_kg(&self) -> f64 {
        self.node_masses.iter().sum()
    }

    /// Current mass-weighted center of mass in world coordinates `[m]`.
    #[must_use]
    pub fn center_of_mass_m(&self) -> [f64; 3] {
        let mut m_sum = 0.0_f64;
        let mut com = [0.0_f64; 3];
        for (&m, p) in self.node_masses.iter().zip(self.state.flex_pos.iter()) {
            m_sum += m;
            com[0] += m * p[0];
            com[1] += m * p[1];
            com[2] += m * p[2];
        }
        if m_sum > 0.0 {
            [com[0] / m_sum, com[1] / m_sum, com[2] / m_sum]
        } else {
            [0.0; 3]
        }
    }

    /// Advance the compiled deformable solid by `dt_s` under caller-provided K6 passive contacts.
    ///
    /// # Errors
    /// Propagates any validation or solver refusal from [`step_coupled_flex_rigid_into`].
    pub fn step_with_contacts(
        &mut self,
        dt_s: f64,
        contacts: &[FlexPassiveContactSpec],
        flex_ext_forces: Option<&[[f64; 3]]>,
    ) -> Result<CoupledFlexRigidStepReceipt, FlexContactStepError> {
        step_coupled_flex_rigid_into(
            &self.mesh,
            &self.node_masses,
            Some(&self.pinned),
            Some(&mut self.plastic),
            &[],
            flex_ext_forces,
            None,
            contacts,
            dt_s,
            self.config,
            &mut self.state,
            &mut self.workspace,
            None,
        )
    }

    /// Advance the compiled deformable solid by `dt_s` over a horizontal rigid ground plane
    /// `z = plane_z_m` (normal `+z`), automatically generating K6 metric-carried AL normal
    /// + lagged Coulomb friction contacts for every unpinned node within `contact_radius_m + contact_margin_m`.
    ///
    /// Persistent augmented-Lagrangian normal multipliers are updated after each step so
    /// resting weight equilibrium converges with zero steady-state penetration drift.
    ///
    /// # Errors
    /// Refuses non-finite `plane_z_m` or invalid `dt_s` / solver inputs.
    pub fn step_with_ground_plane(
        &mut self,
        dt_s: f64,
        plane_z_m: f64,
        flex_ext_forces: Option<&[[f64; 3]]>,
    ) -> Result<CoupledFlexRigidStepReceipt, FlexContactStepError> {
        if !plane_z_m.is_finite() {
            return Err(FlexContactStepError::InvalidParameter {
                field: "plane_z_m",
                value: plane_z_m,
            });
        }
        let n_nodes = self.state.flex_pos.len();
        let mut n_dyn = 0usize;
        let mut total_dyn_mass = 0.0_f64;
        let mut active_indices = Vec::new();
        for i in 0..n_nodes {
            if self.pinned[i] {
                self.ground_al_multipliers_n[i] = 0.0;
                continue;
            }
            n_dyn += 1;
            total_dyn_mass += self.node_masses[i];
            let gap_m = (self.state.flex_pos[i][2] - self.contact_radius_m) - plane_z_m;
            if gap_m <= self.contact_margin_m || self.ground_al_multipliers_n[i] > 0.0 {
                active_indices.push(i);
            } else {
                self.ground_al_multipliers_n[i] = 0.0;
            }
        }
        let mult = active_indices.len().max(1);
        let quad_w = if n_dyn > 0 { 1.0 / (n_dyn as f64) } else { 1.0 };
        let mut contacts = Vec::with_capacity(active_indices.len());
        for &i in &active_indices {
            let gap_m = (self.state.flex_pos[i][2] - self.contact_radius_m) - plane_z_m;
            contacts.push(FlexPassiveContactSpec {
                side_a: FlexContactSide::Static,
                side_b: FlexContactSide::StandardFlex {
                    nodes: vec![WeightedNode3 {
                        dof_start: 3 * i,
                        weight: 1.0,
                        mass_kg: self.node_masses[i],
                    }],
                    dynamic_mass_total_kg: total_dyn_mass,
                    quadrature_weight: quad_w,
                },
                normal: [0.0, 0.0, 1.0],
                gap_m,
                rel_vel_m_s: self.state.flex_vel[i],
                lambda_n: self.ground_al_multipliers_n[i],
                friction_mu: self.friction_coeff,
                pair_multiplicity: mult,
            });
        }
        let mut evals = Vec::with_capacity(contacts.len());
        let receipt = step_coupled_flex_rigid_into(
            &self.mesh,
            &self.node_masses,
            Some(&self.pinned),
            Some(&mut self.plastic),
            &[],
            flex_ext_forces,
            None,
            &contacts,
            dt_s,
            self.config,
            &mut self.state,
            &mut self.workspace,
            Some(&mut evals),
        )?;
        // Under-relaxed Uzawa dual update (alpha = 0.25) preserves the exact complementarity
        // fixed point (g* = 0, lambda* = support load) while preventing single-step impact overshoot.
        const AL_DUAL_RELAXATION: f64 = 0.25;
        for (&node_idx, ev) in active_indices.iter().zip(evals.iter()) {
            let gap_post = (self.state.flex_pos[node_idx][2] - self.contact_radius_m) - plane_z_m;
            self.ground_al_multipliers_n[node_idx] = flex_contact_al_multiplier_update(
                AL_DUAL_RELAXATION * ev.stiffness_k,
                gap_post,
                self.ground_al_multipliers_n[node_idx],
            );
        }
        Ok(receipt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flex_interp::FlexInterpMode;
    use fs_contact::flex_passive_contact::{
        FlexPassiveContactSpec, flex_contact_al_multiplier_update,
    };

    #[test]
    fn edge_tet_spd_tangent_matches_fd_for_stvk_and_snh_and_stays_psd_when_inverted() {
        let rest = [
            [0.0, 0.0, 0.0],
            [0.20, 0.01, -0.02],
            [0.03, 0.22, 0.01],
            [-0.01, 0.02, 0.19],
        ];
        let mat = EdgeHyperMaterial {
            young_modulus: 2.5e5,
            poisson_ratio: 0.32,
            damping: 0.01,
        };
        let eps = 1.0e-7;

        for constitutive in [
            EdgeTetConstitutive::StVk,
            EdgeTetConstitutive::StableNeoHookean,
        ] {
            let mesh = EdgeTetMesh::from_rest_mesh(&rest, &[[0, 1, 2, 3]], mat, constitutive)
                .expect("build edge tet mesh");
            let k_csr = assemble_edge_tet_spd_tangent(&mesh, &rest).expect("assemble rest tangent");

            // Verify symmetry and exact central-FD match `K[:, j] == -(f(x + eps e_j) - f(x - eps e_j))/(2 eps)`.
            let mut f_plus = [[0.0; 3]; 4];
            let mut f_minus = [[0.0; 3]; 4];
            let mut max_err = 0.0_f64;
            let mut max_ref = 0.0_f64;
            for j in 0..12 {
                let mut xp = rest;
                let mut xm = rest;
                xp[j / 3][j % 3] += eps;
                xm[j / 3][j % 3] -= eps;
                mesh.evaluate_into(&xp, None, 0.0, &mut f_plus)
                    .expect("eval +");
                mesh.evaluate_into(&xm, None, 0.0, &mut f_minus)
                    .expect("eval -");
                for i in 0..12 {
                    let fd = -(f_plus[i / 3][i % 3] - f_minus[i / 3][i % 3]) / (2.0 * eps);
                    let ana = k_csr.get(i, j);
                    let ana_t = k_csr.get(j, i);
                    assert!(
                        (ana - ana_t).abs() <= 1.0e-10 * ana.abs().max(1.0),
                        "tangent must be symmetric at ({i},{j}): {ana} vs {ana_t}"
                    );
                    max_ref = max_ref.max(fd.abs());
                    max_err = max_err.max((ana - fd).abs());
                }
            }
            assert!(
                max_err <= 1.0e-6 * max_ref.max(1.0),
                "{constitutive:?}: rest SPD tangent vs FD error {max_err:e} (ref {max_ref:e})"
            );

            // Fully inverted tetrahedron (vertex 3 pushed across z=0 to -0.15): tangent must remain PSD!
            let mut inverted = rest;
            inverted[3][2] = -0.15;
            let k_inv =
                assemble_edge_tet_spd_tangent(&mesh, &inverted).expect("assemble inverted tangent");
            for trial in 0..16 {
                let mut v = [0.0_f64; 12];
                for k in 0..12 {
                    v[k] = ((trial * 7 + k * 13) % 11) as f64 - 5.0;
                }
                let mut kv = [0.0_f64; 12];
                for r in 0..12 {
                    let (cols, vals) = k_inv.row(r);
                    for (&c, &val) in cols.iter().zip(vals.iter()) {
                        kv[r] += val * v[c];
                    }
                }
                let quad: f64 = v.iter().zip(kv.iter()).map(|(a, b)| a * b).sum();
                assert!(
                    quad >= -1.0e-10,
                    "{constitutive:?}: inverted tet tangent must stay PSD, got v^T K v = {quad:e}"
                );
            }
        }
    }

    #[test]
    fn k5_k3_k6_h2_coarse_cage_sponge_drop_and_static_weight_equilibrium() {
        // 0.2 m x 0.2 m x 0.2 m elastomeric sponge represented by a 2x2x2 coarse trilinear
        // FlexInterpCage (27 nodes = 81 DOFs) embedding a 4x4x4 = 64-vertex fine mesh.
        let bmin = [0.0, 0.0, 0.0];
        let bmax = [0.2, 0.2, 0.2];
        let mut fine_rest = Vec::new();
        for ix in 0..4 {
            for iy in 0..4 {
                for iz in 0..4 {
                    fine_rest.push([
                        0.2 * (ix as f64) / 3.0,
                        0.2 * (iy as f64) / 3.0,
                        0.2 * (iz as f64) / 3.0,
                    ]);
                }
            }
        }
        let cage = FlexInterpCage::new(
            FlexInterpMode::Solid { order: 1 },
            [2, 2, 2],
            bmin,
            bmax,
            None,
            &fine_rest,
        )
        .expect("compile 2x2x2 coarse cage");
        assert_eq!(cage.total_node_count(), 27);
        assert_eq!(cage.vertex_count(), 64);

        let mat = EdgeHyperMaterial {
            young_modulus: 2.0e5,
            poisson_ratio: 0.30,
            damping: 0.025,
        };
        let (rest_nodes, mesh) =
            hex_cage_to_tet_mesh(&cage, mat, EdgeTetConstitutive::StableNeoHookean)
                .expect("5-tet-per-hex tessellation");
        assert_eq!(mesh.elements().len(), 8 * 5);

        let density = 1000.0; // kg/m^3 -> box volume 0.008 m^3 -> total mass 8.0 kg
        let masses = lumped_tet_masses(&mesh, rest_nodes.len(), density).expect("lumped masses");
        let total_mass: f64 = masses.iter().sum();
        assert!(
            (total_mass - 8.0).abs() < 1.0e-12,
            "lumped mass must match exact volume*density (8.0 kg), got {total_mass}"
        );

        // Start 5 mm above rigid ground plane z = 0 to verify free-flight guard first!
        let drop_height = 0.005;
        let g_z = -9.81;
        let mut state = CoupledFlexRigidState {
            flex_pos: rest_nodes
                .iter()
                .map(|p| [p[0], p[1], p[2] + drop_height])
                .collect(),
            flex_vel: vec![[0.0; 3]; rest_nodes.len()],
            rigid_pos: Vec::new(),
            rigid_vel: Vec::new(),
        };
        let mut ws = CoupledFlexRigidWorkspace::new(rest_nodes.len(), 0);
        let cfg = CoupledFlexRigidConfig {
            gravity_m_s2: [0.0, 0.0, g_z],
            ..CoupledFlexRigidConfig::default()
        };

        // Pre-identify the 16 bottom embedded vertices (iz == 0) and their K5 contact stencils.
        let bottom_verts: Vec<usize> = (0..fine_rest.len())
            .filter(|&v| fine_rest[v][2].abs() < 1.0e-12)
            .collect();
        assert_eq!(bottom_verts.len(), 16);
        let quad_w = 1.0 / (bottom_verts.len() as f64);
        let bottom_sides: Vec<FlexContactSide> = bottom_verts
            .iter()
            .map(|&v| cage_point_contact_side(&cage, fine_rest[v], &masses, None, 0, quad_w).unwrap())
            .collect();
        let mut lambdas = vec![0.0_f64; bottom_verts.len()];

        let mut fine_pos = vec![[0.0; 3]; fine_rest.len()];
        let mut fine_vel = vec![[0.0; 3]; fine_rest.len()];
        let mut evals = Vec::new();
        let dt = 0.002;

        // Step 0: pure free flight (all vertices at z >= +5 mm -> zero active contacts, exact free-fall!).
        cage.eval_vertices_from_lattice_into(&state.flex_pos, &mut fine_pos)
            .unwrap();
        cage.eval_vertices_from_lattice_into(&state.flex_vel, &mut fine_vel)
            .unwrap();
        let build_contacts = |fine_p: &[[f64; 3]], fine_v: &[[f64; 3]], lam: &[f64]| {
            bottom_verts
                .iter()
                .enumerate()
                .map(|(k, &vi)| FlexPassiveContactSpec {
                    side_a: FlexContactSide::Static,
                    side_b: bottom_sides[k].clone(),
                    normal: [0.0, 0.0, 1.0],
                    gap_m: fine_p[vi][2],
                    rel_vel_m_s: fine_v[vi],
                    lambda_n: lam[k],
                    friction_mu: 0.5,
                    pair_multiplicity: bottom_verts.len(),
                })
                .collect::<Vec<_>>()
        };

        let c0 = build_contacts(&fine_pos, &fine_vel, &lambdas);
        let r0 = step_coupled_flex_rigid_into(
            &mesh,
            &masses,
            None,
            None,
            &[],
            None,
            None,
            &c0,
            dt,
            cfg,
            &mut state,
            &mut ws,
            Some(&mut evals),
        )
        .expect("free-flight step");
        assert_eq!(r0.contact.active_contacts, 0, "free flight must have 0 active contacts");
        assert!(r0.pcg.converged);
        // Exact free-fall velocity v_z = g * dt with zero phantom contact drag!
        for v in &state.flex_vel {
            assert!(
                (v[2] - g_z * dt).abs() < 1.0e-11,
                "free-fall velocity must match g*dt: got {}, expected {}",
                v[2],
                g_z * dt
            );
        }

        // Run 250 steps (0.5 s) through impact and damped settling onto z = 0.
        let mut last_rec = r0;
        for _ in 0..250 {
            cage.eval_vertices_from_lattice_into(&state.flex_pos, &mut fine_pos)
                .unwrap();
            cage.eval_vertices_from_lattice_into(&state.flex_vel, &mut fine_vel)
                .unwrap();
            let contacts = build_contacts(&fine_pos, &fine_vel, &lambdas);
            last_rec = step_coupled_flex_rigid_into(
                &mesh,
                &masses,
                None,
                None,
                &[],
                None,
                None,
                &contacts,
                dt,
                cfg,
                &mut state,
                &mut ws,
                Some(&mut evals),
            )
            .expect("contact step");
            assert!(last_rec.pcg.converged, "PCG must converge every step");
            assert_eq!(
                last_rec.elastic_after.inverted_elements, 0,
                "sponge drop must never invert elements"
            );
            // Update AL multipliers with post-step embedded surface gaps.
            cage.eval_vertices_from_lattice_into(&state.flex_pos, &mut fine_pos)
                .unwrap();
            for (k, &vi) in bottom_verts.iter().enumerate() {
                lambdas[k] = flex_contact_al_multiplier_update(
                    evals[k].stiffness_k,
                    fine_pos[vi][2],
                    lambdas[k],
                );
            }
        }

        // Check static weight equilibrium: total normal force == M * |g| = 78.48 N!
        let weight_n = total_mass * (-g_z);
        assert!(
            (last_rec.total_normal_force_n - weight_n).abs() <= 0.02 * weight_n,
            "settled normal force must balance weight {weight_n:.3} N, got {:.3} N",
            last_rec.total_normal_force_n
        );
        // Bottom surface vertices rest on z = 0 with tiny AL residual!
        let min_z = bottom_verts
            .iter()
            .map(|&vi| fine_pos[vi][2])
            .fold(f64::INFINITY, f64::min);
        assert!(
            min_z > -5.0e-4 && min_z < 5.0e-4,
            "settled bottom surface must rest at z ~= 0, got min_z = {min_z:e}"
        );
    }

    #[test]
    fn coupled_rigid_gripper_pinch_conserves_momentum_and_h2_beats_jacobi() {
        // 1x1x1 coarse FlexInterpCage (8 nodes = 24 DOFs) pinched symmetrically between
        // two coupled rigid blocks:
        // - Rigid block 0: 6-DOF strongly coupled SPD articulated rigid block (first 3 DOFs = left jaw)
        // - Rigid block 1: 3-DOF translating right jaw
        let bmin = [-0.05, -0.05, -0.05];
        let bmax = [0.05, 0.05, 0.05];
        let fine_rest = vec![
            [-0.05, 0.0, 0.0], // left face center
            [0.05, 0.0, 0.0],  // right face center
        ];
        let cage = FlexInterpCage::new(
            FlexInterpMode::Solid { order: 1 },
            [1, 1, 1],
            bmin,
            bmax,
            None,
            &fine_rest,
        )
        .unwrap();
        let mat = EdgeHyperMaterial {
            young_modulus: 1.0e5,
            poisson_ratio: 0.30,
            damping: 0.01,
        };
        let (rest_nodes, mesh) =
            hex_cage_to_tet_mesh(&cage, mat, EdgeTetConstitutive::StableNeoHookean).unwrap();
        let masses = lumped_tet_masses(&mesh, rest_nodes.len(), 1200.0).unwrap();
        let flex_dofs = 3 * rest_nodes.len(); // 24

        // Strongly coupled 6x6 SPD articulated rigid block (e.g. coupled wrist/arm inertia).
        let mut m6 = vec![0.0_f64; 36];
        for i in 0..6 {
            m6[i * 6 + i] = 2.0 + 0.3 * (i as f64);
            for j in (i + 1)..6 {
                let off = 0.75 / ((j - i) as f64);
                m6[i * 6 + j] = off;
                m6[j * 6 + i] = off;
            }
        }
        let left_arm = RigidBlockSpec {
            dof_count: 6,
            mass_matrix: m6,
            damping_matrix: Vec::new(),
        };
        let right_jaw = RigidBlockSpec::translating_3dof(1.5, 0.0).unwrap();
        let rigid_blocks = [left_arm.clone(), right_jaw.clone()];

        // Initial state: right jaw moves left (-0.4 m/s) into the stationary sponge;
        // left jaw is already slightly indenting from the left (+0.3 m/s) -> both contacts active!
        let state = CoupledFlexRigidState {
            flex_pos: rest_nodes,
            flex_vel: vec![[0.0; 3]; 8],
            // rigid_pos: [left_jaw xyz (3), arm aux (3), right_jaw xyz (3)]
            rigid_pos: vec![-0.049, 0.0, 0.0, 0.0, 0.0, 0.0, 0.049, 0.0, 0.0],
            rigid_vel: vec![0.3, 0.05, 0.0, 0.1, -0.05, 0.02, -0.4, -0.02, 0.0],
        };

        // Check exact action-reaction linear momentum conservation on a pure 2-jaw translational
        // collision first (no unmodeled rotational cross-coupling in the 3-DOF translating pair):
        let jaw_l = RigidBlockSpec::translating_3dof(2.0, 0.0).unwrap();
        let jaw_r = RigidBlockSpec::translating_3dof(1.5, 0.0).unwrap();
        let mut st_mom = CoupledFlexRigidState {
            flex_pos: state.flex_pos.clone(),
            flex_vel: vec![[0.0; 3]; 8],
            rigid_pos: vec![-0.048, 0.0, 0.0, 0.048, 0.0, 0.0],
            rigid_vel: vec![0.5, 0.1, -0.05, -0.35, -0.08, 0.04],
        };
        let total_momentum = |st: &CoupledFlexRigidState| -> [f64; 3] {
            let mut p = [0.0; 3];
            for (&m, v) in masses.iter().zip(st.flex_vel.iter()) {
                for a in 0..3 {
                    p[a] += m * v[a];
                }
            }
            for a in 0..3 {
                p[a] += 2.0 * st.rigid_vel[a] + 1.5 * st.rigid_vel[3 + a];
            }
            p
        };
        let p0 = total_momentum(&st_mom);

        let left_flex =
            cage_point_contact_side(&cage, fine_rest[0], &masses, None, 0, 0.5).unwrap();
        let right_flex =
            cage_point_contact_side(&cage, fine_rest[1], &masses, None, 0, 0.5).unwrap();
        let mut fine_p = vec![[0.0; 3]; 2];
        let mut fine_v = vec![[0.0; 3]; 2];
        let mut ws_mom = CoupledFlexRigidWorkspace::new(8, 6);
        let cfg = CoupledFlexRigidConfig {
            pcg_rel_tol: 1.0e-13,
            ..CoupledFlexRigidConfig::default()
        };
        let dt = 0.002;

        for _ in 0..20 {
            cage.eval_vertices_from_lattice_into(&st_mom.flex_pos, &mut fine_p)
                .unwrap();
            cage.eval_vertices_from_lattice_into(&st_mom.flex_vel, &mut fine_v)
                .unwrap();
            // Left jaw (side_a = RigidPoint at flex_dofs) pushes +x onto left_flex (side_b).
            let gap_l = fine_p[0][0] - st_mom.rigid_pos[0];
            let vrel_l = [
                fine_v[0][0] - st_mom.rigid_vel[0],
                fine_v[0][1] - st_mom.rigid_vel[1],
                fine_v[0][2] - st_mom.rigid_vel[2],
            ];
            // Right jaw (side_a = RigidPoint at flex_dofs + 3) pushes -x onto right_flex (side_b).
            let gap_r = st_mom.rigid_pos[3] - fine_p[1][0];
            let vrel_r = [
                fine_v[1][0] - st_mom.rigid_vel[3],
                fine_v[1][1] - st_mom.rigid_vel[4],
                fine_v[1][2] - st_mom.rigid_vel[5],
            ];
            let contacts = vec![
                FlexPassiveContactSpec {
                    side_a: FlexContactSide::RigidPoint {
                        dof_start: flex_dofs,
                        inv_weight0: 0.5,
                        subtree_mass_kg: 2.0,
                    },
                    side_b: left_flex.clone(),
                    normal: [1.0, 0.0, 0.0],
                    gap_m: gap_l,
                    rel_vel_m_s: vrel_l,
                    lambda_n: 0.0,
                    friction_mu: 0.6,
                    pair_multiplicity: 1,
                },
                FlexPassiveContactSpec {
                    side_a: FlexContactSide::RigidPoint {
                        dof_start: flex_dofs + 3,
                        inv_weight0: 1.0 / 1.5,
                        subtree_mass_kg: 1.5,
                    },
                    side_b: right_flex.clone(),
                    normal: [-1.0, 0.0, 0.0],
                    gap_m: gap_r,
                    rel_vel_m_s: vrel_r,
                    lambda_n: 0.0,
                    friction_mu: 0.6,
                    pair_multiplicity: 1,
                },
            ];
            let rec = step_coupled_flex_rigid_into(
                &mesh,
                &masses,
                None,
                None,
                &[jaw_l.clone(), jaw_r.clone()],
                None,
                None,
                &contacts,
                dt,
                cfg,
                &mut st_mom,
                &mut ws_mom,
                None,
            )
            .expect("momentum pinch step");
            assert!(rec.pcg.converged);
            assert_eq!(rec.precond.rigid_blocks_factored, 2);
            assert_eq!(rec.precond.deformable_triples_factored, 8);
        }
        let p_end = total_momentum(&st_mom);
        for axis in 0..3 {
            assert!(
                (p_end[axis] - p0[axis]).abs() < 1.0e-10,
                "action-reaction linear momentum[{axis}] must be conserved: p0={}, p_end={}",
                p0[axis],
                p_end[axis]
            );
        }

        // Now verify H2 hybrid rigid-block Cholesky beats pure diagonal Jacobi on the 6-DOF
        // strongly coupled articulated rigid arm + flex contact step!
        cage.eval_vertices_from_lattice_into(&state.flex_pos, &mut fine_p)
            .unwrap();
        cage.eval_vertices_from_lattice_into(&state.flex_vel, &mut fine_v)
            .unwrap();
        let contacts_arm = vec![
            FlexPassiveContactSpec {
                side_a: FlexContactSide::RigidPoint {
                    dof_start: flex_dofs,
                    inv_weight0: 0.5,
                    subtree_mass_kg: 2.0,
                },
                side_b: left_flex,
                normal: [1.0, 0.0, 0.0],
                gap_m: fine_p[0][0] - state.rigid_pos[0],
                rel_vel_m_s: [
                    fine_v[0][0] - state.rigid_vel[0],
                    fine_v[0][1] - state.rigid_vel[1],
                    fine_v[0][2] - state.rigid_vel[2],
                ],
                lambda_n: 0.0,
                friction_mu: 0.5,
                pair_multiplicity: 1,
            },
            FlexPassiveContactSpec {
                side_a: FlexContactSide::RigidPoint {
                    dof_start: flex_dofs + 6,
                    inv_weight0: 1.0 / 1.5,
                    subtree_mass_kg: 1.5,
                },
                side_b: right_flex,
                normal: [-1.0, 0.0, 0.0],
                gap_m: state.rigid_pos[6] - fine_p[1][0],
                rel_vel_m_s: [
                    fine_v[1][0] - state.rigid_vel[6],
                    fine_v[1][1] - state.rigid_vel[7],
                    fine_v[1][2] - state.rigid_vel[8],
                ],
                lambda_n: 0.0,
                friction_mu: 0.5,
                pair_multiplicity: 1,
            },
        ];

        let mut st_hyb = state.clone();
        let mut ws_hyb = CoupledFlexRigidWorkspace::new(8, 9);
        let rec_hyb = step_coupled_flex_rigid_into(
            &mesh,
            &masses,
            None,
            None,
            &rigid_blocks,
            None,
            None,
            &contacts_arm,
            dt,
            cfg,
            &mut st_hyb,
            &mut ws_hyb,
            None,
        )
        .expect("hybrid precond step");

        let mut st_jac = state;
        let mut ws_jac = CoupledFlexRigidWorkspace::new(8, 9);
        let mut cfg_jac = cfg;
        cfg_jac.precond.max_rigid_block_dofs = 0; // force diagonal fallback on rigid blocks!
        cfg_jac.enable_deformable_3x3_precond = false;
        let rec_jac = step_coupled_flex_rigid_into(
            &mesh,
            &masses,
            None,
            None,
            &rigid_blocks,
            None,
            None,
            &contacts_arm,
            dt,
            cfg_jac,
            &mut st_jac,
            &mut ws_jac,
            None,
        )
        .expect("jacobi fallback step");

        assert!(rec_hyb.pcg.converged && rec_jac.pcg.converged);
        assert!(
            rec_hyb.pcg.iterations < rec_jac.pcg.iterations,
            "H2 hybrid rigid+3x3 block Cholesky ({}) must take fewer PCG iterations than Jacobi ({})",
            rec_hyb.pcg.iterations,
            rec_jac.pcg.iterations
        );
        for d in 0..9 {
            assert!(
                (st_hyb.rigid_vel[d] - st_jac.rigid_vel[d]).abs() < 1.0e-9,
                "hybrid and Jacobi must converge to the same velocity[{d}]"
            );
        }
    }

    #[test]
    fn pinned_dirichlet_nodes_remain_exact_zero_under_load() {
        let rest = [
            [0.0, 0.0, 0.0],
            [0.2, 0.0, 0.0],
            [0.0, 0.2, 0.0],
            [0.0, 0.0, 0.2],
        ];
        let mat = EdgeHyperMaterial {
            young_modulus: 1.0e5,
            poisson_ratio: 0.3,
            damping: 0.01,
        };
        let mesh = EdgeTetMesh::from_rest_mesh(
            &rest,
            &[[0, 1, 2, 3]],
            mat,
            EdgeTetConstitutive::StableNeoHookean,
        )
        .unwrap();
        let masses = lumped_tet_masses(&mesh, 4, 1000.0).unwrap();
        let pinned = [true, true, true, false];
        let mut state = CoupledFlexRigidState {
            flex_pos: rest.to_vec(),
            flex_vel: vec![[0.0; 3]; 4],
            rigid_pos: Vec::new(),
            rigid_vel: Vec::new(),
        };
        let mut ws = CoupledFlexRigidWorkspace::new(4, 0);
        let cfg = CoupledFlexRigidConfig {
            gravity_m_s2: [0.0, 0.0, -9.81],
            ..CoupledFlexRigidConfig::default()
        };
        for _ in 0..5 {
            let rec = step_coupled_flex_rigid_into(
                &mesh,
                &masses,
                Some(&pinned),
                None,
                &[],
                None,
                None,
                &[],
                0.005,
                cfg,
                &mut state,
                &mut ws,
                None,
            )
            .unwrap();
            assert!(rec.pcg.converged);
        }
        for i in 0..3 {
            assert_eq!(state.flex_pos[i], rest[i]);
            assert_eq!(state.flex_vel[i], [0.0; 3]);
        }
        assert!(state.flex_pos[3][2] < rest[3][2], "free tip vertex must deflect downward under gravity");
    }
}
