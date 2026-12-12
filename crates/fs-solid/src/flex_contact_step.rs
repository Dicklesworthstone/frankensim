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
use std::collections::{BTreeMap, BTreeSet};

use fs_contact::broad_phase::{BodyBvh, BvhError};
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

use crate::cavity_gas::{
    CavityGasError, CavityGasState, CavityGasWorkspace, ClosedCavityMesh, PolytropicGasCard,
    accumulate_cavity_gas_forces_into, evaluate_cavity_gas_state,
};
use crate::cr1_shell::{
    Cr1PlasticReceipt, Cr1PlasticState, Cr1ShellError, Cr1ShellEvalReceipt, Cr1ShellMaterial,
    Cr1ShellModel, Cr1ShellWorkspace, dihedral_angle_grad,
};
#[cfg(feature = "der-rods")]
use crate::der_rod::{
    DerBoundaryConditions, DerCableComponent, DerCableSpec, DerCableState, DerDamping,
    DerMaterial, DerRodError, DerStepReport, RodCrossSection,
};
use crate::edge_hyper::{
    EdgeHyperError, EdgeHyperMaterial, EdgeTetConstitutive, EdgeTetEvalReceipt, EdgeTetMesh,
    EdgeTetPlasticState, EdgeTriMesh, EdgeTriPlasticState, TET_EDGES, TRI_EDGES,
};
use crate::flex_interp::{
    FlexInterpCage, FlexInterpError, FlexInterpMode, compute_fcm_cell_quadrature,
    lagrange_dphi_1d, lagrange_phi_1d,
};

/// Refusal errors for coupled deformable–rigid implicit stepping.
#[derive(Clone, Debug, PartialEq)]
pub enum FlexContactStepError {
    /// Edge-hyperelastic mesh refusal.
    EdgeHyper(EdgeHyperError),
    /// $CR_1$ curved-rest 2D shell refusal.
    Cr1Shell(Cr1ShellError),
    /// 1D Discrete Elastic Rod (`der-rods`) refusal.
    #[cfg(feature = "der-rods")]
    DerRod(DerRodError),
    /// K7 closed-cavity polytropic gas law refusal.
    CavityGas(CavityGasError),
    /// Dynamic BVH construction or refit refusal.
    Bvh(BvhError),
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
            Self::Cr1Shell(e) => write!(f, "cr1 shell error: {e}"),
            #[cfg(feature = "der-rods")]
            Self::DerRod(e) => write!(f, "1D DER rod error: {e}"),
            Self::CavityGas(e) => write!(f, "cavity gas error: {e}"),
            Self::Bvh(e) => write!(f, "dynamic BVH error: {e}"),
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

impl From<Cr1ShellError> for FlexContactStepError {
    fn from(err: Cr1ShellError) -> Self {
        Self::Cr1Shell(err)
    }
}

#[cfg(feature = "der-rods")]
impl From<DerRodError> for FlexContactStepError {
    fn from(err: DerRodError) -> Self {
        Self::DerRod(err)
    }
}

impl From<CavityGasError> for FlexContactStepError {
    fn from(err: CavityGasError) -> Self {
        Self::CavityGas(err)
    }
}

impl From<BvhError> for FlexContactStepError {
    fn from(err: BvhError) -> Self {
        Self::Bvh(err)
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
    let n_total = cage.total_node_count();
    let n_indep = cage.independent_node_count();
    if node_masses.len() != n_total && node_masses.len() != n_indep {
        return Err(FlexContactStepError::LengthMismatch {
            field: "node_masses",
            expected: n_total,
            actual: node_masses.len(),
        });
    }
    if let Some(pinned) = pinned_nodes {
        if pinned.len() != node_masses.len() {
            return Err(FlexContactStepError::LengthMismatch {
                field: "pinned_nodes",
                expected: node_masses.len(),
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
    for i in 0..node_masses.len() {
        let is_pinned = pinned_nodes.is_some_and(|p| p[i]);
        if !is_pinned && node_masses[i] > 0.0 {
            dynamic_node_count += 1;
        }
    }
    let mut nodes = Vec::with_capacity(stencil.len());
    for (node_idx, weight) in stencil {
        if node_idx >= node_masses.len() {
            return Err(FlexContactStepError::LengthMismatch {
                field: "node_masses",
                expected: n_total,
                actual: node_masses.len(),
            });
        }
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
    /// First-Law plastic stretch energy dissipated during this step's K4 return map `[J]`.
    pub plastic_dissipated_j: f64,
    /// Number of tetrahedra whose von Mises deviatoric strain yielded plastically this step.
    pub yielded_tets: usize,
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
        plastic_dissipated_j: 0.0,
        yielded_tets: 0,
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
    /// Optional K4 von Mises deviatoric stretch yield strain (dimensionless, `> 0` enables
    /// exact isochoric Gram-cubic 3D plasticity with First-Law energy dissipation).
    pub stretch_yield_strain: Option<f64>,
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
            stretch_yield_strain: None,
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
    /// Optional K4 von Mises deviatoric stretch yield strain (`Some(> 0.0)` activates
    /// volume-preserving Gram-cubic plastic return mapping after every step).
    pub stretch_yield_strain: Option<f64>,
    /// Implicit solver + gravity + contact configuration.
    pub config: CoupledFlexRigidConfig,
    /// Reusable solver scratch workspace.
    pub workspace: CoupledFlexRigidWorkspace,
    /// Optional embedded fine-mesh rest vertices in local cage coordinates `[m]` (`Q2`).
    ///
    /// Empty for non-embedded direct/full-DOF solids; when non-empty, vertices prolong
    /// synchronously via `cage.eval_vertices_from_lattice_into` and collide via
    /// `cage_point_contact_side` (`f_q = W^T f_v`).
    pub embedded_local_rest_vertices: Vec<[f64; 3]>,
    /// Optional embedded fine-mesh exterior triangle connectivity (`Q2`).
    pub embedded_triangles: Vec<[usize; 3]>,
    /// Live world-frame embedded fine-mesh vertices prolonged from `state.flex_pos` (`Q2`).
    pub embedded_live_vertices: Vec<[f64; 3]>,
    /// Finite Cell Method (FCM) per-coarse-cell solid volume fractions `alpha_c ∈ [0, 1]` (`522203c`).
    pub cell_volume_fractions: Vec<f64>,
    /// When `true`, interior lattice nodes are slave 26-term Coons TFI interpolants of
    /// boundary nodes (`FlexInterpMode::ShellTfi`, `Q2`).
    pub is_shell_tfi: bool,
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
    if let Some(y) = spec.stretch_yield_strain {
        if !y.is_finite() || y <= 0.0 {
            return Err(FlexContactStepError::InvalidParameter {
                field: "stretch_yield_strain",
                value: y,
            });
        }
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

    // Build cage in local centered coordinates. For coarse `Trilinear`/`Quadratic` DOFs,
    // bind all fine regular-grid vertices and exterior triangles directly into the cage (`Q2`)
    // instead of a 2-corner placeholder so fine surface vertices prolong and collide via W / W^T.
    let (embedded_local_rest_vertices, embedded_triangles) = if spec.dof == FlexCompGridDof::Full {
        (Vec::new(), Vec::new())
    } else {
        build_regular_grid_embedded_surface(spec.count, spec.spacing_m, bbox_min)
    };
    let cage_corners = [
        [bbox_min[0], bbox_min[1], bbox_min[2]],
        [bbox_max[0], bbox_max[1], bbox_max[2]],
    ];
    let cage_bind_verts: &[[f64; 3]] = if embedded_local_rest_vertices.is_empty() {
        &cage_corners
    } else {
        &embedded_local_rest_vertices
    };
    let cage = FlexInterpCage::new(mode, cell_counts, bbox_min, bbox_max, None, cage_bind_verts)?;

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
    let cell_volume_fractions = vec![1.0_f64; cage.total_cells()];
    let mut embedded_live_vertices = vec![[0.0_f64; 3]; embedded_local_rest_vertices.len()];
    if !embedded_local_rest_vertices.is_empty() {
        cage.eval_vertices_from_lattice_into(&world_rest_nodes, &mut embedded_live_vertices)?;
    }
    let ground_al_len = if embedded_live_vertices.is_empty() {
        n_nodes
    } else {
        embedded_live_vertices.len()
    };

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
        ground_al_multipliers_n: vec![0.0; ground_al_len],
        state,
        plastic,
        stretch_yield_strain: spec.stretch_yield_strain,
        config,
        workspace,
        embedded_local_rest_vertices,
        embedded_triangles,
        embedded_live_vertices,
        cell_volume_fractions,
        is_shell_tfi: false,
    })
}

/// Pure-physics specification of an arbitrary fine-mesh deformable solid or hollow TFI shell
/// embedded inside a coarse [`FlexInterpCage`] with Finite Cell Method (FCM) cut-cell
/// quadrature (`522203c`, `Q2`).
#[derive(Clone, Debug)]
pub struct FlexCompEmbeddedSolidSpec {
    /// Fine local-frame surface vertices `[m]` (`len >= 4`).
    pub vertices: Vec<[f64; 3]>,
    /// Fine triangle connectivity over `vertices` (used for FCM winding-number quadrature
    /// and surface rendering/collision).
    pub triangles: Vec<[usize; 3]>,
    /// Coarse cage interpolation mode (`Solid { order: 1..=3 }` or `ShellTfi { order: 1..=3 }`).
    pub mode: FlexInterpMode,
    /// Coarse cell counts `[cx, cy, cz]` (each `>= 1`).
    pub cell_counts: [usize; 3],
    /// Tensor-product Gauss--Legendre FCM quadrature order per axis (`1..=4`, default `3`).
    pub fcm_quad_order: usize,
    /// World-frame origin translation `[m]`.
    pub pos_m: [f64; 3],
    /// World-frame orientation unit quaternion `[w, x, y, z]`.
    pub quat_wxyz: [f64; 4],
    /// Total physical solid/shell mass `[kg]` (`> 0`).
    pub total_mass_kg: f64,
    /// Per-vertex contact collision radius `[m]` (`>= 0`).
    pub contact_radius_m: f64,
    /// Contact activation margin `[m]` (`>= 0`).
    pub contact_margin_m: f64,
    /// Sliding Coulomb friction coefficient (`>= 0`).
    pub friction_coeff: f64,
    /// Isotropic continuum elasticity and Rayleigh damping.
    pub material: EdgeHyperMaterial,
    /// Hyperelastic constitutive law (`StVk` or `StableNeoHookean`).
    pub constitutive: EdgeTetConstitutive,
    /// Optional K4 von Mises deviatoric stretch yield strain (`Some(> 0.0)`).
    pub stretch_yield_strain: Option<f64>,
    /// World gravity vector `[m/s^2]`.
    pub gravity_m_s2: [f64; 3],
    /// Passive contact impedance and friction configuration.
    pub contact_config: FlexPassiveContactConfig,
    /// Dirichlet pin selectors over coarse lattice nodes (`Id`, `Range`, `Grid`, `GridRange`).
    pub pins: Vec<FlexCompPinSelector>,
}

fn build_regular_grid_embedded_surface(
    count: [usize; 3],
    spacing_m: [f64; 3],
    bbox_min: [f64; 3],
) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
    let [nx, ny, nz] = count;
    let mut verts = Vec::with_capacity(nx * ny * nz);
    for ix in 0..nx {
        let x = bbox_min[0] + (ix as f64) * spacing_m[0];
        for iy in 0..ny {
            let y = bbox_min[1] + (iy as f64) * spacing_m[1];
            for iz in 0..nz {
                let z = bbox_min[2] + (iz as f64) * spacing_m[2];
                verts.push([x, y, z]);
            }
        }
    }
    let idx = |i: usize, j: usize, k: usize| -> usize { i * ny * nz + j * nz + k };
    let mut tris = Vec::new();
    // -z and +z faces
    for ix in 0..(nx - 1) {
        for iy in 0..(ny - 1) {
            let a = idx(ix, iy, 0);
            let b = idx(ix + 1, iy, 0);
            let c = idx(ix + 1, iy + 1, 0);
            let d = idx(ix, iy + 1, 0);
            tris.push([a, c, b]);
            tris.push([a, d, c]);

            let a2 = idx(ix, iy, nz - 1);
            let b2 = idx(ix + 1, iy, nz - 1);
            let c2 = idx(ix + 1, iy + 1, nz - 1);
            let d2 = idx(ix, iy + 1, nz - 1);
            tris.push([a2, b2, c2]);
            tris.push([a2, c2, d2]);
        }
    }
    // -y and +y faces
    for ix in 0..(nx - 1) {
        for iz in 0..(nz - 1) {
            let a = idx(ix, 0, iz);
            let b = idx(ix + 1, 0, iz);
            let c = idx(ix + 1, 0, iz + 1);
            let d = idx(ix, 0, iz + 1);
            tris.push([a, b, c]);
            tris.push([a, c, d]);

            let a2 = idx(ix, ny - 1, iz);
            let b2 = idx(ix + 1, ny - 1, iz);
            let c2 = idx(ix + 1, ny - 1, iz + 1);
            let d2 = idx(ix, ny - 1, iz + 1);
            tris.push([a2, c2, b2]);
            tris.push([a2, d2, c2]);
        }
    }
    // -x and +x faces
    for iy in 0..(ny - 1) {
        for iz in 0..(nz - 1) {
            let a = idx(0, iy, iz);
            let b = idx(0, iy + 1, iz);
            let c = idx(0, iy + 1, iz + 1);
            let d = idx(0, iy, iz + 1);
            tris.push([a, c, b]);
            tris.push([a, d, c]);

            let a2 = idx(nx - 1, iy, iz);
            let b2 = idx(nx - 1, iy + 1, iz);
            let c2 = idx(nx - 1, iy + 1, iz + 1);
            let d2 = idx(nx - 1, iy, iz + 1);
            tris.push([a2, b2, c2]);
            tris.push([a2, c2, d2]);
        }
    }
    (verts, tris)
}

/// Compile an embedded high-resolution surface mesh inside a coarse [`FlexInterpCage`]
/// (`Solid` or hollow shrink-wrapped `ShellTfi`) with Finite Cell Method (FCM) cut-cell
/// quadrature and automatic empty-cell node pinning (`522203c`, `Q2`).
///
/// # Errors
/// Refuses degenerate meshes, invalid cell counts/modes, non-positive mass, or invalid pins.
pub fn compile_flexcomp_embedded_solid(
    spec: &FlexCompEmbeddedSolidSpec,
) -> Result<CompiledFlexCompSolid, FlexContactStepError> {
    spec.contact_config.validate()?;
    spec.mode.validate()?;
    if spec.vertices.len() < 4 {
        return Err(FlexContactStepError::InvalidConfiguration {
            reason: "embedded solid requires >= 4 surface vertices",
        });
    }
    for (i, p) in spec.vertices.iter().enumerate() {
        if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
            return Err(FlexContactStepError::NonFinite {
                field: "vertices",
                index: i,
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
    let q_norm2 = spec.quat_wxyz[0] * spec.quat_wxyz[0]
        + spec.quat_wxyz[1] * spec.quat_wxyz[1]
        + spec.quat_wxyz[2] * spec.quat_wxyz[2]
        + spec.quat_wxyz[3] * spec.quat_wxyz[3];
    if !q_norm2.is_finite() || q_norm2 <= 1.0e-24 {
        return Err(FlexContactStepError::InvalidConfiguration {
            reason: "quat_wxyz must have non-zero finite norm",
        });
    }
    let q_inv = 1.0 / det::sqrt(q_norm2);
    let quat = [
        spec.quat_wxyz[0] * q_inv,
        spec.quat_wxyz[1] * q_inv,
        spec.quat_wxyz[2] * q_inv,
        spec.quat_wxyz[3] * q_inv,
    ];

    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in &spec.vertices {
        for k in 0..3 {
            if p[k] < lo[k] {
                lo[k] = p[k];
            }
            if p[k] > hi[k] {
                hi[k] = p[k];
            }
        }
    }
    for k in 0..3 {
        if hi[k] - lo[k] < 1.0e-6 {
            lo[k] -= 0.5e-6;
            hi[k] += 0.5e-6;
        }
    }

    let fcm = compute_fcm_cell_quadrature(
        spec.mode,
        spec.cell_counts,
        lo,
        hi,
        &spec.vertices,
        &spec.triangles,
        spec.fcm_quad_order.clamp(1, 4),
    )?;
    let cage = FlexInterpCage::new(
        spec.mode,
        spec.cell_counts,
        lo,
        hi,
        Some(&fcm.cell_empty),
        &spec.vertices,
    )?;

    let local_rest_nodes = cage.rest_lattice_nodes();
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

    let [nx, ny, nz] = cage.node_dims();
    let [_, cy, cz] = spec.cell_counts;
    let order = spec.mode.order() as usize;
    let idx = |i: usize, j: usize, k: usize| -> usize { i * ny * nz + j * nz + k };
    let is_shell_tfi = spec.mode.is_shell_tfi();

    let mut tets = Vec::new();
    let mut tet_cell_fracs = Vec::new();
    for ix in 0..(nx - 1) {
        let ci = ix / order;
        for iy in 0..(ny - 1) {
            let cj = iy / order;
            for iz in 0..(nz - 1) {
                let ck = iz / order;
                let cell_idx = ci * cy * cz + cj * cz + ck;
                if fcm.cell_empty[cell_idx] {
                    continue;
                }
                // Hollow ShellTfi skips strictly interior core subcells when present.
                let is_core_subcell = is_shell_tfi
                    && nx > 2
                    && ny > 2
                    && nz > 2
                    && ix > 0
                    && ix + 1 < nx - 1
                    && iy > 0
                    && iy + 1 < ny - 1
                    && iz > 0
                    && iz + 1 < nz - 1;
                if is_core_subcell {
                    continue;
                }
                let v000 = idx(ix, iy, iz);
                let v100 = idx(ix + 1, iy, iz);
                let v010 = idx(ix, iy + 1, iz);
                let v110 = idx(ix + 1, iy + 1, iz);
                let v001 = idx(ix, iy, iz + 1);
                let v101 = idx(ix + 1, iy, iz + 1);
                let v011 = idx(ix, iy + 1, iz + 1);
                let v111 = idx(ix + 1, iy + 1, iz + 1);
                let cell_tets = if ((ix + iy + iz) & 1) == 0 {
                    [
                        [v000, v110, v011, v101],
                        [v100, v000, v101, v110],
                        [v010, v000, v110, v011],
                        [v001, v000, v011, v101],
                        [v111, v110, v101, v011],
                    ]
                } else {
                    [
                        [v100, v010, v001, v111],
                        [v000, v100, v010, v001],
                        [v110, v010, v100, v111],
                        [v101, v100, v001, v111],
                        [v011, v001, v010, v111],
                    ]
                };
                let frac = fcm.cell_volume_fractions[cell_idx].clamp(0.05, 1.0);
                for t in cell_tets {
                    tets.push(t);
                    tet_cell_fracs.push(frac);
                }
            }
        }
    }
    if tets.is_empty() {
        return Err(FlexContactStepError::InvalidConfiguration {
            reason: "embedded solid produced zero active tetrahedra",
        });
    }
    // Scale effective Young's modulus by mean active FCM volume fraction when cut cells exist
    // so partially filled cut cells soften proportionally without introducing per-tet materials.
    let active_frac_mean: f64 =
        tet_cell_fracs.iter().sum::<f64>() / (tet_cell_fracs.len() as f64);
    let shell_wall_scale = if is_shell_tfi { 0.45_f64 } else { 1.0_f64 };
    let eff_material = EdgeHyperMaterial {
        young_modulus: spec.material.young_modulus * active_frac_mean * shell_wall_scale,
        poisson_ratio: spec.material.poisson_ratio,
        damping: spec.material.damping,
    };
    let mesh =
        EdgeTetMesh::from_rest_mesh(&world_rest_nodes, &tets, eff_material, spec.constitutive)?;

    let n_nodes = world_rest_nodes.len();
    let mut raw_weights = vec![0.0_f64; n_nodes];
    for (elem, &frac) in mesh.elements().iter().zip(tet_cell_fracs.iter()) {
        let qv = 0.25 * elem.signed_rest_volume.abs() * frac;
        for &vi in &elem.verts {
            raw_weights[vi] += qv;
        }
    }
    let total_w: f64 = raw_weights.iter().sum();
    if !total_w.is_finite() || total_w <= 0.0 {
        return Err(FlexContactStepError::InvalidConfiguration {
            reason: "embedded solid active volume must be strictly positive",
        });
    }
    let mut node_masses = vec![1.0e-9_f64; n_nodes];
    for i in 0..n_nodes {
        if raw_weights[i] > 0.0 {
            node_masses[i] = spec.total_mass_kg * (raw_weights[i] / total_w);
        }
    }

    // Auto-pin empty-cell nodes (`522203c`) + interior slave nodes in ShellTfi mode + caller pins.
    let mut pinned = fcm.empty_node_mask.clone();
    if is_shell_tfi {
        for nid in 0..n_nodes {
            if !cage.is_boundary_node(nid) {
                pinned[nid] = true;
            }
        }
    }
    for &pin in &spec.pins {
        match pin {
            FlexCompPinSelector::Id(id) => {
                if id >= n_nodes {
                    return Err(FlexContactStepError::InvalidConfiguration {
                        reason: "pin id out of range for embedded lattice node count",
                    });
                }
                pinned[id] = true;
            }
            FlexCompPinSelector::Range(start, end) => {
                if start > end || end >= n_nodes {
                    return Err(FlexContactStepError::InvalidConfiguration {
                        reason: "pin range out of range for embedded lattice node count",
                    });
                }
                for slot in &mut pinned[start..=end] {
                    *slot = true;
                }
            }
            FlexCompPinSelector::Grid([ix, iy, iz]) => {
                if ix >= nx || iy >= ny || iz >= nz {
                    return Err(FlexContactStepError::InvalidConfiguration {
                        reason: "pin grid coordinate out of range for embedded lattice dims",
                    });
                }
                pinned[idx(ix, iy, iz)] = true;
            }
            FlexCompPinSelector::GridRange([i0, j0, k0], [i1, j1, k1]) => {
                if i0 > i1 || j0 > j1 || k0 > k1 || i1 >= nx || j1 >= ny || k1 >= nz {
                    return Err(FlexContactStepError::InvalidConfiguration {
                        reason: "pin gridrange out of range for embedded lattice dims",
                    });
                }
                for ix in i0..=i1 {
                    for iy in j0..=j1 {
                        for iz in k0..=k1 {
                            pinned[idx(ix, iy, iz)] = true;
                        }
                    }
                }
            }
        }
    }

    let mut embedded_live_vertices = vec![[0.0_f64; 3]; spec.vertices.len()];
    cage.eval_vertices_from_lattice_into(&world_rest_nodes, &mut embedded_live_vertices)?;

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
        ground_al_multipliers_n: vec![0.0; embedded_live_vertices.len()],
        state,
        plastic,
        stretch_yield_strain: spec.stretch_yield_strain,
        config,
        workspace,
        embedded_local_rest_vertices: spec.vertices.clone(),
        embedded_triangles: spec.triangles.clone(),
        embedded_live_vertices,
        cell_volume_fractions: fcm.cell_volume_fractions,
        is_shell_tfi,
    })
}

/// Pure-physics specification of an arbitrary unstructured 3D tetrahedral solid
/// (`<flexcomp dim="3" type="direct"/>` or `<flexcomp dim="3" type="mesh" origin="..."/>`).
#[derive(Clone, Debug)]
pub struct FlexCompDirectSolidSpec {
    /// Local rest vertex positions `[m]` (`len >= 4`).
    pub points: Vec<[f64; 3]>,
    /// Tetrahedral element vertex indices `[v0, v1, v2, v3]` (`len >= 1`).
    pub tets: Vec<[usize; 4]>,
    /// World-frame origin translation `[m]`.
    pub pos_m: [f64; 3],
    /// World-frame orientation unit quaternion `[w, x, y, z]`.
    pub quat_wxyz: [f64; 4],
    /// Total physical solid mass `[kg]` (`> 0`).
    pub total_mass_kg: f64,
    /// Per-node contact collision radius `[m]` (`>= 0`).
    pub contact_radius_m: f64,
    /// Contact activation margin `[m]` (`>= 0`).
    pub contact_margin_m: f64,
    /// Sliding Coulomb friction coefficient (`>= 0`).
    pub friction_coeff: f64,
    /// Isotropic continuum elasticity and Rayleigh damping.
    pub material: EdgeHyperMaterial,
    /// Hyperelastic constitutive law (`StVk` or `StableNeoHookean`).
    pub constitutive: EdgeTetConstitutive,
    /// Optional K4 von Mises deviatoric stretch yield strain (`Some(> 0.0)`).
    pub stretch_yield_strain: Option<f64>,
    /// World gravity vector `[m/s^2]`.
    pub gravity_m_s2: [f64; 3],
    /// Passive contact impedance and friction configuration.
    pub contact_config: FlexPassiveContactConfig,
    /// Dirichlet pin selectors (`Id` and `Range`; `Grid`/`GridRange` refused on unstructured tets).
    pub pins: Vec<FlexCompPinSelector>,
}

/// Compile an unstructured 3D tetrahedral [`FlexCompDirectSolidSpec`] into an executable
/// [`CompiledFlexCompSolid`] wired to K3 (`EdgeTetMesh`), K4 stretch plasticity, and K6
/// metric-carried passive contact.
///
/// # Errors
/// Refuses empty/degenerate meshes, unreferenced zero-mass vertices, non-positive mass,
/// zero-norm quaternions, invalid material/contact parameters, or invalid/grid pin selectors.
pub fn compile_flexcomp_direct_solid(
    spec: &FlexCompDirectSolidSpec,
) -> Result<CompiledFlexCompSolid, FlexContactStepError> {
    spec.contact_config.validate()?;
    if spec.points.len() < 4 || spec.tets.is_empty() {
        return Err(FlexContactStepError::InvalidConfiguration {
            reason: "direct 3D solid requires >= 4 points and >= 1 tetrahedron",
        });
    }
    for (i, p) in spec.points.iter().enumerate() {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            return Err(FlexContactStepError::NonFinite {
                field: "points",
                index: i,
            });
        }
    }
    for axis in 0..3 {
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
    if let Some(y) = spec.stretch_yield_strain
        && (!y.is_finite() || y <= 0.0)
    {
        return Err(FlexContactStepError::InvalidParameter {
            field: "stretch_yield_strain",
            value: y,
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

    let n_nodes = spec.points.len();
    let mut canon_tets = Vec::with_capacity(spec.tets.len());
    for &t in &spec.tets {
        for &v in &t {
            if v >= n_nodes {
                return Err(FlexContactStepError::InvalidConfiguration {
                    reason: "direct 3D solid tetrahedron vertex index out of range",
                });
            }
        }
        if t[0] == t[1]
            || t[0] == t[2]
            || t[0] == t[3]
            || t[1] == t[2]
            || t[1] == t[3]
            || t[2] == t[3]
        {
            return Err(FlexContactStepError::InvalidConfiguration {
                reason: "direct 3D solid tetrahedron contains duplicate vertices",
            });
        }
        let a = spec.points[t[0]];
        let b = spec.points[t[1]];
        let c = spec.points[t[2]];
        let d = spec.points[t[3]];
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let ad = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
        let cr = [
            ac[1] * ad[2] - ac[2] * ad[1],
            ac[2] * ad[0] - ac[0] * ad[2],
            ac[0] * ad[1] - ac[1] * ad[0],
        ];
        let det_v = ab[0] * cr[0] + ab[1] * cr[1] + ab[2] * cr[2];
        if det_v < 0.0 {
            canon_tets.push([t[0], t[2], t[1], t[3]]);
        } else {
            canon_tets.push(t);
        }
    }

    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in &spec.points {
        for k in 0..3 {
            if p[k] < lo[k] {
                lo[k] = p[k];
            }
            if p[k] > hi[k] {
                hi[k] = p[k];
            }
        }
    }
    for k in 0..3 {
        if hi[k] - lo[k] < 1.0e-6 {
            lo[k] -= 0.5e-6;
            hi[k] += 0.5e-6;
        }
    }
    let cage = FlexInterpCage::new(
        FlexInterpMode::Solid { order: 1 },
        [1, 1, 1],
        lo,
        hi,
        None,
        &[lo, hi],
    )?;

    let local_rest_nodes = spec.points.clone();
    let world_rest_nodes: Vec<[f64; 3]> = local_rest_nodes
        .iter()
        .map(|&p| {
            let r = rotate_vec3_unit_quat(quat, p);
            [r[0] + spec.pos_m[0], r[1] + spec.pos_m[1], r[2] + spec.pos_m[2]]
        })
        .collect();
    let mesh =
        EdgeTetMesh::from_rest_mesh(&world_rest_nodes, &canon_tets, spec.material, spec.constitutive)?;

    let total_vol: f64 = mesh
        .elements()
        .iter()
        .map(|e| e.signed_rest_volume.abs())
        .sum();
    if !total_vol.is_finite() || total_vol <= 0.0 {
        return Err(FlexContactStepError::InvalidConfiguration {
            reason: "compiled direct tetrahedral volume must be strictly positive",
        });
    }
    let density_kg_m3 = spec.total_mass_kg / total_vol;
    let node_masses = lumped_tet_masses(&mesh, n_nodes, density_kg_m3)?;
    if node_masses.iter().any(|&m| !(m.is_finite() && m > 0.0)) {
        return Err(FlexContactStepError::InvalidConfiguration {
            reason: "direct 3D solid contains unreferenced zero-mass vertex",
        });
    }

    let mut pinned = vec![false; n_nodes];
    for &pin in &spec.pins {
        match pin {
            FlexCompPinSelector::Id(id) => {
                if id >= n_nodes {
                    return Err(FlexContactStepError::InvalidConfiguration {
                        reason: "pin id out of range for direct 3D solid node count",
                    });
                }
                pinned[id] = true;
            }
            FlexCompPinSelector::Range(start, end) => {
                if start > end || end >= n_nodes {
                    return Err(FlexContactStepError::InvalidConfiguration {
                        reason: "pin range out of range for direct 3D solid node count",
                    });
                }
                for slot in &mut pinned[start..=end] {
                    *slot = true;
                }
            }
            FlexCompPinSelector::Grid(_) | FlexCompPinSelector::GridRange(_, _) => {
                return Err(FlexContactStepError::InvalidConfiguration {
                    reason: "grid/gridrange pin selectors are not valid on unstructured direct 3D solids",
                });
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
    let cell_volume_fractions = vec![1.0_f64; cage.total_cells()];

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
        stretch_yield_strain: spec.stretch_yield_strain,
        config,
        workspace,
        embedded_local_rest_vertices: Vec::new(),
        embedded_triangles: Vec::new(),
        embedded_live_vertices: Vec::new(),
        cell_volume_fractions,
        is_shell_tfi: false,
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

    /// Returns `true` when this solid carries an embedded fine surface mesh driven by `cage` (`Q2`).
    #[must_use]
    pub fn has_embedded_surface(&self) -> bool {
        !self.embedded_local_rest_vertices.is_empty()
    }

    /// Synchronize slave Coons TFI interior nodes (if `is_shell_tfi`) and prolong live
    /// world-frame embedded surface vertices `x_v = W * q` from `self.state.flex_pos` (`Q2`).
    ///
    /// # Errors
    /// Propagates any [`FlexInterpError`] length mismatch.
    pub fn prolong_embedded_surface(&mut self) -> Result<(), FlexContactStepError> {
        if self.is_shell_tfi {
            self.cage
                .complete_tfi_nodes_in_place(&mut self.state.flex_pos)?;
            self.cage
                .complete_tfi_nodes_in_place(&mut self.state.flex_vel)?;
        }
        if !self.embedded_local_rest_vertices.is_empty() {
            if self.embedded_live_vertices.len() != self.embedded_local_rest_vertices.len() {
                self.embedded_live_vertices
                    .resize(self.embedded_local_rest_vertices.len(), [0.0; 3]);
            }
            self.cage.eval_vertices_from_lattice_into(
                &self.state.flex_pos,
                &mut self.embedded_live_vertices,
            )?;
        }
        Ok(())
    }

    /// Build a K6 [`FlexContactSide::InterpolatedFlex`] stencil for embedded fine-mesh vertex
    /// `fine_vert_idx` via [`cage_point_contact_side`], guaranteeing exact virtual-work duality
    /// `f_q = W^T f_v` (`Q2`).
    ///
    /// # Errors
    /// Refuses out-of-range `fine_vert_idx` or invalid `quadrature_weight`.
    pub fn embedded_vertex_contact_side(
        &self,
        fine_vert_idx: usize,
        flex_dof_offset: usize,
        quadrature_weight: f64,
    ) -> Result<FlexContactSide, FlexContactStepError> {
        let Some(&rest_pt) = self.embedded_local_rest_vertices.get(fine_vert_idx) else {
            return Err(FlexContactStepError::InvalidConfiguration {
                reason: "embedded_vertex_contact_side index out of range",
            });
        };
        cage_point_contact_side(
            &self.cage,
            rest_pt,
            &self.node_masses,
            Some(&self.pinned),
            flex_dof_offset,
            quadrature_weight,
        )
    }

    /// Exact virtual-work adjoint restriction `f_q += W^T f_v` from embedded fine-mesh forces
    /// onto coarse lattice nodal forces (automatically folding interior forces onto boundary
    /// nodes in `ShellTfi` mode, `Q2`).
    ///
    /// # Errors
    /// Refuses slice length mismatches.
    pub fn scatter_embedded_forces_to_lattice(
        &self,
        fine_forces: &[[f64; 3]],
        lattice_forces_out: &mut [[f64; 3]],
    ) -> Result<(), FlexContactStepError> {
        self.cage
            .scatter_vertex_forces_into(fine_forces, self.is_shell_tfi, lattice_forces_out)?;
        Ok(())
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
        let folded_ext = if self.is_shell_tfi {
            if let Some(fext) = flex_ext_forces {
                let mut f = fext.to_vec();
                self.cage.scatter_tfi_forces_to_boundary_in_place(&mut f)?;
                Some(f)
            } else {
                None
            }
        } else {
            None
        };
        let ext_slice = folded_ext.as_deref().or(flex_ext_forces);
        let mut receipt = step_coupled_flex_rigid_into(
            &self.mesh,
            &self.node_masses,
            Some(&self.pinned),
            Some(&self.plastic),
            &[],
            ext_slice,
            None,
            contacts,
            dt_s,
            self.config,
            &mut self.state,
            &mut self.workspace,
            None,
        )?;
        if let Some(yield_strain) = self.stretch_yield_strain {
            let prec = self.mesh.apply_stretch_plastic_return_map(
                &self.state.flex_pos,
                yield_strain,
                &mut self.plastic,
            )?;
            receipt.elastic_after.elastic_energy_j = prec.energy_after_j;
            receipt.plastic_dissipated_j = prec.plastic_dissipated_j;
            receipt.yielded_tets = prec.yielded_elements;
        }
        self.prolong_embedded_surface()?;
        Ok(receipt)
    }

    /// Advance the compiled deformable solid by `dt_s` over a horizontal rigid ground plane
    /// `z = plane_z_m` (normal `+z`), automatically generating K6 metric-carried AL normal
    /// + lagged Coulomb friction contacts for every unpinned node (or every embedded fine
    /// surface vertex via `cage_point_contact_side` when an embedded surface is attached)
    /// within `contact_radius_m + contact_margin_m`.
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
        if self.has_embedded_surface() {
            self.prolong_embedded_surface()?;
            let n_fine = self.embedded_live_vertices.len();
            if self.ground_al_multipliers_n.len() != n_fine {
                self.ground_al_multipliers_n.resize(n_fine, 0.0);
            }
            let mut fine_vel = vec![[0.0_f64; 3]; n_fine];
            self.cage
                .eval_vertices_from_lattice_into(&self.state.flex_vel, &mut fine_vel)?;
            let mut active_indices = Vec::new();
            for v in 0..n_fine {
                let gap_m = (self.embedded_live_vertices[v][2] - self.contact_radius_m) - plane_z_m;
                if gap_m <= self.contact_margin_m || self.ground_al_multipliers_n[v] > 0.0 {
                    active_indices.push(v);
                } else {
                    self.ground_al_multipliers_n[v] = 0.0;
                }
            }
            let n_act = active_indices.len().max(1);
            let quad_w = 1.0 / (n_act as f64);
            let mut contacts = Vec::with_capacity(active_indices.len());
            for &v in &active_indices {
                let gap_m = (self.embedded_live_vertices[v][2] - self.contact_radius_m) - plane_z_m;
                let side_b = self.embedded_vertex_contact_side(v, 0, quad_w)?;
                contacts.push(FlexPassiveContactSpec {
                    side_a: FlexContactSide::Static,
                    side_b,
                    normal: [0.0, 0.0, 1.0],
                    gap_m,
                    rel_vel_m_s: fine_vel[v],
                    lambda_n: self.ground_al_multipliers_n[v],
                    friction_mu: self.friction_coeff,
                    pair_multiplicity: n_act,
                });
            }
            let folded_ext = if self.is_shell_tfi {
                if let Some(fext) = flex_ext_forces {
                    let mut f = fext.to_vec();
                    self.cage.scatter_tfi_forces_to_boundary_in_place(&mut f)?;
                    Some(f)
                } else {
                    None
                }
            } else {
                None
            };
            let ext_slice = folded_ext.as_deref().or(flex_ext_forces);
            let mut evals = Vec::with_capacity(contacts.len());
            let mut receipt = step_coupled_flex_rigid_into(
                &self.mesh,
                &self.node_masses,
                Some(&self.pinned),
                Some(&self.plastic),
                &[],
                ext_slice,
                None,
                &contacts,
                dt_s,
                self.config,
                &mut self.state,
                &mut self.workspace,
                Some(&mut evals),
            )?;
            if let Some(yield_strain) = self.stretch_yield_strain {
                let prec = self.mesh.apply_stretch_plastic_return_map(
                    &self.state.flex_pos,
                    yield_strain,
                    &mut self.plastic,
                )?;
                receipt.elastic_after.elastic_energy_j = prec.energy_after_j;
                receipt.plastic_dissipated_j = prec.plastic_dissipated_j;
                receipt.yielded_tets = prec.yielded_elements;
            }
            self.prolong_embedded_surface()?;
            const AL_DUAL_RELAXATION: f64 = 0.25;
            for (&v, ev) in active_indices.iter().zip(evals.iter()) {
                let gap_post =
                    (self.embedded_live_vertices[v][2] - self.contact_radius_m) - plane_z_m;
                self.ground_al_multipliers_n[v] = flex_contact_al_multiplier_update(
                    AL_DUAL_RELAXATION * ev.stiffness_k,
                    gap_post,
                    self.ground_al_multipliers_n[v],
                );
            }
            return Ok(receipt);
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
        let mult = n_dyn.max(1);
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
        let mut receipt = step_coupled_flex_rigid_into(
            &self.mesh,
            &self.node_masses,
            Some(&self.pinned),
            Some(&self.plastic),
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
        if let Some(yield_strain) = self.stretch_yield_strain {
            let prec = self.mesh.apply_stretch_plastic_return_map(
                &self.state.flex_pos,
                yield_strain,
                &mut self.plastic,
            )?;
            receipt.elastic_after.elastic_energy_j = prec.energy_after_j;
            receipt.plastic_dissipated_j = prec.plastic_dissipated_j;
            receipt.yielded_tets = prec.yielded_elements;
        }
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

// ===========================================================================
// Flex Equality Constraints: `mjEQ_FLEX` (Edge Length) & `mjEQ_FLEXSTRAIN`
// (Corotational Polar-Decomposed Cell Strain, order <= 2) (`Q2`)
// ===========================================================================

/// Bilateral flex edge-length equality constraint (`mjEQ_FLEX`, `<equality><flex>`):
/// enforces `|x_v - x_u| = L0` across every unique mesh edge with smooth passive stiffness
/// and velocity damping (`Q2`).
#[derive(Clone, Debug, PartialEq)]
pub struct FlexEdgeEquality {
    /// Unique undirected mesh edges and their rest lengths `([u, v], L0_m)`.
    pub edges: Vec<([usize; 2], f64)>,
    /// Edge-length restoring stiffness `k_edge > 0` `[N/m]`.
    pub stiffness_n_m: f64,
    /// Relative velocity damping `c_edge >= 0` `[N·s/m]`.
    pub damping_n_s_m: f64,
    /// Runtime active toggle (`<equality active="true|false"/>`).
    pub active: bool,
}

impl FlexEdgeEquality {
    /// Construct from rest positions and triangle connectivity (deduplicating shared edges).
    #[must_use]
    pub fn from_triangles(
        rest_positions: &[[f64; 3]],
        triangles: &[[usize; 3]],
        stiffness_n_m: f64,
        damping_n_s_m: f64,
        active: bool,
    ) -> Self {
        let mut unique = BTreeSet::new();
        for &[a, b, c] in triangles {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let key = if u <= v { [u, v] } else { [v, u] };
                unique.insert(key);
            }
        }
        Self::from_edge_set(rest_positions, unique, stiffness_n_m, damping_n_s_m, active)
    }

    /// Construct from rest positions and tetrahedral connectivity (deduplicating shared edges).
    #[must_use]
    pub fn from_tets(
        rest_positions: &[[f64; 3]],
        tets: &[[usize; 4]],
        stiffness_n_m: f64,
        damping_n_s_m: f64,
        active: bool,
    ) -> Self {
        let mut unique = BTreeSet::new();
        for &t in tets {
            for &[a, b] in &TET_EDGES {
                let u = t[a];
                let v = t[b];
                let key = if u <= v { [u, v] } else { [v, u] };
                unique.insert(key);
            }
        }
        Self::from_edge_set(rest_positions, unique, stiffness_n_m, damping_n_s_m, active)
    }

    fn from_edge_set(
        rest_positions: &[[f64; 3]],
        unique: BTreeSet<[usize; 2]>,
        stiffness_n_m: f64,
        damping_n_s_m: f64,
        active: bool,
    ) -> Self {
        let mut edges = Vec::with_capacity(unique.len());
        for [u, v] in unique {
            if u < rest_positions.len() && v < rest_positions.len() {
                let d = [
                    rest_positions[v][0] - rest_positions[u][0],
                    rest_positions[v][1] - rest_positions[u][1],
                    rest_positions[v][2] - rest_positions[u][2],
                ];
                let l0 = det::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                if l0 > 1.0e-12 {
                    edges.push(([u, v], l0));
                }
            }
        }
        Self {
            edges,
            stiffness_n_m: stiffness_n_m.max(0.0),
            damping_n_s_m: damping_n_s_m.max(0.0),
            active,
        }
    }

    /// Accumulate symmetric edge-length equality restoring forces into `forces_out` and
    /// return `(max_abs_length_error_m, potential_energy_j)`.
    pub fn accumulate_forces(
        &self,
        positions: &[[f64; 3]],
        velocities: &[[f64; 3]],
        forces_out: &mut [[f64; 3]],
    ) -> (f64, f64) {
        if !self.active || self.stiffness_n_m <= 0.0 {
            return (0.0, 0.0);
        }
        let mut max_err = 0.0_f64;
        let mut energy = 0.0_f64;
        for &([u, v], l0) in &self.edges {
            if u >= positions.len() || v >= positions.len() || u >= forces_out.len() || v >= forces_out.len() {
                continue;
            }
            let d = [
                positions[v][0] - positions[u][0],
                positions[v][1] - positions[u][1],
                positions[v][2] - positions[u][2],
            ];
            let l = det::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            if l <= 1.0e-15 {
                continue;
            }
            let inv_l = 1.0 / l;
            let dir = [d[0] * inv_l, d[1] * inv_l, d[2] * inv_l];
            let err = l - l0;
            max_err = max_err.max(err.abs());
            energy += 0.5 * self.stiffness_n_m * err * err;
            let ldot = if u < velocities.len() && v < velocities.len() {
                let dv = [
                    velocities[v][0] - velocities[u][0],
                    velocities[v][1] - velocities[u][1],
                    velocities[v][2] - velocities[u][2],
                ];
                dv[0] * dir[0] + dv[1] * dir[1] + dv[2] * dir[2]
            } else {
                0.0
            };
            let f_mag = self.stiffness_n_m * err + self.damping_n_s_m * ldot;
            for k in 0..3 {
                let fk = f_mag * dir[k];
                forces_out[u][k] += fk;
                forces_out[v][k] -= fk;
            }
        }
        (max_err, energy)
    }
}

/// Corotational flex-cell strain equality (`mjEQ_FLEXSTRAIN`, `<equality><flexstrain>`):
/// extracts per-cell polar rotation `R_e ∈ SO(3)` from deformation gradient `F_e`,
/// evaluates symmetric Biot strain `E_e = 0.5*(R_e^T F_e + F_e^T R_e) - I`, and applies
/// precomputed corotational linear-elastic restoring forces (`order <= 2`, `Q2`).
#[derive(Clone, Debug)]
pub struct FlexStrainEquality {
    /// Coarse lattice interpolation cage (`order <= 2`).
    pub cage: FlexInterpCage,
    /// Per-cell solid volume fraction `alpha_c ∈ [0, 1]` from FCM quadrature.
    pub cell_volume_fractions: Vec<f64>,
    /// First Lame parameter `lambda` `[Pa]`.
    pub lame_lambda: f64,
    /// Second Lame shear modulus `mu` `[Pa]`.
    pub lame_mu: f64,
    /// Optional viscous Rayleigh damping scale `>= 0` `[s]`.
    pub damping_s: f64,
    /// Runtime active toggle.
    pub active: bool,
}

/// Extract the closest proper rotation `R ∈ SO(3)` (`det(R) = +1`) to a 3×3 deformation
/// gradient `F` via deterministic Higham/Newton--Schulz polar iteration (`#forbid(unsafe_code)`).
#[must_use]
pub fn polar_rotation_so3(f_mat: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mat_det = |m: [[f64; 3]; 3]| -> f64 {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let mat_inv_t = |m: [[f64; 3]; 3]| -> Option<[[f64; 3]; 3]> {
        let d = mat_det(m);
        if !d.is_finite() || d.abs() < 1.0e-18 {
            return None;
        }
        let inv_d = 1.0 / d;
        // Cofactor matrix divided by det equals M^{-T} directly!
        Some([
            [
                (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv_d,
                -(m[1][0] * m[2][2] - m[1][2] * m[2][0]) * inv_d,
                (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv_d,
            ],
            [
                -(m[0][1] * m[2][2] - m[0][2] * m[2][1]) * inv_d,
                (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv_d,
                -(m[0][0] * m[2][1] - m[0][1] * m[2][0]) * inv_d,
            ],
            [
                (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv_d,
                -(m[0][0] * m[1][2] - m[0][2] * m[1][0]) * inv_d,
                (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv_d,
            ],
        ])
    };
    let mut r = f_mat;
    // If inverted or near-singular, fall back cleanly to identity.
    if mat_det(r) <= 1.0e-15 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    for _ in 0..16 {
        let Some(r_it) = mat_inv_t(r) else {
            break;
        };
        let mut max_diff = 0.0_f64;
        let mut next = [[0.0_f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                next[i][j] = 0.5 * (r[i][j] + r_it[i][j]);
                max_diff = max_diff.max((next[i][j] - r[i][j]).abs());
            }
        }
        r = next;
        if max_diff < 1.0e-13 {
            break;
        }
    }
    r
}

impl FlexStrainEquality {
    /// Construct a corotational flex-cell strain equality (`order <= 2`).
    ///
    /// # Errors
    /// Refuses cages with `order > 2` (matching MuJoCo `mjEQ_FLEXSTRAIN` scope) or invalid
    /// elastic moduli.
    pub fn new(
        cage: FlexInterpCage,
        cell_volume_fractions: Vec<f64>,
        material: EdgeHyperMaterial,
        active: bool,
    ) -> Result<Self, FlexContactStepError> {
        if cage.mode().order() > 2 {
            return Err(FlexContactStepError::InvalidConfiguration {
                reason: "FlexStrainEquality (mjEQ_FLEXSTRAIN) requires cage interpolation order <= 2",
            });
        }
        material.validate()?;
        if cell_volume_fractions.len() != cage.total_cells() {
            return Err(FlexContactStepError::LengthMismatch {
                field: "cell_volume_fractions",
                expected: cage.total_cells(),
                actual: cell_volume_fractions.len(),
            });
        }
        let (lame_lambda, lame_mu) = material.lame_3d();
        Ok(Self {
            cage,
            cell_volume_fractions,
            lame_lambda,
            lame_mu,
            damping_s: material.damping.max(0.0),
            active,
        })
    }

    /// Accumulate corotational Biot-strain restoring forces into `forces_out` (length
    /// `cage.total_node_count()`) and return `(max_biot_strain_frobenius, strain_energy_j)`.
    ///
    /// Strictly invariant under arbitrary rigid rotations `x = R X + t` (`max_strain < 1e-13`).
    ///
    /// # Errors
    /// Refuses slice length mismatches.
    pub fn accumulate_forces(
        &self,
        lattice_positions: &[[f64; 3]],
        forces_out: &mut [[f64; 3]],
    ) -> Result<(f64, f64), FlexContactStepError> {
        let n_nodes = self.cage.total_node_count();
        if lattice_positions.len() != n_nodes {
            return Err(FlexContactStepError::LengthMismatch {
                field: "lattice_positions",
                expected: n_nodes,
                actual: lattice_positions.len(),
            });
        }
        if forces_out.len() != n_nodes {
            return Err(FlexContactStepError::LengthMismatch {
                field: "forces_out",
                expected: n_nodes,
                actual: forces_out.len(),
            });
        }
        if !self.active {
            return Ok((0.0, 0.0));
        }

        let [cx, cy, cz] = self.cage.cell_counts();
        let [_, ny, nz] = self.cage.node_dims();
        let nyz = ny * nz;
        let order_u8 = self.cage.mode().order();
        let order = order_u8 as usize;
        let (bmin, bmax) = self.cage.bounds();
        let cell_dx = (bmax[0] - bmin[0]) / (cx as f64);
        let cell_dy = (bmax[1] - bmin[1]) / (cy as f64);
        let cell_dz = (bmax[2] - bmin[2]) / (cz as f64);
        let cell_vol = cell_dx * cell_dy * cell_dz;
        let inv_cell_size = [1.0 / cell_dx, 1.0 / cell_dy, 1.0 / cell_dz];

        // 1-point center quadrature for trilinear (order 1), 2x2x2 Gauss for quadratic (order 2).
        let (q_pts, q_wts): (&[f64], &[f64]) = if order == 1 {
            (&[0.5_f64], &[1.0_f64])
        } else {
            (&[0.21132486540518713, 0.7886751345948129], &[0.5, 0.5])
        };

        let mut max_strain = 0.0_f64;
        let mut total_energy = 0.0_f64;

        for ci in 0..cx {
            for cj in 0..cy {
                for ck in 0..cz {
                    let cell = ci * cy * cz + cj * cz + ck;
                    if self.cage.cell_empty()[cell] {
                        continue;
                    }
                    let alpha = self.cell_volume_fractions[cell];
                    if alpha <= 0.0 {
                        continue;
                    }
                    let gi0 = ci * order;
                    let gj0 = cj * order;
                    let gk0 = ck * order;

                    for (&qx, &wx) in q_pts.iter().zip(q_wts.iter()) {
                        for (&qy, &wy) in q_pts.iter().zip(q_wts.iter()) {
                            for (&qz, &wz) in q_pts.iter().zip(q_wts.iter()) {
                                let w_vol = cell_vol * alpha * wx * wy * wz;
                                let f_mat = self.cage.eval_cell_deformation_gradient(
                                    cell,
                                    [qx, qy, qz],
                                    lattice_positions,
                                )?;
                                let r_mat = polar_rotation_so3(f_mat);
                                // Corotational symmetric Biot strain E = 0.5*(R^T F + F^T R) - I.
                                let mut rtf = [[0.0_f64; 3]; 3];
                                for i in 0..3 {
                                    for j in 0..3 {
                                        rtf[i][j] = r_mat[0][i] * f_mat[0][j]
                                            + r_mat[1][i] * f_mat[1][j]
                                            + r_mat[2][i] * f_mat[2][j];
                                    }
                                }
                                let mut e_sym = [[0.0_f64; 3]; 3];
                                let mut frob2 = 0.0_f64;
                                for i in 0..3 {
                                    for j in 0..3 {
                                        let val = 0.5 * (rtf[i][j] + rtf[j][i])
                                            - if i == j { 1.0 } else { 0.0 };
                                        e_sym[i][j] = val;
                                        frob2 += val * val;
                                    }
                                }
                                let tr_e = e_sym[0][0] + e_sym[1][1] + e_sym[2][2];
                                max_strain = max_strain.max(det::sqrt(frob2));
                                total_energy +=
                                    w_vol * (self.lame_mu * frob2 + 0.5 * self.lame_lambda * tr_e * tr_e);

                                // First Piola-Kirchhoff stress P = R * (2*mu*E + lambda*tr(E)*I).
                                let mut s_mat = [[0.0_f64; 3]; 3];
                                for i in 0..3 {
                                    for j in 0..3 {
                                        s_mat[i][j] = 2.0 * self.lame_mu * e_sym[i][j]
                                            + if i == j { self.lame_lambda * tr_e } else { 0.0 };
                                    }
                                }
                                let mut p_mat = [[0.0_f64; 3]; 3];
                                for i in 0..3 {
                                    for j in 0..3 {
                                        p_mat[i][j] = r_mat[i][0] * s_mat[0][j]
                                            + r_mat[i][1] * s_mat[1][j]
                                            + r_mat[i][2] * s_mat[2][j];
                                    }
                                }

                                // Scatter nodal force f_a = -w_vol * P * grad_N_a.
                                let mut phi = [[0.0_f64; 3]; 3];
                                let mut dphi = [[0.0_f64; 3]; 3];
                                let loc = [qx, qy, qz];
                                for axis in 0..3 {
                                    for a in 0..=order {
                                        phi[axis][a] = lagrange_phi_1d(loc[axis], a, order_u8);
                                        dphi[axis][a] = lagrange_dphi_1d(loc[axis], a, order_u8)
                                            * inv_cell_size[axis];
                                    }
                                }
                                for li in 0..=order {
                                    let p0 = phi[0][li];
                                    let dp0 = dphi[0][li];
                                    let ni = (gi0 + li) * nyz;
                                    for lj in 0..=order {
                                        let p1 = phi[1][lj];
                                        let dp1 = dphi[1][lj];
                                        let nij = ni + (gj0 + lj) * nz;
                                        for lk in 0..=order {
                                            let p2 = phi[2][lk];
                                            let dp2 = dphi[2][lk];
                                            let g = [dp0 * p1 * p2, p0 * dp1 * p2, p0 * p1 * dp2];
                                            let nid = nij + gk0 + lk;
                                            for row in 0..3 {
                                                let pf = p_mat[row][0] * g[0]
                                                    + p_mat[row][1] * g[1]
                                                    + p_mat[row][2] * g[2];
                                                forces_out[nid][row] -= w_vol * pf;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if self.cage.mode().is_shell_tfi() {
            self.cage
                .scatter_tfi_forces_to_boundary_in_place(forces_out)?;
        }
        Ok((max_strain, total_energy))
    }
}

// ===========================================================================
// 2D Deformable Shells: H1 (Cr1Shell) + K2 (Crease Plasticity) + K3 (EdgeTri)
// + K6 (FlexPassiveContact) + L8 (Dynamic BVH Refit & 3-Way Self-Collision)
// ===========================================================================

/// Active 2D shell elasticity mode matching MJCF `<elasticity elastic2d="..."/>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlexCompShellElastic2d {
    /// Membrane stretching only ([`EdgeTriMesh`]).
    Stretch,
    /// Curved-rest $CR_1$ bending only ([`Cr1ShellModel`]).
    Bend,
    /// Coupled membrane stretching + curved-rest $CR_1$ bending.
    Both,
}

/// Topology generator for a 2D deformable shell ([`CompiledFlexCompShell`]).
#[derive(Clone, Debug, PartialEq)]
pub enum FlexCompShellTopology {
    /// Centered XY rectangular grid (`count = [nx, ny]`, `nx >= 2`, `ny >= 2`) with
    /// isotropic alternating-parity diagonals `(ix + iy) & 1` and MuJoCo `GridID`
    /// ordering `ix * ny + iy`.
    Grid {
        /// Grid vertex counts `[nx, ny]` (`>= 2` each).
        count: [usize; 2],
        /// Grid spacing `[dx, dy]` `[m]` (`> 0` each).
        spacing_m: [f64; 2],
    },
    /// Explicit 2D surface triangle mesh (supports arbitrary curved-rest shells).
    Direct {
        /// Local-frame rest vertex coordinates `[m]`.
        points: Vec<[f64; 3]>,
        /// Zero-based triangle vertex index triples.
        triangles: Vec<[usize; 3]>,
    },
}

/// Self-contained specification for compiling a 2D deformable shell from MJCF
/// `<flexcomp dim="2">` or native callers.
#[derive(Clone, Debug, PartialEq)]
pub struct FlexCompShellSpec {
    /// Mesh topology (`Grid` or `Direct`).
    pub topology: FlexCompShellTopology,
    /// World placement translation `[m]`.
    pub pos_m: [f64; 3],
    /// World placement orientation quaternion `[w, x, y, z]`.
    pub quat_wxyz: [f64; 4],
    /// Total physical shell mass `[kg]` (`> 0`, conserved identically across vertices).
    pub total_mass_kg: f64,
    /// Shell thickness `[m]` (`> 0`).
    pub thickness_m: f64,
    /// Nodal contact half-thickness / collision radius `[m]` (`>= 0`).
    pub contact_radius_m: f64,
    /// Additional contact activation margin `[m]` (`>= 0`).
    pub contact_margin_m: f64,
    /// Coulomb sliding friction coefficient (`>= 0`).
    pub friction_coeff: f64,
    /// Isotropic continuum elasticity (`E`, `nu`, Rayleigh damping `beta`).
    pub material: EdgeHyperMaterial,
    /// Active 2D elasticity mode (`Stretch`, `Bend`, or `Both`).
    pub elastic_mode: FlexCompShellElastic2d,
    /// Optional explicit orthotropic in-plane shear modulus `G_xy` `[Pa]` (`Some(> 0.0)`
    /// separates woven bias shear from warp/weft `young_modulus`, `Q3`).
    pub shear_modulus_pa: Option<f64>,
    /// Optional 2D membrane stretch yield strain `epsilon_y > 0` activating area-preserving
    /// 2D $J_2$ deviatoric stretch plasticity (`Q3`).
    pub stretch_yield_strain: Option<f64>,
    /// Optional surface bending yield strain `epsilon_y > 0` activating K2 wrapped
    /// dihedral-angle crease plasticity with First-Law energy dissipation.
    pub bend_yield_strain: Option<f64>,
    /// Uniform gravitational acceleration `[m/s^2]`.
    pub gravity_m_s2: [f64; 3],
    /// K6 passive contact compliance / damping parameters.
    pub contact_config: FlexPassiveContactConfig,
    /// Dirichlet pin selectors resolved onto shell vertices.
    pub pins: Vec<FlexCompPinSelector>,
    /// Whether to run L8 3-way dynamic BVH self-collision candidate detection each step.
    pub enable_self_collision_bvh: bool,
}

/// Diagnostic receipt returned by one implicit 2D shell step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlexCompShellStepReceipt {
    /// Post-step elastic membrane stretch potential energy `[J]`.
    pub membrane_energy_j: f64,
    /// Post-step elastic $CR_1$ bending potential energy `[J]`.
    pub bending_energy_j: f64,
    /// Pre-step Rayleigh bending dissipation power `[W]`.
    pub bending_damping_power_w: f64,
    /// First-Law plastic bending energy dissipated during this step's crease return map `[J]`.
    pub plastic_dissipated_j: f64,
    /// Number of interior edges that yielded plastically this step.
    pub yielded_edges: usize,
    /// K6 passive contact assembly diagnostics.
    pub contact: FlexContactAssemblyReceipt,
    /// H2 preconditioner factorization diagnostics.
    pub precond: HybridPrecondReceipt,
    /// PCG linear solve convergence report.
    pub pcg: HybridPcgReport,
    /// Total active normal contact force `[N]` across all K6 contacts this step.
    pub total_normal_force_n: f64,
    /// Number of non-adjacent overlapping triangle pairs reported by the refitted L8 dynamic BVH.
    pub self_overlap_candidates: usize,
    /// Post-step enclosed cavity volume `[m^3]` when a K7 polytropic gas cavity is attached.
    pub cavity_volume_m3: Option<f64>,
    /// Post-step cavity gauge pressure `p_abs(V) - p_atm` `[Pa]` when a K7 gas cavity is attached.
    pub cavity_gauge_pressure_pa: Option<f64>,
    /// Post-step conservative PV potential energy `[J]` when a K7 gas cavity is attached.
    pub cavity_gas_energy_j: Option<f64>,
}

/// Executable 2D deformable shell combining H1 (`Cr1ShellModel`), K2 (`Cr1PlasticState`),
/// K3 (`EdgeTriMesh`), K6 (`flex_passive_contact`), H2 (`HybridRigidBlockPrecond`),
/// and L8 zero-alloc dynamic `BodyBvh` refit & 3-way self-collision midphase.
#[derive(Clone, Debug)]
pub struct CompiledFlexCompShell {
    /// World-frame rest vertex positions `[m]`.
    pub world_rest_nodes: Vec<[f64; 3]>,
    /// Zero-based triangle connectivity.
    pub triangles: Vec<[usize; 3]>,
    /// Optional K3 2D membrane stretch model (`Stretch` or `Both`).
    pub membrane: Option<EdgeTriMesh>,
    /// Optional H1 curved-rest $CR_1$ bending model (`Bend` or `Both`).
    pub shell: Option<Cr1ShellModel>,
    /// Optional K2 per-edge wrapped dihedral crease plastic state.
    pub crease_plastic: Option<Cr1PlasticState>,
    /// Optional Q3 per-triangle 2D area-preserving stretch plastic state.
    pub stretch_plastic: Option<EdgeTriPlasticState>,
    /// Optional Q3 2D membrane stretch yield strain (`Some(> 0.0)`).
    pub stretch_yield_strain: Option<f64>,
    /// Area-lumped nodal masses `[kg]` summing identically to `total_mass_kg`.
    pub node_masses: Vec<f64>,
    /// Per-vertex Dirichlet pin mask.
    pub pinned: Vec<bool>,
    /// Current world-frame vertex positions `[m]`.
    pub pos: Vec<[f64; 3]>,
    /// Current world-frame vertex velocities `[m/s]`.
    pub vel: Vec<[f64; 3]>,
    /// Nodal contact radius `[m]`.
    pub contact_radius_m: f64,
    /// Contact activation margin `[m]`.
    pub contact_margin_m: f64,
    /// Coulomb friction coefficient.
    pub friction_coeff: f64,
    /// Uniform gravitational acceleration `[m/s^2]`.
    pub gravity_m_s2: [f64; 3],
    /// K6 passive contact parameters.
    pub contact_config: FlexPassiveContactConfig,
    /// Whether L8 3-way dynamic BVH self-collision midphase runs each step.
    pub enable_self_collision_bvh: bool,
    /// Persistent augmented-Lagrangian ground normal multipliers `[N]` per vertex.
    pub ground_al_multipliers_n: Vec<f64>,
    /// Dynamically refitted triangle BVH (L8).
    bvh: BodyBvh,
    bvh_self_stack: Vec<(u32, u32)>,
    bvh_self_pairs: Vec<(u32, u32)>,
    shell_ws: Option<Cr1ShellWorkspace>,
    pcg_ws: HybridPcgWorkspace,
    precond_cfg: HybridPrecondConfig,
    pcg_tol: f64,
    pcg_max_iters: usize,
    mem_forces: Vec<[f64; 3]>,
    bend_forces: Vec<[f64; 3]>,
    total_forces: Vec<[f64; 3]>,
    cavity_mesh: Option<ClosedCavityMesh>,
    cavity_card: Option<PolytropicGasCard>,
    cavity_ws: CavityGasWorkspace,
    cavity_rank1_u: Vec<f64>,
    cavity_rank1_z: Vec<f64>,
}

/// Assemble the guaranteed-PSD elastic tangent stiffness `K_mem` (`3N x 3N` CSR) for a
/// 2D [`EdgeTriMesh`] using material stiffness `2 Σ metric[e][f] g_e g_fᵀ` plus
/// tensile-only geometric stiffness `Σ max(t_e, 0) E_e ⊗ I₃`.
///
/// Matches exact central FD of `EdgeTriMesh::evaluate_into` at rest and stays strictly
/// symmetric PSD under arbitrary compression or folding.
///
/// # Errors
/// Refuses mismatched or non-finite vertex positions.
pub fn assemble_edge_tri_spd_tangent(
    mesh: &EdgeTriMesh,
    positions: &[[f64; 3]],
) -> Result<Csr, FlexContactStepError> {
    let n_nodes = positions.len();
    if n_nodes != mesh.vertex_count() {
        return Err(FlexContactStepError::LengthMismatch {
            field: "positions",
            expected: mesh.vertex_count(),
            actual: n_nodes,
        });
    }
    for (i, p) in positions.iter().enumerate() {
        if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
            return Err(FlexContactStepError::NonFinite {
                field: "positions",
                index: i,
            });
        }
    }
    let n_dof = 3 * n_nodes;
    let mut entries: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    let mut dummy_kv = vec![0.0_f64; n_dof];
    accumulate_edge_tri_metric_entries(mesh, positions, None, 1.0, 1.0, 0.0, &mut entries, &mut dummy_kv)?;
    Ok(btreemap_to_csr(n_dof, &entries))
}

#[allow(clippy::too_many_arguments)]
fn accumulate_edge_tri_metric_entries(
    mesh: &EdgeTriMesh,
    positions: &[[f64; 3]],
    velocities_for_shift: Option<&[[f64; 3]]>,
    material_weight: f64,
    geom_weight: f64,
    rhs_k_vel_scale: f64,
    entries: &mut BTreeMap<(usize, usize), f64>,
    rhs_k_vel_out: &mut [f64],
) -> Result<(), FlexContactStepError> {
    let n_nodes = positions.len();
    let mut g_edges = [[0.0_f64; 9]; 3];
    let mut k_mat_local = [[0.0_f64; 9]; 9];
    let mut k_local = [[0.0_f64; 9]; 9];
    let mut v_local = [0.0_f64; 9];

    for elem in mesh.elements() {
        for &vi in &elem.verts {
            if vi >= n_nodes {
                return Err(FlexContactStepError::InvalidConfiguration {
                    reason: "triangle vertex index exceeds positions.len()",
                });
            }
        }
        let mut s = [0.0_f64; 3];
        for e in 0..3 {
            g_edges[e].fill(0.0);
            let la = TRI_EDGES[e][0];
            let lb = TRI_EDGES[e][1];
            let pa = positions[elem.verts[la]];
            let pb = positions[elem.verts[lb]];
            let dx = pa[0] - pb[0];
            let dy = pa[1] - pb[1];
            let dz = pa[2] - pb[2];
            s[e] = (dx * dx + dy * dy + dz * dz) - elem.rest_lengths[e] * elem.rest_lengths[e];
            g_edges[e][3 * la] = dx;
            g_edges[e][3 * la + 1] = dy;
            g_edges[e][3 * la + 2] = dz;
            g_edges[e][3 * lb] = -dx;
            g_edges[e][3 * lb + 1] = -dy;
            g_edges[e][3 * lb + 2] = -dz;
        }

        for row in &mut k_mat_local {
            row.fill(0.0);
        }
        for e in 0..3 {
            for f in 0..3 {
                let c = 2.0 * elem.metric[e][f];
                if c == 0.0 {
                    continue;
                }
                for r in 0..9 {
                    let gr = c * g_edges[e][r];
                    if gr == 0.0 {
                        continue;
                    }
                    for col in 0..9 {
                        k_mat_local[r][col] += gr * g_edges[f][col];
                    }
                }
            }
        }

        for r in 0..9 {
            for c in 0..9 {
                k_local[r][c] = material_weight * k_mat_local[r][c];
            }
        }
        if geom_weight != 0.0 {
            for e in 0..3 {
                let mut tens = 0.0_f64;
                for a in 0..3 {
                    tens += elem.metric[e][a] * s[a];
                }
                let te = geom_weight * tens.max(0.0);
                if te <= 0.0 {
                    continue;
                }
                let la = TRI_EDGES[e][0];
                let lb = TRI_EDGES[e][1];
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

        let mut global_dofs = [0usize; 9];
        for l in 0..3 {
            let vi = elem.verts[l];
            global_dofs[3 * l] = 3 * vi;
            global_dofs[3 * l + 1] = 3 * vi + 1;
            global_dofs[3 * l + 2] = 3 * vi + 2;
        }
        for r in 0..9 {
            let gr = global_dofs[r];
            for c in 0..9 {
                let v = k_local[r][c];
                if v != 0.0 {
                    *entries.entry((gr, global_dofs[c])).or_insert(0.0) += v;
                }
            }
        }
        if let Some(vels) = velocities_for_shift
            && rhs_k_vel_scale != 0.0
        {
            for l in 0..3 {
                let v = vels[elem.verts[l]];
                v_local[3 * l] = v[0];
                v_local[3 * l + 1] = v[1];
                v_local[3 * l + 2] = v[2];
            }
            for r in 0..9 {
                let mut sum = 0.0_f64;
                for c in 0..9 {
                    sum += k_mat_local[r][c] * v_local[c];
                }
                rhs_k_vel_out[global_dofs[r]] += rhs_k_vel_scale * sum;
            }
        }
    }
    Ok(())
}

/// Assemble the exact Gauss–Newton symmetric PSD bending tangent `K_bend = Σ_T G_Tᵀ M_T G_T`
/// (`3N x 3N` CSR) for a [`Cr1ShellModel`].
///
/// Matches exact central FD of `Cr1ShellModel::evaluate_into` at the rest configuration
/// (where `dθ = 0`) and remains strictly symmetric positive-semidefinite for arbitrary
/// finite rotations and large folds (`|θ| -> π`).
///
/// # Errors
/// Refuses mismatched or non-finite vertex positions.
pub fn assemble_cr1_shell_spd_tangent(
    shell: &Cr1ShellModel,
    positions: &[[f64; 3]],
) -> Result<Csr, FlexContactStepError> {
    let n_nodes = positions.len();
    if n_nodes != shell.vertex_count() {
        return Err(FlexContactStepError::LengthMismatch {
            field: "positions",
            expected: shell.vertex_count(),
            actual: n_nodes,
        });
    }
    for (i, p) in positions.iter().enumerate() {
        if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
            return Err(FlexContactStepError::NonFinite {
                field: "positions",
                index: i,
            });
        }
    }
    let n_dof = 3 * n_nodes;
    let mut entries: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    let mut dummy_kv = vec![0.0_f64; n_dof];
    accumulate_cr1_shell_metric_entries(shell, positions, None, 1.0, 0.0, &mut entries, &mut dummy_kv);
    Ok(btreemap_to_csr(n_dof, &entries))
}

fn accumulate_cr1_shell_metric_entries(
    shell: &Cr1ShellModel,
    positions: &[[f64; 3]],
    velocities_for_shift: Option<&[[f64; 3]]>,
    metric_weight: f64,
    rhs_k_vel_scale: f64,
    entries: &mut BTreeMap<(usize, usize), f64>,
    rhs_k_vel_out: &mut [f64],
) {
    let flaps = shell.flaps();
    let nedge = flaps.len();
    let mut grads = vec![[[0.0_f64; 3]; 4]; nedge];
    let mut valid = vec![false; nedge];
    let mut verts_per_edge = vec![[0usize; 4]; nedge];

    for (e, flap) in flaps.iter().enumerate() {
        let Some(v3) = flap.flap_1 else {
            continue;
        };
        if let Some((_, g)) = dihedral_angle_grad(
            positions[flap.v0],
            positions[flap.v1],
            positions[flap.flap_0],
            positions[v3],
            true,
        ) {
            valid[e] = true;
            grads[e] = g;
            verts_per_edge[e] = [flap.v0, flap.v1, flap.flap_0, v3];
        }
    }

    let tri_edges = shell.tri_edges();
    let tri_stiff = shell.triangle_stiffness();
    for (t, &[e0, e1, e2]) in tri_edges.iter().enumerate() {
        let es = [e0, e1, e2];
        let mt = tri_stiff[t];
        let m3 = [
            [mt[0], mt[1], mt[2]],
            [mt[1], mt[3], mt[4]],
            [mt[2], mt[4], mt[5]],
        ];

        // Optional RHS shift `rhs_k_vel_scale * (G_T^T M_T G_T) v`.
        if let Some(vels) = velocities_for_shift
            && rhs_k_vel_scale != 0.0
        {
            let mut rate = [0.0_f64; 3];
            for a in 0..3 {
                let ea = es[a];
                if !valid[ea] {
                    continue;
                }
                let vs = verts_per_edge[ea];
                let ga = grads[ea];
                let mut r = 0.0_f64;
                for i in 0..4 {
                    let vv = vels[vs[i]];
                    r += ga[i][0] * vv[0] + ga[i][1] * vv[1] + ga[i][2] * vv[2];
                }
                rate[a] = r;
            }
            for a in 0..3 {
                let ea = es[a];
                if !valid[ea] {
                    continue;
                }
                let tau = m3[a][0] * rate[0] + m3[a][1] * rate[1] + m3[a][2] * rate[2];
                if tau == 0.0 {
                    continue;
                }
                let scaled = rhs_k_vel_scale * tau;
                let vs = verts_per_edge[ea];
                let ga = grads[ea];
                for i in 0..4 {
                    let base = 3 * vs[i];
                    rhs_k_vel_out[base] += scaled * ga[i][0];
                    rhs_k_vel_out[base + 1] += scaled * ga[i][1];
                    rhs_k_vel_out[base + 2] += scaled * ga[i][2];
                }
            }
        }

        if metric_weight == 0.0 {
            continue;
        }
        // Scatter `metric_weight * Σ_{a,b} M_T[a][b] * g_a g_b^T`.
        for a in 0..3 {
            let ea = es[a];
            if !valid[ea] {
                continue;
            }
            let va = verts_per_edge[ea];
            let ga = grads[ea];
            for b in 0..3 {
                let eb = es[b];
                if !valid[eb] {
                    continue;
                }
                let coeff = metric_weight * m3[a][b];
                if coeff == 0.0 {
                    continue;
                }
                let vb = verts_per_edge[eb];
                let gb = grads[eb];
                for i in 0..4 {
                    let row_base = 3 * va[i];
                    for j in 0..4 {
                        let col_base = 3 * vb[j];
                        for rx in 0..3 {
                            let gr = coeff * ga[i][rx];
                            if gr == 0.0 {
                                continue;
                            }
                            for cx in 0..3 {
                                let val = gr * gb[j][cx];
                                if val != 0.0 {
                                    *entries.entry((row_base + rx, col_base + cx)).or_insert(0.0) +=
                                        val;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Compile a 2D deformable shell specification ([`FlexCompShellSpec`]) into an executable
/// [`CompiledFlexCompShell`] wired to H1 (`Cr1ShellModel`), K2 (`Cr1PlasticState`),
/// K3 (`EdgeTriMesh`), K6 (`flex_passive_contact`), H2 (`HybridRigidBlockPrecond`), and
/// L8 zero-alloc dynamic `BodyBvh` refit & 3-way self-collision midphase.
///
/// # Errors
/// Refuses degenerate grids/triangles, non-positive mass or thickness, zero-norm quaternions,
/// invalid material/contact parameters, or out-of-range pin selectors.
#[allow(clippy::too_many_lines)]
pub fn compile_flexcomp_shell(
    spec: &FlexCompShellSpec,
) -> Result<CompiledFlexCompShell, FlexContactStepError> {
    spec.contact_config.validate()?;
    spec.material.validate()?;
    if !spec.total_mass_kg.is_finite() || spec.total_mass_kg <= 0.0 {
        return Err(FlexContactStepError::InvalidParameter {
            field: "total_mass_kg",
            value: spec.total_mass_kg,
        });
    }
    if !spec.thickness_m.is_finite() || spec.thickness_m <= 0.0 {
        return Err(FlexContactStepError::InvalidParameter {
            field: "thickness_m",
            value: spec.thickness_m,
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
    for axis in 0..3 {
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

    let (local_points, triangles, grid_dims) = match &spec.topology {
        FlexCompShellTopology::Grid { count, spacing_m } => {
            let [nx, ny] = *count;
            if nx < 2 || ny < 2 {
                return Err(FlexContactStepError::InvalidConfiguration {
                    reason: "2D shell grid requires count >= 2 on both x and y axes",
                });
            }
            for axis in 0..2 {
                if !spacing_m[axis].is_finite() || spacing_m[axis] <= 0.0 {
                    return Err(FlexContactStepError::InvalidParameter {
                        field: "spacing_m",
                        value: spacing_m[axis],
                    });
                }
            }
            let half_x = 0.5 * ((nx - 1) as f64) * spacing_m[0];
            let half_y = 0.5 * ((ny - 1) as f64) * spacing_m[1];
            let mut pts = Vec::with_capacity(nx * ny);
            for ix in 0..nx {
                for iy in 0..ny {
                    pts.push([
                        -half_x + (ix as f64) * spacing_m[0],
                        -half_y + (iy as f64) * spacing_m[1],
                        0.0,
                    ]);
                }
            }
            let gid = |ix: usize, iy: usize| -> usize { ix * ny + iy };
            let mut tris = Vec::with_capacity(2 * (nx - 1) * (ny - 1));
            for ix in 0..(nx - 1) {
                for iy in 0..(ny - 1) {
                    let v00 = gid(ix, iy);
                    let v10 = gid(ix + 1, iy);
                    let v01 = gid(ix, iy + 1);
                    let v11 = gid(ix + 1, iy + 1);
                    if ((ix + iy) & 1) == 0 {
                        tris.push([v00, v10, v11]);
                        tris.push([v00, v11, v01]);
                    } else {
                        tris.push([v00, v10, v01]);
                        tris.push([v10, v11, v01]);
                    }
                }
            }
            (pts, tris, Some([nx, ny]))
        }
        FlexCompShellTopology::Direct { points, triangles } => {
            if points.len() < 3 || triangles.is_empty() {
                return Err(FlexContactStepError::InvalidConfiguration {
                    reason: "direct 2D shell requires at least 3 vertices and 1 triangle",
                });
            }
            for (i, p) in points.iter().enumerate() {
                if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
                    return Err(FlexContactStepError::NonFinite {
                        field: "points",
                        index: i,
                    });
                }
            }
            (points.clone(), triangles.clone(), None)
        }
    };

    let world_rest_nodes: Vec<[f64; 3]> = local_points
        .iter()
        .map(|&p| {
            let r = rotate_vec3_unit_quat(quat, p);
            [r[0] + spec.pos_m[0], r[1] + spec.pos_m[1], r[2] + spec.pos_m[2]]
        })
        .collect();
    let n_nodes = world_rest_nodes.len();

    let membrane = match spec.elastic_mode {
        FlexCompShellElastic2d::Stretch | FlexCompShellElastic2d::Both => Some(
            EdgeTriMesh::from_rest_mesh_with_shear(
                &world_rest_nodes,
                &triangles,
                spec.material,
                spec.thickness_m,
                spec.shear_modulus_pa,
                None,
            )?,
        ),
        FlexCompShellElastic2d::Bend => None,
    };
    let stretch_plastic = membrane.as_ref().map(EdgeTriPlasticState::zero_for);
    let (shell, shell_ws, crease_plastic) = match spec.elastic_mode {
        FlexCompShellElastic2d::Bend | FlexCompShellElastic2d::Both => {
            let smat = Cr1ShellMaterial {
                young_modulus: spec.material.young_modulus,
                poisson_ratio: spec.material.poisson_ratio,
                thickness: spec.thickness_m,
                damping: spec.material.damping,
                yield_strain: spec.bend_yield_strain,
            };
            let sm = Cr1ShellModel::from_rest_mesh(&world_rest_nodes, &triangles, smat)?;
            let ws = Cr1ShellWorkspace::new(&sm);
            let ps = Cr1PlasticState::zero_for(&sm);
            (Some(sm), Some(ws), Some(ps))
        }
        FlexCompShellElastic2d::Stretch => (None, None, None),
    };

    // Exact area-weighted lumped vertex masses summing identically to spec.total_mass_kg.
    let mut node_areas = vec![0.0_f64; n_nodes];
    let mut total_area = 0.0_f64;
    for &[i0, i1, i2] in &triangles {
        if i0 >= n_nodes || i1 >= n_nodes || i2 >= n_nodes {
            return Err(FlexContactStepError::InvalidConfiguration {
                reason: "triangle vertex index out of range",
            });
        }
        let a = world_rest_nodes[i0];
        let b = world_rest_nodes[i1];
        let c = world_rest_nodes[i2];
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let cr = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        let area = 0.5 * det::sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]);
        if !area.is_finite() || area <= 1.0e-15 {
            return Err(FlexContactStepError::InvalidConfiguration {
                reason: "degenerate triangle with near-zero rest area",
            });
        }
        total_area += area;
        let third = area / 3.0;
        node_areas[i0] += third;
        node_areas[i1] += third;
        node_areas[i2] += third;
    }
    let areal_density = spec.total_mass_kg / total_area;
    let mut node_masses = Vec::with_capacity(n_nodes);
    for (i, &na) in node_areas.iter().enumerate() {
        let m = areal_density * na;
        if !m.is_finite() || m <= 0.0 {
            return Err(FlexContactStepError::InvalidParameter {
                field: "lumped_node_mass",
                value: if m.is_finite() { i as f64 } else { m },
            });
        }
        node_masses.push(m);
    }

    // Resolve Dirichlet pins onto vertices.
    let mut pinned = vec![false; n_nodes];
    for &pin in &spec.pins {
        match pin {
            FlexCompPinSelector::Id(id) => {
                if id >= n_nodes {
                    return Err(FlexContactStepError::InvalidConfiguration {
                        reason: "pin id out of range for 2D shell vertex count",
                    });
                }
                pinned[id] = true;
            }
            FlexCompPinSelector::Range(start, end) => {
                if start > end || end >= n_nodes {
                    return Err(FlexContactStepError::InvalidConfiguration {
                        reason: "pin range out of range for 2D shell vertex count",
                    });
                }
                for slot in &mut pinned[start..=end] {
                    *slot = true;
                }
            }
            FlexCompPinSelector::Grid([ix, iy, iz]) => {
                let Some([nx, ny]) = grid_dims else {
                    return Err(FlexContactStepError::InvalidConfiguration {
                        reason: "grid pin selector requires 2D Grid shell topology",
                    });
                };
                if ix >= nx || iy >= ny || iz != 0 {
                    return Err(FlexContactStepError::InvalidConfiguration {
                        reason: "2D shell pin grid coordinate out of range",
                    });
                }
                pinned[ix * ny + iy] = true;
            }
            FlexCompPinSelector::GridRange([i0, j0, k0], [i1, j1, k1]) => {
                let Some([nx, ny]) = grid_dims else {
                    return Err(FlexContactStepError::InvalidConfiguration {
                        reason: "gridrange pin selector requires 2D Grid shell topology",
                    });
                };
                if i0 > i1 || j0 > j1 || k0 > k1 || i1 >= nx || j1 >= ny || k1 != 0 {
                    return Err(FlexContactStepError::InvalidConfiguration {
                        reason: "2D shell pin gridrange out of range",
                    });
                }
                for ix in i0..=i1 {
                    for iy in j0..=j1 {
                        pinned[ix * ny + iy] = true;
                    }
                }
            }
        }
    }

    let bvh_pad = spec.contact_radius_m + spec.contact_margin_m;
    let bvh = BodyBvh::build_from_fixed_elements(&world_rest_nodes, &triangles, bvh_pad, 1, 1)?;
    let n_dof = 3 * n_nodes;
    let bvh_depth = bvh.max_depth();

    Ok(CompiledFlexCompShell {
        pos: world_rest_nodes.clone(),
        vel: vec![[0.0; 3]; n_nodes],
        world_rest_nodes,
        triangles,
        membrane,
        shell,
        crease_plastic,
        stretch_plastic,
        stretch_yield_strain: spec.stretch_yield_strain,
        node_masses,
        pinned,
        contact_radius_m: spec.contact_radius_m,
        contact_margin_m: spec.contact_margin_m,
        friction_coeff: spec.friction_coeff,
        gravity_m_s2: spec.gravity_m_s2,
        contact_config: spec.contact_config,
        enable_self_collision_bvh: spec.enable_self_collision_bvh,
        ground_al_multipliers_n: vec![0.0; n_nodes],
        bvh,
        bvh_self_stack: Vec::with_capacity(2 * bvh_depth + 16),
        bvh_self_pairs: Vec::new(),
        shell_ws,
        pcg_ws: HybridPcgWorkspace::with_len(n_dof),
        precond_cfg: HybridPrecondConfig::default(),
        pcg_tol: 1.0e-10,
        pcg_max_iters: 256,
        mem_forces: vec![[0.0; 3]; n_nodes],
        bend_forces: vec![[0.0; 3]; n_nodes],
        total_forces: vec![[0.0; 3]; n_nodes],
        cavity_mesh: None,
        cavity_card: None,
        cavity_ws: CavityGasWorkspace::default(),
        cavity_rank1_u: Vec::new(),
        cavity_rank1_z: Vec::new(),
    })
}

impl CompiledFlexCompShell {
    /// Total lumped mass `[kg]` across all shell vertices.
    #[must_use]
    pub fn total_mass_kg(&self) -> f64 {
        self.node_masses.iter().sum()
    }

    /// Current mass-weighted center of mass in world coordinates `[m]`.
    #[must_use]
    pub fn center_of_mass_m(&self) -> [f64; 3] {
        let mut m_sum = 0.0_f64;
        let mut com = [0.0; 3];
        for (&m, p) in self.node_masses.iter().zip(self.pos.iter()) {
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

    /// Dynamically refitted triangle BVH (updated in place after every step).
    #[must_use]
    pub const fn bvh(&self) -> &BodyBvh {
        &self.bvh
    }

    /// Non-adjacent overlapping triangle index pairs `(t_a < t_b)` from the most recent
    /// L8 3-way dynamic BVH self-collision midphase pass.
    #[must_use]
    pub fn self_overlap_pairs(&self) -> &[(u32, u32)] {
        &self.bvh_self_pairs
    }

    /// Attach a K7 closed-cavity polytropic gas law (`p * V^gamma = const`) to this 2D shell.
    ///
    /// Validates that the shell triangle mesh forms a closed, consistently outward-oriented
    /// manifold with strictly positive current enclosed volume before activating pneumatic
    /// pressure forces and the exact rank-1 implicit bulk tangent (solved via Sherman-Morrison).
    ///
    /// # Errors
    /// Refuses open/non-manifold meshes, invalid gas parameters, or non-positive enclosed volume.
    pub fn attach_cavity_gas(
        &mut self,
        card: PolytropicGasCard,
    ) -> Result<CavityGasState, FlexContactStepError> {
        let n_nodes = self.pos.len();
        let mesh = ClosedCavityMesh::new(n_nodes, self.triangles.clone())?;
        let mut ws = CavityGasWorkspace::with_vertex_capacity(n_nodes);
        let state = evaluate_cavity_gas_state(&mesh, &card, &self.pos, &mut ws)?;
        self.cavity_mesh = Some(mesh);
        self.cavity_card = Some(card);
        self.cavity_ws = ws;
        self.cavity_rank1_u.resize(3 * n_nodes, 0.0);
        self.cavity_rank1_z.resize(3 * n_nodes, 0.0);
        Ok(state)
    }

    /// Update the active K7 polytropic gas card at runtime (e.g. pneumatic inflation/deflation
    /// actuation of soft robotic fingers, bellows, or cushions).
    ///
    /// # Errors
    /// Refuses if no cavity gas is currently attached, or if `card` or current volume is invalid.
    pub fn set_cavity_gas_card(
        &mut self,
        card: PolytropicGasCard,
    ) -> Result<CavityGasState, FlexContactStepError> {
        let Some(ref mesh) = self.cavity_mesh else {
            return Err(FlexContactStepError::InvalidConfiguration {
                reason: "cannot update cavity gas card before attach_cavity_gas",
            });
        };
        let state = evaluate_cavity_gas_state(mesh, &card, &self.pos, &mut self.cavity_ws)?;
        self.cavity_card = Some(card);
        Ok(state)
    }

    /// Detach any active K7 polytropic gas cavity from this shell.
    pub fn detach_cavity_gas(&mut self) {
        self.cavity_mesh = None;
        self.cavity_card = None;
    }

    /// Currently attached K7 polytropic gas card, if any.
    #[must_use]
    pub const fn cavity_gas_card(&self) -> Option<PolytropicGasCard> {
        self.cavity_card
    }

    /// Evaluate the current K7 polytropic gas state (`volume`, `pressure`, `energy`, `bulk_modulus`),
    /// returning `Ok(None)` when no cavity gas is attached.
    ///
    /// # Errors
    /// Refuses non-finite positions or collapsed/inverted cavity volume.
    pub fn cavity_gas_state(&mut self) -> Result<Option<CavityGasState>, FlexContactStepError> {
        match (&self.cavity_mesh, &self.cavity_card) {
            (Some(mesh), Some(card)) => {
                Ok(Some(evaluate_cavity_gas_state(mesh, card, &self.pos, &mut self.cavity_ws)?))
            }
            _ => Ok(None),
        }
    }

    /// Advance the 2D deformable shell by `dt_s` under caller-supplied K6 passive contacts
    /// and optional external nodal forces.
    ///
    /// Solves the strictly SPD backward-Euler velocity-acceleration system
    /// `(M + (h β + h²) K_mem + (h β + h²) K_bend + ΔM_contact) a = f_total - h (K_mem + K_bend) v - h K_con_n v`
    /// via H2 block-Cholesky PCG, updates `(v, x)`, applies the K2 wrapped dihedral crease
    /// plastic return map, and refits the L8 dynamic BVH in place.
    ///
    /// # Errors
    /// Refuses non-positive `dt_s`, mismatched external forces, non-finite inputs, or solver failures.
    #[allow(clippy::too_many_lines)]
    pub fn step_with_contacts(
        &mut self,
        dt_s: f64,
        contacts: &[FlexPassiveContactSpec],
        ext_forces: Option<&[[f64; 3]]>,
        evals_out: Option<&mut Vec<FlexPassiveContactEval>>,
    ) -> Result<FlexCompShellStepReceipt, FlexContactStepError> {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(FlexContactStepError::InvalidParameter {
                field: "dt_s",
                value: dt_s,
            });
        }
        let n_nodes = self.pos.len();
        let n_dof = 3 * n_nodes;
        if let Some(ext) = ext_forces {
            if ext.len() != n_nodes {
                return Err(FlexContactStepError::LengthMismatch {
                    field: "ext_forces",
                    expected: n_nodes,
                    actual: ext.len(),
                });
            }
            for (i, f) in ext.iter().enumerate() {
                if !(f[0].is_finite() && f[1].is_finite() && f[2].is_finite()) {
                    return Err(FlexContactStepError::NonFinite {
                        field: "ext_forces",
                        index: i,
                    });
                }
            }
        }

        // 1. Evaluate internal elastic + Rayleigh damping forces (membrane + CR1 bending).
        self.total_forces.fill([0.0; 3]);
        if let Some(ref mem) = self.membrane {
            let _ = mem.evaluate_with_plastic_into(
                &self.pos,
                Some(&self.vel),
                self.stretch_plastic.as_ref(),
                dt_s,
                &mut self.mem_forces,
            )?;
            for i in 0..n_nodes {
                self.total_forces[i][0] += self.mem_forces[i][0];
                self.total_forces[i][1] += self.mem_forces[i][1];
                self.total_forces[i][2] += self.mem_forces[i][2];
            }
        }
        let mut bending_damping_power_w = 0.0_f64;
        if let (Some(sh), Some(sws)) = (&self.shell, &mut self.shell_ws) {
            let rec: Cr1ShellEvalReceipt = sh.evaluate_into(
                &self.pos,
                Some(&self.vel),
                self.crease_plastic.as_ref(),
                sws,
                &mut self.bend_forces,
            )?;
            bending_damping_power_w = rec.damping_power_w;
            for i in 0..n_nodes {
                self.total_forces[i][0] += self.bend_forces[i][0];
                self.total_forces[i][1] += self.bend_forces[i][1];
                self.total_forces[i][2] += self.bend_forces[i][2];
            }
        }

        let mut cavity_bulk_over_v = 0.0_f64;
        if let (Some(cmesh), Some(ccard)) = (&self.cavity_mesh, &self.cavity_card) {
            let pre_cav = accumulate_cavity_gas_forces_into(
                cmesh,
                ccard,
                &self.pos,
                &mut self.cavity_ws,
                &mut self.total_forces,
            )?;
            cavity_bulk_over_v = pre_cav.bulk_modulus_pa / pre_cav.volume_m3;
        }

        // 2. Assemble SPD backward-Euler metric + RHS.
        let mut entries: BTreeMap<(usize, usize), f64> = BTreeMap::new();
        for i in 0..n_nodes {
            let m = self.node_masses[i];
            for axis in 0..3 {
                entries.insert((3 * i + axis, 3 * i + axis), m);
            }
        }
        let mut rhs = vec![0.0_f64; n_dof];
        for i in 0..n_nodes {
            let m = self.node_masses[i];
            let ext = ext_forces.map_or([0.0; 3], |f| f[i]);
            for axis in 0..3 {
                rhs[3 * i + axis] = self.total_forces[i][axis] + m * self.gravity_m_s2[axis] + ext[axis];
            }
        }

        let mut rhs_k_vel = vec![0.0_f64; n_dof];
        if let Some(ref mem) = self.membrane {
            let beta = mem.material().damping;
            let mat_w = dt_s * beta + dt_s * dt_s;
            let geom_w = dt_s * dt_s;
            accumulate_edge_tri_metric_entries(
                mem,
                &self.pos,
                Some(&self.vel),
                mat_w,
                geom_w,
                dt_s,
                &mut entries,
                &mut rhs_k_vel,
            )?;
        }
        if let Some(ref sh) = self.shell {
            let beta = sh.material().damping;
            let bend_w = dt_s * beta + dt_s * dt_s;
            accumulate_cr1_shell_metric_entries(
                sh,
                &self.pos,
                Some(&self.vel),
                bend_w,
                dt_s,
                &mut entries,
                &mut rhs_k_vel,
            );
        }
        for d in 0..n_dof {
            rhs[d] -= rhs_k_vel[d];
        }

        // 2b. Fold K7 rank-1 pneumatic bulk gas RHS velocity shift `-h * k_bulk * (g · v) * g`
        //     and prepare exact Sherman-Morrison rank-1 vector `u = (h * sqrt(k_bulk)) * g`
        //     (zeroed on pinned DOFs) for `(A + u u^T) a = rhs`.
        let mut cavity_u_norm_sq = 0.0_f64;
        if cavity_bulk_over_v > 0.0 {
            let g_vec = self.cavity_ws.volume_grad();
            let mut g_dot_v = 0.0_f64;
            for i in 0..n_nodes {
                if self.pinned[i] {
                    continue;
                }
                g_dot_v += g_vec[i][0] * self.vel[i][0]
                    + g_vec[i][1] * self.vel[i][1]
                    + g_vec[i][2] * self.vel[i][2];
            }
            let rhs_shift = dt_s * cavity_bulk_over_v * g_dot_v;
            let u_scale = dt_s * det::sqrt(cavity_bulk_over_v);
            self.cavity_rank1_u.resize(n_dof, 0.0);
            self.cavity_rank1_z.resize(n_dof, 0.0);
            for i in 0..n_nodes {
                if self.pinned[i] {
                    self.cavity_rank1_u[3 * i] = 0.0;
                    self.cavity_rank1_u[3 * i + 1] = 0.0;
                    self.cavity_rank1_u[3 * i + 2] = 0.0;
                    continue;
                }
                for axis in 0..3 {
                    let g = g_vec[i][axis];
                    rhs[3 * i + axis] -= rhs_shift * g;
                    let u = u_scale * g;
                    self.cavity_rank1_u[3 * i + axis] = u;
                    cavity_u_norm_sq += u * u;
                }
            }
        }

        // 3. Fold K6 metric-carried passive contacts into SPD metric and RHS (including
        //    exact backward-Euler normal stiffness shift `-h * k * (n · v_rel) * n`).
        let mut qfrc_contact = vec![0.0_f64; n_dof];
        let mut local_evals = Vec::with_capacity(contacts.len());
        let (contact_csr, contact_rec) = assemble_flex_passive_contact_metric_and_rhs(
            n_dof,
            contacts,
            dt_s,
            self.contact_config,
            &mut qfrc_contact,
            Some(&mut local_evals),
        )?;
        for d in 0..n_dof {
            rhs[d] += qfrc_contact[d];
        }
        let mut total_normal_force_n = 0.0_f64;
        let mut stencil = Vec::new();
        for (spec, ev) in contacts.iter().zip(local_evals.iter()) {
            if ev.active {
                total_normal_force_n += ev.normal_force_n;
            }
            if ev.active && ev.stiffness_k > 0.0 {
                let n = spec.normal;
                let n_norm = det::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
                if n_norm > 0.0 {
                    let nu = [n[0] / n_norm, n[1] / n_norm, n[2] / n_norm];
                    let vn = spec.rel_vel_m_s[0] * nu[0]
                        + spec.rel_vel_m_s[1] * nu[1]
                        + spec.rel_vel_m_s[2] * nu[2];
                    // Critical normal contact damping c_n = 2 * sqrt(k * m_eff) dissipates
                    // impact bounce on 2D shells (which have zero bulk out-of-plane Rayleigh
                    // damping) while vanishing identically at static rest (v_n = 0).
                    let m_eff = fs_contact::flex_passive_contact::flex_contact_effective_mass(
                        &spec.side_a,
                        &spec.side_b,
                        spec.pair_multiplicity.max(1),
                    );
                    let c_n = if m_eff > 0.0 {
                        2.0 * det::sqrt(ev.stiffness_k * m_eff)
                    } else {
                        0.0
                    };
                    let shift_mag = -(dt_s * ev.stiffness_k + c_n) * vn;
                    let shift_vec = [shift_mag * nu[0], shift_mag * nu[1], shift_mag * nu[2]];
                    stencil.clear();
                    push_side_stencil(&spec.side_a, -1.0, &mut stencil);
                    push_side_stencil(&spec.side_b, 1.0, &mut stencil);
                    for &(dof_start, s_p) in &stencil {
                        rhs[dof_start] += s_p * shift_vec[0];
                        rhs[dof_start + 1] += s_p * shift_vec[1];
                        rhs[dof_start + 2] += s_p * shift_vec[2];
                    }
                    if c_n > 0.0 {
                        let hc = dt_s * c_n;
                        for &(da, sa) in &stencil {
                            for &(db, sb) in &stencil {
                                let w = hc * sa * sb;
                                for r in 0..3 {
                                    for c in 0..3 {
                                        let v = w * nu[r] * nu[c];
                                        if v != 0.0 {
                                            *entries.entry((da + r, db + c)).or_insert(0.0) += v;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        for r in 0..contact_csr.nrows() {
            let (cols, vals) = contact_csr.row(r);
            for (&c, &v) in cols.iter().zip(vals.iter()) {
                if v != 0.0 {
                    *entries.entry((r, c)).or_insert(0.0) += v;
                }
            }
        }
        if let Some(out) = evals_out {
            *out = local_evals;
        }

        // 4. Enforce Dirichlet pins by row/column elimination (unit diagonal, zero RHS).
        if self.pinned.iter().any(|&p| p) {
            entries.retain(|&(r, c), _| !self.pinned[r / 3] && !self.pinned[c / 3]);
            for i in 0..n_nodes {
                if self.pinned[i] {
                    for axis in 0..3 {
                        let d = 3 * i + axis;
                        entries.insert((d, d), 1.0);
                        rhs[d] = 0.0;
                    }
                }
            }
        }

        // 5. Factor H2 3x3 block Cholesky preconditioner and solve via PCG.
        let (row_ptr, col_idx, values) = btreemap_to_raw_csr(n_dof, &entries);
        let raw_csr = RawCsrView {
            nrows: n_dof,
            ncols: n_dof,
            row_ptr: &row_ptr,
            col_idx: &col_idx,
            values: &values,
        };
        let partition = DofPartition {
            rigid_blocks: Vec::new(),
            deformable_triples: (0..n_nodes).map(|i| 3 * i).collect(),
        };
        let precond = HybridRigidBlockPrecond::from_raw_csr(raw_csr, &partition, self.precond_cfg)?;
        let precond_rec = precond.receipt();
        let mut acc = vec![0.0_f64; n_dof];
        let mut pcg = pcg_hybrid_rigid_block(
            raw_csr,
            &precond,
            &rhs,
            &mut acc,
            self.pcg_tol,
            self.pcg_max_iters,
            &mut self.pcg_ws,
        )?;
        if cavity_u_norm_sq > 0.0 {
            // Exact Sherman-Morrison solve for `(A + u u^T) a = rhs`:
            //   A a_0 = rhs, A z = u  =>  a = a_0 - ((u · a_0) / (1 + u · z)) z.
            // Because A is strictly SPD, u · z = u^T A^{-1} u >= 0, so the denominator
            // is strictly >= 1.0 and zero dense CSR fill-in is introduced for any mesh size.
            self.cavity_rank1_z.fill(0.0);
            let pcg_z = pcg_hybrid_rigid_block(
                raw_csr,
                &precond,
                &self.cavity_rank1_u,
                &mut self.cavity_rank1_z,
                self.pcg_tol,
                self.pcg_max_iters,
                &mut self.pcg_ws,
            )?;
            let mut u_dot_a0 = 0.0_f64;
            let mut u_dot_z = 0.0_f64;
            for d in 0..n_dof {
                let u = self.cavity_rank1_u[d];
                u_dot_a0 += u * acc[d];
                u_dot_z += u * self.cavity_rank1_z[d];
            }
            let denom = 1.0 + u_dot_z.max(0.0);
            let alpha = u_dot_a0 / denom;
            for d in 0..n_dof {
                acc[d] -= alpha * self.cavity_rank1_z[d];
            }
            pcg.iterations += pcg_z.iterations;
            pcg.converged = pcg.converged && pcg_z.converged;
            if pcg_z.relative_residual > pcg.relative_residual {
                pcg.relative_residual = pcg_z.relative_residual;
            }
        }

        // 6. Advance semi-implicit backward-Euler velocity and position.
        for i in 0..n_nodes {
            if self.pinned[i] {
                self.vel[i] = [0.0; 3];
                continue;
            }
            for axis in 0..3 {
                let vn = self.vel[i][axis] + dt_s * acc[3 * i + axis];
                self.vel[i][axis] = vn;
                self.pos[i][axis] += dt_s * vn;
            }
        }

        // 7. Apply K2 wrapped dihedral crease + Q3 2D membrane stretch plasticity return maps.
        let mut plastic_dissipated_j = 0.0_f64;
        let mut yielded_edges = 0usize;
        if let (Some(sh), Some(ps), Some(sws)) =
            (&self.shell, &mut self.crease_plastic, &mut self.shell_ws)
        {
            let prec: Cr1PlasticReceipt =
                sh.apply_crease_plastic_return_map(&self.pos, ps, sws)?;
            plastic_dissipated_j += prec.plastic_dissipated_j;
            yielded_edges += prec.yielded_edges;
        }
        if let (Some(mem), Some(ps), Some(y_stretch)) = (
            &self.membrane,
            &mut self.stretch_plastic,
            self.stretch_yield_strain,
        ) {
            let prec = mem.apply_stretch_plastic_return_map(&self.pos, y_stretch, ps)?;
            plastic_dissipated_j += prec.plastic_dissipated_j;
            yielded_edges += prec.yielded_elements;
        }

        // 8. Evaluate post-step energies.
        let membrane_energy_j = if let Some(ref mem) = self.membrane {
            mem.evaluate_with_plastic_into(
                &self.pos,
                None,
                self.stretch_plastic.as_ref(),
                0.0,
                &mut self.mem_forces,
            )?
        } else {
            0.0
        };
        let bending_energy_j = if let (Some(sh), Some(sws)) = (&self.shell, &mut self.shell_ws) {
            sh.bending_energy(&self.pos, self.crease_plastic.as_ref(), sws)?
        } else {
            0.0
        };

        let (cavity_volume_m3, cavity_gauge_pressure_pa, cavity_gas_energy_j) =
            if let (Some(cmesh), Some(ccard)) = (&self.cavity_mesh, &self.cavity_card) {
                let post_cav =
                    evaluate_cavity_gas_state(cmesh, ccard, &self.pos, &mut self.cavity_ws)?;
                (
                    Some(post_cav.volume_m3),
                    Some(post_cav.gauge_pressure_pa),
                    Some(post_cav.potential_energy_j),
                )
            } else {
                (None, None, None)
            };

        // 9. Zero-alloc L8 reverse-preorder dynamic BVH refit & 3-way self-collision midphase.
        let bvh_pad = self.contact_radius_m + self.contact_margin_m;
        self.bvh
            .refit_from_fixed_elements(&self.pos, &self.triangles, bvh_pad)?;
        self.bvh_self_pairs.clear();
        if self.enable_self_collision_bvh {
            let tris = &self.triangles;
            let pinned = &self.pinned;
            self.bvh.query_self_overlaps_with_scratch(
                0.0,
                |ta, tb| {
                    let a = tris[ta as usize];
                    let b = tris[tb as usize];
                    // Skip topologically adjacent triangles sharing any vertex or pairs where both are fully pinned.
                    let adj = a.iter().any(|va| b.contains(va));
                    let both_pinned = a.iter().all(|&v| pinned[v]) && b.iter().all(|&v| pinned[v]);
                    adj || both_pinned
                },
                &mut self.bvh_self_stack,
                &mut self.bvh_self_pairs,
            )?;
        }

        Ok(FlexCompShellStepReceipt {
            membrane_energy_j,
            bending_energy_j,
            bending_damping_power_w,
            plastic_dissipated_j,
            yielded_edges,
            contact: contact_rec,
            precond: precond_rec,
            pcg,
            total_normal_force_n,
            self_overlap_candidates: self.bvh_self_pairs.len(),
            cavity_volume_m3,
            cavity_gauge_pressure_pa,
            cavity_gas_energy_j,
        })
    }

    /// Advance the 2D deformable shell by `dt_s` over a horizontal rigid ground plane
    /// `z = plane_z_m` (normal `+z`) using K6 metric-carried AL normal + lagged Coulomb
    /// friction contacts with under-relaxed Uzawa dual updates (`alpha = 0.25`).
    ///
    /// # Errors
    /// Refuses non-finite `plane_z_m`, invalid `dt_s`, or solver failures.
    pub fn step_with_ground_plane(
        &mut self,
        dt_s: f64,
        plane_z_m: f64,
        ext_forces: Option<&[[f64; 3]]>,
    ) -> Result<FlexCompShellStepReceipt, FlexContactStepError> {
        if !plane_z_m.is_finite() {
            return Err(FlexContactStepError::InvalidParameter {
                field: "plane_z_m",
                value: plane_z_m,
            });
        }
        let n_nodes = self.pos.len();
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
            let gap_m = (self.pos[i][2] - self.contact_radius_m) - plane_z_m;
            if gap_m <= self.contact_margin_m || self.ground_al_multipliers_n[i] > 0.0 {
                active_indices.push(i);
            } else {
                self.ground_al_multipliers_n[i] = 0.0;
            }
        }
        let mult = n_dyn.max(1);
        let quad_w = if n_dyn > 0 { 1.0 / (n_dyn as f64) } else { 1.0 };
        let mut contacts = Vec::with_capacity(active_indices.len());
        for &i in &active_indices {
            let gap_m = (self.pos[i][2] - self.contact_radius_m) - plane_z_m;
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
                rel_vel_m_s: self.vel[i],
                lambda_n: self.ground_al_multipliers_n[i],
                friction_mu: self.friction_coeff,
                pair_multiplicity: mult,
            });
        }
        let mut evals = Vec::with_capacity(contacts.len());
        let receipt = self.step_with_contacts(dt_s, &contacts, ext_forces, Some(&mut evals))?;
        // Quasi-static AL dual refinement: update persistent multipliers only once a
        // vertex has damped below 1e-3 m/s normal speed so lagged dual updates never
        // pump energy into dynamic impact bounces (while still driving static gap -> 0).
        const AL_DUAL_RELAXATION: f64 = 0.10;
        const QUASI_STATIC_VN_M_S: f64 = 1.0e-3;
        for (&node_idx, ev) in active_indices.iter().zip(evals.iter()) {
            let gap_post = (self.pos[node_idx][2] - self.contact_radius_m) - plane_z_m;
            if gap_post > self.contact_margin_m {
                self.ground_al_multipliers_n[node_idx] = 0.0;
            } else if self.vel[node_idx][2].abs() <= QUASI_STATIC_VN_M_S {
                let lam_old = self.ground_al_multipliers_n[node_idx];
                let lam_target =
                    flex_contact_al_multiplier_update(ev.stiffness_k, gap_post, lam_old);
                self.ground_al_multipliers_n[node_idx] =
                    (1.0 - AL_DUAL_RELAXATION) * lam_old + AL_DUAL_RELAXATION * lam_target;
            }
        }
        Ok(receipt)
    }
}

#[cfg(feature = "der-rods")]
/// Declarative specification for compiling a 1D Discrete Elastic Rod (`<flexcomp dim="1">`)
/// into an executable [`CompiledFlexCompRod`].
#[derive(Clone, Debug, PartialEq)]
pub struct FlexCompRodSpec {
    /// Ordered centerline vertex positions in world frame `[m]` (`len >= 3`).
    pub rest_positions: Vec<[f64; 3]>,
    /// Circular cable/rod cross-section radius `[m]` (`> 0`).
    pub radius_m: f64,
    /// Total rod mass `[kg]` (`> 0`).
    pub total_mass_kg: f64,
    /// Young's modulus `E` `[Pa]` (`> 0`).
    pub young_modulus_pa: f64,
    /// Poisson's ratio `nu` in `(-1, 0.5)` (`G = E / (2 (1 + nu))`).
    pub poisson_ratio: f64,
    /// Optional explicit torsional shear modulus `G` `[Pa]` (`Some(> 0.0)` overrides
    /// `E / (2 (1 + nu))`, `Q3`).
    pub shear_modulus_pa: Option<f64>,
    /// Optional combined bend+torsion von Mises yield stress `sigma_y` `[Pa]` (`Some(> 0.0)`
    /// activates Q3 permanent kink/twist return mapping).
    pub bend_yield_stress_pa: Option<f64>,
    /// Stiffness-proportional Rayleigh damping `beta` `[s]` (`>= 0`).
    pub damping_beta_s: f64,
    /// Mass-proportional Rayleigh damping `alpha` `[1/s]` (`>= 0`).
    pub damping_alpha_per_s: f64,
    /// Uniform gravity acceleration `[m/s^2]`.
    pub gravity_m_s2: [f64; 3],
    /// Contact margin `[m]` (`>= 0`).
    pub contact_margin_m: f64,
    /// Coulomb friction coefficient (`>= 0`).
    pub friction_coeff: f64,
    /// Metric-carried passive contact tuning parameters.
    pub contact_config: FlexPassiveContactConfig,
    /// Vertex indices pinned to the parent body (or world).
    pub pinned_vertices: Vec<usize>,
}

#[cfg(feature = "der-rods")]
/// Step diagnostic receipt for [`CompiledFlexCompRod::step_with_contacts`].
#[derive(Clone, Debug, PartialEq)]
pub struct FlexCompRodStepReceipt {
    /// Underlying `DerCableComponent` banded-Cholesky step receipt.
    pub der: DerStepReport,
    /// Number of active contacts this step.
    pub active_contacts: usize,
    /// Total normal contact force magnitude `[N]` summed over active contacts.
    pub total_normal_force_n: f64,
    /// First-Law plastic energy dissipated by 1D DER bend+torsion yield this step `[J]` (`Q3`).
    pub plastic_dissipated_j: f64,
    /// Number of interior rod hinges that yielded plastically this step (`Q3`).
    pub yielded_hinges: usize,
}

#[cfg(feature = "der-rods")]
/// Executable 1D Discrete Elastic Rod (`fs-solid::der_rod`) coupled with K6
/// metric-carried passive contacts and moving rigid-body `<pin>` anchors.
#[derive(Clone, Debug)]
pub struct CompiledFlexCompRod {
    /// Underlying Bergou/Bishop-frame 1D DER component.
    pub component: DerCableComponent,
    /// Current dynamic rod state (positions, velocities, axial twists, Bishop frames).
    pub state: DerCableState,
    /// Scratch buffer for pure zero-warm-alloc stepping.
    scratch_next: DerCableState,
    /// Optional combined bend+torsion von Mises yield stress `[Pa]` (`Q3`).
    pub bend_yield_stress_pa: Option<f64>,
    /// Lumped translational vertex masses `[kg]` (`len == n_vert`).
    pub node_masses: Vec<f64>,
    /// Per-vertex pin mask (`true` = kinematically prescribed by parent body or world).
    pub pinned: Vec<bool>,
    /// Circular cross-section & contact capsule radius `[m]`.
    pub contact_radius_m: f64,
    /// Contact activation margin `[m]`.
    pub contact_margin_m: f64,
    /// Coulomb friction coefficient.
    pub friction_coeff: f64,
    /// K6 passive contact configuration.
    pub contact_config: FlexPassiveContactConfig,
    /// Uniform gravity acceleration `[m/s^2]`.
    pub gravity_m_s2: [f64; 3],
    /// Pre-allocated per-step contact/external nodal forces buffer.
    force_buf: Vec<[f64; 3]>,
    /// Pre-allocated per-step `3×3` implicit contact metric blocks buffer.
    metric_buf: Vec<[[f64; 3]; 3]>,
    /// Pre-allocated persistent ground-plane AL multipliers (for standalone ground stepping).
    al_multipliers: Vec<f64>,
}

#[cfg(feature = "der-rods")]
impl CompiledFlexCompRod {
    /// Total lumped mass of the rod `[kg]`.
    #[must_use]
    pub fn total_mass_kg(&self) -> f64 {
        self.component.total_mass_kg()
    }

    /// Current mass-weighted center of mass `[m]`.
    #[must_use]
    pub fn center_of_mass_m(&self) -> [f64; 3] {
        let mut total_m = 0.0_f64;
        let mut sum = [0.0_f64; 3];
        for (i, &p) in self.state.positions.iter().enumerate() {
            let m = self.node_masses[i];
            total_m += m;
            sum[0] += m * p[0];
            sum[1] += m * p[1];
            sum[2] += m * p[2];
        }
        if total_m > 0.0 {
            [sum[0] / total_m, sum[1] / total_m, sum[2] / total_m]
        } else {
            [0.0; 3]
        }
    }

    /// Reset dynamic positions, velocities, twists, and Bishop frames to rest state.
    pub fn reset_to_rest(&mut self) {
        self.state = self.component.initial_state();
        self.al_multipliers.fill(0.0);
    }

    /// Canonical bit-exact checkpoint words (`StateIdentityCharterV2` durable state).
    #[must_use]
    pub fn encode_state_words(&self) -> Vec<u64> {
        let mut words = Vec::new();
        let _ = self.component.encode_state_words(&self.state, &mut words);
        words
    }

    /// Restore bit-exact dynamic state (positions, velocities, twists, Bishop frames)
    /// from words produced by [`Self::encode_state_words`].
    pub fn restore_state_words(&mut self, words: &[u64]) -> Result<(), FlexContactStepError> {
        let decoded = self
            .component
            .decode_state_words(words)
            .ok_or(FlexContactStepError::InvalidConfiguration {
                reason: "incompatible or corrupted 1D DER rod checkpoint words",
            })?;
        self.state = decoded;
        Ok(())
    }

    /// Advance the 1D DER rod by `dt_s` under external K6 contacts and optional
    /// per-node external forces (plus optional edge twist torques).
    pub fn step_with_contacts(
        &mut self,
        dt_s: f64,
        contacts: &[FlexPassiveContactSpec],
        ext_forces: Option<&[[f64; 3]]>,
        evals_out: Option<&mut Vec<FlexPassiveContactEval>>,
    ) -> Result<FlexCompRodStepReceipt, FlexContactStepError> {
        self.step_with_contacts_and_torques(dt_s, contacts, ext_forces, &[], evals_out)
    }

    /// Advance the 1D DER rod by `dt_s` under external K6 contacts, optional per-node
    /// external forces, and optional per-edge axial twist torques `[N·m]`.
    pub fn step_with_contacts_and_torques(
        &mut self,
        dt_s: f64,
        contacts: &[FlexPassiveContactSpec],
        ext_forces: Option<&[[f64; 3]]>,
        edge_torques_nm: &[f64],
        evals_out: Option<&mut Vec<FlexPassiveContactEval>>,
    ) -> Result<FlexCompRodStepReceipt, FlexContactStepError> {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(FlexContactStepError::InvalidParameter {
                field: "dt_s",
                value: dt_s,
            });
        }
        for axis in 0..3 {
            if !self.gravity_m_s2[axis].is_finite() {
                return Err(FlexContactStepError::NonFinite {
                    field: "gravity_m_s2",
                    index: axis,
                });
            }
        }
        self.component.set_gravity(self.gravity_m_s2)?;
        let n_nodes = self.state.positions.len();
        let n_dof = 3 * n_nodes;
        if let Some(ext) = ext_forces {
            if ext.len() != n_nodes {
                return Err(FlexContactStepError::LengthMismatch {
                    field: "ext_forces",
                    expected: n_nodes,
                    actual: ext.len(),
                });
            }
            for (i, f) in ext.iter().enumerate() {
                if !(f[0].is_finite() && f[1].is_finite() && f[2].is_finite()) {
                    return Err(FlexContactStepError::NonFinite {
                        field: "ext_forces",
                        index: i,
                    });
                }
            }
        }

        self.force_buf.resize(n_nodes, [0.0; 3]);
        self.force_buf.fill([0.0; 3]);
        self.metric_buf.resize(n_nodes, [[0.0; 3]; 3]);
        self.metric_buf.fill([[0.0; 3]; 3]);

        if let Some(ext) = ext_forces {
            for i in 0..n_nodes {
                self.force_buf[i] = ext[i];
            }
        }

        let mut qfrc_contact = vec![0.0_f64; n_dof];
        let mut local_evals = Vec::with_capacity(contacts.len());
        let (_csr, _crec) = assemble_flex_passive_contact_metric_and_rhs(
            n_dof,
            contacts,
            dt_s,
            self.contact_config,
            &mut qfrc_contact,
            Some(&mut local_evals),
        )?;
        for i in 0..n_nodes {
            self.force_buf[i][0] += qfrc_contact[3 * i];
            self.force_buf[i][1] += qfrc_contact[3 * i + 1];
            self.force_buf[i][2] += qfrc_contact[3 * i + 2];
        }

        let mut active_contacts = 0usize;
        let mut total_normal_force_n = 0.0_f64;
        let mut stencil = Vec::new();
        for (spec, ev) in contacts.iter().zip(local_evals.iter()) {
            if ev.active {
                active_contacts += 1;
                total_normal_force_n += ev.normal_force_n;
            }
            if ev.active && ev.stiffness_k > 0.0 {
                let n = spec.normal;
                let n_norm = det::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
                if n_norm > 0.0 {
                    let nu = [n[0] / n_norm, n[1] / n_norm, n[2] / n_norm];
                    let m_eff = fs_contact::flex_passive_contact::flex_contact_effective_mass(
                        &spec.side_a,
                        &spec.side_b,
                        spec.pair_multiplicity.max(1),
                    );
                    let c_n = if m_eff > 0.0 {
                        2.0 * det::sqrt(ev.stiffness_k * m_eff)
                    } else {
                        0.0
                    };
                    let w_imp = dt_s * ev.stiffness_k + c_n;
                    let c_t = ev.friction_coeff;
                    let rel_vn = spec.rel_vel_m_s[0] * nu[0]
                        + spec.rel_vel_m_s[1] * nu[1]
                        + spec.rel_vel_m_s[2] * nu[2];
                    stencil.clear();
                    push_side_stencil(&spec.side_a, -1.0, &mut stencil);
                    push_side_stencil(&spec.side_b, 1.0, &mut stencil);
                    for &(dof_start, s_p) in &stencil {
                        let v_idx = dof_start / 3;
                        if v_idx >= n_nodes || self.pinned[v_idx] {
                            continue;
                        }
                        let s2 = s_p * s_p;
                        let blk_n = dt_s * w_imp * s2;
                        let blk_t = dt_s * c_t * s2;
                        for r in 0..3 {
                            for c in 0..3 {
                                let nn = nu[r] * nu[c];
                                let proj_t = if r == c { 1.0 - nn } else { -nn };
                                self.metric_buf[v_idx][r][c] += blk_n * nn + blk_t * proj_t;
                            }
                        }
                        let v_node = self.state.velocities[v_idx];
                        let v_node_n = v_node[0] * nu[0] + v_node[1] * nu[1] + v_node[2] * nu[2];
                        // Exact implicit velocity-form shifts matching LHS diagonal metric blocks:
                        // - Normal: `F_n = -s_p * w_imp * rel_vn - w_imp * s_p^2 * (v_n^{n+1} - v_n^n)`
                        // - Tangent: `F_t = -s_p * c_t * v_rel_t - c_t * s_p^2 * (v_t^{n+1} - v_t^n)`
                        //   (`-s_p * c_t * v_rel_t` is already accumulated via `qfrc_contact`).
                        // Unconditionally stable for arbitrary `c_t`, strictly Galilean-invariant
                        // for all fractional `s_p`, and Newton-3rd-law symmetric across `side_a`/`side_b`.
                        let rhs_shift_n = w_imp * (s2 * v_node_n - s_p * rel_vn);
                        let t_shift_scale = c_t * s2;
                        self.force_buf[v_idx][0] +=
                            rhs_shift_n * nu[0] + t_shift_scale * (v_node[0] - v_node_n * nu[0]);
                        self.force_buf[v_idx][1] +=
                            rhs_shift_n * nu[1] + t_shift_scale * (v_node[1] - v_node_n * nu[1]);
                        self.force_buf[v_idx][2] +=
                            rhs_shift_n * nu[2] + t_shift_scale * (v_node[2] - v_node_n * nu[2]);
                    }
                }
            }
        }

        let der = self.component.step_with_nodal_loads_into(
            &self.state,
            dt_s,
            &self.force_buf,
            edge_torques_nm,
            &self.metric_buf,
            &mut self.scratch_next,
        )?;
        core::mem::swap(&mut self.state, &mut self.scratch_next);

        let mut plastic_dissipated_j = 0.0_f64;
        let mut yielded_hinges = 0usize;
        if let Some(sy) = self.bend_yield_stress_pa {
            let prec = self.component.apply_rod_plastic_return_map(&self.state, sy)?;
            plastic_dissipated_j = prec.plastic_dissipated_j;
            yielded_hinges = prec.yielded_hinges;
        }

        if let Some(out) = evals_out {
            *out = local_evals;
        }
        Ok(FlexCompRodStepReceipt {
            der,
            active_contacts,
            total_normal_force_n,
            plastic_dissipated_j,
            yielded_hinges,
        })
    }

    /// Advance the 1D DER rod by `dt_s` over a horizontal rigid ground plane `z = plane_z_m`.
    pub fn step_with_ground_plane(
        &mut self,
        dt_s: f64,
        plane_z_m: f64,
        ext_forces: Option<&[[f64; 3]]>,
    ) -> Result<FlexCompRodStepReceipt, FlexContactStepError> {
        if !plane_z_m.is_finite() {
            return Err(FlexContactStepError::InvalidParameter {
                field: "plane_z_m",
                value: plane_z_m,
            });
        }
        let n_nodes = self.state.positions.len();
        self.al_multipliers.resize(n_nodes, 0.0);
        let mut n_dyn = 0usize;
        let mut dyn_mass = 0.0_f64;
        for i in 0..n_nodes {
            if !self.pinned[i] {
                n_dyn += 1;
                dyn_mass += self.node_masses[i];
            }
        }
        let mult = n_dyn.max(1);
        let quad_w = if n_dyn > 0 { 1.0 / (n_dyn as f64) } else { 1.0 };
        let mut specs = Vec::new();
        let mut indices = Vec::new();
        for i in 0..n_nodes {
            if self.pinned[i] {
                continue;
            }
            let gap = (self.state.positions[i][2] - plane_z_m) - self.contact_radius_m;
            if gap <= self.contact_margin_m || self.al_multipliers[i] > 0.0 {
                specs.push(FlexPassiveContactSpec {
                    side_a: FlexContactSide::Static,
                    side_b: FlexContactSide::StandardFlex {
                        nodes: vec![WeightedNode3 {
                            dof_start: 3 * i,
                            weight: 1.0,
                            mass_kg: self.node_masses[i],
                        }],
                        dynamic_mass_total_kg: dyn_mass,
                        quadrature_weight: quad_w,
                    },
                    normal: [0.0, 0.0, 1.0],
                    gap_m: gap,
                    lambda_n: self.al_multipliers[i],
                    rel_vel_m_s: self.state.velocities[i],
                    friction_mu: self.friction_coeff,
                    pair_multiplicity: mult,
                });
                indices.push(i);
            }
        }
        let mut evals = Vec::new();
        let rec = self.step_with_contacts(dt_s, &specs, ext_forces, Some(&mut evals))?;
        const AL_DUAL_RELAXATION: f64 = 0.10;
        const QUASI_STATIC_VN_M_S: f64 = 1.0e-3;
        for (&idx, ev) in indices.iter().zip(evals.iter()) {
            let gap_post = (self.state.positions[idx][2] - plane_z_m) - self.contact_radius_m;
            if gap_post > self.contact_margin_m {
                self.al_multipliers[idx] = 0.0;
            } else if self.state.velocities[idx][2].abs() <= QUASI_STATIC_VN_M_S {
                let target = flex_contact_al_multiplier_update(
                    ev.stiffness_k,
                    gap_post,
                    self.al_multipliers[idx],
                );
                self.al_multipliers[idx] =
                    (1.0 - AL_DUAL_RELAXATION) * self.al_multipliers[idx]
                        + AL_DUAL_RELAXATION * target;
            }
        }
        Ok(rec)
    }
}

#[cfg(feature = "der-rods")]
/// Compile a [`FlexCompRodSpec`] into an executable [`CompiledFlexCompRod`].
pub fn compile_flexcomp_rod(
    spec: &FlexCompRodSpec,
) -> Result<CompiledFlexCompRod, FlexContactStepError> {
    let n_vert = spec.rest_positions.len();
    if n_vert < 3 {
        return Err(FlexContactStepError::InvalidConfiguration {
            reason: "1D DER rod requires at least 3 centerline vertices",
        });
    }
    if !(spec.radius_m.is_finite() && spec.radius_m > 0.0) {
        return Err(FlexContactStepError::InvalidParameter {
            field: "radius_m",
            value: spec.radius_m,
        });
    }
    if !(spec.total_mass_kg.is_finite() && spec.total_mass_kg > 0.0) {
        return Err(FlexContactStepError::InvalidParameter {
            field: "total_mass_kg",
            value: spec.total_mass_kg,
        });
    }
    if !(spec.contact_margin_m.is_finite() && spec.contact_margin_m >= 0.0) {
        return Err(FlexContactStepError::InvalidParameter {
            field: "contact_margin_m",
            value: spec.contact_margin_m,
        });
    }
    if !(spec.friction_coeff.is_finite() && spec.friction_coeff >= 0.0) {
        return Err(FlexContactStepError::InvalidParameter {
            field: "friction_coeff",
            value: spec.friction_coeff,
        });
    }

    let mut total_len = 0.0_f64;
    for e in 0..(n_vert - 1) {
        let a = spec.rest_positions[e];
        let b = spec.rest_positions[e + 1];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let dz = b[2] - a[2];
        let l = det::sqrt(dx * dx + dy * dy + dz * dz);
        if !(l.is_finite() && l > 1.0e-12) {
            return Err(FlexContactStepError::InvalidConfiguration {
                reason: "1D DER rod has degenerate zero-length segment",
            });
        }
        total_len += l;
    }

    let section = RodCrossSection::Circular {
        radius_m: spec.radius_m,
    };
    let props = section.properties()?;
    let density_kg_m3 = spec.total_mass_kg / (props.area_m2 * total_len);
    let material = if let Some(g_ov) = spec.shear_modulus_pa {
        DerMaterial::new(spec.young_modulus_pa, g_ov, density_kg_m3)?
    } else {
        DerMaterial::from_young_poisson(spec.young_modulus_pa, spec.poisson_ratio, density_kg_m3)?
    };
    let damping = DerDamping::new(spec.damping_alpha_per_s, spec.damping_beta_s)?;

    let mut pinned = vec![false; n_vert];
    for &idx in &spec.pinned_vertices {
        if idx >= n_vert {
            return Err(FlexContactStepError::InvalidConfiguration {
                reason: "1D DER rod pin index out of range",
            });
        }
        pinned[idx] = true;
    }
    let fixed_vertex_axes: Vec<[bool; 3]> = pinned
        .iter()
        .map(|&p| if p { [true, true, true] } else { [false, false, false] })
        .collect();
    let n_edge = n_vert - 1;
    let mut fixed_edge_twists: Vec<Option<f64>> = vec![None; n_edge];
    for e in 0..n_edge {
        if pinned[e] && pinned[e + 1] {
            fixed_edge_twists[e] = Some(0.0);
        }
    }

    let der_spec = DerCableSpec {
        rest_positions: spec.rest_positions.clone(),
        section,
        material,
        damping,
        gravity_m_s2: spec.gravity_m_s2,
        boundary: DerBoundaryConditions::Custom {
            fixed_vertex_axes,
            fixed_edge_twists,
            clamped_root_frame: false,
            clamped_tail_frame: false,
        },
    };
    let component = DerCableComponent::new(&der_spec)?;
    let state = component.initial_state();
    let scratch_next = component.initial_state();
    let node_masses = component.vertex_masses().to_vec();
    Ok(CompiledFlexCompRod {
        component,
        state,
        scratch_next,
        bend_yield_stress_pa: spec.bend_yield_stress_pa,
        node_masses,
        pinned,
        contact_radius_m: spec.radius_m,
        contact_margin_m: spec.contact_margin_m,
        friction_coeff: spec.friction_coeff,
        contact_config: spec.contact_config,
        gravity_m_s2: spec.gravity_m_s2,
        force_buf: vec![[0.0; 3]; n_vert],
        metric_buf: vec![[[0.0; 3]; 3]; n_vert],
        al_multipliers: vec![0.0; n_vert],
    })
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

    #[test]
    fn edge_tri_and_cr1_shell_spd_tangents_match_central_fd_at_rest() {
        let rest = [
            [0.0, 0.0, 0.0],
            [0.2, 0.0, 0.0],
            [0.2, 0.2, 0.0],
            [0.0, 0.2, 0.0],
        ];
        let tris = [[0, 1, 2], [0, 2, 3]];
        let mat = EdgeHyperMaterial {
            young_modulus: 2.0e5,
            poisson_ratio: 0.30,
            damping: 0.01,
        };
        let eps = 1.0e-7;

        // 1. EdgeTriMesh rest tangent vs central FD.
        let tri_mesh = EdgeTriMesh::from_rest_mesh(&rest, &tris, mat, 0.004).unwrap();
        let k_mem = assemble_edge_tri_spd_tangent(&tri_mesh, &rest).unwrap();
        let mut fp = [[0.0; 3]; 4];
        let mut fm = [[0.0; 3]; 4];
        let mut max_err_m = 0.0_f64;
        let mut max_ref_m = 0.0_f64;
        for j in 0..12 {
            let mut xp = rest;
            let mut xm = rest;
            xp[j / 3][j % 3] += eps;
            xm[j / 3][j % 3] -= eps;
            tri_mesh.evaluate_into(&xp, None, 0.0, &mut fp).unwrap();
            tri_mesh.evaluate_into(&xm, None, 0.0, &mut fm).unwrap();
            for i in 0..12 {
                let fd = -(fp[i / 3][i % 3] - fm[i / 3][i % 3]) / (2.0 * eps);
                let ana = k_mem.get(i, j);
                max_ref_m = max_ref_m.max(fd.abs());
                max_err_m = max_err_m.max((ana - fd).abs());
            }
        }
        assert!(
            max_err_m <= 1.0e-6 * max_ref_m.max(1.0),
            "EdgeTriMesh rest SPD tangent vs FD err={max_err_m:e} (ref={max_ref_m:e})"
        );

        // 2. Cr1ShellModel Gauss-Newton SPD tangent vs central FD at rest.
        let smat = Cr1ShellMaterial {
            young_modulus: 2.0e6,
            poisson_ratio: 0.30,
            thickness: 0.005,
            damping: 0.01,
            yield_strain: None,
        };
        let shell = Cr1ShellModel::from_rest_mesh(&rest, &tris, smat).unwrap();
        let mut sws = Cr1ShellWorkspace::new(&shell);
        let k_bend = assemble_cr1_shell_spd_tangent(&shell, &rest).unwrap();
        let mut max_err_b = 0.0_f64;
        let mut max_ref_b = 0.0_f64;
        for j in 0..12 {
            let mut xp = rest;
            let mut xm = rest;
            xp[j / 3][j % 3] += eps;
            xm[j / 3][j % 3] -= eps;
            shell.evaluate_into(&xp, None, None, &mut sws, &mut fp).unwrap();
            shell.evaluate_into(&xm, None, None, &mut sws, &mut fm).unwrap();
            for i in 0..12 {
                let fd = -(fp[i / 3][i % 3] - fm[i / 3][i % 3]) / (2.0 * eps);
                let ana = k_bend.get(i, j);
                let ana_t = k_bend.get(j, i);
                assert!((ana - ana_t).abs() <= 1.0e-10 * ana.abs().max(1.0));
                max_ref_b = max_ref_b.max(fd.abs());
                max_err_b = max_err_b.max((ana - fd).abs());
            }
        }
        assert!(
            max_err_b <= 1.0e-6 * max_ref_b.max(1.0),
            "Cr1Shell rest Gauss-Newton tangent vs FD err={max_err_b:e} (ref={max_ref_b:e})"
        );
    }

    #[test]
    fn compiled_flexcomp_shell_ground_weight_equilibrium_crease_plasticity_and_bvh() {
        // 1. Flat cloth drop onto z=0 plane converges to exact weight equilibrium M * g.
        let spec = FlexCompShellSpec {
            topology: FlexCompShellTopology::Grid {
                count: [4, 4],
                spacing_m: [0.06, 0.06],
            },
            pos_m: [0.0, 0.0, 0.012],
            quat_wxyz: [1.0, 0.0, 0.0, 0.0],
            total_mass_kg: 0.6,
            thickness_m: 0.003,
            contact_radius_m: 0.002,
            contact_margin_m: 0.0,
            friction_coeff: 0.7,
            material: EdgeHyperMaterial {
                young_modulus: 5.0e5,
                poisson_ratio: 0.30,
                damping: 0.03,
            },
            elastic_mode: FlexCompShellElastic2d::Both,
            shear_modulus_pa: None,
            stretch_yield_strain: None,
            bend_yield_strain: None,
            gravity_m_s2: [0.0, 0.0, -9.81],
            contact_config: FlexPassiveContactConfig::default(),
            pins: Vec::new(),
            enable_self_collision_bvh: true,
        };
        let mut cloth = compile_flexcomp_shell(&spec).expect("compile 2D cloth shell");
        assert!((cloth.total_mass_kg() - 0.6).abs() < 1.0e-12);
        let mut last = None;
        for _ in 0..220 {
            let r = cloth.step_with_ground_plane(0.002, 0.0, None).expect("cloth step");
            assert!(r.pcg.converged);
            last = Some(r);
        }
        let rec = last.unwrap();
        let weight_n = 0.6 * 9.81;
        let rel = (rec.total_normal_force_n - weight_n).abs() / weight_n;
        assert!(
            rel < 0.05,
            "settled cloth normal force {} N must match weight {} N (rel={rel})",
            rec.total_normal_force_n,
            weight_n
        );
        let z_min = cloth.pos.iter().map(|p| p[2]).fold(f64::INFINITY, f64::min);
        assert!(z_min > -0.004, "cloth must rest above ground plane (z_min={z_min})");

        // 2. Cantilever cardboard sheet with K2 crease plasticity yields permanently with positive First-Law dissipation!
        let mut plastic_spec = spec;
        plastic_spec.topology = FlexCompShellTopology::Grid {
            count: [3, 2],
            spacing_m: [0.10, 0.10],
        };
        plastic_spec.pos_m = [0.0, 0.0, 0.5];
        plastic_spec.thickness_m = 0.006;
        plastic_spec.material.young_modulus = 2.0e6;
        plastic_spec.bend_yield_strain = Some(0.002);
        plastic_spec.pins = vec![FlexCompPinSelector::GridRange([0, 0, 0], [0, 1, 0])];
        let mut card = compile_flexcomp_shell(&plastic_spec).expect("compile plastic cardboard");
        let mut total_plastic_j = 0.0_f64;
        let mut total_yielded = 0usize;
        let tip_load = vec![
            [0.0; 3],
            [0.0; 3],
            [0.0; 3],
            [0.0; 3],
            [0.0, 0.0, -4.0],
            [0.0, 0.0, -4.0],
        ];
        for _ in 0..40 {
            let r = card
                .step_with_contacts(0.002, &[], Some(&tip_load), None)
                .expect("card bend step");
            assert!(r.pcg.converged);
            total_plastic_j += r.plastic_dissipated_j;
            total_yielded += r.yielded_edges;
        }
        assert!(
            total_yielded > 0 && total_plastic_j > 0.0,
            "cardboard crease must yield with strictly positive First-Law dissipation (yielded={total_yielded}, J={total_plastic_j})"
        );
        assert!(
            card.crease_plastic
                .as_ref()
                .unwrap()
                .bend_plastic()
                .iter()
                .any(|&a| a.abs() > 1.0e-3),
            "permanent plastic crease angle must remain stored after yielding"
        );
    }

    #[test]
    fn flexcomp_shell_closed_cavity_polytropic_gas_inflates_and_supports_weight() {
        // Closed outward-oriented (CCW) cube membrane bladder (L = 0.20 m, V0 = 0.008 m^3).
        let h = 0.10_f64;
        let cube_verts = vec![
            [-h, -h, -h], // 0
            [h, -h, -h],  // 1
            [h, h, -h],   // 2
            [-h, h, -h],  // 3
            [-h, -h, h],  // 4
            [h, -h, h],   // 5
            [h, h, h],    // 6
            [-h, h, h],   // 7
        ];
        let cube_tris = vec![
            [0, 2, 1],
            [0, 3, 2], // -Z bottom
            [4, 5, 6],
            [4, 6, 7], // +Z top
            [0, 1, 5],
            [0, 5, 4], // -Y front
            [2, 3, 7],
            [2, 7, 6], // +Y back
            [0, 4, 7],
            [0, 7, 3], // -X left
            [1, 2, 6],
            [1, 6, 5], // +X right
        ];
        let bladder_spec = FlexCompShellSpec {
            topology: FlexCompShellTopology::Direct {
                points: cube_verts,
                triangles: cube_tris,
            },
            pos_m: [0.0, 0.0, 0.25],
            quat_wxyz: [1.0, 0.0, 0.0, 0.0],
            total_mass_kg: 0.4,
            thickness_m: 0.002,
            contact_radius_m: 0.004,
            contact_margin_m: 0.0,
            friction_coeff: 0.6,
            material: EdgeHyperMaterial {
                young_modulus: 6.0e6,
                poisson_ratio: 0.35,
                damping: 0.04,
            },
            elastic_mode: FlexCompShellElastic2d::Both,
            shear_modulus_pa: None,
            stretch_yield_strain: None,
            bend_yield_strain: None,
            gravity_m_s2: [0.0, 0.0, 0.0],
            contact_config: FlexPassiveContactConfig::default(),
            pins: Vec::new(),
            enable_self_collision_bvh: false,
        };
        let mut bladder = compile_flexcomp_shell(&bladder_spec).expect("compile closed cube shell");
        let v0 = 0.20 * 0.20 * 0.20;
        let card_1 = PolytropicGasCard {
            reference_pressure_pa: 180_000.0,
            ambient_pressure_pa: 101_325.0,
            polytropic_index: 1.4,
            reference_volume_m3: v0,
        };
        let init_state = bladder.attach_cavity_gas(card_1).expect("attach K7 gas cavity");
        assert!((init_state.volume_m3 - v0).abs() < 1.0e-12);
        assert!((init_state.gauge_pressure_pa - (180_000.0 - 101_325.0)).abs() < 1.0e-9);

        // 1. Zero-gravity inflation must expand volume symmetrically with zero net COM drift.
        let com0 = bladder.center_of_mass_m();
        let mut last_rec = None;
        for _ in 0..80 {
            let rec = bladder.step_with_contacts(0.002, &[], None, None).expect("inflate step");
            assert!(rec.pcg.converged, "Sherman-Morrison PCG must converge");
            last_rec = Some(rec);
        }
        let rec1 = last_rec.unwrap();
        let v1 = rec1.cavity_volume_m3.expect("cavity volume reported");
        let p1 = rec1.cavity_gauge_pressure_pa.expect("cavity gauge pressure reported");
        assert!(v1 > v0 * 1.02, "overpressurized bladder must inflate (v1={v1}, v0={v0})");
        assert!(
            p1 < init_state.gauge_pressure_pa && p1 > 0.0,
            "adiabatic expansion must lower positive gauge pressure (p1={p1})"
        );
        let com1 = bladder.center_of_mass_m();
        let drift = det::sqrt(
            (com1[0] - com0[0]) * (com1[0] - com0[0])
                + (com1[1] - com0[1]) * (com1[1] - com0[1])
                + (com1[2] - com0[2]) * (com1[2] - com0[2]),
        );
        assert!(
            drift < 1.0e-11,
            "closed-cavity gas must exert exact zero net thrust (COM drift={drift})"
        );

        // 2. Runtime pneumatic pressure modulation further inflates the bladder monotonically.
        let card_2 = PolytropicGasCard {
            reference_pressure_pa: 320_000.0,
            ..card_1
        };
        let _ = bladder.set_cavity_gas_card(card_2).expect("modulate pneumatic pressure");
        for _ in 0..80 {
            let rec = bladder.step_with_contacts(0.002, &[], None, None).expect("re-inflate");
            assert!(rec.pcg.converged);
            last_rec = Some(rec);
        }
        let v2 = last_rec.unwrap().cavity_volume_m3.unwrap();
        assert!(
            v2 > v1 * 1.02,
            "increasing reference pressure must further inflate bladder (v2={v2}, v1={v1})"
        );

        // 3. Under gravity onto ground plane z = 0, settled normal force matches weight while pressurized.
        bladder.gravity_m_s2 = [0.0, 0.0, -9.81];
        bladder.pos.iter_mut().for_each(|p| p[2] -= 0.14);
        bladder.vel.fill([0.0; 3]);
        for _ in 0..260 {
            let rec = bladder.step_with_ground_plane(0.002, 0.0, None).expect("ground step");
            assert!(rec.pcg.converged);
            last_rec = Some(rec);
        }
        let settled = last_rec.unwrap();
        let weight_n = 0.4 * 9.81;
        let rel = (settled.total_normal_force_n - weight_n).abs() / weight_n;
        assert!(
            rel < 0.06,
            "settled pneumatic bladder normal force {} N must match weight {} N (rel={rel})",
            settled.total_normal_force_n,
            weight_n
        );
        assert!(
            settled.cavity_volume_m3.unwrap() > v0,
            "inflated cushion stays pressurized on ground"
        );

        // 4. Open 2D grid sheet must refuse cavity gas attachment (prevents non-conservative thrust).
        let open_spec = FlexCompShellSpec {
            topology: FlexCompShellTopology::Grid {
                count: [3, 3],
                spacing_m: [0.05, 0.05],
            },
            ..bladder_spec
        };
        let mut open_sheet = compile_flexcomp_shell(&open_spec).expect("compile open sheet");
        assert!(
            matches!(
                open_sheet.attach_cavity_gas(card_1),
                Err(FlexContactStepError::CavityGas(CavityGasError::OpenOrNonManifoldEdge { .. }))
            ),
            "open 2D cloth must fail closed on attach_cavity_gas"
        );
    }

    #[test]
    fn q2_embedded_1000_vert_cage_virtual_work_duality_and_floor_equilibrium() {
        // 1,000-vertex fine 10x10x10 cube embedded inside a coarse 2x2x2 trilinear cage (27 DOFs):
        // (1) Verify exact virtual-work duality |<f_q, dq> - <f_v, dx_v>| < 1e-13.
        // (2) Drop onto ground plane z = 0 using embedded fine-surface K6 contact stencils
        //     (`cage_point_contact_side`): verify settled normal force matches m*g within 3%!
        let (verts, tris) = build_regular_grid_embedded_surface(
            [10, 10, 10],
            [0.01, 0.01, 0.01],
            [-0.045, -0.045, -0.045],
        );
        assert_eq!(verts.len(), 1000);
        let spec = FlexCompEmbeddedSolidSpec {
            vertices: verts,
            triangles: tris,
            mode: FlexInterpMode::Solid { order: 1 },
            cell_counts: [2, 2, 2],
            fcm_quad_order: 2,
            pos_m: [0.0, 0.0, 0.052],
            quat_wxyz: [1.0, 0.0, 0.0, 0.0],
            total_mass_kg: 0.6,
            contact_radius_m: 0.002,
            contact_margin_m: 0.001,
            friction_coeff: 0.5,
            material: EdgeHyperMaterial {
                young_modulus: 1.5e5,
                poisson_ratio: 0.3,
                damping: 0.025,
            },
            constitutive: EdgeTetConstitutive::StableNeoHookean,
            stretch_yield_strain: None,
            gravity_m_s2: [0.0, 0.0, -9.81],
            contact_config: FlexPassiveContactConfig::default(),
            pins: Vec::new(),
        };
        let mut solid = compile_flexcomp_embedded_solid(&spec).expect("compile 1000-vert cage");
        assert!(solid.has_embedded_surface());
        assert_eq!(solid.embedded_live_vertices.len(), 1000);
        assert_eq!(solid.state.flex_pos.len(), 27); // 3x3x3 coarse nodes!

        // Exact virtual-work duality test across all 1,000 embedded vertices:
        let dq: Vec<[f64; 3]> = (0..27)
            .map(|i| {
                let s = (i as f64) * 0.13 + 0.2;
                [0.001 * s.sin(), -0.0012 * s.cos(), 0.0008 * (2.0 * s).sin()]
            })
            .collect();
        let mut dx_v = vec![[0.0_f64; 3]; 1000];
        solid
            .cage
            .eval_vertices_from_lattice_into(&dq, &mut dx_v)
            .unwrap();
        let f_v: Vec<[f64; 3]> = (0..1000)
            .map(|v| {
                let s = (v as f64) * 0.07 - 0.5;
                [0.2 * s.cos(), -0.15 * s.sin(), 0.3 * (0.5 * s).cos()]
            })
            .collect();
        let mut f_q = vec![[0.0_f64; 3]; 27];
        solid
            .scatter_embedded_forces_to_lattice(&f_v, &mut f_q)
            .unwrap();
        let w_v: f64 = f_v
            .iter()
            .zip(dx_v.iter())
            .map(|(f, d)| f[0] * d[0] + f[1] * d[1] + f[2] * d[2])
            .sum();
        let w_q: f64 = f_q
            .iter()
            .zip(dq.iter())
            .map(|(f, d)| f[0] * d[0] + f[1] * d[1] + f[2] * d[2])
            .sum();
        assert!(
            (w_v - w_q).abs() < 1.0e-13,
            "1000-vertex embedded cage virtual-work mismatch: w_v={w_v} vs w_q={w_q}"
        );

        // Floor contact equilibrium through embedded fine vertices (`cage_point_contact_side`).
        let mut last_rec = None;
        for _ in 0..240 {
            let rec = solid
                .step_with_ground_plane(0.002, 0.0, None)
                .expect("embedded ground step");
            assert!(rec.pcg.converged);
            last_rec = Some(rec);
        }
        let settled = last_rec.unwrap();
        let weight = 0.6 * 9.81;
        let rel = (settled.total_normal_force_n - weight).abs() / weight;
        assert!(
            rel < 0.03,
            "settled embedded fine-mesh normal force {} N must match m*g {} N (rel={rel})",
            settled.total_normal_force_n,
            weight
        );
        let min_z = solid
            .embedded_live_vertices
            .iter()
            .map(|p| p[2])
            .fold(f64::INFINITY, f64::min);
        assert!(
            min_z > -0.001,
            "embedded fine mesh must not penetrate floor (min_z={min_z})"
        );
    }

    #[test]
    fn q2_shell_tfi_hollow_vs_solid_stiffness_and_fcm_empty_node_autopin() {
        // Closed cube in 3x3x3 cage: compare Solid vs hollow shrink-wrapped ShellTfi under identical
        // downward tip load -> hollow ShellTfi has strictly fewer free DOFs (interior auto-pinned
        // via 26-term Coons TFI) and strictly larger compliance (deflection) than Solid!
        let (verts, tris) = build_regular_grid_embedded_surface(
            [4, 4, 4],
            [0.04, 0.04, 0.04],
            [-0.06, -0.06, -0.06],
        );
        let make_spec = |mode: FlexInterpMode| FlexCompEmbeddedSolidSpec {
            vertices: verts.clone(),
            triangles: tris.clone(),
            mode,
            cell_counts: [3, 3, 3],
            fcm_quad_order: 2,
            pos_m: [0.0, 0.0, 0.2],
            quat_wxyz: [1.0, 0.0, 0.0, 0.0],
            total_mass_kg: 0.5,
            contact_radius_m: 0.002,
            contact_margin_m: 0.0,
            friction_coeff: 0.5,
            material: EdgeHyperMaterial {
                young_modulus: 1.0e5,
                poisson_ratio: 0.25,
                damping: 0.05,
            },
            constitutive: EdgeTetConstitutive::StableNeoHookean,
            stretch_yield_strain: None,
            gravity_m_s2: [0.0, 0.0, 0.0],
            contact_config: FlexPassiveContactConfig::default(),
            pins: vec![FlexCompPinSelector::GridRange([0, 0, 0], [0, 3, 3])],
        };
        let mut solid =
            compile_flexcomp_embedded_solid(&make_spec(FlexInterpMode::Solid { order: 1 }))
                .expect("solid");
        let mut hollow =
            compile_flexcomp_embedded_solid(&make_spec(FlexInterpMode::ShellTfi { order: 1 }))
                .expect("shell_tfi");
        assert!(hollow.is_shell_tfi);
        let free_solid = solid.pinned.iter().filter(|&&p| !p).count();
        let free_hollow = hollow.pinned.iter().filter(|&&p| !p).count();
        assert_eq!(free_solid - free_hollow, 8, "3x3x3 ShellTfi must auto-pin 2x2x2=8 interior nodes");

        let mut ext = vec![[0.0_f64; 3]; 64];
        // Pull free +x face downward (-Z).
        for iy in 0..4 {
            for iz in 0..4 {
                ext[3 * 16 + iy * 4 + iz] = [0.0, 0.0, -0.5];
            }
        }
        for _ in 0..260 {
            solid.step_with_contacts(0.002, &[], Some(&ext)).unwrap();
            hollow.step_with_contacts(0.002, &[], Some(&ext)).unwrap();
        }
        let dz_solid = solid.world_rest_nodes[63][2] - solid.state.flex_pos[63][2];
        let dz_hollow = hollow.world_rest_nodes[63][2] - hollow.state.flex_pos[63][2];
        assert!(
            dz_hollow > dz_solid * 1.35 && dz_solid > 1.0e-5,
            "hollow ShellTfi deflection ({dz_hollow}) must significantly exceed Solid ({dz_solid})"
        );
        // Verify interior nodes match exact 26-term Coons TFI of boundary nodes!
        let mut expected_tfi = hollow.state.flex_pos.clone();
        hollow.cage.complete_tfi_nodes_in_place(&mut expected_tfi).unwrap();
        for (a, b) in hollow.state.flex_pos.iter().zip(expected_tfi.iter()) {
            for k in 0..3 {
                assert!((a[k] - b[k]).abs() < 1.0e-13);
            }
        }
    }

    #[test]
    fn q2_flex_edge_and_strain_equality_corotation_invariance_and_equilibrium() {
        // 1. FlexStrainEquality refuses order > 2 (MuJoCo mjEQ_FLEXSTRAIN contract).
        let cage_cubic = FlexInterpCage::new(
            FlexInterpMode::Solid { order: 3 },
            [1, 1, 1],
            [0.0; 3],
            [0.1; 3],
            None,
            &[[0.0; 3], [0.1; 3]],
        )
        .unwrap();
        let mat = EdgeHyperMaterial {
            young_modulus: 5.0e4,
            poisson_ratio: 0.3,
            damping: 0.0,
        };
        assert!(FlexStrainEquality::new(cage_cubic, vec![1.0], mat, true).is_err());

        // 2. Order 1 & 2 FlexStrainEquality: exact zero force under arbitrary 3D rigid rotation,
        //    and restoring force opposing uniaxial stretch matching analytical Young's stress!
        for order in [1_u8, 2_u8] {
            let cage = FlexInterpCage::new(
                FlexInterpMode::Solid { order },
                [1, 1, 1],
                [0.0; 3],
                [0.1; 3],
                None,
                &[[0.0; 3], [0.1; 3]],
            )
            .unwrap();
            let rest = cage.rest_lattice_nodes();
            let eq = FlexStrainEquality::new(cage, vec![1.0], mat, true).unwrap();

            // Pure 3D rotation (37 deg about [1, 2, -1]/sqrt(6)) + translation -> ZERO strain & force!
            let th = 0.645_f64;
            let axis = [1.0 / 6.0_f64.sqrt(), 2.0 / 6.0_f64.sqrt(), -1.0 / 6.0_f64.sqrt()];
            let q = [
                (0.5 * th).cos(),
                axis[0] * (0.5 * th).sin(),
                axis[1] * (0.5 * th).sin(),
                axis[2] * (0.5 * th).sin(),
            ];
            let rotated: Vec<[f64; 3]> = rest
                .iter()
                .map(|&p| {
                    let r = rotate_vec3_unit_quat(q, p);
                    [r[0] + 0.5, r[1] - 0.3, r[2] + 1.2]
                })
                .collect();
            let mut forces = vec![[0.0; 3]; rest.len()];
            let (max_s, energy) = eq.accumulate_forces(&rotated, &mut forces).unwrap();
            assert!(
                max_s < 1.0e-12 && energy < 1.0e-15,
                "order={order}: pure rigid rotation must have zero Biot strain (got {max_s}, E={energy})"
            );
            let max_f = forces
                .iter()
                .flat_map(|f| f.iter())
                .map(|v| v.abs())
                .fold(0.0_f64, f64::max);
            assert!(max_f < 1.0e-10, "order={order}: zero force under rigid rotation, got {max_f}");

            // Uniaxial +5% X stretch -> positive restoring energy and forces pulling +X face in -X!
            let stretched: Vec<[f64; 3]> = rest
                .iter()
                .map(|&p| [p[0] * 1.05, p[1], p[2]])
                .collect();
            forces.fill([0.0; 3]);
            let (max_s2, energy2) = eq.accumulate_forces(&stretched, &mut forces).unwrap();
            assert!((max_s2 - 0.05).abs() < 1.0e-12, "Biot strain must be 0.05, got {max_s2}");
            assert!(energy2 > 0.0);
            let fx_plus_face: f64 = rest
                .iter()
                .enumerate()
                .filter(|(_, p)| p[0] > 0.09)
                .map(|(i, _)| forces[i][0])
                .sum();
            assert!(
                fx_plus_face < -10.0,
                "order={order}: stretched +X face must pull inward (-X), got {fx_plus_face}"
            );
        }

        // 3. FlexEdgeEquality: exact zero force at rest, symmetric opposing forces under stretch.
        let pts = [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]];
        let edge_eq = FlexEdgeEquality::from_triangles(&pts, &[[0, 1, 2]], 1000.0, 0.0, true);
        let mut f_eq = [[0.0; 3]; 3];
        let (err0, e0) = edge_eq.accumulate_forces(&pts, &[[0.0; 3]; 3], &mut f_eq);
        assert!(err0 < 1e-15 && e0 < 1e-15);
        let stretched_tri = [[0.0, 0.0, 0.0], [0.11, 0.0, 0.0], [0.0, 0.1, 0.0]];
        let (err1, e1) = edge_eq.accumulate_forces(&stretched_tri, &[[0.0; 3]; 3], &mut f_eq);
        assert!(err1 > 0.009 && e1 > 0.0);
        // Net force across all 3 vertices must sum identically to zero (Newton's 3rd Law)!
        let sum_fx = f_eq[0][0] + f_eq[1][0] + f_eq[2][0];
        let sum_fy = f_eq[0][1] + f_eq[1][1] + f_eq[2][1];
        assert!(sum_fx.abs() < 1e-12 && sum_fy.abs() < 1e-12);
    }
}
