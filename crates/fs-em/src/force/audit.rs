//! Declared force-claim conventions, dual-method cross-checks with localization,
//! guaranteed Prager–Synge / Repin functional force enclosures (`[F]`),
//! per-element demagnetization margin audits, and exact discrete shape-derivative
//! adjoints of the planar magnetostatic residual and virtual-work functional
//! (`frankensim-ext-em-forces-losses-o9im`, `e4.em_force_torque_loss`).
//!
//! # Honesty & Authority Rules
//!
//! 1. **Method agreement is NEVER `Verified`:** Maxwell stress and virtual work
//!    operate on the same discrete field solution; agreement establishes
//!    implementation consistency (`ForceAuthority::ImplementationConsistencyEstimate`),
//!    not physical validation or an error bound. Disagreement demotes to
//!    `ForceAuthority::DemotedUncertain` and localizes the offending mesh edges/faces.
//! 2. **DWR is NEVER `Verified`:** Ordinary dual-weighted residual estimates carry
//!    `ForceAuthority::DwrEstimate`.
//! 3. **Guaranteed functional enclosure (`ForceAuthority::VerifiedFunctionalEnclosure`):**
//!    Constructed strictly from an exact `H(div)`-conforming RT0 equilibrated flux
//!    `q_eq` (`div(q_eq) = J_z`, homogeneous Neumann boundary condition satisfied)
//!    via the exact Prager–Synge hypercircle identity (`C_rel = 1.0`) and exact
//!    `2 x 2` traceless Maxwell-stress spectral norm over the virtual-displacement collar.

#![forbid(unsafe_code)]

use core::fmt;

use fs_feec::{
    assembly::{incidence_to_csr, stiffness},
    weighted::WeightedAssemblyLimits,
    weighted2::{CellWeight2, weighted_mass_matrix_2d},
};
use fs_ga::{Se3, Wrench};
use fs_material::field_storage::permanent::{RecoilOperatingPoint, ResolvedRecoilMaterial};
use fs_qty::Dims;
use fs_rep_mesh::TriComplex2;
use fs_solver::{CheckedCgConfig, CheckedCgError, CsrOp, SolveReport, checked_cg, norm2};
use fs_sparse::{Coo, Csr, precond::IdentityPrecond};

use super::MaxwellForceLimits;
use crate::{
    planar::{
        MagneticError, PlanarField, gradients,
        nonlinear::{IsotropicMagneticMaterial, NonlinearMagneticError, PlanarNonlinearField},
        poll,
    },
    spatial::{
        SpatialMagneticError, SpatialMagneticField,
        force::{SpatialMaxwellForceLimits, eggshell::PreparedSpatialEggshell},
        nonlinear::SpatialNonlinearField,
    },
    transfer::PlanarFrame,
};

/// Held electrical variables defining the electromagnetic force functional.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeldElectricalVariable {
    /// `+dW'/dx` at held integrated winding currents `I` and zero Dirichlet `A_z`.
    ConstantCurrentCoenergy,
    /// `-dW/dx` at held boundary/linked magnetic flux `Psi` (Dirichlet `A_z`) with zero impressed currents.
    ConstantFluxEnergy,
    /// Coupled external electrical-circuit functional with a declared terminal count.
    CoupledCircuitFunctional {
        /// Number of coupled electrical terminals.
        terminal_count: usize,
    },
}

/// Declared mechanical deformation / magnetostriction convention for a force theorem.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeformationConvention {
    /// Rigid target surrounded by a non-deforming, current-free, induced-linear exterior collar
    /// (zero magnetostriction and zero exterior-medium pressure response).
    RigidTargetNonDeformingLinearExterior,
    /// Rigid permanent-magnet cells whose remanence vectors rotate with their local rigid
    /// material frame without internal strain or magnetostriction.
    RigidMaterialCarriedRecoilMagnets,
}

/// Authority level of an electromagnetic force/torque claim.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ForceAuthority {
    /// Dual-method agreement on the same discrete field solution — implementation consistency
    /// ONLY, never physical validation or a certified error bound.
    ImplementationConsistencyEstimate,
    /// Ordinary dual-weighted residual estimate — explicitly NOT `Verified`.
    DwrEstimate,
    /// Dual-method disagreement caused demotion pending refinement or defect resolution.
    DemotedUncertain,
    /// Guaranteed Prager–Synge / Repin equilibrated functional enclosure with stated reliability constant.
    VerifiedFunctionalEnclosure {
        /// Proven reliability constant of the energy/functional majorant (exact `1.0` for Prager–Synge).
        reliability_constant: f64,
    },
}

impl ForceAuthority {
    /// Returns `true` ONLY for a mathematically guaranteed functional enclosure.
    #[must_use]
    pub const fn is_verified(self) -> bool {
        matches!(self, Self::VerifiedFunctionalEnclosure { .. })
    }
}

/// Complete per-claim scope declaration logged on every force/torque receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct ForceClaimDeclaration {
    /// Held electrical variables and thermodynamic force functional (`+dW'/dx`, `-dW/dx`, etc.).
    pub held_variable: HeldElectricalVariable,
    /// Deformation and magnetostriction convention.
    pub deformation: DeformationConvention,
    /// Receiving mechanical coordinate frame name.
    pub frame_name: String,
    /// Torque reference origin expressed in the receiving mechanical frame [m].
    pub moment_origin_m: [f64; 3],
    /// Declared material scope (e.g., `"induced_linear_air_collar"`, `"reversible_bh_core_air_collar"`).
    pub material_scope: String,
    /// Declared boundary and gauge scope (e.g., `"dirichlet_outer_az_zero"`).
    pub gauge_scope: String,
}

impl ForceClaimDeclaration {
    /// Validate non-empty metadata and finite torque origin.
    pub fn validate(&self) -> Result<(), MagneticError> {
        if self.frame_name.trim().is_empty()
            || self.material_scope.trim().is_empty()
            || self.gauge_scope.trim().is_empty()
            || !self.moment_origin_m.iter().all(|v| v.is_finite())
        {
            return Err(MagneticError::Invalid(
                "force claim declaration requires non-empty frame/material/gauge scope and finite origin",
            ));
        }
        Ok(())
    }
}

/// Rigid virtual-motion specification used to project a net wrench onto a scalar virtual work.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VirtualMotion {
    /// Pure in-plane rigid translation along a finite nonzero local direction vector `[dx, dy]`.
    Translation {
        /// Local planar translation vector `[dx, dy]` [m per unit path parameter].
        direction_local: [f64; 2],
    },
    /// Pure rigid rotation about a local planar origin `[ox, oy]` (`u(x,y) = [-(y-oy), x-ox]`).
    Rotation {
        /// Local planar rotation center `[ox, oy]` [m].
        origin_local_m: [f64; 2],
    },
}

/// Outcome of a dual-method electromagnetic force cross-check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrossCheckStatus {
    /// Both methods agree within declared absolute or relative consistency tolerance.
    Consistent,
    /// Methods disagreed beyond tolerance; authority demoted and discrepancy localized.
    DisagreedDemoted,
}

/// Ranked discretization/interface hotspot localizing a dual-method force discrepancy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiscrepancyHotspot {
    /// Global mesh edge index (2-D) or global mesh face index (3-D).
    pub entity_id: usize,
    /// Enclosed-side incident cell index.
    pub inner_cell: usize,
    /// Exterior-side incident cell index.
    pub outer_cell: usize,
    /// Normal flux-density jump `|(B_outer - B_inner) · n|` [T].
    pub normal_b_jump_t: f64,
    /// Tangential field-strength jump `|(H_outer - H_inner) × n|` [A/m].
    pub tangential_h_jump_a_m: f64,
    /// Local Maxwell traction-jump stress indicator `|[[T · n]]| * area` [N].
    pub traction_jump_n: f64,
}

/// Complete receipt from a dual-method electromagnetic force/torque cross-check.
#[derive(Debug, Clone, PartialEq)]
pub struct ForceCrossCheckReceipt {
    /// Explicit per-claim held-variable, deformation, frame, material, and gauge declaration.
    pub declaration: ForceClaimDeclaration,
    /// Complete net Maxwell-stress wrench in the receiving mechanical frame.
    pub maxwell_wrench: Wrench,
    /// Generalized force/torque from projecting Maxwell stress along the virtual motion [J].
    pub maxwell_generalized_work_j: f64,
    /// Generalized force/torque from virtual work or 3-D eggshell functional [J].
    pub virtual_work_j: f64,
    /// Absolute discrepancy `|maxwell - virtual_work|` [J].
    pub abs_discrepancy_j: f64,
    /// Relative discrepancy `abs_discrepancy / max(|maxwell|, |virtual_work|, 1e-30)`.
    pub rel_discrepancy: f64,
    /// Consistency disposition (`Consistent` vs `DisagreedDemoted`).
    pub status: CrossCheckStatus,
    /// Bounded authority (`ImplementationConsistencyEstimate` or `DemotedUncertain`; NEVER `Verified`).
    pub authority: ForceAuthority,
    /// Deterministic descending-severity localization hotspots along the integration contour/surface.
    pub localized_hotspots: Vec<DiscrepancyHotspot>,
}

fn dot2(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0].mul_add(b[0], a[1] * b[1])
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0].mul_add(b[0], a[1].mul_add(b[1], a[2] * b[2]))
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn project_planar_wrench(
    wrench: Wrench,
    frame: &PlanarFrame,
    moment_origin_m: [f64; 3],
    motion: VirtualMotion,
) -> Result<f64, MagneticError> {
    let f = [wrench.force.x, wrench.force.y, wrench.force.z];
    let t = [wrench.torque.x, wrench.torque.y, wrench.torque.z];
    let work = match motion {
        VirtualMotion::Translation { direction_local } => {
            if !direction_local.iter().all(|v| v.is_finite())
                || (direction_local[0] == 0.0 && direction_local[1] == 0.0)
            {
                return Err(MagneticError::Invalid(
                    "translation virtual motion requires a finite nonzero direction",
                ));
            }
            let dir_global = frame.vector_to_global([direction_local[0], direction_local[1], 0.0]);
            dot3(f, dir_global)
        }
        VirtualMotion::Rotation { origin_local_m } => {
            if !origin_local_m.iter().all(|v| v.is_finite()) {
                return Err(MagneticError::Invalid(
                    "rotation virtual motion requires a finite local origin",
                ));
            }
            let rot_origin_global = frame.point_to_global([origin_local_m[0], origin_local_m[1], 0.0]);
            let shift = [
                moment_origin_m[0] - rot_origin_global[0],
                moment_origin_m[1] - rot_origin_global[1],
                moment_origin_m[2] - rot_origin_global[2],
            ];
            let arm_cross_f = cross3(shift, f);
            let torque_about_rot = [
                t[0] + arm_cross_f[0],
                t[1] + arm_cross_f[1],
                t[2] + arm_cross_f[2],
            ];
            let axis_z = frame.vector_to_global([0.0, 0.0, 1.0]);
            dot3(torque_about_rot, axis_z)
        }
    };
    if !work.is_finite() {
        return Err(MagneticError::Invalid(
            "projected Maxwell generalized work is not finite",
        ));
    }
    Ok(work)
}

fn localize_planar_contour_jumps(
    mesh: &TriComplex2,
    thickness_m: f64,
    enclosed_cells: &[usize],
    b_t: &[[f64; 2]],
    h_a_m: &[[f64; 2]],
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Vec<DiscrepancyHotspot>, MagneticError> {
    poll(cancelled)?;
    let trace = mesh
        .trace_for_faces(enclosed_cells.iter().copied())
        .map_err(|_| MagneticError::Invalid("invalid contour selection for localization"))?;
    let mut selected = vec![false; mesh.faces().len()];
    for &c in enclosed_cells {
        selected[c] = true;
    }
    let mut outside = vec![None; mesh.edges().len()];
    for (cell, face) in mesh.faces().iter().enumerate() {
        poll(cancelled)?;
        if !selected[cell] {
            for (a, b) in [(face[0], face[1]), (face[1], face[2]), (face[2], face[0])] {
                if let Some(edge) = mesh.edge_index(a, b) {
                    outside[edge] = Some(cell);
                }
            }
        }
    }
    let mut hotspots = Vec::with_capacity(trace.edges.len());
    for edge in &trace.edges {
        poll(cancelled)?;
        let inner = edge.source_face;
        let Some(outer) = outside[edge.global_edge] else {
            continue;
        };
        let [pa, pb] = edge.oriented_vertices.map(|v| mesh.vertices()[v as usize]);
        let dx = pb[0] - pa[0];
        let dy = pb[1] - pa[1];
        let len = dx.hypot(dy);
        if !len.is_finite() || len <= 0.0 {
            continue;
        }
        let tangent = [dx / len, dy / len];
        let normal = [dy / len, -dx / len];
        let area = len * thickness_m;
        let db = [b_t[outer][0] - b_t[inner][0], b_t[outer][1] - b_t[inner][1]];
        let dh = [h_a_m[outer][0] - h_a_m[inner][0], h_a_m[outer][1] - h_a_m[inner][1]];
        let normal_b_jump_t = dot2(db, normal).abs();
        let tangential_h_jump_a_m = dot2(dh, tangent).abs();

        let traction = |b: [f64; 2], h: [f64; 2]| -> [f64; 2] {
            let hn = dot2(h, normal);
            let p = 0.5 * dot2(b, h);
            [b[0] * hn - p * normal[0], b[1] * hn - p * normal[1]]
        };
        let t_in = traction(b_t[inner], h_a_m[inner]);
        let t_out = traction(b_t[outer], h_a_m[outer]);
        let traction_jump_n = (t_out[0] - t_in[0]).hypot(t_out[1] - t_in[1]) * area;

        hotspots.push(DiscrepancyHotspot {
            entity_id: edge.global_edge,
            inner_cell: inner,
            outer_cell: outer,
            normal_b_jump_t,
            tangential_h_jump_a_m,
            traction_jump_n,
        });
    }
    // Deterministic descending ranking by traction_jump_n with canonical entity_id tie-break.
    hotspots.sort_by(|a, b| {
        b.traction_jump_n
            .total_cmp(&a.traction_jump_n)
            .then_with(|| a.entity_id.cmp(&b.entity_id))
    });
    Ok(hotspots)
}

/// Cross-check planar linear Maxwell-stress contour wrench against planar virtual work.
///
/// Agreement produces `ForceAuthority::ImplementationConsistencyEstimate` (NEVER `Verified`).
/// Disagreement beyond `abs_tol` AND `rel_tol` demotes to `ForceAuthority::DemotedUncertain`
/// and ranks contour edges by local traction/flux jump to localize discretization error.
#[allow(clippy::too_many_arguments)]
pub fn cross_check_planar_force(
    field: &PlanarField<'_>,
    enclosed_cells: &[usize],
    displacement_m: &[[f64; 2]],
    motion: VirtualMotion,
    frame: &PlanarFrame,
    declaration: ForceClaimDeclaration,
    limits: MaxwellForceLimits,
    rel_tol: f64,
    abs_tol: f64,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<ForceCrossCheckReceipt, MagneticError> {
    poll(cancelled)?;
    declaration.validate()?;
    if !rel_tol.is_finite() || rel_tol < 0.0 || !abs_tol.is_finite() || abs_tol < 0.0 {
        return Err(MagneticError::Invalid(
            "cross-check tolerances must be finite non-negative",
        ));
    }
    let maxwell_wrench = field.maxwell_wrench(
        enclosed_cells,
        frame,
        declaration.moment_origin_m,
        limits,
        cancelled,
    )?;
    let maxwell_work =
        project_planar_wrench(maxwell_wrench, frame, declaration.moment_origin_m, motion)?;
    let vw_work = match declaration.deformation {
        DeformationConvention::RigidMaterialCarriedRecoilMagnets => {
            field.rigid_magnet_virtual_work(displacement_m, cancelled)?
        }
        DeformationConvention::RigidTargetNonDeformingLinearExterior => {
            field.virtual_work(displacement_m, cancelled)?
        }
    };
    let abs_disc = (maxwell_work - vw_work).abs();
    let scale = maxwell_work.abs().max(vw_work.abs()).max(1.0e-30);
    let rel_disc = abs_disc / scale;
    let hotspots = localize_planar_contour_jumps(
        field.problem().mesh(),
        field.thickness_m(),
        enclosed_cells,
        field.magnetic_flux_density_t(),
        field.magnetic_field_a_m(),
        cancelled,
    )?;
    let consistent = abs_disc <= abs_tol || rel_disc <= rel_tol;
    Ok(ForceCrossCheckReceipt {
        declaration,
        maxwell_wrench,
        maxwell_generalized_work_j: maxwell_work,
        virtual_work_j: vw_work,
        abs_discrepancy_j: abs_disc,
        rel_discrepancy: rel_disc,
        status: if consistent {
            CrossCheckStatus::Consistent
        } else {
            CrossCheckStatus::DisagreedDemoted
        },
        authority: if consistent {
            ForceAuthority::ImplementationConsistencyEstimate
        } else {
            ForceAuthority::DemotedUncertain
        },
        localized_hotspots: hotspots,
    })
}

/// Cross-check planar nonlinear reversible/recoil Maxwell-stress wrench against nonlinear virtual work.
#[allow(clippy::too_many_arguments)]
pub fn cross_check_planar_nonlinear_force(
    field: &PlanarNonlinearField<'_>,
    enclosed_cells: &[usize],
    displacement_m: &[[f64; 2]],
    motion: VirtualMotion,
    frame: &PlanarFrame,
    declaration: ForceClaimDeclaration,
    limits: MaxwellForceLimits,
    rel_tol: f64,
    abs_tol: f64,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<ForceCrossCheckReceipt, NonlinearMagneticError> {
    poll(cancelled)?;
    declaration.validate()?;
    if !rel_tol.is_finite() || rel_tol < 0.0 || !abs_tol.is_finite() || abs_tol < 0.0 {
        return Err(MagneticError::Invalid(
            "cross-check tolerances must be finite non-negative",
        )
        .into());
    }
    let maxwell_wrench = field.maxwell_wrench(
        enclosed_cells,
        frame,
        declaration.moment_origin_m,
        limits,
        cancelled,
    )?;
    let maxwell_work =
        project_planar_wrench(maxwell_wrench, frame, declaration.moment_origin_m, motion)?;
    let vw_work = match declaration.deformation {
        DeformationConvention::RigidMaterialCarriedRecoilMagnets => {
            field.rigid_magnet_virtual_work(displacement_m, cancelled)?
        }
        DeformationConvention::RigidTargetNonDeformingLinearExterior => {
            field.virtual_work(displacement_m, cancelled)?
        }
    };
    let abs_disc = (maxwell_work - vw_work).abs();
    let scale = maxwell_work.abs().max(vw_work.abs()).max(1.0e-30);
    let rel_disc = abs_disc / scale;
    let hotspots = localize_planar_contour_jumps(
        field.problem().mesh(),
        field.thickness_m(),
        enclosed_cells,
        field.magnetic_flux_density_t(),
        field.magnetic_field_a_m(),
        cancelled,
    )?;
    let consistent = abs_disc <= abs_tol || rel_disc <= rel_tol;
    Ok(ForceCrossCheckReceipt {
        declaration,
        maxwell_wrench,
        maxwell_generalized_work_j: maxwell_work,
        virtual_work_j: vw_work,
        abs_discrepancy_j: abs_disc,
        rel_discrepancy: rel_disc,
        status: if consistent {
            CrossCheckStatus::Consistent
        } else {
            CrossCheckStatus::DisagreedDemoted
        },
        authority: if consistent {
            ForceAuthority::ImplementationConsistencyEstimate
        } else {
            ForceAuthority::DemotedUncertain
        },
        localized_hotspots: hotspots,
    })
}

fn localize_spatial_surface_jumps(
    faces: &[crate::spatial::Face],
    n_cells: usize,
    enclosed_cells: &[usize],
    b_t: &[[f64; 3]],
    h_a_m: &[[f64; 3]],
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Vec<DiscrepancyHotspot>, SpatialMagneticError> {
    if cancelled() {
        return Err(SpatialMagneticError::Cancelled);
    }
    let mut selected = vec![false; n_cells];
    for &c in enclosed_cells {
        if c < n_cells {
            selected[c] = true;
        }
    }
    let mut hotspots = Vec::new();
    for (face_id, face) in faces.iter().enumerate() {
        if cancelled() {
            return Err(SpatialMagneticError::Cancelled);
        }
        if face.cells.len() != 2 {
            continue;
        }
        let (a, b) = (face.cells[0], face.cells[1]);
        let (inner, outer, sign) = match (selected[a], selected[b]) {
            (true, false) => (a, b, 1.0),
            (false, true) => (b, a, -1.0),
            _ => continue,
        };
        let n = face.outward_normal.map(|v| sign * v);
        let db = [
            b_t[outer][0] - b_t[inner][0],
            b_t[outer][1] - b_t[inner][1],
            b_t[outer][2] - b_t[inner][2],
        ];
        let dh = [
            h_a_m[outer][0] - h_a_m[inner][0],
            h_a_m[outer][1] - h_a_m[inner][1],
            h_a_m[outer][2] - h_a_m[inner][2],
        ];
        let normal_b_jump_t = dot3(db, n).abs();
        let dh_x_n = cross3(dh, n);
        let tangential_h_jump_a_m =
            (dh_x_n[0] * dh_x_n[0] + dh_x_n[1] * dh_x_n[1] + dh_x_n[2] * dh_x_n[2]).sqrt();
        let traction = |bv: [f64; 3], hv: [f64; 3]| -> [f64; 3] {
            let hn = dot3(hv, n);
            let p = 0.5 * dot3(bv, hv);
            [
                bv[0] * hn - p * n[0],
                bv[1] * hn - p * n[1],
                bv[2] * hn - p * n[2],
            ]
        };
        let t_in = traction(b_t[inner], h_a_m[inner]);
        let t_out = traction(b_t[outer], h_a_m[outer]);
        let dt = [t_out[0] - t_in[0], t_out[1] - t_in[1], t_out[2] - t_in[2]];
        let traction_jump_n =
            (dt[0] * dt[0] + dt[1] * dt[1] + dt[2] * dt[2]).sqrt() * face.area_m2;
        hotspots.push(DiscrepancyHotspot {
            entity_id: face_id,
            inner_cell: inner,
            outer_cell: outer,
            normal_b_jump_t,
            tangential_h_jump_a_m,
            traction_jump_n,
        });
    }
    hotspots.sort_by(|a, b| {
        b.traction_jump_n
            .total_cmp(&a.traction_jump_n)
            .then_with(|| a.entity_id.cmp(&b.entity_id))
    });
    Ok(hotspots)
}

/// Cross-check 3-D Maxwell-stress surface wrench against 3-D eggshell distributed virtual-work wrench
/// on a linear spatial magnetostatic field (`SpatialMagneticField`).
#[allow(clippy::too_many_arguments)]
pub fn cross_check_spatial_force(
    field: &SpatialMagneticField<'_>,
    enclosed_cells: &[usize],
    eggshell: &PreparedSpatialEggshell<'_>,
    direction_unit: [f64; 3],
    placement: &Se3,
    declaration: ForceClaimDeclaration,
    limits: SpatialMaxwellForceLimits,
    rel_tol: f64,
    abs_tol: f64,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<ForceCrossCheckReceipt, SpatialMagneticError> {
    if cancelled() {
        return Err(SpatialMagneticError::Cancelled);
    }
    declaration
        .validate()
        .map_err(|_| SpatialMagneticError::Invalid("invalid force claim declaration"))?;
    if !rel_tol.is_finite() || rel_tol < 0.0 || !abs_tol.is_finite() || abs_tol < 0.0 {
        return Err(SpatialMagneticError::Invalid(
            "force cross-check tolerances must be finite and non-negative",
        ));
    }
    let d_norm = dot3(direction_unit, direction_unit).sqrt();
    if !d_norm.is_finite() || (d_norm - 1.0).abs() > 1.0e-9 {
        return Err(SpatialMagneticError::Invalid(
            "3-D cross-check projection direction must be a finite unit vector",
        ));
    }
    let mw = field.maxwell_wrench(
        enclosed_cells,
        placement,
        declaration.moment_origin_m,
        limits,
        cancelled,
    )?;
    let ew = field.eggshell_wrench(eggshell, placement, declaration.moment_origin_m, cancelled)?;
    let mw_f = dot3([mw.force.x, mw.force.y, mw.force.z], direction_unit);
    let ew_f = dot3([ew.force.x, ew.force.y, ew.force.z], direction_unit);
    let abs_disc = (mw_f - ew_f).abs();
    let rel_disc = abs_disc / mw_f.abs().max(ew_f.abs()).max(1.0e-30);
    let hotspots = localize_spatial_surface_jumps(
        &field.problem().faces,
        field.problem().mesh().tets.len(),
        enclosed_cells,
        field.flux_density_t(),
        field.field_strength_a_m(),
        cancelled,
    )?;
    let consistent = abs_disc <= abs_tol || rel_disc <= rel_tol;
    Ok(ForceCrossCheckReceipt {
        declaration,
        maxwell_wrench: mw,
        maxwell_generalized_work_j: mw_f,
        virtual_work_j: ew_f,
        abs_discrepancy_j: abs_disc,
        rel_discrepancy: rel_disc,
        status: if consistent {
            CrossCheckStatus::Consistent
        } else {
            CrossCheckStatus::DisagreedDemoted
        },
        authority: if consistent {
            ForceAuthority::ImplementationConsistencyEstimate
        } else {
            ForceAuthority::DemotedUncertain
        },
        localized_hotspots: hotspots,
    })
}

/// Cross-check 3-D Maxwell-stress surface wrench against 3-D eggshell wrench on a nonlinear
/// spatial field (`SpatialNonlinearField`, e.g., TEAM 20 saturating steel plunger/yoke).
#[allow(clippy::too_many_arguments)]
pub fn cross_check_spatial_nonlinear_force(
    field: &SpatialNonlinearField<'_>,
    enclosed_cells: &[usize],
    eggshell: &PreparedSpatialEggshell<'_>,
    direction_unit: [f64; 3],
    placement: &Se3,
    declaration: ForceClaimDeclaration,
    limits: SpatialMaxwellForceLimits,
    rel_tol: f64,
    abs_tol: f64,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<ForceCrossCheckReceipt, SpatialMagneticError> {
    if cancelled() {
        return Err(SpatialMagneticError::Cancelled);
    }
    declaration
        .validate()
        .map_err(|_| SpatialMagneticError::Invalid("invalid force claim declaration"))?;
    if !rel_tol.is_finite() || rel_tol < 0.0 || !abs_tol.is_finite() || abs_tol < 0.0 {
        return Err(SpatialMagneticError::Invalid(
            "force cross-check tolerances must be finite and non-negative",
        ));
    }
    let d_norm = dot3(direction_unit, direction_unit).sqrt();
    if !d_norm.is_finite() || (d_norm - 1.0).abs() > 1.0e-9 {
        return Err(SpatialMagneticError::Invalid(
            "3-D cross-check projection direction must be a finite unit vector",
        ));
    }
    let mw = field.maxwell_wrench(
        enclosed_cells,
        placement,
        declaration.moment_origin_m,
        limits,
        cancelled,
    )?;
    let ew = field.eggshell_wrench(eggshell, placement, declaration.moment_origin_m, cancelled)?;
    let mw_f = dot3([mw.force.x, mw.force.y, mw.force.z], direction_unit);
    let ew_f = dot3([ew.force.x, ew.force.y, ew.force.z], direction_unit);
    let abs_disc = (mw_f - ew_f).abs();
    let rel_disc = abs_disc / mw_f.abs().max(ew_f.abs()).max(1.0e-30);
    let hotspots = localize_spatial_surface_jumps(
        &field.problem().geometry.faces,
        field.problem().mesh().tets.len(),
        enclosed_cells,
        field.flux_density_t(),
        field.field_strength_a_m(),
        cancelled,
    )?;
    let consistent = abs_disc <= abs_tol || rel_disc <= rel_tol;
    Ok(ForceCrossCheckReceipt {
        declaration,
        maxwell_wrench: mw,
        maxwell_generalized_work_j: mw_f,
        virtual_work_j: ew_f,
        abs_discrepancy_j: abs_disc,
        rel_discrepancy: rel_disc,
        status: if consistent {
            CrossCheckStatus::Consistent
        } else {
            CrossCheckStatus::DisagreedDemoted
        },
        authority: if consistent {
            ForceAuthority::ImplementationConsistencyEstimate
        } else {
            ForceAuthority::DemotedUncertain
        },
        localized_hotspots: hotspots,
    })
}

/// Guaranteed Prager–Synge / Repin equilibrated functional enclosure `[lower_bound_j, upper_bound_j]`
/// for a linear planar magnetostatic virtual-work force/torque (`[F]` Verified lane).
#[derive(Debug, Clone, PartialEq)]
pub struct GuaranteedForceEnclosure {
    /// Declared force-claim convention (held variables, deformation, frame, origin, material, gauge).
    pub declaration: ForceClaimDeclaration,
    /// Discrete virtual-work functional evaluated on the primal P1 field [J].
    pub nominal_work_j: f64,
    /// Guaranteed lower bound on the continuum virtual-work functional [J].
    pub lower_bound_j: f64,
    /// Guaranteed upper bound on the continuum virtual-work functional [J].
    pub upper_bound_j: f64,
    /// Guaranteed enclosure half-width `upper - nominal = nominal - lower` [J].
    pub half_width_j: f64,
    /// Exact Prager–Synge energy-norm majorant `M_energy >= ||B - B_h||_{nu}` [J^{1/2}].
    pub energy_majorant_j_sqrt: f64,
    /// Maximum per-triangle RT0 flux divergence residual `|J_z |T| - div(q_eq)|` [A].
    pub max_rt0_divergence_defect_a: f64,
    /// Proven reliability constant (`1.0` for the exact Prager–Synge hypercircle + Cauchy–Schwarz bound).
    pub reliability_constant: f64,
    /// Verified functional-enclosure authority receipt.
    pub authority: ForceAuthority,
}

/// Compute a mathematically guaranteed functional enclosure `[lower_bound_j, upper_bound_j]`
/// around `PlanarField::virtual_work` using exact `H(div)`-conforming RT0 flux equilibration
/// and the Prager–Synge hypercircle theorem (`C_rel = 1.0`, zero unknown constants).
pub fn compute_planar_force_enclosure(
    field: &PlanarField<'_>,
    boundary_potential_wb_m: &[(usize, f64)],
    displacement_m: &[[f64; 2]],
    declaration: ForceClaimDeclaration,
    equilibration_cg: CheckedCgConfig,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<GuaranteedForceEnclosure, MagneticError> {
    poll(cancelled)?;
    declaration.validate()?;
    if field.problem().has_permanent_magnets() || field.is_incremental_response() {
        return Err(MagneticError::Invalid(
            "guaranteed Prager-Synge force enclosure currently requires an induced-linear field without permanent magnets",
        ));
    }
    let currents = field
        .impressed_current_density_a_m2()
        .ok_or(MagneticError::Invalid(
            "guaranteed force enclosure requires an original static current snapshot",
        ))?;
    let mesh = field.problem().mesh();
    let thickness_m = field.thickness_m();
    let n_verts = mesh.vertices().len();
    let n_cells = mesh.faces().len();
    let n_edges = mesh.edges().len();

    // Verify Dirichlet boundary mask matches original mesh admission and matches field potential.
    let prescribed = crate::planar::PlanarMagnetostatics::admit_mesh_boundary(
        mesh,
        boundary_potential_wb_m,
        cancelled,
    )?;
    for (v, maybe_val) in prescribed.iter().enumerate() {
        if let Some(val) = *maybe_val {
            let tol = 1.0e-9 * val.abs().max(1.0);
            if (field.potential_wb_m()[v] - val).abs() > tol {
                return Err(MagneticError::Invalid(
                    "enclosure boundary_potential_wb_m does not match the solved field potential",
                ));
            }
        }
    }

    // Build edge -> incident triangles map and exact 2-D triangle areas / centroids.
    let mut edge_cells: Vec<Vec<usize>> = vec![Vec::new(); n_edges];
    let mut cell_areas = Vec::with_capacity(n_cells);
    let mut cell_centroids = Vec::with_capacity(n_cells);
    for (cell, face) in mesh.faces().iter().enumerate() {
        poll(cancelled)?;
        let pts = face.map(|v| mesh.vertices()[v as usize]);
        let area = 0.5
            * ((pts[1][0] - pts[0][0]) * (pts[2][1] - pts[0][1])
                - (pts[1][1] - pts[0][1]) * (pts[2][0] - pts[0][0]))
                .abs();
        if !area.is_finite() || area <= 0.0 {
            return Err(MagneticError::Invalid("degenerate triangle in enclosure mesh"));
        }
        cell_areas.push(area);
        cell_centroids.push([
            (pts[0][0] + pts[1][0] + pts[2][0]) / 3.0,
            (pts[0][1] + pts[1][1] + pts[2][1]) / 3.0,
        ]);
        for (a, b) in [(face[0], face[1]), (face[1], face[2]), (face[2], face[0])] {
            let e = mesh
                .edge_index(a, b)
                .ok_or(MagneticError::Invalid("missing triangle edge"))?;
            edge_cells[e].push(cell);
        }
    }

    // For each edge, compute canonical normal pointing outward from edge_cells[e][0],
    // classify whether active (interior or Dirichlet boundary; homogeneous Neumann edges carry 0 flux),
    // and compute average primal flux phi_avg from q_h = -nu grad(A_h) = (H_y, -H_x).
    let q_h: Vec<[f64; 2]> = field
        .magnetic_field_a_m()
        .iter()
        .map(|&h| [h[1], -h[0]])
        .collect();
    let mu = field.problem().permeability_h_m();

    let mut active_edge = vec![false; n_edges];
    let mut edge_weight = vec![0.0_f64; n_edges];
    let mut phi_avg = vec![0.0_f64; n_edges];
    let mut any_dirichlet_edge = false;
    for (e, &[u, v]) in mesh.edges().iter().enumerate() {
        poll(cancelled)?;
        let inc = &edge_cells[e];
        if inc.is_empty() || inc.len() > 2 {
            return Err(MagneticError::Invalid("non-manifold edge in enclosure mesh"));
        }
        let pu = mesh.vertices()[u as usize];
        let pv = mesh.vertices()[v as usize];
        let dx = pv[0] - pu[0];
        let dy = pv[1] - pu[1];
        let len = dx.hypot(dy);
        if !len.is_finite() || len <= 0.0 {
            return Err(MagneticError::Invalid("zero-length edge in enclosure mesh"));
        }
        let mid = [0.5 * (pu[0] + pv[0]), 0.5 * (pu[1] + pv[1])];
        let mut normal = [dy / len, -dx / len];
        let c0 = cell_centroids[inc[0]];
        if dot2([mid[0] - c0[0], mid[1] - c0[1]], normal) < 0.0 {
            normal = [-normal[0], -normal[1]];
        }
        if inc.len() == 2 {
            active_edge[e] = true;
            let t0 = inc[0];
            let t1 = inc[1];
            // Flux-weighted average with inverse permeability weighting matches continuous H_t across jumps!
            let f0 = dot2(q_h[t0], normal) * len;
            let f1 = dot2(q_h[t1], normal) * len;
            let w0 = mu[t1];
            let w1 = mu[t0];
            phi_avg[e] = (w0 * f0 + w1 * f1) / (w0 + w1);
            edge_weight[e] = len / (0.5 * (mu[t0] + mu[t1]));
        } else {
            // Exterior edge: active iff Dirichlet (both endpoints prescribed); homogeneous Neumann has phi == 0.
            let is_dirichlet = prescribed[u as usize].is_some() && prescribed[v as usize].is_some();
            if is_dirichlet {
                any_dirichlet_edge = true;
                active_edge[e] = true;
                let t0 = inc[0];
                phi_avg[e] = dot2(q_h[t0], normal) * len;
                edge_weight[e] = len / mu[t0];
            }
        }
    }
    if !any_dirichlet_edge {
        return Err(MagneticError::Invalid(
            "guaranteed Prager-Synge force enclosure requires at least one Dirichlet exterior edge",
        ));
    }

    // Assemble per-cell divergence defect r[T] = J_z(T) * area_T - (D phi_avg)[T]
    // and SPD cell-centered Laplacian S = D * diag(edge_weight) * D^T.
    let mut div_rhs: Vec<f64> = (0..n_cells)
        .map(|cell| currents[cell] * cell_areas[cell])
        .collect();
    let mut coo = Coo::with_capacity(n_cells, n_cells, 4 * n_edges);
    for e in 0..n_edges {
        if !active_edge[e] {
            continue;
        }
        let inc = &edge_cells[e];
        let w = edge_weight[e];
        let t0 = inc[0];
        div_rhs[t0] -= phi_avg[e];
        coo.push(t0, t0, w);
        if inc.len() == 2 {
            let t1 = inc[1];
            div_rhs[t1] += phi_avg[e];
            coo.push(t1, t1, w);
            coo.push(t0, t1, -w);
            coo.push(t1, t0, -w);
        }
    }
    let s_mat = coo.assemble();
    let s_op = CsrOp::symmetric(s_mat);
    let p_sol = checked_cg(&s_op, &IdentityPrecond, &div_rhs, equilibration_cg, |_| {
        poll(cancelled)
    })
    .map_err(|err| match err {
        CheckedCgError::InvalidInput(why) => MagneticError::Invalid(why),
        CheckedCgError::Interrupted(e) => e,
    })?;
    if !p_sol.report.converged_euclidean() {
        return Err(MagneticError::Nonconvergence(p_sol.report));
    }

    // Reconstruct equilibrated edge fluxes phi_eq = phi_avg + W D^T p.
    let mut phi_eq = phi_avg;
    for e in 0..n_edges {
        if !active_edge[e] {
            continue;
        }
        let inc = &edge_cells[e];
        let dp = if inc.len() == 2 {
            p_sol.x[inc[0]] - p_sol.x[inc[1]]
        } else {
            p_sol.x[inc[0]]
        };
        phi_eq[e] += edge_weight[e] * dp;
    }

    // Domain diameter for unconditional global Friedrichs remainder on any residual div_defect.
    let mut min_xy = [f64::INFINITY; 2];
    let mut max_xy = [f64::NEG_INFINITY; 2];
    for v in 0..n_verts {
        let p = mesh.vertices()[v];
        min_xy[0] = min_xy[0].min(p[0]);
        min_xy[1] = min_xy[1].min(p[1]);
        max_xy[0] = max_xy[0].max(p[0]);
        max_xy[1] = max_xy[1].max(p[1]);
    }
    let domain_diam = (max_xy[0] - min_xy[0]).hypot(max_xy[1] - min_xy[1]);

    // Integrate exact RT0 Prager-Synge flux mismatch ||q_eq - q_h||_{mu, Omega} via exact 3-midpoint rule.
    // Use global mu_max for the Friedrichs remainder so ||e||_{L2} <= C_F sqrt(mu_max) ||e||_E holds
    // unconditionally across arbitrary permeability jumps (e.g. iron/air).
    let mu_max = mu.iter().copied().fold(0.0_f64, f64::max);
    let mut flux_sq_sum = 0.0_f64;
    let mut res_sq_sum = 0.0_f64;
    let mut max_div_defect = 0.0_f64;
    for (cell, face) in mesh.faces().iter().enumerate() {
        poll(cancelled)?;
        let pts = face.map(|v| mesh.vertices()[v as usize]);
        let area = cell_areas[cell];
        let vol = area * thickness_m;
        // Opposite edge i corresponds to vertex face[i] with opposite vertices (face[(i+1)%3], face[(i+2)%3]).
        let mut phi_out = [0.0_f64; 3];
        for i in 0..3 {
            let a = face[(i + 1) % 3];
            let b = face[(i + 2) % 3];
            let e = mesh
                .edge_index(a, b)
                .ok_or(MagneticError::Invalid("missing triangle edge"))?;
            let sign = if edge_cells[e][0] == cell { 1.0 } else { -1.0 };
            phi_out[i] = sign * phi_eq[e];
        }
        let div_flux = phi_out[0] + phi_out[1] + phi_out[2];
        let div_defect = (currents[cell] * area - div_flux).abs();
        max_div_defect = max_div_defect.max(div_defect);
        res_sq_sum += mu_max * (thickness_m / area) * div_defect * div_defect;

        let midpoints = [
            [0.5 * (pts[1][0] + pts[2][0]), 0.5 * (pts[1][1] + pts[2][1])],
            [0.5 * (pts[2][0] + pts[0][0]), 0.5 * (pts[2][1] + pts[0][1])],
            [0.5 * (pts[0][0] + pts[1][0]), 0.5 * (pts[0][1] + pts[1][1])],
        ];
        let inv_2a = 0.5 / area;
        let qh = q_h[cell];
        for mp in midpoints {
            let mut qe = [0.0_f64; 2];
            for i in 0..3 {
                qe[0] += phi_out[i] * (mp[0] - pts[i][0]) * inv_2a;
                qe[1] += phi_out[i] * (mp[1] - pts[i][1]) * inv_2a;
            }
            let diff_sq = (qe[0] - qh[0]).powi(2) + (qe[1] - qh[1]).powi(2);
            flux_sq_sum += (mu[cell] * vol / 3.0) * diff_sq;
        }
    }
    let m_energy = fs_math::det::sqrt(flux_sq_sum) + domain_diam * fs_math::det::sqrt(res_sq_sum);

    // Evaluate nominal virtual work and exact 2x2 traceless Maxwell-stress collar norms.
    let nominal_work_j = field.virtual_work(displacement_m, cancelled)?;
    let mut norm_sq_mu_b = 0.0_f64;
    let mut lambda_max = 0.0_f64;
    for (cell, face) in mesh.faces().iter().enumerate() {
        poll(cancelled)?;
        let pts = face.map(|v| mesh.vertices()[v as usize]);
        let grads = gradients(pts)?;
        let u = face.map(|v| displacement_m[v as usize]);
        let mut g_u = [[0.0_f64; 2]; 2];
        for k in 1..3 {
            let du = [u[k][0] - u[0][0], u[k][1] - u[0][1]];
            g_u[0][0] += du[0] * grads[k][0];
            g_u[0][1] += du[0] * grads[k][1];
            g_u[1][0] += du[1] * grads[k][0];
            g_u[1][1] += du[1] * grads[k][1];
        }
        let a = g_u[0][0] - g_u[1][1];
        let b_off = g_u[0][1] + g_u[1][0];
        let lambda_u = a.hypot(b_off);
        if lambda_u == 0.0 {
            continue;
        }
        lambda_max = lambda_max.max(lambda_u);
        let bf = field.magnetic_flux_density_t()[cell];
        let mb = [a * bf[0] + b_off * bf[1], b_off * bf[0] - a * bf[1]];
        let vol = cell_areas[cell] * thickness_m;
        norm_sq_mu_b += (vol / mu[cell]) * (mb[0] * mb[0] + mb[1] * mb[1]);
    }
    let half_width_j =
        fs_math::det::sqrt(norm_sq_mu_b) * m_energy + 0.5 * lambda_max * m_energy * m_energy;
    if !half_width_j.is_finite() || !nominal_work_j.is_finite() {
        return Err(MagneticError::Invalid(
            "guaranteed force enclosure is not finite",
        ));
    }

    Ok(GuaranteedForceEnclosure {
        declaration,
        nominal_work_j,
        lower_bound_j: nominal_work_j - half_width_j,
        upper_bound_j: nominal_work_j + half_width_j,
        half_width_j,
        energy_majorant_j_sqrt: m_energy,
        max_rt0_divergence_defect_a: max_div_defect,
        reliability_constant: 1.0,
        authority: ForceAuthority::VerifiedFunctionalEnclosure {
            reliability_constant: 1.0,
        },
    })
}

/// Per-element demagnetization operating-point margin against knee/recoil limits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElementDemagnetizationMargin {
    /// Original mesh triangle index.
    pub cell: usize,
    /// Physical H projected along the magnet's remanence direction [A/m].
    pub parallel_field_a_m: f64,
    /// Perpendicular H magnitude [A/m].
    pub transverse_field_a_m: f64,
    /// Signed margin above the irreversible demagnetization knee (`H_parallel - H_min_knee`) [A/m].
    /// Negative values indicate knee breach / irreversible demagnetization risk!
    pub lower_parallel_margin_a_m: f64,
    /// Signed margin below the upper parallel limit (`H_max - H_parallel`) [A/m].
    pub upper_parallel_margin_a_m: f64,
    /// Signed margin below the maximum transverse field limit (`H_trans_max - H_trans`) [A/m].
    pub transverse_margin_a_m: f64,
    /// Minimum of the three signed margins [A/m].
    pub min_margin_a_m: f64,
    /// Whether this element lies inside all recoil/knee operating limits.
    pub admitted: bool,
}

/// Aggregate demagnetization audit disposition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DemagnetizationStatus {
    /// All evaluated permanent-magnet elements remain strictly inside their recoil/knee envelope.
    WithinRecoilEnvelope,
    /// One or more permanent-magnet elements breached their temperature-dependent knee/recoil envelope.
    KneeBreached {
        /// Sorted mesh triangle indices breaching the envelope.
        breached_cells: Vec<usize>,
    },
}

/// Per-element demagnetization margin audit report across all permanent-magnet cells.
#[derive(Debug, Clone, PartialEq)]
pub struct DemagnetizationAuditReport {
    /// Evaluation temperature label [K] (optional, recorded for thermal/elevated-T audits).
    pub evaluation_temperature_k: Option<f64>,
    /// Per-element operating points and signed margins in deterministic cell order.
    pub element_margins: Vec<ElementDemagnetizationMargin>,
    /// Cell index with the smallest (worst-case) margin to knee/recoil limit.
    pub worst_cell: usize,
    /// Worst-case signed margin [A/m] (negative indicates knee breach).
    pub min_margin_a_m: f64,
    /// Aggregate disposition (`WithinRecoilEnvelope` or `KneeBreached`).
    pub status: DemagnetizationStatus,
}

fn evaluate_recoil_margin(
    cell: usize,
    h: [f64; 2],
    direction: [f64; 2],
    law: &ResolvedRecoilMaterial,
) -> Result<ElementDemagnetizationMargin, MagneticError> {
    let parallel = direction[0].mul_add(h[0], direction[1] * h[1]);
    let transverse = direction[0].mul_add(h[1], -direction[1] * h[0]).abs();
    if !parallel.is_finite() || !transverse.is_finite() {
        return Err(MagneticError::Invalid("non-finite H in demagnetization audit"));
    }
    let range = law.parallel_range_a_m();
    let max_t = law.maximum_transverse_a_m();
    let lower_margin = parallel - range[0];
    let upper_margin = range[1] - parallel;
    let trans_margin = max_t - transverse;
    let min_margin = lower_margin.min(upper_margin).min(trans_margin);
    let admitted = law.admit_operating_point(parallel, transverse).is_ok();
    Ok(ElementDemagnetizationMargin {
        cell,
        parallel_field_a_m: parallel,
        transverse_field_a_m: transverse,
        lower_parallel_margin_a_m: lower_margin,
        upper_parallel_margin_a_m: upper_margin,
        transverse_margin_a_m: trans_margin,
        min_margin_a_m: min_margin,
        admitted,
    })
}

/// Audit per-element demagnetization margins on a linear planar field, optionally evaluating
/// each magnet element's computed `H` against an elevated-temperature [`ResolvedRecoilMaterial`]
/// card (`temperature_override_law`).
pub fn audit_planar_demagnetization(
    field: &PlanarField<'_>,
    temperature_override_law: Option<&ResolvedRecoilMaterial>,
    evaluation_temperature_k: Option<f64>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<DemagnetizationAuditReport, MagneticError> {
    poll(cancelled)?;
    if let Some(t) = evaluation_temperature_k
        && (!t.is_finite() || t <= 0.0)
    {
        return Err(MagneticError::Invalid(
            "evaluation_temperature_k must be finite strictly positive Kelvin",
        ));
    }
    let mut margins = Vec::new();
    let mut breached = Vec::new();
    let mut worst_cell = 0usize;
    let mut min_margin = f64::INFINITY;
    for (cell, maybe_recoil) in field.problem().recoil_materials().iter().enumerate() {
        poll(cancelled)?;
        let Some(recoil) = maybe_recoil else {
            continue;
        };
        let law = temperature_override_law.unwrap_or_else(|| recoil.material());
        let entry = evaluate_recoil_margin(cell, field.magnetic_field_a_m()[cell], recoil.direction(), law)?;
        if !entry.admitted {
            breached.push(cell);
        }
        if entry.min_margin_a_m < min_margin {
            min_margin = entry.min_margin_a_m;
            worst_cell = cell;
        }
        margins.push(entry);
    }
    if margins.is_empty() {
        return Err(MagneticError::Invalid(
            "demagnetization audit requires at least one permanent-magnet recoil element",
        ));
    }
    let status = if breached.is_empty() {
        DemagnetizationStatus::WithinRecoilEnvelope
    } else {
        DemagnetizationStatus::KneeBreached {
            breached_cells: breached,
        }
    };
    Ok(DemagnetizationAuditReport {
        evaluation_temperature_k,
        element_margins: margins,
        worst_cell,
        min_margin_a_m: min_margin,
        status,
    })
}

/// Audit per-element demagnetization margins on a nonlinear planar field (`PlanarNonlinearField`),
/// optionally evaluating computed `H` against an elevated-temperature recoil card.
pub fn audit_planar_nonlinear_demagnetization(
    field: &PlanarNonlinearField<'_>,
    temperature_override_law: Option<&ResolvedRecoilMaterial>,
    evaluation_temperature_k: Option<f64>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<DemagnetizationAuditReport, MagneticError> {
    poll(cancelled)?;
    if let Some(t) = evaluation_temperature_k
        && (!t.is_finite() || t <= 0.0)
    {
        return Err(MagneticError::Invalid(
            "evaluation_temperature_k must be finite strictly positive Kelvin",
        ));
    }
    let mut margins = Vec::new();
    let mut breached = Vec::new();
    let mut worst_cell = 0usize;
    let mut min_margin = f64::INFINITY;
    for (cell, mat) in field.problem().materials().iter().enumerate() {
        poll(cancelled)?;
        let IsotropicMagneticMaterial::Recoil(recoil) = mat else {
            continue;
        };
        let law = temperature_override_law.unwrap_or_else(|| recoil.material());
        let entry = evaluate_recoil_margin(cell, field.magnetic_field_a_m()[cell], recoil.direction(), law)?;
        if !entry.admitted {
            breached.push(cell);
        }
        if entry.min_margin_a_m < min_margin {
            min_margin = entry.min_margin_a_m;
            worst_cell = cell;
        }
        margins.push(entry);
    }
    if margins.is_empty() {
        return Err(MagneticError::Invalid(
            "demagnetization audit requires at least one permanent-magnet recoil element",
        ));
    }
    let status = if breached.is_empty() {
        DemagnetizationStatus::WithinRecoilEnvelope
    } else {
        DemagnetizationStatus::KneeBreached {
            breached_cells: breached,
        }
    };
    Ok(DemagnetizationAuditReport {
        evaluation_temperature_k,
        element_margins: margins,
        worst_cell,
        min_margin_a_m: min_margin,
        status,
    })
}

/// How impressed winding current scales under a mesh shape perturbation `x(s) = x + s V`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeldCurrentShapeMode {
    /// Total integrated current `I_T = J_T * volume_T` per triangle is held fixed (`df/ds = 0`).
    HeldIntegratedCurrent,
    /// Volumetric current density `J_T` [A/m^2] per triangle is held fixed (`df/ds = J_T * dV/ds / 3`).
    HeldCurrentDensity,
}

/// Receipt from an exact discrete shape-derivative adjoint solve of the planar EM residual + force functional.
#[derive(Debug, Clone)]
pub struct ShapeForceAdjointReceipt {
    /// Total discrete shape derivative `dF/ds = (dF/dx)·V - lambda^T ((dK/dx·V) A - df/dx·V)` [J].
    pub total_shape_derivative_j: f64,
    /// Explicit partial geometry derivative `(dF/dx)·V` at fixed `A` [J].
    pub partial_geometry_term_j: f64,
    /// Indirect state-sensitivity adjoint term `-lambda^T ((dK/dx·V) A - df/dx·V)` [J].
    pub adjoint_state_term_j: f64,
    /// Euclidean norm of the adjoint multiplier `||lambda||_2`.
    pub adjoint_norm: f64,
    /// Linear solve report for the discrete adjoint equation `K_{ff} lambda_f = (dF/dA)_f`.
    pub adjoint_solve_report: Option<SolveReport>,
    /// Current scaling convention differentiated along `V`.
    pub current_mode: HeldCurrentShapeMode,
}

/// Compute the exact discrete shape derivative `dF/ds` of `PlanarField::virtual_work(u)`
/// with respect to a mesh vertex velocity field `shape_velocity_m` (`x(s) = x + s * V`)
/// by solving the exact discrete adjoint of the actual FEEC planar magnetostatic residual
/// `K(x) A(x) = f(x)` (Doctrine D8).
#[allow(clippy::too_many_arguments)]
pub fn planar_virtual_work_shape_adjoint(
    field: &PlanarField<'_>,
    boundary_potential_wb_m: &[(usize, f64)],
    virtual_displacement_m: &[[f64; 2]],
    shape_velocity_m: &[[f64; 2]],
    current_mode: HeldCurrentShapeMode,
    limits: WeightedAssemblyLimits,
    adjoint_cg: CheckedCgConfig,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<ShapeForceAdjointReceipt, MagneticError> {
    poll(cancelled)?;
    if field.problem().has_permanent_magnets() || field.is_incremental_response() {
        return Err(MagneticError::Invalid(
            "planar shape-force adjoint requires an original static induced-linear field",
        ));
    }
    let currents = field
        .impressed_current_density_a_m2()
        .ok_or(MagneticError::Invalid(
            "planar shape-force adjoint requires an original static current snapshot",
        ))?;
    let mesh = field.problem().mesh();
    let n_verts = mesh.vertices().len();
    if virtual_displacement_m.len() != n_verts
        || shape_velocity_m.len() != n_verts
        || virtual_displacement_m.iter().flatten().any(|v| !v.is_finite())
        || shape_velocity_m.iter().flatten().any(|v| !v.is_finite())
    {
        return Err(MagneticError::Invalid(
            "virtual_displacement_m and shape_velocity_m must be complete finite nodal fields",
        ));
    }
    let prescribed = crate::planar::PlanarMagnetostatics::admit_mesh_boundary(
        mesh,
        boundary_potential_wb_m,
        cancelled,
    )?;
    for (v, maybe_val) in prescribed.iter().enumerate() {
        if let Some(val) = *maybe_val {
            let tol = 1.0e-9 * val.abs().max(1.0);
            if (field.potential_wb_m()[v] - val).abs() > tol {
                return Err(MagneticError::Invalid(
                    "shape-force adjoint boundary_potential_wb_m does not match the solved field potential",
                ));
            }
        }
    }

    // Assemble exact primal FEEC stiffness K = d0^T M(1/mu) d0 to solve K_{ff} lambda_f = (dF/dA)_f.
    let weights: Vec<CellWeight2> = field
        .problem()
        .permeability_h_m()
        .iter()
        .map(|&mu| CellWeight2::Scalar(1.0 / mu))
        .collect();
    let mass = weighted_mass_matrix_2d(
        mesh,
        1,
        &weights,
        Dims([-1, -1, 2, 0, 2, 0]),
        limits,
        cancelled,
    )
    .map_err(|e| match e {
        fs_feec::weighted::WeightedError::Cancelled => MagneticError::Cancelled,
        other => MagneticError::Assembly(other),
    })?;
    let d0 = incidence_to_csr(&mesh.d0());
    let k_full = stiffness(&d0, mass.matrix());

    let a_nodal = field.potential_wb_m();
    let mu = field.problem().permeability_h_m();
    let mut df_da = vec![0.0_f64; n_verts];
    let mut dr_dx_v = vec![0.0_f64; n_verts];
    let mut partial_geom_term = 0.0_f64;

    for (cell, face) in mesh.faces().iter().enumerate() {
        poll(cancelled)?;
        let pts = face.map(|v| mesh.vertices()[v as usize]);
        let grads = gradients(pts)?;
        let vol = mesh
            .face_measure(cell)
            .ok_or(MagneticError::Invalid("missing triangle measure"))?;
        let nu = 1.0 / mu[cell];

        // Nodal values on this triangle.
        let a_loc = face.map(|v| a_nodal[v as usize]);
        let u_loc = face.map(|v| virtual_displacement_m[v as usize]);
        let v_loc = face.map(|v| shape_velocity_m[v as usize]);

        // grad A = sum_k A_k G_k; U = grad u = sum_k u_k (x) G_k; J_v = grad V = sum_k v_k (x) G_k.
        let mut g_a = [0.0_f64; 2];
        let mut u_mat = [[0.0_f64; 2]; 2];
        let mut j_v = [[0.0_f64; 2]; 2];
        for k in 1..3 {
            let da = a_loc[k] - a_loc[0];
            g_a[0] += da * grads[k][0];
            g_a[1] += da * grads[k][1];
            let du = [u_loc[k][0] - u_loc[0][0], u_loc[k][1] - u_loc[0][1]];
            u_mat[0][0] += du[0] * grads[k][0];
            u_mat[0][1] += du[0] * grads[k][1];
            u_mat[1][0] += du[1] * grads[k][0];
            u_mat[1][1] += du[1] * grads[k][1];
            let dv = [v_loc[k][0] - v_loc[0][0], v_loc[k][1] - v_loc[0][1]];
            j_v[0][0] += dv[0] * grads[k][0];
            j_v[0][1] += dv[0] * grads[k][1];
            j_v[1][0] += dv[1] * grads[k][0];
            j_v[1][1] += dv[1] * grads[k][1];
        }

        // Exact P1 geometry derivatives: dV/ds = V * tr(J_v), dG_i/ds = -J_v^T G_i.
        let tr_jv = j_v[0][0] + j_v[1][1];
        let dvol = vol * tr_jv;
        let dgrads: [[f64; 2]; 3] = core::array::from_fn(|i| {
            [
                -(j_v[0][0] * grads[i][0] + j_v[1][0] * grads[i][1]),
                -(j_v[0][1] * grads[i][0] + j_v[1][1] * grads[i][1]),
            ]
        });

        // Symmetric traceless stress operator M_u = U + U^T - tr(U) I (2x2: [[a, b], [b, -a]]).
        let mu_a = u_mat[0][0] - u_mat[1][1];
        let mu_b = u_mat[0][1] + u_mat[1][0];
        let m_g = [mu_a * g_a[0] + mu_b * g_a[1], mu_b * g_a[0] - mu_a * g_a[1]];

        // 1. Exact dF_T / dA_i = vol * nu * (G_i^T M_u g_a).
        for i in 0..3 {
            df_da[face[i] as usize] += vol * nu * dot2(grads[i], m_g);
        }

        // 2. Exact (dF_T / dx) · V at fixed A and u:
        //    dU/ds = -U * J_v, dg_a/ds = -J_v^T * g_a.
        let du_ds = [
            [
                -(u_mat[0][0] * j_v[0][0] + u_mat[0][1] * j_v[1][0]),
                -(u_mat[0][0] * j_v[0][1] + u_mat[0][1] * j_v[1][1]),
            ],
            [
                -(u_mat[1][0] * j_v[0][0] + u_mat[1][1] * j_v[1][0]),
                -(u_mat[1][0] * j_v[0][1] + u_mat[1][1] * j_v[1][1]),
            ],
        ];
        let dmu_a = du_ds[0][0] - du_ds[1][1];
        let dmu_b = du_ds[0][1] + du_ds[1][0];
        let dg_a = [
            -(j_v[0][0] * g_a[0] + j_v[1][0] * g_a[1]),
            -(j_v[0][1] * g_a[0] + j_v[1][1] * g_a[1]),
        ];
        let quad_g_m_g = dot2(g_a, m_g);
        let dm_g = [
            dmu_a * g_a[0] + dmu_b * g_a[1],
            dmu_b * g_a[0] - dmu_a * g_a[1],
        ];
        partial_geom_term += 0.5 * dvol * nu * quad_g_m_g
            + 0.5 * vol * nu * dot2(g_a, dm_g)
            + vol * nu * dot2(dg_a, m_g);

        // 3. Exact ((dK/dx · V) A - df/dx · V)_i:
        //    (dK_T/ds A)_i = nu * [ dvol * (G_i · g_a) + vol * (dG_i · g_a + G_i · dg_a) ].
        let df_i = match current_mode {
            HeldCurrentShapeMode::HeldIntegratedCurrent => 0.0,
            HeldCurrentShapeMode::HeldCurrentDensity => currents[cell] * (dvol / 3.0),
        };
        for i in 0..3 {
            let dk_a_i = nu
                * (dvol * dot2(grads[i], g_a)
                    + vol * (dot2(dgrads[i], g_a) + dot2(grads[i], dg_a)));
            dr_dx_v[face[i] as usize] += dk_a_i - df_i;
        }
    }

    // Restrict K and dF/dA to free DOFs and solve K_{ff} lambda_f = (dF/dA)_f via checked_cg.
    let free: Vec<usize> = (0..n_verts).filter(|&v| prescribed[v].is_none()).collect();
    let mut index = vec![usize::MAX; n_verts];
    for (i, &v) in free.iter().enumerate() {
        index[v] = i;
    }
    let mut row_ptr = Vec::with_capacity(free.len() + 1);
    row_ptr.push(0);
    let mut cols = Vec::new();
    let mut vals = Vec::new();
    let mut rhs_adj = Vec::with_capacity(free.len());
    for &v in &free {
        poll(cancelled)?;
        let (c_slice, v_slice) = k_full.row(v);
        for (&w, &val) in c_slice.iter().zip(v_slice) {
            if index[w] != usize::MAX {
                cols.push(index[w]);
                vals.push(val);
            }
        }
        row_ptr.push(cols.len());
        rhs_adj.push(df_da[v]);
    }
    let (lambda_free, report) = if free.is_empty() {
        (Vec::new(), None)
    } else {
        let k_ff = Csr::from_parts(free.len(), free.len(), row_ptr, cols, vals);
        let op = CsrOp::symmetric(k_ff);
        let sol = checked_cg(&op, &IdentityPrecond, &rhs_adj, adjoint_cg, |_| {
            poll(cancelled)
        })
        .map_err(|err| match err {
            CheckedCgError::InvalidInput(why) => MagneticError::Invalid(why),
            CheckedCgError::Interrupted(e) => e,
        })?;
        if !sol.report.converged_euclidean() {
            return Err(MagneticError::Nonconvergence(sol.report));
        }
        (sol.x, Some(sol.report))
    };

    let mut adjoint_state_term = 0.0_f64;
    for (&v, &lam) in free.iter().zip(&lambda_free) {
        adjoint_state_term -= lam * dr_dx_v[v];
    }
    let total = partial_geom_term + adjoint_state_term;
    if !total.is_finite() {
        return Err(MagneticError::Invalid(
            "computed discrete shape-force adjoint derivative is not finite",
        ));
    }

    Ok(ShapeForceAdjointReceipt {
        total_shape_derivative_j: total,
        partial_geometry_term_j: partial_geom_term,
        adjoint_state_term_j: adjoint_state_term,
        adjoint_norm: norm2(&lambda_free),
        adjoint_solve_report: report,
        current_mode,
    })
}

/// Convenience helper for converting a [`RecoilOperatingPoint`] into its minimum signed margin [A/m].
#[must_use]
pub fn recoil_operating_point_min_margin_a_m(pt: RecoilOperatingPoint) -> f64 {
    pt.lower_parallel_margin_a_m
        .min(pt.upper_parallel_margin_a_m)
        .min(pt.transverse_margin_a_m)
}

/// Convenience display helper formatting a concise force-claim summary line for audit logs.
#[must_use]
pub fn format_force_claim_tag(decl: &ForceClaimDeclaration, authority: ForceAuthority) -> String {
    let held = match decl.held_variable {
        HeldElectricalVariable::ConstantCurrentCoenergy => "held_I_coenergy",
        HeldElectricalVariable::ConstantFluxEnergy => "held_Psi_energy",
        HeldElectricalVariable::CoupledCircuitFunctional { .. } => "coupled_circuit",
    };
    let auth = match authority {
        ForceAuthority::ImplementationConsistencyEstimate => "consistency_estimate",
        ForceAuthority::DwrEstimate => "dwr_estimate",
        ForceAuthority::DemotedUncertain => "demoted_uncertain",
        ForceAuthority::VerifiedFunctionalEnclosure { .. } => "verified_enclosure",
    };
    format!("{held}:{auth}:frame={}", decl.frame_name)
}

impl fmt::Display for ForceAuthority {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
