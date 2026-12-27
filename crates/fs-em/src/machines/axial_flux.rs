//! Quasi-3D multi-slice Axial-Flux Permanent-Magnet (AFPM) machine built from
//! `fs-em`'s 2D FEEC magnetostatic solver with source-backed recoil permanent
//! magnets (`frankensim-rc-1109-root-3gc12.29.46`).
//!
//! # Model Fidelity Label (Explicitly Quasi-3D)
//!
//! [`MODEL_FIDELITY_LABEL`] = `"quasi-3d-multi-slice-2d-magnetostatic"`.
//! The annular active disc `[r_inner_m, r_outer_m]` is partitioned into
//! `n_radial_slices` concentric 2D magnetostatic cuts at midpoint radii `r_k`
//! with radial thickness `dr_k`. Each 2D cut is solved on a periodic circular
//! annulus of air-gap radius `r_k` using [`PlanarMagnetostatics::new_with_material_models`]
//! with [`PlanarMagneticMaterial::Recoil`] rotor magnets, slotted ferromagnetic
//! stator teeth, and a 3-layer homogeneous current-free air-gap collar.
//! Radial flux fringing and 3D end-winding leakage are explicitly NOT modeled.
//!
//! # Physics & Emergent Properties
//!
//! - Torque in every slice is extracted via **both** exact discrete co-energy /
//!   rigid-magnet virtual work (`PlanarField::rigid_magnet_virtual_work`) and
//!   air-gap Maxwell stress (`PlanarField::maxwell_wrench`).
//! - At zero stator current (`I = 0`), the slotted magnet machine produces
//!   nonzero cogging torque (`peak > 0`) whose average over one slot pitch
//!   vanishes (`mean == 0`, conservative periodic magnetic potential).
//! - Dynamic [`AxialFluxMachine`] includes the periodic cogging potential
//!   `U_cog(theta)` inside its stored magnetic energy, preserving exact first-law
//!   energy balance across electrical, shaft, cogging, and thermal ports.

#![forbid(unsafe_code)]

use core::f64::consts::PI;

use fs_feec::weighted::WeightedAssemblyLimits;
use fs_material::field_storage::permanent::ResolvedRecoilMaterial;
use fs_material::state_point::ResolvedMaterialStatePoint;
use fs_math::det;
use fs_solver::CheckedCgConfig;

use crate::force::MaxwellForceLimits;
use crate::planar::PlanarMagnetostatics;
use crate::planar::permanent::{PlanarMagneticMaterial, PlanarRecoilMaterial};
use crate::transfer::PlanarFrame;

use super::{AnnularPolarMesh, MachineError, angle_within_arc};

#[cfg(feature = "component")]
use core::num::NonZeroUsize;
#[cfg(feature = "component")]
use fs_exec::Cx;
#[cfg(feature = "component")]
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
#[cfg(feature = "component")]
use fs_ports::component::{Class, Component, PortRole, PortSpec, Proposal, Receipt};
#[cfg(feature = "component")]
use fs_ports::{PortKind, StableId};

/// Explicit model-fidelity label required by bead `frankensim-rc-1109-root-3gc12.29.46`.
pub const MODEL_FIDELITY_LABEL: &str = "quasi-3d-multi-slice-2d-magnetostatic";

/// Geometric specification of a slotted single-sided Axial-Flux Permanent-Magnet
/// (AFPM) disc machine (all SI units).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AxialFluxGeometry {
    /// Active magnet/stator inner disc radius `R_in` [m] (`> 0`).
    pub r_inner_m: f64,
    /// Active magnet/stator outer disc radius `R_out` [m] (`> R_in`).
    pub r_outer_m: f64,
    /// Number of magnetic pole pairs `p` (`>= 1`, total magnets = `2*p`).
    pub pole_pairs: u32,
    /// Number of stator winding slots `Q_s` (`>= 3`, multiple of `3`).
    pub stator_slots: u32,
    /// Number of radial 2D magnetostatic slices spanning `[R_in, R_out]` (`>= 1`).
    pub n_radial_slices: usize,
    /// Axial mechanical air gap `g` [m] (`> 0`).
    pub airgap_m: f64,
    /// Axial permanent-magnet thickness `h_m` [m] (`> 0`).
    pub magnet_thickness_m: f64,
    /// Axial rotor back-iron yoke thickness `h_ry` [m] (`> 0`).
    pub rotor_yoke_thickness_m: f64,
    /// Axial stator tooth / slot depth `h_tooth` [m] (`> 0`).
    pub stator_tooth_height_m: f64,
    /// Axial stator back-iron yoke thickness `h_sy` [m] (`> 0`).
    pub stator_yoke_thickness_m: f64,
    /// Magnet pole-arc-to-pole-pitch ratio `alpha_m in (0.3, 0.95)`.
    pub magnet_arc_ratio: f64,
    /// Stator tooth-width-to-slot-pitch ratio `alpha_t in (0.3, 0.85)`.
    pub tooth_width_ratio: f64,
    /// Effective turns per stator slot `N_slot` (`> 0`).
    pub turns_per_slot: f64,
    /// Circumferential polar mesh divisions per 2D slice (recommended `72..=144`).
    pub circumferential_divisions: usize,
}

impl AxialFluxGeometry {
    /// Validate geometry positivity, slice fit, and pole/slot ratios.
    ///
    /// # Errors
    /// [`MachineError::Invalid`] on any invalid dimension or count.
    pub fn validate(&self) -> Result<(), MachineError> {
        if self.pole_pairs == 0
            || self.stator_slots < 3
            || !self.stator_slots.is_multiple_of(3)
            || self.n_radial_slices == 0
            || self.circumferential_divisions < 36
        {
            return Err(MachineError::Invalid(
                "AFPM requires pole_pairs >= 1, stator_slots multiple of 3, n_radial_slices >= 1, n_theta >= 36",
            ));
        }
        let positive = [
            self.r_inner_m,
            self.r_outer_m,
            self.airgap_m,
            self.magnet_thickness_m,
            self.rotor_yoke_thickness_m,
            self.stator_tooth_height_m,
            self.stator_yoke_thickness_m,
            self.turns_per_slot,
        ];
        if positive.iter().any(|v| !v.is_finite() || *v <= 0.0)
            || self.r_outer_m <= self.r_inner_m
        {
            return Err(MachineError::Invalid(
                "AFPM dimensions must be finite positive with r_outer_m > r_inner_m",
            ));
        }
        if !(self.magnet_arc_ratio.is_finite()
            && self.magnet_arc_ratio > 0.3
            && self.magnet_arc_ratio < 0.95
            && self.tooth_width_ratio.is_finite()
            && self.tooth_width_ratio > 0.3
            && self.tooth_width_ratio < 0.85)
        {
            return Err(MachineError::Invalid(
                "AFPM magnet_arc_ratio in (0.3, 0.95) and tooth_width_ratio in (0.3, 0.85) required",
            ));
        }
        // Ensure innermost radial slice radius stays strictly positive after subtracting
        // rotor half-gap + magnet + rotor yoke.
        let dr = (self.r_outer_m - self.r_inner_m) / (self.n_radial_slices as f64);
        let r_first = self.r_inner_m + 0.5 * dr;
        let inner_radial_clearance =
            r_first - 0.5 * self.airgap_m - self.magnet_thickness_m - self.rotor_yoke_thickness_m;
        if inner_radial_clearance <= 1e-4 {
            return Err(MachineError::Invalid(
                "AFPM inner slice radius too small for rotor yoke + magnet thickness",
            ));
        }
        Ok(())
    }

    /// Published single-sided slotted Axial-Flux Permanent-Magnet benchmark
    /// (Gieras, Wang & Kamper, *Axial Flux Permanent Magnet Brushless Machines*,
    /// 4-pole / 12-slot single-stator single-rotor disc prototype scale:
    /// `R_in = 55 mm`, `R_out = 95 mm`, `2p = 4` poles, `Q_s = 12` slots,
    /// `g = 1.5 mm`, `h_m = 6 mm` NdFeB `B_r = 1.15 T`, `N_slot = 30` turns/slot,
    /// `5` radial slices).
    #[must_use]
    pub fn gieras_single_stator_afpm_benchmark() -> Self {
        Self {
            r_inner_m: 0.055,
            r_outer_m: 0.095,
            pole_pairs: 2,
            stator_slots: 12,
            n_radial_slices: 5,
            airgap_m: 0.0015,
            magnet_thickness_m: 0.006,
            rotor_yoke_thickness_m: 0.008,
            stator_tooth_height_m: 0.014,
            stator_yoke_thickness_m: 0.008,
            magnet_arc_ratio: 0.72,
            tooth_width_ratio: 0.52,
            turns_per_slot: 30.0,
            circumferential_divisions: 96,
        }
    }
}

/// Static 2D magnetostatic result for a single radial slice `k` of an AFPM disc.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AxialFluxSliceResult {
    /// Zero-based radial slice index (`0..n_radial_slices`).
    pub slice_index: usize,
    /// Midpoint radius `r_k` [m] of this slice.
    pub radius_m: f64,
    /// Radial width `dr_k` [m] (extrusion depth of this 2D cut).
    pub radial_width_m: f64,
    /// Slice electromagnetic torque [N·m] via rigid-magnet virtual work (`dW'/dtheta`).
    pub coenergy_torque_nm: f64,
    /// Slice electromagnetic torque [N·m] via air-gap Maxwell stress tensor.
    pub maxwell_torque_nm: f64,
    /// Slice magnetic field energy [J] (fixed-remanence reference).
    pub magnetic_energy_j: f64,
    /// Slice quadrature-axis flux linkage [Wb].
    pub q_flux_linkage_wb: f64,
}

/// Aggregated quasi-3D multi-slice result at one mechanical rotor angle and stator current.
#[derive(Clone, Debug, PartialEq)]
pub struct AxialFluxMultiSliceSample {
    /// Explicit quasi-3D model fidelity tag ([`MODEL_FIDELITY_LABEL`]).
    pub model_fidelity: &'static str,
    /// Mechanical rotor angle [rad].
    pub rotor_angle_rad: f64,
    /// Peak quadrature-axis stator current `I_q` [A].
    pub q_current_a: f64,
    /// Per-slice 2D magnetostatic results across `[R_in, R_out]`.
    pub slices: Vec<AxialFluxSliceResult>,
    /// Total summed torque via rigid-magnet virtual work [N·m].
    pub total_coenergy_torque_nm: f64,
    /// Total summed torque via air-gap Maxwell stress [N·m].
    pub total_maxwell_torque_nm: f64,
    /// Total summed magnetic field energy [J].
    pub total_energy_j: f64,
    /// Total summed quadrature-axis flux linkage [Wb].
    pub total_q_flux_linkage_wb: f64,
}

/// Zero-current slot-pitch cogging torque sweep for the slotted PM axial-flux machine.
#[derive(Clone, Debug, PartialEq)]
pub struct AxialFluxCoggingReport {
    /// Explicit quasi-3D model fidelity tag ([`MODEL_FIDELITY_LABEL`]).
    pub model_fidelity: &'static str,
    /// Fundamental mechanical slot-pitch angle `2*pi / Q_s` [rad].
    pub slot_pitch_rad: f64,
    /// Fundamental cogging spatial order `N_cog = lcm(2*p, Q_s)`.
    pub cogging_order: u32,
    /// Full multi-slice samples across one slot pitch at `I = 0`.
    pub samples: Vec<AxialFluxMultiSliceSample>,
    /// Peak absolute cogging torque via co-energy / rigid-magnet virtual work [N·m].
    pub peak_coenergy_nm: f64,
    /// Peak absolute cogging torque via air-gap Maxwell stress [N·m].
    pub peak_maxwell_nm: f64,
    /// Mean cogging torque over one full slot pitch via virtual work [N·m] (vanishes).
    pub mean_coenergy_nm: f64,
    /// Mean cogging torque over one full slot pitch via Maxwell stress [N·m] (vanishes).
    pub mean_maxwell_nm: f64,
    /// Zero-mean Fourier coefficients `(cos_h, sin_h)` for `h = 1..=H` of
    /// `tau_cog(theta) = sum_{h=1}^H [a_h cos(h * Q_s * theta) + b_h sin(h * Q_s * theta)]`.
    pub cogging_harmonics_nm: Vec<(f64, f64)>,
}

/// Quasi-3D multi-slice 2D FEEC solver for a slotted Axial-Flux Permanent-Magnet machine.
pub struct AxialFluxCrossSection {
    geometry: AxialFluxGeometry,
    air: ResolvedMaterialStatePoint,
    core: ResolvedMaterialStatePoint,
    magnet: ResolvedRecoilMaterial,
}

impl AxialFluxCrossSection {
    /// Construct a multi-slice AFPM solver from geometry and source-resolved air,
    /// ferromagnetic core, and recoil permanent-magnet materials.
    ///
    /// # Errors
    /// [`MachineError::Invalid`] if geometry validation fails.
    pub fn new(
        geometry: AxialFluxGeometry,
        air: ResolvedMaterialStatePoint,
        core: ResolvedMaterialStatePoint,
        magnet: ResolvedRecoilMaterial,
    ) -> Result<Self, MachineError> {
        geometry.validate()?;
        Ok(Self {
            geometry,
            air,
            core,
            magnet,
        })
    }

    /// Borrow machine geometry.
    #[must_use]
    pub const fn geometry(&self) -> &AxialFluxGeometry {
        &self.geometry
    }

    /// Solve one radial 2D slice `slice_index` (`0..n_radial_slices`) at continuous
    /// rotor angle `rotor_angle_rad` and peak quadrature current `q_current_a`.
    ///
    /// # Errors
    /// Propagates mesh, recoil-operating-envelope, CG, virtual-work, or Maxwell-stress errors.
    pub fn solve_slice(
        &self,
        slice_index: usize,
        rotor_angle_rad: f64,
        q_current_a: f64,
        cg_config: CheckedCgConfig,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<AxialFluxSliceResult, MachineError> {
        let g = &self.geometry;
        if slice_index >= g.n_radial_slices || !(rotor_angle_rad.is_finite() && q_current_a.is_finite()) {
            return Err(MachineError::Invalid(
                "invalid AFPM slice index, angle, or current",
            ));
        }
        let dr = (g.r_outer_m - g.r_inner_m) / (g.n_radial_slices as f64);
        let r_k = g.r_inner_m + ((slice_index as f64) + 0.5) * dr;
        let half_g = 0.5 * g.airgap_m;
        let dr_gap = g.airgap_m / 3.0;
        let r_mag_out = r_k - half_g;
        let r_mag_in = r_mag_out - g.magnet_thickness_m;
        let r_ry_in = r_mag_in - g.rotor_yoke_thickness_m;
        let r_stator_in = r_k + half_g;
        let r_sy_in = r_stator_in + g.stator_tooth_height_m;
        let r_sy_out = r_sy_in + g.stator_yoke_thickness_m;

        // 8 concentric rings -> 7 radial bands:
        //   0: rotor back iron (core)
        //   1: rotor alternating N/S recoil magnets + inter-magnet air
        //   2: inner air-gap collar (moves rigidly with rotor)
        //   3: mid air-gap shear band (homogeneous current-free air)
        //   4: outer air-gap collar (stationary homogeneous air)
        //   5: slotted stator teeth (core) + winding slots (air + J_z)
        //   6: stator back iron (core)
        let radii = [
            r_ry_in,
            r_mag_in,
            r_mag_out,
            r_mag_out + dr_gap,
            r_mag_out + 2.0 * dr_gap,
            r_stator_in,
            r_sy_in,
            r_sy_out,
        ];
        let polar = AnnularPolarMesh::build(
            "afpm-2d-radial-slice",
            &radii,
            3, // inner_gap_ring
            4, // mid_gap_ring
            g.circumferential_divisions,
            dr,
            rotor_angle_rad,
        )?;

        let n_cells = polar.mesh.faces().len();
        let mut models = Vec::with_capacity(n_cells);
        let mut slot_of_cell = vec![None::<usize>; n_cells];
        let mut slot_areas = vec![0.0_f64; g.stator_slots as usize];

        let two_pi = 2.0 * PI;
        let n_poles = 2 * g.pole_pairs;
        let pole_pitch = two_pi / f64::from(n_poles);
        let half_mag_arc = 0.5 * g.magnet_arc_ratio * pole_pitch;
        let slot_pitch = two_pi / f64::from(g.stator_slots);
        let half_tooth_arc = 0.5 * g.tooth_width_ratio * slot_pitch;
        let verts = polar.mesh.vertices();

        for cid in 0..n_cells {
            let band = polar.cell_band[cid];
            let phi = polar.cell_angle_rad[cid];
            let model = match band {
                0 | 6 => PlanarMagneticMaterial::Linear(self.core.clone()),
                1 => {
                    let mut pole_sign = 0.0_f64;
                    for m in 0..n_poles {
                        let center = f64::from(m) * pole_pitch;
                        if angle_within_arc(phi, center, half_mag_arc) {
                            pole_sign = if m % 2 == 0 { 1.0 } else { -1.0 };
                            break;
                        }
                    }
                    if pole_sign != 0.0 {
                        // Compute exact unit radial vector in stator frame at triangle centroid.
                        let face = polar.mesh.faces()[cid];
                        let cx = (verts[face[0] as usize][0]
                            + verts[face[1] as usize][0]
                            + verts[face[2] as usize][0])
                            / 3.0;
                        let cy = (verts[face[0] as usize][1]
                            + verts[face[1] as usize][1]
                            + verts[face[2] as usize][1])
                            / 3.0;
                        let rn = det::hypot(cx, cy).max(1e-15);
                        let dir = [pole_sign * cx / rn, pole_sign * cy / rn];
                        PlanarMagneticMaterial::Recoil(PlanarRecoilMaterial::new(
                            self.magnet.clone(),
                            dir,
                        )?)
                    } else {
                        PlanarMagneticMaterial::Linear(self.air.clone())
                    }
                }
                5 => {
                    let is_tooth = (0..g.stator_slots)
                        .any(|s| angle_within_arc(phi, f64::from(s) * slot_pitch, half_tooth_arc));
                    if is_tooth {
                        PlanarMagneticMaterial::Linear(self.core.clone())
                    } else {
                        // Slot `s` sits between tooth `s` and tooth `s + 1`.
                        let s_idx = ((phi / slot_pitch).floor() as usize) % (g.stator_slots as usize);
                        slot_of_cell[cid] = Some(s_idx);
                        slot_areas[s_idx] += polar.mesh.face_measure(cid).unwrap_or(0.0) / dr;
                        PlanarMagneticMaterial::Linear(self.air.clone())
                    }
                }
                _ => PlanarMagneticMaterial::Linear(self.air.clone()),
            };
            models.push(model);
        }

        if slot_areas.iter().any(|&a| a <= 0.0) {
            return Err(MachineError::Invalid(
                "AFPM slice circumferential resolution too coarse to resolve every stator slot",
            ));
        }

        // Quadrature-axis balanced slot excitation:
        //   J_z(slot s) = -(N_slot * I_q / A_slot) * cos(p * (phi_slot_s - rotor_angle_rad)).
        // Produces positive CCW torque ON the rotor with exact zero net DC current.
        let p_f = f64::from(g.pole_pairs);
        let mut unit_turn_density = vec![0.0_f64; n_cells];
        let mut j_z = vec![0.0_f64; n_cells];
        for (cid, slot_opt) in slot_of_cell.iter().enumerate() {
            if let Some(s_idx) = *slot_opt {
                let phi_slot = ((s_idx as f64) + 0.5) * slot_pitch;
                let w_s = -(g.turns_per_slot / slot_areas[s_idx])
                    * det::cos(p_f * (phi_slot - rotor_angle_rad));
                unit_turn_density[cid] = w_s;
                j_z[cid] = w_s * q_current_a;
            }
        }

        let limits = WeightedAssemblyLimits {
            max_dofs: polar.mesh.vertices().len().max(polar.mesh.edges().len()) + 16,
            max_cells: n_cells + 16,
            max_triplets: n_cells * 9 + 64,
        };
        let problem =
            PlanarMagnetostatics::new_with_material_models(polar.mesh, models, limits, cancelled)?;
        let field = problem.solve(&j_z, &polar.outer_boundary_dirichlet, cg_config, cancelled)?;

        // Quadrature-axis flux linkage = integral (unit_turn_density * A_z dV).
        let az = field.potential_wb_m();
        let mut q_flux_linkage_wb = 0.0_f64;
        for (cid, face) in problem.mesh().faces().iter().enumerate() {
            let w_c = unit_turn_density[cid];
            if w_c != 0.0 {
                let vol = problem.mesh().face_measure(cid).unwrap_or(0.0);
                let a_mean = (az[face[0] as usize] + az[face[1] as usize] + az[face[2] as usize])
                    / 3.0;
                q_flux_linkage_wb += w_c * vol * a_mean;
            }
        }

        let coenergy_torque_nm =
            field.rigid_magnet_virtual_work(&polar.rotation_displacement, cancelled)?;
        let frame = PlanarFrame::new([0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])?;
        let force_limits = MaxwellForceLimits {
            max_cells: n_cells + 16,
            max_edges: problem.mesh().edges().len() + 16,
        };
        let wrench = field.maxwell_wrench(
            &polar.enclosed_rotor_cells,
            &frame,
            [0.0; 3],
            force_limits,
            cancelled,
        )?;
        let maxwell_torque_nm = wrench.torque.z;

        Ok(AxialFluxSliceResult {
            slice_index,
            radius_m: r_k,
            radial_width_m: dr,
            coenergy_torque_nm,
            maxwell_torque_nm,
            magnetic_energy_j: field.energy_j(),
            q_flux_linkage_wb,
        })
    }

    /// Solve all `n_radial_slices` 2D cuts and sum them into a quasi-3D sample.
    ///
    /// # Errors
    /// Propagates [`Self::solve_slice`] errors.
    pub fn solve_multi_slice(
        &self,
        rotor_angle_rad: f64,
        q_current_a: f64,
        cg_config: CheckedCgConfig,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<AxialFluxMultiSliceSample, MachineError> {
        let mut slices = Vec::with_capacity(self.geometry.n_radial_slices);
        let mut total_coenergy_torque_nm = 0.0_f64;
        let mut total_maxwell_torque_nm = 0.0_f64;
        let mut total_energy_j = 0.0_f64;
        let mut total_q_flux_linkage_wb = 0.0_f64;

        for k in 0..self.geometry.n_radial_slices {
            let s = self.solve_slice(k, rotor_angle_rad, q_current_a, cg_config, cancelled)?;
            total_coenergy_torque_nm += s.coenergy_torque_nm;
            total_maxwell_torque_nm += s.maxwell_torque_nm;
            total_energy_j += s.magnetic_energy_j;
            total_q_flux_linkage_wb += s.q_flux_linkage_wb;
            slices.push(s);
        }

        Ok(AxialFluxMultiSliceSample {
            model_fidelity: MODEL_FIDELITY_LABEL,
            rotor_angle_rad,
            q_current_a,
            slices,
            total_coenergy_torque_nm,
            total_maxwell_torque_nm,
            total_energy_j,
            total_q_flux_linkage_wb,
        })
    }

    /// Sweep one full stator slot pitch `[0, 2*pi / Q_s)` at zero stator current
    /// (`q_current_a == 0.0`) to quantify emergent slotted-magnet cogging torque
    /// and verify its zero average over a slot pitch.
    ///
    /// # Errors
    /// Refuses `n_angles < 8` or propagates slice solver errors.
    pub fn sweep_cogging_slot_pitch(
        &self,
        n_angles: usize,
        max_harmonics: usize,
        cg_config: CheckedCgConfig,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<AxialFluxCoggingReport, MachineError> {
        if n_angles < 8 {
            return Err(MachineError::Invalid(
                "cogging slot-pitch sweep requires n_angles >= 8",
            ));
        }
        let g = &self.geometry;
        let slot_pitch_rad = 2.0 * PI / f64::from(g.stator_slots);
        let mut samples = Vec::with_capacity(n_angles);
        let mut sum_co = 0.0_f64;
        let mut sum_mw = 0.0_f64;
        let mut peak_co = 0.0_f64;
        let mut peak_mw = 0.0_f64;

        for k in 0..n_angles {
            let theta = (k as f64) * slot_pitch_rad / (n_angles as f64);
            let s = self.solve_multi_slice(theta, 0.0, cg_config, cancelled)?;
            sum_co += s.total_coenergy_torque_nm;
            sum_mw += s.total_maxwell_torque_nm;
            peak_co = peak_co.max(s.total_coenergy_torque_nm.abs());
            peak_mw = peak_mw.max(s.total_maxwell_torque_nm.abs());
            samples.push(s);
        }

        let n_f = n_angles as f64;
        let mean_coenergy_nm = sum_co / n_f;
        let mean_maxwell_nm = sum_mw / n_f;

        // Extract zero-mean slot-pitch Fourier harmonics of cogging torque (virtual work).
        let h_max = max_harmonics.min(n_angles / 2 - 1).max(1);
        let mut harmonics = Vec::with_capacity(h_max);
        for h in 1..=h_max {
            let mut ac = 0.0_f64;
            let mut bs = 0.0_f64;
            for (k, s) in samples.iter().enumerate() {
                let phi = 2.0 * PI * (h as f64) * (k as f64) / n_f;
                let (sn, cs) = det::sin_cos(phi);
                ac += s.total_coenergy_torque_nm * cs;
                bs += s.total_coenergy_torque_nm * sn;
            }
            harmonics.push((2.0 * ac / n_f, 2.0 * bs / n_f));
        }

        let cogging_order = lcm_u32(2 * g.pole_pairs, g.stator_slots);
        Ok(AxialFluxCoggingReport {
            model_fidelity: MODEL_FIDELITY_LABEL,
            slot_pitch_rad,
            cogging_order,
            samples,
            peak_coenergy_nm: peak_co,
            peak_maxwell_nm: peak_mw,
            mean_coenergy_nm,
            mean_maxwell_nm,
            cogging_harmonics_nm: harmonics,
        })
    }
}

const fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

const fn lcm_u32(a: u32, b: u32) -> u32 {
    (a / gcd_u32(a, b)) * b
}

/// Extracted quasi-3D dynamic parameters of an Axial-Flux Permanent-Magnet machine.
#[derive(Clone, Debug, PartialEq)]
pub struct AxialFluxMachineParameters {
    /// Explicit quasi-3D model fidelity tag ([`MODEL_FIDELITY_LABEL`]).
    pub model_fidelity: &'static str,
    /// Stator slot count `Q_s` governing cogging periodicity.
    pub stator_slots: u32,
    /// Multi-slice 2D FEEC torque constant `K_t = tau_em(I_q) / I_q` [N·m/A = V·s/rad] (`> 0`).
    pub torque_constant_nm_per_a: f64,
    /// Quadrature synchronous winding inductance `L_q` [H] (`> 0`).
    pub q_inductance_h: f64,
    /// Stator phase resistance `R_s` [Ω] (`>= 0`).
    pub phase_resistance_ohm: f64,
    /// Rotor disc inertia `J` [kg·m²] (`> 0`).
    pub rotor_inertia_kg_m2: f64,
    /// Bearing viscous damping `b` [N·m·s/rad] (`>= 0`).
    pub bearing_drag_nm_s_per_rad: f64,
    /// Zero-mean cogging torque Fourier coefficients `(a_h, b_h)` at harmonics `h * Q_s * theta`.
    pub cogging_harmonics_nm: Vec<(f64, f64)>,
}

/// Dynamic state of the quasi-3D [`AxialFluxMachine`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AxialFluxState {
    /// Quadrature-axis winding current `i_q` [A].
    pub q_current_a: f64,
    /// Mechanical rotor angle [rad].
    pub rotor_angle_rad: f64,
    /// Mechanical rotor angular speed [rad/s].
    pub rotor_speed_rad_s: f64,
}

/// Step observables and exact energy balance for one dynamic AFPM step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AxialFluxStepOutput {
    /// Midpoint quadrature-axis current [A].
    pub q_current_a: f64,
    /// Midpoint rotor speed [rad/s].
    pub rotor_speed_rad_s: f64,
    /// Electromagnetic load torque `K_t * i_q` [N·m].
    pub load_torque_nm: f64,
    /// Slotted permanent-magnet cogging torque [N·m].
    pub cogging_torque_nm: f64,
    /// Total torque ON the rotor `load + cogging` [N·m].
    pub total_torque_nm: f64,
    /// Electrical work entering the q-axis port [J].
    pub electrical_work_j: f64,
    /// Mechanical external work entering the shaft port [J].
    pub shaft_work_j: f64,
    /// Copper + bearing heat dissipated [J].
    pub dissipated_j: f64,
    /// Change in inductor + cogging-potential + kinetic stored energy [J].
    pub stored_change_j: f64,
    /// Exact discrete energy conservation residual [J].
    pub energy_residual_j: f64,
}

/// Composable quasi-3D Axial-Flux Permanent-Magnet machine (`Component` v1 under
/// `#[cfg(feature = "component")]`), explicitly labelled [`MODEL_FIDELITY_LABEL`].
pub struct AxialFluxMachine {
    params: AxialFluxMachineParameters,
    cogging_potential_offset_j: f64,
    #[cfg(feature = "component")]
    ports: Vec<PortSpec>,
}

impl AxialFluxMachine {
    /// Construct a validated quasi-3D AFPM dynamic machine from multi-slice 2D FEEC parameters.
    ///
    /// # Errors
    /// [`MachineError::Invalid`] if any physical parameter is invalid.
    pub fn new(params: AxialFluxMachineParameters) -> Result<Self, MachineError> {
        if !(params.stator_slots >= 3
            && params.torque_constant_nm_per_a.is_finite()
            && params.torque_constant_nm_per_a > 0.0
            && params.q_inductance_h.is_finite()
            && params.q_inductance_h > 0.0
            && params.phase_resistance_ohm.is_finite()
            && params.phase_resistance_ohm >= 0.0
            && params.rotor_inertia_kg_m2.is_finite()
            && params.rotor_inertia_kg_m2 > 0.0
            && params.bearing_drag_nm_s_per_rad.is_finite()
            && params.bearing_drag_nm_s_per_rad >= 0.0
            && params
                .cogging_harmonics_nm
                .iter()
                .all(|(a, b)| a.is_finite() && b.is_finite()))
        {
            return Err(MachineError::Invalid(
                "invalid AxialFluxMachineParameters",
            ));
        }
        // Shift cogging potential so U_cog(theta) >= 0 everywhere.
        let q_f = f64::from(params.stator_slots);
        let mut amp_bound = 0.0_f64;
        for (idx, &(a_h, b_h)) in params.cogging_harmonics_nm.iter().enumerate() {
            let k_h = ((idx + 1) as f64) * q_f;
            amp_bound += det::hypot(a_h, b_h) / k_h;
        }
        #[cfg(feature = "component")]
        let ports = vec![
            PortSpec::power(
                StableId::new("electrical_q").map_err(|_| MachineError::Invalid("port id"))?,
                PortKind::ElectricalVoltageCurrent,
                PortRole::EffortIn,
                NonZeroUsize::MIN,
            )
            .map_err(|_| MachineError::Invalid("AFPM electrical port"))?,
            PortSpec::power(
                StableId::new("shaft").map_err(|_| MachineError::Invalid("port id"))?,
                PortKind::RotationalTorqueAngularVelocity,
                PortRole::EffortIn,
                NonZeroUsize::MIN,
            )
            .map_err(|_| MachineError::Invalid("AFPM shaft port"))?,
            PortSpec::heat(
                StableId::new("heat").map_err(|_| MachineError::Invalid("port id"))?,
                PortRole::EffortIn,
            )
            .map_err(|_| MachineError::Invalid("AFPM heat port"))?,
        ];
        Ok(Self {
            params,
            cogging_potential_offset_j: amp_bound,
            #[cfg(feature = "component")]
            ports,
        })
    }

    /// Borrow machine parameters (including explicit `model_fidelity` label).
    #[must_use]
    pub const fn parameters(&self) -> &AxialFluxMachineParameters {
        &self.params
    }

    /// Conservative periodic cogging potential `U_cog(theta) >= 0` [J] whose
    /// negative derivative `-dU_cog/dtheta` equals [`Self::cogging_torque_nm`].
    #[must_use]
    pub fn cogging_potential_j(&self, theta_rad: f64) -> f64 {
        let q_f = f64::from(self.params.stator_slots);
        let mut u = self.cogging_potential_offset_j;
        for (idx, &(a_h, b_h)) in self.params.cogging_harmonics_nm.iter().enumerate() {
            let k_h = ((idx + 1) as f64) * q_f;
            let (sn, cs) = det::sin_cos(k_h * theta_rad);
            // d/dtheta [ (-a_h sin(k theta) + b_h cos(k theta)) / k ] = -(a_h cos + b_h sin) = -tau_cog!
            u += (-a_h * sn + b_h * cs) / k_h;
        }
        u
    }

    /// Instantaneous slotted-magnet cogging torque `tau_cog(theta)` [N·m] (exact zero slot-pitch mean).
    #[must_use]
    pub fn cogging_torque_nm(&self, theta_rad: f64) -> f64 {
        let q_f = f64::from(self.params.stator_slots);
        let mut tau = 0.0_f64;
        for (idx, &(a_h, b_h)) in self.params.cogging_harmonics_nm.iter().enumerate() {
            let k_h = ((idx + 1) as f64) * q_f;
            let (sn, cs) = det::sin_cos(k_h * theta_rad);
            tau += a_h * cs + b_h * sn;
        }
        tau
    }

    /// Total physical stored energy `0.5 * L_q * i_q^2 + U_cog(theta) + 0.5 * J * omega^2` [J].
    ///
    /// # Errors
    /// [`MachineError::Numerical`] on non-finite state.
    pub fn stored_energy_j(&self, state: &AxialFluxState) -> Result<f64, MachineError> {
        if ![state.q_current_a, state.rotor_angle_rad, state.rotor_speed_rad_s]
            .iter()
            .all(|v| v.is_finite())
        {
            return Err(MachineError::Numerical("AFPM state is non-finite"));
        }
        let e = 0.5 * self.params.q_inductance_h * state.q_current_a * state.q_current_a
            + self.cogging_potential_j(state.rotor_angle_rad)
            + 0.5
                * self.params.rotor_inertia_kg_m2
                * state.rotor_speed_rad_s
                * state.rotor_speed_rad_s;
        if !e.is_finite() {
            return Err(MachineError::Numerical("AFPM stored energy overflowed"));
        }
        Ok(e)
    }

    /// Advance one energy-consistent discrete-gradient step of duration `dt_s`
    /// under held q-axis voltage `v_q_v` and external shaft torque `shaft_torque_nm`.
    ///
    /// # Errors
    /// Refuses invalid inputs or non-convergent nonlinear step.
    pub fn step(
        &self,
        old: &AxialFluxState,
        dt_s: f64,
        v_q_v: f64,
        shaft_torque_nm: f64,
        new: &mut AxialFluxState,
    ) -> Result<AxialFluxStepOutput, MachineError> {
        if !(dt_s.is_finite() && dt_s > 0.0 && v_q_v.is_finite() && shaft_torque_nm.is_finite()) {
            return Err(MachineError::Invalid("invalid AFPM step inputs or dt_s"));
        }
        let e_old = self.stored_energy_j(old)?;
        let kt = self.params.torque_constant_nm_per_a;
        let lq = self.params.q_inductance_h;
        let rs = self.params.phase_resistance_ohm;
        let j = self.params.rotor_inertia_kg_m2;
        let b = self.params.bearing_drag_nm_s_per_rad;
        let u_old = self.cogging_potential_j(old.rotor_angle_rad);

        let mut i_n = old.q_current_a;
        let mut w_n = old.rotor_speed_rad_s;
        let mut th_n = old.rotor_angle_rad;
        let mut i_bar = old.q_current_a;
        let mut w_bar = old.rotor_speed_rad_s;
        let mut tau_cog_bar = self.cogging_torque_nm(old.rotor_angle_rad);

        let mut converged = false;
        for _ in 0..48 {
            let i_prev = i_n;
            let w_prev = w_n;
            let th_prev = th_n;

            let dth = th_n - old.rotor_angle_rad;
            tau_cog_bar = if dth.abs() > 1e-10 {
                -(self.cogging_potential_j(th_n) - u_old) / dth
            } else {
                self.cogging_torque_nm(0.5 * (old.rotor_angle_rad + th_n))
            };

            // Solve exact 2x2 coupled midpoint linear system for (i_bar, w_bar):
            //   (2*Lq/dt + Rs) * i_bar + Kt * w_bar = v_q + (2*Lq/dt) * i_old
            //   -Kt * i_bar + (2*J/dt + b) * w_bar = tau_cog_bar + shaft_torque + (2*J/dt) * w_old
            let a11 = 2.0 * lq / dt_s + rs;
            let a12 = kt;
            let a21 = -kt;
            let a22 = 2.0 * j / dt_s + b;
            let rhs1 = v_q_v + (2.0 * lq / dt_s) * old.q_current_a;
            let rhs2 = tau_cog_bar + shaft_torque_nm + (2.0 * j / dt_s) * old.rotor_speed_rad_s;
            let det_m = a11 * a22 - a12 * a21;
            i_bar = (a22 * rhs1 - a12 * rhs2) / det_m;
            w_bar = (-a21 * rhs1 + a11 * rhs2) / det_m;

            i_n = 2.0 * i_bar - old.q_current_a;
            w_n = 2.0 * w_bar - old.rotor_speed_rad_s;
            th_n = old.rotor_angle_rad + dt_s * w_bar;

            let diff = (i_n - i_prev).abs() + (w_n - w_prev).abs() + (th_n - th_prev).abs();
            if diff <= 1e-13 * (1.0 + i_n.abs() + w_n.abs() + th_n.abs()) {
                converged = true;
                break;
            }
        }
        if !converged {
            return Err(MachineError::Numerical(
                "AFPM implicit discrete-gradient step did not converge (reduce dt_s)",
            ));
        }

        let next_state = AxialFluxState {
            q_current_a: i_n,
            rotor_angle_rad: th_n,
            rotor_speed_rad_s: w_n,
        };
        let e_new = self.stored_energy_j(&next_state)?;
        let stored_change_j = e_new - e_old;
        let electrical_work_j = dt_s * v_q_v * i_bar;
        let shaft_work_j = dt_s * shaft_torque_nm * w_bar;
        let dissipated_j = (dt_s * (rs * i_bar * i_bar + b * w_bar * w_bar)).max(0.0);
        let energy_residual_j = (electrical_work_j + shaft_work_j - dissipated_j) - stored_change_j;

        *new = next_state;
        Ok(AxialFluxStepOutput {
            q_current_a: i_bar,
            rotor_speed_rad_s: w_bar,
            load_torque_nm: kt * i_bar,
            cogging_torque_nm: tau_cog_bar,
            total_torque_nm: kt * i_bar + tau_cog_bar,
            electrical_work_j,
            shaft_work_j,
            dissipated_j,
            stored_change_j,
            energy_residual_j,
        })
    }
}

#[cfg(feature = "component")]
impl Component for AxialFluxMachine {
    type State = AxialFluxState;
    type Error = MachineError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-em::machines::axial_flux::AxialFluxMachine",
        state_family: "axial-flux-pm-machine-quasi-3d",
        schema_grammar: "q_current_a, mechanical rotor_angle_rad, rotor_speed_rad_s",
        codec_grammar: "3 IEEE-754 f64 bit words (-0.0 normalized to +0.0)",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &AxialFluxState) -> Result<f64, MachineError> {
        AxialFluxMachine::stored_energy_j(self, state)
    }

    fn propose(
        &self,
        old: &AxialFluxState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut AxialFluxState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, MachineError> {
        cx.checkpoint().map_err(|_| MachineError::Cancelled)?;
        if inputs.len() != 3 || outputs.len() != 3 {
            return Err(MachineError::Invalid(
                "AxialFluxMachine requires 3 inputs [v_q, tau_shaft, T_sink] and 3 outputs",
            ));
        }
        let t_sink_k = inputs[2];
        if !(t_sink_k.is_finite() && t_sink_k > 0.0) {
            return Err(MachineError::Invalid(
                "AFPM heat sink temperature must be finite and > 0 K",
            ));
        }
        let out = self.step(old, dt_s, inputs[0], inputs[1], new)?;
        let heat_port_in_w = -out.dissipated_j / dt_s;
        outputs[0] = out.q_current_a;
        outputs[1] = out.rotor_speed_rad_s;
        outputs[2] = heat_port_in_w;

        let scale = (out.electrical_work_j.abs()
            + out.shaft_work_j.abs()
            + out.stored_change_j.abs()
            + out.dissipated_j.abs())
        .max(1.0);
        Ok(Proposal::Step(Receipt {
            stored_change_j: out.stored_change_j,
            dissipated_j: out.dissipated_j,
            numerical_loss_j: out.energy_residual_j,
            entropy_generated_j_per_k: (out.dissipated_j / t_sink_k).max(0.0),
            energy_tolerance_j: 1e-8 * scale,
            residual: out.energy_residual_j.abs(),
            tolerance: 1e-8 * scale,
        }))
    }

    fn encode_state(&self, state: &AxialFluxState, words: &mut Vec<u64>) -> bool {
        if ![state.q_current_a, state.rotor_angle_rad, state.rotor_speed_rad_s]
            .iter()
            .all(|v| v.is_finite())
        {
            return false;
        }
        for v in [state.q_current_a, state.rotor_angle_rad, state.rotor_speed_rad_s] {
            words.push((if v == 0.0 { 0.0 } else { v }).to_bits());
        }
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<AxialFluxState> {
        if words.len() != 3 {
            return None;
        }
        let vals = [
            f64::from_bits(words[0]),
            f64::from_bits(words[1]),
            f64::from_bits(words[2]),
        ];
        if !vals.iter().all(|v| v.is_finite()) {
            return None;
        }
        Some(AxialFluxState {
            q_current_a: if vals[0] == 0.0 { 0.0 } else { vals[0] },
            rotor_angle_rad: if vals[1] == 0.0 { 0.0 } else { vals[1] },
            rotor_speed_rad_s: if vals[2] == 0.0 { 0.0 } else { vals[2] },
        })
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(u64::from_le_bytes(*b"afpmq3d1"));
        words.push(u64::from(self.params.stator_slots));
        words.push(self.params.torque_constant_nm_per_a.to_bits());
        words.push(self.params.q_inductance_h.to_bits());
        words.push(self.params.phase_resistance_ohm.to_bits());
        words.push(self.params.rotor_inertia_kg_m2.to_bits());
        words.push(self.params.bearing_drag_nm_s_per_rad.to_bits());
    }
}
