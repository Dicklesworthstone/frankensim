//! Switched Reluctance Machine (SRM) built from `fs-em`'s 2D FEEC planar
//! magnetostatic solver (`frankensim-rc-1109-root-3gc12.29.46`).
//!
//! # Physics & No-Fitted-Torque Discipline
//!
//! 1. Given salient-pole geometry `(N_s, N_r)` and source-resolved linear air
//!    and core materials, [`SrmCrossSection::solve_phase_a`] solves the 2D
//!    vector-potential equation `-div(mu^-1 grad A_z) = J_z` via
//!    [`PlanarMagnetostatics`] at any continuous mechanical rotor angle `theta`
//!    and phase current `I`.
//! 2. Rotor torque is extracted by **both** exact discrete co-energy / virtual
//!    work (`PlanarField::virtual_work`) and the air-gap Maxwell stress tensor
//!    contour integral (`PlanarField::maxwell_wrench`) across the homogeneous
//!    3-layer air-gap collar.
//! 3. At zero current (`I = 0`), both torques are identically `0.0 N·m`.
//! 4. [`SrmFluxTable::tabulate_from_2d_feec`] sweeps one periodic rotor pole
//!    pitch `[0, 2*pi/N_r)`, stores every 2D field sample, and extracts the
//!    energy-consistent periodic phase inductance `L(theta)` so multi-phase
//!    electromagnetic torque `tau = 0.5 * sum_ph L'_ph(theta) * i_ph^2` and
//!    flux linkage `lambda_ph = L_ph(theta) * i_ph` share one magnetic co-energy
//!    potential with exact power balance.

#![forbid(unsafe_code)]

use core::f64::consts::PI;

use fs_feec::weighted::WeightedAssemblyLimits;
use fs_material::state_point::ResolvedMaterialStatePoint;
use fs_math::det;
use fs_solver::CheckedCgConfig;

use crate::force::MaxwellForceLimits;
use crate::planar::PlanarMagnetostatics;
use crate::transfer::PlanarFrame;

use super::{AnnularPolarMesh, MachineError, MachineFieldSample, angle_within_arc};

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

/// Maximum phase count supported by the fixed-size SRM component state (`<= 4` phases).
pub const MAX_SRM_PHASES: usize = 4;

/// Geometric and winding specification of a doubly-salient `N_s / N_r`
/// Switched Reluctance Machine (all SI units).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SrmGeometry {
    /// Number of stator poles `N_s` (must be even, `>= 4`, e.g., `6` or `8`).
    pub stator_poles: u32,
    /// Number of rotor poles `N_r` (`>= 2`, `!= N_s`, e.g., `4` or `6`).
    pub rotor_poles: u32,
    /// Rotor shaft inner radius [m] (`> 0`).
    pub rotor_inner_radius_m: f64,
    /// Rotor inter-polar slot root radius [m].
    pub rotor_root_radius_m: f64,
    /// Rotor pole tip outer radius [m].
    pub rotor_outer_radius_m: f64,
    /// Radial air-gap length `g` [m] (`> 0`).
    pub airgap_m: f64,
    /// Stator slot bottom / yoke inner radius [m].
    pub stator_yoke_inner_radius_m: f64,
    /// Stator outer laminations radius [m].
    pub stator_outer_radius_m: f64,
    /// Axial lamination stack length `L_stack` [m] (`> 0`).
    pub stack_length_m: f64,
    /// Rotor salient pole arc `beta_r` [rad] (`0 < beta_r < 2*pi/N_r`).
    pub rotor_pole_arc_rad: f64,
    /// Stator salient pole arc `beta_s` [rad] (`0 < beta_s < 2*pi/N_s`).
    pub stator_pole_arc_rad: f64,
    /// Concentrated turns wound on EACH stator pole (`2 * turns_per_pole` per series phase).
    pub turns_per_pole: f64,
    /// Circumferential polar mesh divisions around `2*pi` (recommended `72..=144`).
    pub circumferential_divisions: usize,
}

impl SrmGeometry {
    /// Validate geometric positivity, radial nesting, and pole-arc bounds.
    ///
    /// # Errors
    /// [`MachineError::Invalid`] if any dimension or pole count is physically invalid.
    pub fn validate(&self) -> Result<(), MachineError> {
        if self.stator_poles < 4
            || !self.stator_poles.is_multiple_of(2)
            || self.rotor_poles < 2
            || self.rotor_poles == self.stator_poles
        {
            return Err(MachineError::Invalid(
                "SRM requires even stator_poles >= 4, rotor_poles >= 2, and stator_poles != rotor_poles",
            ));
        }
        let n_phases = (self.stator_poles / 2) as usize;
        if n_phases > MAX_SRM_PHASES {
            return Err(MachineError::Invalid(
                "SRM phase count (stator_poles / 2) exceeds MAX_SRM_PHASES (4)",
            ));
        }
        let r_bore = self.rotor_outer_radius_m + self.airgap_m;
        let radii = [
            self.rotor_inner_radius_m,
            self.rotor_root_radius_m,
            self.rotor_outer_radius_m,
            r_bore,
            self.stator_yoke_inner_radius_m,
            self.stator_outer_radius_m,
        ];
        if radii.iter().any(|v| !v.is_finite() || *v <= 0.0)
            || radii.windows(2).any(|w| w[1] <= w[0])
            || !(self.airgap_m.is_finite() && self.airgap_m > 0.0)
            || !(self.stack_length_m.is_finite() && self.stack_length_m > 0.0)
            || !(self.turns_per_pole.is_finite() && self.turns_per_pole > 0.0)
            || self.circumferential_divisions < 36
        {
            return Err(MachineError::Invalid(
                "SRM radial dimensions, stack length, turns, or mesh resolution invalid",
            ));
        }
        let r_pitch = 2.0 * PI / f64::from(self.rotor_poles);
        let s_pitch = 2.0 * PI / f64::from(self.stator_poles);
        if !(self.rotor_pole_arc_rad.is_finite()
            && self.rotor_pole_arc_rad > 0.1 * r_pitch
            && self.rotor_pole_arc_rad < 0.9 * r_pitch
            && self.stator_pole_arc_rad.is_finite()
            && self.stator_pole_arc_rad > 0.1 * s_pitch
            && self.stator_pole_arc_rad < 0.9 * s_pitch)
        {
            return Err(MachineError::Invalid(
                "SRM pole arcs must lie strictly within (0.1, 0.9) of their pole pitches",
            ));
        }
        Ok(())
    }

    /// Number of electrical phases (`stator_poles / 2`, diametric pole pairs).
    #[must_use]
    pub const fn num_phases(&self) -> usize {
        (self.stator_poles / 2) as usize
    }

    /// Published Krishnan / Miller 6/4 Switched Reluctance Machine benchmark geometry
    /// (Krishnan, *Switched Reluctance Motor Drives*, Ch. 2 prototype scale:
    /// 6 stator poles, 4 rotor poles, 3 phases, `D_o = 140 mm`, `D_bore = 75 mm`,
    /// `g = 0.5 mm`, `L_stack = 80 mm`, `beta_s = 30 deg`, `beta_r = 32 deg`,
    /// `N_pole = 45` turns per pole).
    #[must_use]
    pub fn krishnan_6_4_benchmark() -> Self {
        Self {
            stator_poles: 6,
            rotor_poles: 4,
            rotor_inner_radius_m: 0.012,
            rotor_root_radius_m: 0.024,
            rotor_outer_radius_m: 0.037,
            airgap_m: 0.0005,
            stator_yoke_inner_radius_m: 0.056,
            stator_outer_radius_m: 0.070,
            stack_length_m: 0.080,
            rotor_pole_arc_rad: 32.0 * PI / 180.0,
            stator_pole_arc_rad: 30.0 * PI / 180.0,
            turns_per_pole: 45.0,
            circumferential_divisions: 144,
        }
    }
}

/// 2D FEEC magnetostatic evaluator for a Switched Reluctance Machine cross-section.
pub struct SrmCrossSection {
    geometry: SrmGeometry,
    air: ResolvedMaterialStatePoint,
    core: ResolvedMaterialStatePoint,
}

impl SrmCrossSection {
    /// Construct a 2D SRM magnetostatic solver using source-resolved linear air
    /// and ferromagnetic lamination materials.
    ///
    /// # Errors
    /// [`MachineError::Invalid`] if geometry validation fails.
    pub fn new(
        geometry: SrmGeometry,
        air: ResolvedMaterialStatePoint,
        core: ResolvedMaterialStatePoint,
    ) -> Result<Self, MachineError> {
        geometry.validate()?;
        Ok(Self {
            geometry,
            air,
            core,
        })
    }

    /// Borrow underlying geometry.
    #[must_use]
    pub const fn geometry(&self) -> &SrmGeometry {
        &self.geometry
    }

    /// Solve the 2D planar magnetostatic field for Phase A (stator poles `0` and
    /// `N_s/2`) excited with `current_a` at continuous mechanical angle
    /// `rotor_angle_rad`, returning flux linkage, stored magnetic energy,
    /// exact discrete co-energy torque (`virtual_work`), and air-gap Maxwell
    /// stress torque (`maxwell_wrench`).
    ///
    /// At `current_a == 0.0`, both co-energy torque and Maxwell torque are
    /// identically `0.0`.
    ///
    /// # Errors
    /// Propagates mesh, magnetostatic CG, virtual-work, or Maxwell-stress errors.
    pub fn solve_phase_a(
        &self,
        rotor_angle_rad: f64,
        current_a: f64,
        cg_config: CheckedCgConfig,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<MachineFieldSample, MachineError> {
        if !(rotor_angle_rad.is_finite() && current_a.is_finite()) {
            return Err(MachineError::Invalid(
                "rotor angle and current must be finite",
            ));
        }
        let g = &self.geometry;
        let r_bore = g.rotor_outer_radius_m + g.airgap_m;
        let dr_gap = g.airgap_m / 3.0;
        // 8 concentric rings -> 7 radial bands:
        //   0: rotor yoke (core)
        //   1: rotor salient poles / interpolar air
        //   2: inner air-gap collar (moves rigidly with rotor)
        //   3: mid air-gap shear band (current-free homogeneous air)
        //   4: outer air-gap collar (stationary homogeneous air)
        //   5: stator salient poles / winding slots
        //   6: stator back-iron yoke (core)
        let radii = [
            g.rotor_inner_radius_m,
            g.rotor_root_radius_m,
            g.rotor_outer_radius_m,
            g.rotor_outer_radius_m + dr_gap,
            g.rotor_outer_radius_m + 2.0 * dr_gap,
            r_bore,
            g.stator_yoke_inner_radius_m,
            g.stator_outer_radius_m,
        ];
        let polar = AnnularPolarMesh::build(
            "srm-2d-cross-section",
            &radii,
            3, // inner_gap_ring: r_rotor_outer + dr_gap
            4, // mid_gap_ring: r_rotor_outer + 2*dr_gap
            g.circumferential_divisions,
            g.stack_length_m,
            rotor_angle_rad,
        )?;

        let n_cells = polar.mesh.faces().len();
        let mut materials = Vec::with_capacity(n_cells);
        let mut slot_sign = vec![0i8; n_cells];

        let r_pitch = 2.0 * PI / f64::from(g.rotor_poles);
        let s_pitch = 2.0 * PI / f64::from(g.stator_poles);
        let half_r_arc = 0.5 * g.rotor_pole_arc_rad;
        let half_s_arc = 0.5 * g.stator_pole_arc_rad;
        let half_s_pitch = 0.5 * s_pitch;

        // Classify each triangle into core vs air and identify Phase A half-slots
        // flanking diametric stator poles 0 (phi = 0) and N_s/2 (phi = pi).
        let mut area_pos_a = 0.0_f64;
        let mut area_neg_a = 0.0_f64;
        let mut area_pos_b = 0.0_f64;
        let mut area_neg_b = 0.0_f64;

        for cid in 0..n_cells {
            let band = polar.cell_band[cid];
            let phi = polar.cell_angle_rad[cid];
            let is_core = match band {
                0 | 6 => true,
                1 => (0..g.rotor_poles)
                    .any(|k| angle_within_arc(phi, f64::from(k) * r_pitch, half_r_arc)),
                5 => (0..g.stator_poles)
                    .any(|m| angle_within_arc(phi, f64::from(m) * s_pitch, half_s_arc)),
                _ => false,
            };
            materials.push(if is_core {
                self.core.clone()
            } else {
                self.air.clone()
            });

            if band == 5 && !is_core {
                let area = polar.mesh.face_measure(cid).unwrap_or(0.0) / g.stack_length_m;
                // Pole 0 centered at phi = 0: +I on (half_s_arc, half_s_pitch), -I on (-half_s_pitch, -half_s_arc).
                let d0 = {
                    let mut d = phi.rem_euclid(2.0 * PI);
                    if d > PI {
                        d -= 2.0 * PI;
                    }
                    d
                };
                if d0 > half_s_arc && d0 <= half_s_pitch {
                    slot_sign[cid] = 1;
                    area_pos_a += area;
                } else if d0 < -half_s_arc && d0 >= -half_s_pitch {
                    slot_sign[cid] = -1;
                    area_neg_a += area;
                } else {
                    // Opposite pole N_s/2 centered at phi = pi (reversed coil polarity so flux closes through rotor).
                    let dpi = {
                        let mut d = (phi - PI).rem_euclid(2.0 * PI);
                        if d > PI {
                            d -= 2.0 * PI;
                        }
                        d
                    };
                    if dpi > half_s_arc && dpi <= half_s_pitch {
                        slot_sign[cid] = -2;
                        area_neg_b += area;
                    } else if dpi < -half_s_arc && dpi >= -half_s_pitch {
                        slot_sign[cid] = 2;
                        area_pos_b += area;
                    }
                }
            }
        }

        if area_pos_a <= 0.0 || area_neg_a <= 0.0 || area_pos_b <= 0.0 || area_neg_b <= 0.0 {
            return Err(MachineError::Invalid(
                "SRM mesh circumferential resolution too coarse to resolve winding slots",
            ));
        }

        let ni = g.turns_per_pole * current_a;
        let mut j_z = vec![0.0_f64; n_cells];
        for (cid, &tag) in slot_sign.iter().enumerate() {
            j_z[cid] = match tag {
                1 => ni / area_pos_a,
                -1 => -ni / area_neg_a,
                2 => ni / area_pos_b,
                -2 => -ni / area_neg_b,
                _ => 0.0,
            };
        }

        let limits = WeightedAssemblyLimits {
            max_dofs: polar.mesh.vertices().len().max(polar.mesh.edges().len()) + 16,
            max_cells: n_cells + 16,
            max_triplets: n_cells * 9 + 64,
        };
        let problem = PlanarMagnetostatics::new(polar.mesh, materials, limits, cancelled)?;
        let field = problem.solve(&j_z, &polar.outer_boundary_dirichlet, cg_config, cancelled)?;

        // Phase flux linkage from exact discrete energy identity:
        //   integral(J_z * A_z dV) = I * lambda  =>  lambda = (1 / I) * sum_c (J_z[c] * V_c * mean(A_z)).
        let az = field.potential_wb_m();
        let mut flux_linkage_wb = 0.0_f64;
        if current_a.abs() > 0.0 {
            let mut j_dot_a = 0.0_f64;
            for (cid, face) in problem.mesh().faces().iter().enumerate() {
                if j_z[cid] != 0.0 {
                    let vol = problem.mesh().face_measure(cid).unwrap_or(0.0);
                    let a_mean = (az[face[0] as usize] + az[face[1] as usize] + az[face[2] as usize])
                        / 3.0;
                    j_dot_a += j_z[cid] * vol * a_mean;
                }
            }
            flux_linkage_wb = j_dot_a / current_a;
        }

        let coenergy_torque_nm = field.virtual_work(&polar.rotation_displacement, cancelled)?;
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

        Ok(MachineFieldSample {
            rotor_angle_rad,
            current_a,
            flux_linkage_wb,
            magnetic_energy_j: field.energy_j(),
            coenergy_torque_nm,
            maxwell_torque_nm,
        })
    }
}

/// Tabulated energy-consistent periodic inductance profile `L(theta)` extracted
/// directly from 2D FEEC magnetostatic solves over one rotor pole pitch.
#[derive(Clone, Debug, PartialEq)]
pub struct SrmFluxTable {
    /// Underlying machine geometry.
    pub geometry: SrmGeometry,
    /// Reference current [A] at which the 2D FEEC sweep was executed.
    pub reference_current_a: f64,
    /// Retained raw 2D magnetostatic samples across `[0, 2*pi/N_r)`.
    pub samples: Vec<MachineFieldSample>,
    /// Cosine Fourier coefficients `[a_0, a_1, ..., a_H]` where
    /// `L(theta) = a_0 + sum_{h=1}^H a_h cos(h * N_r * theta)` (aligned at `theta = 0`).
    pub inductance_cosine_harmonics_h: Vec<f64>,
    /// Aligned inductance `L_aligned` (`theta = 0`) [H].
    pub aligned_inductance_h: f64,
    /// Unaligned inductance `L_unaligned` (`theta = pi / N_r`) [H].
    pub unaligned_inductance_h: f64,
}

impl SrmFluxTable {
    /// Tabulate a Switched Reluctance Machine directly from `n_angles` 2D FEEC
    /// solves uniformly spanning `[0, 2*pi / N_r)` (must be `>= 8` and even).
    ///
    /// # Errors
    /// Propagates solver or invalid-parameter errors.
    pub fn tabulate_from_2d_feec(
        cross_section: &SrmCrossSection,
        reference_current_a: f64,
        n_angles: usize,
        max_harmonics: usize,
        cg_config: CheckedCgConfig,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Self, MachineError> {
        if !(reference_current_a.is_finite() && reference_current_a > 0.0)
            || n_angles < 8
            || !n_angles.is_multiple_of(2)
            || max_harmonics == 0
        {
            return Err(MachineError::Invalid(
                "SRM tabulation requires positive current, even n_angles >= 8, and max_harmonics >= 1",
            ));
        }
        let g = *cross_section.geometry();
        let r_pitch = 2.0 * PI / f64::from(g.rotor_poles);
        let mut samples = Vec::with_capacity(n_angles);
        let mut l_vals = Vec::with_capacity(n_angles);
        for k in 0..n_angles {
            let theta = (k as f64) * r_pitch / (n_angles as f64);
            let sample =
                cross_section.solve_phase_a(theta, reference_current_a, cg_config, cancelled)?;
            let l_h = sample.flux_linkage_wb / reference_current_a;
            if !(l_h.is_finite() && l_h > 0.0) {
                return Err(MachineError::Numerical(
                    "SRM 2D FEEC solve produced non-positive phase inductance",
                ));
            }
            l_vals.push(l_h);
            samples.push(sample);
        }

        // Exact discrete cosine transform over one rotor electrical period [0, 2*pi).
        let h_max = max_harmonics.min(n_angles / 2 - 1).max(1);
        let n_f = n_angles as f64;
        let mut coeffs = Vec::with_capacity(h_max + 1);
        let a0 = l_vals.iter().sum::<f64>() / n_f;
        coeffs.push(a0);
        for h in 1..=h_max {
            let mut sum = 0.0_f64;
            for (k, &lv) in l_vals.iter().enumerate() {
                let phi = 2.0 * PI * (h as f64) * (k as f64) / n_f;
                sum += lv * det::cos(phi);
            }
            coeffs.push(2.0 * sum / n_f);
        }

        let aligned_inductance_h = l_vals[0];
        let unaligned_inductance_h = l_vals[n_angles / 2];

        Ok(Self {
            geometry: g,
            reference_current_a,
            samples,
            inductance_cosine_harmonics_h: coeffs,
            aligned_inductance_h,
            unaligned_inductance_h,
        })
    }

    /// Evaluate smooth periodic inductance `L_ph(theta)` [H] and its mechanical
    /// derivative `dL_ph/dtheta` [H/rad] for electrical phase `phase_index`
    /// (`0..num_phases()`).
    #[must_use]
    pub fn phase_inductance_and_derivative(&self, phase_index: usize, theta_rad: f64) -> (f64, f64) {
        let nr = f64::from(self.geometry.rotor_poles);
        let n_ph = self.geometry.num_phases() as f64;
        // Uniform phase electrical spacing 2*pi / n_ph.
        let phi = nr * theta_rad - 2.0 * PI * (phase_index as f64) / n_ph;
        let mut l_val = self.inductance_cosine_harmonics_h[0];
        let mut dl_dtheta = 0.0_f64;
        for (h, &a_h) in self.inductance_cosine_harmonics_h.iter().enumerate().skip(1) {
            let hf = h as f64;
            let (s, c) = det::sin_cos(hf * phi);
            l_val += a_h * c;
            dl_dtheta -= nr * hf * a_h * s;
        }
        (l_val, dl_dtheta)
    }

    /// Evaluate exact multi-phase co-energy torque `0.5 * sum_ph (dL_ph/dtheta) * i_ph^2` [N·m].
    /// Strictly `0.0` when all phase currents are `0.0`.
    #[must_use]
    pub fn electromagnetic_torque_nm(&self, theta_rad: f64, phase_currents_a: &[f64]) -> f64 {
        let mut tau = 0.0_f64;
        for (ph, &i_ph) in phase_currents_a
            .iter()
            .take(self.geometry.num_phases())
            .enumerate()
        {
            if i_ph != 0.0 {
                let (_, dl) = self.phase_inductance_and_derivative(ph, theta_rad);
                tau += 0.5 * dl * i_ph * i_ph;
            }
        }
        tau
    }
}

/// Mechanical and electrical loss parameters of a dynamic Switched Reluctance Machine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SrmDynamicParameters {
    /// Per-phase stator winding resistance `R_ph` [Ω] (`>= 0`).
    pub phase_resistance_ohm: f64,
    /// Rotor inertia `J` [kg·m²] (`> 0`).
    pub rotor_inertia_kg_m2: f64,
    /// Viscous bearing damping `b` [N·m·s/rad] (`>= 0`).
    pub bearing_drag_nm_s_per_rad: f64,
}

/// Dynamic state of a multi-phase Switched Reluctance Machine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SrmState {
    /// Phase flux linkages `[lambda_0, ..., lambda_{P-1}]` (unused trailing slots zero).
    pub phase_flux_wb: [f64; MAX_SRM_PHASES],
    /// Mechanical rotor angle [rad].
    pub rotor_angle_rad: f64,
    /// Mechanical rotor angular speed [rad/s].
    pub rotor_speed_rad_s: f64,
}

impl Default for SrmState {
    fn default() -> Self {
        Self {
            phase_flux_wb: [0.0; MAX_SRM_PHASES],
            rotor_angle_rad: 0.0,
            rotor_speed_rad_s: 0.0,
        }
    }
}

/// Step observables and exact energy ledger for one dynamic SRM step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SrmStepOutput {
    /// Midpoint phase currents `[i_0, ..., i_{P-1}]` [A].
    pub phase_currents_a: [f64; MAX_SRM_PHASES],
    /// Midpoint rotor speed [rad/s].
    pub rotor_speed_rad_s: f64,
    /// Midpoint electromagnetic torque ON the rotor [N·m].
    pub electromagnetic_torque_nm: f64,
    /// Total electrical work entering phase ports [J].
    pub electrical_work_j: f64,
    /// External mechanical shaft work entering rotor [J].
    pub shaft_work_j: f64,
    /// Copper + bearing heat dissipated [J].
    pub dissipated_j: f64,
    /// Change in magnetic + kinetic stored energy [J].
    pub stored_change_j: f64,
    /// Discrete energy balance residual `(W_elec + W_shaft - Q_diss) - Delta E` [J].
    pub energy_residual_j: f64,
}

/// Composable multi-phase Switched Reluctance Machine backed by a 2D FEEC [`SrmFluxTable`].
pub struct SwitchedReluctanceMachine {
    table: SrmFluxTable,
    dyn_params: SrmDynamicParameters,
    #[cfg(feature = "component")]
    ports: Vec<PortSpec>,
}

impl SwitchedReluctanceMachine {
    /// Construct a dynamic multi-phase SRM from a 2D FEEC-tabulated [`SrmFluxTable`].
    ///
    /// # Errors
    /// [`MachineError::Invalid`] if resistance, inertia, or damping parameters are invalid.
    pub fn new(table: SrmFluxTable, dyn_params: SrmDynamicParameters) -> Result<Self, MachineError> {
        table.geometry.validate()?;
        if !(dyn_params.phase_resistance_ohm.is_finite()
            && dyn_params.phase_resistance_ohm >= 0.0
            && dyn_params.rotor_inertia_kg_m2.is_finite()
            && dyn_params.rotor_inertia_kg_m2 > 0.0
            && dyn_params.bearing_drag_nm_s_per_rad.is_finite()
            && dyn_params.bearing_drag_nm_s_per_rad >= 0.0)
        {
            return Err(MachineError::Invalid(
                "SRM dynamic parameters require R >= 0, J > 0, b >= 0",
            ));
        }
        #[cfg(feature = "component")]
        let ports = {
            let n_ph = table.geometry.num_phases();
            let mut ps = Vec::with_capacity(n_ph + 2);
            let names = ["phase_a", "phase_b", "phase_c", "phase_d"];
            for &name in names.iter().take(n_ph) {
                ps.push(
                    PortSpec::power(
                        StableId::new(name).map_err(|_| MachineError::Invalid("port id"))?,
                        PortKind::ElectricalVoltageCurrent,
                        PortRole::EffortIn,
                        NonZeroUsize::MIN,
                    )
                    .map_err(|_| MachineError::Invalid("SRM phase port"))?,
                );
            }
            ps.push(
                PortSpec::power(
                    StableId::new("shaft").map_err(|_| MachineError::Invalid("port id"))?,
                    PortKind::RotationalTorqueAngularVelocity,
                    PortRole::EffortIn,
                    NonZeroUsize::MIN,
                )
                .map_err(|_| MachineError::Invalid("SRM shaft port"))?,
            );
            ps.push(
                PortSpec::heat(
                    StableId::new("heat").map_err(|_| MachineError::Invalid("port id"))?,
                    PortRole::EffortIn,
                )
                .map_err(|_| MachineError::Invalid("SRM heat port"))?,
            );
            ps
        };
        Ok(Self {
            table,
            dyn_params,
            #[cfg(feature = "component")]
            ports,
        })
    }

    /// Underlying 2D FEEC flux table.
    #[must_use]
    pub const fn flux_table(&self) -> &SrmFluxTable {
        &self.table
    }

    /// Number of active electrical phases.
    #[must_use]
    pub const fn num_phases(&self) -> usize {
        self.table.geometry.num_phases()
    }

    /// Instantaneous stored energy `0.5 * sum_ph lambda_ph^2 / L_ph(theta) + 0.5 * J * omega^2` [J].
    ///
    /// # Errors
    /// [`MachineError::Numerical`] on non-finite state or non-positive inductance.
    pub fn stored_energy_j(&self, state: &SrmState) -> Result<f64, MachineError> {
        let n_ph = self.num_phases();
        if !state.rotor_angle_rad.is_finite()
            || !state.rotor_speed_rad_s.is_finite()
            || !state.phase_flux_wb[..n_ph].iter().all(|v| v.is_finite())
        {
            return Err(MachineError::Numerical("SRM state contains non-finite value"));
        }
        let mut e = 0.5 * self.dyn_params.rotor_inertia_kg_m2 * state.rotor_speed_rad_s * state.rotor_speed_rad_s;
        for ph in 0..n_ph {
            let (l_h, _) = self.table.phase_inductance_and_derivative(ph, state.rotor_angle_rad);
            if !(l_h.is_finite() && l_h > 0.0) {
                return Err(MachineError::Numerical("SRM phase inductance non-positive"));
            }
            let lam = state.phase_flux_wb[ph];
            e += 0.5 * lam * lam / l_h;
        }
        if !e.is_finite() {
            return Err(MachineError::Numerical("SRM stored energy overflowed"));
        }
        Ok(e)
    }

    /// Advance one implicit energy-consistent midpoint step of duration `dt_s`
    /// under held phase voltages `phase_voltages_v` and external shaft torque `shaft_torque_nm`.
    ///
    /// Uses the exact constitutive discrete-gradient torque
    /// `tau_bar = -Delta_theta H_mag / Delta_theta` when `|Delta_theta| > 1e-10`
    /// (limiting smoothly to `0.5 * sum_ph (dL_ph/dtheta) * i_ph^2`), guaranteeing
    /// machine-precision energy conservation across magnetic, kinetic, electrical,
    /// mechanical, and dissipative channels.
    ///
    /// # Errors
    /// Refuses non-positive `dt_s`, non-finite inputs, or non-convergent nonlinear step.
    pub fn step(
        &self,
        old: &SrmState,
        dt_s: f64,
        phase_voltages_v: &[f64],
        shaft_torque_nm: f64,
        new: &mut SrmState,
    ) -> Result<SrmStepOutput, MachineError> {
        let n_ph = self.num_phases();
        if !(dt_s.is_finite() && dt_s > 0.0 && shaft_torque_nm.is_finite())
            || phase_voltages_v.len() != n_ph
            || !phase_voltages_v.iter().all(|v| v.is_finite())
        {
            return Err(MachineError::Invalid("invalid SRM step inputs or dt_s"));
        }
        let e_old = self.stored_energy_j(old)?;
        let r_ph = self.dyn_params.phase_resistance_ohm;
        let j_inv = 1.0 / self.dyn_params.rotor_inertia_kg_m2;
        let b_drag = self.dyn_params.bearing_drag_nm_s_per_rad;

        // Implicit discrete-gradient fixed-point iteration on (lambda_next, theta_next, omega_next).
        let mut lam_n = old.phase_flux_wb;
        let mut theta_n = old.rotor_angle_rad;
        let mut omega_n = old.rotor_speed_rad_s;
        let mut i_bar = [0.0_f64; MAX_SRM_PHASES];
        let mut tau_bar = 0.0_f64;
        let mut omega_bar = old.rotor_speed_rad_s;

        let mut converged = false;
        for _ in 0..48 {
            let lam_prev = lam_n;
            let theta_prev = theta_n;
            let omega_prev = omega_n;

            let theta_mid = 0.5 * (old.rotor_angle_rad + theta_n);
            let dtheta = theta_n - old.rotor_angle_rad;

            // Exact symmetric discrete gradient of H_mag = 0.5 * sum_ph lam_ph^2 / L_ph(theta):
            //   i_bar_ph = 0.5 * (1/L(theta_old) + 1/L(theta_new)) * lam_mid_ph
            //   -tau_bar = 0.25 * sum_ph (lam_old^2 + lam_new^2) * (1/L(theta_new) - 1/L(theta_old)) / dtheta
            // Verify: sum_ph i_bar_ph * (lam_new - lam_old) - tau_bar * dtheta
            //       = 0.5 * sum_ph (lam_new^2 / L(theta_new) - lam_old^2 / L(theta_old)) EXACTLY!
            tau_bar = 0.0;
            for ph in 0..n_ph {
                let (l0, dl0) = self.table.phase_inductance_and_derivative(ph, old.rotor_angle_rad);
                let (l1, dl1) = self.table.phase_inductance_and_derivative(ph, theta_n);
                let inv_l0 = 1.0 / l0;
                let inv_l1 = 1.0 / l1;
                let mean_inv_l = 0.5 * (inv_l0 + inv_l1);
                // Solve linear implicit step for lam_n[ph]:
                //   (lam_n - lam_0) / dt = v - R * mean_inv_l * 0.5 * (lam_0 + lam_n)
                let alpha = 0.5 * dt_s * r_ph * mean_inv_l;
                lam_n[ph] = (old.phase_flux_wb[ph] * (1.0 - alpha) + dt_s * phase_voltages_v[ph])
                    / (1.0 + alpha);
                let lam_mid = 0.5 * (old.phase_flux_wb[ph] + lam_n[ph]);
                i_bar[ph] = mean_inv_l * lam_mid;

                let mean_lam_sq =
                    0.5 * (old.phase_flux_wb[ph] * old.phase_flux_wb[ph] + lam_n[ph] * lam_n[ph]);
                let d_inv_l_dtheta = if dtheta.abs() > 1e-9 {
                    (inv_l1 - inv_l0) / dtheta
                } else {
                    let (lm, dlm) = self.table.phase_inductance_and_derivative(ph, theta_mid);
                    let _ = (dl0, dl1);
                    -dlm / (lm * lm)
                };
                // tau_em = -dH_mag/dtheta = -0.5 * mean_lam_sq * d(1/L)/dtheta
                tau_bar += -0.5 * mean_lam_sq * d_inv_l_dtheta;
            }

            // Solve implicit midpoint mechanical update for omega_n and theta_n:
            //   (omega_n - omega_0) / dt = J^-1 * (tau_bar + shaft_torque - b * 0.5 * (omega_0 + omega_n))
            let beta = 0.5 * dt_s * b_drag * j_inv;
            omega_n = (old.rotor_speed_rad_s * (1.0 - beta)
                + dt_s * j_inv * (tau_bar + shaft_torque_nm))
                / (1.0 + beta);
            omega_bar = 0.5 * (old.rotor_speed_rad_s + omega_n);
            theta_n = old.rotor_angle_rad + dt_s * omega_bar;

            let mut diff = (theta_n - theta_prev).abs() + (omega_n - omega_prev).abs();
            for ph in 0..n_ph {
                diff = diff.max((lam_n[ph] - lam_prev[ph]).abs());
            }
            if diff <= 1e-13 * (1.0 + theta_n.abs() + omega_n.abs()) {
                converged = true;
                break;
            }
        }

        if !converged {
            return Err(MachineError::Numerical(
                "SRM implicit discrete-gradient step failed to converge (reduce dt_s)",
            ));
        }

        let mut next_state = SrmState {
            phase_flux_wb: [0.0; MAX_SRM_PHASES],
            rotor_angle_rad: theta_n,
            rotor_speed_rad_s: omega_n,
        };
        next_state.phase_flux_wb[..n_ph].copy_from_slice(&lam_n[..n_ph]);
        let e_new = self.stored_energy_j(&next_state)?;
        let stored_change_j = e_new - e_old;

        let mut electrical_work_j = 0.0_f64;
        let mut copper_heat_j = 0.0_f64;
        for ph in 0..n_ph {
            electrical_work_j += dt_s * phase_voltages_v[ph] * i_bar[ph];
            copper_heat_j += dt_s * r_ph * i_bar[ph] * i_bar[ph];
        }
        let shaft_work_j = dt_s * shaft_torque_nm * omega_bar;
        let bearing_heat_j = dt_s * b_drag * omega_bar * omega_bar;
        let dissipated_j = (copper_heat_j + bearing_heat_j).max(0.0);
        let energy_residual_j = (electrical_work_j + shaft_work_j - dissipated_j) - stored_change_j;

        *new = next_state;
        Ok(SrmStepOutput {
            phase_currents_a: i_bar,
            rotor_speed_rad_s: omega_bar,
            electromagnetic_torque_nm: tau_bar,
            electrical_work_j,
            shaft_work_j,
            dissipated_j,
            stored_change_j,
            energy_residual_j,
        })
    }
}

#[cfg(feature = "component")]
impl Component for SwitchedReluctanceMachine {
    type State = SrmState;
    type Error = MachineError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-em::machines::srm::SwitchedReluctanceMachine",
        state_family: "switched-reluctance-machine",
        schema_grammar: "phase flux linkages [0..num_phases], mechanical rotor_angle_rad, rotor_speed_rad_s",
        codec_grammar: "num_phases + 2 IEEE-754 f64 bit words (-0.0 normalized to +0.0)",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &SrmState) -> Result<f64, MachineError> {
        SwitchedReluctanceMachine::stored_energy_j(self, state)
    }

    fn propose(
        &self,
        old: &SrmState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut SrmState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, MachineError> {
        cx.checkpoint().map_err(|_| MachineError::Cancelled)?;
        let n_ph = self.num_phases();
        if inputs.len() != n_ph + 2 || outputs.len() != n_ph + 2 {
            return Err(MachineError::Invalid(
                "SwitchedReluctanceMachine port vector length mismatch",
            ));
        }
        let t_sink_k = inputs[n_ph + 1];
        if !(t_sink_k.is_finite() && t_sink_k > 0.0) {
            return Err(MachineError::Invalid(
                "SRM heat sink temperature must be finite and > 0 K",
            ));
        }
        let out = self.step(old, dt_s, &inputs[..n_ph], inputs[n_ph], new)?;
        let heat_port_in_w = -out.dissipated_j / dt_s;
        outputs[..n_ph].copy_from_slice(&out.phase_currents_a[..n_ph]);
        outputs[n_ph] = out.rotor_speed_rad_s;
        outputs[n_ph + 1] = heat_port_in_w;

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

    fn encode_state(&self, state: &SrmState, words: &mut Vec<u64>) -> bool {
        let n_ph = self.num_phases();
        if !state.rotor_angle_rad.is_finite()
            || !state.rotor_speed_rad_s.is_finite()
            || !state.phase_flux_wb[..n_ph].iter().all(|v| v.is_finite())
        {
            return false;
        }
        for &v in &state.phase_flux_wb[..n_ph] {
            words.push((if v == 0.0 { 0.0 } else { v }).to_bits());
        }
        words.push((if state.rotor_angle_rad == 0.0 { 0.0 } else { state.rotor_angle_rad }).to_bits());
        words.push((if state.rotor_speed_rad_s == 0.0 { 0.0 } else { state.rotor_speed_rad_s }).to_bits());
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<SrmState> {
        let n_ph = self.num_phases();
        if words.len() != n_ph + 2 {
            return None;
        }
        let mut s = SrmState::default();
        for ph in 0..n_ph {
            let v = f64::from_bits(words[ph]);
            if !v.is_finite() {
                return None;
            }
            s.phase_flux_wb[ph] = if v == 0.0 { 0.0 } else { v };
        }
        let ang = f64::from_bits(words[n_ph]);
        let spd = f64::from_bits(words[n_ph + 1]);
        if !(ang.is_finite() && spd.is_finite()) {
            return None;
        }
        s.rotor_angle_rad = if ang == 0.0 { 0.0 } else { ang };
        s.rotor_speed_rad_s = if spd == 0.0 { 0.0 } else { spd };
        Some(s)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(u64::from_le_bytes(*b"srm2d001"));
        words.push(u64::from(self.table.geometry.stator_poles));
        words.push(u64::from(self.table.geometry.rotor_poles));
        words.push(self.table.aligned_inductance_h.to_bits());
        words.push(self.table.unaligned_inductance_h.to_bits());
        words.push(self.dyn_params.phase_resistance_ohm.to_bits());
        words.push(self.dyn_params.rotor_inertia_kg_m2.to_bits());
        words.push(self.dyn_params.bearing_drag_nm_s_per_rad.to_bits());
    }
}
