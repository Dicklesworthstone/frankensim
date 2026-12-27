//! Rotating electric machine families built directly on `fs-em`'s 2D FEEC
//! magnetostatic solver and `fs-phs`'s port-Hamiltonian energy engine
//! (`frankensim-rc-1109-root-3gc12.29.46`):
//!
//! - [`srm`]: Switched Reluctance Machine (SRM) — torque computed from
//!   2D magnetostatic co-energy and cross-checked against air-gap Maxwell
//!   stress, tabulated over `(position, current)` into a multi-phase dynamic
//!   machine (`Component` v1 under `#[cfg(feature = "component")]`).
//! - [`wound_field`]: Wound-Field Synchronous Machine (WFSM / EESM) —
//!   `Component` v1 wrapper around [`fs_phs::circuit::wound_field::WoundFieldSynchronousMotor`]
//!   exposing stator alpha/beta, rotor field-winding, shaft, and thermal ports.
//! - [`axial_flux`]: Quasi-3D multi-slice Axial-Flux Permanent-Magnet Machine
//!   (AFPM) — multiple radial 2D slotted permanent-magnet cuts solved with
//!   recoil magnets, capturing zero-current cogging with zero slot-pitch
//!   average and full load torque, explicitly labelled quasi-3D.
//!
//! No pairing modules are introduced; each family exposes its own ports and
//! exact energy accounting.

#![forbid(unsafe_code)]

use core::f64::consts::PI;
use core::fmt;

use fs_math::det;
use fs_rep_mesh::{Metric2, TriComplex2};

use crate::planar::MagneticError;

/// Quasi-3D multi-slice axial-flux permanent-magnet machine.
pub mod axial_flux;
/// Switched reluctance machine from 2D FEEC co-energy & air-gap Maxwell stress.
pub mod srm;
/// Wound-field synchronous machine Component v1 wrapper (adds field winding port).
#[cfg(feature = "component")]
pub mod wound_field;

/// Typed errors for electric machine field solves, tabulation, and stepping.
#[derive(Debug)]
pub enum MachineError {
    /// Invalid geometry, electrical, or mechanical parameter.
    Invalid(&'static str),
    /// Underlying 2D magnetostatic solver or force/virtual-work failure.
    Magnetic(MagneticError),
    /// Underlying port-Hamiltonian or step-solver failure.
    Phs(String),
    /// Numerical range or non-finite output refusal.
    Numerical(&'static str),
    /// Operation cancelled before completion.
    Cancelled,
}

impl fmt::Display for MachineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(msg) => write!(f, "electric machine invalid parameter: {msg}"),
            Self::Magnetic(err) => write!(f, "electric machine magnetostatic error: {err}"),
            Self::Phs(msg) => write!(f, "electric machine pHS error: {msg}"),
            Self::Numerical(msg) => write!(f, "electric machine numerical error: {msg}"),
            Self::Cancelled => write!(f, "electric machine step cancelled"),
        }
    }
}

impl std::error::Error for MachineError {}

impl From<MagneticError> for MachineError {
    fn from(value: MagneticError) -> Self {
        match value {
            MagneticError::Cancelled => Self::Cancelled,
            other => Self::Magnetic(other),
        }
    }
}

/// One static 2D magnetostatic operating-point sample of a rotating machine cross-section.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MachineFieldSample {
    /// Mechanical rotor angle [rad].
    pub rotor_angle_rad: f64,
    /// Excited phase current [A].
    pub current_a: f64,
    /// Phase flux linkage [Wb] (`(N / A_slot) * integral A_z dA * L_stack`).
    pub flux_linkage_wb: f64,
    /// Stored magnetic field energy [J].
    pub magnetic_energy_j: f64,
    /// Torque ON the rotor [N·m] via exact discrete co-energy / virtual work (`dW'/dtheta`).
    pub coenergy_torque_nm: f64,
    /// Torque ON the rotor [N·m] via air-gap Maxwell stress tensor contour integral.
    pub maxwell_torque_nm: f64,
}

/// Band tag marking the central non-magnetic shaft-hub triangles (`0 <= r <= radii[0]`)
/// that close the inner bore so the Maxwell stress contour lies strictly inside the mesh.
pub(crate) const SHAFT_HUB_BAND: usize = usize::MAX;

/// Shared periodic annular polar 2D mesh with a closed central shaft hub and a
/// 3-layer sliding air-gap collar.
///
/// Layout:
/// - Vertex `0` at `[0.0, 0.0]` (shaft center, `rotation_displacement = [0.0, 0.0]`)
///   connected to ring `0` by `n_theta` CCW hub fan triangles (`band = SHAFT_HUB_BAND`,
///   non-magnetic shaft interior, enclosed inside the rotor contour so the Maxwell
///   stress contour has ONLY the single closed air-gap ring strictly inside the mesh).
/// - Rings `0..=inner_gap_ring`: rotor body + inner air-gap layer (vertices rotated by
///   `theta_mod in [0, d_phi)`, integer sector offset `sector_shift`, rigid CCW
///   rotation tangent `[-y, +x]` on every vertex).
/// - `inner_gap_ring..mid_gap_ring`: homogeneous current-free mid-gap shear band
///   connecting rotated rotor-side vertices to stationary stator-side vertices
///   (guaranteed positive-area triangles for every continuous rotor angle).
/// - `mid_gap_ring..n_rings`: outer air-gap layer + stator teeth/slots + stator
///   back iron (stationary, zero displacement, Dirichlet `A_z = 0` on outer ring).
pub(crate) struct AnnularPolarMesh {
    pub mesh: TriComplex2,
    /// Midpoint radius and rotor-frame angle (for rotor rings) or stator-frame angle
    /// (for stator rings) of each triangle, plus its radial band index `0..(n_rings - 1)`.
    pub cell_band: Vec<usize>,
    pub cell_angle_rad: Vec<f64>,
    pub cell_radius_m: Vec<f64>,
    /// All triangles strictly inside `r < radii[mid_gap_ring]` (enclosed by the
    /// homogeneous current-free air-gap Maxwell stress contour).
    pub enclosed_rotor_cells: Vec<usize>,
    /// Complete vertex displacement field for unit CCW rotor rotation `[-y, +x]`
    /// inside `r <= radii[inner_gap_ring]`, transitioning linearly across the
    /// mid-gap shear band to `[0, 0]` on `r >= radii[mid_gap_ring]`.
    pub rotation_displacement: Vec<[f64; 2]>,
    /// Outer-ring Dirichlet boundary vertices (`A_z = 0`).
    pub outer_boundary_dirichlet: Vec<(usize, f64)>,
}

impl AnnularPolarMesh {
    /// Build the sliding-band annular mesh for a continuous mechanical `rotor_angle_rad`.
    pub(crate) fn build(
        label: &str,
        radii: &[f64],
        inner_gap_ring: usize,
        mid_gap_ring: usize,
        n_theta: usize,
        stack_length_m: f64,
        rotor_angle_rad: f64,
    ) -> Result<Self, MachineError> {
        let n_rings = radii.len();
        if n_rings < 4
            || inner_gap_ring == 0
            || mid_gap_ring != inner_gap_ring + 1
            || mid_gap_ring + 1 >= n_rings
            || n_theta < 12
            || !stack_length_m.is_finite()
            || stack_length_m <= 0.0
            || !rotor_angle_rad.is_finite()
        {
            return Err(MachineError::Invalid(
                "invalid annular polar mesh ring specification",
            ));
        }
        for w in radii.windows(2) {
            if !(w[0].is_finite() && w[1].is_finite() && w[0] > 0.0 && w[1] > w[0]) {
                return Err(MachineError::Invalid(
                    "annular mesh radii must be strictly increasing positive finite values",
                ));
            }
        }

        let two_pi = 2.0 * PI;
        let d_phi = two_pi / (n_theta as f64);
        // Decompose rotor_angle_rad = sector_shift * d_phi + theta_mod with
        // theta_mod centered in [-0.5 * d_phi, +0.5 * d_phi) so reflection symmetry
        // theta -> -theta maps theta_mod -> -theta_mod and halves maximum shear skew.
        let angle_wrapped = rotor_angle_rad.rem_euclid(two_pi);
        let sector_shift_f = (angle_wrapped / d_phi).round();
        let theta_mod = angle_wrapped - sector_shift_f * d_phi;

        let n_verts = 1 + n_rings * n_theta + 2 * n_theta;
        let mut vertices = Vec::with_capacity(n_verts);
        let mut rotation_displacement = Vec::with_capacity(n_verts);
        // Vertex 0: central shaft axis [0, 0] (fixed point of CCW rigid rotation [-y, +x]).
        vertices.push([0.0, 0.0]);
        rotation_displacement.push([0.0, 0.0]);
        for (ring, &r) in radii.iter().enumerate() {
            let is_rotor_side = ring <= inner_gap_ring;
            for j in 0..n_theta {
                let phi = (j as f64) * d_phi + if is_rotor_side { theta_mod } else { 0.0 };
                let (s, c) = det::sin_cos(phi);
                let x = r * c;
                let y = r * s;
                vertices.push([x, y]);
                if is_rotor_side {
                    rotation_displacement.push([-y, x]);
                } else {
                    rotation_displacement.push([0.0, 0.0]);
                }
            }
        }
        // Quad-center vertices in BOTH the mid-gap shear band (`band == inner_gap_ring`)
        // and the stationary Maxwell-contour exterior collar (`band == mid_gap_ring`)
        // for symmetric 4-triangle X-subdivision (zero chiral diagonal torque artifact!).
        let shear_center_base = 1 + n_rings * n_theta;
        let r_shear_mid = 0.5 * (radii[inner_gap_ring] + radii[mid_gap_ring]);
        for j in 0..n_theta {
            let phi = ((j as f64) + 0.5) * d_phi + 0.5 * theta_mod;
            let (s, c) = det::sin_cos(phi);
            let x = r_shear_mid * c;
            let y = r_shear_mid * s;
            vertices.push([x, y]);
            rotation_displacement.push([-0.5 * y, 0.5 * x]);
        }
        let x_center_base = shear_center_base + n_theta;
        let r_x_mid = 0.5 * (radii[mid_gap_ring] + radii[mid_gap_ring + 1]);
        for j in 0..n_theta {
            let phi = ((j as f64) + 0.5) * d_phi;
            let (s, c) = det::sin_cos(phi);
            vertices.push([r_x_mid * c, r_x_mid * s]);
            rotation_displacement.push([0.0, 0.0]);
        }

        let n_bands = n_rings - 1;
        let n_cells = n_theta + 2 * n_bands * n_theta + 4 * n_theta;
        let mut faces = Vec::with_capacity(n_cells);
        let mut cell_band = Vec::with_capacity(n_cells);
        let mut cell_angle_rad = Vec::with_capacity(n_cells);
        let mut cell_radius_m = Vec::with_capacity(n_cells);
        let mut enclosed_rotor_cells =
            Vec::with_capacity(n_theta + 2 * mid_gap_ring * n_theta + 2 * n_theta);

        // 1. Central shaft hub disc fan triangles: [0, ring0[j], ring0[j+1]] (strictly CCW).
        let r_hub_mid = 0.5 * radii[0];
        for j in 0..n_theta {
            let jn = (j + 1) % n_theta;
            let v0 = (1 + j) as u32;
            let v1 = (1 + jn) as u32;
            let cid = faces.len();
            faces.push([0, v0, v1]);
            cell_band.push(SHAFT_HUB_BAND);
            let phi_mid = (((j as f64) + 0.5) * d_phi + theta_mod - rotor_angle_rad).rem_euclid(two_pi);
            cell_angle_rad.push(phi_mid);
            cell_radius_m.push(r_hub_mid);
            enclosed_rotor_cells.push(cid);
        }

        // 2. Concentric annular bands (shifted by +1 vertex index for central hub vertex 0).
        for band in 0..n_bands {
            let r_lo = radii[band];
            let r_hi = radii[band + 1];
            let r_mid = 0.5 * (r_lo + r_hi);
            let is_rotor_band = band < inner_gap_ring;
            let is_enclosed = band < mid_gap_ring;
            let base_lo = 1 + band * n_theta;
            let base_hi = 1 + (band + 1) * n_theta;

            for j in 0..n_theta {
                let jn = (j + 1) % n_theta;
                let v00 = (base_lo + j) as u32;
                let v01 = (base_lo + jn) as u32;
                let v10 = (base_hi + j) as u32;
                let v11 = (base_hi + jn) as u32;

                let phi_stator_mid = ((j as f64) + 0.5) * d_phi
                    + if is_rotor_band { theta_mod } else { 0.0 };
                let cell_phi = if is_rotor_band {
                    (phi_stator_mid - rotor_angle_rad).rem_euclid(two_pi)
                } else {
                    phi_stator_mid.rem_euclid(two_pi)
                };

                if band == inner_gap_ring || band == mid_gap_ring {
                    // Symmetric 4-triangle X-subdivision around quad center `vc`:
                    // eliminates chiral diagonal skew in BOTH the shear band (virtual_work)
                    // and the exterior Maxwell-stress contour collar (maxwell_wrench)!
                    let vc = if band == inner_gap_ring {
                        (shear_center_base + j) as u32
                    } else {
                        (x_center_base + j) as u32
                    };
                    for tri in [
                        [v00, vc, v01],
                        [v01, vc, v11],
                        [v11, vc, v10],
                        [v10, vc, v00],
                    ] {
                        let cid = faces.len();
                        faces.push(tri);
                        cell_band.push(band);
                        cell_angle_rad.push(cell_phi);
                        cell_radius_m.push(r_mid);
                        if is_enclosed {
                            enclosed_rotor_cells.push(cid);
                        }
                    }
                } else {
                    // Alternating reflection-symmetric CCW diagonals (even j: v00->v11,
                    // odd j: v10->v01) so phi -> -phi maps the entire mesh onto itself!
                    let tris = if j % 2 == 0 {
                        [[v00, v10, v11], [v00, v11, v01]]
                    } else {
                        [[v00, v10, v01], [v10, v11, v01]]
                    };
                    for tri in tris {
                        let cid = faces.len();
                        faces.push(tri);
                        cell_band.push(band);
                        cell_angle_rad.push(cell_phi);
                        cell_radius_m.push(r_mid);
                        if is_enclosed {
                            enclosed_rotor_cells.push(cid);
                        }
                    }
                }
            }
        }

        let metric = Metric2::planar(stack_length_m)
            .map_err(|_| MachineError::Invalid("invalid planar stack length"))?;
        let mesh = TriComplex2::from_indexed_triangles(label, vertices, faces, metric)
            .map_err(|_| MachineError::Invalid("failed to build annular TriComplex2"))?;

        // Outer stator boundary ring carries Dirichlet A_z = 0 (complete exterior boundary).
        let outer_base = 1 + (n_rings - 1) * n_theta;
        let outer_boundary_dirichlet: Vec<(usize, f64)> =
            (0..n_theta).map(|j| (outer_base + j, 0.0)).collect();

        Ok(Self {
            mesh,
            cell_band,
            cell_angle_rad,
            cell_radius_m,
            enclosed_rotor_cells,
            rotation_displacement,
            outer_boundary_dirichlet,
        })
    }
}

/// Check whether an angle `phi` lies inside a symmetric pole arc `arc_rad` centered
/// at `center_rad` modulo `2*pi`.
#[inline]
pub(crate) fn angle_within_arc(phi: f64, center_rad: f64, half_arc_rad: f64) -> bool {
    let two_pi = 2.0 * PI;
    let mut diff = (phi - center_rad).rem_euclid(two_pi);
    if diff > PI {
        diff -= two_pi;
    }
    diff.abs() <= half_arc_rad
}
