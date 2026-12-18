//! Finite-thickness compliant-adhesive shear transfer between a shell surface
//! and curved eccentric Timoshenko reinforcements (`frankensim-gok0x`, Layer L3).
//!
//! Generalizes rigid beam-on-shell elimination ([`super::junction::tie_beams_to_shells`])
//! to panel stringers, bonded repairs, and laminated stiffeners where finite
//! adhesive thickness $t_g > 0$, shear modulus $G_g > 0$, peel modulus $E_g > 0$,
//! and Kelvin--Voigt viscosity $\eta \ge 0$ govern shear-lag transfer, relative
//! face slip, and nonnegative interface dissipation.
//!
//! # Exact Finite-Bond Face Kinematics & Rigid-Rotation Invariance
//! Let a curved shell component have midsurface $\mathbf{x}_s$, thickness $h_s$,
//! and outward normal $\mathbf{n}_s$, and let an eccentric curved Timoshenko
//! reinforcement have centroidal curve $\mathbf{x}_b$ standing on `side` $\in \{-1, +1\}$
//! at centroid height $e_b \ge 0$ above its bonded adhesive face across an adhesive
//! layer of thickness $t_g > 0$:
//!
//! - Shell adhesive face: $\mathbf{x}_{f,s} = \mathbf{x}_s + \mathbf{d}_s$,
//!   $\mathbf{d}_s = \text{side}\,\frac{1}{2} h_s\,\mathbf{n}_s$.
//! - Finite bond vector: $\mathbf{d}_g = \text{side}\,t_g\,\mathbf{n}_s$.
//! - Stiffener adhesive face: $\mathbf{x}_{f,b} = \mathbf{x}_{f,s} + \mathbf{d}_g$,
//!   with stiffener arm $\mathbf{d}_b = \mathbf{x}_{f,b} - \mathbf{x}_b \approx -\text{side}\,e_b\,\mathbf{n}_s$.
//!
//! Defining the relative bond-midplane displacement via the Puso-consistent
//! dual-mortar trace $C_{ij}$ from [`super::junction::assemble_polyline_dual_mortar`]:
//!
//! $$\mathbf{x}_{\text{mid},i} = \sum_j C_{ij}\!\left(\mathbf{x}_{m,j} + \mathbf{d}_{s,j} + \tfrac{1}{2}\mathbf{d}_{g,j}\right), \qquad
//! \mathbf{r}_{b,i} = \mathbf{x}_{\text{mid},i} - \mathbf{x}_{b,i},$$
//!
//! $$\boldsymbol{\delta}_{\text{bond},i} = \bigl(\mathbf{u}_{b,i} + \boldsymbol{\theta}_{b,i} \times \mathbf{r}_{b,i}\bigr)
//! - \sum_j C_{ij}\!\left[\mathbf{u}_{m,j} + \boldsymbol{\theta}_{m,j} \times \bigl(\mathbf{d}_{s,j} + \tfrac{1}{2}\mathbf{d}_{g,j}\bigr)\right],$$
//!
//! $$\Delta\boldsymbol{\theta}_{\text{bond},i} = \boldsymbol{\theta}_{b,i} - \sum_j C_{ij}\boldsymbol{\theta}_{m,j}.$$
//!
//! Under **any** common infinitesimal rigid-body translation and rotation
//! $\mathbf{u}(\mathbf{x}) = \mathbf{c} + \boldsymbol{\Omega} \times \mathbf{x}$,
//! $\boldsymbol{\theta} = \boldsymbol{\Omega}$, both $\boldsymbol{\delta}_{\text{bond},i} \equiv \mathbf{0}$
//! and $\Delta\boldsymbol{\theta}_{\text{bond},i} \equiv \mathbf{0}$ vanish identically
//! (zero spurious shear strain, zero energy, zero work, and zero dissipation on
//! curved discretely faceted shells!).
//!
//! The paired transpose $B_{\text{bond}}^T K_{\text{loc}} B_{\text{bond}}$ produces
//! symmetric positive-semidefinite stiffness $K_{\text{bond}} \succeq 0$ and
//! damping $C_{\text{bond}} \succeq 0$, transferring exact equal-and-opposite
//! forces ($\mathbf{F}_{f,b} + \mathbf{F}_{f,s} = \mathbf{0}$) and finite-thickness
//! equilibrated moments ($\mathbf{M}_{f,b} + \mathbf{M}_{f,s} + \mathbf{d}_g \times \mathbf{F}_{f,b} = \mathbf{0}$)
//! at the two actual adhesive faces.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use fs_math::det;
use fs_sparse::{Coo, Csr};

use super::junction::{
    RotationCoupling, ShellComponent, TieBudget, TieReceipt, TieSide, TiedShellModel,
    assemble_polyline_dual_mortar, compute_component_normals,
};
use super::stiffened::timoshenko::{BeamKind, assemble_beam_chain_impl};
use super::stiffened::{BeamMass, BeamSection};
use super::{ShellModel, cross, dot, sub};
use crate::PlateError;

/// Cited constitutive and geometric card for a finite-thickness adhesive bond
/// layer joining a shell skin to a curved reinforcement.
///
/// All parameters are explicit physical quantities in coherent SI units; glue
/// properties are never inferred or fitted from a target acoustic or modal output.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdhesiveBondCard {
    /// Finite adhesive layer thickness $t_g$ `[m]` (`> 0`).
    pub thickness_m: f64,
    /// Physical adhesive bond-line width $w_g$ `[m]` (`> 0`).
    pub width_m: f64,
    /// Longitudinal shear modulus $G_g$ along the stiffener tangent `[Pa]` (`> 0`).
    pub shear_modulus_pa: f64,
    /// Transverse in-plane shear modulus $G_{g,2}$ perpendicular to the tangent `[Pa]` (`> 0`).
    pub transverse_shear_modulus_pa: f64,
    /// Through-thickness peel/normal modulus $E_g$ `[Pa]` (`> 0`).
    pub peel_modulus_pa: f64,
    /// Kelvin--Voigt longitudinal shear viscosity $\eta_{s1}$ `[Pa·s]` (`>= 0`).
    pub shear_viscosity_pa_s: f64,
    /// Kelvin--Voigt transverse shear viscosity $\eta_{s2}$ `[Pa·s]` (`>= 0`).
    pub transverse_shear_viscosity_pa_s: f64,
    /// Kelvin--Voigt through-thickness peel viscosity $\eta_n$ `[Pa·s]` (`>= 0`).
    pub peel_viscosity_pa_s: f64,
    /// Explicit provenance/source citation for the adhesive material card.
    pub source_citation: &'static str,
}

impl AdhesiveBondCard {
    /// Construct an isotropic finite-thickness adhesive card from shear modulus,
    /// peel modulus, layer thickness, width, and Kelvin--Voigt viscosities.
    #[must_use]
    pub const fn isotropic(
        thickness_m: f64,
        width_m: f64,
        shear_modulus_pa: f64,
        peel_modulus_pa: f64,
        shear_viscosity_pa_s: f64,
        peel_viscosity_pa_s: f64,
        source_citation: &'static str,
    ) -> Self {
        Self {
            thickness_m,
            width_m,
            shear_modulus_pa,
            transverse_shear_modulus_pa: shear_modulus_pa,
            peel_modulus_pa,
            shear_viscosity_pa_s,
            transverse_shear_viscosity_pa_s: shear_viscosity_pa_s,
            peel_viscosity_pa_s,
            source_citation,
        }
    }

    /// Validate that thickness, width, and moduli are finite and strictly positive,
    /// viscosities are finite and non-negative, and `source_citation` is non-empty.
    ///
    /// # Errors
    /// Returns [`PlateError::BadConstraint`] on any invalid parameter.
    pub fn validate(&self) -> Result<(), PlateError> {
        if !self.thickness_m.is_finite()
            || self.thickness_m <= 0.0
            || !self.width_m.is_finite()
            || self.width_m <= 0.0
            || !self.shear_modulus_pa.is_finite()
            || self.shear_modulus_pa <= 0.0
            || !self.transverse_shear_modulus_pa.is_finite()
            || self.transverse_shear_modulus_pa <= 0.0
            || !self.peel_modulus_pa.is_finite()
            || self.peel_modulus_pa <= 0.0
        {
            return Err(PlateError::BadConstraint {
                what: "AdhesiveBondCard requires finite positive thickness_m, width_m, shear_modulus_pa, transverse_shear_modulus_pa, and peel_modulus_pa",
            });
        }
        if !self.shear_viscosity_pa_s.is_finite()
            || self.shear_viscosity_pa_s < 0.0
            || !self.transverse_shear_viscosity_pa_s.is_finite()
            || self.transverse_shear_viscosity_pa_s < 0.0
            || !self.peel_viscosity_pa_s.is_finite()
            || self.peel_viscosity_pa_s < 0.0
        {
            return Err(PlateError::BadConstraint {
                what: "AdhesiveBondCard viscosities must be finite and non-negative",
            });
        }
        if self.source_citation.trim().is_empty() {
            return Err(PlateError::BadConstraint {
                what: "AdhesiveBondCard requires a non-empty source_citation",
            });
        }
        Ok(())
    }

    /// Area-specific through-thickness peel stiffness $k_n = E_g / t_g$ `[N/m^3]`.
    #[must_use]
    pub fn peel_stiffness_n_m3(&self) -> f64 {
        self.peel_modulus_pa / self.thickness_m
    }

    /// Area-specific longitudinal shear stiffness $k_{s1} = G_g / t_g$ `[N/m^3]`.
    #[must_use]
    pub fn shear_stiffness_n_m3(&self) -> f64 {
        self.shear_modulus_pa / self.thickness_m
    }

    /// Area-specific transverse shear stiffness $k_{s2} = G_{g,2} / t_g$ `[N/m^3]`.
    #[must_use]
    pub fn transverse_shear_stiffness_n_m3(&self) -> f64 {
        self.transverse_shear_modulus_pa / self.thickness_m
    }

    /// Classical Volkersen shear-lag transfer length
    /// $\ell_{\text{lag}} = \sqrt{E A \, t_g / (G_g \, w_g)}$ `[m]` for an axial
    /// reinforcement of stiffness `ea_n = E * A` bonded to a rigid substrate.
    #[must_use]
    pub fn volkersen_transfer_length_m(&self, ea_n: f64) -> f64 {
        det::sqrt((ea_n * self.thickness_m) / (self.shear_modulus_pa * self.width_m))
    }

    /// True if any Kelvin--Voigt adhesive viscosity channel is strictly positive.
    #[must_use]
    pub fn has_damping(&self) -> bool {
        self.peel_viscosity_pa_s > 0.0
            || self.shear_viscosity_pa_s > 0.0
            || self.transverse_shear_viscosity_pa_s > 0.0
    }
}

/// Optional essential boundary condition fixing selected DOFs `[u, v, w, rx, ry, rz]`
/// on one node of a bonded stiffener.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StiffenerNodeConstraint {
    /// Zero-based node index along `beam_nodes_m`.
    pub node: usize,
    /// `true` fixes that global DOF (`[u, v, w, theta_x, theta_y, theta_z]`) to zero.
    pub fixed: [bool; 6],
}

/// Curved eccentric Timoshenko (or Euler--Bernoulli) reinforcement bonded to a
/// shell surface through a finite-thickness [`AdhesiveBondCard`].
#[derive(Debug, Clone)]
pub struct BondedStiffenerOnShell<'a> {
    /// Beam centroid nodes `[m]`, ordered along the reinforcement curve.
    pub beam_nodes_m: &'a [[f64; 3]],
    /// Direction defining the beam cross-section `+z` axis.
    pub section_z: [f64; 3],
    /// Cross-section stiffness and mass properties.
    pub section: BeamSection,
    /// Beam kinematic theory (`BeamKind::Timoshenko` recommended for finite-bond shear).
    pub kind: BeamKind,
    /// Master shell component and ordered polyline of host shell nodes beneath the reinforcement.
    pub master: TieSide,
    /// Shell skin on which the adhesive sits (`+1` along component normal, `-1` opposite).
    pub side: i8,
    /// Distance $e_b \ge 0$ `[m]` from the stiffener's bonded adhesive face to its centroidal axis.
    ///
    /// The expected beam centroid lies at
    /// `shell_midsurface + side * (0.5 * h_shell + bond.thickness_m + centroid_height_above_adhesive_m) * n_shell`.
    pub centroid_height_above_adhesive_m: f64,
    /// Finite-thickness adhesive constitutive/geometry card.
    pub bond: AdhesiveBondCard,
    /// Rotational coupling across the finite bond (`Full` includes strip width
    /// roll/twist/pitch peel stiffness; `TranslationsOnly` couples face slip/peel only).
    pub rotations: RotationCoupling,
    /// Optional essential boundary constraints directly on stiffener nodes.
    pub constraints: &'a [StiffenerNodeConstraint],
}

/// Evaluated kinematics and equal-and-opposite face wrenches at one bond node.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BondNodeState {
    /// Stiffener index in the assembled model.
    pub stiffener: usize,
    /// Node index along that stiffener (`0..beam_nodes_m.len()`).
    pub node: usize,
    /// Tributary bond area $dA_i = w_g \, D_{ii}$ `[m^2]`.
    pub area_m2: f64,
    /// Local orthonormal bond frame `[normal n, tangent t1, transverse t2]`.
    pub frame: [[f64; 3]; 3],
    /// Relative adhesive mid-plane displacement in local `[n, t1, t2]` axes `[m]`.
    pub relative_displacement_local_m: [f64; 3],
    /// Engineering adhesive peel strain $\varepsilon_n = \delta_n / t_g$ (dimensionless).
    pub peel_strain: f64,
    /// Engineering adhesive shear strains $[\gamma_{s1}, \gamma_{s2}] = [\delta_{t1}/t_g, \delta_{t2}/t_g]$.
    pub shear_strain: [f64; 2],
    /// Relative section rotation across the adhesive in local `[n, t1, t2]` axes `[rad]`.
    pub relative_rotation_local_rad: [f64; 3],
    /// Force exerted BY the adhesive ON the stiffener's actual adhesive face `[N]` (global axes).
    pub force_on_stiffener_face_n: [f64; 3],
    /// Moment exerted BY the adhesive ON the stiffener's actual adhesive face `[N·m]` (global axes,
    /// including the finite-thickness shear-transfer couple $+\frac{1}{2}\mathbf{d}_g \times \mathbf{f}$).
    pub moment_on_stiffener_face_nm: [f64; 3],
    /// Force exerted BY the adhesive ON the shell's actual adhesive face `[N]` (equal and opposite).
    pub force_on_shell_face_n: [f64; 3],
    /// Moment exerted BY the adhesive ON the shell's actual adhesive face `[N·m]` (global axes,
    /// satisfying exact static wrench balance $\mathbf{M}_{f,b} + \mathbf{M}_{f,s} + \mathbf{d}_g \times \mathbf{F}_{f,b} = \mathbf{0}$).
    pub moment_on_shell_face_nm: [f64; 3],
    /// Adhesive face separation vector $\mathbf{d}_g = \mathbf{x}_{f,b} - \mathbf{x}_{f,s}$ `[m]`.
    pub bond_thickness_vec_m: [f64; 3],
    /// Elastic strain energy stored in this nodal bond patch `[J]` (`>= 0`).
    pub stored_energy_j: f64,
    /// Instantaneous Kelvin--Voigt viscous dissipation rate in this patch `[W]` (`>= 0`).
    pub dissipation_rate_w: f64,
}

/// Stored work-conjugate jump operator for one nodal bond patch.
#[derive(Debug, Clone)]
struct BondPatchRecord {
    stiffener: usize,
    node: usize,
    area_m2: f64,
    thickness_m: f64,
    bond_thickness_vec_m: [f64; 3],
    frame: [[f64; 3]; 3],
    /// Sparse rows in combined free coordinates `0..model.free` for global
    /// $\boldsymbol{\delta}_{\text{bond},i} = \mathbf{u}_b(\mathbf{x}_{\text{mid}}) - \mathbf{u}_s(\mathbf{x}_{\text{mid}})$.
    u_rows: [Vec<(usize, f64)>; 3],
    /// Global 3×3 translational stiffness $A_i K_u$ `[N/m]`.
    k_u: [[f64; 3]; 3],
    /// Optional global 3×3 translational damping $A_i C_u$ `[N·s/m]`.
    c_u: Option<[[f64; 3]; 3]>,
    /// Optional sparse rows for global $\Delta\boldsymbol{\theta}_{\text{bond},i} = \boldsymbol{\theta}_b - \boldsymbol{\theta}_s$.
    theta_rows: Option<[Vec<(usize, f64)>; 3]>,
    /// Optional global 3×3 rotational stiffness $K_\theta$ `[N·m/rad]`.
    k_theta: Option<[[f64; 3]; 3]>,
    /// Optional global 3×3 rotational damping $C_\theta$ `[N·m·s/rad]`.
    c_theta: Option<[[f64; 3]; 3]>,
}

/// Coupled shell + finite-bond curved-reinforcement mechanical pencil produced by
/// [`bond_stiffeners_to_shells`].
///
/// Combined free coordinates consist of:
/// - `0..shell_free`: retained free coordinates of the host [`TiedShellModel`]
/// - `shell_free..model.free`: independent free 6-DOF coordinates of all bonded reinforcements.
#[derive(Debug, Clone)]
pub struct BondedStiffenerModel {
    /// Combined symmetric stiffness $K = \operatorname{diag}(K_{\text{shell}}, K_{\text{beams}}) + K_{\text{bond}}$
    /// and consistent mass $M = \operatorname{diag}(M_{\text{shell}}, M_{\text{beams}})$.
    pub model: ShellModel,
    /// Pure finite-bond adhesive stiffness operator $K_{\text{bond}} \succeq 0$ (`model.free × model.free`).
    pub bond_stiffness: Csr,
    /// Optional Kelvin--Voigt adhesive damping operator $C_{\text{bond}} \succeq 0$ (`model.free × model.free`).
    pub bond_damping: Option<Csr>,
    /// Number of leading coordinates belonging to the host [`TiedShellModel`].
    pub shell_free: usize,
    /// Per-stiffener `[node][dof_0..6]` map to combined free coordinate index (`None` if fixed).
    stiffener_maps: Vec<Vec<[Option<usize>; 6]>>,
    /// Geometry and budget audit receipt for the bond mortar traces.
    pub receipt: TieReceipt,
    /// Stored nodal bond operators for exact post-processing of face wrenches,
    /// relative shear displacements, strain energy, and viscous dissipation.
    patches: Vec<BondPatchRecord>,
}

impl BondedStiffenerModel {
    /// Free-coordinate index map `[node][0..6]` for one bonded stiffener.
    ///
    /// # Errors
    /// Returns [`PlateError::BadConstraint`] for an out-of-range stiffener index.
    pub fn stiffener_dof_map(&self, stiffener: usize) -> Result<&[[Option<usize>; 6]], PlateError> {
        self.stiffener_maps
            .get(stiffener)
            .map(Vec::as_slice)
            .ok_or(PlateError::BadConstraint {
                what: "unknown bonded stiffener index",
            })
    }

    /// Expand one stiffener's full `6 * n_nodes` displacement/velocity vector from
    /// a combined free-coordinate vector.
    ///
    /// # Errors
    /// Returns [`PlateError::BadConstraint`] on invalid stiffener index or vector length.
    pub fn expand_stiffener(
        &self,
        stiffener: usize,
        combined: &[f64],
    ) -> Result<Vec<f64>, PlateError> {
        let map = self.stiffener_dof_map(stiffener)?;
        if combined.len() != self.model.free {
            return Err(PlateError::BadConstraint {
                what: "combined vector length must equal model.free",
            });
        }
        let mut out = vec![0.0; 6 * map.len()];
        for (node, dofs) in map.iter().enumerate() {
            for (d, opt) in dofs.iter().enumerate() {
                if let Some(idx) = opt {
                    out[6 * node + d] = combined[*idx];
                }
            }
        }
        Ok(out)
    }

    /// Expand the host shell components' full `6 * n_nodes` vectors via `tied`.
    ///
    /// # Errors
    /// Returns [`PlateError::BadConstraint`] on mismatched vector length or `tied`.
    pub fn expand_shell_components(
        &self,
        tied: &TiedShellModel,
        combined: &[f64],
    ) -> Result<Vec<Vec<f64>>, PlateError> {
        if combined.len() != self.model.free || tied.model.free != self.shell_free {
            return Err(PlateError::BadConstraint {
                what: "combined vector or TiedShellModel mismatch",
            });
        }
        tied.expand_components(&combined[..self.shell_free])
    }

    /// Project external generalized nodal loads from host shell components and
    /// bonded stiffeners onto the combined free coordinates.
    ///
    /// # Errors
    /// Returns [`PlateError::BadConstraint`] on mismatched slice lengths.
    pub fn project_loads(
        &self,
        tied: &TiedShellModel,
        shell_component_loads: &[&[f64]],
        stiffener_loads: &[&[f64]],
    ) -> Result<Vec<f64>, PlateError> {
        if tied.model.free != self.shell_free {
            return Err(PlateError::BadConstraint {
                what: "TiedShellModel does not match BondedStiffenerModel",
            });
        }
        if stiffener_loads.len() != self.stiffener_maps.len() {
            return Err(PlateError::BadConstraint {
                what: "stiffener_loads length must equal stiffener count",
            });
        }
        let mut out = vec![0.0; self.model.free];
        let shell_rhs = tied.project_loads(shell_component_loads)?;
        out[..self.shell_free].copy_from_slice(&shell_rhs);

        for (si, (&load, map)) in stiffener_loads
            .iter()
            .zip(&self.stiffener_maps)
            .enumerate()
        {
            let expected = 6 * map.len();
            if load.len() != expected {
                return Err(PlateError::BadConstraint {
                    what: if si == 0 {
                        "stiffener load length must equal 6 * n_nodes"
                    } else {
                        "each stiffener load length must equal 6 * n_nodes"
                    },
                });
            }
            for (node, dofs) in map.iter().enumerate() {
                for (d, opt) in dofs.iter().enumerate() {
                    if let Some(idx) = opt {
                        out[*idx] += load[6 * node + d];
                    }
                }
            }
        }
        Ok(out)
    }

    /// Total elastic strain energy $\frac{1}{2} \mathbf{q}^T K_{\text{bond}} \mathbf{q}$ `[J]`
    /// stored across all finite adhesive bonds (`>= 0`).
    ///
    /// # Errors
    /// Returns [`PlateError::BadConstraint`] on wrong vector length.
    pub fn bond_strain_energy(&self, combined: &[f64]) -> Result<f64, PlateError> {
        if combined.len() != self.model.free {
            return Err(PlateError::BadConstraint {
                what: "combined vector length must equal model.free",
            });
        }
        let states = self.bond_kinematics_and_wrenches(combined, None)?;
        Ok(states.iter().map(|s| s.stored_energy_j).sum())
    }

    /// Total instantaneous Kelvin--Voigt viscous dissipation rate
    /// $\dot{\mathbf{q}}^T C_{\text{bond}} \dot{\mathbf{q}}$ `[W]` (`>= 0`).
    ///
    /// # Errors
    /// Returns [`PlateError::BadConstraint`] on wrong vector length.
    pub fn bond_dissipation_rate(&self, combined_velocity: &[f64]) -> Result<f64, PlateError> {
        if combined_velocity.len() != self.model.free {
            return Err(PlateError::BadConstraint {
                what: "combined velocity length must equal model.free",
            });
        }
        let zeros = vec![0.0; self.model.free];
        let states = self.bond_kinematics_and_wrenches(&zeros, Some(combined_velocity))?;
        Ok(states.iter().map(|s| s.dissipation_rate_w).sum())
    }

    /// Evaluate relative shear/peel displacements, engineering adhesive strains,
    /// and exact equal-and-opposite wrenches at the actual adhesive faces for
    /// every bond node.
    ///
    /// # Errors
    /// Returns [`PlateError::BadConstraint`] on mismatched vector lengths.
    pub fn bond_kinematics_and_wrenches(
        &self,
        combined_displacement: &[f64],
        combined_velocity: Option<&[f64]>,
    ) -> Result<Vec<BondNodeState>, PlateError> {
        if combined_displacement.len() != self.model.free {
            return Err(PlateError::BadConstraint {
                what: "combined displacement length must equal model.free",
            });
        }
        if let Some(vel) = combined_velocity
            && vel.len() != self.model.free
        {
            return Err(PlateError::BadConstraint {
                what: "combined velocity length must equal model.free",
            });
        }

        let mut out = Vec::with_capacity(self.patches.len());
        for patch in &self.patches {
            let du = eval_row3(&patch.u_rows, combined_displacement);
            let dv = combined_velocity.map(|vel| eval_row3(&patch.u_rows, vel));

            let f_elastic = mat3_vec3(patch.k_u, du);
            let f_visc = match (patch.c_u, dv) {
                (Some(cu), Some(v)) => mat3_vec3(cu, v),
                _ => [0.0; 3],
            };
            // Internal bond force resisting positive jump `du = u_b(mid) - u_s(mid)`:
            // acts as `-f_bond` on stiffener face and `+f_bond` on shell face.
            let f_bond = add3(f_elastic, f_visc);
            let force_on_stiffener_face_n = scale3(f_bond, -1.0);
            let force_on_shell_face_n = f_bond;

            let mut stored_energy_j = 0.5 * dot(du, f_elastic);
            let mut dissipation_rate_w = match dv {
                Some(v) => dot(v, f_visc),
                None => 0.0,
            };

            let (dtheta, m_elastic, m_visc) = match (&patch.theta_rows, patch.k_theta) {
                (Some(trows), Some(kt)) => {
                    let dt = eval_row3(trows, combined_displacement);
                    let me = mat3_vec3(kt, dt);
                    stored_energy_j += 0.5 * dot(dt, me);
                    let mv = match (patch.c_theta, combined_velocity) {
                        (Some(ct), Some(vel)) => {
                            let dtv = eval_row3(trows, vel);
                            let mv_loc = mat3_vec3(ct, dtv);
                            dissipation_rate_w += dot(dtv, mv_loc);
                            mv_loc
                        }
                        _ => [0.0; 3],
                    };
                    (dt, me, mv)
                }
                _ => ([0.0; 3], [0.0; 3], [0.0; 3]),
            };

            let m_rot = add3(m_elastic, m_visc);
            // Finite bond-thickness shear-transfer couple: shifting the mid-plane
            // force `+-f_bond` by `+-0.5 * d_g` onto the two physical adhesive faces
            // yields `M_fb = -m_rot + 0.5 * d_g x f_bond` and `M_fs = +m_rot + 0.5 * d_g x f_bond`,
            // satisfying exact static wrench equilibrium:
            //   M_fb + M_fs + d_g x F_fb = d_g x f_bond + d_g x (-f_bond) == 0!
            let half_dg_cross_f = cross(scale3(patch.bond_thickness_vec_m, 0.5), f_bond);
            let moment_on_stiffener_face_nm = add3(scale3(m_rot, -1.0), half_dg_cross_f);
            let moment_on_shell_face_nm = add3(m_rot, half_dg_cross_f);

            let [n_unit, t1, t2] = patch.frame;
            let rel_u_local = [dot(du, n_unit), dot(du, t1), dot(du, t2)];
            let rel_th_local = [dot(dtheta, n_unit), dot(dtheta, t1), dot(dtheta, t2)];
            let inv_t = 1.0 / patch.thickness_m;

            out.push(BondNodeState {
                stiffener: patch.stiffener,
                node: patch.node,
                area_m2: patch.area_m2,
                frame: patch.frame,
                relative_displacement_local_m: rel_u_local,
                peel_strain: rel_u_local[0] * inv_t,
                shear_strain: [rel_u_local[1] * inv_t, rel_u_local[2] * inv_t],
                relative_rotation_local_rad: rel_th_local,
                force_on_stiffener_face_n,
                moment_on_stiffener_face_nm,
                force_on_shell_face_n,
                moment_on_shell_face_nm,
                bond_thickness_vec_m: patch.bond_thickness_vec_m,
                stored_energy_j: stored_energy_j.max(0.0),
                dissipation_rate_w: dissipation_rate_w.max(0.0),
            });
        }
        Ok(out)
    }
}

/// Assemble a coupled shell + curved eccentric Timoshenko reinforcement pencil
/// joined through finite-thickness compliant adhesive layers.
///
/// Reuses `shell/junction.rs`'s surface normal trace and Puso-consistent 1-D
/// dual mortar ([`assemble_polyline_dual_mortar`]) plus `shell/stiffened/timoshenko`'s
/// consistent Timoshenko beam chain, retaining independent stiffener DOFs so
/// finite-bond shear lag, peel compliance, face wrenches, and Kelvin--Voigt
/// adhesive dissipation are resolved directly.
///
/// # Errors
/// Returns [`PlateError::BadConstraint`] on invalid cards, tolerances, geometry,
/// or mismatched `components`/`tied`; [`PlateError::Budget`] on segment or DOF
/// budget breaches; beam section errors; or [`PlateError::Cancelled`].
#[allow(clippy::too_many_lines)]
pub fn bond_stiffeners_to_shells(
    tied: &TiedShellModel,
    components: &[ShellComponent<'_>],
    stiffeners: &[BondedStiffenerOnShell<'_>],
    budget: TieBudget,
    mut cancelled: impl FnMut() -> bool,
) -> Result<BondedStiffenerModel, PlateError> {
    if cancelled() {
        return Err(PlateError::Cancelled);
    }
    if !budget.gap_tolerance_m.is_finite()
        || budget.gap_tolerance_m < 0.0
        || !budget.angle_tolerance_rad.is_finite()
        || budget.angle_tolerance_rad < 0.0
    {
        return Err(PlateError::BadConstraint {
            what: "tie budget tolerances must be finite and non-negative",
        });
    }
    if components.len() != tied.map.len()
        || components
            .iter()
            .enumerate()
            .any(|(i, c)| c.id != i || tied.map[i].len() != c.mesh.nodes.len())
    {
        return Err(PlateError::BadConstraint {
            what: "components must be the slice the tied model was built from",
        });
    }

    // 1. Validate stiffeners and allocate independent combined free DOF indices
    //    for every unconstrained stiffener DOF.
    let shell_free = tied.model.free;
    let mut total_free = shell_free;
    let mut stiffener_maps: Vec<Vec<[Option<usize>; 6]>> = Vec::with_capacity(stiffeners.len());
    let mut interface_dofs_budget = 0usize;

    for st in stiffeners {
        if cancelled() {
            return Err(PlateError::Cancelled);
        }
        st.bond.validate()?;
        if st.rotations == RotationCoupling::SeamTangent {
            return Err(PlateError::BadConstraint {
                what: "finite-bond stiffener coupling requires RotationCoupling::Full or TranslationsOnly",
            });
        }
        let n_b = st.beam_nodes_m.len();
        if n_b < 2 || st.beam_nodes_m.iter().flatten().any(|x| !x.is_finite()) {
            return Err(PlateError::BadConstraint {
                what: "a bonded stiffener requires at least two finite nodes",
            });
        }
        if st.side != -1 && st.side != 1 {
            return Err(PlateError::BadConstraint {
                what: "BondedStiffenerOnShell side must be -1 or +1",
            });
        }
        if !st.centroid_height_above_adhesive_m.is_finite()
            || st.centroid_height_above_adhesive_m < 0.0
        {
            return Err(PlateError::BadConstraint {
                what: "centroid_height_above_adhesive_m must be finite and non-negative",
            });
        }
        let comp = components.get(st.master.component).ok_or(PlateError::BadConstraint {
            what: "BondedStiffenerOnShell master component out of range",
        })?;
        let mut seen = BTreeSet::new();
        if st.master.nodes.len() < 2
            || st
                .master
                .nodes
                .iter()
                .any(|&n| n >= comp.mesh.nodes.len() || !seen.insert(n))
        {
            return Err(PlateError::BadConstraint {
                what: "BondedStiffenerOnShell master polyline needs two or more distinct in-range nodes",
            });
        }

        let mut fixed_flags = vec![[false; 6]; n_b];
        for c in st.constraints {
            if c.node >= n_b {
                return Err(PlateError::BadConstraint {
                    what: "StiffenerNodeConstraint node index out of range",
                });
            }
            for d in 0..6 {
                fixed_flags[c.node][d] |= c.fixed[d];
            }
        }

        let dof_cap = match st.rotations {
            RotationCoupling::Full => 6,
            RotationCoupling::TranslationsOnly | RotationCoupling::SeamTangent => 3,
        };
        interface_dofs_budget += dof_cap * n_b;
        if interface_dofs_budget > budget.max_slave_dofs {
            return Err(PlateError::Budget {
                what: "tie_slave_dofs",
                requested: interface_dofs_budget,
                limit: budget.max_slave_dofs,
            });
        }

        let mut smap = vec![[None; 6]; n_b];
        for node in 0..n_b {
            for d in 0..6 {
                if !fixed_flags[node][d] {
                    smap[node][d] = Some(total_free);
                    total_free += 1;
                }
            }
        }
        stiffener_maps.push(smap);
    }

    // 2. Copy host shell K and M into the leading `0..shell_free` block.
    let mut k_coo = Coo::new(total_free, total_free);
    let mut m_coo = Coo::new(total_free, total_free);
    for (dst, src) in [(&mut k_coo, &tied.model.k), (&mut m_coo, &tied.model.m)] {
        for row in 0..src.nrows() {
            let (cols, vals) = src.row(row);
            for (&col, &val) in cols.iter().zip(vals) {
                dst.push(row, col, val);
            }
        }
    }

    // Map eliminated shell slave DOFs from `tied` to their retained reduced terms.
    let eliminated: BTreeMap<(usize, usize, usize), &[(usize, f64)]> = tied
        .slave_couplings()
        .iter()
        .map(|s| {
            (
                (s.slave_component, s.slave_node, s.slave_dof),
                s.master_terms.as_slice(),
            )
        })
        .collect();

    let mut normals: BTreeMap<usize, Vec<[f64; 3]>> = BTreeMap::new();
    let mut k_bond_coo = Coo::new(total_free, total_free);
    let mut c_bond_coo = Coo::new(total_free, total_free);
    let mut has_bond_damping = false;
    let mut patches: Vec<BondPatchRecord> = Vec::new();
    let mut segments_used = 0usize;
    let mut max_gap_m = 0.0_f64;
    let mut max_angle_rad = 0.0_f64;

    // 3. Assemble each Timoshenko reinforcement chain and its finite-thickness
    //    adhesive interface patches using exact paired transpose `B^T K_loc B`.
    for (si, st) in stiffeners.iter().enumerate() {
        if cancelled() {
            return Err(PlateError::Cancelled);
        }
        let n_b = st.beam_nodes_m.len();
        let smap = &stiffener_maps[si];

        // Assemble consistent Timoshenko beam stiffness & mass into its independent DOF block.
        let (k_b, m_b) = assemble_beam_chain_impl(
            st.beam_nodes_m,
            st.section_z,
            st.section,
            st.kind,
            BeamMass::Consistent,
            None,
            None,
        )?;
        for (dst, src) in [(&mut k_coo, &k_b), (&mut m_coo, &m_b)] {
            for local_r in 0..src.nrows() {
                let Some(global_r) = smap[local_r / 6][local_r % 6] else {
                    continue;
                };
                let (cols, vals) = src.row(local_r);
                for (&local_c, &val) in cols.iter().zip(vals) {
                    if let Some(global_c) = smap[local_c / 6][local_c % 6] {
                        dst.push(global_r, global_c, val);
                    }
                }
            }
        }

        // Compute host component normals and dual-mortar trace onto the stiffener curve.
        let c_m = st.master.component;
        let comp = &components[c_m];
        if !normals.contains_key(&c_m) {
            normals.insert(c_m, compute_component_normals(comp.mesh)?);
        }
        let n_m = &normals[&c_m];
        let sign = f64::from(st.side);
        let t_g = st.bond.thickness_m;
        let e_b = st.centroid_height_above_adhesive_m;

        let master_midsurface: Vec<[f64; 3]> = st
            .master
            .nodes
            .iter()
            .map(|&n| comp.mesh.nodes[n])
            .collect();
        // Full offset from host shell midsurface to expected beam centroid across
        // half-shell + finite adhesive thickness + beam centroid height.
        let master_to_centroid_offsets: Vec<[f64; 3]> = st
            .master
            .nodes
            .iter()
            .map(|&n| scale3(n_m[n], sign * (0.5 * comp.nodal_thickness_m[n] + t_g + e_b)))
            .collect();
        // Offset from host shell midsurface to adhesive mid-plane: `d_s + 0.5 * d_g`.
        let master_to_bond_mid_offsets: Vec<[f64; 3]> = st
            .master
            .nodes
            .iter()
            .map(|&n| scale3(n_m[n], sign * (0.5 * comp.nodal_thickness_m[n] + 0.5 * t_g)))
            .collect();

        let ops = assemble_polyline_dual_mortar(
            &master_midsurface,
            &master_to_centroid_offsets,
            st.beam_nodes_m,
            &budget,
            &mut segments_used,
            &mut cancelled,
        )?;
        max_gap_m = max_gap_m.max(ops.max_gap_m);
        max_angle_rad = max_angle_rad.max(ops.max_angle_rad);

        let k_n = st.bond.peel_stiffness_n_m3();
        let k_s1 = st.bond.shear_stiffness_n_m3();
        let k_s2 = st.bond.transverse_shear_stiffness_n_m3();
        let c_n = st.bond.peel_viscosity_pa_s / t_g;
        let c_s1 = st.bond.shear_viscosity_pa_s / t_g;
        let c_s2 = st.bond.transverse_shear_viscosity_pa_s / t_g;
        let damped = st.bond.has_damping();

        for bi in 0..n_b {
            if cancelled() {
                return Err(PlateError::Cancelled);
            }
            let area_i = st.bond.width_m * ops.d_diag[bi];
            if !area_i.is_finite() || area_i <= 0.0 {
                continue;
            }

            // Local right-handed orthonormal bond frame `[n_unit, t1, t2]` at node `bi`.
            let chord = if bi == 0 {
                sub(st.beam_nodes_m[1], st.beam_nodes_m[0])
            } else if bi == n_b - 1 {
                sub(st.beam_nodes_m[n_b - 1], st.beam_nodes_m[n_b - 2])
            } else {
                sub(st.beam_nodes_m[bi + 1], st.beam_nodes_m[bi - 1])
            };
            let c_len = norm3(chord);
            if !c_len.is_finite() || c_len <= 1e-12 {
                return Err(PlateError::BadConstraint {
                    what: "degenerate tangent along bonded stiffener polyline",
                });
            }
            let t1 = scale3(chord, 1.0 / c_len);

            let mut n_interp = [0.0; 3];
            let mut x_mid = [0.0; 3];
            for (mj_slot, &mn) in st.master.nodes.iter().enumerate() {
                let w = ops.c[bi][mj_slot];
                let nm = n_m[mn];
                n_interp = add3(n_interp, scale3(nm, w));
                let p_mid_j = add3(comp.mesh.nodes[mn], master_to_bond_mid_offsets[mj_slot]);
                x_mid = add3(x_mid, scale3(p_mid_j, w));
            }
            let n_proj = sub(n_interp, scale3(t1, dot(n_interp, t1)));
            let n_len = norm3(n_proj);
            let n_unit = if n_len > 1e-12 {
                scale3(n_proj, 1.0 / n_len)
            } else {
                n_m[st.master.nodes[0]]
            };
            let t2 = cross(n_unit, t1);
            let bond_thickness_vec_m = scale3(n_unit, sign * t_g);

            // Exact beam-to-bond-midplane arm `r_b = x_mid - x_b`: ensures
            // `x_b + r_b == sum_j C_ij (x_{m,j} + d_{s,j} + 0.5 * d_{g,j})` identically,
            // guaranteeing exact zero bond strain & zero work under any 3-D rigid rotation!
            let r_b = sub(x_mid, st.beam_nodes_m[bi]);
            let skew_rb = skew_theta_cross_d(r_b);

            // Build sparse translational jump rows in combined free coordinates `0..total_free`:
            // delta_u = (u_b + theta_b x r_b) - sum_j C_ij (u_{m,j} + theta_{m,j} x (d_{s,j} + 0.5*d_{g,j})).
            let u_rows: [Vec<(usize, f64)>; 3] = core::array::from_fn(|a| {
                let mut acc: BTreeMap<usize, f64> = BTreeMap::new();
                if let Some(g_u) = smap[bi][a] {
                    *acc.entry(g_u).or_insert(0.0) += 1.0;
                }
                for b in 0..3 {
                    let s_ab = skew_rb[a][b];
                    if s_ab != 0.0
                        && let Some(g_th) = smap[bi][3 + b]
                    {
                        *acc.entry(g_th).or_insert(0.0) += s_ab;
                    }
                }
                for (mj_slot, &mn) in st.master.nodes.iter().enumerate() {
                    let c_ij = ops.c[bi][mj_slot];
                    if c_ij.abs() <= 1e-16 {
                        continue;
                    }
                    push_shell_dof_term(tied, &eliminated, c_m, mn, a, -c_ij, &mut acc);
                    let skew_m = skew_theta_cross_d(master_to_bond_mid_offsets[mj_slot]);
                    for b in 0..3 {
                        let s_ab = skew_m[a][b];
                        if s_ab != 0.0 {
                            push_shell_dof_term(
                                tied,
                                &eliminated,
                                c_m,
                                mn,
                                3 + b,
                                -c_ij * s_ab,
                                &mut acc,
                            );
                        }
                    }
                }
                acc.into_iter().filter(|&(_, w)| w != 0.0).collect()
            });

            let k_u = frame_tensor_3x3(n_unit, t1, t2, k_n, k_s1, k_s2, area_i);
            accumulate_quadratic_3x3(&u_rows, k_u, &mut k_coo);
            accumulate_quadratic_3x3(&u_rows, k_u, &mut k_bond_coo);

            let c_u = if damped {
                let cu = frame_tensor_3x3(n_unit, t1, t2, c_n, c_s1, c_s2, area_i);
                accumulate_quadratic_3x3(&u_rows, cu, &mut c_bond_coo);
                has_bond_damping = true;
                Some(cu)
            } else {
                None
            };

            let (theta_rows, k_theta, c_theta) = if st.rotations == RotationCoupling::Full {
                let rot_scale = area_i * (st.bond.width_m * st.bond.width_m / 12.0);
                let trows: [Vec<(usize, f64)>; 3] = core::array::from_fn(|a| {
                    let mut acc: BTreeMap<usize, f64> = BTreeMap::new();
                    if let Some(g_th) = smap[bi][3 + a] {
                        *acc.entry(g_th).or_insert(0.0) += 1.0;
                    }
                    for (mj_slot, &mn) in st.master.nodes.iter().enumerate() {
                        let c_ij = ops.c[bi][mj_slot];
                        if c_ij.abs() <= 1e-16 {
                            continue;
                        }
                        push_shell_dof_term(tied, &eliminated, c_m, mn, 3 + a, -c_ij, &mut acc);
                    }
                    acc.into_iter().filter(|&(_, w)| w != 0.0).collect()
                });
                // Roll about `t1` and pitch about `t2` resist via peel modulus `k_n`;
                // twist/drilling about `n` resists via shear modulus `k_s1`.
                let kt = frame_tensor_3x3(n_unit, t1, t2, k_s1, k_n, k_n, rot_scale);
                accumulate_quadratic_3x3(&trows, kt, &mut k_coo);
                accumulate_quadratic_3x3(&trows, kt, &mut k_bond_coo);

                let ct = if damped {
                    let ct_mat = frame_tensor_3x3(n_unit, t1, t2, c_s1, c_n, c_n, rot_scale);
                    accumulate_quadratic_3x3(&trows, ct_mat, &mut c_bond_coo);
                    has_bond_damping = true;
                    Some(ct_mat)
                } else {
                    None
                };
                (Some(trows), Some(kt), ct)
            } else {
                (None, None, None)
            };

            patches.push(BondPatchRecord {
                stiffener: si,
                node: bi,
                area_m2: area_i,
                thickness_m: t_g,
                bond_thickness_vec_m,
                frame: [n_unit, t1, t2],
                u_rows,
                k_u,
                c_u,
                theta_rows,
                k_theta,
                c_theta,
            });
        }
    }

    let k = k_coo.assemble();
    let m = m_coo.assemble();
    let bond_stiffness = k_bond_coo.assemble();
    let bond_damping = if has_bond_damping {
        Some(c_bond_coo.assemble())
    } else {
        None
    };

    for row in 0..total_free {
        if k.row(row)
            .1
            .iter()
            .chain(m.row(row).1)
            .any(|v| !v.is_finite())
        {
            return Err(PlateError::BadConstraint {
                what: "bonded stiffener assembly numeric overflow",
            });
        }
    }

    let mut combined_dof_map = tied.model.dof_map.clone();
    for smap in &stiffener_maps {
        for dofs in smap {
            combined_dof_map.extend_from_slice(dofs);
        }
    }

    Ok(BondedStiffenerModel {
        model: ShellModel {
            k,
            m,
            dof_map: combined_dof_map,
            free: total_free,
        },
        bond_stiffness,
        bond_damping,
        shell_free,
        stiffener_maps,
        receipt: TieReceipt {
            max_gap_m,
            max_angle_rad,
            segments: segments_used,
            slave_dofs: interface_dofs_budget,
        },
        patches,
    })
}

fn push_shell_dof_term(
    tied: &TiedShellModel,
    eliminated: &BTreeMap<(usize, usize, usize), &[(usize, f64)]>,
    comp: usize,
    node: usize,
    dof: usize,
    weight: f64,
    acc: &mut BTreeMap<usize, f64>,
) {
    if let Some(r) = tied.map[comp][node][dof] {
        *acc.entry(r).or_insert(0.0) += weight;
    } else if let Some(terms) = eliminated.get(&(comp, node, dof)) {
        for &(r, wr) in *terms {
            *acc.entry(r).or_insert(0.0) += weight * wr;
        }
    }
}

fn accumulate_quadratic_3x3(rows: &[Vec<(usize, f64)>; 3], mat: [[f64; 3]; 3], target: &mut Coo) {
    for a in 0..3 {
        for b in 0..3 {
            let m_ab = mat[a][b];
            if m_ab == 0.0 {
                continue;
            }
            for &(i, wi) in &rows[a] {
                for &(j, wj) in &rows[b] {
                    let val = m_ab * wi * wj;
                    if val != 0.0 {
                        target.push(i, j, val);
                    }
                }
            }
        }
    }
}

#[inline]
fn eval_row3(rows: &[Vec<(usize, f64)>; 3], vec: &[f64]) -> [f64; 3] {
    core::array::from_fn(|a| rows[a].iter().map(|&(idx, w)| w * vec[idx]).sum())
}

#[inline]
fn mat3_vec3(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn frame_tensor_3x3(
    n: [f64; 3],
    t1: [f64; 3],
    t2: [f64; 3],
    val_n: f64,
    val_s1: f64,
    val_s2: f64,
    scale: f64,
) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            out[a][b] =
                scale * (val_n * n[a] * n[b] + val_s1 * t1[a] * t1[b] + val_s2 * t2[a] * t2[b]);
        }
    }
    out
}

#[inline]
const fn skew_theta_cross_d(d: [f64; 3]) -> [[f64; 3]; 3] {
    [[0.0, d[2], -d[1]], [-d[2], 0.0, d[0]], [d[1], -d[0], 0.0]]
}

#[inline]
fn norm3(v: [f64; 3]) -> f64 {
    det::sqrt(dot(v, v))
}

#[inline]
fn scale3(v: [f64; 3], s: f64) -> [f64; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
