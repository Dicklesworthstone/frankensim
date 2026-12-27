//! `[F]` 2D axisymmetric and 3D hexahedral conservative ALE deformable
//! multiphase porous-media authority solver (`feature = "porous-3d"`),
//! [`fs_ports::component::StageResidual`] adapter ([`PorousBody3d`]),
//! matrix-free Krylov 3D pan-substrate coupling (`.5.5`), and 1D-vs-3D
//! model-form refusal-band extractor (`KM1.2`).
//!
//! # Conservation & Thermodynamic Reuse
//! - Reuses `KM1.1`'s [`crate::kinetics`] (`ROS2` stiff subcycler) point-by-point
//!   per control volume and [`PorousSolver1d`] cell thermodynamics (Choi-Okos
//!   Ice Ih, GAB sorption, `janaf-298.15K-formation` single-accounting enthalpy)
//!   with zero formula duplication.
//! - Uses matrix-free [`fs_solver::FgmresState::run_cancellable`] with a
//!   structured 7-point [`fs_solver::LinearOp`] and Jacobi diagonal
//!   [`fs_solver::FlexiblePreconditioner`] — zero dense `O(k^3)` tearing.
//! - Enforces `#![forbid(unsafe_code)]`, `fs_math::det` transcendentals only,
//!   and bounded RULE 1.1 cell counts (`<= 4,096`).

use crate::PorousError;
use crate::kinetics::{
    KINETICS_FIELD_COUNT, KineticsState, MOLAR_MASS_AIR_KG_MOL, MOLAR_MASS_CO2_KG_MOL,
    MOLAR_MASS_ETOH_KG_MOL, MOLAR_MASS_H2O_KG_MOL, UNIVERSAL_GAS_CONSTANT_J_MOL_K,
    integrate_kinetics_subcycled,
};
use crate::solver1d::{
    BoundaryCondition1d, CO2_GAS_FORMATION_ENTHALPY_298K_J_KG,
    ETOH_VAPOR_FORMATION_ENTHALPY_298K_J_KG, EnthalpyGaugeContract, FaceFluxMode,
    GAS_SATURATION_FLOOR, Geometry1d, OIL_FORMATION_ENTHALPY_298K_J_KG, POROSITY_MIN,
    PorousCellState, PorousMaterialSpec, PorousSolver1d, StepConfig1d,
    saturation_vapor_pressure_ethanol_pa, saturation_vapor_pressure_water_pa, with_runoff_film,
};
use core::f64::consts::PI;
use core::num::NonZeroUsize;
use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_math::det::{exp, ln, pow, sqrt};
use fs_ports::StableId;
use fs_ports::component::{
    Class, Component, PortLayout, PortRole, PortSpec, Proposal, Receipt, STREAM_CARRIED,
    STREAM_ENTHALPY_RATE, STREAM_MASS_RATE, STREAM_PRESSURE, STREAM_SPECIFIC_ENTHALPY,
    StageResidual, kitchen_gas_v1,
};
use fs_solver::{
    FgmresState, FlexiblePreconditioner, LinearOp, OperatorApplyError, SolverRunProgress,
};
use fs_thermochem::caloric::proximate::JANAF_REFERENCE_TEMPERATURE_K;

/// Maximum admitted total control-volume count in `[F]` 2D/3D authority solves
/// (enforces RULE 1.1 memory/wall-time bounds).
pub const MAX_CELLS_3D: usize = 4_096;

/// Fixed width of the `probes` `SignalOut` port on [`PorousBody3d`].
pub const PROBE_COUNT_3D: usize = 12;

/// Number of non-core gas species tracked in `aux_gas_kg`:
/// `[O2, N2, CH4, C3H8, CO, grease_vapor]`.
const AUX_GAS_COUNT_3D: usize = 6;
/// Codec tag for [`PorousBody3dState`] durable snapshots.
const STATE_CODEC_TAG_3D: u64 = 0x4653_504F_5233_0001;
/// Number of `u64` words encoded per 3D cell (`13` cell scalars + `16` kinetics + `6` tensor).
const WORDS_PER_CELL_3D: usize = 13 + KINETICS_FIELD_COUNT + 6;
/// Cancellation checkpoint stride over 3D control volumes.
const CANCEL_TILE_STRIDE: usize = 16;

/// Condensed/gas transport reference constants matching `solver1d.rs`.
const CP_VAPOR_J_KG_K: f64 = 1_864.0;
const CP_DRY_AIR_J_KG_K: f64 = 1_006.0;
const CP_CO2_J_KG_K: f64 = 846.0;
const CP_ETOH_VAP_J_KG_K: f64 = 1_420.0;
const CP_OIL_J_KG_K: f64 = 2_050.0;
const RHO_WATER_KG_M3: f64 = 998.0;
const RHO_ICE_KG_M3: f64 = 916.7;
const RHO_OIL_KG_M3: f64 = 915.0;
const RHO_ETOH_LIQ_KG_M3: f64 = 789.0;
const MU_WATER_REF_PA_S: f64 = 6.5e-4;
const MU_GAS_REF_PA_S: f64 = 2.0e-5;
const MU_OIL_REF_PA_S: f64 = 8.0e-3;
const D_VAPOR_AIR_REF_M2_S: f64 = 3.2e-5;
const D_ETOH_AIR_REF_M2_S: f64 = 1.6e-5;
const D_CO2_AIR_REF_M2_S: f64 = 2.1e-5;

/// Structured 2D axisymmetric or 3D hexahedral domain for `[F]` porous authority solves.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Geometry3d {
    /// 2D axisymmetric cylinder `(r, z)` with `nr` radial rings and `nz` axial layers.
    Axisymmetric2d {
        /// Initial outer radius `R` [m].
        radius_m: f64,
        /// Initial axial height `H` [m].
        height_m: f64,
        /// Radial cell count (`>= 1`).
        nr: usize,
        /// Axial cell count (`>= 1`).
        nz: usize,
    },
    /// 3D structured hexahedral brick `(x, y, z)` (`nx * ny * nz` cells).
    HexBox3d {
        /// Initial length along `x` [m].
        lx_m: f64,
        /// Initial width along `y` [m].
        ly_m: f64,
        /// Initial thickness/height along `z` [m] (pan-normal axis).
        lz_m: f64,
        /// Cell count along `x` (`>= 1`).
        nx: usize,
        /// Cell count along `y` (`>= 1`).
        ny: usize,
        /// Cell count along `z` (`>= 1`).
        nz: usize,
    },
}

impl Geometry3d {
    /// Validate positive dimensions and bounded total cell count in `[2, MAX_CELLS_3D]`.
    pub fn validate(&self) -> Result<(), PorousError> {
        match *self {
            Self::Axisymmetric2d {
                radius_m,
                height_m,
                nr,
                nz,
            } => {
                check_pos("geometry3d.radius_m", radius_m)?;
                check_pos("geometry3d.height_m", height_m)?;
                if nr == 0 || nz == 0 {
                    return Err(PorousError::InvalidConfig {
                        parameter: "geometry3d.grid",
                        reason: "axisymmetric nr and nz must be >= 1",
                    });
                }
            }
            Self::HexBox3d {
                lx_m,
                ly_m,
                lz_m,
                nx,
                ny,
                nz,
            } => {
                check_pos("geometry3d.lx_m", lx_m)?;
                check_pos("geometry3d.ly_m", ly_m)?;
                check_pos("geometry3d.lz_m", lz_m)?;
                if nx == 0 || ny == 0 || nz == 0 {
                    return Err(PorousError::InvalidConfig {
                        parameter: "geometry3d.grid",
                        reason: "hexahedral nx, ny, and nz must be >= 1",
                    });
                }
            }
        }
        let Some(total) = self.checked_total_cells() else {
            return Err(PorousError::InvalidConfig {
                parameter: "geometry3d.total_cells",
                reason: "grid cell count overflows usize",
            });
        };
        if !(2..=MAX_CELLS_3D).contains(&total) {
            return Err(PorousError::InvalidConfig {
                parameter: "geometry3d.total_cells",
                reason: "total 2D/3D cell count must lie in [2, 4096] per RULE 1.1",
            });
        }
        Ok(())
    }

    /// Checked total cell count `(nx * ny * nz)`.
    #[must_use]
    pub const fn checked_total_cells(&self) -> Option<usize> {
        let (nx, ny, nz) = self.dims();
        match nx.checked_mul(ny) {
            Some(xy) => xy.checked_mul(nz),
            None => None,
        }
    }

    /// Logical grid dimensions `(nx, ny, nz)` (`ny == 1` for `Axisymmetric2d`).
    #[must_use]
    pub const fn dims(&self) -> (usize, usize, usize) {
        match *self {
            Self::Axisymmetric2d { nr, nz, .. } => (nr, 1, nz),
            Self::HexBox3d { nx, ny, nz, .. } => (nx, ny, nz),
        }
    }

    /// Total finite-volume cell count.
    #[must_use]
    pub const fn total_cells(&self) -> usize {
        let (nx, ny, nz) = self.dims();
        nx * ny * nz
    }

    /// Number of cells touching the bottom (`z_neg`) or top (`z_pos`) horizontal footprint.
    #[must_use]
    pub const fn footprint_cells(&self) -> usize {
        let (nx, ny, _) = self.dims();
        nx * ny
    }

    /// Initial vertical thickness `H` along `z` [m].
    #[must_use]
    pub const fn height_m(&self) -> f64 {
        match *self {
            Self::Axisymmetric2d { height_m, .. } => height_m,
            Self::HexBox3d { lz_m, .. } => lz_m,
        }
    }

    /// Characteristic horizontal span `L` [m] (`2*R` for cylinder, `min(lx, ly)` for brick).
    #[must_use]
    pub const fn horizontal_span_m(&self) -> f64 {
        match *self {
            Self::Axisymmetric2d { radius_m, .. } => 2.0 * radius_m,
            Self::HexBox3d { lx_m, ly_m, .. } => {
                if lx_m < ly_m {
                    lx_m
                } else {
                    ly_m
                }
            }
        }
    }

    /// Flat row-major cell index `(k * ny + j) * nx + i`.
    #[must_use]
    pub const fn idx(&self, i: usize, j: usize, k: usize) -> usize {
        let (nx, ny, _) = self.dims();
        (k * ny + j) * nx + i
    }

    /// Center core cell index `(nx/2, ny/2, nz/2)`.
    #[must_use]
    pub const fn core_index(&self) -> usize {
        let (nx, ny, nz) = self.dims();
        match *self {
            Self::Axisymmetric2d { .. } => self.idx(0, 0, nz / 2),
            Self::HexBox3d { .. } => self.idx(nx / 2, ny / 2, nz / 2),
        }
    }

    /// Exterior top-corner cell index `(nx - 1, ny - 1, nz - 1)`.
    #[must_use]
    pub const fn corner_index(&self) -> usize {
        let (nx, ny, nz) = self.dims();
        self.idx(nx - 1, ny - 1, nz - 1)
    }

    /// Initial cell dimensions `(dx, dy_or_circ, dz)` and exact volume [m^3] for every cell.
    #[must_use]
    pub fn initial_cell_metrics(&self) -> (Vec<[f64; 3]>, Vec<f64>) {
        let (nx, ny, nz) = self.dims();
        let n = nx * ny * nz;
        let mut dims_vec = Vec::with_capacity(n);
        let mut vols = Vec::with_capacity(n);
        match *self {
            Self::Axisymmetric2d {
                radius_m,
                height_m,
                nr,
                nz: nzz,
            } => {
                let dr = radius_m / (nr as f64);
                let dz = height_m / (nzz as f64);
                for _k in 0..nzz {
                    for i in 0..nr {
                        let r0 = (i as f64) * dr;
                        let r1 = ((i + 1) as f64) * dr;
                        let vol = PI * (r1 * r1 - r0 * r0) * dz;
                        let arc = PI * (r0 + r1); // effective azimuthal extent so dr * arc * dz == vol
                        dims_vec.push([dr, arc, dz]);
                        vols.push(vol);
                    }
                }
            }
            Self::HexBox3d {
                lx_m,
                ly_m,
                lz_m,
                nx: nxx,
                ny: nyy,
                nz: nzz,
            } => {
                let dx = lx_m / (nxx as f64);
                let dy = ly_m / (nyy as f64);
                let dz = lz_m / (nzz as f64);
                let vol = dx * dy * dz;
                for _ in 0..n {
                    dims_vec.push([dx, dy, dz]);
                    vols.push(vol);
                }
            }
        }
        (dims_vec, vols)
    }

    /// Initial cell center coordinates `(x_or_r, y, z)` [m] for cell `(i, j, k)`.
    #[must_use]
    pub fn initial_cell_center(&self, i: usize, j: usize, k: usize) -> [f64; 3] {
        match *self {
            Self::Axisymmetric2d {
                radius_m,
                height_m,
                nr,
                nz,
            } => {
                let dr = radius_m / (nr as f64);
                let dz = height_m / (nz as f64);
                [((i as f64) + 0.5) * dr, 0.0, ((k as f64) + 0.5) * dz]
            }
            Self::HexBox3d {
                lx_m,
                ly_m,
                lz_m,
                nx,
                ny,
                nz,
            } => {
                let dx = lx_m / (nx as f64);
                let dy = ly_m / (ny as f64);
                let dz = lz_m / (nz as f64);
                [
                    ((i as f64) + 0.5) * dx,
                    ((j as f64) + 0.5) * dy,
                    ((k as f64) + 0.5) * dz,
                ]
            }
        }
    }

    /// Append deterministic identity words describing this 2D/3D geometry.
    pub fn append_identity_words(&self, words: &mut Vec<u64>) {
        match *self {
            Self::Axisymmetric2d {
                radius_m,
                height_m,
                nr,
                nz,
            } => {
                words.extend([
                    10_u64,
                    radius_m.to_bits(),
                    height_m.to_bits(),
                    nr as u64,
                    nz as u64,
                ]);
            }
            Self::HexBox3d {
                lx_m,
                ly_m,
                lz_m,
                nx,
                ny,
                nz,
            } => {
                words.extend([
                    11_u64,
                    lx_m.to_bits(),
                    ly_m.to_bits(),
                    lz_m.to_bits(),
                    nx as u64,
                    ny as u64,
                    nz as u64,
                ]);
            }
        }
    }
}

/// Anisotropic poro-viscoelastic deformation tensor specification (models muscle
/// fiber longitudinal shrinkage and through-thickness steak curling/warping).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnisotropicDeformationSpec {
    /// Enable anisotropic strain partitioning across `(x, y, z)`; when `false`,
    /// 3D slab deformation acts purely along `z` so 3D collapses identically to 1D.
    pub enabled: bool,
    /// Unit fiber orientation vector `[fx, fy, fz]` in grid coordinates.
    pub fiber_axis: [f64; 3],
    /// Fraction of volumetric denaturation shrinkage directed along `fiber_axis` in `[0, 1]`.
    pub parallel_shrink_weight: f64,
    /// Fraction of volumetric denaturation shrinkage directed along each transverse axis
    /// (`parallel_shrink_weight + 2 * transverse_shrink_weight == 1.0`).
    pub transverse_shrink_weight: f64,
    /// Effective viscoelastic plate bending modulus [Pa] used for stress diagnostics.
    pub bending_modulus_pa: f64,
}

impl AnisotropicDeformationSpec {
    /// Uniaxial `z`-only deformation (exact 1D slab collapse mode).
    #[must_use]
    pub const fn uniaxial_1d_collapse() -> Self {
        Self {
            enabled: false,
            fiber_axis: [1.0, 0.0, 0.0],
            parallel_shrink_weight: 0.0,
            transverse_shrink_weight: 0.5,
            bending_modulus_pa: 4.0e4,
        }
    }

    /// Muscle-fiber anisotropic steak curling baseline (55% longitudinal shrinkage
    /// along horizontal `x` myofibrils, 22.5% transverse along `y` and `z`).
    #[must_use]
    pub const fn steak_fiber_default() -> Self {
        Self {
            enabled: true,
            fiber_axis: [1.0, 0.0, 0.0],
            parallel_shrink_weight: 0.55,
            transverse_shrink_weight: 0.225,
            bending_modulus_pa: 4.5e4,
        }
    }

    /// Isotropic 3D swelling/shrinkage (`1/3` along each axis — bread dough/potato).
    #[must_use]
    pub const fn isotropic_3d() -> Self {
        Self {
            enabled: true,
            fiber_axis: [1.0, 0.0, 0.0],
            parallel_shrink_weight: 1.0 / 3.0,
            transverse_shrink_weight: 1.0 / 3.0,
            bending_modulus_pa: 2.5e4,
        }
    }

    /// Validate unit fiber axis, partition weights summing to `1.0`, and modulus.
    pub fn validate(&self) -> Result<(), PorousError> {
        for &comp in &self.fiber_axis {
            check_finite("anisotropic.fiber_axis", comp)?;
        }
        let norm_sq = self.fiber_axis[0] * self.fiber_axis[0]
            + self.fiber_axis[1] * self.fiber_axis[1]
            + self.fiber_axis[2] * self.fiber_axis[2];
        if (norm_sq - 1.0).abs() > 1.0e-6 {
            return Err(PorousError::InvalidConfig {
                parameter: "anisotropic.fiber_axis",
                reason: "fiber_axis must be a unit vector (||f|| == 1)",
            });
        }
        check_nonneg(
            "anisotropic.parallel_shrink_weight",
            self.parallel_shrink_weight,
        )?;
        check_nonneg(
            "anisotropic.transverse_shrink_weight",
            self.transverse_shrink_weight,
        )?;
        let sum = self.parallel_shrink_weight + 2.0 * self.transverse_shrink_weight;
        if (sum - 1.0).abs() > 1.0e-9 {
            return Err(PorousError::InvalidConfig {
                parameter: "anisotropic.weights",
                reason: "parallel_shrink_weight + 2 * transverse_shrink_weight must equal 1.0",
            });
        }
        check_pos("anisotropic.bending_modulus_pa", self.bending_modulus_pa)?;
        Ok(())
    }

    /// Directional weights `(w_xx, w_yy, w_zz, w_xy, w_xz, w_yz)` of the symmetric
    /// rank-2 shrinkage projector `w_par * (f (x) f) + w_perp * (I - f (x) f)`.
    #[must_use]
    pub fn projector_components(&self) -> [f64; 6] {
        let [fx, fy, fz] = self.fiber_axis;
        let diff = self.parallel_shrink_weight - self.transverse_shrink_weight;
        let wp = self.transverse_shrink_weight;
        [
            wp + diff * fx * fx,
            wp + diff * fy * fy,
            wp + diff * fz * fz,
            diff * fx * fy,
            diff * fx * fz,
            diff * fy * fz,
        ]
    }
}

/// Per-cell symmetric logarithmic strain tensor `eps` with trace `ln(V / V_0)`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DeformationTensor3d {
    /// Normal logarithmic strain along `x` (or radial `r`).
    pub eps_xx: f64,
    /// Normal logarithmic strain along `y` (or azimuthal).
    pub eps_yy: f64,
    /// Normal logarithmic strain along `z` (thickness).
    pub eps_zz: f64,
    /// Shear strain component `xy`.
    pub eps_xy: f64,
    /// Shear strain component `xz`.
    pub eps_xz: f64,
    /// Shear strain component `yz`.
    pub eps_yz: f64,
}

impl DeformationTensor3d {
    /// Zero undeformed strain tensor.
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            eps_xx: 0.0,
            eps_yy: 0.0,
            eps_zz: 0.0,
            eps_xy: 0.0,
            eps_xz: 0.0,
            eps_yz: 0.0,
        }
    }

    /// Volumetric logarithmic strain trace `eps_xx + eps_yy + eps_zz`.
    #[must_use]
    pub const fn trace(&self) -> f64 {
        self.eps_xx + self.eps_yy + self.eps_zz
    }

    /// Strain projected onto unit vector `axis`.
    #[must_use]
    pub fn along_axis(&self, axis: [f64; 3]) -> f64 {
        let [a, b, c] = axis;
        a * a * self.eps_xx
            + b * b * self.eps_yy
            + c * c * self.eps_zz
            + 2.0 * (a * b * self.eps_xy + a * c * self.eps_xz + b * c * self.eps_yz)
    }

    /// Validate all six tensor entries are finite.
    pub fn validate(&self) -> Result<(), PorousError> {
        for val in self.as_array() {
            check_finite("deformation_tensor", val)?;
        }
        Ok(())
    }

    /// Fixed-order array `[eps_xx, eps_yy, eps_zz, eps_xy, eps_xz, eps_yz]`.
    #[must_use]
    pub const fn as_array(&self) -> [f64; 6] {
        [
            self.eps_xx,
            self.eps_yy,
            self.eps_zz,
            self.eps_xy,
            self.eps_xz,
            self.eps_yz,
        ]
    }

    /// Reconstruct from fixed-order array.
    #[must_use]
    pub const fn from_array(v: [f64; 6]) -> Self {
        Self {
            eps_xx: v[0],
            eps_yy: v[1],
            eps_zz: v[2],
            eps_xy: v[3],
            eps_xz: v[4],
            eps_yz: v[5],
        }
    }
}

/// Plate-bending steak curling and warping metrics computed from through-thickness
/// fiber strain moments.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CurlingMetrics {
    /// Through-thickness plate curvature `kappa` [1/m] (`> 0` when bottom shrinks
    /// faster than top, lifting edges away from the hot pan).
    pub curvature_1_per_m: f64,
    /// Estimated edge/tip lift away from pan surface [mm] over half-span `L/2`.
    pub tip_lift_mm: f64,
    /// Mean longitudinal fiber strain at bottom (`k = 0`) layer.
    pub bottom_fiber_strain: f64,
    /// Mean longitudinal fiber strain at top (`k = nz - 1`) layer.
    pub top_fiber_strain: f64,
}

/// Six-face boundary conditions for 2D axisymmetric and 3D hexahedral solves.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundaryCondition3d {
    /// Face at `x = 0` (`r = 0` centerline; must be `Insulated` for `Axisymmetric2d`).
    pub x_neg: FaceFluxMode,
    /// Face at `x = Lx` (`r = R` outer cylinder wall for `Axisymmetric2d`).
    pub x_pos: FaceFluxMode,
    /// Face at `y = 0` (unused / `Insulated` for `Axisymmetric2d`).
    pub y_neg: FaceFluxMode,
    /// Face at `y = Ly` (unused / `Insulated` for `Axisymmetric2d`).
    pub y_pos: FaceFluxMode,
    /// Bottom face at `z = 0` (pan contact / lower surface).
    pub z_neg: FaceFluxMode,
    /// Top face at `z = Lz` (upper oven/air/oil surface).
    pub z_pos: FaceFluxMode,
}

impl BoundaryCondition3d {
    /// Adiabatic side walls (`x`/`y` insulated) with active `z_neg` and `z_pos` faces
    /// — collapses 3D box identically onto `PorousSolver1d` `Geometry1d::Slab`.
    #[must_use]
    pub const fn adiabatic_sides(z_neg: FaceFluxMode, z_pos: FaceFluxMode) -> Self {
        Self {
            x_neg: FaceFluxMode::Insulated,
            x_pos: FaceFluxMode::Insulated,
            y_neg: FaceFluxMode::Insulated,
            y_pos: FaceFluxMode::Insulated,
            z_neg,
            z_pos,
        }
    }

    /// Identical boundary condition applied to all 6 exterior faces (oven/fryer immersion).
    #[must_use]
    pub const fn uniform_all_faces(mode: FaceFluxMode) -> Self {
        Self {
            x_neg: mode,
            x_pos: mode,
            y_neg: mode,
            y_pos: mode,
            z_neg: mode,
            z_pos: mode,
        }
    }

    /// Pan-searing configuration: `z_neg` pan contact + `air_mode` on top and all side faces.
    #[must_use]
    pub const fn pan_sear(z_neg_pan: FaceFluxMode, air_mode: FaceFluxMode) -> Self {
        Self {
            x_neg: air_mode,
            x_pos: air_mode,
            y_neg: air_mode,
            y_pos: air_mode,
            z_neg: z_neg_pan,
            z_pos: air_mode,
        }
    }

    /// Axisymmetric cylinder boundary condition (`r = 0` symmetry insulated, `r = R` outer wall,
    /// `z = 0` bottom, `z = H` top).
    #[must_use]
    pub const fn axisymmetric(
        outer_radial: FaceFluxMode,
        z_neg: FaceFluxMode,
        z_pos: FaceFluxMode,
    ) -> Self {
        Self {
            x_neg: FaceFluxMode::Insulated,
            x_pos: outer_radial,
            y_neg: FaceFluxMode::Insulated,
            y_pos: FaceFluxMode::Insulated,
            z_neg,
            z_pos,
        }
    }
}

/// Time-stepping and matrix-free Newton-Krylov (`FgmresState`) configuration for 2D/3D solves.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepConfig3d {
    /// Time-integration weight `theta in [0.5, 1.0]` (`0.5` Crank-Nicolson, `1.0` Backward Euler).
    pub theta: f64,
    /// Maximum safeguarded Newton iterations per step.
    pub max_newton_iters: usize,
    /// Relative enthalpy residual tolerance for Newton convergence.
    pub thermal_rel_tol: f64,
    /// FGMRES Krylov subspace restart dimension `m >= 1`.
    pub krylov_restart: usize,
    /// Maximum FGMRES restart cycles per linear solve.
    pub krylov_max_cycles: usize,
    /// Relative Euclidean tolerance for matrix-free FGMRES solves.
    pub krylov_tol: f64,
}

impl Default for StepConfig3d {
    fn default() -> Self {
        Self {
            theta: 0.5,
            max_newton_iters: 24,
            thermal_rel_tol: 1.0e-11,
            krylov_restart: 24,
            krylov_max_cycles: 16,
            krylov_tol: 1.0e-12,
        }
    }
}

impl StepConfig3d {
    /// Validate numerical solver tolerances and budgets.
    pub fn validate(&self) -> Result<(), PorousError> {
        check_finite("step_config3d.theta", self.theta)?;
        if !(0.5..=1.0).contains(&self.theta) {
            return Err(PorousError::InvalidConfig {
                parameter: "step_config3d.theta",
                reason: "theta must lie in [0.5, 1.0]",
            });
        }
        if self.max_newton_iters == 0 {
            return Err(PorousError::InvalidConfig {
                parameter: "step_config3d.max_newton_iters",
                reason: "max_newton_iters must be >= 1",
            });
        }
        check_pos("step_config3d.thermal_rel_tol", self.thermal_rel_tol)?;
        if self.krylov_restart == 0 || self.krylov_max_cycles == 0 {
            return Err(PorousError::InvalidConfig {
                parameter: "step_config3d.krylov",
                reason: "krylov_restart and krylov_max_cycles must be >= 1",
            });
        }
        check_pos("step_config3d.krylov_tol", self.krylov_tol)?;
        Ok(())
    }
}

/// Complete 2D/3D conservative finite-volume porous state.
#[derive(Debug, Clone, PartialEq)]
pub struct PorousState3d {
    /// Simulation time [s].
    pub time_s: f64,
    /// Initial total mass [kg] for yield calculation.
    pub initial_mass_kg: f64,
    /// Initial total volume [m^3] for volume-ratio calculation.
    pub initial_volume_m3: f64,
    /// Per-cell conserved multiphase states (row-major `idx(i, j, k)`).
    pub cells: Vec<PorousCellState>,
    /// Per-cell symmetric anisotropic logarithmic strain tensors.
    pub deformations: Vec<DeformationTensor3d>,
}

impl PorousState3d {
    /// Total mass across all 2D/3D cells [kg].
    #[must_use]
    pub fn total_mass_kg(&self) -> f64 {
        self.cells.iter().map(PorousCellState::total_mass_kg).sum()
    }

    /// Total enthalpy across all 2D/3D cells [J] on `janaf-298.15K-formation`.
    #[must_use]
    pub fn total_enthalpy_j(&self) -> f64 {
        self.cells.iter().map(|c| c.total_enthalpy_j).sum()
    }

    /// Total volume across all 2D/3D cells [m^3].
    #[must_use]
    pub fn total_volume_m3(&self) -> f64 {
        self.cells.iter().map(|c| c.volume_m3).sum()
    }

    /// Retained mass yield fraction `M(t) / M(0)`.
    #[must_use]
    pub fn yield_ratio(&self) -> f64 {
        if self.initial_mass_kg > 0.0 {
            self.total_mass_kg() / self.initial_mass_kg
        } else {
            1.0
        }
    }

    /// Volume ratio `V(t) / V(0)`.
    #[must_use]
    pub fn volume_ratio(&self) -> f64 {
        if self.initial_volume_m3 > 0.0 {
            self.total_volume_m3() / self.initial_volume_m3
        } else {
            1.0
        }
    }

    /// Total H2O mass (liquid + ice + vapor) [kg].
    #[must_use]
    pub fn total_h2o_kg(&self) -> f64 {
        self.cells.iter().map(|c| c.m_w + c.m_ice + c.m_v).sum()
    }

    /// Total ethanol mass (liquid + vapor) [kg].
    #[must_use]
    pub fn total_etoh_kg(&self) -> f64 {
        self.cells.iter().map(|c| c.m_etoh_l + c.m_etoh_v).sum()
    }

    /// Total CO2 mass [kg].
    #[must_use]
    pub fn total_co2_kg(&self) -> f64 {
        self.cells.iter().map(|c| c.m_co2).sum()
    }

    /// Total dry air mass [kg].
    #[must_use]
    pub fn total_air_kg(&self) -> f64 {
        self.cells.iter().map(|c| c.m_a).sum()
    }

    /// Minimum pasteurization integral `P_{T_ref}^z` [s] across all cells.
    #[must_use]
    pub fn coldest_pasteurization_s(&self) -> f64 {
        self.cells
            .iter()
            .map(|c| c.kinetics.pasteurization_s)
            .fold(f64::INFINITY, f64::min)
    }

    /// Maximum FDA danger-zone dwell [s] across all cells.
    #[must_use]
    pub fn max_fda_danger_zone_s(&self) -> f64 {
        self.cells
            .iter()
            .map(|c| c.kinetics.fda_danger_zone_s)
            .fold(0.0_f64, f64::max)
    }

    /// Minimum gas saturation `S_g` across all cells.
    #[must_use]
    pub fn min_gas_saturation(&self, solid_density_kg_m3: f64) -> f64 {
        self.cells
            .iter()
            .map(|c| c.raw_gas_saturation(solid_density_kg_m3))
            .fold(f64::INFINITY, f64::min)
    }

    /// Validate state length, finiteness, and every cell/deformation tensor.
    pub fn validate(&self, expected_cells: usize) -> Result<(), PorousError> {
        if self.cells.len() != expected_cells || self.deformations.len() != expected_cells {
            return Err(PorousError::InvalidConfig {
                parameter: "state3d.cells",
                reason: "cells/deformations length does not match geometry total_cells",
            });
        }
        check_finite("state3d.time_s", self.time_s)?;
        check_pos("state3d.initial_mass_kg", self.initial_mass_kg)?;
        check_pos("state3d.initial_volume_m3", self.initial_volume_m3)?;
        for (cell, def) in self.cells.iter().zip(&self.deformations) {
            cell.validate()?;
            def.validate()?;
        }
        Ok(())
    }
}

/// Per-step conservation, Krylov convergence, deformation, and gauge audit receipt.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepReceipt3d {
    /// Total conductive/convective boundary heat entering across all 6 faces [J].
    pub boundary_heat_in_j: f64,
    /// Total enthalpy entering via boundary mass streams [J].
    pub boundary_stream_enthalpy_in_j: f64,
    /// Total volumetric heat input `dt * sum Q_i` [J].
    pub volumetric_heat_in_j: f64,
    /// Net mass entering across all 6 faces [kg].
    pub boundary_mass_in_kg: f64,
    /// Relative discrete mass conservation defect.
    pub mass_conservation_defect: f64,
    /// Relative discrete enthalpy conservation defect on `janaf-298.15K-formation`.
    pub enthalpy_conservation_defect: f64,
    /// Audited `[S]` isobaric enthalpy-gauge work bound [J].
    pub isobaric_work_bound_j: f64,
    /// Ratio of non-isobaric work bound to thermal energy scale.
    pub isobaric_work_ratio: f64,
    /// Whether the step remained within the declared isobaric gauge bound.
    pub isobaric_gauge_within_bound: bool,
    /// Newton iterations performed in the implicit 3D thermal solve.
    pub thermal_newton_iters: usize,
    /// Total matrix-free FGMRES Krylov iterations across the step.
    pub krylov_iters: usize,
    /// Final Newton enthalpy residual norm [J].
    pub thermal_residual: f64,
    /// End-of-step steak curling/warping metrics.
    pub curling: CurlingMetrics,
}

/// Conservative 2D axisymmetric and 3D hexahedral ALE deformable porous-media
/// authority solver reusing `KM1.1` cell thermodynamics and stiff kinetics.
#[derive(Debug, Clone)]
pub struct PorousSolver3d {
    geometry: Geometry3d,
    initial_dims: Vec<[f64; 3]>,
    initial_volumes: Vec<f64>,
    anisotropic: AnisotropicDeformationSpec,
    step_config: StepConfig3d,
    /// Embedded 1D thermodynamic evaluator sharing the exact `PorousMaterialSpec`
    /// (`ChoiOkosEvaluator`, `GabIsothermV1`, `KineticsPack`, `janaf-298.15K-formation`).
    thermo: PorousSolver1d,
}

impl PorousSolver3d {
    /// Construct and validate a 2D axisymmetric or 3D hexahedral porous solver.
    pub fn new(
        geometry: Geometry3d,
        material: PorousMaterialSpec,
        anisotropic: AnisotropicDeformationSpec,
        step_config: StepConfig3d,
    ) -> Result<Self, PorousError> {
        geometry.validate()?;
        material.validate()?;
        anisotropic.validate()?;
        step_config.validate()?;
        let (initial_dims, initial_volumes) = geometry.initial_cell_metrics();
        let thermo = PorousSolver1d::new(
            Geometry1d::Slab {
                area_m2: 1.0,
                thickness_m: geometry.height_m(),
            },
            2,
            material,
            StepConfig1d {
                theta: step_config.theta,
                max_newton_iters: step_config.max_newton_iters,
                thermal_rel_tol: step_config.thermal_rel_tol,
            },
        )?;
        Ok(Self {
            geometry,
            initial_dims,
            initial_volumes,
            anisotropic,
            step_config,
            thermo,
        })
    }

    /// 2D/3D structured geometry.
    #[must_use]
    pub const fn geometry(&self) -> Geometry3d {
        self.geometry
    }

    /// Total finite-volume cell count.
    #[must_use]
    pub const fn n_cells(&self) -> usize {
        self.geometry.total_cells()
    }

    /// Material, capillary, ALE, and kinetics specification.
    #[must_use]
    pub const fn material(&self) -> &PorousMaterialSpec {
        self.thermo.material()
    }

    /// Anisotropic deformation specification.
    #[must_use]
    pub const fn anisotropic(&self) -> AnisotropicDeformationSpec {
        self.anisotropic
    }

    /// Step solver configuration.
    #[must_use]
    pub const fn step_config(&self) -> StepConfig3d {
        self.step_config
    }

    /// Access the shared `KM1.1` cell-thermodynamics evaluator.
    #[must_use]
    pub const fn thermo(&self) -> &PorousSolver1d {
        &self.thermo
    }

    /// Construct a uniform 2D/3D initial state matching `KM1.1` cell thermodynamics
    /// identically at `(initial_temp_k, initial_oil_saturation)`.
    pub fn initial_uniform_state(
        &self,
        initial_temp_k: f64,
        initial_oil_saturation: f64,
    ) -> Result<PorousState3d, PorousError> {
        let template_1d = self
            .thermo
            .initial_uniform_state(initial_temp_k, initial_oil_saturation)?;
        let template = template_1d.cells[0];
        let v_ref = template.volume_m3;
        let n = self.n_cells();
        let mut cells = Vec::with_capacity(n);
        for &vol in &self.initial_volumes {
            let mut cell = scale_cell_volume(&template, vol / v_ref);
            cell.total_enthalpy_j = self.thermo.cell_enthalpy_j(&cell, initial_temp_k);
            cells.push(cell);
        }
        let initial_mass_kg: f64 = cells.iter().map(PorousCellState::total_mass_kg).sum();
        let initial_volume_m3: f64 = self.initial_volumes.iter().sum();
        Ok(PorousState3d {
            time_s: 0.0,
            initial_mass_kg,
            initial_volume_m3,
            cells,
            deformations: vec![DeformationTensor3d::zero(); n],
        })
    }

    /// Construct a custom non-uniform 2D/3D initial state from per-cell
    /// `(temps_k, dry_basis_water)` slices (for 2D/3D analytical convergence benchmarks).
    pub fn initial_profile_state(
        &self,
        temps_k: &[f64],
        dry_basis_water: &[f64],
    ) -> Result<PorousState3d, PorousError> {
        let n = self.n_cells();
        if temps_k.len() != n || dry_basis_water.len() != n {
            return Err(PorousError::InvalidConfig {
                parameter: "initial_profile_3d",
                reason: "profile slice lengths must equal geometry total_cells",
            });
        }
        let mut cells = Vec::with_capacity(n);
        for ((&t_raw, &xw_raw), &vol_init) in temps_k
            .iter()
            .zip(dry_basis_water)
            .zip(&self.initial_volumes)
        {
            let t_k = check_pos("profile3d.temp_k", t_raw)?;
            let x_w = check_nonneg("profile3d.dry_basis_water", xw_raw)?;
            let pair = self
                .thermo
                .initial_profile_state(&[t_k, t_k], &[x_w, x_w], None)?;
            let template = pair.cells[0];
            let mut cell = scale_cell_volume(&template, vol_init / template.volume_m3);
            cell.total_enthalpy_j = self.thermo.cell_enthalpy_j(&cell, t_k);
            cells.push(cell);
        }
        let initial_mass_kg: f64 = cells.iter().map(PorousCellState::total_mass_kg).sum();
        let initial_volume_m3: f64 = self.initial_volumes.iter().sum();
        Ok(PorousState3d {
            time_s: 0.0,
            initial_mass_kg,
            initial_volume_m3,
            cells,
            deformations: vec![DeformationTensor3d::zero(); n],
        })
    }

    /// Compute plate-bending steak curling curvature & tip lift from the current
    /// anisotropic deformation field.
    #[must_use]
    pub fn curling_metrics(&self, state: &PorousState3d) -> CurlingMetrics {
        let (nx, ny, nz) = self.geometry.dims();
        let n_xy = nx * ny;
        let h_tot = self.geometry.height_m().max(1.0e-9);
        let dz0 = h_tot / (nz as f64);
        let axis = self.anisotropic.fiber_axis;

        let mut layer_strain = vec![0.0; nz];
        for (k, slot) in layer_strain.iter_mut().enumerate().take(nz) {
            let mut sum = 0.0;
            for j in 0..ny {
                for i in 0..nx {
                    let idx = self.geometry.idx(i, j, k);
                    sum += state.deformations[idx].along_axis(axis);
                }
            }
            *slot = sum / (n_xy as f64);
        }

        // First moment: kappa = (12 / H^3) * integral_{-H/2}^{H/2} eps_fiber(z) * z dz.
        // Negative strain at z < 0 (bottom pan shrinkage) yields positive upward curvature.
        let mut moment = 0.0;
        for (k, &eps_k) in layer_strain.iter().enumerate() {
            let z_rel = (((k as f64) + 0.5) * dz0) - 0.5 * h_tot;
            moment += eps_k * z_rel * dz0;
        }
        let curvature = (12.0 * moment) / (h_tot * h_tot * h_tot);
        let half_span = 0.5 * self.geometry.horizontal_span_m();
        let tip_lift_m = (0.5 * curvature.abs() * half_span * half_span).min(half_span);
        CurlingMetrics {
            curvature_1_per_m: curvature,
            tip_lift_mm: 1_000.0 * tip_lift_m,
            bottom_fiber_strain: layer_strain[0],
            top_fiber_strain: layer_strain[nz - 1],
        }
    }

    /// Advance the 2D/3D ALE multiphase porous state by `dt_s` under standalone
    /// six-face [`BoundaryCondition3d`] and optional per-cell volumetric heat [W].
    pub fn advance_step(
        &self,
        old: &PorousState3d,
        dt_s: f64,
        bc: BoundaryCondition3d,
        volumetric_heat_w: Option<&[f64]>,
        cx: &Cx<'_>,
    ) -> Result<(PorousState3d, StepReceipt3d), PorousError> {
        cx.checkpoint()?;
        self.validate_step_inputs(old, dt_s, bc, volumetric_heat_w)?;

        let old_mass = old.total_mass_kg();
        let old_enthalpy = old.total_enthalpy_j();
        let rho_s = self.material().solid_density_kg_m3;
        let old_vols: Vec<f64> = old.cells.iter().map(|c| c.volume_m3).collect();
        let old_p_g: Vec<f64> = old
            .cells
            .iter()
            .map(|c| c.gas_pressures_pa(rho_s).0)
            .collect();
        let old_v_gas: Vec<f64> = old
            .cells
            .iter()
            .map(|c| c.porosity(rho_s) * c.saturations(rho_s).3 * c.volume_m3)
            .collect();
        let old_temps: Vec<f64> = old.cells.iter().map(|c| c.temperature_k).collect();

        let mut cells = old.cells.clone();
        let mut deformations = old.deformations.clone();
        let mut total_krylov_iters = 0_usize;

        // Step A: Point-by-point KM1.1 stiff ROS2 kinetics (H_i invariant).
        let (_, shrink_strains) = self.step_kinetics_all_cells(&mut cells, dt_s, cx)?;

        // Step B: Conservative 3D multiphase mass + Strang-split Luikov half-step + boundaries.
        let (mut bdry_mass_in_kg, mut bdry_stream_h_in_j, k_luik_1, films) =
            self.step_mass_and_phase_change(&mut cells, &deformations, dt_s, bc, cx)?;
        total_krylov_iters += k_luik_1;

        // Step C: Anisotropic 3D poro-viscoelastic ALE deformation.
        self.step_ale_deformation_3d(
            &mut cells,
            &old.cells,
            &mut deformations,
            &shrink_strains,
            dt_s,
        );

        // Step D: Implicit 3D conduction solved via matrix-free Newton-FGMRES, with any
        // condensate film running off a face in that face's heat transfer.
        let q_vol: Vec<f64> = match volumetric_heat_w {
            Some(slice) => slice.to_vec(),
            None => vec![0.0; self.n_cells()],
        };
        let thermal_out = self.step_implicit_conduction_3d(
            &mut cells,
            &deformations,
            &old_temps,
            dt_s,
            bc,
            &films,
            &q_vol,
            cx,
        )?;
        total_krylov_iters += thermal_out.krylov_iters;

        // Step D2: Strang-split second half-step for 3D Luikov coupled moisture diffusion.
        if self.material().luikov.enabled {
            let (lm2, lh2, k_luik_2) =
                self.step_luikov_second_half(&mut cells, &deformations, dt_s, bc, cx)?;
            bdry_mass_in_kg += lm2;
            bdry_stream_h_in_j += lh2;
            total_krylov_iters += k_luik_2;
        }

        // Step E: Freezing +9.06% Ice Ih isotropic ALE expansion (S_g > 0 invariant).
        self.apply_freezing_ale_expansion_3d(&mut cells, &old.cells, &mut deformations);

        let next = PorousState3d {
            time_s: old.time_s + dt_s,
            initial_mass_kg: old.initial_mass_kg,
            initial_volume_m3: old.initial_volume_m3,
            cells,
            deformations,
        };
        let receipt = self.build_step_receipt_3d(
            &next,
            old_mass,
            old_enthalpy,
            &old_vols,
            &old_v_gas,
            &old_p_g,
            bdry_mass_in_kg,
            bdry_stream_h_in_j,
            &q_vol,
            dt_s,
            thermal_out,
            total_krylov_iters,
        )?;
        Ok((next, receipt))
    }

    fn step_luikov_second_half(
        &self,
        cells: &mut [PorousCellState],
        deformations: &[DeformationTensor3d],
        dt_s: f64,
        bc: BoundaryCondition3d,
        cx: &Cx<'_>,
    ) -> Result<(f64, f64, usize), PorousError> {
        let (lm2, lh2, k_luik_2) =
            self.step_luikov_3d_fgmres(cells, deformations, 0.5 * dt_s, bc, cx)?;
        for (c_idx, cell) in cells.iter_mut().enumerate() {
            if c_idx.is_multiple_of(CANCEL_TILE_STRIDE) {
                cx.checkpoint()?;
            }
            let (t_new, m_w_new, m_ice_new) = self.thermo.invert_enthalpy_to_temperature(
                cell,
                cell.total_enthalpy_j,
                cell.temperature_k,
            )?;
            cell.temperature_k = t_new;
            cell.m_w = m_w_new;
            cell.m_ice = m_ice_new;
        }
        Ok((lm2, lh2, k_luik_2))
    }

    fn validate_step_inputs(
        &self,
        old: &PorousState3d,
        dt_s: f64,
        bc: BoundaryCondition3d,
        volumetric_heat_w: Option<&[f64]>,
    ) -> Result<(), PorousError> {
        check_pos("dt_s", dt_s)?;
        old.validate(self.n_cells())?;
        validate_face_bc_3d("bc.x_neg", bc.x_neg)?;
        validate_face_bc_3d("bc.x_pos", bc.x_pos)?;
        validate_face_bc_3d("bc.y_neg", bc.y_neg)?;
        validate_face_bc_3d("bc.y_pos", bc.y_pos)?;
        validate_face_bc_3d("bc.z_neg", bc.z_neg)?;
        validate_face_bc_3d("bc.z_pos", bc.z_pos)?;
        if matches!(self.geometry, Geometry3d::Axisymmetric2d { .. })
            && !matches!(bc.x_neg, FaceFluxMode::Insulated)
        {
            return Err(PorousError::InvalidConfig {
                parameter: "bc.x_neg",
                reason: "axisymmetric r=0 centerline requires Insulated x_neg boundary",
            });
        }
        if let Some(q) = volumetric_heat_w {
            if q.len() != self.n_cells() {
                return Err(PorousError::InvalidConfig {
                    parameter: "volumetric_heat_w",
                    reason: "volumetric heat slice length must equal n_cells",
                });
            }
            for &val in q {
                check_finite("volumetric_heat_w", val)?;
            }
        }
        Ok(())
    }

    fn cell_dims(&self, idx: usize, cell: &PorousCellState, def: &DeformationTensor3d) -> [f64; 3] {
        let [d0x, d0y, d0z] = self.initial_dims[idx];
        let v0 = self.initial_volumes[idx].max(1.0e-24);
        let ratio = (cell.volume_m3 / v0).max(1.0e-6);
        if !self.anisotropic.enabled {
            return [d0x, d0y, d0z * ratio];
        }
        let sx = exp(def.eps_xx.clamp(-2.0, 2.0));
        let sy = exp(def.eps_yy.clamp(-2.0, 2.0));
        let sz = exp(def.eps_zz.clamp(-2.0, 2.0));
        let prod = (sx * sy * sz).max(1.0e-12);
        let corr = exp((ln(ratio) - ln(prod)) / 3.0);
        [d0x * sx * corr, d0y * sy * corr, d0z * sz * corr]
    }

    fn cell_face_area(&self, i: usize, axis: usize, dims: [f64; 3], pos_side: bool) -> f64 {
        match self.geometry {
            Geometry3d::Axisymmetric2d { radius_m, nr, .. } => {
                let dr0 = radius_m / (nr as f64);
                let r_lo = (i as f64) * dr0;
                let r_hi = ((i + 1) as f64) * dr0;
                match axis {
                    0 => {
                        let r_face = if pos_side { r_hi } else { r_lo };
                        2.0 * PI * r_face * dims[2]
                    }
                    1 => 0.0,
                    _ => PI * (r_hi * r_hi - r_lo * r_lo),
                }
            }
            Geometry3d::HexBox3d { .. } => match axis {
                0 => dims[1] * dims[2],
                1 => dims[0] * dims[2],
                _ => dims[0] * dims[1],
            },
        }
    }

    fn step_kinetics_all_cells(
        &self,
        cells: &mut [PorousCellState],
        dt_s: f64,
        cx: &Cx<'_>,
    ) -> Result<(f64, Vec<f64>), PorousError> {
        let mut tot_sugar = 0.0;
        let mut shrink_strains = Vec::with_capacity(cells.len());
        for (c_idx, cell) in cells.iter_mut().enumerate() {
            if c_idx.is_multiple_of(CANCEL_TILE_STRIDE) {
                cx.checkpoint()?;
            }
            let aw = self.thermo.cell_water_activity(cell);
            let x_w = cell.dry_basis_water();
            let out = integrate_kinetics_subcycled(
                &self.material().kinetics,
                &cell.kinetics,
                cell.temperature_k,
                aw,
                x_w,
                cell.m_s,
                cell.m_sugar,
                dt_s,
                cx,
            )?;
            cell.kinetics = out.state;
            if out.dm_sugar_consumed_kg > 0.0 {
                cell.m_sugar = (cell.m_sugar - out.dm_sugar_consumed_kg).max(0.0);
                cell.m_etoh_l += out.dm_etoh_produced_kg;
                cell.m_co2 += out.dm_co2_produced_kg;
                tot_sugar += out.dm_sugar_consumed_kg;
            }
            let (t_new, m_w_new, m_ice_new) = self.thermo.invert_enthalpy_to_temperature(
                cell,
                cell.total_enthalpy_j,
                cell.temperature_k,
            )?;
            cell.temperature_k = t_new;
            cell.m_w = m_w_new;
            cell.m_ice = m_ice_new;
            shrink_strains.push(out.d_shrink_strain);
        }
        Ok((tot_sugar, shrink_strains))
    }

    fn cell_denaturation_target_volume_m3(&self, idx: usize, cell: &PorousCellState) -> f64 {
        let v_init = self.initial_volumes[idx];
        let k_prot = &self.material().kinetics.protein;
        let cum_strain = k_prot.shrinkage_myosin * cell.kinetics.myosin
            + k_prot.shrinkage_actin * cell.kinetics.actin
            + k_prot.shrinkage_collagen * cell.kinetics.collagen
            + self.material().kinetics.egg.syneresis_shrinkage * cell.kinetics.egg_ovalbumin;
        v_init * exp(-cum_strain.clamp(0.0, 0.85))
    }

    fn cell_expulsion_pressure_pa(&self, idx: usize, cell: &PorousCellState) -> f64 {
        let scale = self.material().capillary.expulsion_pressure_scale_pa;
        if scale <= 0.0 {
            return 0.0;
        }
        let rho_s = self.material().solid_density_kg_m3;
        let v_cond = cell.total_dry_solid_kg() / rho_s
            + cell.m_w / RHO_WATER_KG_M3
            + cell.m_etoh_l / RHO_ETOH_LIQ_KG_M3
            + cell.m_ice / RHO_ICE_KG_M3
            + cell.m_o / RHO_OIL_KG_M3;
        let min_gas_frac = self
            .material()
            .initial_gas_volume_fraction
            .clamp(GAS_SATURATION_FLOOR, 0.05);
        let v_eff = cell.volume_m3.max(v_cond / (1.0 - min_gas_frac));
        let v_eq = self.cell_denaturation_target_volume_m3(idx, cell);
        let excess_strain = ((v_eff / v_eq.max(1.0e-18)) - 1.0).max(0.0);
        scale * (3.0 * excess_strain).min(1.5)
    }

    fn step_ale_deformation_3d(
        &self,
        cells: &mut [PorousCellState],
        _old_cells: &[PorousCellState],
        deformations: &mut [DeformationTensor3d],
        shrink_strains: &[f64],
        dt_s: f64,
    ) {
        let ale = &self.material().ale;
        let rho_s = self.material().solid_density_kg_m3;
        let p_atm = self.material().ambient_pressure_pa;
        let proj = self.anisotropic.projector_components();
        // Match solver1d: liquid saturation of fresh tissue (pores hold initial gas fraction).
        let sw_fresh = 1.0
            - self
                .material()
                .initial_gas_volume_fraction
                .clamp(GAS_SATURATION_FLOOR, 0.05);

        for (i, cell) in cells.iter_mut().enumerate() {
            let v_before = cell.volume_m3;
            let v_init = self.initial_volumes[i];
            let mut d_eps = 0.0;
            let mut v_shrink_target = v_before;
            if ale.shrinkage_enabled {
                d_eps += shrink_strains[i];
                // Match solver1d: drying shrinkage is a state `-coeff (s_w,fresh - s_w - s_ice)`,
                // not a ratcheting sum of per-step saturation losses; frozen water counts as liquid.
                let (s_liq, s_ice, _, _) = cell.saturations(rho_s);
                let dry_strain = ale.drying_shrinkage_coeff * (sw_fresh - s_liq - s_ice).max(0.0);
                v_shrink_target =
                    self.cell_denaturation_target_volume_m3(i, cell) * exp(-dry_strain);
            }
            if ale.dough_expansion_enabled {
                let (p_g, _, _, _) = cell.gas_pressures_pa(rho_s);
                let overpressure = (p_g - p_atm).max(0.0);
                if overpressure > 0.0 {
                    let lock = ale.setting_lock_fraction(
                        cell.temperature_k,
                        cell.kinetics.starch_gelatinization,
                    );
                    let gas = cell.porosity(rho_s) * cell.saturations(rho_s).3;
                    let eff_visc = ale.swelling_viscosity_pa_s(gas)
                        * (1.0 + ale.dough_setting_stiffness_gain * lock);
                    let max_expand_ratio = (p_g / p_atm).min(1.5);
                    let eps_dot = overpressure / eff_visc;
                    d_eps += (eps_dot * dt_s).min(ln(max_expand_ratio.max(1.0)));
                }
            }
            let mut v_candidate = v_before * exp(d_eps.clamp(-0.5, 0.5));
            if ale.shrinkage_enabled && v_shrink_target < v_candidate {
                v_candidate = v_shrink_target;
            }
            let v_solid = cell.total_dry_solid_kg() / rho_s;
            let v_cond = v_solid
                + cell.m_w / RHO_WATER_KG_M3
                + cell.m_etoh_l / RHO_ETOH_LIQ_KG_M3
                + cell.m_ice / RHO_ICE_KG_M3
                + cell.m_o / RHO_OIL_KG_M3;
            let min_gas_frac = if ale.shrinkage_enabled {
                self.material()
                    .initial_gas_volume_fraction
                    .clamp(GAS_SATURATION_FLOOR, 0.05)
            } else {
                GAS_SATURATION_FLOOR
            };
            let v_floor = (v_cond / (1.0 - min_gas_frac)).max(v_solid / (1.0 - POROSITY_MIN));
            let v_ceil = (v_init * ale.max_volume_ratio).max(v_floor);
            let v_next = v_candidate.clamp(v_floor, v_ceil);
            cell.volume_m3 = v_next;

            let actual_d_eps = ln((v_next / v_before.max(1.0e-24)).max(1.0e-6));
            if self.anisotropic.enabled {
                deformations[i].eps_xx += proj[0] * actual_d_eps;
                deformations[i].eps_yy += proj[1] * actual_d_eps;
                deformations[i].eps_zz += proj[2] * actual_d_eps;
                deformations[i].eps_xy += proj[3] * actual_d_eps;
                deformations[i].eps_xz += proj[4] * actual_d_eps;
                deformations[i].eps_yz += proj[5] * actual_d_eps;
            } else {
                deformations[i].eps_zz += actual_d_eps;
            }
        }
    }

    fn apply_freezing_ale_expansion_3d(
        &self,
        cells: &mut [PorousCellState],
        old_cells: &[PorousCellState],
        deformations: &mut [DeformationTensor3d],
    ) {
        if !self.material().ale.freezing_expansion_enabled {
            return;
        }
        let rho_s = self.material().solid_density_kg_m3;
        let dv_per_kg_ice = 1.0 / RHO_ICE_KG_M3 - 1.0 / RHO_WATER_KG_M3;
        for (i, (cell, old_cell)) in cells.iter_mut().zip(old_cells).enumerate() {
            let v_before = cell.volume_m3;
            let dm_ice = cell.m_ice - old_cell.m_ice;
            let v_target = v_before + dm_ice * dv_per_kg_ice;
            let v_solid = cell.total_dry_solid_kg() / rho_s;
            let v_cond = v_solid
                + cell.m_w / RHO_WATER_KG_M3
                + cell.m_etoh_l / RHO_ETOH_LIQ_KG_M3
                + cell.m_ice / RHO_ICE_KG_M3
                + cell.m_o / RHO_OIL_KG_M3;
            let v_floor =
                (v_cond / (1.0 - 2.0 * GAS_SATURATION_FLOOR)).max(v_solid / (1.0 - POROSITY_MIN));
            let v_next = v_target.max(v_floor);
            cell.volume_m3 = v_next;
            let d_eps = ln((v_next / v_before.max(1.0e-24)).max(1.0e-6));
            if self.anisotropic.enabled {
                deformations[i].eps_xx += d_eps / 3.0;
                deformations[i].eps_yy += d_eps / 3.0;
                deformations[i].eps_zz += d_eps / 3.0;
            } else {
                deformations[i].eps_zz += d_eps;
            }
        }
    }

    fn step_mass_and_phase_change(
        &self,
        cells: &mut [PorousCellState],
        deformations: &[DeformationTensor3d],
        dt_s: f64,
        bc: BoundaryCondition3d,
        cx: &Cx<'_>,
    ) -> Result<(f64, f64, usize, Vec<Option<(f64, f64)>>), PorousError> {
        cx.checkpoint()?;
        let mut bdry_m = 0.0;
        let mut bdry_h = 0.0;
        let mut krylov_iters = 0_usize;

        if self.material().luikov.enabled {
            let (lm, lh, kiters) =
                self.step_luikov_3d_fgmres(cells, deformations, 0.5 * dt_s, bc, cx)?;
            bdry_m += lm;
            bdry_h += lh;
            krylov_iters += kiters;
        }

        let has_conv_mass = [
            bc.x_neg, bc.x_pos, bc.y_neg, bc.y_pos, bc.z_neg, bc.z_pos,
        ]
        .into_iter()
        .any(|m| matches!(m, FaceFluxMode::Convective { h_mass_m_s, .. } if h_mass_m_s > 0.0));
        let do_implicit_vapor =
            self.material().capillary.evaporation_rate_coeff_per_s > 0.0 || has_conv_mass;

        if self.material().capillary.intrinsic_permeability_m2 > 0.0
            || self.material().capillary.bound_water_diffusivity_m2_s > 0.0
        {
            let (exp_m, exp_h, exp_iters) = self.step_interior_multiphase_fluxes_3d(
                cells,
                deformations,
                dt_s,
                bc,
                !do_implicit_vapor,
                cx,
            )?;
            bdry_m += exp_m;
            bdry_h += exp_h;
            krylov_iters += exp_iters;
        }

        let mut films_opt = None;
        if do_implicit_vapor {
            let (vap_m, vap_h, vap_iters, vap_films) =
                self.step_implicit_vapor_and_evaporation_3d(cells, deformations, dt_s, bc, cx)?;
            bdry_m += vap_m;
            bdry_h += vap_h;
            krylov_iters += vap_iters;
            films_opt = Some(vap_films);
        }

        let (conv_m, conv_h, conv_films) = self.step_convective_boundaries_3d(
            cells,
            deformations,
            dt_s,
            bc,
            !do_implicit_vapor,
        );
        bdry_m += conv_m;
        bdry_h += conv_h;
        let films = films_opt.unwrap_or(conv_films);

        self.step_local_evaporation_3d(cells, dt_s, !do_implicit_vapor);

        for (c_idx, cell) in cells.iter_mut().enumerate() {
            if c_idx.is_multiple_of(CANCEL_TILE_STRIDE) {
                cx.checkpoint()?;
            }
            let (t_new, m_w_new, m_ice_new) = self.thermo.invert_enthalpy_to_temperature(
                cell,
                cell.total_enthalpy_j,
                cell.temperature_k,
            )?;
            cell.temperature_k = t_new;
            cell.m_w = m_w_new;
            cell.m_ice = m_ice_new;
        }
        Ok((bdry_m, bdry_h, krylov_iters, films))
    }

    fn build_interior_faces(
        &self,
        cells: &[PorousCellState],
        deformations: &[DeformationTensor3d],
    ) -> Vec<InteriorFace3d> {
        let (nx, ny, nz) = self.geometry.dims();
        let dims_all: Vec<[f64; 3]> = cells
            .iter()
            .zip(deformations)
            .enumerate()
            .map(|(idx, (c, d))| self.cell_dims(idx, c, d))
            .collect();
        let mut faces = Vec::with_capacity(3 * cells.len());

        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let u = self.geometry.idx(i, j, k);
                    let du = dims_all[u];
                    if i + 1 < nx {
                        let v = self.geometry.idx(i + 1, j, k);
                        let dv = dims_all[v];
                        let area = 0.5
                            * (self.cell_face_area(i, 0, du, true)
                                + self.cell_face_area(i + 1, 0, dv, false));
                        faces.push(InteriorFace3d {
                            left: u,
                            right: v,
                            area_m2: area,
                            d_left_m: (0.5 * du[0]).max(1.0e-12),
                            d_right_m: (0.5 * dv[0]).max(1.0e-12),
                        });
                    }
                    if j + 1 < ny {
                        let v = self.geometry.idx(i, j + 1, k);
                        let dv = dims_all[v];
                        let area = 0.5
                            * (self.cell_face_area(i, 1, du, true)
                                + self.cell_face_area(i, 1, dv, false));
                        faces.push(InteriorFace3d {
                            left: u,
                            right: v,
                            area_m2: area,
                            d_left_m: (0.5 * du[1]).max(1.0e-12),
                            d_right_m: (0.5 * dv[1]).max(1.0e-12),
                        });
                    }
                    if k + 1 < nz {
                        let v = self.geometry.idx(i, j, k + 1);
                        let dv = dims_all[v];
                        let area = 0.5
                            * (self.cell_face_area(i, 2, du, true)
                                + self.cell_face_area(i, 2, dv, false));
                        faces.push(InteriorFace3d {
                            left: u,
                            right: v,
                            area_m2: area,
                            d_left_m: (0.5 * du[2]).max(1.0e-12),
                            d_right_m: (0.5 * dv[2]).max(1.0e-12),
                        });
                    }
                }
            }
        }
        faces
    }

    fn for_each_boundary_face(
        &self,
        cells: &[PorousCellState],
        deformations: &[DeformationTensor3d],
        bc: BoundaryCondition3d,
        mut f: impl FnMut(BoundaryFace3d),
    ) {
        let (nx, ny, nz) = self.geometry.dims();
        let is_axi = matches!(self.geometry, Geometry3d::Axisymmetric2d { .. });
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let idx = self.geometry.idx(i, j, k);
                    let dims = self.cell_dims(idx, &cells[idx], &deformations[idx]);
                    if i == 0 && !is_axi {
                        f(BoundaryFace3d {
                            cell: idx,
                            mode: bc.x_neg,
                            area_m2: self.cell_face_area(i, 0, dims, false),
                            half_dx_m: (0.5 * dims[0]).max(1.0e-12),
                        });
                    }
                    if i + 1 == nx {
                        f(BoundaryFace3d {
                            cell: idx,
                            mode: bc.x_pos,
                            area_m2: self.cell_face_area(i, 0, dims, true),
                            half_dx_m: (0.5 * dims[0]).max(1.0e-12),
                        });
                    }
                    if !is_axi && j == 0 {
                        f(BoundaryFace3d {
                            cell: idx,
                            mode: bc.y_neg,
                            area_m2: self.cell_face_area(i, 1, dims, false),
                            half_dx_m: (0.5 * dims[1]).max(1.0e-12),
                        });
                    }
                    if !is_axi && j + 1 == ny {
                        f(BoundaryFace3d {
                            cell: idx,
                            mode: bc.y_pos,
                            area_m2: self.cell_face_area(i, 1, dims, true),
                            half_dx_m: (0.5 * dims[1]).max(1.0e-12),
                        });
                    }
                    if k == 0 {
                        f(BoundaryFace3d {
                            cell: idx,
                            mode: bc.z_neg,
                            area_m2: self.cell_face_area(i, 2, dims, false),
                            half_dx_m: (0.5 * dims[2]).max(1.0e-12),
                        });
                    }
                    if k + 1 == nz {
                        f(BoundaryFace3d {
                            cell: idx,
                            mode: bc.z_pos,
                            area_m2: self.cell_face_area(i, 2, dims, true),
                            half_dx_m: (0.5 * dims[2]).max(1.0e-12),
                        });
                    }
                }
            }
        }
    }

    fn step_luikov_3d_fgmres(
        &self,
        cells: &mut [PorousCellState],
        deformations: &[DeformationTensor3d],
        dt_s: f64,
        bc: BoundaryCondition3d,
        cx: &Cx<'_>,
    ) -> Result<(f64, f64, usize), PorousError> {
        let d_m = self.material().luikov.moisture_diffusivity_m2_s;
        if d_m <= 0.0 {
            return Ok((0.0, 0.0, 0));
        }
        let n = cells.len();
        let delta_t = self.material().luikov.thermogradient_coeff_1_per_k;
        let theta = self.step_config.theta;
        let x_old: Vec<f64> = cells.iter().map(PorousCellState::dry_basis_water).collect();
        let t_now: Vec<f64> = cells.iter().map(|c| c.temperature_k).collect();
        let m_dry: Vec<f64> = cells
            .iter()
            .map(|c| c.total_dry_solid_kg().max(1.0e-15))
            .collect();
        let rho_sb: Vec<f64> = (0..n).map(|i| m_dry[i] / cells[i].volume_m3).collect();

        let int_faces = self.build_interior_faces(cells, deformations);
        let mut diag: Vec<f64> = m_dry.iter().map(|&md| md / dt_s).collect();
        let mut rhs: Vec<f64> = (0..n).map(|i| (m_dry[i] / dt_s) * x_old[i]).collect();
        let mut edges = Vec::with_capacity(int_faces.len());
        let mut face_g = Vec::with_capacity(int_faces.len());

        for f in &int_faces {
            let dist = f.d_left_m + f.d_right_m;
            let rho_f = 2.0 * rho_sb[f.left] * rho_sb[f.right]
                / (rho_sb[f.left] + rho_sb[f.right]).max(1.0e-15);
            let g = f.area_m2 * rho_f * d_m / dist.max(1.0e-12);
            face_g.push(g);
            let w = theta * g;
            diag[f.left] += w;
            diag[f.right] += w;
            edges.push((f.left, f.right, w));

            let exp_flux = g
                * ((1.0 - theta) * (x_old[f.right] - x_old[f.left])
                    + delta_t * (t_now[f.right] - t_now[f.left]));
            rhs[f.left] += exp_flux;
            rhs[f.right] -= exp_flux;
        }

        let mut bdry_terms = Vec::new();
        self.for_each_boundary_face(cells, deformations, bc, |bf| {
            let (g_b, x_inf, t_soret) =
                luikov_face_bc_3d(bf.mode, bf.area_m2, bf.half_dx_m, rho_sb[bf.cell], d_m);
            if g_b > 0.0 {
                let soret = t_soret.map_or(0.0, |ts| g_b * delta_t * (ts - t_now[bf.cell]));
                diag[bf.cell] += theta * g_b;
                rhs[bf.cell] +=
                    theta * g_b * x_inf + (1.0 - theta) * g_b * (x_inf - x_old[bf.cell]) + soret;
                bdry_terms.push((bf.cell, g_b, x_inf, t_soret));
            }
        });

        let (x_new, kiters) =
            self.solve_symmetric_fgmres(&diag, &edges, &rhs, "luikov-3d-fgmres", cx)?;
        let (bm, bh) = self.apply_luikov_transfers_3d(
            cells,
            &int_faces,
            &face_g,
            &bdry_terms,
            &x_old,
            &x_new,
            &t_now,
            dt_s,
        );
        Ok((bm, bh, kiters))
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_luikov_transfers_3d(
        &self,
        cells: &mut [PorousCellState],
        int_faces: &[InteriorFace3d],
        face_g: &[f64],
        bdry_terms: &[(usize, f64, f64, Option<f64>)],
        x_old: &[f64],
        x_new: &[f64],
        t_now: &[f64],
        dt_s: f64,
    ) -> (f64, f64) {
        let n = cells.len();
        let theta = self.step_config.theta;
        let delta_t = self.material().luikov.thermogradient_coeff_1_per_k;
        let eps_lv = self.material().luikov.phase_change_criterion
            * self.material().luikov.latent_vaporization_j_kg;
        let mut dm_tot = vec![0.0; n];
        let mut dh_tot = vec![0.0; n];

        for (f, &g) in int_faces.iter().zip(face_g) {
            let dx_eff = theta * (x_new[f.right] - x_new[f.left])
                + (1.0 - theta) * (x_old[f.right] - x_old[f.left]);
            let dm = dt_s * g * (dx_eff + delta_t * (t_now[f.right] - t_now[f.left]));
            let t_up = if dm >= 0.0 {
                t_now[f.right]
            } else {
                t_now[f.left]
            };
            let h_up = self.thermo.water_enthalpy_janaf_j_kg(t_up) + eps_lv;
            dm_tot[f.left] += dm;
            dm_tot[f.right] -= dm;
            dh_tot[f.left] += dm * h_up;
            dh_tot[f.right] -= dm * h_up;
        }
        let mut bdry_m = 0.0;
        let mut bdry_h = 0.0;
        for &(idx, g_b, x_inf, t_soret) in bdry_terms {
            let soret = t_soret.map_or(0.0, |ts| g_b * delta_t * (ts - t_now[idx]));
            let flux =
                g_b * (theta * (x_inf - x_new[idx]) + (1.0 - theta) * (x_inf - x_old[idx])) + soret;
            let dm = dt_s * flux;
            let dh = dm * (self.thermo.water_enthalpy_janaf_j_kg(t_now[idx]) + eps_lv);
            dm_tot[idx] += dm;
            dh_tot[idx] += dh;
            bdry_m += dm;
            bdry_h += dh;
        }
        for ((cell, &dm), &dh) in cells.iter_mut().zip(&dm_tot).zip(&dh_tot) {
            cell.m_w = (cell.m_w + dm).max(0.0);
            cell.total_enthalpy_j += dh;
        }
        (bdry_m, bdry_h)
    }

    fn step_interior_multiphase_fluxes_3d(
        &self,
        cells: &mut [PorousCellState],
        deformations: &[DeformationTensor3d],
        dt_s: f64,
        bc: BoundaryCondition3d,
        explicit_vapor_diffusion: bool,
        cx: &Cx<'_>,
    ) -> Result<(f64, f64, usize), PorousError> {
        let faces = self.build_interior_faces(cells, deformations);
        if faces.is_empty() {
            return Ok((0.0, 0.0, 0));
        }
        let n = cells.len();
        let snaps = self.sample_cell_transport_3d(cells);
        let (dm_w_pg_faces, it_pg) =
            self.gas_driven_liquid_kg_3d(cells, &snaps, &faces, dt_s, cx)?;
        let (dm_w_dc_faces, it_dc) =
            self.implicit_liquid_diff_cap_3d(cells, &snaps, &faces, dt_s, cx)?;
        let (dm_w_exp_faces, face_drip_cell, it_exp) =
            self.implicit_expulsion_drip_3d(cells, deformations, &snaps, &faces, dt_s, bc, cx)?;
        let nf = faces.len();
        let mut dm_w = vec![0.0; nf];
        let mut dm_v = vec![0.0; nf];
        let mut dm_a = vec![0.0; nf];
        let mut dm_co2 = vec![0.0; nf];
        let mut dm_etoh_v = vec![0.0; nf];
        let mut dm_o = vec![0.0; nf];

        for (fi, f) in faces.iter().enumerate() {
            if fi % (4 * CANCEL_TILE_STRIDE) == 0 {
                cx.checkpoint()?;
            }
            let flux = self.compute_interior_face_flux_3d(
                &snaps,
                *f,
                dm_w_dc_faces[fi] + dm_w_pg_faces[fi] + dm_w_exp_faces[fi],
                explicit_vapor_diffusion,
                dt_s,
            );
            dm_w[fi] = flux[0];
            dm_v[fi] = flux[1];
            dm_a[fi] = flux[2];
            dm_co2[fi] = flux[3];
            dm_etoh_v[fi] = flux[4];
            dm_o[fi] = flux[5];
        }

        let m_w_before: Vec<f64> = cells.iter().map(|c| c.m_w).collect();

        limit_graph_transfers(&faces, &mut dm_w, &m_w_before);
        limit_graph_transfers(
            &faces,
            &mut dm_v,
            &cells.iter().map(|c| c.m_v).collect::<Vec<_>>(),
        );
        limit_graph_transfers(
            &faces,
            &mut dm_a,
            &cells.iter().map(|c| c.m_a).collect::<Vec<_>>(),
        );
        limit_graph_transfers(
            &faces,
            &mut dm_co2,
            &cells.iter().map(|c| c.m_co2).collect::<Vec<_>>(),
        );
        limit_graph_transfers(
            &faces,
            &mut dm_etoh_v,
            &cells.iter().map(|c| c.m_etoh_v).collect::<Vec<_>>(),
        );
        limit_graph_transfers(
            &faces,
            &mut dm_o,
            &cells.iter().map(|c| c.m_o).collect::<Vec<_>>(),
        );

        self.apply_graph_species_divergence(
            cells, &faces, &dm_w, &dm_v, &dm_a, &dm_co2, &dm_etoh_v, &dm_o,
        );

        let (mut drip_m, mut drip_h) = (0.0, 0.0);
        for i in 0..n {
            let raw_out_kg = face_drip_cell[i];
            if raw_out_kg > 0.0 && cells[i].m_w > 0.0 {
                let cap_out = if snaps[i].p_exp > 0.0 {
                    0.85 * cells[i].m_w
                } else {
                    (cells[i].m_w - m_w_before[i]).max(0.0)
                };
                let dm_out = raw_out_kg.min(cap_out);
                if dm_out > 0.0 {
                    cells[i].m_w = (cells[i].m_w - dm_out).max(0.0);
                    let dh = -dm_out * self.thermo.water_enthalpy_janaf_j_kg(cells[i].temperature_k);
                    cells[i].total_enthalpy_j += dh;
                    drip_m -= dm_out;
                    drip_h += dh;
                }
            }
        }
        Ok((drip_m, drip_h, it_pg + it_dc + it_exp))
    }

    /// Implicit Kirchhoff capillary suction + moisture-dependent bound-water diffusion solve,
    /// mirroring `PorousSolver1d::implicit_liquid_diff_cap_into`.
    fn implicit_liquid_diff_cap_3d(
        &self,
        cells: &[PorousCellState],
        snaps: &[CellTransport3d],
        faces: &[InteriorFace3d],
        dt_s: f64,
        cx: &Cx<'_>,
    ) -> Result<(Vec<f64>, usize), PorousError> {
        let n = cells.len();
        let nf = faces.len();
        let cap = &self.material().capillary;
        let k_w_perm = cap.intrinsic_permeability_m2 * cap.liquid_permeability_factor;
        let has_cap = k_w_perm > 0.0 && cap.van_genuchten_p0_pa > 0.0;
        let has_bw = cap.bound_water_diffusivity_m2_s > 0.0;
        if (!has_cap && !has_bw) || nf == 0 {
            return Ok((vec![0.0; nf], 0));
        }
        let rho_s = self.material().solid_density_kg_m3;
        let mut alpha_plus = vec![0.0; nf];
        let mut alpha_minus = vec![0.0; nf];
        let mut any_cond = false;
        for (fi, f) in faces.iter().enumerate() {
            let sl = snaps[f.left];
            let sr = snaps[f.right];
            let dist = (f.d_left_m + f.d_right_m).max(1.0e-12);
            let g_cap = if has_cap {
                let dsw = (sl.s_w - sr.s_w).abs();
                let dse = (sl.s_e - sr.s_e).abs();
                if dsw > 1.0e-12 && dse > 1.0e-12 {
                    let (s_lo, s_hi) = if sl.s_e <= sr.s_e {
                        (sl.s_e, sr.s_e)
                    } else {
                        (sr.s_e, sl.s_e)
                    };
                    let pc_of_se = |se: f64| -> f64 {
                        if se <= 1.0e-12 || se >= 1.0 - 1.0e-12 {
                            return 0.0;
                        }
                        let m_vg = 1.0 - 1.0 / cap.van_genuchten_n;
                        let inv_m = 1.0 / m_vg.max(1.0e-6);
                        let term = (pow(se, -inv_m) - 1.0).max(0.0);
                        cap.van_genuchten_p0_pa * pow(term, 1.0 / cap.van_genuchten_n)
                    };
                    let mid = 0.5 * (s_lo + s_hi);
                    let half = 0.5 * (s_hi - s_lo);
                    let gp = 0.577_350_269_189_625_8 * half;
                    let u1 = (mid - gp).max(1.0e-9);
                    let u2 = (mid + gp).max(1.0e-9);
                    let bdry_lo = if s_lo > 1.0e-9 {
                        s_lo * s_lo * s_lo * pc_of_se(s_lo)
                    } else {
                        0.0
                    };
                    let bdry_hi = s_hi * s_hi * s_hi * pc_of_se(s_hi);
                    let quad =
                        3.0 * half * (u1 * u1 * pc_of_se(u1) + u2 * u2 * pc_of_se(u2));
                    let dphi = (bdry_lo - bdry_hi + quad).max(0.0);
                    f.area_m2 * RHO_WATER_KG_M3 * (k_w_perm / MU_WATER_REF_PA_S) * (dphi / dsw)
                        / dist
                } else {
                    0.0
                }
            } else {
                0.0
            };
            let g_bw = if has_bw {
                let p_bw = cap.bound_water_moisture_exponent;
                let f_kirch = if p_bw == 0.0 {
                    1.0
                } else if (sl.s_e - sr.s_e).abs() < 1.0e-9 {
                    pow(0.5 * (sl.s_e + sr.s_e), p_bw)
                } else {
                    let pp1 = p_bw + 1.0;
                    ((pow(sl.s_e, pp1) - pow(sr.s_e, pp1)) / (pp1 * (sl.s_e - sr.s_e))).max(0.0)
                };
                let rho_s_f = 2.0 * sl.rho_s_bulk * sr.rho_s_bulk
                    / (sl.rho_s_bulk + sr.rho_s_bulk).max(1.0e-15);
                f.area_m2 * rho_s_f * cap.bound_water_diffusivity_m2_s * f_kirch / dist
            } else {
                0.0
            };
            let cap_l = (cells[f.left].porosity(rho_s) * cells[f.left].volume_m3 * RHO_WATER_KG_M3)
                .max(1.0e-15);
            let cap_r =
                (cells[f.right].porosity(rho_s) * cells[f.right].volume_m3 * RHO_WATER_KG_M3)
                    .max(1.0e-15);
            let m_dry_l = cells[f.left].total_dry_solid_kg().max(1.0e-15);
            let m_dry_r = cells[f.right].total_dry_solid_kg().max(1.0e-15);
            let ap = g_cap / cap_l + g_bw / m_dry_l;
            let am = g_cap / cap_r + g_bw / m_dry_r;
            alpha_plus[fi] = ap;
            alpha_minus[fi] = am;
            if ap > 0.0 || am > 0.0 {
                any_cond = true;
            }
        }
        if !any_cond {
            return Ok((vec![0.0; nf], 0));
        }
        let mut diag = vec![1.0; n];
        let mut edges = Vec::with_capacity(nf);
        for (fi, f) in faces.iter().enumerate() {
            let ap = dt_s * alpha_plus[fi];
            let am = dt_s * alpha_minus[fi];
            if ap > 0.0 || am > 0.0 {
                diag[f.left] += ap;
                diag[f.right] += am;
                edges.push((f.left, f.right, am, ap));
            }
        }
        let rhs: Vec<f64> = cells.iter().map(|c| c.m_w).collect();
        let (mw_new, iters) =
            self.solve_asymmetric_fgmres(&diag, &edges, &rhs, "liquid_diff_cap_3d", cx)?;
        let mut dm_w = Vec::with_capacity(nf);
        for (fi, f) in faces.iter().enumerate() {
            dm_w.push(dt_s * (alpha_plus[fi] * mw_new[f.left] - alpha_minus[fi] * mw_new[f.right]));
        }
        Ok((dm_w, iters))
    }

    /// Implicit Biot/Flory-Rehner expulsion conduit solve for interior liquid transfers and
    /// per-cell open-face drip outflow [kg], mirroring `PorousSolver1d::implicit_expulsion_drip_into`.
    #[allow(clippy::too_many_arguments)]
    fn implicit_expulsion_drip_3d(
        &self,
        cells: &[PorousCellState],
        deformations: &[DeformationTensor3d],
        snaps: &[CellTransport3d],
        faces: &[InteriorFace3d],
        dt_s: f64,
        bc: BoundaryCondition3d,
        cx: &Cx<'_>,
    ) -> Result<(Vec<f64>, Vec<f64>, usize), PorousError> {
        let n = cells.len();
        let nf = faces.len();
        let cap = &self.material().capillary;
        let scale = cap.expulsion_pressure_scale_pa;
        let k_w_perm = cap.intrinsic_permeability_m2 * cap.liquid_permeability_factor;
        if scale <= 0.0 || k_w_perm <= 0.0 || !snaps.iter().any(|s| s.p_exp > 0.0) {
            return Ok((vec![0.0; nf], vec![0.0; n], 0));
        }
        let min_gas_frac = self
            .material()
            .initial_gas_volume_fraction
            .clamp(GAS_SATURATION_FLOOR, 0.05);
        let exp_k_rw = |s: CellTransport3d| -> f64 { s.k_rw * (0.20 + 0.80 * s.s_e * s.s_e) };

        let mut tau_face = vec![0.0_f64; n];
        let mut any_open = false;
        self.for_each_boundary_face(cells, deformations, bc, |bf| {
            if matches!(bf.mode, FaceFluxMode::Convective { .. }) && bf.area_m2 > 0.0 {
                let d_face = bf.half_dx_m.max(1.0e-5);
                let tf = bf.area_m2
                    * RHO_WATER_KG_M3
                    * (exp_k_rw(snaps[bf.cell]) * k_w_perm / MU_WATER_REF_PA_S)
                    / d_face;
                if tf > 0.0 {
                    tau_face[bf.cell] += tf;
                    any_open = true;
                }
            }
        });
        if !any_open {
            return Ok((vec![0.0; nf], vec![0.0; n], 0));
        }

        let mut lam = Vec::with_capacity(nf);
        let mut edges = Vec::with_capacity(nf);
        let mut diag = tau_face.clone();
        for f in faces {
            let k_l = exp_k_rw(snaps[f.left]);
            let k_r = exp_k_rw(snaps[f.right]);
            let r_harm = f.d_left_m / k_l.max(1.0e-30) + f.d_right_m / k_r.max(1.0e-30);
            let tau = if r_harm.is_finite() && r_harm > 0.0 {
                f.area_m2 * RHO_WATER_KG_M3 * (k_w_perm / MU_WATER_REF_PA_S) / r_harm
            } else {
                0.0
            };
            lam.push(tau);
            if tau > 0.0 {
                diag[f.left] += tau;
                diag[f.right] += tau;
                edges.push((f.left, f.right, tau));
            }
        }
        let mut rhs = vec![0.0; n];
        for i in 0..n {
            let p0 = snaps[i].p_exp;
            if p0 > 0.0 {
                let v_eq = self
                    .cell_denaturation_target_volume_m3(i, &cells[i])
                    .max(1.0e-18);
                let c_exp = v_eq * (1.0 - min_gas_frac) * RHO_WATER_KG_M3 / (3.0 * scale);
                let cap_dt = c_exp / dt_s;
                diag[i] += cap_dt;
                rhs[i] = cap_dt * p0;
            }
            if diag[i] <= 0.0 {
                diag[i] = 1.0;
            }
        }
        let (p_new, iters) =
            self.solve_symmetric_fgmres(&diag, &edges, &rhs, "expulsion_drip_3d", cx)?;
        let mut dm_exp = Vec::with_capacity(nf);
        for (fi, f) in faces.iter().enumerate() {
            dm_exp.push(lam[fi] * (p_new[f.left] - p_new[f.right]) * dt_s);
        }
        let drip_cell: Vec<f64> = (0..n)
            .map(|i| (tau_face[i] * p_new[i] * dt_s).max(0.0))
            .collect();
        Ok((dm_exp, drip_cell, iters))
    }

    /// Implicit gas-pressure-driven liquid water transfer across interior faces [kg, left -> right],
    /// matching `PorousSolver1d::gas_driven_liquid_kg_into`.
    fn gas_driven_liquid_kg_3d(
        &self,
        cells: &[PorousCellState],
        snaps: &[CellTransport3d],
        faces: &[InteriorFace3d],
        dt_s: f64,
        cx: &Cx<'_>,
    ) -> Result<(Vec<f64>, usize), PorousError> {
        let n = cells.len();
        let nf = faces.len();
        let cap = &self.material().capillary;
        let k_w = cap.intrinsic_permeability_m2 * cap.liquid_permeability_factor;
        if k_w <= 0.0 || nf == 0 {
            return Ok((vec![0.0; nf], 0));
        }
        let eff_k_rw = |s: CellTransport3d| -> f64 { s.k_rw.min(s.s_e * s.s_e * s.s_e) };
        let mut lam = Vec::with_capacity(nf);
        let mut any_pos = false;
        for f in faces {
            let k_l = eff_k_rw(snaps[f.left]);
            let k_r = eff_k_rw(snaps[f.right]);
            let r_harm = f.d_left_m / k_l.max(1.0e-30) + f.d_right_m / k_r.max(1.0e-30);
            let l = if r_harm.is_finite() && r_harm > 0.0 {
                f.area_m2 * (k_w / MU_WATER_REF_PA_S) / r_harm
            } else {
                0.0
            };
            if l > 0.0 {
                any_pos = true;
            }
            lam.push(l);
        }
        if !any_pos {
            return Ok((vec![0.0; nf], 0));
        }
        let min_gas_frac = if self.material().ale.shrinkage_enabled {
            self.material()
                .initial_gas_volume_fraction
                .clamp(GAS_SATURATION_FLOOR, 0.05)
        } else {
            GAS_SATURATION_FLOOR
        };
        let rho_s = self.material().solid_density_kg_m3;
        let mut cap_cell = Vec::with_capacity(n);
        let mut cap_sum = 0.0;
        let mut cap_p_sum = 0.0;
        for (cell, snap) in cells.iter().zip(snaps) {
            let v_cond = cell.total_dry_solid_kg() / rho_s
                + cell.m_w / RHO_WATER_KG_M3
                + cell.m_etoh_l / RHO_ETOH_LIQ_KG_M3
                + cell.m_ice / RHO_ICE_KG_M3
                + cell.m_o / RHO_OIL_KG_M3;
            let v_floor = v_cond * min_gas_frac / (1.0 - min_gas_frac);
            let p0 = snap.p_g.max(1.0);
            let c_i = (snap.v_gas - v_floor).max(1.0e-6 * snap.v_gas) / p0 / dt_s;
            cap_cell.push(c_i);
            cap_sum += c_i;
            cap_p_sum += c_i * p0;
        }
        let p_ref = if cap_sum > 0.0 {
            cap_p_sum / cap_sum
        } else {
            0.0
        };
        let mut diag = cap_cell.clone();
        let mut edges = Vec::with_capacity(nf);
        for (fi, f) in faces.iter().enumerate() {
            let l = lam[fi];
            if l > 0.0 {
                diag[f.left] += l;
                diag[f.right] += l;
                edges.push((f.left, f.right, l));
            }
        }
        let mut rhs = vec![0.0; n];
        let mut any_rhs = false;
        for i in 0..n {
            if diag[i] > 0.0 {
                let p0 = snaps[i].p_g.max(1.0);
                let b = cap_cell[i] * (p0 - p_ref);
                if b != 0.0 {
                    any_rhs = true;
                }
                rhs[i] = b;
            } else {
                diag[i] = 1.0;
            }
        }
        if !any_rhs {
            return Ok((vec![0.0; nf], 0));
        }
        let (dp, iters) =
            self.solve_symmetric_fgmres(&diag, &edges, &rhs, "gas_driven_liquid_3d", cx)?;
        let mut dm_w_pg = Vec::with_capacity(nf);
        for (fi, f) in faces.iter().enumerate() {
            dm_w_pg.push(RHO_WATER_KG_M3 * lam[fi] * (dp[f.left] - dp[f.right]) * dt_s);
        }
        Ok((dm_w_pg, iters))
    }

    fn compute_interior_face_flux_3d(
        &self,
        snaps: &[CellTransport3d],
        f: InteriorFace3d,
        dm_w_total: f64,
        explicit_vapor_diffusion: bool,
        dt_s: f64,
    ) -> [f64; 6] {
        let cap = &self.material().capillary;
        let sl = snaps[f.left];
        let sr = snaps[f.right];
        let dist = (f.d_left_m + f.d_right_m).max(1.0e-12);
        let k_perm = cap.intrinsic_permeability_m2;

        let krg_f = 0.5 * (sl.k_rg + sr.k_rg);
        let rho_gf = 0.5 * (sl.rho_g + sr.rho_g);
        let q_g_darcy =
            -f.area_m2 * rho_gf * (krg_f * k_perm / MU_GAS_REF_PA_S) * (sr.p_g - sl.p_g) / dist;
        let up = if q_g_darcy >= 0.0 { sl } else { sr };
        let p_avg = (0.5 * (sl.p_g + sr.p_g)).max(1.0);
        let v_g_eff = (sl.v_gas * sr.v_gas) / (sl.v_gas + sr.v_gas).max(1.0e-30);
        let dm_g_eq = rho_gf * v_g_eff * (sl.p_g - sr.p_g) / p_avg;
        let dm_g_lim = 0.40 * dm_g_eq.abs();
        let dm_g_darcy = (dt_s * q_g_darcy).clamp(-dm_g_lim, dm_g_lim);

        let phi_sg_f = 0.5 * (sl.phi_sg + sr.phi_sg);
        let diff_base = f.area_m2 * phi_sg_f * cap.gas_tortuosity * rho_gf / dist;
        let j_v = -diff_base * D_VAPOR_AIR_REF_M2_S * (sr.y_v - sl.y_v);
        let j_co2 = -diff_base * D_CO2_AIR_REF_M2_S * (sr.y_co2 - sl.y_co2);
        let j_etoh = -diff_base * D_ETOH_AIR_REF_M2_S * (sr.y_etoh - sl.y_etoh);
        let m_g_eff = (sl.m_gas * sr.m_gas) / (sl.m_gas + sr.m_gas).max(1.0e-30);
        let lim_jv = 0.40 * m_g_eff * (sl.y_v - sr.y_v).abs();
        let lim_jco2 = 0.40 * m_g_eff * (sl.y_co2 - sr.y_co2).abs();
        let lim_jetoh = 0.40 * m_g_eff * (sl.y_etoh - sr.y_etoh).abs();
        let dm_j_v = if explicit_vapor_diffusion {
            (dt_s * j_v).clamp(-lim_jv, lim_jv)
        } else {
            0.0
        };
        let dm_j_co2 = (dt_s * j_co2).clamp(-lim_jco2, lim_jco2);
        let dm_j_etoh = (dt_s * j_etoh).clamp(-lim_jetoh, lim_jetoh);
        let dm_j_air = -(dm_j_v + dm_j_co2 + dm_j_etoh);
        let y_a_up = (1.0 - up.y_v - up.y_co2 - up.y_etoh).clamp(0.0, 1.0);
        let kro_f = 0.5 * (sl.s_o + sr.s_o);
        let dm_o = -dt_s
            * f.area_m2
            * RHO_OIL_KG_M3
            * (kro_f * k_perm / MU_OIL_REF_PA_S)
            * (sr.p_g - sl.p_g)
            / dist;
        [
            dm_w_total,
            dm_g_darcy * up.y_v + dm_j_v,
            dm_g_darcy * y_a_up + dm_j_air,
            dm_g_darcy * up.y_co2 + dm_j_co2,
            dm_g_darcy * up.y_etoh + dm_j_etoh,
            dm_o,
        ]
    }

    fn sample_cell_transport_3d(&self, cells: &[PorousCellState]) -> Vec<CellTransport3d> {
        let rho_s = self.material().solid_density_kg_m3;
        let cap = &self.material().capillary;
        cells
            .iter()
            .enumerate()
            .map(|(idx, c)| {
                let phi = c.porosity(rho_s);
                let (s_w, s_ice, s_o, s_g) = c.saturations(rho_s);
                let (s_e, _, k_rw, k_rg) = cap.evaluate_four_phase(s_w, s_ice, s_o, s_g);
                let (p_g, _, _, _) = c.gas_pressures_pa(rho_s);
                let p_exp = self.cell_expulsion_pressure_pa(idx, c);
                let m_gas = (c.m_v + c.m_a + c.m_co2 + c.m_etoh_v).max(1.0e-18);
                let v_gas = (phi * s_g * c.volume_m3).max(1.0e-18);
                CellTransport3d {
                    s_w,
                    s_e,
                    p_g,
                    p_exp,
                    k_rw,
                    k_rg,
                    s_o,
                    phi_sg: phi * s_g,
                    v_gas,
                    m_gas,
                    rho_g: m_gas / v_gas,
                    y_v: c.m_v / m_gas,
                    y_co2: c.m_co2 / m_gas,
                    y_etoh: c.m_etoh_v / m_gas,
                    rho_s_bulk: c.total_dry_solid_kg() / c.volume_m3,
                }
            })
            .collect()
    }

    /// Coupled implicit M-matrix solve for interior Fickian water-vapor diffusion,
    /// Clausius-Clapeyron-damped local water phase change, and open-face convective vapor
    /// exchange + condensate film runoff, mirroring `PorousSolver1d::step_implicit_vapor_and_evaporation`.
    #[allow(clippy::too_many_lines)]
    fn step_implicit_vapor_and_evaporation_3d(
        &self,
        cells: &mut [PorousCellState],
        deformations: &[DeformationTensor3d],
        dt_s: f64,
        bc: BoundaryCondition3d,
        cx: &Cx<'_>,
    ) -> Result<(f64, f64, usize, Vec<Option<(f64, f64)>>), PorousError> {
        let n = cells.len();
        let rho_s = self.material().solid_density_kg_m3;
        let cap = &self.material().capillary;
        let k_evap = cap.evaporation_rate_coeff_per_s;
        let int_faces = self.build_interior_faces(cells, deformations);

        let mut g_int = Vec::with_capacity(int_faces.len());
        for f in &int_faces {
            let phi_l = cells[f.left].porosity(rho_s);
            let phi_r = cells[f.right].porosity(rho_s);
            let (sw_l, sice_l, so_l, sg_l) = cells[f.left].saturations(rho_s);
            let (sw_r, sice_r, so_r, sg_r) = cells[f.right].saturations(rho_s);
            let (se_l, _, _, _) = cap.evaluate_four_phase(sw_l, sice_l, so_l, sg_l);
            let (se_r, _, _, _) = cap.evaluate_four_phase(sw_r, sice_r, so_r, sg_r);
            let t_f =
                0.5 * (cells[f.left].temperature_k + cells[f.right].temperature_k).max(150.0);
            let half_res = |d: f64, phi_s: f64, sg_s: f64, se_s: f64, sg_other: f64| -> f64 {
                let m_self = phi_s * (sg_s * sg_s) * cap.gas_tortuosity * D_VAPOR_AIR_REF_M2_S;
                let r_bulk = if m_self > 1.0e-30 {
                    d / m_self
                } else {
                    f64::INFINITY
                };
                let perc_other = ((sg_other - 0.15).max(0.0) / 0.35).min(1.0);
                if perc_other > 0.0 && se_s > 0.0 {
                    let m_open = (phi_s
                        * (sg_other * sg_other)
                        * cap.gas_tortuosity
                        * D_VAPOR_AIR_REF_M2_S)
                        .max(m_self);
                    let r_front = if m_open > 1.0e-30 {
                        (1.0 - se_s) * d / m_open
                    } else {
                        f64::INFINITY
                    };
                    (1.0 - perc_other) * r_bulk + perc_other * r_bulk.min(r_front)
                } else {
                    r_bulk
                }
            };
            let r_tot = half_res(f.d_left_m, phi_l, sg_l, se_l, sg_r)
                + half_res(f.d_right_m, phi_r, sg_r, se_r, sg_l);
            let g_v = if r_tot.is_finite() && r_tot > 0.0 {
                f.area_m2 * (MOLAR_MASS_H2O_KG_MOL / (UNIVERSAL_GAS_CONSTANT_J_MOL_K * t_f))
                    / r_tot
            } else {
                0.0
            };
            g_int.push(g_v);
        }

        struct OpenFace3d {
            face_idx: usize,
            cell: usize,
            area_m2: f64,
            g_orig: f64,
            g_active: f64,
            p_amb: f64,
            t_amb: f64,
            max_cond: f64,
            condensing_film: bool,
            raw_cond_kg: f64,
        }
        let mut open_faces: Vec<OpenFace3d> = Vec::new();
        let mut n_bfaces = 0_usize;
        let mut cell_open_g = vec![0.0_f64; n];
        self.for_each_boundary_face(cells, deformations, bc, |bf| {
            let fi = n_bfaces;
            n_bfaces += 1;
            if let FaceFluxMode::Convective {
                h_mass_m_s,
                t_ambient_k,
                p_vapor_ambient_pa,
                ..
            } = bf.mode
                && h_mass_m_s > 0.0
                && bf.area_m2 > 0.0
            {
                let t_film = 0.5 * (cells[bf.cell].temperature_k + t_ambient_k).max(150.0);
                let gf = bf.area_m2 * h_mass_m_s * MOLAR_MASS_H2O_KG_MOL
                    / (UNIVERSAL_GAS_CONSTANT_J_MOL_K * t_film);
                let phi = cells[bf.cell].porosity(rho_s);
                let (_, _, _, s_g) = cells[bf.cell].saturations(rho_s);
                let max_cond = (0.25
                    * phi
                    * (s_g - GAS_SATURATION_FLOOR).max(0.0)
                    * cells[bf.cell].volume_m3
                    * RHO_WATER_KG_M3)
                    .max(0.0);
                cell_open_g[bf.cell] += gf;
                // Vapour leaving crosses a dried crust, here read in the face's own cell; steam
                // condensing on the outside does not.
                let g_out = self.material().capillary.dried_crust.map_or(gf, |crust| {
                    let skin_m = (2.0 * bf.half_dx_m).min(crust.thickness_m);
                    let dried_m = skin_m * self.thermo.share_of_water_lost(&cells[bf.cell]);
                    crust.behind_film(gf, bf.area_m2, dried_m, t_film)
                });
                open_faces.push(OpenFace3d {
                    face_idx: fi,
                    cell: bf.cell,
                    area_m2: bf.area_m2,
                    g_orig: gf,
                    g_active: g_out,
                    p_amb: p_vapor_ambient_pa,
                    t_amb: t_ambient_k,
                    max_cond,
                    condensing_film: false,
                    raw_cond_kg: 0.0,
                });
            }
        });

        let mut c_gas = Vec::with_capacity(n);
        let mut p0 = Vec::with_capacity(n);
        let mut p_v_eq = Vec::with_capacity(n);
        let mut g_evap_eff = Vec::with_capacity(n);
        let mut g_cond_cap = Vec::with_capacity(n);
        let mut max_evap_kg = Vec::with_capacity(n);
        let mut fixed_evap_rate = vec![f64::NAN; n];

        for (i, cell) in cells.iter().enumerate() {
            let phi = cell.porosity(rho_s);
            let (_, _, _, s_g) = cell.saturations(rho_s);
            let v_gas = (phi * s_g * cell.volume_m3).max(1.0e-18);
            let t_k = cell.temperature_k.max(150.0);
            let rt = UNIVERSAL_GAS_CONSTANT_J_MOL_K * t_k;
            let c_v = (v_gas * MOLAR_MASS_H2O_KG_MOL / rt).max(1.0e-30);
            let p_v0 = cell.m_v / c_v;
            let aw = self.thermo.cell_water_activity(cell);
            let p_eq = aw * saturation_vapor_pressure_water_pa(t_k);
            let g_pore = if k_evap > 0.0 {
                (k_evap * c_v) / (1.0 + dt_s * k_evap)
            } else {
                0.0
            };
            let g_evap = if k_evap > 0.0 && cell.m_w > 0.0 {
                let p_atm = self.material().ambient_pressure_pa.max(1.0);
                let sub_boil = ((p_atm - p_eq) / (0.05 * p_atm)).clamp(0.0, 1.0);
                let g_pore_evap =
                    sub_boil * k_evap * (phi * cell.volume_m3 * MOLAR_MASS_H2O_KG_MOL / rt);
                let g_raw = g_pore.max(g_pore_evap) + sub_boil * 50.0 * cell_open_g[i];
                let h_fg = (self.thermo.vapor_enthalpy_janaf_j_kg(t_k)
                    - self.thermo.water_enthalpy_janaf_j_kg(t_k))
                .max(2.0e6);
                let c_cell = self.thermo.cell_heat_capacity_j_k(cell, t_k).max(1.0e-12);
                let k_th = self.thermo.cell_thermal_conductivity_w_m_k(cell, t_k);
                let rho_cp = (c_cell / cell.volume_m3.max(1.0e-18)).max(1.0e5);
                let l_th = sqrt((k_th / rho_cp * dt_s).max(1.0e-12));
                let dims = self.cell_dims(i, cell, &deformations[i]);
                let a_mid = (cell.volume_m3 / dims[2].max(1.0e-12)).max(dims[0] * dims[1]);
                let c_eff = c_cell.max(rho_cp * a_mid * l_th);
                let dp_dt = p_eq * (MOLAR_MASS_H2O_KG_MOL * h_fg) / (rt * t_k);
                let x_w = cell.dry_basis_water();
                let dx_probe = (0.05 * x_w).max(1.0e-4);
                let mut probe = *cell;
                let m_dry = cell.total_dry_solid_kg().max(1.0e-15);
                probe.m_w = (x_w + dx_probe) * m_dry;
                let aw_hi = self.thermo.cell_water_activity(&probe);
                let daw_dx = ((aw_hi - aw) / dx_probe).max(0.0);
                let dp_dmw = saturation_vapor_pressure_water_pa(t_k) * daw_dx / m_dry;
                g_raw / (1.0 + dt_s * g_raw * ((h_fg / c_eff) * dp_dt + dp_dmw))
            } else {
                0.0
            };
            c_gas.push(c_v);
            p0.push(p_v0);
            p_v_eq.push(p_eq);
            g_evap_eff.push(g_evap);
            g_cond_cap.push(g_pore);
            max_evap_kg.push(0.85 * cell.m_w);
        }

        let mut edges = Vec::with_capacity(int_faces.len());
        let mut int_diag = vec![0.0_f64; n];
        for (f, &g) in int_faces.iter().zip(&g_int) {
            if g > 0.0 {
                int_diag[f.left] += g;
                int_diag[f.right] += g;
                edges.push((f.left, f.right, g));
            }
        }

        let mut p_v_new = p0.clone();
        let mut total_iters = 0_usize;
        for _iter in 0..6 {
            let mut diag = vec![0.0_f64; n];
            let mut rhs = vec![0.0_f64; n];
            for i in 0..n {
                let c_dt = c_gas[i] / dt_s;
                let (ge, ge_rhs) = if fixed_evap_rate[i].is_nan() {
                    (g_evap_eff[i], g_evap_eff[i] * p_v_eq[i])
                } else {
                    (0.0, fixed_evap_rate[i])
                };
                diag[i] = (c_dt + int_diag[i] + ge).max(f64::MIN_POSITIVE);
                rhs[i] = c_dt * p0[i] + ge_rhs;
            }
            for of in &open_faces {
                if of.g_active > 0.0 {
                    diag[of.cell] += of.g_active;
                    rhs[of.cell] += of.g_active * of.p_amb;
                }
            }
            let (sol, iters) =
                self.solve_symmetric_fgmres(&diag, &edges, &rhs, "implicit_vapor_3d", cx)?;
            total_iters += iters;
            p_v_new = sol;

            let mut changed = false;
            for i in 0..n {
                if fixed_evap_rate[i].is_nan() && g_evap_eff[i] > 0.0 {
                    let dm_evap = dt_s * g_evap_eff[i] * (p_v_eq[i] - p_v_new[i]);
                    if dm_evap > max_evap_kg[i] {
                        fixed_evap_rate[i] = max_evap_kg[i] / dt_s;
                        changed = true;
                    } else if dm_evap < 0.0 && g_evap_eff[i] > g_cond_cap[i] {
                        g_evap_eff[i] = g_cond_cap[i];
                        changed = true;
                    }
                }
            }
            for of in &mut open_faces {
                if of.g_active > 0.0 {
                    let dm_in = dt_s * of.g_active * (of.p_amb - p_v_new[of.cell]);
                    if dm_in > 0.0 {
                        let raw_cond = dt_s * of.g_orig * (of.p_amb - p_v_eq[of.cell]).max(0.0);
                        of.condensing_film = true;
                        of.raw_cond_kg = raw_cond.max(dm_in);
                        of.g_active = 0.0;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        let temps: Vec<f64> = cells.iter().map(|c| c.temperature_k).collect();
        for (f, &g) in int_faces.iter().zip(&g_int) {
            if g <= 0.0 {
                continue;
            }
            let dm = dt_s * g * (p_v_new[f.left] - p_v_new[f.right]);
            let h_up = if dm >= 0.0 {
                self.thermo.vapor_enthalpy_janaf_j_kg(temps[f.left])
            } else {
                self.thermo.vapor_enthalpy_janaf_j_kg(temps[f.right])
            };
            cells[f.left].m_v -= dm;
            cells[f.right].m_v += dm;
            cells[f.left].total_enthalpy_j -= dm * h_up;
            cells[f.right].total_enthalpy_j += dm * h_up;
        }

        for i in 0..n {
            let dm_evap = if fixed_evap_rate[i].is_nan() {
                dt_s * g_evap_eff[i] * (p_v_eq[i] - p_v_new[i])
            } else {
                fixed_evap_rate[i] * dt_s
            };
            let dm_clamped = dm_evap.clamp(-cells[i].m_v.max(0.0), cells[i].m_w);
            cells[i].m_w = (cells[i].m_w - dm_clamped).max(0.0);
            cells[i].m_v = (cells[i].m_v + dm_clamped).max(0.0);
        }

        let (mut bdry_m, mut bdry_h) = (0.0, 0.0);
        let mut films = vec![None; n_bfaces];
        for of in &open_faces {
            if of.condensing_film {
                let raw_dm_v = of.raw_cond_kg;
                let dm_v = raw_dm_v.min(of.max_cond);
                films[of.face_idx] = self.thermo.condensate_film(
                    &cells[of.cell],
                    (raw_dm_v - dm_v).max(0.0),
                    of.area_m2,
                    dt_s,
                    of.t_amb,
                    of.p_amb,
                );
                cells[of.cell].m_w += dm_v;
                let dh = dm_v * self.thermo.vapor_enthalpy_janaf_j_kg(of.t_amb);
                cells[of.cell].total_enthalpy_j += dh;
                bdry_m += dm_v;
                bdry_h += dh;
            } else if of.g_active > 0.0 {
                let dm_in = dt_s * of.g_active * (of.p_amb - p_v_new[of.cell]);
                if dm_in < 0.0 {
                    let take_v = (-dm_in).min(cells[of.cell].m_v);
                    cells[of.cell].m_v = (cells[of.cell].m_v - take_v).max(0.0);
                    let take_w = ((-dm_in) - take_v).min(cells[of.cell].m_w);
                    cells[of.cell].m_w = (cells[of.cell].m_w - take_w).max(0.0);
                    let actual_in = -(take_v + take_w);
                    let dh =
                        actual_in * self.thermo.vapor_enthalpy_janaf_j_kg(cells[of.cell].temperature_k);
                    cells[of.cell].total_enthalpy_j += dh;
                    bdry_m += actual_in;
                    bdry_h += dh;
                }
            }
        }
        for cell in cells.iter_mut() {
            if cell.m_v < 0.0 && cell.m_v > -1.0e-18 {
                cell.m_v = 0.0;
            }
        }
        Ok((bdry_m, bdry_h, total_iters, films))
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_graph_species_divergence(
        &self,
        cells: &mut [PorousCellState],
        faces: &[InteriorFace3d],
        dm_w: &[f64],
        dm_v: &[f64],
        dm_a: &[f64],
        dm_co2: &[f64],
        dm_etoh_v: &[f64],
        dm_o: &[f64],
    ) {
        let temps: Vec<f64> = cells.iter().map(|c| c.temperature_k).collect();
        for (fi, f) in faces.iter().enumerate() {
            let t_l = temps[f.left];
            let t_r = temps[f.right];
            let u = f.left;
            let v = f.right;
            apply_pair_transfer(
                dm_w[fi],
                self.thermo.water_enthalpy_janaf_j_kg(t_l),
                self.thermo.water_enthalpy_janaf_j_kg(t_r),
                cells,
                u,
                v,
                |c| &mut c.m_w,
            );
            apply_pair_transfer(
                dm_v[fi],
                self.thermo.vapor_enthalpy_janaf_j_kg(t_l),
                self.thermo.vapor_enthalpy_janaf_j_kg(t_r),
                cells,
                u,
                v,
                |c| &mut c.m_v,
            );
            apply_pair_transfer(
                dm_a[fi],
                CP_DRY_AIR_J_KG_K * (t_l - JANAF_REFERENCE_TEMPERATURE_K),
                CP_DRY_AIR_J_KG_K * (t_r - JANAF_REFERENCE_TEMPERATURE_K),
                cells,
                u,
                v,
                |c| &mut c.m_a,
            );
            apply_pair_transfer(
                dm_co2[fi],
                CO2_GAS_FORMATION_ENTHALPY_298K_J_KG
                    + CP_CO2_J_KG_K * (t_l - JANAF_REFERENCE_TEMPERATURE_K),
                CO2_GAS_FORMATION_ENTHALPY_298K_J_KG
                    + CP_CO2_J_KG_K * (t_r - JANAF_REFERENCE_TEMPERATURE_K),
                cells,
                u,
                v,
                |c| &mut c.m_co2,
            );
            apply_pair_transfer(
                dm_etoh_v[fi],
                ETOH_VAPOR_FORMATION_ENTHALPY_298K_J_KG
                    + CP_ETOH_VAP_J_KG_K * (t_l - JANAF_REFERENCE_TEMPERATURE_K),
                ETOH_VAPOR_FORMATION_ENTHALPY_298K_J_KG
                    + CP_ETOH_VAP_J_KG_K * (t_r - JANAF_REFERENCE_TEMPERATURE_K),
                cells,
                u,
                v,
                |c| &mut c.m_etoh_v,
            );
            apply_pair_transfer(
                dm_o[fi],
                OIL_FORMATION_ENTHALPY_298K_J_KG
                    + CP_OIL_J_KG_K * (t_l - JANAF_REFERENCE_TEMPERATURE_K),
                OIL_FORMATION_ENTHALPY_298K_J_KG
                    + CP_OIL_J_KG_K * (t_r - JANAF_REFERENCE_TEMPERATURE_K),
                cells,
                u,
                v,
                |c| &mut c.m_o,
            );
        }
    }

    /// Mass across the open faces, as the 1D solver's. Returns the mass and stream enthalpy in,
    /// and each boundary face's condensate film (in [`Self::for_each_boundary_face`] order) for
    /// the conduction solve.
    fn step_convective_boundaries_3d(
        &self,
        cells: &mut [PorousCellState],
        deformations: &[DeformationTensor3d],
        dt_s: f64,
        bc: BoundaryCondition3d,
        do_water_vapor_exchange: bool,
    ) -> (f64, f64, Vec<Option<(f64, f64)>>) {
        let mut faces = Vec::new();
        let mut n_faces = 0_usize;
        self.for_each_boundary_face(cells, deformations, bc, |bf| {
            if matches!(bf.mode, FaceFluxMode::Convective { .. }) && bf.area_m2 > 0.0 {
                faces.push((n_faces, bf));
            }
            n_faces += 1;
        });
        let mut films = vec![None; n_faces];
        let mut tot_m = 0.0;
        let mut tot_h = 0.0;
        for (face, bf) in faces {
            if let FaceFluxMode::Convective {
                h_mass_m_s,
                t_ambient_k,
                p_vapor_ambient_pa,
                p_ambient_pa,
                surface_oil_film,
                oil_transfer_conductance_m_per_pa_s,
                ..
            } = bf.mode
            {
                let (m, h, film) = self.apply_convective_face_mass_3d(
                    &mut cells[bf.cell],
                    bf.area_m2,
                    bf.half_dx_m,
                    dt_s,
                    h_mass_m_s,
                    t_ambient_k,
                    p_vapor_ambient_pa,
                    p_ambient_pa,
                    surface_oil_film,
                    oil_transfer_conductance_m_per_pa_s,
                    do_water_vapor_exchange,
                );
                tot_m += m;
                tot_h += h;
                films[face] = film;
            }
        }
        (tot_m, tot_h, films)
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_convective_face_mass_3d(
        &self,
        cell: &mut PorousCellState,
        area_m2: f64,
        half_dx_m: f64,
        dt_s: f64,
        h_mass_m_s: f64,
        t_ambient_k: f64,
        p_vapor_ambient_pa: f64,
        p_ambient_pa: f64,
        surface_oil_film: bool,
        oil_conductance_m_per_pa_s: f64,
        do_water_vapor_exchange: bool,
    ) -> (f64, f64, Option<(f64, f64)>) {
        let mut dm_sum = 0.0;
        let mut dh_sum = 0.0;
        let mut film = None;

        if h_mass_m_s > 0.0 {
            let (dm_v, dh_v, f) = self.apply_face_vapor_convection_3d(
                cell,
                area_m2,
                dt_s,
                h_mass_m_s,
                t_ambient_k,
                p_vapor_ambient_pa,
                do_water_vapor_exchange,
            );
            dm_sum += dm_v;
            dh_sum += dh_v;
            film = f;
        }
        let allow_air_inflow = !surface_oil_film && h_mass_m_s > 0.0;
        if h_mass_m_s > 0.0 || surface_oil_film {
            let (dm_vent, dh_vent) = self.apply_face_gas_venting_3d(
                cell,
                area_m2,
                half_dx_m,
                dt_s,
                t_ambient_k,
                p_vapor_ambient_pa,
                p_ambient_pa,
                allow_air_inflow,
            );
            dm_sum += dm_vent;
            dh_sum += dh_vent;
        }

        if surface_oil_film && oil_conductance_m_per_pa_s > 0.0 {
            let (dm_o, dh_o) = self.apply_face_oil_imbibition_3d(
                cell,
                area_m2,
                dt_s,
                p_ambient_pa,
                t_ambient_k,
                oil_conductance_m_per_pa_s,
            );
            dm_sum += dm_o;
            dh_sum += dh_o;
        }
        (dm_sum, dh_sum, film)
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_face_vapor_convection_3d(
        &self,
        cell: &mut PorousCellState,
        area_m2: f64,
        dt_s: f64,
        h_mass_m_s: f64,
        t_ambient_k: f64,
        p_vapor_ambient_pa: f64,
        do_water_vapor_exchange: bool,
    ) -> (f64, f64, Option<(f64, f64)>) {
        let rho_s = self.material().solid_density_kg_m3;
        let (_, _, p_co2, p_etoh) = cell.gas_pressures_pa(rho_s);
        let t_film = 0.5 * (cell.temperature_k + t_ambient_k);
        let rt = UNIVERSAL_GAS_CONSTANT_J_MOL_K * t_film;

        let mut dm_sum = 0.0;
        let mut dh_sum = 0.0;
        let mut film = None;
        if do_water_vapor_exchange {
            let aw = self.thermo.cell_water_activity(cell);
            let p_v_surf = aw * saturation_vapor_pressure_water_pa(cell.temperature_k);
            let raw_dm_v = dt_s
                * area_m2
                * h_mass_m_s
                * (p_vapor_ambient_pa - p_v_surf)
                * MOLAR_MASS_H2O_KG_MOL
                / rt;
            let max_out = 0.85 * (cell.m_v + cell.m_w);
            let phi = cell.porosity(rho_s);
            let (_, _, _, s_g) = cell.saturations(rho_s);
            let max_cond = (0.25
                * phi
                * (s_g - GAS_SATURATION_FLOOR).max(0.0)
                * cell.volume_m3
                * RHO_WATER_KG_M3)
                .max(0.0);
            let dm_v = raw_dm_v.clamp(-max_out, max_cond);
            film = self.thermo.condensate_film(
                cell,
                raw_dm_v - dm_v.max(0.0),
                area_m2,
                dt_s,
                t_ambient_k,
                p_vapor_ambient_pa,
            );
            if dm_v >= 0.0 {
                cell.m_w += dm_v;
            } else {
                let take_v = (-dm_v).min(cell.m_v);
                cell.m_v -= take_v;
                let take_w = ((-dm_v) - take_v).min(cell.m_w);
                cell.m_w -= take_w;
            }
            let h_v = if dm_v >= 0.0 {
                self.thermo.vapor_enthalpy_janaf_j_kg(t_ambient_k)
            } else {
                self.thermo.vapor_enthalpy_janaf_j_kg(cell.temperature_k)
            };
            cell.total_enthalpy_j += dm_v * h_v;
            dm_sum += dm_v;
            dh_sum += dm_v * h_v;
        }

        if cell.m_etoh_v > 0.0 && p_etoh > 0.0 {
            let dm_e = (-dt_s * area_m2 * h_mass_m_s * p_etoh * MOLAR_MASS_ETOH_KG_MOL / rt)
                .max(-0.9 * cell.m_etoh_v);
            cell.m_etoh_v += dm_e;
            let h_e = ETOH_VAPOR_FORMATION_ENTHALPY_298K_J_KG
                + CP_ETOH_VAP_J_KG_K * (cell.temperature_k - JANAF_REFERENCE_TEMPERATURE_K);
            cell.total_enthalpy_j += dm_e * h_e;
            dm_sum += dm_e;
            dh_sum += dm_e * h_e;
        }
        if cell.m_co2 > 0.0 && p_co2 > 40.0 {
            let dm_c =
                (-dt_s * area_m2 * (0.25 * h_mass_m_s) * (p_co2 - 40.0) * MOLAR_MASS_CO2_KG_MOL
                    / rt)
                    .max(-0.5 * cell.m_co2);
            cell.m_co2 += dm_c;
            let h_c = CO2_GAS_FORMATION_ENTHALPY_298K_J_KG
                + CP_CO2_J_KG_K * (cell.temperature_k - JANAF_REFERENCE_TEMPERATURE_K);
            cell.total_enthalpy_j += dm_c * h_c;
            dm_sum += dm_c;
            dh_sum += dm_c * h_c;
        }
        (dm_sum, dh_sum, film)
    }

    fn apply_face_oil_imbibition_3d(
        &self,
        cell: &mut PorousCellState,
        area_m2: f64,
        dt_s: f64,
        p_ambient_pa: f64,
        t_ambient_k: f64,
        oil_conductance_m_per_pa_s: f64,
    ) -> (f64, f64) {
        let rho_s = self.material().solid_density_kg_m3;
        let (p_g_now, _, _, _) = cell.gas_pressures_pa(rho_s);
        let (_, _, _, s_g) = cell.saturations(rho_s);
        let open_gas = (s_g - 2.0 * GAS_SATURATION_FLOOR).max(0.0);
        let phi = cell.porosity(rho_s);
        let dp_suction =
            (p_ambient_pa + self.material().capillary.oil_capillary_pressure_pa - p_g_now).max(0.0);
        if dp_suction <= 0.0 || open_gas <= 0.0 {
            return (0.0, 0.0);
        }
        let raw_o = dt_s
            * area_m2
            * RHO_OIL_KG_M3
            * oil_conductance_m_per_pa_s
            * (open_gas * open_gas)
            * dp_suction;
        let max_o = 0.85 * phi * open_gas * cell.volume_m3 * RHO_OIL_KG_M3;
        let dm_o = raw_o.min(max_o.max(0.0));
        cell.m_o += dm_o;
        let h_o = OIL_FORMATION_ENTHALPY_298K_J_KG
            + CP_OIL_J_KG_K * (t_ambient_k - JANAF_REFERENCE_TEMPERATURE_K);
        cell.total_enthalpy_j += dm_o * h_o;
        (dm_o, dm_o * h_o)
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_face_gas_venting_3d(
        &self,
        cell: &mut PorousCellState,
        area_m2: f64,
        half_dx_m: f64,
        dt_s: f64,
        t_ambient_k: f64,
        p_vapor_ambient_pa: f64,
        p_ambient_pa: f64,
        allow_air_inflow: bool,
    ) -> (f64, f64) {
        let cap = &self.material().capillary;
        if cap.intrinsic_permeability_m2 <= 0.0 {
            return (0.0, 0.0);
        }
        let rho_s = self.material().solid_density_kg_m3;
        let phi = cell.porosity(rho_s);
        let (s_w, s_ice, s_o, s_g) = cell.saturations(rho_s);
        let (_, _, _, k_rg) = cap.evaluate_four_phase(s_w, s_ice, s_o, s_g);
        let k_rg_surf = k_rg.max(0.25 * s_g);
        let g_vol = area_m2 * (k_rg_surf * cap.intrinsic_permeability_m2 / MU_GAS_REF_PA_S)
            / half_dx_m.max(1.0e-4);
        let mut dm_sum = 0.0;
        let mut dh_sum = 0.0;

        let (p_g, _, _, _) = cell.gas_pressures_pa(rho_s);
        let m_gas = cell.m_v + cell.m_a + cell.m_co2 + cell.m_etoh_v;
        if p_g > p_ambient_pa && m_gas > 1.0e-18 {
            let v_gas = (phi * s_g * cell.volume_m3).max(1.0e-18);
            let rho_g = m_gas / v_gas;
            let raw_out = dt_s * rho_g * g_vol * (p_g - p_ambient_pa);
            let dm_out = raw_out
                .min(((p_g - p_ambient_pa) / p_g) * m_gas)
                .min(0.95 * m_gas);
            let frac = dm_out / m_gas;
            let dv = frac * cell.m_v;
            let da = frac * cell.m_a;
            let dc = frac * cell.m_co2;
            let de = frac * cell.m_etoh_v;
            cell.m_v = (cell.m_v - dv).max(0.0);
            cell.m_a = (cell.m_a - da).max(0.0);
            cell.m_co2 = (cell.m_co2 - dc).max(0.0);
            cell.m_etoh_v = (cell.m_etoh_v - de).max(0.0);
            let dt_ref = cell.temperature_k - JANAF_REFERENCE_TEMPERATURE_K;
            let dh = -(dv * self.thermo.vapor_enthalpy_janaf_j_kg(cell.temperature_k)
                + da * (CP_DRY_AIR_J_KG_K * dt_ref)
                + dc * (CO2_GAS_FORMATION_ENTHALPY_298K_J_KG + CP_CO2_J_KG_K * dt_ref)
                + de * (ETOH_VAPOR_FORMATION_ENTHALPY_298K_J_KG + CP_ETOH_VAP_J_KG_K * dt_ref));
            cell.total_enthalpy_j += dh;
            dm_sum -= dm_out;
            dh_sum += dh;
        } else if allow_air_inflow && p_g < p_ambient_pa && p_ambient_pa > 0.0 {
            let v_gas = (phi * s_g * cell.volume_m3).max(1.0e-18);
            let p_v_amb = p_vapor_ambient_pa.clamp(0.0, p_ambient_pa);
            let p_a_amb = (p_ambient_pa - p_v_amb).max(0.0);
            let rt_amb = UNIVERSAL_GAS_CONSTANT_J_MOL_K * t_ambient_k.max(150.0);
            let rho_v_amb = p_v_amb * MOLAR_MASS_H2O_KG_MOL / rt_amb;
            let rho_a_amb = p_a_amb * MOLAR_MASS_AIR_KG_MOL / rt_amb;
            let rho_amb = (rho_v_amb + rho_a_amb).max(1.0e-12);
            let y_v_amb = rho_v_amb / rho_amb;
            let y_a_amb = 1.0 - y_v_amb;
            let inv_m_amb = y_v_amb / MOLAR_MASS_H2O_KG_MOL + y_a_amb / MOLAR_MASS_AIR_KG_MOL;
            let dm_eq = ((p_ambient_pa - p_g) * v_gas
                / (UNIVERSAL_GAS_CONSTANT_J_MOL_K * cell.temperature_k.max(150.0) * inv_m_amb))
                .max(0.0);
            let raw_in = dt_s * rho_amb * g_vol * (p_ambient_pa - p_g);
            let dm_in = raw_in.min(dm_eq);
            if dm_in > 0.0 {
                let dv = dm_in * y_v_amb;
                let da = dm_in * y_a_amb;
                cell.m_v += dv;
                cell.m_a += da;
                let dh = dv * self.thermo.vapor_enthalpy_janaf_j_kg(t_ambient_k)
                    + da * (CP_DRY_AIR_J_KG_K * (t_ambient_k - JANAF_REFERENCE_TEMPERATURE_K));
                cell.total_enthalpy_j += dh;
                dm_sum += dm_in;
                dh_sum += dh;
            }
        }

        if cap.evaporation_rate_coeff_per_s > 0.0 && cell.m_w > 0.0 {
            let aw = self.thermo.cell_water_activity(cell);
            let p_v_eq = aw * saturation_vapor_pressure_water_pa(cell.temperature_k);
            if p_v_eq > p_ambient_pa {
                let t_k = cell.temperature_k;
                let h_v = self.thermo.vapor_enthalpy_janaf_j_kg(t_k);
                let h_w = self.thermo.water_enthalpy_janaf_j_kg(t_k);
                let h_fg = (h_v - h_w).max(2.0e6);
                let rho_v =
                    (p_v_eq * MOLAR_MASS_H2O_KG_MOL) / (UNIVERSAL_GAS_CONSTANT_J_MOL_K * t_k);
                let g_darcy_m = rho_v * g_vol;
                let g_evap_m = cap.evaporation_rate_coeff_per_s
                    * (phi * cell.volume_m3)
                    * MOLAR_MASS_H2O_KG_MOL
                    / (UNIVERSAL_GAS_CONSTANT_J_MOL_K * t_k);
                let g_series = (g_darcy_m * g_evap_m) / (g_darcy_m + g_evap_m).max(1.0e-30);
                let dt_sup = (UNIVERSAL_GAS_CONSTANT_J_MOL_K * t_k * t_k
                    / (MOLAR_MASS_H2O_KG_MOL * h_fg))
                    * ln(p_v_eq / p_ambient_pa);
                let c_cell = self.thermo.cell_heat_capacity_j_k(cell, t_k);
                let dm_boil = (dt_s * g_series * (p_v_eq - p_ambient_pa))
                    .min((0.85 * c_cell * dt_sup / h_fg).max(0.0))
                    .min(0.85 * cell.m_w);
                if dm_boil > 0.0 {
                    cell.m_w = (cell.m_w - dm_boil).max(0.0);
                    let dh = -dm_boil * h_v;
                    cell.total_enthalpy_j += dh;
                    dm_sum -= dm_boil;
                    dh_sum += dh;
                }
            }
        }
        (dm_sum, dh_sum)
    }

    fn step_local_evaporation_3d(&self, cells: &mut [PorousCellState], dt_s: f64, do_water: bool) {
        let k_evap = if do_water {
            self.material().capillary.evaporation_rate_coeff_per_s
        } else {
            0.0
        };
        let k_etoh = self.material().capillary.ethanol_evap_rate_coeff_per_s;
        if k_evap <= 0.0 && k_etoh <= 0.0 {
            return;
        }
        let rho_s = self.material().solid_density_kg_m3;
        for cell in cells {
            let phi = cell.porosity(rho_s);
            let (_, _, _, s_g) = cell.saturations(rho_s);
            let v_gas = (phi * s_g * cell.volume_m3).max(1.0e-18);
            let rt = UNIVERSAL_GAS_CONSTANT_J_MOL_K * cell.temperature_k;
            if k_evap > 0.0 {
                let (_, p_v, _, _) = cell.gas_pressures_pa(rho_s);
                let aw = self.thermo.cell_water_activity(cell);
                let p_v_eq = aw * saturation_vapor_pressure_water_pa(cell.temperature_k);
                let factor =
                    (dt_s * k_evap * v_gas * MOLAR_MASS_H2O_KG_MOL / rt) / (1.0 + dt_s * k_evap);
                let dm = (factor * (p_v_eq - p_v)).clamp(-cell.m_v, 0.5 * cell.m_w);
                cell.m_w -= dm;
                cell.m_v += dm;
            }
            if k_etoh > 0.0 && (cell.m_etoh_l > 0.0 || cell.m_etoh_v > 0.0) {
                let (_, _, _, p_etoh) = cell.gas_pressures_pa(rho_s);
                let n_w = cell.m_w / MOLAR_MASS_H2O_KG_MOL;
                let n_e = cell.m_etoh_l / MOLAR_MASS_ETOH_KG_MOL;
                let x_e = if n_w + n_e > 1.0e-15 {
                    n_e / (n_w + n_e)
                } else {
                    0.0
                };
                let p_e_eq =
                    (3.5 * x_e).min(1.0) * saturation_vapor_pressure_ethanol_pa(cell.temperature_k);
                let factor =
                    (dt_s * k_etoh * v_gas * MOLAR_MASS_ETOH_KG_MOL / rt) / (1.0 + dt_s * k_etoh);
                let dm = (factor * (p_e_eq - p_etoh)).clamp(-cell.m_etoh_v, 0.5 * cell.m_etoh_l);
                cell.m_etoh_l -= dm;
                cell.m_etoh_v += dm;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_implicit_conduction_3d(
        &self,
        cells: &mut [PorousCellState],
        deformations: &[DeformationTensor3d],
        old_temps: &[f64],
        dt_s: f64,
        bc: BoundaryCondition3d,
        films: &[Option<(f64, f64)>],
        q_vol: &[f64],
        cx: &Cx<'_>,
    ) -> Result<ThermalSolveOut3d, PorousError> {
        let n = cells.len();
        let theta = self.step_config.theta;
        let int_faces = self.build_interior_faces(cells, deformations);
        let h_base: Vec<f64> = cells.iter().map(|c| c.total_enthalpy_j).collect();

        let (q_explicit, bdry_power_old) =
            self.assemble_conduction_3d(cells, deformations, &int_faces, old_temps, bc, films);

        let mut t: Vec<f64> = cells.iter().map(|c| c.temperature_k).collect();
        let h_scale = h_base
            .iter()
            .map(|v| v.abs())
            .fold(1.0_f64, f64::max)
            .max(1.0);
        let tol = self.step_config.thermal_rel_tol * h_scale;
        let mut residual_norm = f64::INFINITY;
        let mut newton_iters = 0_usize;
        let mut krylov_iters = 0_usize;

        for iter in 0..self.step_config.max_newton_iters {
            cx.checkpoint()?;
            newton_iters = iter + 1;
            let (q_cur, _, diag_g, edges_g) = self.assemble_conduction_with_jacobian_3d(
                cells,
                deformations,
                &int_faces,
                &t,
                bc,
                films,
            );
            let mut res = vec![0.0; n];
            let mut diag = vec![0.0; n];
            residual_norm = 0.0;
            for i in 0..n {
                let h_i = self.thermo.cell_enthalpy_j(&cells[i], t[i]);
                let net_p = theta * q_cur[i] + (1.0 - theta) * q_explicit[i] + q_vol[i];
                let r_i = h_i - h_base[i] - dt_s * net_p;
                residual_norm = residual_norm.max(r_i.abs());
                res[i] = -r_i;
                diag[i] =
                    self.thermo.cell_heat_capacity_j_k(&cells[i], t[i]) + dt_s * theta * diag_g[i];
            }
            if residual_norm <= tol {
                break;
            }
            let edges_scaled: Vec<(usize, usize, f64)> = edges_g
                .iter()
                .map(|&(u, v, g)| (u, v, dt_s * theta * g))
                .collect();
            let (dt_step, kiters) =
                self.solve_symmetric_fgmres(&diag, &edges_scaled, &res, "thermal-3d-fgmres", cx)?;
            krylov_iters += kiters;
            let max_delta = dt_step.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            let alpha = if max_delta > 80.0 {
                80.0 / max_delta
            } else {
                1.0
            };
            for (t_i, &dt_i) in t.iter_mut().zip(&dt_step) {
                *t_i = (*t_i + alpha * dt_i).clamp(120.0, 2_000.0);
            }
            if max_delta <= 1.0e-12 {
                break;
            }
        }

        // Exact skew-symmetric conservative enthalpy projection!
        let (q_fin, bdry_power_fin) =
            self.assemble_conduction_3d(cells, deformations, &int_faces, &t, bc, films);
        for i in 0..n {
            let net_p = theta * q_fin[i] + (1.0 - theta) * q_explicit[i] + q_vol[i];
            let h_exact = h_base[i] + dt_s * net_p;
            cells[i].total_enthalpy_j = h_exact;
            let (t_pol, m_w_pol, m_ice_pol) = self
                .thermo
                .invert_enthalpy_to_temperature(&cells[i], h_exact, t[i])?;
            cells[i].temperature_k = t_pol;
            cells[i].m_w = m_w_pol;
            cells[i].m_ice = m_ice_pol;
        }
        let boundary_heat_in_j = dt_s * (theta * bdry_power_fin + (1.0 - theta) * bdry_power_old);
        Ok(ThermalSolveOut3d {
            boundary_heat_in_j,
            residual: residual_norm,
            newton_iters,
            krylov_iters,
        })
    }

    fn assemble_conduction_3d(
        &self,
        cells: &[PorousCellState],
        deformations: &[DeformationTensor3d],
        int_faces: &[InteriorFace3d],
        temps: &[f64],
        bc: BoundaryCondition3d,
        films: &[Option<(f64, f64)>],
    ) -> (Vec<f64>, f64) {
        let (q, bdry_p, _, _) = self.assemble_conduction_with_jacobian_3d(
            cells,
            deformations,
            int_faces,
            temps,
            bc,
            films,
        );
        (q, bdry_p)
    }

    /// Conduction power into each cell, the boundary's total, and the Jacobian's diagonal and
    /// edge conductances. `films` holds each boundary face's condensate film, in
    /// [`Self::for_each_boundary_face`] order (empty for none).
    fn assemble_conduction_with_jacobian_3d(
        &self,
        cells: &[PorousCellState],
        deformations: &[DeformationTensor3d],
        int_faces: &[InteriorFace3d],
        temps: &[f64],
        bc: BoundaryCondition3d,
        films: &[Option<(f64, f64)>],
    ) -> (Vec<f64>, f64, Vec<f64>, Vec<(usize, usize, f64)>) {
        let n = cells.len();
        let k_cells: Vec<f64> = (0..n)
            .map(|i| {
                self.thermo
                    .cell_thermal_conductivity_w_m_k(&cells[i], temps[i])
            })
            .collect();
        let mut power = vec![0.0; n];
        let mut diag_g = vec![0.0; n];
        let mut edges_g = Vec::with_capacity(int_faces.len());

        for f in int_faces {
            let r_th = f.d_left_m / k_cells[f.left] + f.d_right_m / k_cells[f.right];
            let g = f.area_m2 / r_th.max(1.0e-18);
            let q_r_to_l = g * (temps[f.right] - temps[f.left]);
            power[f.left] += q_r_to_l;
            power[f.right] -= q_r_to_l;
            diag_g[f.left] += g;
            diag_g[f.right] += g;
            edges_g.push((f.left, f.right, g));
        }

        let mut bdry_power = 0.0;
        let mut face = 0_usize;
        self.for_each_boundary_face(cells, deformations, bc, |bf| {
            let mode = with_runoff_film(bf.mode, films.get(face).copied().flatten());
            face += 1;
            let (g_b, t_ref, q_fix) =
                thermal_face_bc_3d(mode, bf.area_m2, bf.half_dx_m, k_cells[bf.cell]);
            let p_in = g_b * (t_ref - temps[bf.cell]) + q_fix;
            power[bf.cell] += p_in;
            diag_g[bf.cell] += g_b;
            bdry_power += p_in;
        });

        (power, bdry_power, diag_g, edges_g)
    }

    fn solve_asymmetric_fgmres(
        &self,
        diag: &[f64],
        edges: &[(usize, usize, f64, f64)],
        rhs: &[f64],
        stage: &'static str,
        cx: &Cx<'_>,
    ) -> Result<(Vec<f64>, usize), PorousError> {
        cx.checkpoint()?;
        let op = AsymmetricStencilLinearOp { diag, edges };
        let inv_diag: Vec<f64> = diag
            .iter()
            .map(|&d| if d.abs() > 1.0e-30 { 1.0 / d } else { 1.0 })
            .collect();
        let precond = JacobiPrecond {
            inv_diag: &inv_diag,
        };
        let restart = self.step_config.krylov_restart.min(diag.len().max(1));
        let mut fgmres = FgmresState::new(rhs, restart);
        let outcome = fgmres.run_cancellable(
            &op,
            &precond,
            rhs,
            self.step_config.krylov_tol,
            self.step_config.krylov_max_cycles,
            cx,
        );
        match outcome.progress {
            SolverRunProgress::Paused => {
                cx.checkpoint()?;
                return Err(PorousError::SolverConvergence {
                    stage,
                    residual: outcome.report.rel_residual,
                    tolerance: self.step_config.krylov_tol,
                });
            }
            SolverRunProgress::Complete => {}
            SolverRunProgress::CallbackPanicked(_)
            | SolverRunProgress::OperatorFailed(_)
            | SolverRunProgress::DimensionMismatch { .. } => {
                return Err(PorousError::SolverConvergence {
                    stage,
                    residual: f64::INFINITY,
                    tolerance: self.step_config.krylov_tol,
                });
            }
        }
        if !fgmres.x.iter().all(|v| v.is_finite())
            || outcome.report.rel_residual > (self.step_config.krylov_tol * 1.0e4).max(1.0e-7)
        {
            return Err(PorousError::SolverConvergence {
                stage,
                residual: outcome.report.rel_residual,
                tolerance: self.step_config.krylov_tol,
            });
        }
        Ok((fgmres.x, outcome.report.iters))
    }

    fn solve_symmetric_fgmres(
        &self,
        diag: &[f64],
        edges: &[(usize, usize, f64)],
        rhs: &[f64],
        stage: &'static str,
        cx: &Cx<'_>,
    ) -> Result<(Vec<f64>, usize), PorousError> {
        cx.checkpoint()?;
        let op = StencilLinearOp { diag, edges };
        let inv_diag: Vec<f64> = diag
            .iter()
            .map(|&d| if d.abs() > 1.0e-30 { 1.0 / d } else { 1.0 })
            .collect();
        let precond = JacobiPrecond {
            inv_diag: &inv_diag,
        };
        let restart = self.step_config.krylov_restart.min(diag.len().max(1));
        let mut fgmres = FgmresState::new(rhs, restart);
        let outcome = fgmres.run_cancellable(
            &op,
            &precond,
            rhs,
            self.step_config.krylov_tol,
            self.step_config.krylov_max_cycles,
            cx,
        );
        match outcome.progress {
            SolverRunProgress::Paused => {
                cx.checkpoint()?;
                return Err(PorousError::SolverConvergence {
                    stage,
                    residual: outcome.report.rel_residual,
                    tolerance: self.step_config.krylov_tol,
                });
            }
            SolverRunProgress::Complete => {}
            SolverRunProgress::CallbackPanicked(_)
            | SolverRunProgress::OperatorFailed(_)
            | SolverRunProgress::DimensionMismatch { .. } => {
                return Err(PorousError::SolverConvergence {
                    stage,
                    residual: f64::INFINITY,
                    tolerance: self.step_config.krylov_tol,
                });
            }
        }
        if !fgmres.x.iter().all(|v| v.is_finite())
            || outcome.report.rel_residual > (self.step_config.krylov_tol * 1.0e4).max(1.0e-7)
        {
            return Err(PorousError::SolverConvergence {
                stage,
                residual: outcome.report.rel_residual,
                tolerance: self.step_config.krylov_tol,
            });
        }
        Ok((fgmres.x, outcome.report.iters))
    }

    #[allow(clippy::too_many_arguments)]
    fn build_step_receipt_3d(
        &self,
        next: &PorousState3d,
        old_mass: f64,
        old_enthalpy: f64,
        old_vols: &[f64],
        old_v_gas: &[f64],
        old_p_g: &[f64],
        bdry_mass_in_kg: f64,
        bdry_stream_h_in_j: f64,
        q_vol: &[f64],
        dt_s: f64,
        thermal: ThermalSolveOut3d,
        krylov_iters: usize,
    ) -> Result<StepReceipt3d, PorousError> {
        let rho_s = self.material().solid_density_kg_m3;
        let p_atm = self.material().ambient_pressure_pa;
        let mut work_bound_j = 0.0;
        let mut cap_scale_j = 0.0;
        for (i, cell) in next.cells.iter().enumerate() {
            let (p_new, _, _, _) = cell.gas_pressures_pa(rho_s);
            let p_mid = 0.5 * (old_p_g[i] + p_new);
            let new_v_gas = cell.porosity(rho_s) * cell.saturations(rho_s).3 * cell.volume_m3;
            let v_gas_mid = 0.5 * (old_v_gas[i] + new_v_gas);
            let dv = (cell.volume_m3 - old_vols[i]).abs();
            let dp = (p_new - old_p_g[i]).abs();
            work_bound_j += (p_mid - p_atm).abs() * dv + v_gas_mid * dp;
            cap_scale_j += self.thermo.cell_heat_capacity_j_k(cell, cell.temperature_k);
        }
        let vol_heat_in_j: f64 = dt_s * q_vol.iter().sum::<f64>();
        let total_e_in_j = thermal.boundary_heat_in_j + bdry_stream_h_in_j + vol_heat_in_j;
        let dh_step = next.total_enthalpy_j() - old_enthalpy;
        let energy_scale = dh_step.abs().max(cap_scale_j).max(1.0);
        let work_ratio = work_bound_j / energy_scale;
        let EnthalpyGaugeContract::IsobaricEnthalpyS {
            max_work_ratio,
            enforce_strict,
        } = self.material().enthalpy_gauge;
        let within_bound = work_ratio <= max_work_ratio;
        if enforce_strict && !within_bound {
            return Err(PorousError::IsobaricGaugeExceeded {
                work_bound_j,
                work_ratio,
                max_ratio: max_work_ratio,
            });
        }
        let new_mass = next.total_mass_kg();
        let mass_defect =
            ((new_mass - old_mass) - bdry_mass_in_kg).abs() / old_mass.max(new_mass).max(1.0);
        let h_defect = (dh_step - total_e_in_j).abs()
            / old_enthalpy
                .abs()
                .max(next.total_enthalpy_j().abs())
                .max(total_e_in_j.abs())
                .max(1.0);
        Ok(StepReceipt3d {
            boundary_heat_in_j: thermal.boundary_heat_in_j,
            boundary_stream_enthalpy_in_j: bdry_stream_h_in_j,
            volumetric_heat_in_j: vol_heat_in_j,
            boundary_mass_in_kg: bdry_mass_in_kg,
            mass_conservation_defect: mass_defect,
            enthalpy_conservation_defect: h_defect,
            isobaric_work_bound_j: work_bound_j,
            isobaric_work_ratio: work_ratio,
            isobaric_gauge_within_bound: within_bound,
            thermal_newton_iters: thermal.newton_iters,
            krylov_iters,
            thermal_residual: thermal.residual,
            curling: self.curling_metrics(next),
        })
    }
}

// ---------------------------------------------------------------------------
// PorousBody3d: Component + StageResidual with Matrix-Free Krylov (KM1.2/.5.5)
// ---------------------------------------------------------------------------

/// Configuration for building a [`PorousBody3d`] (`Component` + `StageResidual`).
#[derive(Debug, Clone, PartialEq)]
pub struct PorousBody3dConfig {
    /// 2D axisymmetric or 3D hexahedral geometry.
    pub geometry: Geometry3d,
    /// Thermophysical, capillary, ALE, and kinetics specification (non-fermenting
    /// for gas-stream-only port closure; use [`PorousSolver3d`] for closed bread dough).
    pub material: PorousMaterialSpec,
    /// Anisotropic poro-viscoelastic deformation tensor specification.
    pub anisotropic: AnisotropicDeformationSpec,
    /// Implicit Newton-Krylov step configuration.
    pub step_config: StepConfig3d,
    /// Expose `volumetric_heat` (`PortSpec::heat_field`, width `n_cells`, cell Watts `Q_i`).
    pub include_volumetric_heat: bool,
}

/// Accepted/candidate state owned by `fs-system` for [`PorousBody3d`].
#[derive(Debug, Clone, PartialEq)]
pub struct PorousBody3dState {
    /// Underlying 2D/3D ALE finite-volume state across all `n_cells`.
    pub inner: PorousState3d,
    /// Exact per-species inventory of non-core gas species `[O2, N2, CH4, C3H8, CO, grease_vapor]`
    /// whose sum equals `inner.total_air_kg()` identically.
    pub aux_gas_kg: [f64; AUX_GAS_COUNT_3D],
    /// Initial total mass [kg].
    pub initial_total_mass_kg: f64,
    /// Cumulative fermentation glucose consumed [kg].
    pub cumulative_ferm_sugar_consumed_kg: f64,
}

impl PorousBody3dState {
    /// Validate state header, auxiliary inventories, and every 3D cell.
    pub fn validate(&self, expected_cells: usize) -> Result<(), PorousError> {
        self.inner.validate(expected_cells)?;
        check_pos("state3d.initial_total_mass_kg", self.initial_total_mass_kg)?;
        check_nonneg(
            "state3d.cumulative_ferm_sugar_consumed_kg",
            self.cumulative_ferm_sugar_consumed_kg,
        )?;
        for &m in &self.aux_gas_kg {
            check_nonneg("state3d.aux_gas_kg", m)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
struct PortIndices3d {
    bottom_heat: usize,
    top_heat: usize,
    gas_stream: usize,
    volumetric_heat: Option<usize>,
    probes: usize,
}

/// Pre-stage intermediate data for [`PorousBody3d`]'s [`StageResidual`] formulation.
struct StageContext3d {
    cells_pre: Vec<PorousCellState>,
    deform_pre: Vec<DeformationTensor3d>,
    h_base: Vec<f64>,
    t_old: Vec<f64>,
    q_explicit_int: Vec<f64>,
    q_ext: Vec<f64>,
    edges_g: Vec<(usize, usize, f64)>,
    diag_g: Vec<f64>,
    aux_gas_next: [f64; AUX_GAS_COUNT_3D],
    ferm_sugar_used: f64,
    gas_enthalpy_rate_w: f64,
    gas_p_coeff: f64,
    gas_h_ref: f64,
    gas_cp_mix: f64,
    gas_y: [f64; 9],
}

/// Executable 2D/3D [`Component`] and [`StageResidual`] porous authority owner.
///
/// Exposes high-DOF `bottom_heat_field` (`nx * ny`), `top_heat_field` (`nx * ny`),
/// `surface_gas_stream` (`kitchen_gas_v1`), optional `volumetric_heat` (`n_cells`),
/// and 12-wide `probes`, solving its stage residual via matrix-free `FgmresState`.
#[derive(Debug, Clone)]
pub struct PorousBody3d {
    solver: PorousSolver3d,
    ports: Vec<PortSpec>,
    layout: PortLayout,
    indices: PortIndices3d,
}

impl PorousBody3d {
    /// Construct and validate a 2D/3D [`PorousBody3d`] component.
    pub fn new(config: PorousBody3dConfig) -> Result<Self, PorousError> {
        if config.material.kinetics.fermentation.yeast_enabled {
            return Err(PorousError::InvalidConfig {
                parameter: "material.kinetics.fermentation",
                reason: "PorousBody3d exposes gas-only stream port; disable yeast fermentation on PorousBody3d or run PorousSolver3d directly",
            });
        }
        let solver = PorousSolver3d::new(
            config.geometry,
            config.material,
            config.anisotropic,
            config.step_config,
        )?;
        let (ports, indices) = build_ports_3d(
            config.geometry.footprint_cells(),
            config.geometry.total_cells(),
            config.include_volumetric_heat,
        )?;
        let layout = PortLayout::new(&ports)?;
        Ok(Self {
            solver,
            ports,
            layout,
            indices,
        })
    }

    /// Underlying 2D/3D authority solver.
    #[must_use]
    pub const fn solver(&self) -> &PorousSolver3d {
        &self.solver
    }

    /// Port layout describing input and output slices.
    #[must_use]
    pub const fn layout(&self) -> &PortLayout {
        &self.layout
    }

    /// Port index of `bottom_heat_field` (`nx * ny` pan-contact trace).
    #[must_use]
    pub const fn bottom_heat_port_index(&self) -> usize {
        self.indices.bottom_heat
    }

    /// Port index of `top_heat_field` (`nx * ny` upper trace).
    #[must_use]
    pub const fn top_heat_port_index(&self) -> usize {
        self.indices.top_heat
    }

    /// Port index of `surface_gas_stream` (`kitchen_gas_v1`).
    #[must_use]
    pub const fn gas_stream_port_index(&self) -> usize {
        self.indices.gas_stream
    }

    /// Port index of `volumetric_heat`, if enabled.
    #[must_use]
    pub const fn volumetric_heat_port_index(&self) -> Option<usize> {
        self.indices.volumetric_heat
    }

    /// Port index of `probes`.
    #[must_use]
    pub const fn probes_port_index(&self) -> usize {
        self.indices.probes
    }

    /// Construct a valid uniform initial [`PorousBody3dState`].
    pub fn initial_uniform_state(
        &self,
        initial_temp_k: f64,
        initial_oil_saturation: f64,
    ) -> Result<PorousBody3dState, PorousError> {
        let inner = self
            .solver
            .initial_uniform_state(initial_temp_k, initial_oil_saturation)?;
        let total_air = inner.total_air_kg();
        let aux_gas_kg = [0.233 * total_air, 0.767 * total_air, 0.0, 0.0, 0.0, 0.0];
        Ok(PorousBody3dState {
            initial_total_mass_kg: inner.initial_mass_kg,
            inner,
            aux_gas_kg,
            cumulative_ferm_sugar_consumed_kg: 0.0,
        })
    }

    /// Solve the stage residual `r(z) = 0` via matrix-free Newton-FGMRES and
    /// return the converged temperature unknown vector `z_solution` (useful for
    /// callers driving `check_stage_residual` or monolithic coupling).
    pub fn solve_stage_unknowns(
        &self,
        old: &PorousBody3dState,
        dt_s: f64,
        inputs: &[f64],
        cx: &Cx<'_>,
    ) -> Result<Vec<f64>, PorousError> {
        let stage = self.prepare_stage(old, dt_s, inputs, cx)?;
        self.solve_stage_from_context(&stage, dt_s, cx)
    }

    fn prepare_stage(
        &self,
        old: &PorousBody3dState,
        dt_s: f64,
        inputs: &[f64],
        cx: &Cx<'_>,
    ) -> Result<StageContext3d, PorousError> {
        cx.checkpoint()?;
        let n = self.solver.n_cells();
        old.validate(n)?;
        check_pos("dt_s", dt_s)?;
        if inputs.len() != self.layout.input_len() {
            return Err(PorousError::InvalidConfig {
                parameter: "inputs",
                reason: "inputs length does not match PorousBody3d PortLayout",
            });
        }
        if !inputs.iter().all(|v| v.is_finite()) {
            return Err(PorousError::InvalidConfig {
                parameter: "inputs",
                reason: "all PorousBody3d input coefficients must be finite",
            });
        }

        let t_old: Vec<f64> = old.inner.cells.iter().map(|c| c.temperature_k).collect();
        let (cells_pre, deform_pre, ferm_sugar_used, gas_h_rate, aux_gas_next) =
            self.prepare_stage_mass_and_kinetics(old, dt_s, inputs, cx)?;
        let q_ext = self.assemble_port_external_heat(inputs);

        let n_foot = self.solver.geometry().footprint_cells();
        let top_base = n - n_foot;
        let (diag_g, edges_g, q_explicit_int) =
            self.freeze_interior_conductance(&cells_pre, &deform_pre, &t_old);
        let (gas_p_coeff, gas_h_ref, gas_cp_mix, gas_y) = summarize_top_gas_linear(
            &cells_pre[top_base..],
            &aux_gas_next,
            self.solver.material().solid_density_kg_m3,
        );
        let h_base: Vec<f64> = cells_pre.iter().map(|c| c.total_enthalpy_j).collect();

        Ok(StageContext3d {
            cells_pre,
            deform_pre,
            h_base,
            t_old,
            q_explicit_int,
            q_ext,
            edges_g,
            diag_g,
            aux_gas_next,
            ferm_sugar_used,
            gas_enthalpy_rate_w: gas_h_rate,
            gas_p_coeff,
            gas_h_ref,
            gas_cp_mix,
            gas_y,
        })
    }

    fn prepare_stage_mass_and_kinetics(
        &self,
        old: &PorousBody3dState,
        dt_s: f64,
        inputs: &[f64],
        cx: &Cx<'_>,
    ) -> Result<
        (
            Vec<PorousCellState>,
            Vec<DeformationTensor3d>,
            f64,
            f64,
            [f64; AUX_GAS_COUNT_3D],
        ),
        PorousError,
    > {
        let mut cells_pre = old.inner.cells.clone();
        let mut deform_pre = old.inner.deformations.clone();

        // Step A: kinetics (H_i invariant).
        let (ferm_sugar_used, shrink_strains) =
            self.solver
                .step_kinetics_all_cells(&mut cells_pre, dt_s, cx)?;

        // Step B: interior 3D multiphase mass + direct gas stream inflow + evaporation.
        let bc_ins = BoundaryCondition3d {
            x_neg: FaceFluxMode::Insulated,
            x_pos: FaceFluxMode::Insulated,
            y_neg: FaceFluxMode::Insulated,
            y_pos: FaceFluxMode::Insulated,
            z_neg: FaceFluxMode::Insulated,
            z_pos: FaceFluxMode::Insulated,
        };
        if self.solver.material().capillary.intrinsic_permeability_m2 > 0.0
            || self
                .solver
                .material()
                .capillary
                .bound_water_diffusivity_m2_s
                > 0.0
        {
            self.solver.step_interior_multiphase_fluxes_3d(
                &mut cells_pre,
                &deform_pre,
                dt_s,
                bc_ins,
                true,
                cx,
            )?;
        }
        let gas_in = &inputs[self.layout.input_range(self.indices.gas_stream)];
        let (gas_h_rate, aux_gas_next) = apply_gas_stream_3d(
            &mut cells_pre,
            self.solver.geometry(),
            gas_in,
            old.aux_gas_kg,
            dt_s,
        )?;
        self.solver
            .step_local_evaporation_3d(&mut cells_pre, dt_s, true);
        for (idx, cell) in cells_pre.iter_mut().enumerate() {
            if idx.is_multiple_of(CANCEL_TILE_STRIDE) {
                cx.checkpoint()?;
            }
            let (t_new, m_w_new, m_ice_new) = self.solver.thermo.invert_enthalpy_to_temperature(
                cell,
                cell.total_enthalpy_j,
                cell.temperature_k,
            )?;
            cell.temperature_k = t_new;
            cell.m_w = m_w_new;
            cell.m_ice = m_ice_new;
        }

        // Step C: anisotropic 3D ALE deformation.
        self.solver.step_ale_deformation_3d(
            &mut cells_pre,
            &old.inner.cells,
            &mut deform_pre,
            &shrink_strains,
            dt_s,
        );
        Ok((
            cells_pre,
            deform_pre,
            ferm_sugar_used,
            gas_h_rate,
            aux_gas_next,
        ))
    }

    fn assemble_port_external_heat(&self, inputs: &[f64]) -> Vec<f64> {
        let n = self.solver.n_cells();
        let n_foot = self.solver.geometry().footprint_cells();
        let top_base = n - n_foot;
        let mut q_ext = vec![0.0; n];
        let q_bot = &inputs[self.layout.input_range(self.indices.bottom_heat)];
        let q_top = &inputs[self.layout.input_range(self.indices.top_heat)];
        for (dst, &q) in q_ext[..n_foot].iter_mut().zip(q_bot) {
            *dst += q;
        }
        for (dst, &q) in q_ext[top_base..].iter_mut().zip(q_top) {
            *dst += q;
        }
        if let Some(p_vol) = self.indices.volumetric_heat {
            let q_vol = &inputs[self.layout.input_range(p_vol)];
            for (dst, &q) in q_ext.iter_mut().zip(q_vol) {
                *dst += q;
            }
        }
        q_ext
    }

    fn freeze_interior_conductance(
        &self,
        cells_pre: &[PorousCellState],
        deform_pre: &[DeformationTensor3d],
        t_old: &[f64],
    ) -> (Vec<f64>, Vec<(usize, usize, f64)>, Vec<f64>) {
        let n = cells_pre.len();
        let int_faces = self.solver.build_interior_faces(cells_pre, deform_pre);
        let k_old: Vec<f64> = (0..n)
            .map(|i| {
                self.solver
                    .thermo
                    .cell_thermal_conductivity_w_m_k(&cells_pre[i], t_old[i])
            })
            .collect();
        let mut diag_g = vec![0.0; n];
        let mut edges_g = Vec::with_capacity(int_faces.len());
        let mut q_explicit_int = vec![0.0; n];
        for f in &int_faces {
            let r_th = f.d_left_m / k_old[f.left] + f.d_right_m / k_old[f.right];
            let g = f.area_m2 / r_th.max(1.0e-18);
            let q_r_to_l = g * (t_old[f.right] - t_old[f.left]);
            q_explicit_int[f.left] += q_r_to_l;
            q_explicit_int[f.right] -= q_r_to_l;
            diag_g[f.left] += g;
            diag_g[f.right] += g;
            edges_g.push((f.left, f.right, g));
        }
        (diag_g, edges_g, q_explicit_int)
    }

    fn eval_residual_from_stage(
        &self,
        stage: &StageContext3d,
        dt_s: f64,
        z: &[f64],
        r: &mut [f64],
    ) {
        let n = stage.cells_pre.len();
        let theta = self.solver.step_config().theta;
        let mut q_int = vec![0.0; n];
        for &(u, v, g) in &stage.edges_g {
            let q_r_to_l = g * (z[v] - z[u]);
            q_int[u] += q_r_to_l;
            q_int[v] -= q_r_to_l;
        }
        for i in 0..n {
            let h_i = self
                .solver
                .thermo
                .cell_enthalpy_j(&stage.cells_pre[i], z[i]);
            let net_p = theta * q_int[i] + (1.0 - theta) * stage.q_explicit_int[i] + stage.q_ext[i];
            r[i] = h_i - stage.h_base[i] - dt_s * net_p;
        }
    }

    fn eval_outputs_from_stage(
        &self,
        stage: &StageContext3d,
        old: &PorousBody3dState,
        z: &[f64],
        outputs: &mut [f64],
    ) {
        outputs.fill(0.0);
        let n = z.len();
        let n_foot = self.solver.geometry().footprint_cells();
        let top_base = n - n_foot;
        let theta = self.solver.step_config().theta;

        let bot_out = &mut outputs[self.layout.output_range(self.indices.bottom_heat)];
        for ((dst, &z_b), &t_b) in bot_out.iter_mut().zip(z).zip(&stage.t_old) {
            *dst = theta * z_b + (1.0 - theta) * t_b;
        }
        let top_out = &mut outputs[self.layout.output_range(self.indices.top_heat)];
        for ((dst, &z_b), &t_b) in top_out
            .iter_mut()
            .zip(&z[top_base..])
            .zip(&stage.t_old[top_base..])
        {
            *dst = theta * z_b + (1.0 - theta) * t_b;
        }

        let t_top_avg: f64 = z[top_base..].iter().sum::<f64>() / (n_foot as f64);
        let gas_out = &mut outputs[self.layout.output_range(self.indices.gas_stream)];
        gas_out[STREAM_PRESSURE] = stage.gas_p_coeff * t_top_avg;
        gas_out[STREAM_SPECIFIC_ENTHALPY] =
            stage.gas_h_ref + stage.gas_cp_mix * (t_top_avg - JANAF_REFERENCE_TEMPERATURE_K);
        for (k, &yk) in stage.gas_y.iter().enumerate() {
            gas_out[STREAM_CARRIED + k] = yk;
        }

        if let Some(p_vol) = self.indices.volumetric_heat {
            let vol_out = &mut outputs[self.layout.output_range(p_vol)];
            for ((dst, &t_i), &z_i) in vol_out.iter_mut().zip(&stage.t_old).zip(z) {
                *dst = 0.5 * (t_i + z_i);
            }
        }

        let core_idx = self.solver.geometry().core_index();
        let corner_idx = self.solver.geometry().corner_index();
        let t_mean = z.iter().sum::<f64>() / (n as f64);
        let preview_state = PorousState3d {
            time_s: old.inner.time_s,
            initial_mass_kg: old.inner.initial_mass_kg,
            initial_volume_m3: old.inner.initial_volume_m3,
            cells: stage.cells_pre.clone(),
            deformations: stage.deform_pre.clone(),
        };
        let curl = self.solver.curling_metrics(&preview_state);
        let crust_cells = stage
            .cells_pre
            .iter()
            .filter(|c| c.dry_basis_water() <= self.solver.material().crust_moisture_threshold)
            .count();
        let probes = &mut outputs[self.layout.output_range(self.indices.probes)];
        probes[0] = z[core_idx];
        probes[1] = z[corner_idx];
        probes[2] = t_mean;
        probes[3] = preview_state.yield_ratio();
        probes[4] = stage.cells_pre[corner_idx]
            .kinetics
            .maillard_delta_e(&self.solver.material().kinetics.maillard);
        probes[5] = curl.curvature_1_per_m;
        probes[6] = curl.tip_lift_mm;
        probes[7] = (crust_cells as f64) / (n as f64);
        probes[8] = preview_state.coldest_pasteurization_s();
        probes[9] = preview_state.max_fda_danger_zone_s();
        probes[10] = preview_state.min_gas_saturation(self.solver.material().solid_density_kg_m3);
        probes[11] = preview_state.volume_ratio();
    }

    fn solve_stage_from_context(
        &self,
        stage: &StageContext3d,
        dt_s: f64,
        cx: &Cx<'_>,
    ) -> Result<Vec<f64>, PorousError> {
        let n = stage.cells_pre.len();
        let theta = self.solver.step_config().theta;
        let mut z = stage.t_old.clone();
        let h_scale = stage
            .h_base
            .iter()
            .map(|v| v.abs())
            .fold(1.0_f64, f64::max)
            .max(1.0);
        let tol = self.solver.step_config().thermal_rel_tol * h_scale;
        let edges_scaled: Vec<(usize, usize, f64)> = stage
            .edges_g
            .iter()
            .map(|&(u, v, g)| (u, v, dt_s * theta * g))
            .collect();
        let mut r = vec![0.0; n];

        for _ in 0..self.solver.step_config().max_newton_iters {
            cx.checkpoint()?;
            self.eval_residual_from_stage(stage, dt_s, &z, &mut r);
            let res_norm = r.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            if res_norm <= tol {
                break;
            }
            let rhs: Vec<f64> = r.iter().map(|&val| -val).collect();
            let diag: Vec<f64> = (0..n)
                .map(|i| {
                    self.solver
                        .thermo
                        .cell_heat_capacity_j_k(&stage.cells_pre[i], z[i])
                        + dt_s * theta * stage.diag_g[i]
                })
                .collect();
            let (dz, _) = self.solver.solve_symmetric_fgmres(
                &diag,
                &edges_scaled,
                &rhs,
                "stage-3d-fgmres",
                cx,
            )?;
            let max_dz = dz.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            let alpha = if max_dz > 80.0 { 80.0 / max_dz } else { 1.0 };
            for (z_i, &dz_i) in z.iter_mut().zip(&dz) {
                *z_i = (*z_i + alpha * dz_i).clamp(120.0, 2_000.0);
            }
            if max_dz <= 1.0e-12 {
                break;
            }
        }
        Ok(z)
    }

    fn accept_with_stage(
        &self,
        stage: &StageContext3d,
        old: &PorousBody3dState,
        dt_s: f64,
        z: &[f64],
        new: &mut PorousBody3dState,
    ) -> Result<Receipt, PorousError> {
        let n = stage.cells_pre.len();
        let theta = self.solver.step_config().theta;
        let mut q_int = vec![0.0; n];
        for &(u, v, g) in &stage.edges_g {
            let q_r_to_l = g * (z[v] - z[u]);
            q_int[u] += q_r_to_l;
            q_int[v] -= q_r_to_l;
        }
        let mut cells_fin = stage.cells_pre.clone();
        let mut deform_fin = stage.deform_pre.clone();
        for i in 0..n {
            let net_p = theta * q_int[i] + (1.0 - theta) * stage.q_explicit_int[i] + stage.q_ext[i];
            let h_exact = stage.h_base[i] + dt_s * net_p;
            cells_fin[i].total_enthalpy_j = h_exact;
            let (t_pol, m_w_pol, m_ice_pol) =
                self.solver
                    .thermo
                    .invert_enthalpy_to_temperature(&cells_fin[i], h_exact, z[i])?;
            cells_fin[i].temperature_k = t_pol;
            cells_fin[i].m_w = m_w_pol;
            cells_fin[i].m_ice = m_ice_pol;
        }
        self.solver.apply_freezing_ale_expansion_3d(
            &mut cells_fin,
            &old.inner.cells,
            &mut deform_fin,
        );

        *new = PorousBody3dState {
            inner: PorousState3d {
                time_s: old.inner.time_s + dt_s,
                initial_mass_kg: old.inner.initial_mass_kg,
                initial_volume_m3: old.inner.initial_volume_m3,
                cells: cells_fin,
                deformations: deform_fin,
            },
            aux_gas_kg: stage.aux_gas_next,
            initial_total_mass_kg: old.initial_total_mass_kg,
            cumulative_ferm_sugar_consumed_kg: old.cumulative_ferm_sugar_consumed_kg
                + stage.ferm_sugar_used,
        };

        let e_old = old.inner.total_enthalpy_j();
        let e_new = new.inner.total_enthalpy_j();
        let port_e_in = dt_s * (stage.q_ext.iter().sum::<f64>() + stage.gas_enthalpy_rate_w);
        let energy_tol = 256.0 * f64::EPSILON * (e_old.abs() + e_new.abs() + port_e_in.abs() + 1.0);
        Ok(Receipt {
            stored_change_j: e_new - e_old,
            dissipated_j: 0.0,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: 0.0,
            energy_tolerance_j: energy_tol,
            residual: 0.0,
            tolerance: 0.0,
        })
    }
}

impl Component for PorousBody3d {
    type State = PorousBody3dState;
    type Error = PorousError;

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        state.validate(self.solver.n_cells())?;
        Ok(state.inner.total_enthalpy_j())
    }

    fn stored_mass_kg(&self, state: &Self::State) -> Result<Option<f64>, Self::Error> {
        state.validate(self.solver.n_cells())?;
        Ok(Some(state.inner.total_mass_kg()))
    }

    fn stored_carried_quantity(
        &self,
        state: &Self::State,
        carried: usize,
    ) -> Result<Option<f64>, Self::Error> {
        state.validate(self.solver.n_cells())?;
        let Some(fs_ports::component::StreamQuantity::SpeciesMass(species)) =
            self.layout.carried_quantities().get(carried)
        else {
            return Ok(None);
        };
        let amount = match species.as_str() {
            "H2O" => state.inner.total_h2o_kg(),
            "C2H5OH" => state.inner.total_etoh_kg(),
            "CO2" => state.inner.total_co2_kg(),
            "O2" => state.aux_gas_kg[0],
            "N2" => state.aux_gas_kg[1],
            "CH4" => state.aux_gas_kg[2],
            "C3H8" => state.aux_gas_kg[3],
            "CO" => state.aux_gas_kg[4],
            "grease_vapor" => state.aux_gas_kg[5],
            _ => return Ok(None),
        };
        Ok(Some(amount))
    }

    fn propose(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        new: &mut Self::State,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        if outputs.len() != self.layout.output_len() {
            return Err(PorousError::InvalidConfig {
                parameter: "outputs",
                reason: "outputs length does not match PorousBody3d PortLayout",
            });
        }
        let stage = self.prepare_stage(old, dt_s, inputs, cx)?;
        let z_sol = self.solve_stage_from_context(&stage, dt_s, cx)?;
        self.eval_outputs_from_stage(&stage, old, &z_sol, outputs);
        let receipt = self.accept_with_stage(&stage, old, dt_s, &z_sol, new)?;
        Ok(Proposal::Step(receipt))
    }

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-porous::PorousBody3d",
        state_family: "multiphase-ale-3d-v1",
        schema_grammar: "time_s, initial_mass_kg, initial_volume_m3, initial_total_mass_kg, cumulative_ferm_sugar_consumed_kg, aux_gas_kg[6], cell_count, per-cell (volume_m3, m_s, m_sugar, m_w, m_ice, m_v, m_a, m_o, m_co2, m_etoh_l, m_etoh_v, total_enthalpy_j, temperature_k, kinetics[16], deform_tensor[6]) in coherent SI on janaf-298.15K-formation",
        codec_grammar: "little-endian u64 words: codec tag, cell_count, 11 header f64 bits, then per-cell 35 f64 bits in declaration order",
        codec_version: 1,
    });

    fn encode_state(&self, state: &Self::State, words: &mut Vec<u64>) -> bool {
        if state.validate(self.solver.n_cells()).is_err() {
            return false;
        }
        words.push(STATE_CODEC_TAG_3D);
        words.push(state.inner.cells.len() as u64);
        words.push(state.inner.time_s.to_bits());
        words.push(state.inner.initial_mass_kg.to_bits());
        words.push(state.inner.initial_volume_m3.to_bits());
        words.push(state.initial_total_mass_kg.to_bits());
        words.push(state.cumulative_ferm_sugar_consumed_kg.to_bits());
        for &m in &state.aux_gas_kg {
            words.push(m.to_bits());
        }
        for (c, d) in state.inner.cells.iter().zip(&state.inner.deformations) {
            let scalars = [
                c.volume_m3,
                c.m_s,
                c.m_sugar,
                c.m_w,
                c.m_ice,
                c.m_v,
                c.m_a,
                c.m_o,
                c.m_co2,
                c.m_etoh_l,
                c.m_etoh_v,
                c.total_enthalpy_j,
                c.temperature_k,
            ];
            words.extend(scalars.iter().map(|v| v.to_bits()));
            c.kinetics.encode_words(words);
            words.extend(d.as_array().iter().map(|v| v.to_bits()));
        }
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<Self::State> {
        let header_len = 2 + 5 + AUX_GAS_COUNT_3D;
        let expected_cells = self.solver.n_cells();
        if words.len() != header_len + expected_cells * WORDS_PER_CELL_3D {
            return None;
        }
        if words[0] != STATE_CODEC_TAG_3D || words[1] != expected_cells as u64 {
            return None;
        }
        let time_s = f64::from_bits(words[2]);
        let initial_mass_kg = f64::from_bits(words[3]);
        let initial_volume_m3 = f64::from_bits(words[4]);
        let initial_total_mass_kg = f64::from_bits(words[5]);
        let cumulative_ferm_sugar_consumed_kg = f64::from_bits(words[6]);
        let mut aux_gas_kg = [0.0; AUX_GAS_COUNT_3D];
        for (k, slot) in aux_gas_kg.iter_mut().enumerate() {
            *slot = f64::from_bits(words[7 + k]);
        }
        let mut cells = Vec::with_capacity(expected_cells);
        let mut deformations = Vec::with_capacity(expected_cells);
        for i in 0..expected_cells {
            let base = header_len + i * WORDS_PER_CELL_3D;
            let kin_end = base + 13 + KINETICS_FIELD_COUNT;
            let kinetics = KineticsState::decode_words(&words[base + 13..kin_end])?;
            cells.push(PorousCellState {
                volume_m3: f64::from_bits(words[base]),
                m_s: f64::from_bits(words[base + 1]),
                m_sugar: f64::from_bits(words[base + 2]),
                m_w: f64::from_bits(words[base + 3]),
                m_ice: f64::from_bits(words[base + 4]),
                m_v: f64::from_bits(words[base + 5]),
                m_a: f64::from_bits(words[base + 6]),
                m_o: f64::from_bits(words[base + 7]),
                m_co2: f64::from_bits(words[base + 8]),
                m_etoh_l: f64::from_bits(words[base + 9]),
                m_etoh_v: f64::from_bits(words[base + 10]),
                total_enthalpy_j: f64::from_bits(words[base + 11]),
                temperature_k: f64::from_bits(words[base + 12]),
                kinetics,
            });
            deformations.push(DeformationTensor3d::from_array([
                f64::from_bits(words[kin_end]),
                f64::from_bits(words[kin_end + 1]),
                f64::from_bits(words[kin_end + 2]),
                f64::from_bits(words[kin_end + 3]),
                f64::from_bits(words[kin_end + 4]),
                f64::from_bits(words[kin_end + 5]),
            ]));
        }
        let state = PorousBody3dState {
            inner: PorousState3d {
                time_s,
                initial_mass_kg,
                initial_volume_m3,
                cells,
                deformations,
            },
            aux_gas_kg,
            initial_total_mass_kg,
            cumulative_ferm_sugar_consumed_kg,
        };
        state.validate(expected_cells).ok().map(|()| state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        self.solver.geometry().append_identity_words(words);
        words.push(u64::from(self.indices.volumetric_heat.is_some()));
        let mat = self.solver.material();
        let p = &mat.proximate;
        let aniso = self.solver.anisotropic();
        let scalars = [
            p.water(),
            p.protein(),
            p.fat(),
            p.carbohydrate(),
            p.fiber(),
            p.ash(),
            mat.solid_density_kg_m3,
            mat.initial_gas_volume_fraction,
            mat.capillary.intrinsic_permeability_m2,
            mat.capillary.liquid_permeability_factor,
            aniso.fiber_axis[0],
            aniso.fiber_axis[1],
            aniso.fiber_axis[2],
            aniso.parallel_shrink_weight,
            aniso.transverse_shrink_weight,
            aniso.bending_modulus_pa,
            self.solver.step_config().theta,
        ];
        words.extend(scalars.iter().map(|v| v.to_bits()));
        if let Some(crust) = mat.capillary.dried_crust {
            words.push(crust.thickness_m.to_bits());
            words.push(crust.vapor_share_of_air.to_bits());
        }
        if mat.gas_in_bubbles {
            words.push(1);
        }
        words.push(u64::from(aniso.enabled));
    }
}

impl StageResidual for PorousBody3d {
    fn unknowns(&self) -> usize {
        self.solver.n_cells()
    }

    fn initial_guess(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        z: &mut [f64],
    ) -> Result<(), Self::Error> {
        let n = self.solver.n_cells();
        old.validate(n)?;
        check_pos("dt_s", dt_s)?;
        if inputs.len() != self.layout.input_len() || z.len() != n {
            return Err(PorousError::InvalidConfig {
                parameter: "stage_residual.initial_guess",
                reason: "inputs or z slice length mismatch",
            });
        }
        for (slot, cell) in z.iter_mut().zip(&old.inner.cells) {
            *slot = cell.temperature_k;
        }
        Ok(())
    }

    fn residual(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        r: &mut [f64],
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        let n = self.solver.n_cells();
        if z.len() != n || r.len() != n || outputs.len() != self.layout.output_len() {
            return Err(PorousError::InvalidConfig {
                parameter: "stage_residual.residual",
                reason: "z, r, or outputs length mismatch",
            });
        }
        if !z.iter().all(|v| v.is_finite() && *v > 0.0) {
            return Err(PorousError::InvalidConfig {
                parameter: "z",
                reason: "all stage temperature unknowns must be finite and strictly positive",
            });
        }
        let stage = self.prepare_stage(old, dt_s, inputs, cx)?;
        self.eval_residual_from_stage(&stage, dt_s, z, r);
        self.eval_outputs_from_stage(&stage, old, z, outputs);
        Ok(())
    }

    fn jvp_z(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        dz: &[f64],
        dr: &mut [f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        let n = self.solver.n_cells();
        if z.len() != n
            || dz.len() != n
            || dr.len() != n
            || d_outputs.len() != self.layout.output_len()
        {
            return Err(PorousError::InvalidConfig {
                parameter: "stage_residual.jvp_z",
                reason: "buffer length mismatch in jvp_z",
            });
        }
        let stage = self.prepare_stage(old, dt_s, inputs, cx)?;
        let theta = self.solver.step_config().theta;
        for ((dst, cell), (&z_i, &dz_i)) in
            dr.iter_mut().zip(&stage.cells_pre).zip(z.iter().zip(dz))
        {
            let cap_i = self.solver.thermo.cell_heat_capacity_j_k(cell, z_i);
            *dst = cap_i * dz_i;
        }
        for &(u, v, g) in &stage.edges_g {
            let w = dt_s * theta * g;
            let diff = w * (dz[u] - dz[v]);
            dr[u] += diff;
            dr[v] -= diff;
        }

        d_outputs.fill(0.0);
        let n_foot = self.solver.geometry().footprint_cells();
        let top_base = n - n_foot;
        let d_bot = &mut d_outputs[self.layout.output_range(self.indices.bottom_heat)];
        for (dst, &dz_b) in d_bot.iter_mut().zip(dz) {
            *dst = theta * dz_b;
        }
        let d_top = &mut d_outputs[self.layout.output_range(self.indices.top_heat)];
        for (dst, &dz_b) in d_top.iter_mut().zip(&dz[top_base..]) {
            *dst = theta * dz_b;
        }
        let dt_top_avg: f64 = dz[top_base..].iter().sum::<f64>() / (n_foot as f64);
        let d_gas = &mut d_outputs[self.layout.output_range(self.indices.gas_stream)];
        d_gas[STREAM_PRESSURE] = stage.gas_p_coeff * dt_top_avg;
        d_gas[STREAM_SPECIFIC_ENTHALPY] = stage.gas_cp_mix * dt_top_avg;

        if let Some(p_vol) = self.indices.volumetric_heat {
            let d_vol = &mut d_outputs[self.layout.output_range(p_vol)];
            for (dst, &dz_i) in d_vol.iter_mut().zip(dz) {
                *dst = 0.5 * dz_i;
            }
        }
        let d_probes = &mut d_outputs[self.layout.output_range(self.indices.probes)];
        d_probes[0] = dz[self.solver.geometry().core_index()];
        d_probes[1] = dz[self.solver.geometry().corner_index()];
        d_probes[2] = dz.iter().sum::<f64>() / (n as f64);
        Ok(())
    }

    fn vjp_z(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        bar_r: &[f64],
        bar_outputs: &[f64],
        bar_z: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        let n = self.solver.n_cells();
        if z.len() != n
            || bar_r.len() != n
            || bar_z.len() != n
            || bar_outputs.len() != self.layout.output_len()
        {
            return Err(PorousError::InvalidConfig {
                parameter: "stage_residual.vjp_z",
                reason: "buffer length mismatch in vjp_z",
            });
        }
        let stage = self.prepare_stage(old, dt_s, inputs, cx)?;
        let theta = self.solver.step_config().theta;
        for ((dst, cell), (&z_i, &br_i)) in bar_z
            .iter_mut()
            .zip(&stage.cells_pre)
            .zip(z.iter().zip(bar_r))
        {
            let cap_i = self.solver.thermo.cell_heat_capacity_j_k(cell, z_i);
            *dst = cap_i * br_i;
        }
        for &(u, v, g) in &stage.edges_g {
            let w = dt_s * theta * g;
            let diff = w * (bar_r[u] - bar_r[v]);
            bar_z[u] += diff;
            bar_z[v] -= diff;
        }

        let n_foot = self.solver.geometry().footprint_cells();
        let top_base = n - n_foot;
        let b_bot = &bar_outputs[self.layout.output_range(self.indices.bottom_heat)];
        for (dst, &b_val) in bar_z.iter_mut().zip(b_bot) {
            *dst += theta * b_val;
        }
        let b_top = &bar_outputs[self.layout.output_range(self.indices.top_heat)];
        for (dst, &b_val) in bar_z[top_base..].iter_mut().zip(b_top) {
            *dst += theta * b_val;
        }
        let b_gas = &bar_outputs[self.layout.output_range(self.indices.gas_stream)];
        let gas_top_coeff = (stage.gas_p_coeff * b_gas[STREAM_PRESSURE]
            + stage.gas_cp_mix * b_gas[STREAM_SPECIFIC_ENTHALPY])
            / (n_foot as f64);
        for slot in &mut bar_z[top_base..] {
            *slot += gas_top_coeff;
        }
        if let Some(p_vol) = self.indices.volumetric_heat {
            let b_vol = &bar_outputs[self.layout.output_range(p_vol)];
            for (dst, &b_val) in bar_z.iter_mut().zip(b_vol) {
                *dst += 0.5 * b_val;
            }
        }
        let b_probes = &bar_outputs[self.layout.output_range(self.indices.probes)];
        bar_z[self.solver.geometry().core_index()] += b_probes[0];
        bar_z[self.solver.geometry().corner_index()] += b_probes[1];
        let mean_adj = b_probes[2] / (n as f64);
        for slot in bar_z {
            *slot += mean_adj;
        }
        Ok(())
    }

    fn accept(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        new: &mut Self::State,
        cx: &Cx<'_>,
    ) -> Result<Receipt, Self::Error> {
        let n = self.solver.n_cells();
        if z.len() != n || !z.iter().all(|v| v.is_finite() && *v > 0.0) {
            return Err(PorousError::InvalidConfig {
                parameter: "stage_residual.accept",
                reason: "z must have length n_cells with finite positive temperatures",
            });
        }
        let stage = self.prepare_stage(old, dt_s, inputs, cx)?;
        self.accept_with_stage(&stage, old, dt_s, z, new)
    }
}

// ---------------------------------------------------------------------------
// Monolithic Matrix-Free Krylov 3D Pan-Substrate Coupling (.5.5)
// ---------------------------------------------------------------------------

/// 3D metallic cookware/pan substrate configuration aligned with a [`PorousBody3d`]
/// horizontal footprint (`nx * ny`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PanSubstrate3dConfig {
    /// Metallic pan/skillet thickness [m] (e.g. `0.005 m` cast iron).
    pub thickness_m: f64,
    /// Vertical cell layers inside the pan (`>= 1`).
    pub nz_pan: usize,
    /// Metal density [kg/m^3] (e.g. `7_850.0` iron/steel, `2_700.0` aluminum).
    pub density_kg_m3: f64,
    /// Metal specific heat [J/(kg K)] (e.g. `460.0` cast iron).
    pub cp_j_kg_k: f64,
    /// Metal thermal conductivity [W/(m K)] (e.g. `52.0` cast iron).
    pub k_w_m_k: f64,
    /// Interfacial contact conductance between pan top and food bottom [W/(m^2 K)].
    pub contact_conductance_w_m2_k: f64,
}

impl PanSubstrate3dConfig {
    /// Heavy 5 mm cast-iron skillet preset (`rho = 7200`, `cp = 460`, `k = 52`, `h_c = 1200`).
    #[must_use]
    pub const fn cast_iron_skillet() -> Self {
        Self {
            thickness_m: 0.005,
            nz_pan: 2,
            density_kg_m3: 7_200.0,
            cp_j_kg_k: 460.0,
            k_w_m_k: 52.0,
            contact_conductance_w_m2_k: 1_200.0,
        }
    }

    /// Validate pan parameters.
    pub fn validate(&self) -> Result<(), PorousError> {
        check_pos("pan.thickness_m", self.thickness_m)?;
        if self.nz_pan == 0 || self.nz_pan > 32 {
            return Err(PorousError::InvalidConfig {
                parameter: "pan.nz_pan",
                reason: "nz_pan must lie in [1, 32]",
            });
        }
        check_pos("pan.density_kg_m3", self.density_kg_m3)?;
        check_pos("pan.cp_j_kg_k", self.cp_j_kg_k)?;
        check_pos("pan.k_w_m_k", self.k_w_m_k)?;
        check_pos(
            "pan.contact_conductance_w_m2_k",
            self.contact_conductance_w_m2_k,
        )?;
        Ok(())
    }
}

/// Thermal state of the 3D metallic cookware substrate (`nx * ny * nz_pan` cells).
#[derive(Debug, Clone, PartialEq)]
pub struct PanSubstrate3dState {
    /// Per-cell pan temperatures [K] in row-major `(k * ny + j) * nx + i` order.
    pub temps_k: Vec<f64>,
    /// Per-cell heat capacities `rho * cp * V_pan` [J/K].
    pub cell_heat_capacities_j_k: Vec<f64>,
}

impl PanSubstrate3dState {
    /// Total pan sensible enthalpy anchored at `JANAF_REFERENCE_TEMPERATURE_K` [J].
    #[must_use]
    pub fn total_enthalpy_j(&self) -> f64 {
        self.temps_k
            .iter()
            .zip(&self.cell_heat_capacities_j_k)
            .map(|(&t, &c)| c * (t - JANAF_REFERENCE_TEMPERATURE_K))
            .sum()
    }
}

/// Monolithic coupled pan-food step receipt verifying Krylov convergence and
/// joint energy conservation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoupledPanStepReceipt {
    /// Number of high-DOF boundary interface points (`nx * ny`).
    pub interface_dofs: usize,
    /// Total monolithic unknowns (`n_food + n_pan`).
    pub total_unknowns: usize,
    /// Newton iterations performed on the joint residual.
    pub newton_iters: usize,
    /// Total matrix-free FGMRES iterations performed (zero dense `O(k^3)` tearing).
    pub krylov_iters: usize,
    /// Net interfacial heat transferred from pan into food [J].
    pub interface_heat_to_food_j: f64,
    /// Total burner heat delivered into pan bottom [J].
    pub burner_heat_in_j: f64,
    /// Joint relative conservation defect `|Delta(E_food + E_pan) - E_ext| / E_scale`.
    pub joint_energy_defect: f64,
    /// Food curling curvature & tip lift after the coupled step.
    pub food_curling: CurlingMetrics,
}

/// Monolithic matrix-free Krylov driver coupling [`PorousBody3d`]'s [`StageResidual`]
/// boundary trace (`bottom_heat_field`) to a 3D metallic cookware substrate.
#[derive(Debug, Clone)]
pub struct CoupledPanPorous3dDriver {
    body: PorousBody3d,
    pan: PanSubstrate3dConfig,
    pan_cell_vols: Vec<f64>,
    pan_edges_g: Vec<(usize, usize, f64)>,
    pan_diag_g: Vec<f64>,
    footprint_areas: Vec<f64>,
}

impl CoupledPanPorous3dDriver {
    /// Construct and validate a coupled 3D pan-food matrix-free Krylov driver.
    pub fn new(body: PorousBody3d, pan: PanSubstrate3dConfig) -> Result<Self, PorousError> {
        pan.validate()?;
        let geom = body.solver().geometry();
        let (nx, ny, _) = geom.dims();
        let n_foot = nx * ny;
        let n_pan = n_foot * pan.nz_pan;
        if n_pan + body.solver().n_cells() > 2 * MAX_CELLS_3D {
            return Err(PorousError::InvalidConfig {
                parameter: "coupled_pan.total_dofs",
                reason: "coupled food + pan DOFs exceed RULE 1.1 bound",
            });
        }

        let (food_dims, _) = geom.initial_cell_metrics();
        let dz_pan = pan.thickness_m / (pan.nz_pan as f64);
        let mut footprint_areas = Vec::with_capacity(n_foot);
        for j in 0..ny {
            for i in 0..nx {
                let idx = geom.idx(i, j, 0);
                let area = body.solver().cell_face_area(i, 2, food_dims[idx], false);
                footprint_areas.push(area);
            }
        }
        let mut pan_cell_vols = Vec::with_capacity(n_pan);
        for _kp in 0..pan.nz_pan {
            for &area in &footprint_areas {
                pan_cell_vols.push(area * dz_pan);
            }
        }
        let (pan_edges_g, pan_diag_g) =
            build_pan_conductance_graph(geom, &food_dims, &footprint_areas, pan);
        Ok(Self {
            body,
            pan,
            pan_cell_vols,
            pan_edges_g,
            pan_diag_g,
            footprint_areas,
        })
    }

    /// Access the underlying [`PorousBody3d`] component.
    #[must_use]
    pub const fn body(&self) -> &PorousBody3d {
        &self.body
    }

    /// Construct a uniform initial 3D metallic pan state at `initial_pan_temp_k`.
    pub fn initial_pan_state(
        &self,
        initial_pan_temp_k: f64,
    ) -> Result<PanSubstrate3dState, PorousError> {
        check_pos("initial_pan_temp_k", initial_pan_temp_k)?;
        let n_pan = self.pan_cell_vols.len();
        let rho_cp = self.pan.density_kg_m3 * self.pan.cp_j_kg_k;
        Ok(PanSubstrate3dState {
            temps_k: vec![initial_pan_temp_k; n_pan],
            cell_heat_capacities_j_k: self.pan_cell_vols.iter().map(|&v| rho_cp * v).collect(),
        })
    }

    /// Advance the monolithically coupled 3D pan + porous food system by `dt_s`
    /// using matrix-free `fs_solver::FgmresState::run_cancellable` over the joint
    /// `(z_food, T_pan)` unknowns and [`StageResidual`] callbacks (`jvp_z`/`vjp_z`).
    #[allow(clippy::too_many_arguments)]
    pub fn advance_coupled_step(
        &self,
        old_food: &PorousBody3dState,
        old_pan: &PanSubstrate3dState,
        dt_s: f64,
        burner_flux_w_m2: &[f64],
        top_heat_in_w: &[f64],
        cx: &Cx<'_>,
    ) -> Result<
        (
            PorousBody3dState,
            PanSubstrate3dState,
            CoupledPanStepReceipt,
        ),
        PorousError,
    > {
        cx.checkpoint()?;
        let n_food = self.body.solver().n_cells();
        let n_pan = self.pan_cell_vols.len();
        let n_foot = self.footprint_areas.len();
        old_food.validate(n_food)?;
        check_pos("dt_s", dt_s)?;
        if old_pan.temps_k.len() != n_pan
            || old_pan.cell_heat_capacities_j_k.len() != n_pan
            || burner_flux_w_m2.len() != n_foot
            || top_heat_in_w.len() != n_foot
        {
            return Err(PorousError::InvalidConfig {
                parameter: "coupled_pan.inputs",
                reason: "pan state, burner_flux_w_m2, or top_heat_in_w slice length mismatch",
            });
        }
        if !burner_flux_w_m2.iter().all(|v| v.is_finite())
            || !top_heat_in_w.iter().all(|v| v.is_finite())
            || !old_pan.temps_k.iter().all(|v| v.is_finite() && *v > 0.0)
        {
            return Err(PorousError::InvalidConfig {
                parameter: "coupled_pan.inputs",
                reason: "coupled pan inputs and temperatures must be finite and valid",
            });
        }

        let g_contact = self.compute_contact_conductances(old_food);
        let mut base_inputs = vec![0.0; self.body.layout().input_len()];
        base_inputs[self
            .body
            .layout()
            .input_range(self.body.top_heat_port_index())]
        .copy_from_slice(top_heat_in_w);
        let q_burner: Vec<f64> = (0..n_foot)
            .map(|b| burner_flux_w_m2[b] * self.footprint_areas[b])
            .collect();
        let q_pan_exp = eval_graph_power(&self.pan_edges_g, &old_pan.temps_k);

        let mut z_food = vec![0.0; n_food];
        self.body
            .initial_guess(old_food, dt_s, &base_inputs, &mut z_food)?;
        let mut t_pan = old_pan.temps_k.clone();
        let mut cur_inputs = base_inputs;
        let (newton_iters, krylov_iters) = self.solve_coupled_newton_krylov(
            old_food,
            old_pan,
            dt_s,
            &g_contact,
            &q_burner,
            &q_pan_exp,
            &mut z_food,
            &mut t_pan,
            &mut cur_inputs,
            cx,
        )?;

        self.finalize_coupled_step(
            old_food,
            old_pan,
            dt_s,
            &g_contact,
            &q_burner,
            top_heat_in_w,
            &q_pan_exp,
            &z_food,
            &t_pan,
            &mut cur_inputs,
            newton_iters,
            krylov_iters,
            cx,
        )
    }

    fn compute_contact_conductances(&self, old_food: &PorousBody3dState) -> Vec<f64> {
        let n_foot = self.footprint_areas.len();
        let dz_pan = self.pan.thickness_m / (self.pan.nz_pan as f64);
        let mut g_contact = Vec::with_capacity(n_foot);
        for b in 0..n_foot {
            let dims = self.body.solver().cell_dims(
                b,
                &old_food.inner.cells[b],
                &old_food.inner.deformations[b],
            );
            let k_food = self.body.solver().thermo.cell_thermal_conductivity_w_m_k(
                &old_food.inner.cells[b],
                old_food.inner.cells[b].temperature_k,
            );
            let r_tot = 1.0 / self.pan.contact_conductance_w_m2_k
                + (0.5 * dims[2]) / k_food
                + (0.5 * dz_pan) / self.pan.k_w_m_k;
            g_contact.push(self.footprint_areas[b] / r_tot.max(1.0e-18));
        }
        g_contact
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_coupled_newton_krylov(
        &self,
        old_food: &PorousBody3dState,
        old_pan: &PanSubstrate3dState,
        dt_s: f64,
        g_contact: &[f64],
        q_burner: &[f64],
        q_pan_exp: &[f64],
        z_food: &mut [f64],
        t_pan: &mut [f64],
        cur_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(usize, usize), PorousError> {
        let n_food = z_food.len();
        let n_foot = g_contact.len();
        let pan_top_base = (self.pan.nz_pan - 1) * n_foot;
        let cfg = self.body.solver().step_config();
        let theta = cfg.theta;
        let mut r_food = vec![0.0; n_food];
        let mut food_out = vec![0.0; self.body.layout().output_len()];
        let h_scale = old_food
            .inner
            .total_enthalpy_j()
            .abs()
            .max(old_pan.total_enthalpy_j().abs())
            .max(1.0);
        let tol = cfg.thermal_rel_tol * h_scale;
        let mut newton_iters = 0_usize;
        let mut krylov_iters = 0_usize;

        for iter in 0..cfg.max_newton_iters {
            cx.checkpoint()?;
            newton_iters = iter + 1;
            let q_iface = compute_interface_flux(
                theta,
                g_contact,
                old_food,
                old_pan,
                z_food,
                t_pan,
                pan_top_base,
            );
            cur_inputs[self
                .body
                .layout()
                .input_range(self.body.bottom_heat_port_index())]
            .copy_from_slice(&q_iface);
            self.body.residual(
                old_food,
                dt_s,
                cur_inputs,
                z_food,
                &mut r_food,
                &mut food_out,
                cx,
            )?;

            let (rhs, max_res) = self.assemble_coupled_rhs(
                old_pan,
                dt_s,
                theta,
                q_burner,
                q_pan_exp,
                &q_iface,
                &r_food,
                t_pan,
                pan_top_base,
            );
            if max_res <= tol {
                break;
            }
            let (du, k_step) = self.run_coupled_fgmres_solve(
                old_food,
                old_pan,
                cur_inputs,
                z_food,
                dt_s,
                theta,
                g_contact,
                pan_top_base,
                &rhs,
                cx,
            )?;
            krylov_iters += k_step;
            let max_du = du.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            let alpha = if max_du > 80.0 { 80.0 / max_du } else { 1.0 };
            for (z_i, &dx) in z_food.iter_mut().zip(&du[..n_food]) {
                *z_i = (*z_i + alpha * dx).clamp(120.0, 2_000.0);
            }
            for (t_p, &dx) in t_pan.iter_mut().zip(&du[n_food..]) {
                *t_p = (*t_p + alpha * dx).clamp(120.0, 2_500.0);
            }
            if max_du <= 1.0e-12 {
                break;
            }
        }
        Ok((newton_iters, krylov_iters))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_coupled_fgmres_solve(
        &self,
        old_food: &PorousBody3dState,
        old_pan: &PanSubstrate3dState,
        cur_inputs: &[f64],
        z_food: &[f64],
        dt_s: f64,
        theta: f64,
        g_contact: &[f64],
        pan_top_base: usize,
        rhs: &[f64],
        cx: &Cx<'_>,
    ) -> Result<(Vec<f64>, usize), PorousError> {
        let cfg = self.body.solver().step_config();
        let inv_diag = self.coupled_jacobi_inv_diag(
            old_food,
            old_pan,
            cur_inputs,
            z_food,
            dt_s,
            theta,
            g_contact,
            pan_top_base,
            cx,
        )?;
        let op = CoupledPanFoodOp {
            body: &self.body,
            old_food,
            cur_inputs,
            z_food,
            dt_s,
            theta,
            pan_caps: &old_pan.cell_heat_capacities_j_k,
            pan_edges_g: &self.pan_edges_g,
            g_contact,
            pan_top_base,
            cx,
        };
        let precond = JacobiPrecond {
            inv_diag: &inv_diag,
        };
        let restart = cfg.krylov_restart.min(rhs.len().max(1));
        let mut fgmres = FgmresState::new(rhs, restart);
        let outcome = fgmres.run_cancellable(
            &op,
            &precond,
            rhs,
            cfg.krylov_tol,
            cfg.krylov_max_cycles,
            cx,
        );
        match outcome.progress {
            SolverRunProgress::Paused => {
                cx.checkpoint()?;
                return Err(PorousError::SolverConvergence {
                    stage: "coupled-pan-fgmres",
                    residual: outcome.report.rel_residual,
                    tolerance: cfg.krylov_tol,
                });
            }
            SolverRunProgress::Complete => {}
            SolverRunProgress::CallbackPanicked(_)
            | SolverRunProgress::OperatorFailed(_)
            | SolverRunProgress::DimensionMismatch { .. } => {
                return Err(PorousError::SolverConvergence {
                    stage: "coupled-pan-fgmres",
                    residual: f64::INFINITY,
                    tolerance: cfg.krylov_tol,
                });
            }
        }
        if !fgmres.x.iter().all(|v| v.is_finite())
            || outcome.report.rel_residual > (cfg.krylov_tol * 1.0e4).max(1.0e-7)
        {
            return Err(PorousError::SolverConvergence {
                stage: "coupled-pan-fgmres",
                residual: outcome.report.rel_residual,
                tolerance: cfg.krylov_tol,
            });
        }
        Ok((fgmres.x, outcome.report.iters))
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble_coupled_rhs(
        &self,
        old_pan: &PanSubstrate3dState,
        dt_s: f64,
        theta: f64,
        q_burner: &[f64],
        q_pan_exp: &[f64],
        q_iface: &[f64],
        r_food: &[f64],
        t_pan: &[f64],
        pan_top_base: usize,
    ) -> (Vec<f64>, f64) {
        let n_food = r_food.len();
        let n_pan = t_pan.len();
        let n_foot = q_burner.len();
        let q_pan_cur = eval_graph_power(&self.pan_edges_g, t_pan);
        let mut rhs = vec![0.0; n_food + n_pan];
        let mut max_res = 0.0_f64;
        for (dst, &rf) in rhs[..n_food].iter_mut().zip(r_food) {
            max_res = max_res.max(rf.abs());
            *dst = -rf;
        }
        for p in 0..n_pan {
            let mut net_p = theta * q_pan_cur[p] + (1.0 - theta) * q_pan_exp[p];
            if p < n_foot {
                net_p += q_burner[p];
            }
            if p >= pan_top_base {
                net_p -= q_iface[p - pan_top_base];
            }
            let rp = old_pan.cell_heat_capacities_j_k[p] * (t_pan[p] - old_pan.temps_k[p])
                - dt_s * net_p;
            max_res = max_res.max(rp.abs());
            rhs[n_food + p] = -rp;
        }
        (rhs, max_res)
    }

    #[allow(clippy::too_many_arguments)]
    fn coupled_jacobi_inv_diag(
        &self,
        old_food: &PorousBody3dState,
        old_pan: &PanSubstrate3dState,
        cur_inputs: &[f64],
        z_food: &[f64],
        dt_s: f64,
        theta: f64,
        g_contact: &[f64],
        pan_top_base: usize,
        cx: &Cx<'_>,
    ) -> Result<Vec<f64>, PorousError> {
        let n_food = z_food.len();
        let n_pan = old_pan.temps_k.len();
        let n_foot = g_contact.len();
        let stage = self.body.prepare_stage(old_food, dt_s, cur_inputs, cx)?;
        let mut inv_diag = vec![1.0; n_food + n_pan];
        for i in 0..n_food {
            let mut d = self
                .body
                .solver()
                .thermo
                .cell_heat_capacity_j_k(&stage.cells_pre[i], z_food[i])
                + dt_s * theta * stage.diag_g[i];
            if i < n_foot {
                d += dt_s * theta * g_contact[i];
            }
            inv_diag[i] = if d.abs() > 1.0e-30 { 1.0 / d } else { 1.0 };
        }
        for p in 0..n_pan {
            let mut d = old_pan.cell_heat_capacities_j_k[p] + dt_s * theta * self.pan_diag_g[p];
            if p >= pan_top_base {
                d += dt_s * theta * g_contact[p - pan_top_base];
            }
            inv_diag[n_food + p] = if d.abs() > 1.0e-30 { 1.0 / d } else { 1.0 };
        }
        Ok(inv_diag)
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_coupled_step(
        &self,
        old_food: &PorousBody3dState,
        old_pan: &PanSubstrate3dState,
        dt_s: f64,
        g_contact: &[f64],
        q_burner: &[f64],
        top_heat_in_w: &[f64],
        q_pan_exp: &[f64],
        z_food: &[f64],
        t_pan: &[f64],
        cur_inputs: &mut [f64],
        newton_iters: usize,
        krylov_iters: usize,
        cx: &Cx<'_>,
    ) -> Result<
        (
            PorousBody3dState,
            PanSubstrate3dState,
            CoupledPanStepReceipt,
        ),
        PorousError,
    > {
        let n_food = z_food.len();
        let n_pan = t_pan.len();
        let n_foot = g_contact.len();
        let pan_top_base = (self.pan.nz_pan - 1) * n_foot;
        let theta = self.body.solver().step_config().theta;
        let q_iface_fin = compute_interface_flux(
            theta,
            g_contact,
            old_food,
            old_pan,
            z_food,
            t_pan,
            pan_top_base,
        );
        cur_inputs[self
            .body
            .layout()
            .input_range(self.body.bottom_heat_port_index())]
        .copy_from_slice(&q_iface_fin);
        let mut new_food = old_food.clone();
        self.body
            .accept(old_food, dt_s, cur_inputs, z_food, &mut new_food, cx)?;

        let q_pan_fin = eval_graph_power(&self.pan_edges_g, t_pan);
        let mut pan_temps_fin = vec![0.0; n_pan];
        for p in 0..n_pan {
            let mut net_p = theta * q_pan_fin[p] + (1.0 - theta) * q_pan_exp[p];
            if p < n_foot {
                net_p += q_burner[p];
            }
            if p >= pan_top_base {
                net_p -= q_iface_fin[p - pan_top_base];
            }
            pan_temps_fin[p] =
                old_pan.temps_k[p] + (dt_s * net_p) / old_pan.cell_heat_capacities_j_k[p];
        }
        let new_pan = PanSubstrate3dState {
            temps_k: pan_temps_fin,
            cell_heat_capacities_j_k: old_pan.cell_heat_capacities_j_k.clone(),
        };

        let e_old = old_food.inner.total_enthalpy_j() + old_pan.total_enthalpy_j();
        let e_new = new_food.inner.total_enthalpy_j() + new_pan.total_enthalpy_j();
        let burner_heat_in_j = dt_s * q_burner.iter().sum::<f64>();
        let top_heat_in_j = dt_s * top_heat_in_w.iter().sum::<f64>();
        let interface_heat_to_food_j = dt_s * q_iface_fin.iter().sum::<f64>();
        let joint_energy_defect = ((e_new - e_old) - (burner_heat_in_j + top_heat_in_j)).abs()
            / e_old.abs().max(e_new.abs()).max(1.0);
        let food_curling = self.body.solver().curling_metrics(&new_food.inner);

        Ok((
            new_food,
            new_pan,
            CoupledPanStepReceipt {
                interface_dofs: n_foot,
                total_unknowns: n_food + n_pan,
                newton_iters,
                krylov_iters,
                interface_heat_to_food_j,
                burner_heat_in_j,
                joint_energy_defect,
                food_curling,
            },
        ))
    }
}

fn compute_interface_flux(
    theta: f64,
    g_contact: &[f64],
    old_food: &PorousBody3dState,
    old_pan: &PanSubstrate3dState,
    z_food: &[f64],
    t_pan: &[f64],
    pan_top_base: usize,
) -> Vec<f64> {
    let n_foot = g_contact.len();
    let mut q_iface = Vec::with_capacity(n_foot);
    for b in 0..n_foot {
        let t_p_eff =
            theta * t_pan[pan_top_base + b] + (1.0 - theta) * old_pan.temps_k[pan_top_base + b];
        let t_f_eff = theta * z_food[b] + (1.0 - theta) * old_food.inner.cells[b].temperature_k;
        q_iface.push(g_contact[b] * (t_p_eff - t_f_eff));
    }
    q_iface
}

struct CoupledPanFoodOp<'a, 's> {
    body: &'a PorousBody3d,
    old_food: &'a PorousBody3dState,
    cur_inputs: &'a [f64],
    z_food: &'a [f64],
    dt_s: f64,
    theta: f64,
    pan_caps: &'a [f64],
    pan_edges_g: &'a [(usize, usize, f64)],
    g_contact: &'a [f64],
    pan_top_base: usize,
    cx: &'a Cx<'s>,
}

impl LinearOp for CoupledPanFoodOp<'_, '_> {
    fn n(&self) -> usize {
        self.z_food.len() + self.pan_caps.len()
    }

    fn apply(&self, x: &[f64], y: &mut [f64]) {
        let n_food = self.z_food.len();
        let n_foot = self.g_contact.len();
        let dz_food = &x[..n_food];
        let dt_pan = &x[n_food..];
        let (y_food, y_pan) = y.split_at_mut(n_food);
        let mut d_out = vec![0.0; self.body.layout().output_len()];
        if self
            .body
            .jvp_z(
                self.old_food,
                self.dt_s,
                self.cur_inputs,
                self.z_food,
                dz_food,
                y_food,
                &mut d_out,
                self.cx,
            )
            .is_err()
        {
            y.fill(f64::NAN);
            return;
        }
        for ((dst, &cap), &dt_p) in y_pan.iter_mut().zip(self.pan_caps).zip(dt_pan) {
            *dst = cap * dt_p;
        }
        for &(u, v, g) in self.pan_edges_g {
            let diff = self.dt_s * self.theta * g * (dt_pan[u] - dt_pan[v]);
            y_pan[u] += diff;
            y_pan[v] -= diff;
        }
        for b in 0..n_foot {
            let w = self.dt_s * self.theta * self.g_contact[b];
            let p_idx = self.pan_top_base + b;
            let dq = w * (dt_pan[p_idx] - dz_food[b]);
            y_food[b] -= dq;
            y_pan[p_idx] += dq;
        }
    }

    fn apply_transpose(&self, x: &[f64], y: &mut [f64]) {
        let n_food = self.z_food.len();
        let n_foot = self.g_contact.len();
        let bar_food = &x[..n_food];
        let bar_pan = &x[n_food..];
        let (y_food, y_pan) = y.split_at_mut(n_food);
        let zero_out = vec![0.0; self.body.layout().output_len()];
        if self
            .body
            .vjp_z(
                self.old_food,
                self.dt_s,
                self.cur_inputs,
                self.z_food,
                bar_food,
                &zero_out,
                y_food,
                self.cx,
            )
            .is_err()
        {
            y.fill(f64::NAN);
            return;
        }
        for ((dst, &cap), &bp) in y_pan.iter_mut().zip(self.pan_caps).zip(bar_pan) {
            *dst = cap * bp;
        }
        for &(u, v, g) in self.pan_edges_g {
            let diff = self.dt_s * self.theta * g * (bar_pan[u] - bar_pan[v]);
            y_pan[u] += diff;
            y_pan[v] -= diff;
        }
        for b in 0..n_foot {
            let w = self.dt_s * self.theta * self.g_contact[b];
            let p_idx = self.pan_top_base + b;
            let dq = w * (bar_pan[p_idx] - bar_food[b]);
            y_food[b] -= dq;
            y_pan[p_idx] += dq;
        }
    }

    fn apply_controlled(
        &self,
        x: &[f64],
        y: &mut [f64],
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<(), OperatorApplyError> {
        let n = self.n();
        if x.len() != n {
            return Err(OperatorApplyError::DimensionMismatch {
                buffer: "input",
                expected: n,
                actual: x.len(),
            });
        }
        if y.len() != n {
            return Err(OperatorApplyError::DimensionMismatch {
                buffer: "output",
                expected: n,
                actual: y.len(),
            });
        }
        if cancelled() {
            return Err(OperatorApplyError::Interrupted);
        }
        self.apply(x, y);
        if cancelled() {
            return Err(OperatorApplyError::Interrupted);
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// 1D-vs-3D Model-Form Refusal-Band Extractor (KM1.2 -> KM9.3)
// ---------------------------------------------------------------------------

/// Thresholds deciding when 1D `[S]` (`KM1.1`) must refuse and escalate to 3D `[F]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelFormRefusalThresholds {
    /// Maximum tolerated `|T_core_3d - T_core_1d|` [K].
    pub max_abs_delta_t_core_k: f64,
    /// Maximum tolerated `|T_corner_3d - T_surface_1d|` [K].
    pub max_abs_delta_t_corner_k: f64,
    /// Maximum tolerated `|DeltaE_corner_3d - DeltaE_surface_1d|` (CIE76 units).
    pub max_abs_delta_e_browning: f64,
    /// Maximum tolerated `|yield_3d - yield_1d| * 1e6` [ppm].
    pub max_abs_delta_yield_ppm: f64,
}

impl Default for ModelFormRefusalThresholds {
    fn default() -> Self {
        Self {
            max_abs_delta_t_core_k: 4.0,
            max_abs_delta_t_corner_k: 10.0,
            max_abs_delta_e_browning: 3.5,
            max_abs_delta_yield_ppm: 25_000.0,
        }
    }
}

impl ModelFormRefusalThresholds {
    /// Validate strictly positive refusal thresholds.
    pub fn validate(&self) -> Result<(), PorousError> {
        check_pos(
            "thresholds.max_abs_delta_t_core_k",
            self.max_abs_delta_t_core_k,
        )?;
        check_pos(
            "thresholds.max_abs_delta_t_corner_k",
            self.max_abs_delta_t_corner_k,
        )?;
        check_pos(
            "thresholds.max_abs_delta_e_browning",
            self.max_abs_delta_e_browning,
        )?;
        check_pos(
            "thresholds.max_abs_delta_yield_ppm",
            self.max_abs_delta_yield_ppm,
        )?;
        Ok(())
    }
}

/// Configuration for sweeping 3D-vs-1D model-form error across aspect ratios `L / H`.
#[derive(Debug, Clone, PartialEq)]
pub struct AspectRatioBandConfig {
    /// Shared material, transport, ALE, and kinetics specification.
    pub material: PorousMaterialSpec,
    /// Anisotropic deformation specification for the 3D authority runs.
    pub anisotropic: AnisotropicDeformationSpec,
    /// Vertical thickness `H` [m].
    pub height_m: f64,
    /// Aspect ratios `L / H` to sweep (e.g. `[1.0, 2.0, 3.0, 5.0, 8.0, 10.0]`).
    pub aspect_ratios: Vec<f64>,
    /// 3D grid resolution along `x`.
    pub nx: usize,
    /// 3D grid resolution along `y`.
    pub ny: usize,
    /// Grid resolution along thickness `z` (shared identically by 1D and 3D!).
    pub nz: usize,
    /// Total cooking/heating duration [s].
    pub duration_s: f64,
    /// Fixed macro time step `dt_s` [s].
    pub dt_s: f64,
    /// Uniform initial temperature [K].
    pub initial_temp_k: f64,
    /// Bottom boundary condition (`z_neg`, shared by 1D inner and 3D bottom).
    pub z_neg_bc: FaceFluxMode,
    /// Top boundary condition (`z_pos`, shared by 1D outer and 3D top).
    pub z_pos_bc: FaceFluxMode,
    /// Side-wall boundary condition active in 3D (`x_neg`, `x_pos`, `y_neg`, `y_pos`).
    pub side_bc: FaceFluxMode,
    /// Model-form refusal thresholds triggering escalation from 1D to 3D.
    pub thresholds: ModelFormRefusalThresholds,
}

/// Signed 3D-minus-1D model-form error sample at one aspect ratio `L / H`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AspectRatioDeltaSample {
    /// Aspect ratio `L / H`.
    pub aspect_ratio_l_over_h: f64,
    /// Signed core temperature delta `T_core_3d - T_core_1d` [K].
    pub delta_t_core_k: f64,
    /// Signed corner-vs-surface temperature delta `T_corner_3d - T_surface_1d` [K].
    pub delta_t_corner_k: f64,
    /// Signed corner-vs-surface Maillard browning delta `DeltaE_corner_3d - DeltaE_surface_1d`.
    pub delta_e_browning: f64,
    /// Signed mass-yield delta `(yield_3d - yield_1d) * 1e6` [ppm].
    pub delta_yield_ppm: f64,
    /// Peak steak curling curvature [1/m] observed during the 3D run.
    pub max_curling_curvature_1_per_m: f64,
    /// Peak tip lift [mm] observed during the 3D run.
    pub max_tip_lift_mm: f64,
    /// Worst mass/enthalpy conservation defect across all steps of this 3D run.
    pub max_conservation_defect: f64,
    /// `true` if any model-form error exceeds `thresholds` (1D must refuse and escalate!).
    pub escalate_to_3d: bool,
}

/// Complete aspect-ratio sweep report consumed downstream by `KM9.3` (`kitchen-claims.json`).
#[derive(Debug, Clone, PartialEq)]
pub struct RefusalBandReport {
    /// Per-aspect-ratio signed 3D-vs-1D deltas in caller-supplied order.
    pub samples: Vec<AspectRatioDeltaSample>,
    /// Smallest tested aspect ratio `L / H` where 1D stays inside all refusal bands
    /// (`None` if every tested ratio required 3D escalation).
    pub critical_aspect_ratio_l_over_h: Option<f64>,
    /// Number of time steps executed per aspect ratio.
    pub steps_per_case: usize,
    /// Control volumes per 3D authority run.
    pub cells_per_3d_run: usize,
    /// Worst conservation defect across the entire sweep.
    pub max_conservation_defect: f64,
}

/// Run the deterministic 1D-vs-3D model-form refusal-band extraction sweep across
/// aspect ratios `L / H`, computing signed `(Delta_T_core, Delta_T_corner,
/// Delta_E_browning, Delta_yield_ppm)` ready for `KM9.3`.
pub fn extract_aspect_ratio_refusal_bands(
    config: &AspectRatioBandConfig,
    cx: &Cx<'_>,
) -> Result<RefusalBandReport, PorousError> {
    cx.checkpoint()?;
    config.material.validate()?;
    config.anisotropic.validate()?;
    config.thresholds.validate()?;
    check_pos("band.height_m", config.height_m)?;
    check_pos("band.duration_s", config.duration_s)?;
    check_pos("band.dt_s", config.dt_s)?;
    check_pos("band.initial_temp_k", config.initial_temp_k)?;
    if config.aspect_ratios.is_empty() || config.nz < 2 {
        return Err(PorousError::InvalidConfig {
            parameter: "band.config",
            reason: "aspect_ratios must be non-empty and nz must be >= 2",
        });
    }
    for &ar in &config.aspect_ratios {
        check_pos("band.aspect_ratio", ar)?;
    }

    let steps = ((config.duration_s / config.dt_s).round().max(1.0)) as usize;
    let dt = config.duration_s / (steps as f64);

    // Run 1D reference once on matching thickness H and cell count nz.
    let solver_1d = PorousSolver1d::new(
        Geometry1d::Slab {
            area_m2: 1.0,
            thickness_m: config.height_m,
        },
        config.nz,
        config.material.clone(),
        StepConfig1d {
            theta: 1.0,
            ..StepConfig1d::default()
        },
    )?;
    let mut state_1d = solver_1d.initial_uniform_state(config.initial_temp_k, 0.0)?;
    let bc_1d = BoundaryCondition1d {
        inner: config.z_neg_bc,
        outer: config.z_pos_bc,
    };
    for _ in 0..steps {
        cx.checkpoint()?;
        let (next, _) = solver_1d.advance_step(&state_1d, dt, bc_1d, None, cx)?;
        state_1d = next;
    }
    let core_1d_idx = config.nz / 2;
    let surf_1d_idx = config.nz - 1;
    let t_core_1d = state_1d.cells[core_1d_idx].temperature_k;
    let t_surf_1d = state_1d.cells[surf_1d_idx].temperature_k;
    let de_surf_1d = state_1d.cells[surf_1d_idx]
        .kinetics
        .maillard_delta_e(&config.material.kinetics.maillard);
    let yield_1d = state_1d.yield_ratio();

    let mut samples = Vec::with_capacity(config.aspect_ratios.len());
    let mut worst_defect = 0.0_f64;
    let mut critical: Option<f64> = None;

    for &ar in &config.aspect_ratios {
        let sample = evaluate_aspect_ratio_sample(
            config,
            ar,
            steps,
            dt,
            (t_core_1d, t_surf_1d, de_surf_1d, yield_1d),
            cx,
        )?;
        worst_defect = worst_defect.max(sample.max_conservation_defect);
        if !sample.escalate_to_3d {
            critical = Some(critical.map_or(ar, |prev| prev.min(ar)));
        }
        samples.push(sample);
    }

    Ok(RefusalBandReport {
        samples,
        critical_aspect_ratio_l_over_h: critical,
        steps_per_case: steps,
        cells_per_3d_run: config.nx * config.ny * config.nz,
        max_conservation_defect: worst_defect,
    })
}

fn evaluate_aspect_ratio_sample(
    config: &AspectRatioBandConfig,
    ar: f64,
    steps: usize,
    dt: f64,
    ref_1d: (f64, f64, f64, f64),
    cx: &Cx<'_>,
) -> Result<AspectRatioDeltaSample, PorousError> {
    cx.checkpoint()?;
    let (t_core_1d, t_surf_1d, de_surf_1d, yield_1d) = ref_1d;
    let l_side = ar * config.height_m;
    let geom_3d = Geometry3d::HexBox3d {
        lx_m: l_side,
        ly_m: l_side,
        lz_m: config.height_m,
        nx: config.nx,
        ny: config.ny,
        nz: config.nz,
    };
    let solver_3d = PorousSolver3d::new(
        geom_3d,
        config.material.clone(),
        config.anisotropic,
        StepConfig3d {
            theta: 1.0,
            ..StepConfig3d::default()
        },
    )?;
    let mut state_3d = solver_3d.initial_uniform_state(config.initial_temp_k, 0.0)?;
    let bc_3d = BoundaryCondition3d {
        x_neg: config.side_bc,
        x_pos: config.side_bc,
        y_neg: config.side_bc,
        y_pos: config.side_bc,
        z_neg: config.z_neg_bc,
        z_pos: config.z_pos_bc,
    };
    let mut max_curl = 0.0_f64;
    let mut max_tip = 0.0_f64;
    let mut case_defect = 0.0_f64;
    for _ in 0..steps {
        cx.checkpoint()?;
        let (next, rec) = solver_3d.advance_step(&state_3d, dt, bc_3d, None, cx)?;
        max_curl = max_curl.max(rec.curling.curvature_1_per_m.abs());
        max_tip = max_tip.max(rec.curling.tip_lift_mm);
        case_defect = case_defect
            .max(rec.mass_conservation_defect)
            .max(rec.enthalpy_conservation_defect);
        state_3d = next;
    }

    let core_cell = &state_3d.cells[geom_3d.core_index()];
    let corner_cell = &state_3d.cells[geom_3d.corner_index()];
    let delta_t_core_k = core_cell.temperature_k - t_core_1d;
    let delta_t_corner_k = corner_cell.temperature_k - t_surf_1d;
    let de_corner_3d = corner_cell
        .kinetics
        .maillard_delta_e(&config.material.kinetics.maillard);
    let delta_e_browning = de_corner_3d - de_surf_1d;
    let delta_yield_ppm = (state_3d.yield_ratio() - yield_1d) * 1.0e6;
    let escalate = delta_t_core_k.abs() > config.thresholds.max_abs_delta_t_core_k
        || delta_t_corner_k.abs() > config.thresholds.max_abs_delta_t_corner_k
        || delta_e_browning.abs() > config.thresholds.max_abs_delta_e_browning
        || delta_yield_ppm.abs() > config.thresholds.max_abs_delta_yield_ppm;

    Ok(AspectRatioDeltaSample {
        aspect_ratio_l_over_h: ar,
        delta_t_core_k,
        delta_t_corner_k,
        delta_e_browning,
        delta_yield_ppm,
        max_curling_curvature_1_per_m: max_curl,
        max_tip_lift_mm: max_tip,
        max_conservation_defect: case_defect,
        escalate_to_3d: escalate,
    })
}

// ---------------------------------------------------------------------------
// Internal helpers, matrix-free LinearOp, and Jacobi FlexiblePreconditioner
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct InteriorFace3d {
    left: usize,
    right: usize,
    area_m2: f64,
    d_left_m: f64,
    d_right_m: f64,
}

#[derive(Clone, Copy)]
struct BoundaryFace3d {
    cell: usize,
    mode: FaceFluxMode,
    area_m2: f64,
    half_dx_m: f64,
}

#[derive(Clone, Copy)]
struct CellTransport3d {
    s_w: f64,
    s_e: f64,
    p_g: f64,
    p_exp: f64,
    k_rw: f64,
    k_rg: f64,
    s_o: f64,
    phi_sg: f64,
    v_gas: f64,
    m_gas: f64,
    rho_g: f64,
    y_v: f64,
    y_co2: f64,
    y_etoh: f64,
    rho_s_bulk: f64,
}

#[derive(Clone, Copy)]
struct ThermalSolveOut3d {
    boundary_heat_in_j: f64,
    residual: f64,
    newton_iters: usize,
    krylov_iters: usize,
}

struct AsymmetricStencilLinearOp<'a> {
    diag: &'a [f64],
    /// `(u, v, w_uv, w_vu)` where row `u` subtracts `w_uv * x[v]` and row `v` subtracts `w_vu * x[u]`.
    edges: &'a [(usize, usize, f64, f64)],
}

impl LinearOp for AsymmetricStencilLinearOp<'_> {
    fn n(&self) -> usize {
        self.diag.len()
    }

    fn apply(&self, x: &[f64], y: &mut [f64]) {
        for (i, slot) in y.iter_mut().enumerate() {
            *slot = self.diag[i] * x[i];
        }
        for &(u, v, w_uv, w_vu) in self.edges {
            y[u] -= w_uv * x[v];
            y[v] -= w_vu * x[u];
        }
    }

    fn apply_transpose(&self, x: &[f64], y: &mut [f64]) {
        for (i, slot) in y.iter_mut().enumerate() {
            *slot = self.diag[i] * x[i];
        }
        for &(u, v, w_uv, w_vu) in self.edges {
            y[u] -= w_vu * x[v];
            y[v] -= w_uv * x[u];
        }
    }

    fn apply_controlled(
        &self,
        x: &[f64],
        y: &mut [f64],
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<(), OperatorApplyError> {
        let n = self.diag.len();
        if x.len() != n {
            return Err(OperatorApplyError::DimensionMismatch {
                buffer: "input",
                expected: n,
                actual: x.len(),
            });
        }
        if y.len() != n {
            return Err(OperatorApplyError::DimensionMismatch {
                buffer: "output",
                expected: n,
                actual: y.len(),
            });
        }
        if cancelled() {
            return Err(OperatorApplyError::Interrupted);
        }
        for (i, slot) in y.iter_mut().enumerate() {
            *slot = self.diag[i] * x[i];
        }
        for (idx, &(u, v, w_uv, w_vu)) in self.edges.iter().enumerate() {
            if idx.is_multiple_of(64) && cancelled() {
                return Err(OperatorApplyError::Interrupted);
            }
            y[u] -= w_uv * x[v];
            y[v] -= w_vu * x[u];
        }
        if cancelled() {
            return Err(OperatorApplyError::Interrupted);
        }
        Ok(())
    }
}

struct StencilLinearOp<'a> {
    diag: &'a [f64],
    edges: &'a [(usize, usize, f64)],
}

impl LinearOp for StencilLinearOp<'_> {
    fn n(&self) -> usize {
        self.diag.len()
    }

    fn apply(&self, x: &[f64], y: &mut [f64]) {
        for (i, slot) in y.iter_mut().enumerate() {
            *slot = self.diag[i] * x[i];
        }
        for &(u, v, w) in self.edges {
            y[u] -= w * x[v];
            y[v] -= w * x[u];
        }
    }

    fn apply_transpose(&self, x: &[f64], y: &mut [f64]) {
        // Exact symmetric 7-point structured harmonic-conductance stencil: A^T == A.
        self.apply(x, y);
    }

    fn apply_controlled(
        &self,
        x: &[f64],
        y: &mut [f64],
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<(), OperatorApplyError> {
        let n = self.diag.len();
        if x.len() != n {
            return Err(OperatorApplyError::DimensionMismatch {
                buffer: "input",
                expected: n,
                actual: x.len(),
            });
        }
        if y.len() != n {
            return Err(OperatorApplyError::DimensionMismatch {
                buffer: "output",
                expected: n,
                actual: y.len(),
            });
        }
        if cancelled() {
            return Err(OperatorApplyError::Interrupted);
        }
        for (i, slot) in y.iter_mut().enumerate() {
            *slot = self.diag[i] * x[i];
        }
        for (idx, &(u, v, w)) in self.edges.iter().enumerate() {
            if idx.is_multiple_of(64) && cancelled() {
                return Err(OperatorApplyError::Interrupted);
            }
            y[u] -= w * x[v];
            y[v] -= w * x[u];
        }
        if cancelled() {
            return Err(OperatorApplyError::Interrupted);
        }
        Ok(())
    }
}

struct JacobiPrecond<'a> {
    inv_diag: &'a [f64],
}

impl FlexiblePreconditioner for JacobiPrecond<'_> {
    fn apply(&self, _logical_iteration: usize, residual: &[f64], output: &mut [f64]) {
        for ((out, &r), &inv_d) in output.iter_mut().zip(residual).zip(self.inv_diag) {
            *out = inv_d * r;
        }
    }
}

fn scale_cell_volume(template: &PorousCellState, ratio: f64) -> PorousCellState {
    PorousCellState {
        volume_m3: template.volume_m3 * ratio,
        m_s: template.m_s * ratio,
        m_sugar: template.m_sugar * ratio,
        m_w: template.m_w * ratio,
        m_ice: template.m_ice * ratio,
        m_v: template.m_v * ratio,
        m_a: template.m_a * ratio,
        m_o: template.m_o * ratio,
        m_co2: template.m_co2 * ratio,
        m_etoh_l: template.m_etoh_l * ratio,
        m_etoh_v: template.m_etoh_v * ratio,
        total_enthalpy_j: template.total_enthalpy_j * ratio,
        temperature_k: template.temperature_k,
        kinetics: template.kinetics,
    }
}

fn limit_graph_transfers(faces: &[InteriorFace3d], dm_faces: &mut [f64], cell_masses: &[f64]) {
    let n = cell_masses.len();
    let mut out_tot = vec![0.0; n];
    for (f, &dm) in faces.iter().zip(dm_faces.iter()) {
        if dm > 0.0 {
            out_tot[f.left] += dm;
        } else if dm < 0.0 {
            out_tot[f.right] += -dm;
        }
    }
    let mut scale = vec![1.0; n];
    for ((s, &m), &out) in scale.iter_mut().zip(cell_masses).zip(&out_tot) {
        let avail = 0.85 * m.max(0.0);
        if out > avail && out > 0.0 {
            *s = avail / out;
        }
    }
    for (f, dm) in faces.iter().zip(dm_faces.iter_mut()) {
        if *dm > 0.0 {
            *dm *= scale[f.left];
        } else if *dm < 0.0 {
            *dm *= scale[f.right];
        }
    }
}

fn apply_pair_transfer(
    dm: f64,
    h_l: f64,
    h_r: f64,
    cells: &mut [PorousCellState],
    u: usize,
    v: usize,
    field: impl Fn(&mut PorousCellState) -> &mut f64,
) {
    let m_u_avail = *field(&mut cells[u]);
    let m_v_avail = *field(&mut cells[v]);
    let dm_eff = if dm >= 0.0 {
        dm.min(m_u_avail)
    } else {
        dm.max(-m_v_avail)
    };
    let h_up = if dm_eff >= 0.0 { h_l } else { h_r };
    {
        let cu = &mut cells[u];
        let m_u = field(cu);
        *m_u = (*m_u - dm_eff).max(0.0);
        cu.total_enthalpy_j -= dm_eff * h_up;
    }
    {
        let cv = &mut cells[v];
        let m_v = field(cv);
        *m_v = (*m_v + dm_eff).max(0.0);
        cv.total_enthalpy_j += dm_eff * h_up;
    }
}

fn thermal_face_bc_3d(
    mode: FaceFluxMode,
    area_m2: f64,
    half_dx_m: f64,
    k_cell: f64,
) -> (f64, f64, f64) {
    match mode {
        FaceFluxMode::Insulated => (0.0, 300.0, 0.0),
        FaceFluxMode::Dirichlet { t_surface_k, .. } => {
            (area_m2 * k_cell / half_dx_m.max(1.0e-12), t_surface_k, 0.0)
        }
        FaceFluxMode::Convective {
            h_conv_w_m2_k,
            t_ambient_k,
            q_rad_w_m2,
            ..
        } => {
            let u_eff = if h_conv_w_m2_k > 0.0 {
                1.0 / (1.0 / h_conv_w_m2_k + half_dx_m / k_cell.max(1.0e-12))
            } else {
                0.0
            };
            let fixed_power_w = if q_rad_w_m2 == 0.0 {
                0.0
            } else {
                let g_int = k_cell.max(1.0e-12) / half_dx_m.max(1.0e-12);
                area_m2 * q_rad_w_m2 * (g_int / (h_conv_w_m2_k + g_int).max(1.0e-12))
            };
            (area_m2 * u_eff, t_ambient_k, fixed_power_w)
        }
        FaceFluxMode::PrescribedHeat { q_in_w } => (0.0, 300.0, q_in_w),
    }
}

fn luikov_face_bc_3d(
    mode: FaceFluxMode,
    area_m2: f64,
    half_dx_m: f64,
    rho_s_bulk: f64,
    d_m: f64,
) -> (f64, f64, Option<f64>) {
    match mode {
        FaceFluxMode::Dirichlet {
            t_surface_k,
            x_w_surface: Some(x_s),
        } => (
            area_m2 * rho_s_bulk * d_m / half_dx_m.max(1.0e-12),
            x_s,
            Some(t_surface_k),
        ),
        FaceFluxMode::Convective {
            luikov_mass_transfer: Some((h_m, x_eq)),
            ..
        } if h_m > 0.0 => {
            let u_m = 1.0 / (1.0 / h_m + half_dx_m / d_m.max(1.0e-18));
            (area_m2 * rho_s_bulk * u_m, x_eq, None)
        }
        _ => (0.0, 0.0, None),
    }
}

fn build_ports_3d(
    n_foot: usize,
    n_cells: usize,
    include_volumetric_heat: bool,
) -> Result<(Vec<PortSpec>, PortIndices3d), PorousError> {
    let mut ports = Vec::new();
    let foot_w = NonZeroUsize::new(n_foot).ok_or(PorousError::InvalidConfig {
        parameter: "n_foot",
        reason: "footprint width must be nonzero",
    })?;
    let bottom_heat = ports.len();
    let bot_id = StableId::new("bottom_heat_field").map_err(|_| PorousError::InvalidConfig {
        parameter: "bottom_heat_field",
        reason: "failed to build stable id",
    })?;
    ports.push(PortSpec::heat_field(bot_id, PortRole::FlowIn, foot_w)?);

    let top_heat = ports.len();
    let top_id = StableId::new("top_heat_field").map_err(|_| PorousError::InvalidConfig {
        parameter: "top_heat_field",
        reason: "failed to build stable id",
    })?;
    ports.push(PortSpec::heat_field(top_id, PortRole::FlowIn, foot_w)?);

    let gas_stream = ports.len();
    let gas_id = StableId::new("surface_gas_stream").map_err(|_| PorousError::InvalidConfig {
        parameter: "surface_gas_stream",
        reason: "failed to build stable id",
    })?;
    ports.push(PortSpec::identified_stream(
        gas_id,
        PortRole::FlowIn,
        kitchen_gas_v1()?,
    )?);

    let volumetric_heat = if include_volumetric_heat {
        let idx = ports.len();
        let vol_id = StableId::new("volumetric_heat").map_err(|_| PorousError::InvalidConfig {
            parameter: "volumetric_heat",
            reason: "failed to build stable id",
        })?;
        let vol_w = NonZeroUsize::new(n_cells).ok_or(PorousError::InvalidConfig {
            parameter: "n_cells",
            reason: "volumetric_heat width must be nonzero",
        })?;
        ports.push(PortSpec::heat_field(vol_id, PortRole::FlowIn, vol_w)?);
        Some(idx)
    } else {
        None
    };

    let probes = ports.len();
    let probes_id = StableId::new("probes").map_err(|_| PorousError::InvalidConfig {
        parameter: "probes",
        reason: "failed to build stable id",
    })?;
    let probe_w = NonZeroUsize::new(PROBE_COUNT_3D).ok_or(PorousError::InvalidConfig {
        parameter: "probes",
        reason: "probe width must be nonzero",
    })?;
    ports.push(PortSpec::signal_out(probes_id, probe_w));

    Ok((
        ports,
        PortIndices3d {
            bottom_heat,
            top_heat,
            gas_stream,
            volumetric_heat,
            probes,
        },
    ))
}

fn apply_gas_stream_3d(
    cells: &mut [PorousCellState],
    geom: Geometry3d,
    gas_in: &[f64],
    old_aux: [f64; AUX_GAS_COUNT_3D],
    dt_s: f64,
) -> Result<(f64, [f64; AUX_GAS_COUNT_3D]), PorousError> {
    let m_tot = gas_in[STREAM_MASS_RATE];
    let h_rate = gas_in[STREAM_ENTHALPY_RATE];
    let species = &gas_in[STREAM_CARRIED..];
    let sp_sum: f64 = species.iter().sum();
    let tol = 1.0e-9 * m_tot.abs().max(sp_sum.abs()).max(1.0);
    if (m_tot - sp_sum).abs() > tol {
        return Err(PorousError::InconsistentStreamMassFlow {
            port: "surface_gas_stream",
            declared_total_kg_s: m_tot,
            species_sum_kg_s: sp_sum,
        });
    }
    let mut next_aux = old_aux;
    let mut air_rate = 0.0;
    for ((dst, &old_v), &rate) in next_aux.iter_mut().zip(&old_aux).zip(&species[3..]) {
        let nv = old_v + dt_s * rate;
        if nv < -1.0e-12 {
            return Err(PorousError::DepletedInventory {
                cell: cells.len() - 1,
                species: "aux_gas",
            });
        }
        *dst = nv.max(0.0);
        air_rate += rate;
    }

    // Distribute boundary gas stream uniformly across top-layer cells.
    let n = cells.len();
    let n_foot = geom.footprint_cells();
    let top_base = n - n_foot;
    let inv_f = 1.0 / (n_foot as f64);
    let dm_v = dt_s * species[0] * inv_f;
    let dm_e = dt_s * species[1] * inv_f;
    let dm_c = dt_s * species[2] * inv_f;
    let dm_a = dt_s * air_rate * inv_f;
    let dh = dt_s * h_rate * inv_f;

    for (offset, cell) in cells[top_base..].iter_mut().enumerate() {
        for (name, slot, dm) in [
            ("m_v", &mut cell.m_v, dm_v),
            ("m_etoh_v", &mut cell.m_etoh_v, dm_e),
            ("m_co2", &mut cell.m_co2, dm_c),
            ("m_a", &mut cell.m_a, dm_a),
        ] {
            let nv = *slot + dm;
            if nv < -1.0e-12 {
                return Err(PorousError::DepletedInventory {
                    cell: top_base + offset,
                    species: name,
                });
            }
            *slot = nv.max(0.0);
        }
        cell.total_enthalpy_j += dh;
    }
    Ok((h_rate, next_aux))
}

fn summarize_top_gas_linear(
    top_cells: &[PorousCellState],
    aux_gas: &[f64; AUX_GAS_COUNT_3D],
    rho_s: f64,
) -> (f64, f64, f64, [f64; 9]) {
    let mut m_v = 0.0;
    let mut m_e = 0.0;
    let mut m_c = 0.0;
    let mut m_a = 0.0;
    let mut v_gas = 0.0;
    for c in top_cells {
        m_v += c.m_v;
        m_e += c.m_etoh_v;
        m_c += c.m_co2;
        m_a += c.m_a;
        v_gas += (c.porosity(rho_s) * c.saturations(rho_s).3 * c.volume_m3).max(1.0e-18);
    }
    let m_tot = (m_v + m_e + m_c + m_a).max(1.0e-18);
    let y_v = m_v / m_tot;
    let y_e = m_e / m_tot;
    let y_c = m_c / m_tot;
    let y_a = m_a / m_tot;
    let aux_sum = aux_gas.iter().sum::<f64>().max(1.0e-18);
    let mut gas_y = [0.0; 9];
    gas_y[0] = y_v;
    gas_y[1] = y_e;
    gas_y[2] = y_c;
    for (dst, &av) in gas_y[3..].iter_mut().zip(aux_gas) {
        *dst = y_a * (av / aux_sum);
    }
    let n_mol = m_v / MOLAR_MASS_H2O_KG_MOL
        + m_e / MOLAR_MASS_ETOH_KG_MOL
        + m_c / MOLAR_MASS_CO2_KG_MOL
        + m_a / crate::kinetics::MOLAR_MASS_AIR_KG_MOL;
    let p_coeff = (n_mol * UNIVERSAL_GAS_CONSTANT_J_MOL_K) / v_gas.max(1.0e-18);
    let h_ref = y_v * crate::solver1d::H2O_VAPOR_FORMATION_ENTHALPY_298K_J_KG
        + y_e * ETOH_VAPOR_FORMATION_ENTHALPY_298K_J_KG
        + y_c * CO2_GAS_FORMATION_ENTHALPY_298K_J_KG;
    let cp_mix = y_v * CP_VAPOR_J_KG_K
        + y_e * CP_ETOH_VAP_J_KG_K
        + y_c * CP_CO2_J_KG_K
        + y_a * CP_DRY_AIR_J_KG_K;
    (p_coeff, h_ref, cp_mix, gas_y)
}

fn build_pan_conductance_graph(
    geom: Geometry3d,
    food_dims: &[[f64; 3]],
    footprint_areas: &[f64],
    pan: PanSubstrate3dConfig,
) -> (Vec<(usize, usize, f64)>, Vec<f64>) {
    let (nx, ny, _) = geom.dims();
    let n_foot = nx * ny;
    let n_pan = n_foot * pan.nz_pan;
    let dz_pan = pan.thickness_m / (pan.nz_pan as f64);
    let mut edges = Vec::with_capacity(3 * n_pan);
    let mut diag = vec![0.0; n_pan];

    for kp in 0..pan.nz_pan {
        for j in 0..ny {
            for i in 0..nx {
                let b = j * nx + i;
                let u = kp * n_foot + b;
                let du = food_dims[geom.idx(i, j, 0)];
                if i + 1 < nx {
                    let v = kp * n_foot + j * nx + (i + 1);
                    let area = match geom {
                        Geometry3d::Axisymmetric2d { radius_m, nr, .. } => {
                            let r_face = ((i + 1) as f64) * (radius_m / (nr as f64));
                            2.0 * PI * r_face * dz_pan
                        }
                        Geometry3d::HexBox3d { .. } => du[1] * dz_pan,
                    };
                    let g = pan.k_w_m_k * area / du[0].max(1.0e-12);
                    edges.push((u, v, g));
                    diag[u] += g;
                    diag[v] += g;
                }
                if j + 1 < ny {
                    let v = kp * n_foot + (j + 1) * nx + i;
                    let g = pan.k_w_m_k * (du[0] * dz_pan) / du[1].max(1.0e-12);
                    edges.push((u, v, g));
                    diag[u] += g;
                    diag[v] += g;
                }
                if kp + 1 < pan.nz_pan {
                    let v = (kp + 1) * n_foot + b;
                    let g = pan.k_w_m_k * footprint_areas[b] / dz_pan.max(1.0e-12);
                    edges.push((u, v, g));
                    diag[u] += g;
                    diag[v] += g;
                }
            }
        }
    }
    (edges, diag)
}

fn eval_graph_power(edges: &[(usize, usize, f64)], temps: &[f64]) -> Vec<f64> {
    let mut power = vec![0.0; temps.len()];
    for &(u, v, g) in edges {
        let q = g * (temps[v] - temps[u]);
        power[u] += q;
        power[v] -= q;
    }
    power
}

fn validate_face_bc_3d(name: &'static str, mode: FaceFluxMode) -> Result<(), PorousError> {
    match mode {
        FaceFluxMode::Insulated => Ok(()),
        FaceFluxMode::Dirichlet {
            t_surface_k,
            x_w_surface,
        } => {
            check_pos(name, t_surface_k)?;
            if let Some(xw) = x_w_surface {
                check_nonneg(name, xw)?;
            }
            Ok(())
        }
        FaceFluxMode::Convective {
            h_conv_w_m2_k,
            t_ambient_k,
            h_mass_m_s,
            p_vapor_ambient_pa,
            p_ambient_pa,
            oil_transfer_conductance_m_per_pa_s,
            luikov_mass_transfer,
            q_rad_w_m2,
            ..
        } => {
            check_nonneg(name, h_conv_w_m2_k)?;
            check_pos(name, t_ambient_k)?;
            check_nonneg(name, h_mass_m_s)?;
            check_nonneg(name, p_vapor_ambient_pa)?;
            check_pos(name, p_ambient_pa)?;
            check_nonneg(name, oil_transfer_conductance_m_per_pa_s)?;
            check_finite(name, q_rad_w_m2)?;
            if let Some((hm, xeq)) = luikov_mass_transfer {
                check_nonneg(name, hm)?;
                check_nonneg(name, xeq)?;
            }
            Ok(())
        }
        FaceFluxMode::PrescribedHeat { q_in_w } => {
            check_finite(name, q_in_w)?;
            Ok(())
        }
    }
}

fn check_finite(quantity: &'static str, value: f64) -> Result<f64, PorousError> {
    if !value.is_finite() {
        return Err(PorousError::InvalidScalar {
            quantity,
            value,
            reason: "must be finite",
        });
    }
    Ok(value)
}

fn check_nonneg(quantity: &'static str, value: f64) -> Result<f64, PorousError> {
    check_finite(quantity, value)?;
    if value < 0.0 {
        return Err(PorousError::InvalidScalar {
            quantity,
            value,
            reason: "must be nonnegative",
        });
    }
    Ok(value)
}

fn check_pos(quantity: &'static str, value: f64) -> Result<f64, PorousError> {
    check_finite(quantity, value)?;
    if value <= 0.0 {
        return Err(PorousError::InvalidScalar {
            quantity,
            value,
            reason: "must be strictly positive",
        });
    }
    Ok(value)
}
