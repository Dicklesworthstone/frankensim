//! Aerodynamic and hydrodynamic ellipsoid and inertia-box fluid models with
//! exact 6×6 analytical velocity Jacobians (I8).
//!
//! Implements both MuJoCo 4.x fluid interaction models in deterministic pure Rust:
//! - **Inertia-box model** ([`InertiaBoxFluidBody`], [`inertia_box_fluid_wrench`],
//!   [`inertia_box_fluid_vel_jac`]): diagonalizes each link's validated
//!   [`SpatialInertia`] into its principal-inertia frame via
//!   `fs_la::polar3::symmetric_eigen3_so3`, extracts the exact equivalent uniform
//!   rectangular box dimensions `L_i = sqrt(6 (I_j + I_k - I_i) / m)`, and
//!   evaluates linear/angular Stokes viscous drag plus quadratic bluff-body drag.
//! - **Ellipsoid model** ([`EllipsoidFluidGeom`], [`ellipsoid_fluid_wrench`],
//!   [`ellipsoid_fluid_vel_jac`]): combines Lamb's potential-flow added-mass and
//!   added-inertia forces (via 15-point Gauss–Kronrod quadrature of the
//!   ellipsoidal integral `κ_i`), Stokes linear and angular viscosity, directional
//!   blunt + slender quadratic drag with projected cross-section `A_proj(v)`,
//!   Kutta–Joukowski circulation lift, and Magnus spin lift.
//!
//! Both models provide:
//! 1. Local 6D fluid wrench `[τ; f]` and exact analytical 6×6 velocity Jacobian
//!    `B = ∂[τ; f] / ∂[ω; v]`, verified against central finite differences.
//! 2. Exact dissipative projection ([`FluidJacobianMode::DragOnlyDissipative`]):
//!    excludes asymmetric lift and added-mass terms and projects the 3×3
//!    translational and rotational drag derivatives to the nearest symmetric
//!    negative-semidefinite matrix (Sylvester 3×3 `LDLᵀ` fast path with
//!    `symmetric_eigen3_so3` eigenvalue clamp fallback), guaranteeing
//!    unconditional positive-semidefinite implicit damping `M - h Jᵀ B J ≻ 0`.
//! 3. Generalized articulated projection ([`accumulate_fluid_forces_and_jacobians`])
//!    mapping per-geom and per-link wrenches and 6×6 local velocity Jacobians
//!    into generalized `qfrc_fluid` (`nv`) and optional dense `nv × nv`
//!    `qderiv_fluid` while honoring `tree_awake` sleep masks.

use core::f64::consts::PI;
use core::fmt;

use fs_ga::{Mat6, Quat, Se3, So3, Twist, Vec3, Wrench};
use fs_la::polar3::symmetric_eigen3_so3;
use fs_math::det;

use super::{ArticulatedError, ArticulatedModel, JointKind, Kinematics, SpatialInertia};

/// Numerical floor matching MuJoCo `mjMINVAL` for normalizing near-zero speeds
/// and projected areas without division by zero.
const MIN_VAL: f64 = 1.0e-15;

/// Denominator floor for Lamb virtual-mass and virtual-inertia ratios.
const BOUND_EPS: f64 = 1.0e-12;

const ZERO_VEC3: Vec3 = Vec3 {
    x: 0.0,
    y: 0.0,
    z: 0.0,
};
const UNIT_X: Vec3 = Vec3 {
    x: 1.0,
    y: 0.0,
    z: 0.0,
};
const UNIT_Y: Vec3 = Vec3 {
    x: 0.0,
    y: 1.0,
    z: 0.0,
};
const UNIT_Z: Vec3 = Vec3 {
    x: 0.0,
    y: 0.0,
    z: 1.0,
};

/// 15-point Gauss–Kronrod weights on `[0, 1]` for Lamb's added-mass integral.
const KRONROD_W: [f64; 15] = [
    0.011_467_66,
    0.031_546_05,
    0.052_395_01,
    0.070_326_63,
    0.084_502_36,
    0.095_175_29,
    0.102_216_47,
    0.104_741_07,
    0.102_216_47,
    0.095_175_29,
    0.084_502_36,
    0.070_326_63,
    0.052_395_01,
    0.031_546_05,
    0.011_467_66,
];

/// Change-of-variable abscissae `λ(x) = x³ / (1 - x)²` at the K15 nodes.
const KRONROD_L: [f64; 15] = [
    7.865_151_709_349_917e-8,
    1.734_797_691_390_727_4e-5,
    0.000_354_800_814_450_619_3,
    0.002_846_636_252_924_549,
    0.014_094_260_903_596_077,
    0.053_063_261_727_396_636,
    0.170_419_787_413_177_73,
    0.5,
    1.403_630_154_868_699_1,
    3.935_348_482_702_264_2,
    11.644_841_677_041_734,
    39.531_878_074_109_03,
    177.571_136_222_080_1,
    1_429.477_291_293_739_7,
    54_087.416_549_217_705,
];

/// Change-of-variable derivatives `dλ/dx` at the K15 nodes.
const KRONROD_D: [f64; 15] = [
    5.538_677_720_489_877e-5,
    0.002_080_868_285_293_228,
    0.016_514_126_520_723_166,
    0.072_619_003_443_708_77,
    0.239_852_434_018_626_02,
    0.686_831_824_902_072_5,
    1.855_112_951_918_289_4,
    5.0,
    14.060_031_152_313_941,
    43.289_412_396_110_09,
    156.585_463_763_971_12,
    747.982_608_530_502_4,
    5_827.404_295_002_711_5,
    116_754.019_794_451_2,
    25_482_945.327_264_845,
];

/// Refusal error for fluid medium, ellipsoid geom, or articulated fluid projection.
#[derive(Clone, Debug, PartialEq)]
pub enum FluidError {
    /// A parameter was non-finite or out of its physically admissible domain.
    InvalidParameter {
        /// Diagnostic field name.
        field: &'static str,
        /// Offending value.
        value: f64,
    },
    /// A geom referenced a link index outside `0..model.link_count()`.
    InvalidLink {
        /// Supplied link index.
        link: usize,
        /// Number of links in the articulated model.
        link_count: usize,
    },
    /// Output or input buffer length mismatch.
    LengthMismatch {
        /// Diagnostic field name.
        field: &'static str,
        /// Required length.
        expected: usize,
        /// Supplied length.
        actual: usize,
    },
    /// Principal inertia diagonalization or articulated kinematics failed.
    Articulated(ArticulatedError),
    /// Eigensolver refusal during inertia diagonalization or dissipative clamp.
    EigenFailed(&'static str),
}

impl fmt::Display for FluidError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter { field, value } => {
                write!(f, "invalid fluid parameter {field}={value}")
            }
            Self::InvalidLink { link, link_count } => {
                write!(f, "fluid geom link index {link} out of range 0..{link_count}")
            }
            Self::LengthMismatch {
                field,
                expected,
                actual,
            } => write!(f, "{field}: expected length {expected}, got {actual}"),
            Self::Articulated(err) => write!(f, "fluid articulated error: {err}"),
            Self::EigenFailed(reason) => write!(f, "fluid eigendecomposition failed: {reason}"),
        }
    }
}

impl std::error::Error for FluidError {}

impl From<ArticulatedError> for FluidError {
    fn from(value: ArticulatedError) -> Self {
        Self::Articulated(value)
    }
}

/// Ambient uniform fluid medium parameters (matching MJCF `<option density viscosity wind>`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidMedium {
    /// Medium mass density `ρ >= 0` `[kg/m³]` (e.g. `1.225` air, `1000.0` water).
    pub density_kg_m3: f64,
    /// Medium dynamic viscosity `μ >= 0` `[Pa·s]` (e.g. `1.81e-5` air, `1.002e-3` water).
    pub viscosity_pa_s: f64,
    /// Ambient uniform wind or current velocity in world coordinates `[m/s]`.
    pub wind_world_m_s: Vec3,
}

impl Default for FluidMedium {
    fn default() -> Self {
        Self::vacuum()
    }
}

impl FluidMedium {
    /// Zero-density, zero-viscosity vacuum (no fluid forces).
    #[must_use]
    pub const fn vacuum() -> Self {
        Self {
            density_kg_m3: 0.0,
            viscosity_pa_s: 0.0,
            wind_world_m_s: ZERO_VEC3,
        }
    }

    /// Standard sea-level dry air (`ρ = 1.225 kg/m³`, `μ = 1.81e-5 Pa·s`) with optional wind.
    #[must_use]
    pub const fn air(wind_world_m_s: Vec3) -> Self {
        Self {
            density_kg_m3: 1.225,
            viscosity_pa_s: 1.81e-5,
            wind_world_m_s,
        }
    }

    /// Fresh water at 20 °C (`ρ = 998.2 kg/m³`, `μ = 1.002e-3 Pa·s`) with optional current.
    #[must_use]
    pub const fn water(current_world_m_s: Vec3) -> Self {
        Self {
            density_kg_m3: 998.2,
            viscosity_pa_s: 1.002e-3,
            wind_world_m_s: current_world_m_s,
        }
    }

    /// Returns `true` when either density or viscosity is strictly positive.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.density_kg_m3 > 0.0 || self.viscosity_pa_s > 0.0
    }

    /// Validate that medium properties are finite and physically non-negative.
    ///
    /// # Errors
    /// Refuses NaN/infinite values or negative density/viscosity.
    pub fn validate(&self) -> Result<(), FluidError> {
        if !self.density_kg_m3.is_finite() || self.density_kg_m3 < 0.0 {
            return Err(FluidError::InvalidParameter {
                field: "fluid_medium.density_kg_m3",
                value: self.density_kg_m3,
            });
        }
        if !self.viscosity_pa_s.is_finite() || self.viscosity_pa_s < 0.0 {
            return Err(FluidError::InvalidParameter {
                field: "fluid_medium.viscosity_pa_s",
                value: self.viscosity_pa_s,
            });
        }
        for (idx, val) in [
            self.wind_world_m_s.x,
            self.wind_world_m_s.y,
            self.wind_world_m_s.z,
        ]
        .iter()
        .enumerate()
        {
            if !val.is_finite() {
                return Err(FluidError::InvalidParameter {
                    field: match idx {
                        0 => "fluid_medium.wind_world_m_s.x",
                        1 => "fluid_medium.wind_world_m_s.y",
                        _ => "fluid_medium.wind_world_m_s.z",
                    },
                    value: *val,
                });
            }
        }
        Ok(())
    }
}

/// Dimensionless aerodynamic/hydrodynamic coefficients for an ellipsoid fluid geom
/// (matching MuJoCo's `fluidcoef = [blunt, slender, angular, kutta, magnus]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EllipsoidFluidCoeffs {
    /// Master interaction scale (`0.0` disables ellipsoid fluid on this geom; default `1.0`).
    pub interaction_scale: f64,
    /// Blunt-body pressure drag coefficient `C_blunt >= 0` (MuJoCo default `0.5`).
    pub blunt_drag: f64,
    /// Slender-body viscous skin-friction drag coefficient `C_slender >= 0` (MuJoCo default `0.25`).
    pub slender_drag: f64,
    /// Angular quadratic drag coefficient `C_ang >= 0` (MuJoCo default `1.5`).
    pub angular_drag: f64,
    /// Kutta–Joukowski circulation lift coefficient `C_kutta >= 0` (MuJoCo default `1.0`).
    pub kutta_lift: f64,
    /// Magnus spin-lift coefficient `C_magnus >= 0` (MuJoCo default `1.0`).
    pub magnus_lift: f64,
}

impl Default for EllipsoidFluidCoeffs {
    fn default() -> Self {
        Self::mujoco_default()
    }
}

impl EllipsoidFluidCoeffs {
    /// MuJoCo's standard default ellipsoid fluid coefficients `[0.5, 0.25, 1.5, 1.0, 1.0]`
    /// with `interaction_scale = 1.0`.
    #[must_use]
    pub const fn mujoco_default() -> Self {
        Self {
            interaction_scale: 1.0,
            blunt_drag: 0.5,
            slender_drag: 0.25,
            angular_drag: 1.5,
            kutta_lift: 1.0,
            magnus_lift: 1.0,
        }
    }

    /// Construct from MuJoCo's 5-element `fluidcoef` array with `interaction_scale = 1.0`.
    #[must_use]
    pub const fn from_mujoco_array(c: [f64; 5]) -> Self {
        Self {
            interaction_scale: 1.0,
            blunt_drag: c[0],
            slender_drag: c[1],
            angular_drag: c[2],
            kutta_lift: c[3],
            magnus_lift: c[4],
        }
    }

    /// Validate that every coefficient is finite and non-negative.
    ///
    /// # Errors
    /// Refuses any NaN, infinite, or negative coefficient.
    pub fn validate(&self) -> Result<(), FluidError> {
        let checks = [
            ("ellipsoid_fluid.interaction_scale", self.interaction_scale),
            ("ellipsoid_fluid.blunt_drag", self.blunt_drag),
            ("ellipsoid_fluid.slender_drag", self.slender_drag),
            ("ellipsoid_fluid.angular_drag", self.angular_drag),
            ("ellipsoid_fluid.kutta_lift", self.kutta_lift),
            ("ellipsoid_fluid.magnus_lift", self.magnus_lift),
        ];
        for (field, value) in checks {
            if !value.is_finite() || value < 0.0 {
                return Err(FluidError::InvalidParameter { field, value });
            }
        }
        Ok(())
    }
}

/// Precomputed Lamb ellipsoidal added-mass / added-inertia properties for one
/// fluid-interacting geom attached to an articulated link.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EllipsoidFluidGeom {
    /// Owning articulated link index in `0..model.link_count()`.
    pub link: usize,
    /// Geom pose in owning link coordinates (`link_from_geom`).
    pub link_from_geom: Se3,
    /// Positive equivalent ellipsoid semi-axes `[dx, dy, dz]` `[m]`.
    pub semiaxes_m: [f64; 3],
    /// Dimensionless fluid drag/lift interaction coefficients.
    pub coeffs: EllipsoidFluidCoeffs,
    /// Precomputed normalized virtual mass `V * κ_i / (2 - κ_i)` `[m³]`
    /// (multiply by fluid density `ρ` to obtain `[kg]`).
    pub virtual_mass: [f64; 3],
    /// Precomputed normalized virtual inertia `V * I_fac_i / 5` `[m⁵]`
    /// (multiply by fluid density `ρ` to obtain `[kg·m²]`).
    pub virtual_inertia: [f64; 3],
}

impl EllipsoidFluidGeom {
    /// Construct and precompute Lamb's ellipsoidal added-mass and added-inertia
    /// tensors via 15-point Gauss–Kronrod quadrature.
    ///
    /// # Errors
    /// Refuses non-finite or non-positive semi-axes, or invalid coefficients.
    pub fn new(
        link: usize,
        link_from_geom: Se3,
        semiaxes_m: [f64; 3],
        coeffs: EllipsoidFluidCoeffs,
    ) -> Result<Self, FluidError> {
        coeffs.validate()?;
        for (idx, &s) in semiaxes_m.iter().enumerate() {
            if !s.is_finite() || s <= 0.0 {
                return Err(FluidError::InvalidParameter {
                    field: match idx {
                        0 => "ellipsoid_fluid.semiaxes_m[0]",
                        1 => "ellipsoid_fluid.semiaxes_m[1]",
                        _ => "ellipsoid_fluid.semiaxes_m[2]",
                    },
                    value: s,
                });
            }
        }
        let (virtual_mass, virtual_inertia) = compute_ellipsoid_virtual_inertia(semiaxes_m);
        Ok(Self {
            link,
            link_from_geom,
            semiaxes_m,
            coeffs,
            virtual_mass,
            virtual_inertia,
        })
    }
}

/// Precomputed equivalent inertia-box fluid descriptor for one articulated link
/// (MuJoCo `mj_inertiaBoxFluidModel`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InertiaBoxFluidBody {
    /// Pose of the body's principal-inertia CoM frame in link coordinates.
    pub link_from_principal_com: Se3,
    /// Equivalent uniform rectangular box full side lengths `[Lx, Ly, Lz]` `[m]`.
    pub box_lengths_m: [f64; 3],
}

impl InertiaBoxFluidBody {
    /// Derive the exact equivalent uniform rectangular box from a validated
    /// link [`SpatialInertia`].
    ///
    /// Diagonalizes `inertia_com = R_p diag(I_0, I_1, I_2) R_pᵀ` with `R_p ∈ SO(3)`
    /// and sets `L_i = sqrt(6 * max(MIN_VAL, I_j + I_k - I_i) / m)`.
    ///
    /// # Errors
    /// Refuses if eigendecomposition or `So3` construction fails.
    pub fn from_spatial_inertia(inertia: SpatialInertia) -> Result<Self, FluidError> {
        let m = inertia.mass();
        let com = inertia.center_of_mass();
        let ic = inertia.inertia_com().m;
        let sym = [
            [ic[0], 0.5 * (ic[1] + ic[3]), 0.5 * (ic[2] + ic[6])],
            [0.5 * (ic[1] + ic[3]), ic[4], 0.5 * (ic[5] + ic[7])],
            [0.5 * (ic[2] + ic[6]), 0.5 * (ic[5] + ic[7]), ic[8]],
        ];
        let eig = symmetric_eigen3_so3(&sym)
            .map_err(|_| FluidError::EigenFailed("inertia_com eigendecomposition failed"))?;
        let i0 = eig.eigenvalues[0];
        let i1 = eig.eigenvalues[1];
        let i2 = eig.eigenvalues[2];
        let lx = det::sqrt((i1 + i2 - i0).max(MIN_VAL) / m * 6.0);
        let ly = det::sqrt((i0 + i2 - i1).max(MIN_VAL) / m * 6.0);
        let lz = det::sqrt((i0 + i1 - i2).max(MIN_VAL) / m * 6.0);
        let q = eig.quaternion;
        let rot = So3::try_from_quat(Quat {
            w: q[0],
            x: q[1],
            y: q[2],
            z: q[3],
        })
        .map_err(|_| FluidError::EigenFailed("principal rotation not in SO(3)"))?;
        let link_from_principal_com = Se3::from_parts(rot, com)
            .map_err(|_| FluidError::EigenFailed("non-finite principal frame Se3"))?;
        Ok(Self {
            link_from_principal_com,
            box_lengths_m: [lx, ly, lz],
        })
    }
}

/// Controls which fluid velocity-derivative terms are assembled into `B = ∂lfrc / ∂lvel`
/// and generalized `qderiv_fluid = ∂qfrc_fluid / ∂qvel`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FluidJacobianMode {
    /// Do not assemble velocity Jacobians (forces only).
    None,
    /// Symmetric negative-semidefinite drag-only derivative (`flg_dragonly = 1` in MuJoCo):
    /// excludes asymmetric lift and added-mass terms and projects the 3×3 drag
    /// derivatives to the nearest symmetric NSD matrix so `M - h Jᵀ B J` stays SPD.
    DragOnlyDissipative,
    /// Full exact analytical velocity Jacobian including Stokes drag, quadratic drag,
    /// Kutta–Joukowski lift, Magnus lift, and added-mass Coriolis/Munk terms.
    Full,
}

/// Compute the 15-point Gauss–Kronrod quadrature for Lamb's ellipsoidal added-mass
/// integral `κ(dx, dy, dz)` along the first semi-axis `dx`.
///
/// For a sphere (`dx == dy == dz`), `κ = 2/3` and `κ / (2 - κ) = 1/2`.
///
/// Normalizes `(dx, dy, dz)` by `max(dx, dy, dz)` before quadrature (scale-invariant
/// by substitution `u = λ / s²`, matching MuJoCo `c5bb63c`) so `dx³ dy dz` never
/// overflows or underflows for extreme micro/macro body scales.
#[must_use]
pub fn added_mass_kappa(dx: f64, dy: f64, dz: f64) -> f64 {
    let s = dx.max(dy).max(dz);
    if !(s.is_finite() && s > 0.0) {
        return 0.0;
    }
    let inv_s = 1.0 / s;
    let rx = dx * inv_s;
    let ry = dy * inv_s;
    let rz = dz * inv_s;
    let rx2 = rx * rx;
    let ry2 = ry * ry;
    let rz2 = rz * rz;
    if !(rx2 > 0.0 && ry2 > 0.0 && rz2 > 0.0) {
        return 0.0;
    }
    let inv_dx2 = 1.0 / rx2;
    let inv_dy2 = 1.0 / ry2;
    let inv_dz2 = 1.0 / rz2;
    let scale = det::pow(rx * rx * rx * ry * rz, 0.4);
    let mut kappa = 0.0;
    for i in 0..15 {
        let lambda = scale * KRONROD_L[i];
        let tx = 1.0 + lambda * inv_dx2;
        let ty = 1.0 + lambda * inv_dy2;
        let tz = 1.0 + lambda * inv_dz2;
        let denom = tx * det::sqrt(tx * ty * tz);
        kappa += scale * KRONROD_D[i] / denom * KRONROD_W[i];
    }
    kappa * inv_dx2
}

/// Compute normalized Lamb virtual mass (`[m³]`) and virtual inertia (`[m⁵]`)
/// for an ellipsoid with positive semi-axes `[dx, dy, dz]`.
#[must_use]
pub fn compute_ellipsoid_virtual_inertia(semiaxes: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let dx = semiaxes[0];
    let dy = semiaxes[1];
    let dz = semiaxes[2];
    let volume = (4.0 / 3.0) * PI * dx * dy * dz;

    let kx = added_mass_kappa(dx, dy, dz);
    let ky = added_mass_kappa(dy, dz, dx);
    let kz = added_mass_kappa(dz, dx, dy);

    let yz = dy * dy - dz * dz;
    let zx = dz * dz - dx * dx;
    let xy = dx * dx - dy * dy;

    let ix_fac = yz * yz * (kz - ky).abs()
        / (2.0 * yz + (dy * dy + dz * dz) * (ky - kz))
            .abs()
            .max(BOUND_EPS);
    let iy_fac = zx * zx * (kx - kz).abs()
        / (2.0 * zx + (dz * dz + dx * dx) * (kz - kx))
            .abs()
            .max(BOUND_EPS);
    let iz_fac = xy * xy * (ky - kx).abs()
        / (2.0 * xy + (dx * dx + dy * dy) * (kx - ky))
            .abs()
            .max(BOUND_EPS);

    let virtual_mass = [
        volume * kx / (2.0 - kx).max(BOUND_EPS),
        volume * ky / (2.0 - ky).max(BOUND_EPS),
        volume * kz / (2.0 - kz).max(BOUND_EPS),
    ];
    let virtual_inertia = [
        volume * ix_fac / 5.0,
        volume * iy_fac / 5.0,
        volume * iz_fac / 5.0,
    ];
    (virtual_mass, virtual_inertia)
}

#[inline]
fn pow2(v: f64) -> f64 {
    v * v
}

#[inline]
fn pow4(v: f64) -> f64 {
    let v2 = v * v;
    v2 * v2
}

#[inline]
fn ellipsoid_max_moment(size: [f64; 3], dir: usize) -> f64 {
    let d0 = size[dir];
    let d1 = size[(dir + 1) % 3];
    let d2 = size[(dir + 2) % 3];
    (8.0 / 15.0) * PI * d0 * pow4(d1.max(d2))
}

#[inline]
fn vec3_norm(v: [f64; 3]) -> f64 {
    det::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Skew-symmetric matrix `[v]_×` such that `[v]_× u = v × u` (row-major 3×3).
#[inline]
fn skew3(v: [f64; 3]) -> [[f64; 3]; 3] {
    [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]]
}

/// Add a 3×3 block `d` into 6×6 row-major matrix `b` at row-block `row_blk` (`0..2`)
/// and column-block `col_blk` (`0..2`).
#[inline]
fn add_block(b: &mut [[f64; 6]; 6], d: [[f64; 3]; 3], row_blk: usize, col_blk: usize) {
    let r0 = 3 * row_blk;
    let c0 = 3 * col_blk;
    for i in 0..3 {
        for j in 0..3 {
            b[r0 + i][c0 + j] += d[i][j];
        }
    }
}

/// Project a 3×3 drag derivative matrix `d` to the nearest symmetric
/// negative-semidefinite matrix (its symmetric part with any positive
/// eigenvalues clamped to `0`).
///
/// Uses a fast 3×3 Sylvester `LDLᵀ` negativity certificate on `(-D_sym - tol I)`
/// before falling back to `symmetric_eigen3_so3` for slender-body indefinite cases.
#[must_use]
pub fn project_drag_dissipative(d: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let s01 = 0.5 * (d[0][1] + d[1][0]);
    let s02 = 0.5 * (d[0][2] + d[2][0]);
    let s12 = 0.5 * (d[1][2] + d[2][1]);
    let sym = [[d[0][0], s01, s02], [s01, d[1][1], s12], [s02, s12, d[2][2]]];

    let a00 = -sym[0][0];
    let a01 = -sym[0][1];
    let a02 = -sym[0][2];
    let a11 = -sym[1][1];
    let a12 = -sym[1][2];
    let a22 = -sym[2][2];
    let trace = a00 + a11 + a22;
    if trace > 0.0 {
        let tol = trace * 1.0e-12;
        let b00 = a00 - tol;
        if b00 > 0.0 {
            let l10 = a01 / b00;
            let p1 = (a11 - tol) - l10 * a01;
            if p1 > 0.0 {
                let l20 = a02 / b00;
                let s21 = a12 - l20 * a01;
                let p2 = (a22 - tol) - l20 * a02 - (s21 / p1) * s21;
                if p2 > 0.0 {
                    return sym;
                }
            }
        }
    }

    let Ok(eig) = symmetric_eigen3_so3(&sym) else {
        // Fallback: keep only non-positive diagonal if matrix is degenerate.
        return [
            [sym[0][0].min(0.0), 0.0, 0.0],
            [0.0, sym[1][1].min(0.0), 0.0],
            [0.0, 0.0, sym[2][2].min(0.0)],
        ];
    };
    if eig.eigenvalues[0] <= 0.0 {
        return sym;
    }

    let mut out = [[0.0; 3]; 3];
    for e in 0..3 {
        let lam = eig.eigenvalues[e].min(0.0);
        if lam == 0.0 {
            continue;
        }
        for i in 0..3 {
            let vi = eig.eigenvectors[i][e];
            for j in 0..3 {
                out[i][j] += lam * vi * eig.eigenvectors[j][e];
            }
        }
    }
    out
}

/// Evaluate local fluid wrench `[τ; f]` in the body's principal-inertia CoM frame
/// using the inertia-box fluid model (`mj_inertiaBoxFluidModel`).
///
/// `local_rel_vel` is `[ω_local; v_local - wind_local]` in the principal-inertia frame.
#[must_use]
pub fn inertia_box_fluid_wrench(
    local_rel_vel: Twist,
    box_lengths_m: [f64; 3],
    density_kg_m3: f64,
    viscosity_pa_s: f64,
) -> Wrench {
    let w = [
        local_rel_vel.angular.x,
        local_rel_vel.angular.y,
        local_rel_vel.angular.z,
    ];
    let v = [
        local_rel_vel.linear.x,
        local_rel_vel.linear.y,
        local_rel_vel.linear.z,
    ];
    let b = box_lengths_m;
    let mut tau = [0.0; 3];
    let mut frc = [0.0; 3];

    if viscosity_pa_s > 0.0 {
        let diam = (b[0] + b[1] + b[2]) / 3.0;
        let c_ang = -PI * diam * diam * diam * viscosity_pa_s;
        let c_lin = -3.0 * PI * diam * viscosity_pa_s;
        for k in 0..3 {
            tau[k] += c_ang * w[k];
            frc[k] += c_lin * v[k];
        }
    }

    if density_kg_m3 > 0.0 {
        frc[0] -= 0.5 * density_kg_m3 * b[1] * b[2] * v[0].abs() * v[0];
        frc[1] -= 0.5 * density_kg_m3 * b[0] * b[2] * v[1].abs() * v[1];
        frc[2] -= 0.5 * density_kg_m3 * b[0] * b[1] * v[2].abs() * v[2];

        tau[0] -= density_kg_m3 * b[0] * (pow4(b[1]) + pow4(b[2])) * w[0].abs() * w[0] / 64.0;
        tau[1] -= density_kg_m3 * b[1] * (pow4(b[0]) + pow4(b[2])) * w[1].abs() * w[1] / 64.0;
        tau[2] -= density_kg_m3 * b[2] * (pow4(b[0]) + pow4(b[1])) * w[2].abs() * w[2] / 64.0;
    }

    Wrench::new(
        Vec3::new(tau[0], tau[1], tau[2]),
        Vec3::new(frc[0], frc[1], frc[2]),
    )
}

/// Exact analytical 6×6 local velocity Jacobian `B = ∂[τ; f] / ∂[ω; v]`
/// for the inertia-box fluid model (`mjd_inertiaBoxFluid`).
///
/// The matrix is strictly diagonal and negative semidefinite for all
/// `density >= 0`, `viscosity >= 0`, `box_lengths_m > 0`.
#[must_use]
pub fn inertia_box_fluid_vel_jac(
    local_rel_vel: Twist,
    box_lengths_m: [f64; 3],
    density_kg_m3: f64,
    viscosity_pa_s: f64,
) -> [[f64; 6]; 6] {
    let w = [
        local_rel_vel.angular.x,
        local_rel_vel.angular.y,
        local_rel_vel.angular.z,
    ];
    let v = [
        local_rel_vel.linear.x,
        local_rel_vel.linear.y,
        local_rel_vel.linear.z,
    ];
    let b = box_lengths_m;
    let mut mat = [[0.0; 6]; 6];

    if viscosity_pa_s > 0.0 {
        let diam = (b[0] + b[1] + b[2]) / 3.0;
        let c_ang = -PI * diam * diam * diam * viscosity_pa_s;
        let c_lin = -3.0 * PI * diam * viscosity_pa_s;
        for k in 0..3 {
            mat[k][k] += c_ang;
            mat[3 + k][3 + k] += c_lin;
        }
    }

    if density_kg_m3 > 0.0 {
        mat[0][0] -= density_kg_m3 * b[0] * (pow4(b[1]) + pow4(b[2])) * (2.0 * w[0].abs()) / 64.0;
        mat[1][1] -= density_kg_m3 * b[1] * (pow4(b[0]) + pow4(b[2])) * (2.0 * w[1].abs()) / 64.0;
        mat[2][2] -= density_kg_m3 * b[2] * (pow4(b[0]) + pow4(b[1])) * (2.0 * w[2].abs()) / 64.0;

        mat[3][3] -= density_kg_m3 * b[1] * b[2] * v[0].abs();
        mat[4][4] -= density_kg_m3 * b[0] * b[2] * v[1].abs();
        mat[5][5] -= density_kg_m3 * b[0] * b[1] * v[2].abs();
    }

    mat
}

/// Evaluate local fluid wrench `[τ; f]` in the geom frame using the ellipsoid
/// fluid model (`mj_ellipsoidFluidModel` = added-mass + Stokes + blunt/slender
/// quadratic drag + Kutta–Joukowski lift + Magnus spin lift).
///
/// `local_rel_vel` is `[ω_local; v_local - wind_local]` expressed in geom coordinates.
#[must_use]
pub fn ellipsoid_fluid_wrench(
    local_rel_vel: Twist,
    geom: &EllipsoidFluidGeom,
    density_kg_m3: f64,
    viscosity_pa_s: f64,
) -> Wrench {
    let scale = geom.coeffs.interaction_scale;
    if scale == 0.0 || (density_kg_m3 == 0.0 && viscosity_pa_s == 0.0) {
        return Wrench::default();
    }
    let w = [
        local_rel_vel.angular.x,
        local_rel_vel.angular.y,
        local_rel_vel.angular.z,
    ];
    let v = [
        local_rel_vel.linear.x,
        local_rel_vel.linear.y,
        local_rel_vel.linear.z,
    ];
    let size = geom.semiaxes_m;
    let c = geom.coeffs;

    let mut tau = [0.0; 3];
    let mut frc = [0.0; 3];

    // 1. Added-mass Coriolis and Munk-moment forces (potential-flow virtual momentum).
    let p_lin = [
        density_kg_m3 * geom.virtual_mass[0] * v[0],
        density_kg_m3 * geom.virtual_mass[1] * v[1],
        density_kg_m3 * geom.virtual_mass[2] * v[2],
    ];
    let p_ang = [
        density_kg_m3 * geom.virtual_inertia[0] * w[0],
        density_kg_m3 * geom.virtual_inertia[1] * w[1],
        density_kg_m3 * geom.virtual_inertia[2] * w[2],
    ];
    let am_force = cross3(p_lin, w);
    let am_tau1 = cross3(p_lin, v);
    let am_tau2 = cross3(p_ang, w);
    for k in 0..3 {
        tau[k] += am_tau1[k] + am_tau2[k];
        frc[k] += am_force[k];
    }

    // 2. Magnus lift, Kutta–Joukowski lift, Stokes viscosity, and directional quadratic drag.
    let volume = (4.0 / 3.0) * PI * size[0] * size[1] * size[2];
    let d_max = size[0].max(size[1]).max(size[2]);
    let d_min = size[0].min(size[1]).min(size[2]);
    let d_mid = size[0] + size[1] + size[2] - d_max - d_min;
    let a_max = PI * d_max * d_mid;

    let magnus_raw = cross3(w, v);
    let magnus_coef = c.magnus_lift * density_kg_m3 * volume;
    let magnus_force = [
        magnus_raw[0] * magnus_coef,
        magnus_raw[1] * magnus_coef,
        magnus_raw[2] * magnus_coef,
    ];

    let speed = vec3_norm(v);
    let inv_speed = if speed > MIN_VAL { 1.0 / speed } else { 0.0 };
    let u = [v[0] * inv_speed, v[1] * inv_speed, v[2] * inv_speed];
    let inv_dmax = if d_max > MIN_VAL { 1.0 / d_max } else { 0.0 };
    let s = [size[0] * inv_dmax, size[1] * inv_dmax, size[2] * inv_dmax];

    let a_raw = pow2(s[1] * s[2]);
    let b_raw = pow2(s[2] * s[0]);
    let c_raw = pow2(s[0] * s[1]);
    let proj_num = a_raw * u[0] * u[0] + b_raw * u[1] * u[1] + c_raw * u[2] * u[2];
    let inv_proj_num = if proj_num > MIN_VAL {
        1.0 / proj_num
    } else {
        0.0
    };
    let a = a_raw * inv_proj_num;
    let b = b_raw * inv_proj_num;
    let cc = c_raw * inv_proj_num;
    let proj_denom = a * a * u[0] * u[0] + b * b * u[1] * u[1] + cc * cc * u[2] * u[2];

    let a_proj = PI * d_max * d_max * det::sqrt(proj_num * proj_denom);
    let normal = [a * u[0], b * u[1], cc * u[2]];
    let cos_alpha = if proj_denom > MIN_VAL {
        1.0 / proj_denom
    } else {
        0.0
    };
    let kutta_raw = cross3(normal, v);
    let kutta_scale = c.kutta_lift * density_kg_m3 * cos_alpha * a_proj;
    let kutta_circ = [
        kutta_raw[0] * kutta_scale,
        kutta_raw[1] * kutta_scale,
        kutta_raw[2] * kutta_scale,
    ];
    let kutta_force = cross3(kutta_circ, v);

    let eq_sphere_d = (2.0 / 3.0) * (size[0] + size[1] + size[2]);
    let lin_visc_force_coef = 3.0 * PI * eq_sphere_d;
    let lin_visc_torq_coef = PI * eq_sphere_d * eq_sphere_d * eq_sphere_d;

    let i_max = (8.0 / 15.0) * PI * d_mid * pow4(d_max);
    let ii = [
        ellipsoid_max_moment(size, 0),
        ellipsoid_max_moment(size, 1),
        ellipsoid_max_moment(size, 2),
    ];
    let mom_visc = [
        w[0] * (c.angular_drag * ii[0] + c.slender_drag * (i_max - ii[0])),
        w[1] * (c.angular_drag * ii[1] + c.slender_drag * (i_max - ii[1])),
        w[2] * (c.angular_drag * ii[2] + c.slender_drag * (i_max - ii[2])),
    ];

    let drag_lin_coef = viscosity_pa_s * lin_visc_force_coef
        + density_kg_m3 * speed * (a_proj * c.blunt_drag + c.slender_drag * (a_max - a_proj));
    let drag_ang_coef = viscosity_pa_s * lin_visc_torq_coef + density_kg_m3 * vec3_norm(mom_visc);

    for k in 0..3 {
        tau[k] -= drag_ang_coef * w[k];
        frc[k] += magnus_force[k] + kutta_force[k] - drag_lin_coef * v[k];
        tau[k] *= scale;
        frc[k] *= scale;
    }

    Wrench::new(
        Vec3::new(tau[0], tau[1], tau[2]),
        Vec3::new(frc[0], frc[1], frc[2]),
    )
}

/// Exact analytical 6×6 local velocity Jacobian `B = ∂[τ; f] / ∂[ω; v]` for the
/// ellipsoid fluid model (`mjd_ellipsoidFluid`).
///
/// - When `drag_only == false`: includes every term (Magnus lift, Kutta lift,
///   viscous/blunt/slender translational & rotational drag, and added-mass terms),
///   matching central finite differences of [`ellipsoid_fluid_wrench`] to machine accuracy.
/// - When `drag_only == true`: omits asymmetric lift and added-mass terms and
///   projects the 3×3 rotational and translational drag blocks via
///   [`project_drag_dissipative`], guaranteeing `B` is symmetric negative semidefinite.
#[must_use]
pub fn ellipsoid_fluid_vel_jac(
    local_rel_vel: Twist,
    geom: &EllipsoidFluidGeom,
    density_kg_m3: f64,
    viscosity_pa_s: f64,
    drag_only: bool,
) -> [[f64; 6]; 6] {
    let mut b_mat = [[0.0; 6]; 6];
    let scale = geom.coeffs.interaction_scale;
    if scale == 0.0 || (density_kg_m3 == 0.0 && viscosity_pa_s == 0.0) {
        return b_mat;
    }
    let w = [
        local_rel_vel.angular.x,
        local_rel_vel.angular.y,
        local_rel_vel.angular.z,
    ];
    let v = [
        local_rel_vel.linear.x,
        local_rel_vel.linear.y,
        local_rel_vel.linear.z,
    ];
    let size = geom.semiaxes_m;
    let c = geom.coeffs;

    if !drag_only {
        // 1. Magnus force Jacobian: f += (C_m * ρ * V) * (ω × v)
        let volume = (4.0 / 3.0) * PI * size[0] * size[1] * size[2];
        let magnus_coef = c.magnus_lift * density_kg_m3 * volume;
        // ∂(ω × v)/∂ω = -[v]_×, ∂(ω × v)/∂v = +[ω]_×
        let d_ang = skew3([-magnus_coef * v[0], -magnus_coef * v[1], -magnus_coef * v[2]]);
        let d_lin = skew3([magnus_coef * w[0], magnus_coef * w[1], magnus_coef * w[2]]);
        add_block(&mut b_mat, d_ang, 1, 0);
        add_block(&mut b_mat, d_lin, 1, 1);

        // 2. Kutta–Joukowski lift Jacobian (3×3 in linear-force / linear-vel block).
        let d_kutta = kutta_lift_vel_jac(v, density_kg_m3, size, c.kutta_lift);
        add_block(&mut b_mat, d_kutta, 1, 1);
    }

    // 3. Translational Stokes + blunt/slender quadratic drag Jacobian.
    let mut d_drag = viscous_drag_vel_jac(
        v,
        density_kg_m3,
        viscosity_pa_s,
        size,
        c.blunt_drag,
        c.slender_drag,
    );
    if drag_only {
        d_drag = project_drag_dissipative(d_drag);
    }
    add_block(&mut b_mat, d_drag, 1, 1);

    // 4. Rotational Stokes + angular/slender quadratic drag Jacobian.
    let mut d_torq = viscous_torque_vel_jac(
        w,
        density_kg_m3,
        viscosity_pa_s,
        size,
        c.slender_drag,
        c.angular_drag,
    );
    if drag_only {
        d_torq = project_drag_dissipative(d_torq);
    }
    add_block(&mut b_mat, d_torq, 0, 0);

    if !drag_only {
        // 5. Added-mass Coriolis and Munk-moment Jacobian.
        let p_lin = [
            density_kg_m3 * geom.virtual_mass[0] * v[0],
            density_kg_m3 * geom.virtual_mass[1] * v[1],
            density_kg_m3 * geom.virtual_mass[2] * v[2],
        ];
        let p_ang = [
            density_kg_m3 * geom.virtual_inertia[0] * w[0],
            density_kg_m3 * geom.virtual_inertia[1] * w[1],
            density_kg_m3 * geom.virtual_inertia[2] * w[2],
        ];

        // τ += p_ang × ω  =>  ∂τ/∂ω = [p_ang]_× - [ω]_× diag(ρ I_v)
        let db_ang = skew3(p_ang);
        let da_ang = scale_cols(
            skew3([-w[0], -w[1], -w[2]]),
            [
                density_kg_m3 * geom.virtual_inertia[0],
                density_kg_m3 * geom.virtual_inertia[1],
                density_kg_m3 * geom.virtual_inertia[2],
            ],
        );
        add_block(&mut b_mat, db_ang, 0, 0);
        add_block(&mut b_mat, da_ang, 0, 0);

        // τ += p_lin × v  =>  ∂τ/∂v = [p_lin]_× - [v]_× diag(ρ m_v)
        let db_lin = skew3(p_lin);
        let da_lin = scale_cols(
            skew3([-v[0], -v[1], -v[2]]),
            [
                density_kg_m3 * geom.virtual_mass[0],
                density_kg_m3 * geom.virtual_mass[1],
                density_kg_m3 * geom.virtual_mass[2],
            ],
        );
        add_block(&mut b_mat, db_lin, 0, 1);
        add_block(&mut b_mat, da_lin, 0, 1);

        // f += p_lin × ω  =>  ∂f/∂ω = [p_lin]_×, ∂f/∂v = -[ω]_× diag(ρ m_v)
        let db_fw = skew3(p_lin);
        let da_fv = scale_cols(
            skew3([-w[0], -w[1], -w[2]]),
            [
                density_kg_m3 * geom.virtual_mass[0],
                density_kg_m3 * geom.virtual_mass[1],
                density_kg_m3 * geom.virtual_mass[2],
            ],
        );
        add_block(&mut b_mat, db_fw, 1, 0);
        add_block(&mut b_mat, da_fv, 1, 1);
    }

    if scale != 1.0 {
        for row in &mut b_mat {
            for entry in row.iter_mut() {
                *entry *= scale;
            }
        }
    }

    b_mat
}

#[inline]
fn scale_cols(mut m: [[f64; 3]; 3], col_scales: [f64; 3]) -> [[f64; 3]; 3] {
    for row in &mut m {
        row[0] *= col_scales[0];
        row[1] *= col_scales[1];
        row[2] *= col_scales[2];
    }
    m
}

fn viscous_drag_vel_jac(
    lin_vel: [f64; 3],
    density: f64,
    viscosity: f64,
    size: [f64; 3],
    blunt_drag: f64,
    slender_drag: f64,
) -> [[f64; 3]; 3] {
    let d_max = size[0].max(size[1]).max(size[2]);
    let d_min = size[0].min(size[1]).min(size[2]);
    let d_mid = size[0] + size[1] + size[2] - d_max - d_min;
    let eq_sphere_d = (2.0 / 3.0) * (size[0] + size[1] + size[2]);
    let a_max = PI * d_max * d_mid;

    let inv_dmax = if d_max > MIN_VAL { 1.0 / d_max } else { 0.0 };
    let s0 = size[0] * inv_dmax;
    let s1 = size[1] * inv_dmax;
    let s2 = size[2] * inv_dmax;

    let norm = vec3_norm(lin_vel);
    let inv_norm = if norm > MIN_VAL { 1.0 / norm } else { 0.0 };
    let x = lin_vel[0] * inv_norm;
    let y = lin_vel[1] * inv_norm;
    let z = lin_vel[2] * inv_norm;
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let yz = y * z;
    let xz = x * z;

    let a_raw = pow2(s1 * s2);
    let b_raw = pow2(s2 * s0);
    let c_raw = pow2(s0 * s1);
    let proj_num = a_raw * xx + b_raw * yy + c_raw * zz;
    let inv_proj_num = if proj_num > MIN_VAL {
        1.0 / proj_num
    } else {
        0.0
    };
    let a = a_raw * inv_proj_num;
    let b = b_raw * inv_proj_num;
    let c = c_raw * inv_proj_num;
    let aa = a * a;
    let bb = b * b;
    let cc = c * c;

    let proj_denom = aa * xx + bb * yy + cc * zz;
    let area_scale = d_max * d_max * det::sqrt(proj_num);
    let da_coef = if proj_denom > MIN_VAL {
        PI * area_scale / det::sqrt(proj_denom)
    } else {
        0.0
    };
    let a_proj = PI * area_scale * det::sqrt(proj_denom);

    let lin_coef = viscosity * 3.0 * PI * eq_sphere_d;
    let quad_coef = density * (a_proj * blunt_drag + slender_drag * (a_max - a_proj));
    let aproj_coef = density * norm * (blunt_drag - slender_drag);

    let daproj_dv = [
        aproj_coef * da_coef * a * x * (b * yy * (a - b) + c * zz * (a - c)),
        aproj_coef * da_coef * b * y * (a * xx * (b - a) + c * zz * (b - c)),
        aproj_coef * da_coef * c * z * (a * xx * (c - a) + b * yy * (c - b)),
    ];

    let inner = xx + yy + zz;
    let qn = -quad_coef * norm;
    let mut d = [
        [(xx + inner) * qn, xy * qn, xz * qn],
        [xy * qn, (yy + inner) * qn, yz * qn],
        [xz * qn, yz * qn, (zz + inner) * qn],
    ];
    let u = [x, y, z];
    for i in 0..3 {
        for j in 0..3 {
            d[i][j] -= u[i] * daproj_dv[j];
        }
        d[i][i] -= lin_coef;
    }
    d
}

fn viscous_torque_vel_jac(
    ang_vel: [f64; 3],
    density: f64,
    viscosity: f64,
    size: [f64; 3],
    slender_drag: f64,
    ang_drag: f64,
) -> [[f64; 3]; 3] {
    let d_max = size[0].max(size[1]).max(size[2]);
    let d_min = size[0].min(size[1]).min(size[2]);
    let d_mid = size[0] + size[1] + size[2] - d_max - d_min;
    let eq_sphere_d = (2.0 / 3.0) * (size[0] + size[1] + size[2]);
    let lin_visc_torq_coef = PI * eq_sphere_d * eq_sphere_d * eq_sphere_d;

    let i_max = (8.0 / 15.0) * PI * d_mid * pow4(d_max);
    let ii = [
        ellipsoid_max_moment(size, 0),
        ellipsoid_max_moment(size, 1),
        ellipsoid_max_moment(size, 2),
    ];
    let mom_coef = [
        ang_drag * ii[0] + slender_drag * (i_max - ii[0]),
        ang_drag * ii[1] + slender_drag * (i_max - ii[1]),
        ang_drag * ii[2] + slender_drag * (i_max - ii[2]),
    ];
    let mom_visc = [
        ang_vel[0] * mom_coef[0],
        ang_vel[1] * mom_coef[1],
        ang_vel[2] * mom_coef[2],
    ];
    let inv_norm = 1.0 / vec3_norm(mom_visc).max(MIN_VAL);
    let dens_scale = density * inv_norm;
    let mom_sq = [
        -dens_scale * ang_vel[0] * mom_coef[0] * mom_coef[0],
        -dens_scale * ang_vel[1] * mom_coef[1] * mom_coef[1],
        -dens_scale * ang_vel[2] * mom_coef[2] * mom_coef[2],
    ];
    let lin_coef = viscosity * lin_visc_torq_coef;
    let diag = ang_vel[0] * mom_sq[0] + ang_vel[1] * mom_sq[1] + ang_vel[2] * mom_sq[2] - lin_coef;

    let mut d = [[0.0; 3]; 3];
    for i in 0..3 {
        d[i][i] = diag;
        for j in 0..3 {
            d[i][j] += ang_vel[i] * mom_sq[j];
        }
    }
    d
}

fn kutta_lift_vel_jac(
    lin_vel: [f64; 3],
    density: f64,
    size: [f64; 3],
    kutta_lift: f64,
) -> [[f64; 3]; 3] {
    if kutta_lift == 0.0 || density == 0.0 {
        return [[0.0; 3]; 3];
    }
    let d_max = size[0].max(size[1]).max(size[2]);
    let inv_dmax = if d_max > MIN_VAL { 1.0 / d_max } else { 0.0 };
    let s0 = size[0] * inv_dmax;
    let s1 = size[1] * inv_dmax;
    let s2 = size[2] * inv_dmax;

    let norm = vec3_norm(lin_vel);
    let inv_norm = if norm > MIN_VAL { 1.0 / norm } else { 0.0 };
    let x = lin_vel[0] * inv_norm;
    let y = lin_vel[1] * inv_norm;
    let z = lin_vel[2] * inv_norm;
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let yz = y * z;
    let xz = x * z;

    let a_raw = pow2(s1 * s2);
    let b_raw = pow2(s2 * s0);
    let c_raw = pow2(s0 * s1);
    let proj_num = a_raw * xx + b_raw * yy + c_raw * zz;
    let inv_proj_num = if proj_num > MIN_VAL {
        1.0 / proj_num
    } else {
        0.0
    };
    let a = a_raw * inv_proj_num;
    let b = b_raw * inv_proj_num;
    let c = c_raw * inv_proj_num;
    let aa = a * a;
    let bb = b * b;
    let cc = c * c;

    let proj_denom = aa * xx + bb * yy + cc * zz;
    let area_scale = d_max * d_max * det::sqrt(proj_num);
    let df_denom = if proj_denom > MIN_VAL {
        PI * kutta_lift * density * area_scale * norm / det::sqrt(proj_denom)
    } else {
        0.0
    };

    let dfx_coef = yy * (a - b) + zz * (a - c);
    let dfy_coef = xx * (b - a) + zz * (b - c);
    let dfz_coef = xx * (c - a) + yy * (c - b);
    let proj_term = if proj_denom > MIN_VAL {
        1.0 / proj_denom
    } else {
        0.0
    };

    let inner_term = [
        aa * proj_term - a + 1.0,
        bb * proj_term - b + 1.0,
        cc * proj_term - c + 1.0,
    ];
    let df_coefs = [dfx_coef, dfy_coef, dfz_coef];
    let mut d = [
        [0.0, 2.0 * (b - a), 2.0 * (c - a)],
        [2.0 * (a - b), 0.0, 2.0 * (c - b)],
        [2.0 * (a - c), 2.0 * (b - c), 0.0],
    ];
    for i in 0..3 {
        for j in 0..3 {
            d[i][j] += df_coefs[i] * inner_term[j];
        }
    }
    let outer = [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]];
    for i in 0..3 {
        for j in 0..3 {
            d[i][j] *= outer[i][j];
        }
        d[i][i] -= df_coefs[i];
    }
    for row in &mut d {
        for entry in row.iter_mut() {
            *entry *= df_denom;
        }
    }
    d
}

/// Reusable zero-warm-allocation workspace for articulated fluid force and
/// Jacobian accumulation.
#[derive(Clone, Debug, Default)]
pub struct FluidWorkspace {
    body_jacobians: Vec<Twist>,
    link_has_ellipsoid: Vec<bool>,
    geom_jacobian: Vec<Twist>,
    inertia_boxes: Vec<Option<InertiaBoxFluidBody>>,
    cached_link_count: usize,
    cached_nv: usize,
}

impl FluidWorkspace {
    /// Allocate workspace buffers sized for `model` and precompute per-link
    /// equivalent inertia-box descriptors.
    ///
    /// # Errors
    /// Refuses if any link inertia fails principal-axis diagonalization.
    pub fn for_model(model: &ArticulatedModel) -> Result<Self, FluidError> {
        let mut ws = Self::default();
        ws.prepare_for(model)?;
        Ok(ws)
    }

    /// Resize buffers and precompute per-link equivalent inertia boxes for `model`.
    ///
    /// # Errors
    /// Refuses if any link inertia fails principal-axis diagonalization.
    pub fn prepare_for(&mut self, model: &ArticulatedModel) -> Result<(), FluidError> {
        let nlink = model.link_count();
        let nv = model.dof_count();
        self.body_jacobians.resize(nlink * nv, Twist::zero());
        self.link_has_ellipsoid.resize(nlink, false);
        self.geom_jacobian.resize(nv, Twist::zero());
        self.inertia_boxes.clear();
        self.inertia_boxes.reserve(nlink);
        for link in model.links() {
            self.inertia_boxes
                .push(Some(InertiaBoxFluidBody::from_spatial_inertia(
                    link.inertia(),
                )?));
        }
        self.cached_link_count = nlink;
        self.cached_nv = nv;
        Ok(())
    }
}

/// Summary receipt returned by [`accumulate_fluid_forces_and_jacobians`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FluidAccumulationReceipt {
    /// Number of active ellipsoid fluid geoms evaluated.
    pub ellipsoid_geoms_evaluated: usize,
    /// Number of links evaluated via the inertia-box fallback model.
    pub inertia_box_links_evaluated: usize,
}

/// Accumulate generalized aerodynamic/hydrodynamic forces `qfrc_fluid` (and
/// optionally dense `nv × nv` row-major velocity Jacobian `qderiv_fluid = ∂qfrc_fluid / ∂qvel`)
/// across an articulated model.
///
/// For each awake link:
/// - Every active [`EllipsoidFluidGeom`] (`interaction_scale > 0`) attached to
///   that link contributes its ellipsoid fluid wrench and velocity Jacobian.
/// - Any awake link with no active ellipsoid fluid geoms falls back to the
///   link's equivalent [`InertiaBoxFluidBody`] when `use_inertia_box_fallback`
///   is `true` (matching MuJoCo's per-body dispatch).
///
/// Forces are **added** to `qfrc_fluid_out` and Jacobians (when
/// `jac_mode != FluidJacobianMode::None`) are **added** to `qderiv_out`.
///
/// # Errors
/// Refuses invalid medium parameters, out-of-range geom link indices, slice
/// length mismatches, or invalid quaternions in `qpos`.
#[allow(clippy::too_many_arguments)]
pub fn accumulate_fluid_forces_and_jacobians(
    model: &ArticulatedModel,
    qpos: &[f64],
    kinematics: &Kinematics,
    medium: &FluidMedium,
    ellipsoid_geoms: &[EllipsoidFluidGeom],
    use_inertia_box_fallback: bool,
    tree_awake: Option<&[bool]>,
    jac_mode: FluidJacobianMode,
    ws: &mut FluidWorkspace,
    qfrc_fluid_out: &mut [f64],
    mut qderiv_out: Option<&mut [f64]>,
) -> Result<FluidAccumulationReceipt, FluidError> {
    medium.validate()?;
    let nlink = model.link_count();
    let nv = model.dof_count();
    if qpos.len() != model.qpos_count() {
        return Err(FluidError::LengthMismatch {
            field: "fluid.qpos",
            expected: model.qpos_count(),
            actual: qpos.len(),
        });
    }
    if kinematics.world_from_link.len() != nlink || kinematics.body_twist.len() != nlink {
        return Err(FluidError::LengthMismatch {
            field: "fluid.kinematics",
            expected: nlink,
            actual: kinematics.world_from_link.len(),
        });
    }
    if qfrc_fluid_out.len() != nv {
        return Err(FluidError::LengthMismatch {
            field: "fluid.qfrc_fluid_out",
            expected: nv,
            actual: qfrc_fluid_out.len(),
        });
    }
    if let Some(ref qd) = qderiv_out
        && qd.len() != nv * nv
    {
        return Err(FluidError::LengthMismatch {
            field: "fluid.qderiv_out",
            expected: nv * nv,
            actual: qd.len(),
        });
    }
    if let Some(awake) = tree_awake
        && awake.len() != model.tree_count()
    {
        return Err(FluidError::LengthMismatch {
            field: "fluid.tree_awake",
            expected: model.tree_count(),
            actual: awake.len(),
        });
    }
    if !medium.is_active() {
        return Ok(FluidAccumulationReceipt::default());
    }
    for g in ellipsoid_geoms {
        if g.link >= nlink {
            return Err(FluidError::InvalidLink {
                link: g.link,
                link_count: nlink,
            });
        }
        g.coeffs.validate()?;
    }

    if ws.cached_link_count != nlink
        || ws.cached_nv != nv
        || ws.inertia_boxes.len() != nlink
    {
        ws.prepare_for(model)?;
    }

    fill_link_body_jacobians(model, qpos, &mut ws.body_jacobians)?;
    ws.link_has_ellipsoid.fill(false);

    let mut receipt = FluidAccumulationReceipt::default();

    // 1. Evaluate all active ellipsoid fluid geoms on awake links.
    for geom in ellipsoid_geoms {
        if geom.coeffs.interaction_scale == 0.0 {
            continue;
        }
        let link = geom.link;
        ws.link_has_ellipsoid[link] = true;
        if let Some(awake) = tree_awake
            && model.tree_id(link).is_some_and(|tid| !awake[tid])
        {
            continue;
        }

        let world_from_link = kinematics.world_from_link[link];
        let world_from_geom = world_from_link
            .compose(geom.link_from_geom)
            .map_err(|_| FluidError::InvalidParameter {
                field: "fluid.world_from_geom",
                value: f64::NAN,
            })?;
        let geom_from_link_adj = geom
            .link_from_geom
            .inverse()
            .map_err(|_| FluidError::InvalidParameter {
                field: "fluid.link_from_geom",
                value: f64::NAN,
            })?
            .adjoint();

        let local_twist = geom_from_link_adj.apply_twist(kinematics.body_twist[link]);
        let wind_local = world_from_geom
            .rotation()
            .inverse()
            .rotate(medium.wind_world_m_s)
            .map_err(|_| FluidError::InvalidParameter {
                field: "fluid.wind_local",
                value: f64::NAN,
            })?;
        let rel_vel = Twist::new(local_twist.angular, local_twist.linear - wind_local);

        let local_wrench = ellipsoid_fluid_wrench(
            rel_vel,
            geom,
            medium.density_kg_m3,
            medium.viscosity_pa_s,
        );

        let j_link = &ws.body_jacobians[link * nv..(link + 1) * nv];
        for c in 0..nv {
            ws.geom_jacobian[c] = geom_from_link_adj.apply_twist(j_link[c]);
        }
        for c in 0..nv {
            qfrc_fluid_out[c] += local_wrench.pairing(ws.geom_jacobian[c]);
        }

        if jac_mode != FluidJacobianMode::None
            && let Some(ref mut qd) = qderiv_out
        {
            let drag_only = jac_mode == FluidJacobianMode::DragOnlyDissipative;
            let b_local = ellipsoid_fluid_vel_jac(
                rel_vel,
                geom,
                medium.density_kg_m3,
                medium.viscosity_pa_s,
                drag_only,
            );
            accumulate_jt_b_j(&ws.geom_jacobian, &b_local, nv, qd);
        }

        receipt.ellipsoid_geoms_evaluated += 1;
    }

    // 2. Fallback inertia-box fluid model on awake links without ellipsoid geoms.
    if use_inertia_box_fallback {
        for link in 0..nlink {
            if ws.link_has_ellipsoid[link] {
                continue;
            }
            if let Some(awake) = tree_awake
                && model.tree_id(link).is_some_and(|tid| !awake[tid])
            {
                continue;
            }
            let Some(box_body) = ws.inertia_boxes[link] else {
                continue;
            };
            let world_from_link = kinematics.world_from_link[link];
            let world_from_p = world_from_link
                .compose(box_body.link_from_principal_com)
                .map_err(|_| FluidError::InvalidParameter {
                    field: "fluid.world_from_principal_com",
                    value: f64::NAN,
                })?;
            let p_from_link_adj = box_body
                .link_from_principal_com
                .inverse()
                .map_err(|_| FluidError::InvalidParameter {
                    field: "fluid.link_from_principal_com",
                    value: f64::NAN,
                })?
                .adjoint();

            let local_twist = p_from_link_adj.apply_twist(kinematics.body_twist[link]);
            let wind_local = world_from_p
                .rotation()
                .inverse()
                .rotate(medium.wind_world_m_s)
                .map_err(|_| FluidError::InvalidParameter {
                    field: "fluid.wind_local",
                    value: f64::NAN,
                })?;
            let rel_vel = Twist::new(local_twist.angular, local_twist.linear - wind_local);

            let local_wrench = inertia_box_fluid_wrench(
                rel_vel,
                box_body.box_lengths_m,
                medium.density_kg_m3,
                medium.viscosity_pa_s,
            );

            let j_link = &ws.body_jacobians[link * nv..(link + 1) * nv];
            for c in 0..nv {
                ws.geom_jacobian[c] = p_from_link_adj.apply_twist(j_link[c]);
            }
            for c in 0..nv {
                qfrc_fluid_out[c] += local_wrench.pairing(ws.geom_jacobian[c]);
            }

            if jac_mode != FluidJacobianMode::None
                && let Some(ref mut qd) = qderiv_out
            {
                let b_local = inertia_box_fluid_vel_jac(
                    rel_vel,
                    box_body.box_lengths_m,
                    medium.density_kg_m3,
                    medium.viscosity_pa_s,
                );
                accumulate_jt_b_j(&ws.geom_jacobian, &b_local, nv, qd);
            }

            receipt.inertia_box_links_evaluated += 1;
        }
    }

    Ok(receipt)
}

/// Accumulate `qderiv_out += Jᵀ B J` where `J` is `6 × nv` stored as `nv` `Twist`
/// columns in `[angular; linear]` ordering and `B` is `6 × 6` row-major.
fn accumulate_jt_b_j(j_cols: &[Twist], b: &[[f64; 6]; 6], nv: usize, qderiv_out: &mut [f64]) {
    for c in 0..nv {
        let jc = twist_to_arr(j_cols[c]);
        if jc == [0.0; 6] {
            continue;
        }
        // b_jc = B * J[:, c]
        let mut b_jc = [0.0; 6];
        for r in 0..6 {
            let row = b[r];
            b_jc[r] = row[0] * jc[0]
                + row[1] * jc[1]
                + row[2] * jc[2]
                + row[3] * jc[3]
                + row[4] * jc[4]
                + row[5] * jc[5];
        }
        for r in 0..nv {
            let jr = twist_to_arr(j_cols[r]);
            if jr == [0.0; 6] {
                continue;
            }
            let dot = jr[0] * b_jc[0]
                + jr[1] * b_jc[1]
                + jr[2] * b_jc[2]
                + jr[3] * b_jc[3]
                + jr[4] * b_jc[4]
                + jr[5] * b_jc[5];
            qderiv_out[r * nv + c] += dot;
        }
    }
}

#[inline]
const fn twist_to_arr(t: Twist) -> [f64; 6] {
    [
        t.angular.x,
        t.angular.y,
        t.angular.z,
        t.linear.x,
        t.linear.y,
        t.linear.z,
    ]
}

fn fill_link_body_jacobians(
    model: &ArticulatedModel,
    qpos: &[f64],
    body_jacobians: &mut [Twist],
) -> Result<(), FluidError> {
    let nv = model.dof_count();
    body_jacobians.fill(Twist::zero());
    for (link_idx, link) in model.links().iter().enumerate() {
        let joint = link.joint();
        let (joint_motion, sub_cols, sub_nv) = match joint.kind() {
            JointKind::Fixed => (Se3::identity(), [Twist::zero(); 6], 0usize),
            JointKind::Revolute | JointKind::Prismatic | JointKind::Helical => {
                let qa = model.qpos_adr(link_idx).unwrap_or(0);
                let s = joint.motion_subspace();
                let jm = Se3::exp(s.scale(qpos[qa]))
                    .map_err(|_| FluidError::InvalidParameter {
                        field: "fluid.qpos",
                        value: qpos[qa],
                    })?;
                let mut cols = [Twist::zero(); 6];
                cols[0] = s;
                (jm, cols, 1usize)
            }
            JointKind::Ball => {
                let qa = model.qpos_adr(link_idx).unwrap_or(0);
                let rot = So3::try_from_quat(Quat {
                    w: qpos[qa],
                    x: qpos[qa + 1],
                    y: qpos[qa + 2],
                    z: qpos[qa + 3],
                })
                .map_err(|_| FluidError::InvalidParameter {
                    field: "fluid.ball_quat",
                    value: qpos[qa],
                })?;
                let jm = Se3::from_parts(rot, ZERO_VEC3).map_err(|_| {
                    FluidError::InvalidParameter {
                        field: "fluid.ball_se3",
                        value: qpos[qa],
                    }
                })?;
                let cols = [
                    Twist::new(UNIT_X, ZERO_VEC3),
                    Twist::new(UNIT_Y, ZERO_VEC3),
                    Twist::new(UNIT_Z, ZERO_VEC3),
                    Twist::zero(),
                    Twist::zero(),
                    Twist::zero(),
                ];
                (jm, cols, 3usize)
            }
            JointKind::Free => {
                let qa = model.qpos_adr(link_idx).unwrap_or(0);
                let trans = Vec3::new(qpos[qa], qpos[qa + 1], qpos[qa + 2]);
                let rot = So3::try_from_quat(Quat {
                    w: qpos[qa + 3],
                    x: qpos[qa + 4],
                    y: qpos[qa + 5],
                    z: qpos[qa + 6],
                })
                .map_err(|_| FluidError::InvalidParameter {
                    field: "fluid.free_quat",
                    value: qpos[qa + 3],
                })?;
                let inv = rot.inverse();
                let ex = inv.rotate(UNIT_X).map_err(|_| FluidError::InvalidParameter {
                    field: "fluid.free_rot",
                    value: f64::NAN,
                })?;
                let ey = inv.rotate(UNIT_Y).map_err(|_| FluidError::InvalidParameter {
                    field: "fluid.free_rot",
                    value: f64::NAN,
                })?;
                let ez = inv.rotate(UNIT_Z).map_err(|_| FluidError::InvalidParameter {
                    field: "fluid.free_rot",
                    value: f64::NAN,
                })?;
                let jm = Se3::from_parts(rot, trans).map_err(|_| FluidError::InvalidParameter {
                    field: "fluid.free_se3",
                    value: trans.x,
                })?;
                let cols = [
                    Twist::new(ZERO_VEC3, ex),
                    Twist::new(ZERO_VEC3, ey),
                    Twist::new(ZERO_VEC3, ez),
                    Twist::new(UNIT_X, ZERO_VEC3),
                    Twist::new(UNIT_Y, ZERO_VEC3),
                    Twist::new(UNIT_Z, ZERO_VEC3),
                ];
                (jm, cols, 6usize)
            }
        };

        let x_up: Mat6 = link
            .parent_from_child_zero()
            .compose(joint_motion)
            .and_then(Se3::inverse)
            .map_err(|_| FluidError::InvalidParameter {
                field: "fluid.x_up",
                value: f64::NAN,
            })?
            .adjoint();

        let dst_start = link_idx * nv;
        if let Some(parent) = link.parent() {
            let src_start = parent * nv;
            for c in 0..nv {
                let parent_col = body_jacobians[src_start + c];
                body_jacobians[dst_start + c] = x_up.apply_twist(parent_col);
            }
        }
        if let Some(va) = model.dof_index(link_idx) {
            for k in 0..sub_nv {
                body_jacobians[dst_start + va + k] = sub_cols[k];
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::articulated::{
        ArticulatedModel, BaseState, JointModel, Link, SpatialInertia, forward_kinematics,
    };
    use fs_ga::Mat3;

    fn diag_mat3(x: f64, y: f64, z: f64) -> Mat3 {
        Mat3 {
            m: [x, 0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, z],
        }
    }

    #[test]
    fn sphere_added_mass_matches_exact_lamb_analytic_solution() {
        let r = 0.25;
        let (vm, vi) = compute_ellipsoid_virtual_inertia([r, r, r]);
        let expected_vm = 0.5 * (4.0 / 3.0) * PI * r * r * r;
        for k in 0..3 {
            let rel_err = (vm[k] - expected_vm).abs() / expected_vm;
            assert!(
                rel_err < 1.0e-6,
                "sphere virtual_mass[{k}] = {}, expected {expected_vm} (rel_err={rel_err:e})",
                vm[k]
            );
            assert!(
                vi[k].abs() < 1.0e-12,
                "sphere virtual_inertia[{k}] = {} must vanish",
                vi[k]
            );
        }
    }

    #[test]
    fn ellipsoid_fluid_analytical_vel_jac_matches_central_fd_across_all_terms() {
        let geom = EllipsoidFluidGeom::new(
            0,
            Se3::identity(),
            [0.35, 0.12, 0.04],
            EllipsoidFluidCoeffs {
                interaction_scale: 0.85,
                blunt_drag: 0.7,
                slender_drag: 0.2,
                angular_drag: 1.4,
                kutta_lift: 1.1,
                magnus_lift: 0.9,
            },
        )
        .expect("valid ellipsoid fluid geom");

        let v0 = Twist::new(Vec3::new(1.3, -2.1, 0.85), Vec3::new(3.2, -1.7, 2.4));
        let rho = 1.225;
        let mu = 0.05;
        let b_ana = ellipsoid_fluid_vel_jac(v0, &geom, rho, mu, false);

        let eps = 1.0e-6;
        let mut max_err = 0.0_f64;
        for col in 0..6 {
            let mut vp = twist_to_arr(v0);
            let mut vm = twist_to_arr(v0);
            vp[col] += eps;
            vm[col] -= eps;
            let fp = ellipsoid_fluid_wrench(
                Twist::new(Vec3::new(vp[0], vp[1], vp[2]), Vec3::new(vp[3], vp[4], vp[5])),
                &geom,
                rho,
                mu,
            );
            let fm = ellipsoid_fluid_wrench(
                Twist::new(Vec3::new(vm[0], vm[1], vm[2]), Vec3::new(vm[3], vm[4], vm[5])),
                &geom,
                rho,
                mu,
            );
            let fp_arr = [
                fp.torque.x,
                fp.torque.y,
                fp.torque.z,
                fp.force.x,
                fp.force.y,
                fp.force.z,
            ];
            let fm_arr = [
                fm.torque.x,
                fm.torque.y,
                fm.torque.z,
                fm.force.x,
                fm.force.y,
                fm.force.z,
            ];
            for row in 0..6 {
                let fd = (fp_arr[row] - fm_arr[row]) / (2.0 * eps);
                let err = (b_ana[row][col] - fd).abs();
                max_err = max_err.max(err);
                assert!(
                    err < 1.0e-7,
                    "ellipsoid B[{row}][{col}] mismatch: ana={} fd={} err={err:e}",
                    b_ana[row][col],
                    fd
                );
            }
        }
        assert!(max_err < 1.0e-7);
    }

    #[test]
    fn inertia_box_fluid_vel_jac_matches_central_fd_and_exact_box_dimensions() {
        let m = 2.4;
        let lx = 0.4;
        let ly = 0.2;
        let lz = 0.1;
        let ix = m * (ly * ly + lz * lz) / 12.0;
        let iy = m * (lx * lx + lz * lz) / 12.0;
        let iz = m * (lx * lx + ly * ly) / 12.0;
        let inertia = SpatialInertia::new(
            m,
            Vec3::new(0.05, -0.02, 0.01),
            diag_mat3(ix, iy, iz),
        )
        .expect("valid inertia");
        let body = InertiaBoxFluidBody::from_spatial_inertia(inertia).expect("box body");
        let mut dims = body.box_lengths_m;
        dims.sort_by(|a, b| a.total_cmp(b));
        assert!((dims[0] - lz).abs() < 1.0e-12);
        assert!((dims[1] - ly).abs() < 1.0e-12);
        assert!((dims[2] - lx).abs() < 1.0e-12);

        let v0 = Twist::new(Vec3::new(0.9, -1.4, 2.2), Vec3::new(-2.5, 1.8, 0.7));
        let rho = 998.2;
        let mu = 0.02;
        let b_ana = inertia_box_fluid_vel_jac(v0, body.box_lengths_m, rho, mu);
        let eps = 1.0e-6;
        for col in 0..6 {
            let mut vp = twist_to_arr(v0);
            let mut vm = twist_to_arr(v0);
            vp[col] += eps;
            vm[col] -= eps;
            let fp = inertia_box_fluid_wrench(
                Twist::new(Vec3::new(vp[0], vp[1], vp[2]), Vec3::new(vp[3], vp[4], vp[5])),
                body.box_lengths_m,
                rho,
                mu,
            );
            let fm = inertia_box_fluid_wrench(
                Twist::new(Vec3::new(vm[0], vm[1], vm[2]), Vec3::new(vm[3], vm[4], vm[5])),
                body.box_lengths_m,
                rho,
                mu,
            );
            let fp_arr = [
                fp.torque.x,
                fp.torque.y,
                fp.torque.z,
                fp.force.x,
                fp.force.y,
                fp.force.z,
            ];
            let fm_arr = [
                fm.torque.x,
                fm.torque.y,
                fm.torque.z,
                fm.force.x,
                fm.force.y,
                fm.force.z,
            ];
            for row in 0..6 {
                let fd = (fp_arr[row] - fm_arr[row]) / (2.0 * eps);
                assert!(
                    (b_ana[row][col] - fd).abs() < 1.0e-6,
                    "inertia_box B[{row}][{col}] ana={} fd={fd}",
                    b_ana[row][col]
                );
            }
        }
    }

    #[test]
    fn drag_only_projection_is_symmetric_negative_semidefinite_for_extreme_airfoil() {
        // 100:1 thin flat plate airfoil at oblique angle where raw drag Jacobian is indefinite.
        let geom = EllipsoidFluidGeom::new(
            0,
            Se3::identity(),
            [1.0, 0.5, 0.01],
            EllipsoidFluidCoeffs {
                interaction_scale: 1.0,
                blunt_drag: 1.2,
                slender_drag: 0.02,
                angular_drag: 1.5,
                kutta_lift: 1.0,
                magnus_lift: 1.0,
            },
        )
        .expect("airfoil geom");
        let v0 = Twist::new(Vec3::new(2.0, -3.0, 1.5), Vec3::new(10.0, 4.0, 0.8));
        let b_diss = ellipsoid_fluid_vel_jac(v0, &geom, 1.225, 1.81e-5, true);

        // Must be symmetric and negative semidefinite: xᵀ B x <= 1e-12 for every test vector.
        for i in 0..6 {
            for j in 0..6 {
                assert!(
                    (b_diss[i][j] - b_diss[j][i]).abs() < 1.0e-12,
                    "drag_only B not symmetric at ({i},{j})"
                );
            }
        }
        let probes: [[f64; 6]; 5] = [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, -2.0, 5.0],
            [0.0, 0.0, 0.0, 0.2, 0.1, 1.0],
            [0.4, -0.7, 0.9, -0.3, 0.8, -0.5],
            [0.0, 0.0, 0.0, 1.0, 1.0, -0.05],
        ];
        for x in probes {
            let mut quad = 0.0;
            for i in 0..6 {
                for j in 0..6 {
                    quad += x[i] * b_diss[i][j] * x[j];
                }
            }
            assert!(quad <= 1.0e-11, "drag_only quadratic form {quad} must be <= 0");
        }
    }

    #[test]
    fn articulated_projection_matches_central_fd_in_generalized_coordinates() {
        // Two-link articulated arm: Free root + Revolute child with offset ellipsoid wing.
        let link0 = Link::new(
            "root",
            None,
            Se3::identity(),
            JointModel::free(),
            SpatialInertia::new(1.5, ZERO_VEC3, diag_mat3(0.05, 0.04, 0.06)).expect("inertia0"),
        );
        let link1 = Link::new(
            "wing",
            Some(0),
            Se3::from_parts(So3::identity(), Vec3::new(0.4, 0.0, 0.0)).expect("pfc1"),
            JointModel::revolute(UNIT_Y, None).expect("rev"),
            SpatialInertia::new(0.8, Vec3::new(0.2, 0.0, 0.0), diag_mat3(0.02, 0.03, 0.025))
                .expect("inertia1"),
        );
        let model = ArticulatedModel::new(vec![link0, link1]).expect("model");
        let nv = model.dof_count();
        assert_eq!(nv, 7);

        let rot = So3::exp(fs_ga::So3Tangent::new(Vec3::new(0.3, -0.2, 0.4))).expect("rot");
        let q = rot.as_quat();
        let qpos = vec![0.1, -0.2, 0.5, q.w, q.x, q.y, q.z, 0.45];
        let qvel = vec![1.2, -0.8, 0.5, 0.3, -0.6, 0.4, -1.1];

        let medium = FluidMedium::air(Vec3::new(-2.0, 0.5, 0.25));
        let wing_pose = Se3::from_parts(
            So3::exp(fs_ga::So3Tangent::new(Vec3::new(0.15, -0.1, 0.2))).expect("wing rot"),
            Vec3::new(0.25, 0.05, -0.02),
        )
        .expect("wing pose");
        let geoms = vec![
            EllipsoidFluidGeom::new(
                1,
                wing_pose,
                [0.4, 0.15, 0.03],
                EllipsoidFluidCoeffs::mujoco_default(),
            )
            .expect("wing geom"),
        ];
        let mut ws = FluidWorkspace::for_model(&model).expect("ws");

        let kin = forward_kinematics(
            &model,
            BaseState::stationary(Se3::identity()),
            &qpos,
            &qvel,
        )
        .expect("fk");
        let mut qfrc = vec![0.0; nv];
        let mut qderiv = vec![0.0; nv * nv];
        let rec = accumulate_fluid_forces_and_jacobians(
            &model,
            &qpos,
            &kin,
            &medium,
            &geoms,
            true,
            None,
            FluidJacobianMode::Full,
            &mut ws,
            &mut qfrc,
            Some(&mut qderiv),
        )
        .expect("fluid accumulate");
        assert_eq!(rec.ellipsoid_geoms_evaluated, 1);
        assert_eq!(rec.inertia_box_links_evaluated, 1);

        // Verify exact generalized velocity Jacobian qderiv = ∂qfrc / ∂qvel via central FD.
        let eps = 1.0e-6;
        for col in 0..nv {
            let mut vp = qvel.clone();
            let mut vm = qvel.clone();
            vp[col] += eps;
            vm[col] -= eps;
            let kp = forward_kinematics(&model, BaseState::stationary(Se3::identity()), &qpos, &vp)
                .expect("fkp");
            let km = forward_kinematics(&model, BaseState::stationary(Se3::identity()), &qpos, &vm)
                .expect("fkm");
            let mut fp = vec![0.0; nv];
            let mut fm = vec![0.0; nv];
            accumulate_fluid_forces_and_jacobians(
                &model,
                &qpos,
                &kp,
                &medium,
                &geoms,
                true,
                None,
                FluidJacobianMode::None,
                &mut ws,
                &mut fp,
                None,
            )
            .expect("fp");
            accumulate_fluid_forces_and_jacobians(
                &model,
                &qpos,
                &km,
                &medium,
                &geoms,
                true,
                None,
                FluidJacobianMode::None,
                &mut ws,
                &mut fm,
                None,
            )
            .expect("fm");
            for row in 0..nv {
                let fd = (fp[row] - fm[row]) / (2.0 * eps);
                let ana = qderiv[row * nv + col];
                assert!(
                    (ana - fd).abs() < 1.0e-6,
                    "qderiv[{row},{col}] ana={ana} fd={fd} diff={:e}",
                    (ana - fd).abs()
                );
            }
        }
    }

    #[test]
    fn stokes_sphere_exact_formula_and_sleep_mask_isolation() {
        // Exact Stokes law for sphere of radius R: F = -6*pi*mu*R*v, tau = -8*pi*mu*R^3*w.
        let r = 0.15;
        let mu = 0.02;
        let geom = EllipsoidFluidGeom::new(
            0,
            Se3::identity(),
            [r, r, r],
            EllipsoidFluidCoeffs::mujoco_default(),
        )
        .expect("sphere");
        let w = Vec3::new(0.4, -0.7, 1.1);
        let v = Vec3::new(1.5, -0.5, 0.25);
        let frc = ellipsoid_fluid_wrench(Twist::new(w, v), &geom, 0.0, mu);
        let k_lin = -6.0 * PI * mu * r;
        let k_ang = -8.0 * PI * mu * r * r * r;
        assert!((frc.force.x - k_lin * v.x).abs() < 1.0e-12);
        assert!((frc.force.y - k_lin * v.y).abs() < 1.0e-12);
        assert!((frc.force.z - k_lin * v.z).abs() < 1.0e-12);
        assert!((frc.torque.x - k_ang * w.x).abs() < 1.0e-12);
        assert!((frc.torque.y - k_ang * w.y).abs() < 1.0e-12);
        assert!((frc.torque.z - k_ang * w.z).abs() < 1.0e-12);

        // Two disjoint trees: tree 0 sleeping, tree 1 awake -> tree 0 must stay identically zero.
        let t0 = Link::new(
            "t0",
            None,
            Se3::identity(),
            JointModel::free(),
            SpatialInertia::new(1.0, ZERO_VEC3, diag_mat3(0.02, 0.02, 0.02)).expect("i0"),
        );
        let t1 = Link::new(
            "t1",
            None,
            Se3::identity(),
            JointModel::free(),
            SpatialInertia::new(1.0, ZERO_VEC3, diag_mat3(0.02, 0.02, 0.02)).expect("i1"),
        );
        let model = ArticulatedModel::new(vec![t0, t1]).expect("2-tree");
        let qpos = model.neutral_qpos();
        let qvel = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, -1.0, 0.5, 0.2, 0.0, -0.3];
        let kin = forward_kinematics(&model, BaseState::stationary(Se3::identity()), &qpos, &qvel)
            .expect("fk");
        let medium = FluidMedium::water(Vec3::new(1.0, 0.0, 0.0));
        let mut ws = FluidWorkspace::for_model(&model).expect("ws");
        let nv = model.dof_count();
        let mut qfrc = vec![0.0; nv];
        let mut qderiv = vec![0.0; nv * nv];
        let rec = accumulate_fluid_forces_and_jacobians(
            &model,
            &qpos,
            &kin,
            &medium,
            &[],
            true,
            Some(&[false, true]),
            FluidJacobianMode::DragOnlyDissipative,
            &mut ws,
            &mut qfrc,
            Some(&mut qderiv),
        )
        .expect("acc");
        assert_eq!(rec.inertia_box_links_evaluated, 1);
        for d in 0..6 {
            assert_eq!(qfrc[d], 0.0, "sleeping tree dof {d} must have zero fluid force");
            for c in 0..nv {
                assert_eq!(qderiv[d * nv + c], 0.0);
                assert_eq!(qderiv[c * nv + d], 0.0);
            }
        }
        assert!(qfrc[6..12].iter().any(|&x| x.abs() > 1.0));
    }

    #[test]
    fn added_mass_kappa_is_scale_invariant_across_extreme_scales() {
        let base = [0.25_f64, 0.5_f64, 1.0_f64];
        let k_ref = added_mass_kappa(base[0], base[1], base[2]);
        assert!(k_ref.is_finite() && k_ref > 0.0 && k_ref < 2.0);
        // Exact sphere analytic identity: kappa(r, r, r) == 2/3 across 10^140 scale span!
        for &c in &[1.0e-70_f64, 1.0e-12, 1.0e-4, 1.0, 1.0e4, 1.0e12, 1.0e70] {
            let k_ell = added_mass_kappa(c * base[0], c * base[1], c * base[2]);
            assert!(
                k_ell.is_finite() && (k_ell - k_ref).abs() <= 1.0e-14,
                "ellipsoid scale={c:e}: got {k_ell}, ref {k_ref}"
            );
            let k_sph = added_mass_kappa(c, c, c);
            assert!(
                k_sph.is_finite() && (k_sph - 2.0 / 3.0).abs() <= 1.0e-6,
                "sphere scale={c:e}: got {k_sph}"
            );
        }
        assert_eq!(added_mass_kappa(0.0, 0.0, 0.0), 0.0);
    }
}
