//! Closed-form inertia-box and triaxial ellipsoid fluid drag, Kutta lift,
//! Magnus force, and Lamb virtual added mass with strictly PSD implicit drag
//! metric projection (bead `frankensim-mujoco-robotics-k6d9k.36`).
//!
//! Complements [`crate::creeping_flow`] and [`crate::ellipsoid_flow`] (exact
//! low-Reynolds Stokes resistance) with a cheap, finite-Reynolds closed-form
//! fluid interaction law modeled after MuJoCo 4.1.1
//! (`engine_passive.c:1286-1579`, `engine_setconst.c:386-477`,
//! `engine_derivative.c:4575-4855`):
//!
//! - **Card-backed properties (Operating Rule 2):** [`FluidCardSample`] resolves
//!   density `rho` and dynamic viscosity `mu` from `fs-matdb` [`MaterialCard`]
//!   state points (or existing `fs-material` [`FluidTransport`] snapshots),
//!   carrying explicit [`FluidAuthority::Estimate`] and [`FluidValidRegime`]
//!   metadata. Every empirical coefficient (`c_blunt`, `c_slender`, `c_angular`,
//!   `c_kutta`, `c_magnus`) is wrapped in [`FittedCoefficient`] with explicit
//!   `fitted = true` and literature provenance.
//! - **Inertia-box fallback ([`InertiaBoxFluid`]):** equivalent homogeneous box
//!   `b_i = sqrt(6 * (I_j + I_k - I_i) / m)` (strictly enforcing the rigid-body
//!   triangle inequality), Stokes viscous drag (`-3*pi*d*mu*v`, `-pi*d^3*mu*w`),
//!   quadratic form drag (`-0.5*rho*b_j*b_k*|v_i|*v_i`,
//!   `-rho*b_i*(b_j^4 + b_k^4)*|w_i|*w_i / 64`), and exact diagonal PSD 6×6
//!   implicit damping derivative block.
//! - **Per-geom ellipsoid fluid model ([`EllipsoidFluid`]):** precomputes Lamb
//!   virtual added-mass geometric factors `(m_v_vol_m3 [m^3], i_v_vol_m5 [m^5])`
//!   once at initialization using exact 17-digit IEEE-754 **15-point
//!   Gauss–Kronrod (`G7/K15`)** quadrature under MuJoCo's change of variables
//!   `l = x^3 / (1 - x)^2`. Because a single K15 panel stalls at `~2.5e-7`
//!   error on a sphere, [`compute_lamb_added_mass`] performs zero-allocation
//!   stack-based adaptive `G7/K15` refinement to `< 1e-14` (`sphere m_v_vol ==
//!   0.5 * V` and `i_v_vol == 0` to `<= 1e-15`), reporting `|K15 - G7|` error
//!   estimates and the Lamb sum-rule defect `|(kx + ky + kz) - 2|` in
//!   [`LambAddedMassReceipt`].
//! - **MuJoCo 4.1.0 `82196b63e` SPD metric guard:** the full symmetrized
//!   velocity derivative `-0.5 * (J + J^T)` of ellipsoid quadratic drag is
//!   **indefinite** for slender shapes at small angles of attack (e.g. `20:1`
//!   at `0.01–5 deg`), breaking Cholesky factorization of `M + h D + h^2 K`.
//!   [`EllipsoidFluid::dissipative_metric_block_6x6`] projects both 3×3 drag
//!   blocks onto the symmetric positive-semidefinite cone via cyclic Jacobi
//!   eigendecomposition (`max(0.0, lambda)`) and leaves Kutta lift, Magnus
//!   force, and Kirchhoff added-mass gyroscopic terms strictly explicit.
//! - **Energy ledger ([`FluidStepReceipt`]):** tracks `drag_power_w <= 0`,
//!   nonnegative `dissipated_j`, near-zero conservative lift/Magnus/gyro powers,
//!   and virtual added-mass kinetic energy `0.5 * rho * (v^T M_v v + w^T I_v w)`.
//!
//! ## Determinism & Safety
//! - Strictly safe Rust (`#![forbid(unsafe_code)]`).
//! - Zero `.mul_add` / FMA; cross-ISA deterministic `sqrt` and `pow` via
//!   `fs_math::det`.
//! - Zero `HashMap` / `HashSet` / `RefCell`; zero heap allocations on hot-path
//!   wrench, Jacobian, PSD projection, and energy-receipt calls.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use core::f64::consts::PI;
use core::fmt;

use fs_ga::Vec3;
use fs_matdb::{MaterialCard, QueryPoint};
use fs_material::MaterialError;
use fs_material::fluid_transport::FluidTransport;
use fs_material::liquid::{DYNAMIC_VISCOSITY_DIMS, DYNAMIC_VISCOSITY_PROPERTY};
use fs_material::state_point::{
    DENSITY_PROPERTY, MaterialPropertySelection, MaterialStatePointError, ScalarAdmissibility,
    ScalarPropertyRequirement, resolve_material_state_point,
};
use fs_math::det;
use fs_qty::Density;

/// Row-major 6×6 symmetric damping / Jacobian matrix in `[angular(0..3), linear(3..6)]` order.
pub type Matrix6x6 = [[f64; 6]; 6];

/// Row-major 3×3 matrix.
pub type Matrix3x3 = [[f64; 3]; 3];

/// Orthonormality tolerance for `SO(3)` rotation matrices.
pub const ORTHONORMAL_TOL: f64 = 1.0e-6;

/// Relative tolerance allowed for flat-plate rigid-body triangle inequality boundary (`I_j + I_k == I_i`).
pub const INERTIA_TRIANGLE_RTOL: f64 = 1.0e-12;

/// Minimum pivot floor matching MuJoCo `mjMINVAL` to prevent division by zero at rest.
const MIN_VAL: f64 = 1.0e-15;

/// Target tolerance for adaptive `G7/K15` Lamb elliptical integral quadrature.
const LAMB_GK15_TOL: f64 = 1.0e-14;

/// Initial uniform panel count on `[0, 1]` before adaptive `G7/K15` splitting
/// (4 panels already reaches `~1e-16` for spheres and moderate aspect ratios).
const LAMB_INITIAL_PANELS: usize = 4;

/// Hard panel budget per axis for zero-allocation stack-based adaptive `G7/K15`.
const LAMB_MAX_PANELS: usize = 64;

/// Maximum cyclic Jacobi sweeps on a symmetric 3×3 matrix.
const JACOBI_MAX_SWEEPS: usize = 50;

// ---------------------------------------------------------------------------
// Exact QUADPACK dqk15 (G7/K15) half-nodes and weights on [-1, 1]
// (Piessens, de Doncker-Kapenga, Überhuber, Kahaner, 1983 — full IEEE-754 f64)
// ---------------------------------------------------------------------------

const XGK_HALF: [f64; 8] = [
    0.991_455_371_120_812_6,
    0.949_107_912_342_758_5,
    0.864_864_423_359_769_1,
    0.741_531_185_599_394_4,
    0.586_087_235_467_691_1,
    0.405_845_151_377_397_2,
    0.207_784_955_007_898_5,
    0.0_f64,
];

const WGK_HALF: [f64; 8] = [
    0.022_935_322_010_529_224,
    0.063_092_092_629_978_56,
    0.104_790_010_322_250_18,
    0.140_653_259_715_525_92,
    0.169_004_726_639_267_9,
    0.190_350_578_064_785_4,
    0.204_432_940_075_298_9,
    0.209_482_141_084_727_82,
];

/// Embedded 7-point Gauss weights on `[-1, 1]` corresponding to `XGK_HALF[1, 3, 5, 7]`.
const WG_HALF: [f64; 4] = [
    0.129_484_966_168_869_7,
    0.279_705_391_489_276_67,
    0.381_830_050_505_118_95,
    0.417_959_183_673_469_37,
];

// ---------------------------------------------------------------------------
// Errors & authority metadata
// ---------------------------------------------------------------------------

/// Typed refusal returned by ellipsoid and inertia-box fluid APIs.
#[derive(Debug, Clone, PartialEq)]
pub enum EllipsoidFluidError {
    /// A numeric parameter or state entry was `NaN` or infinite.
    NonFinite {
        /// Descriptive parameter label.
        field: &'static str,
    },
    /// A physical or geometric parameter violated its valid domain.
    InvalidParameter {
        /// Concise domain failure reason.
        what: &'static str,
    },
    /// Principal inertia moments violated the rigid-body triangle inequality `I_j + I_k >= I_i`.
    InertiaTriangleViolation {
        /// Body mass `[kg]`.
        mass_kg: f64,
        /// Supplied principal moments `[I_x, I_y, I_z]` `[kg*m^2]`.
        inertia_kg_m2: [f64; 3],
        /// Offending principal axis index (`0`, `1`, or `2`).
        axis: usize,
        /// Negative slack `I_j + I_k - I_i` `[kg*m^2]`.
        slack: f64,
    },
    /// A supplied rotation matrix was not right-handed orthonormal (`SO(3)`).
    NotOrthonormal {
        /// Descriptive field label.
        field: &'static str,
        /// Worst deviation from `R^T R = I` or `det(R) = +1`.
        max_error: f64,
    },
    /// `fs-matdb` / `fs-material` state-point property resolution failed.
    Material(MaterialStatePointError),
    /// Existing `fs-material` fluid transport snapshot query failed.
    Transport(MaterialError),
    /// Internal guard when eigendecomposition encountered invalid inputs.
    EigenFailed(&'static str),
}

impl fmt::Display for EllipsoidFluidError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite { field } => write!(f, "ellipsoid fluid: non-finite `{field}`"),
            Self::InvalidParameter { what } => write!(f, "ellipsoid fluid: {what}"),
            Self::InertiaTriangleViolation {
                mass_kg,
                inertia_kg_m2,
                axis,
                slack,
            } => write!(
                f,
                "ellipsoid fluid: inertia {inertia_kg_m2:?} (mass {mass_kg} kg) violates triangle inequality on axis {axis} (slack {slack:.3e})"
            ),
            Self::NotOrthonormal { field, max_error } => write!(
                f,
                "ellipsoid fluid: `{field}` is not in SO(3) (max error {max_error:.3e})"
            ),
            Self::Material(e) => write!(f, "ellipsoid fluid material state point: {e}"),
            Self::Transport(e) => write!(f, "ellipsoid fluid transport: {e}"),
            Self::EigenFailed(msg) => write!(f, "ellipsoid fluid eigensolver failed: {msg}"),
        }
    }
}

impl std::error::Error for EllipsoidFluidError {}

impl From<MaterialStatePointError> for EllipsoidFluidError {
    fn from(value: MaterialStatePointError) -> Self {
        Self::Material(value)
    }
}

impl From<MaterialError> for EllipsoidFluidError {
    fn from(value: MaterialError) -> Self {
        Self::Transport(value)
    }
}

/// Epistemic authority tier for closed-form fluid interaction models.
///
/// Mirrors the repository honesty contract: closed-form drag, lift, Magnus, and
/// added-mass models are always `Estimate`-grade engineering correlations,
/// never certified CFD error bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FluidAuthority {
    /// Quasi-steady / inviscid empirical correlation (`Estimate` authority only).
    Estimate,
}

/// Valid physical operating regime declared on every [`FluidCardSample`].
#[derive(Debug, Clone, PartialEq)]
pub struct FluidValidRegime {
    /// Concise regime description (e.g. `"incompressible continuum Newtonian fluid"`).
    pub description: &'static str,
    /// Query temperature `[K]` when resolved from a state point.
    pub temperature_k: Option<f64>,
    /// Query pressure `[Pa]` when resolved from a state point.
    pub pressure_pa: Option<f64>,
    /// Upper Mach number bound for incompressible neglect of compressibility (`0.3` default).
    pub max_mach: f64,
    /// Whether full fluid immersion without free-surface wave drag is assumed.
    pub fully_immersed: bool,
    /// Whether continuum Newtonian rheology (Knudsen `<< 1`) is assumed.
    pub continuum_newtonian: bool,
}

impl Default for FluidValidRegime {
    fn default() -> Self {
        Self {
            description: "unbounded, fully immersed, incompressible Newtonian continuum (subsonic)",
            temperature_k: None,
            pressure_pa: None,
            max_mach: 0.3_f64,
            fully_immersed: true,
            continuum_newtonian: true,
        }
    }
}

/// Empirical fluid interaction coefficient explicitly tagged as `fitted` with
/// literature provenance (Operating Rule 2).
#[derive(Debug, Clone, PartialEq)]
pub struct FittedCoefficient {
    /// Coefficient name (e.g. `"c_blunt"`).
    pub name: &'static str,
    /// Dimensionless nonnegative scalar value.
    pub value: f64,
    /// Explicit marker that this value is empirically fitted (not derived from first principles).
    pub fitted: bool,
    /// Citation / source identifier documenting where the coefficient originated.
    pub source: &'static str,
}

impl FittedCoefficient {
    /// Construct a validated empirical coefficient tagged `fitted = true`.
    #[must_use]
    pub const fn new_fitted(name: &'static str, value: f64, source: &'static str) -> Self {
        Self {
            name,
            value,
            fitted: true,
            source,
        }
    }

    /// Validate that `value` is finite, nonnegative, and explicitly sourced.
    pub fn validate(&self) -> Result<(), EllipsoidFluidError> {
        if !self.value.is_finite() {
            return Err(EllipsoidFluidError::NonFinite { field: self.name });
        }
        if self.value < 0.0_f64 {
            return Err(EllipsoidFluidError::InvalidParameter {
                what: "empirical fluid coefficient must be >= 0",
            });
        }
        if self.source.trim().is_empty() {
            return Err(EllipsoidFluidError::InvalidParameter {
                what: "empirical fluid coefficient must record a non-empty source",
            });
        }
        Ok(())
    }
}

/// Source-bound fluid properties (`rho`, `mu`) resolved from `fs-matdb` or
/// `fs-material`, carrying explicit [`FluidAuthority::Estimate`] and valid-regime
/// metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct FluidCardSample {
    /// Chemistry identifier from the originating `fs-matdb` card (e.g. `"air"`, `"water"`).
    pub card_chemistry: String,
    /// Phase identifier from the originating card (e.g. `"gas"`, `"liquid"`).
    pub card_phase: String,
    /// Human-readable source/provenance label.
    pub source_label: String,
    /// Fluid mass density `rho` `[kg/m^3]` (`>= 0`, finite).
    pub density_kg_m3: f64,
    /// Fluid dynamic viscosity `mu` `[Pa*s]` (`>= 0`, finite).
    pub dynamic_viscosity_pa_s: f64,
    /// Epistemic authority tier (always [`FluidAuthority::Estimate`]).
    pub authority: FluidAuthority,
    /// Declared valid physical operating regime.
    pub valid_regime: FluidValidRegime,
}

impl FluidCardSample {
    /// Resolve `density` and `dynamic_viscosity` directly from an `fs-matdb`
    /// [`MaterialCard`] at state point `point` (e.g. `T` `[K]` and `p` `[Pa]`).
    pub fn from_material_card(
        card: &MaterialCard,
        point: &QueryPoint,
        selection: MaterialPropertySelection,
    ) -> Result<Self, EllipsoidFluidError> {
        let req_rho = ScalarPropertyRequirement::try_new(
            DENSITY_PROPERTY,
            Density::DIMS,
            ScalarAdmissibility::NonNegative,
        )?;
        let req_mu = ScalarPropertyRequirement::try_new(
            DYNAMIC_VISCOSITY_PROPERTY,
            DYNAMIC_VISCOSITY_DIMS,
            ScalarAdmissibility::NonNegative,
        )?;
        let resolved = resolve_material_state_point(card, point, &[req_rho, req_mu], selection)?;
        let rho = resolved
            .property(DENSITY_PROPERTY)
            .ok_or(EllipsoidFluidError::InvalidParameter {
                what: "material card did not yield unique density property",
            })?
            .value_si();
        let mu = resolved
            .property(DYNAMIC_VISCOSITY_PROPERTY)
            .ok_or(EllipsoidFluidError::InvalidParameter {
                what: "material card did not yield unique dynamic_viscosity property",
            })?
            .value_si();

        let mut temperature_k = None;
        let mut pressure_pa = None;
        for (axis, val) in resolved.query_point() {
            if axis == "T" {
                temperature_k = Some(*val);
            } else if axis == "p" || axis == "P" {
                pressure_pa = Some(*val);
            }
        }
        let id = card.id();
        let regime = FluidValidRegime {
            temperature_k,
            pressure_pa,
            ..FluidValidRegime::default()
        };
        Self::try_new(
            id.chemistry.clone(),
            id.phase.clone(),
            format!("fs-matdb:{}/{}/rev{}", id.chemistry, id.phase, id.revision),
            rho,
            mu,
            regime,
        )
    }

    /// Construct from any validated `fs-material` [`FluidTransport`] snapshot
    /// (such as `ResolvedLiquidState` or `FluidTransportState`).
    pub fn from_transport(
        chemistry: impl Into<String>,
        phase: impl Into<String>,
        source_label: impl Into<String>,
        transport: &impl FluidTransport,
        temperature_k: Option<f64>,
        pressure_pa: Option<f64>,
    ) -> Result<Self, EllipsoidFluidError> {
        let state = transport.transport_state()?;
        let regime = FluidValidRegime {
            temperature_k,
            pressure_pa,
            ..FluidValidRegime::default()
        };
        Self::try_new(
            chemistry,
            phase,
            source_label,
            state.density_kg_m3(),
            state.dynamic_viscosity_pa_s(),
            regime,
        )
    }

    /// Construct a validated [`FluidCardSample`] from caller-supplied card values.
    ///
    /// Both `density_kg_m3` and `dynamic_viscosity_pa_s` must be finite and `>= 0.0`
    /// (allowing zero density for pure Stokes limits or zero viscosity for pure
    /// quadratic/inviscid limits).
    pub fn try_new(
        card_chemistry: impl Into<String>,
        card_phase: impl Into<String>,
        source_label: impl Into<String>,
        density_kg_m3: f64,
        dynamic_viscosity_pa_s: f64,
        valid_regime: FluidValidRegime,
    ) -> Result<Self, EllipsoidFluidError> {
        let card_chemistry = card_chemistry.into();
        let card_phase = card_phase.into();
        let source_label = source_label.into();
        if card_chemistry.trim().is_empty() || source_label.trim().is_empty() {
            return Err(EllipsoidFluidError::InvalidParameter {
                what: "fluid card chemistry and source_label must be non-empty",
            });
        }
        if !density_kg_m3.is_finite() {
            return Err(EllipsoidFluidError::NonFinite {
                field: "density_kg_m3",
            });
        }
        if density_kg_m3 < 0.0_f64 {
            return Err(EllipsoidFluidError::InvalidParameter {
                what: "fluid density_kg_m3 must be >= 0",
            });
        }
        if !dynamic_viscosity_pa_s.is_finite() {
            return Err(EllipsoidFluidError::NonFinite {
                field: "dynamic_viscosity_pa_s",
            });
        }
        if dynamic_viscosity_pa_s < 0.0_f64 {
            return Err(EllipsoidFluidError::InvalidParameter {
                what: "fluid dynamic_viscosity_pa_s must be >= 0",
            });
        }
        if !valid_regime.max_mach.is_finite() || valid_regime.max_mach <= 0.0_f64 {
            return Err(EllipsoidFluidError::InvalidParameter {
                what: "valid_regime.max_mach must be finite and > 0",
            });
        }
        if let Some(t) = valid_regime.temperature_k
            && (!t.is_finite() || t <= 0.0_f64)
        {
            return Err(EllipsoidFluidError::InvalidParameter {
                what: "valid_regime.temperature_k must be finite and > 0 K",
            });
        }
        if let Some(p) = valid_regime.pressure_pa
            && (!p.is_finite() || p < 0.0_f64)
        {
            return Err(EllipsoidFluidError::InvalidParameter {
                what: "valid_regime.pressure_pa must be finite and >= 0 Pa",
            });
        }
        Ok(Self {
            card_chemistry,
            card_phase,
            source_label,
            density_kg_m3,
            dynamic_viscosity_pa_s,
            authority: FluidAuthority::Estimate,
            valid_regime,
        })
    }

    /// Validate that stored density and viscosity remain finite and nonnegative.
    pub fn validate(&self) -> Result<(), EllipsoidFluidError> {
        if !self.density_kg_m3.is_finite() {
            return Err(EllipsoidFluidError::NonFinite {
                field: "density_kg_m3",
            });
        }
        if self.density_kg_m3 < 0.0_f64 {
            return Err(EllipsoidFluidError::InvalidParameter {
                what: "fluid density_kg_m3 must be >= 0",
            });
        }
        if !self.dynamic_viscosity_pa_s.is_finite() {
            return Err(EllipsoidFluidError::NonFinite {
                field: "dynamic_viscosity_pa_s",
            });
        }
        if self.dynamic_viscosity_pa_s < 0.0_f64 {
            return Err(EllipsoidFluidError::InvalidParameter {
                what: "fluid dynamic_viscosity_pa_s must be >= 0",
            });
        }
        Ok(())
    }

    /// Kinematic viscosity `nu = mu / rho` `[m^2/s]`, or `None` when `rho == 0`.
    #[inline]
    #[must_use]
    pub fn kinematic_viscosity_m2_s(&self) -> Option<f64> {
        (self.density_kg_m3 > 0.0_f64).then(|| self.dynamic_viscosity_pa_s / self.density_kg_m3)
    }

    /// Dimensionless Reynolds number `Re = rho * speed * char_length / mu`, or
    /// `None` when `mu == 0`.
    #[inline]
    #[must_use]
    pub fn reynolds(&self, speed_m_s: f64, char_length_m: f64) -> Option<f64> {
        (self.dynamic_viscosity_pa_s > 0.0_f64).then(|| {
            (self.density_kg_m3 * speed_m_s.abs() * char_length_m.abs())
                / self.dynamic_viscosity_pa_s
        })
    }
}

// ---------------------------------------------------------------------------
// Spatial 6D twist, wrench & ambient flow containers (`[angular, linear]`)
// ---------------------------------------------------------------------------

/// 6D spatial velocity or acceleration `[angular(0..3), linear(3..6)]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpatialTwist6 {
    /// Angular component `[rad/s]` (or `[rad/s^2]` for accelerations).
    pub angular: [f64; 3],
    /// Linear component `[m/s]` (or `[m/s^2]` for accelerations).
    pub linear: [f64; 3],
}

impl SpatialTwist6 {
    /// Zero 6D twist.
    pub const ZERO: Self = Self {
        angular: [0.0_f64; 3],
        linear: [0.0_f64; 3],
    };

    /// Construct from `fs_ga::Vec3` angular and linear parts.
    #[inline]
    #[must_use]
    pub fn from_vec3(angular: Vec3, linear: Vec3) -> Self {
        Self {
            angular: [angular.x, angular.y, angular.z],
            linear: [linear.x, linear.y, linear.z],
        }
    }

    /// Pure translational velocity with zero angular velocity.
    #[inline]
    #[must_use]
    pub const fn pure_linear(linear: [f64; 3]) -> Self {
        Self {
            angular: [0.0_f64; 3],
            linear,
        }
    }

    /// Pure angular velocity with zero translational velocity.
    #[inline]
    #[must_use]
    pub const fn pure_angular(angular: [f64; 3]) -> Self {
        Self {
            angular,
            linear: [0.0_f64; 3],
        }
    }

    /// Pack into `[wx, wy, wz, vx, vy, vz]` order.
    #[inline]
    #[must_use]
    pub const fn to_array(self) -> [f64; 6] {
        [
            self.angular[0],
            self.angular[1],
            self.angular[2],
            self.linear[0],
            self.linear[1],
            self.linear[2],
        ]
    }

    /// Validate all six entries are finite.
    pub fn validate(&self, field: &'static str) -> Result<(), EllipsoidFluidError> {
        check_vec3_finite(self.angular, field)?;
        check_vec3_finite(self.linear, field)
    }
}

impl Default for SpatialTwist6 {
    fn default() -> Self {
        Self::ZERO
    }
}

/// 6D spatial wrench `[torque(0..3), force(3..6)]` expressed in body/geom local
/// or world orientation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpatialWrench6 {
    /// Torque `[N*m]`.
    pub torque: [f64; 3],
    /// Force `[N]`.
    pub force: [f64; 3],
}

impl SpatialWrench6 {
    /// Zero 6D wrench.
    pub const ZERO: Self = Self {
        torque: [0.0_f64; 3],
        force: [0.0_f64; 3],
    };

    /// Componentwise sum of two wrenches.
    #[inline]
    #[must_use]
    pub fn add(self, other: Self) -> Self {
        Self {
            torque: add3(self.torque, other.torque),
            force: add3(self.force, other.force),
        }
    }

    /// Scale all 6 wrench components by `s`.
    #[inline]
    #[must_use]
    pub fn scale(self, s: f64) -> Self {
        Self {
            torque: scale3(self.torque, s),
            force: scale3(self.force, s),
        }
    }

    /// Rotate from body/geom local orientation to world orientation via row-major `R`.
    #[inline]
    #[must_use]
    pub fn rotate_to_world(self, rot_local_to_world: &Matrix3x3) -> Self {
        Self {
            torque: mat3_mul_vec(rot_local_to_world, self.torque),
            force: mat3_mul_vec(rot_local_to_world, self.force),
        }
    }

    /// Instantaneous mechanical power `torque . angular + force . linear` `[W]`.
    #[inline]
    #[must_use]
    pub fn power_against(&self, vel: &SpatialTwist6) -> f64 {
        dot3(self.torque, vel.angular) + dot3(self.force, vel.linear)
    }

    /// Pack into `[tx, ty, tz, fx, fy, fz]` order.
    #[inline]
    #[must_use]
    pub const fn to_array(self) -> [f64; 6] {
        [
            self.torque[0],
            self.torque[1],
            self.torque[2],
            self.force[0],
            self.force[1],
            self.force[2],
        ]
    }
}

impl Default for SpatialWrench6 {
    fn default() -> Self {
        Self::ZERO
    }
}

/// Ambient fluid velocity field sampled at a body/geom origin in world coordinates
/// (compatible with `fs-atmo` wind/current velocity vectors).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmbientFluidFlow {
    /// Ambient translational wind/current velocity `v_amb` in world coordinates `[m/s]`.
    pub linear_world: [f64; 3],
    /// Ambient fluid angular velocity `omega_amb` (half-curl vorticity) in world coordinates `[rad/s]`.
    pub angular_world: [f64; 3],
}

impl AmbientFluidFlow {
    /// Quiescent (still) ambient fluid.
    pub const STILL: Self = Self {
        linear_world: [0.0_f64; 3],
        angular_world: [0.0_f64; 3],
    };

    /// Construct from a pure translational wind/current vector `[m/s]`.
    #[inline]
    #[must_use]
    pub const fn uniform_wind(linear_world: [f64; 3]) -> Self {
        Self {
            linear_world,
            angular_world: [0.0_f64; 3],
        }
    }

    /// Construct from `fs_ga::Vec3` world ambient vectors.
    #[inline]
    #[must_use]
    pub fn from_vec3(linear_world: Vec3, angular_world: Vec3) -> Self {
        Self {
            linear_world: [linear_world.x, linear_world.y, linear_world.z],
            angular_world: [angular_world.x, angular_world.y, angular_world.z],
        }
    }

    /// Validate all entries are finite.
    pub fn validate(&self) -> Result<(), EllipsoidFluidError> {
        check_vec3_finite(self.linear_world, "ambient.linear_world")?;
        check_vec3_finite(self.angular_world, "ambient.angular_world")
    }

    /// Compute the body/geom's relative velocity expressed in its local frame:
    /// `v_rel_local = R^T * (v_body_world - v_amb_world)`,
    /// `omega_rel_local = R^T * (omega_body_world - omega_amb_world)`.
    pub fn relative_local_twist(
        &self,
        body_vel_world: &SpatialTwist6,
        rot_local_to_world: &Matrix3x3,
    ) -> Result<SpatialTwist6, EllipsoidFluidError> {
        self.validate()?;
        body_vel_world.validate("body_vel_world")?;
        validate_so3(rot_local_to_world, "rot_local_to_world")?;
        Ok(SpatialTwist6 {
            angular: mat3_t_mul_vec(
                rot_local_to_world,
                sub3(body_vel_world.angular, self.angular_world),
            ),
            linear: mat3_t_mul_vec(
                rot_local_to_world,
                sub3(body_vel_world.linear, self.linear_world),
            ),
        })
    }
}

impl Default for AmbientFluidFlow {
    fn default() -> Self {
        Self::STILL
    }
}

/// Decomposed fluid wrench separating dissipative drag from conservative lift,
/// Magnus, and Kirchhoff added-mass terms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FluidWrenchBreakdown {
    /// Linear Stokes viscous drag wrench (strictly dissipative).
    pub drag_viscous: SpatialWrench6,
    /// Quadratic pressure/skin-friction drag wrench (strictly dissipative).
    pub drag_quadratic: SpatialWrench6,
    /// Total dissipative drag wrench (`drag_viscous + drag_quadratic`).
    pub drag_total: SpatialWrench6,
    /// Kutta–Joukowski circulation lift wrench (orthogonal to `v_rel`, zero work).
    pub kutta_lift: SpatialWrench6,
    /// Magnus rotational lift wrench (orthogonal to `v_rel`, zero work).
    pub magnus_lift: SpatialWrench6,
    /// Kirchhoff inviscid added-mass Coriolis/gyroscopic wrench (energy-conserving).
    pub added_mass_gyro: SpatialWrench6,
    /// Added-mass translational/angular acceleration reaction `-M_v * a_rel` (zero if no accel given).
    pub added_mass_accel: SpatialWrench6,
    /// Combined fluid wrench acting on the body/geom.
    pub total: SpatialWrench6,
}

impl FluidWrenchBreakdown {
    /// Rotate every component wrench from local frame into world orientation.
    #[must_use]
    pub fn rotate_to_world(self, rot_local_to_world: &Matrix3x3) -> Self {
        Self {
            drag_viscous: self.drag_viscous.rotate_to_world(rot_local_to_world),
            drag_quadratic: self.drag_quadratic.rotate_to_world(rot_local_to_world),
            drag_total: self.drag_total.rotate_to_world(rot_local_to_world),
            kutta_lift: self.kutta_lift.rotate_to_world(rot_local_to_world),
            magnus_lift: self.magnus_lift.rotate_to_world(rot_local_to_world),
            added_mass_gyro: self.added_mass_gyro.rotate_to_world(rot_local_to_world),
            added_mass_accel: self.added_mass_accel.rotate_to_world(rot_local_to_world),
            total: self.total.rotate_to_world(rot_local_to_world),
        }
    }
}

// ---------------------------------------------------------------------------
// Energy ledger receipt
// ---------------------------------------------------------------------------

/// Energy-ledger receipt for one fluid interaction step, suitable for direct
/// reconciliation against `Receipt::dissipated_j`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FluidStepReceipt {
    /// Step duration `[s]` (`>= 0`).
    pub dt_s: f64,
    /// Instantaneous or step-averaged drag power `F_drag . v_rel` `[W]` (`<= 0.0`).
    pub drag_power_w: f64,
    /// Mechanical energy irreversibly dissipated into fluid heat `[J]` (`>= 0.0`).
    pub dissipated_j: f64,
    /// Power of Kutta lift force `[W]` (analytically `0.0`).
    pub lift_power_w: f64,
    /// Power of Magnus lift force `[W]` (analytically `0.0`).
    pub magnus_power_w: f64,
    /// Power of Kirchhoff added-mass gyroscopic wrench `[W]` (analytically `0.0`).
    pub added_mass_gyro_power_w: f64,
    /// Virtual fluid added-mass kinetic energy `0.5 * rho * (sum m_v v^2 + sum I_v w^2)` `[J]`.
    pub added_mass_ke_j: f64,
    /// Epistemic authority tier (always [`FluidAuthority::Estimate`]).
    pub authority: FluidAuthority,
}

impl FluidStepReceipt {
    /// Build an energy receipt from a single evaluation at relative local velocity `rel_vel`
    /// held over duration `dt_s` (`dissipated_j = -drag_power_w * dt_s`).
    pub fn from_instantaneous(
        fluid: &FluidCardSample,
        wrench: &FluidWrenchBreakdown,
        rel_vel: &SpatialTwist6,
        m_v_vol_m3: [f64; 3],
        i_v_vol_m5: [f64; 3],
        dt_s: f64,
    ) -> Result<Self, EllipsoidFluidError> {
        validate_dt(dt_s)?;
        fluid.validate()?;
        rel_vel.validate("rel_vel")?;
        let drag_power_w = wrench.drag_total.power_against(rel_vel).min(0.0_f64);
        let dissipated_j = (-drag_power_w) * dt_s;
        Ok(Self {
            dt_s,
            drag_power_w,
            dissipated_j,
            lift_power_w: wrench.kutta_lift.power_against(rel_vel),
            magnus_power_w: wrench.magnus_lift.power_against(rel_vel),
            added_mass_gyro_power_w: wrench.added_mass_gyro.power_against(rel_vel),
            added_mass_ke_j: added_mass_kinetic_energy(
                fluid.density_kg_m3,
                m_v_vol_m3,
                i_v_vol_m5,
                rel_vel,
            ),
            authority: fluid.authority,
        })
    }

    /// Build a second-order trapezoidal energy receipt across step endpoints `(v0, w0)` -> `(v1, w1)`
    /// over `dt_s`, reporting endpoint `added_mass_ke_j` at `v1`.
    pub fn from_trapezoidal_step(
        fluid: &FluidCardSample,
        wrench_start: &FluidWrenchBreakdown,
        vel_start: &SpatialTwist6,
        wrench_end: &FluidWrenchBreakdown,
        vel_end: &SpatialTwist6,
        m_v_vol_m3: [f64; 3],
        i_v_vol_m5: [f64; 3],
        dt_s: f64,
    ) -> Result<Self, EllipsoidFluidError> {
        validate_dt(dt_s)?;
        fluid.validate()?;
        vel_start.validate("vel_start")?;
        vel_end.validate("vel_end")?;
        let p0 = wrench_start
            .drag_total
            .power_against(vel_start)
            .min(0.0_f64);
        let p1 = wrench_end.drag_total.power_against(vel_end).min(0.0_f64);
        let avg_drag_power = 0.5_f64 * (p0 + p1);
        let lift_power_w = 0.5_f64
            * (wrench_start.kutta_lift.power_against(vel_start)
                + wrench_end.kutta_lift.power_against(vel_end));
        let magnus_power_w = 0.5_f64
            * (wrench_start.magnus_lift.power_against(vel_start)
                + wrench_end.magnus_lift.power_against(vel_end));
        let gyro_power_w = 0.5_f64
            * (wrench_start.added_mass_gyro.power_against(vel_start)
                + wrench_end.added_mass_gyro.power_against(vel_end));
        Ok(Self {
            dt_s,
            drag_power_w: avg_drag_power,
            dissipated_j: (-avg_drag_power) * dt_s,
            lift_power_w,
            magnus_power_w,
            added_mass_gyro_power_w: gyro_power_w,
            added_mass_ke_j: added_mass_kinetic_energy(
                fluid.density_kg_m3,
                m_v_vol_m3,
                i_v_vol_m5,
                vel_end,
            ),
            authority: fluid.authority,
        })
    }
}

/// Compute virtual fluid added-mass kinetic energy `0.5 * rho * (v^T M_v v + w^T I_v w)` `[J]`.
#[inline]
#[must_use]
pub fn added_mass_kinetic_energy(
    density_kg_m3: f64,
    m_v_vol_m3: [f64; 3],
    i_v_vol_m5: [f64; 3],
    rel_vel: &SpatialTwist6,
) -> f64 {
    let v = rel_vel.linear;
    let w = rel_vel.angular;
    let t_lin =
        (m_v_vol_m3[0] * v[0] * v[0] + m_v_vol_m3[1] * v[1] * v[1]) + m_v_vol_m3[2] * v[2] * v[2];
    let t_ang =
        (i_v_vol_m5[0] * w[0] * w[0] + i_v_vol_m5[1] * w[1] * w[1]) + i_v_vol_m5[2] * w[2] * w[2];
    0.5_f64 * density_kg_m3 * (t_lin + t_ang)
}

// ---------------------------------------------------------------------------
// Inertia-box fallback model (MuJoCo `mj_inertiaBoxFluidModel`)
// ---------------------------------------------------------------------------

/// Equivalent homogeneous inertia-box fluid drag model (MuJoCo
/// `engine_passive.c:1286-1342`).
///
/// Maps principal body moments `(I_x, I_y, I_z)` and mass `m` to an equivalent
/// box `b_x = sqrt(6 * (I_y + I_z - I_x) / m)` (and cyclic permutations) with
/// mean Stokes diameter `d = (b_x + b_y + b_z) / 3`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InertiaBoxFluid {
    mass_kg: f64,
    principal_inertia_kg_m2: [f64; 3],
    box_sides_m: [f64; 3],
    mean_diameter_m: f64,
}

impl InertiaBoxFluid {
    /// Construct and validate an [`InertiaBoxFluid`] from body mass `mass_kg`
    /// and principal inertia moments `[I_x, I_y, I_z]` `[kg*m^2]`.
    ///
    /// Refuses non-positive mass/inertias and violations of the rigid-body
    /// triangle inequality `I_j + I_k >= I_i`.
    pub fn new(
        mass_kg: f64,
        principal_inertia_kg_m2: [f64; 3],
    ) -> Result<Self, EllipsoidFluidError> {
        if !mass_kg.is_finite() {
            return Err(EllipsoidFluidError::NonFinite { field: "mass_kg" });
        }
        if mass_kg <= 0.0_f64 {
            return Err(EllipsoidFluidError::InvalidParameter {
                what: "body mass_kg must be > 0",
            });
        }
        check_vec3_finite(principal_inertia_kg_m2, "principal_inertia_kg_m2")?;
        for moment in principal_inertia_kg_m2 {
            if moment <= 0.0_f64 {
                return Err(EllipsoidFluidError::InvalidParameter {
                    what: "principal inertia moments must be > 0",
                });
            }
        }
        let max_i = principal_inertia_kg_m2[0]
            .max(principal_inertia_kg_m2[1])
            .max(principal_inertia_kg_m2[2]);
        let tol = INERTIA_TRIANGLE_RTOL * max_i;
        let slacks = [
            (principal_inertia_kg_m2[1] + principal_inertia_kg_m2[2]) - principal_inertia_kg_m2[0],
            (principal_inertia_kg_m2[2] + principal_inertia_kg_m2[0]) - principal_inertia_kg_m2[1],
            (principal_inertia_kg_m2[0] + principal_inertia_kg_m2[1]) - principal_inertia_kg_m2[2],
        ];
        for (axis, &slack) in slacks.iter().enumerate() {
            if slack < -tol {
                return Err(EllipsoidFluidError::InertiaTriangleViolation {
                    mass_kg,
                    inertia_kg_m2: principal_inertia_kg_m2,
                    axis,
                    slack,
                });
            }
        }
        let box_sides_m = [
            det::sqrt(6.0_f64 * slacks[0].max(0.0_f64) / mass_kg),
            det::sqrt(6.0_f64 * slacks[1].max(0.0_f64) / mass_kg),
            det::sqrt(6.0_f64 * slacks[2].max(0.0_f64) / mass_kg),
        ];
        let mean_diameter_m = ((box_sides_m[0] + box_sides_m[1]) + box_sides_m[2]) / 3.0_f64;
        Ok(Self {
            mass_kg,
            principal_inertia_kg_m2,
            box_sides_m,
            mean_diameter_m,
        })
    }

    /// Body mass `[kg]`.
    #[inline]
    #[must_use]
    pub const fn mass_kg(&self) -> f64 {
        self.mass_kg
    }

    /// Principal inertia moments `[I_x, I_y, I_z]` `[kg*m^2]`.
    #[inline]
    #[must_use]
    pub const fn principal_inertia_kg_m2(&self) -> [f64; 3] {
        self.principal_inertia_kg_m2
    }

    /// Equivalent homogeneous box side lengths `[b_x, b_y, b_z]` `[m]`.
    #[inline]
    #[must_use]
    pub const fn box_sides_m(&self) -> [f64; 3] {
        self.box_sides_m
    }

    /// Mean diameter `d = (b_x + b_y + b_z) / 3` `[m]` used for Stokes drag.
    #[inline]
    #[must_use]
    pub const fn mean_diameter_m(&self) -> f64 {
        self.mean_diameter_m
    }

    /// Evaluate the inertia-box fluid drag wrench expressed in the body's
    /// principal inertia frame.
    pub fn eval_local(
        &self,
        fluid: &FluidCardSample,
        rel_vel: &SpatialTwist6,
    ) -> Result<FluidWrenchBreakdown, EllipsoidFluidError> {
        fluid.validate()?;
        rel_vel.validate("rel_vel")?;
        let rho = fluid.density_kg_m3;
        let mu = fluid.dynamic_viscosity_pa_s;
        let [bx, by, bz] = self.box_sides_m;
        let d = self.mean_diameter_m;
        let w = rel_vel.angular;
        let v = rel_vel.linear;

        let drag_viscous = if mu > 0.0_f64 {
            let c_lin = -3.0_f64 * PI * d * mu;
            let c_ang = -PI * (d * d * d) * mu;
            SpatialWrench6 {
                torque: [c_ang * w[0], c_ang * w[1], c_ang * w[2]],
                force: [c_lin * v[0], c_lin * v[1], c_lin * v[2]],
            }
        } else {
            SpatialWrench6::ZERO
        };

        let drag_quadratic = if rho > 0.0_f64 {
            let bx4 = pow4(bx);
            let by4 = pow4(by);
            let bz4 = pow4(bz);
            let inv64 = 1.0_f64 / 64.0_f64;
            SpatialWrench6 {
                torque: [
                    -(rho * bx * (by4 + bz4) * inv64) * w[0].abs() * w[0],
                    -(rho * by * (bx4 + bz4) * inv64) * w[1].abs() * w[1],
                    -(rho * bz * (bx4 + by4) * inv64) * w[2].abs() * w[2],
                ],
                force: [
                    -(0.5_f64 * rho * by * bz) * v[0].abs() * v[0],
                    -(0.5_f64 * rho * bx * bz) * v[1].abs() * v[1],
                    -(0.5_f64 * rho * bx * by) * v[2].abs() * v[2],
                ],
            }
        } else {
            SpatialWrench6::ZERO
        };

        let drag_total = drag_viscous.add(drag_quadratic);
        Ok(FluidWrenchBreakdown {
            drag_viscous,
            drag_quadratic,
            drag_total,
            kutta_lift: SpatialWrench6::ZERO,
            magnus_lift: SpatialWrench6::ZERO,
            added_mass_gyro: SpatialWrench6::ZERO,
            added_mass_accel: SpatialWrench6::ZERO,
            total: drag_total,
        })
    }

    /// Evaluate the exact diagonal **PSD** 6×6 damping metric block
    /// `D = -dF_drag / dv_rel_local` for implicit `DiscreteMetric` (`M + h D + h^2 K`).
    pub fn dissipative_metric_block_6x6(
        &self,
        fluid: &FluidCardSample,
        rel_vel: &SpatialTwist6,
    ) -> Result<Matrix6x6, EllipsoidFluidError> {
        fluid.validate()?;
        rel_vel.validate("rel_vel")?;
        let rho = fluid.density_kg_m3;
        let mu = fluid.dynamic_viscosity_pa_s;
        let [bx, by, bz] = self.box_sides_m;
        let d = self.mean_diameter_m;
        let w = rel_vel.angular;
        let v = rel_vel.linear;

        let visc_ang = PI * (d * d * d) * mu;
        let visc_lin = 3.0_f64 * PI * d * mu;
        let bx4 = pow4(bx);
        let by4 = pow4(by);
        let bz4 = pow4(bz);
        // d(-c * |w| * w)/dw = -2 * c * |w| -> D = +2 * c * |w|; 2/64 = 1/32.
        let inv32 = 1.0_f64 / 32.0_f64;

        let mut block = [[0.0_f64; 6]; 6];
        block[0][0] = visc_ang + (rho * bx * (by4 + bz4) * inv32) * w[0].abs();
        block[1][1] = visc_ang + (rho * by * (bx4 + bz4) * inv32) * w[1].abs();
        block[2][2] = visc_ang + (rho * bz * (bx4 + by4) * inv32) * w[2].abs();
        // d(-0.5 * rho * A * |v| * v)/dv = -rho * A * |v| -> D = +rho * A * |v|.
        block[3][3] = visc_lin + (rho * by * bz) * v[0].abs();
        block[4][4] = visc_lin + (rho * bx * bz) * v[1].abs();
        block[5][5] = visc_lin + (rho * bx * by) * v[2].abs();
        Ok(block)
    }

    /// Evaluate the energy-ledger receipt for a step of duration `dt_s`.
    pub fn step_receipt(
        &self,
        fluid: &FluidCardSample,
        rel_vel: &SpatialTwist6,
        dt_s: f64,
    ) -> Result<(FluidWrenchBreakdown, FluidStepReceipt), EllipsoidFluidError> {
        let wrench = self.eval_local(fluid, rel_vel)?;
        let receipt = FluidStepReceipt::from_instantaneous(
            fluid,
            &wrench,
            rel_vel,
            [0.0_f64; 3],
            [0.0_f64; 3],
            dt_s,
        )?;
        Ok((wrench, receipt))
    }
}

// ---------------------------------------------------------------------------
// Lamb virtual added mass via 15-point Gauss-Kronrod (G7/K15) quadrature
// ---------------------------------------------------------------------------

/// Receipt holding Lamb's virtual added-mass geometric factors and `G7/K15`
/// quadrature diagnostics for a triaxial ellipsoid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LambAddedMassReceipt {
    /// Positive ellipsoid semi-axes `[a, b, c]` `[m]`.
    pub semiaxes_m: [f64; 3],
    /// Ellipsoid volume `V = (4/3) * pi * a * b * c` `[m^3]`.
    pub volume_m3: f64,
    /// Lamb dimensionless integrals `[alpha_0, beta_0, gamma_0]` (exact sum `= 2.0`).
    pub kappa: [f64; 3],
    /// Per-axis embedded `|K15 - G7|` quadrature error estimate.
    pub kappa_error_est: [f64; 3],
    /// Deviation from Lamb's exact identity `|(alpha_0 + beta_0 + gamma_0) - 2.0|`.
    pub kappa_sum_defect: f64,
    /// Number of `G7/K15` panels evaluated along each principal axis.
    pub panels_used: [usize; 3],
    /// Geometric virtual added-mass factors `[m^3]` (physical added mass is `rho * m_v_vol_m3` `[kg]`).
    /// For a sphere of radius `R`, `m_v_vol_m3 == [(2/3)*pi*R^3; 3] == [0.5 * V; 3]`.
    pub m_v_vol_m3: [f64; 3],
    /// Geometric virtual added-inertia factors `[m^5]` (physical added inertia is `rho * i_v_vol_m5` `[kg*m^2]`).
    /// For a sphere, `i_v_vol_m5 == [0.0; 3]`.
    pub i_v_vol_m5: [f64; 3],
}

/// Evaluate a single 15-point Gauss–Kronrod (`G7/K15`) panel on `[a, b] <= [0, 1]`
/// for normalized semi-axes `(sx, sy, sz)` with `l = x^3 / (1 - x)^2`.
fn lamb_gk15_panel(
    a: f64,
    b: f64,
    inv_sx2: f64,
    inv_sy2: f64,
    inv_sz2: f64,
    scale: f64,
) -> (f64, f64) {
    let mid = 0.5_f64 * (a + b);
    let half = 0.5_f64 * (b - a);
    let eval_at = |x: f64| -> f64 {
        let omx = 1.0_f64 - x;
        if x <= 0.0_f64 || omx <= 0.0_f64 {
            return 0.0_f64;
        }
        let x2 = x * x;
        let omx2 = omx * omx;
        let l_val = (x2 * x) / omx2;
        let dl_dx = (x2 * (3.0_f64 - x)) / (omx2 * omx);
        let lam = scale * l_val;
        let rx = 1.0_f64 + lam * inv_sx2;
        let ry = 1.0_f64 + lam * inv_sy2;
        let rz = 1.0_f64 + lam * inv_sz2;
        let denom = rx * det::sqrt(rx * ry * rz);
        (scale * dl_dx) / denom
    };

    let f_center = eval_at(mid);
    let mut sum_k15 = WGK_HALF[7] * f_center;
    let mut sum_g7 = WG_HALF[3] * f_center;

    for i in 0..7 {
        let offset = half * XGK_HALF[i];
        let f_sum = eval_at(mid - offset) + eval_at(mid + offset);
        sum_k15 += WGK_HALF[i] * f_sum;
        if i % 2 == 1 {
            sum_g7 += WG_HALF[i / 2] * f_sum;
        }
    }

    let k15 = half * sum_k15 * inv_sx2;
    let g7 = half * sum_g7 * inv_sx2;
    (k15, (k15 - g7).abs())
}

/// Evaluate the unrefined single-panel 15-point Gauss–Kronrod (`G7/K15`) rule
/// for Lamb's integral `kappa_x` along `dx` under `l = x^3 / (1 - x)^2`,
/// returning `(k15_estimate, |k15 - g7|)`.
///
/// Exposed for quadrature diagnostics; note that single-panel `K15` yields
/// `~2.5e-7` accuracy on a sphere whereas [`compute_lamb_added_mass`] refines
/// adaptively to `< 1e-14`.
#[must_use]
pub fn lamb_kappa_gk15_single_panel(dx: f64, dy: f64, dz: f64) -> (f64, f64) {
    let d_max = dx.max(dy).max(dz);
    let sx = dx / d_max;
    let sy = dy / d_max;
    let sz = dz / d_max;
    let inv_sx2 = 1.0_f64 / (sx * sx);
    let inv_sy2 = 1.0_f64 / (sy * sy);
    let inv_sz2 = 1.0_f64 / (sz * sz);
    let prod = (sx * sx * sx) * (sy * sz);
    let scale = det::pow(prod, 0.4_f64);
    lamb_gk15_panel(0.0_f64, 1.0_f64, inv_sx2, inv_sy2, inv_sz2, scale)
}

/// Adaptive stack-allocated `G7/K15` integration of Lamb's elliptical integral
/// `kappa_x` along `dx` (zero heap allocations, deterministic panel order).
fn lamb_kappa_adaptive_gk15(dx: f64, dy: f64, dz: f64) -> (f64, f64, usize) {
    let d_max = dx.max(dy).max(dz);
    let sx = dx / d_max;
    let sy = dy / d_max;
    let sz = dz / d_max;
    let inv_sx2 = 1.0_f64 / (sx * sx);
    let inv_sy2 = 1.0_f64 / (sy * sy);
    let inv_sz2 = 1.0_f64 / (sz * sz);
    let prod = (sx * sx * sx) * (sy * sz);
    let scale = det::pow(prod, 0.4_f64);

    // Fixed-capacity panel table storing `(a, b, val, err)`.
    let mut panels = [(0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64); LAMB_MAX_PANELS];
    let mut count = LAMB_INITIAL_PANELS;
    let h0 = 1.0_f64 / (LAMB_INITIAL_PANELS as f64);
    for (p, slot) in panels.iter_mut().take(LAMB_INITIAL_PANELS).enumerate() {
        let a = (p as f64) * h0;
        let b = if p + 1 == LAMB_INITIAL_PANELS {
            1.0_f64
        } else {
            ((p + 1) as f64) * h0
        };
        let (val, err) = lamb_gk15_panel(a, b, inv_sx2, inv_sy2, inv_sz2, scale);
        *slot = (a, b, val, err);
    }

    while count < LAMB_MAX_PANELS {
        let mut total_val = 0.0_f64;
        let mut total_err = 0.0_f64;
        let mut worst_idx = 0usize;
        let mut worst_err = -1.0_f64;
        for (idx, &(_, _, v, e)) in panels.iter().take(count).enumerate() {
            total_val += v;
            total_err += e;
            if e > worst_err {
                worst_err = e;
                worst_idx = idx;
            }
        }
        let target = LAMB_GK15_TOL * (1.0_f64 + total_val.abs());
        if total_err <= target {
            break;
        }
        let (a, b, _, _) = panels[worst_idx];
        let mid = 0.5_f64 * (a + b);
        if mid.to_bits() == a.to_bits() || mid.to_bits() == b.to_bits() {
            break;
        }
        let (vl, el) = lamb_gk15_panel(a, mid, inv_sx2, inv_sy2, inv_sz2, scale);
        let (vr, er) = lamb_gk15_panel(mid, b, inv_sx2, inv_sy2, inv_sz2, scale);
        panels[worst_idx] = (a, mid, vl, el);
        panels[count] = (mid, b, vr, er);
        count += 1;
    }

    // Sort panels by ascending left endpoint for canonical deterministic summation.
    for i in 1..count {
        let mut j = i;
        while j > 0 && panels[j].0 < panels[j - 1].0 {
            panels.swap(j, j - 1);
            j -= 1;
        }
    }

    let mut total_val = 0.0_f64;
    let mut total_err = 0.0_f64;
    for &(_, _, v, e) in panels.iter().take(count) {
        total_val += v;
        total_err += e;
    }
    (total_val, total_err, count)
}

/// Precompute Lamb's virtual added-mass geometric factors `(m_v_vol_m3, i_v_vol_m5)`
/// for a triaxial ellipsoid with semi-axes `semiaxes_m = [a, b, c]` `[m]` via
/// adaptive 15-point Gauss–Kronrod (`G7/K15`) quadrature.
///
/// Matches MuJoCo `engine_setconst.c:449-475` and Lamb (*Hydrodynamics*, §114)
/// to full double precision (`<= 1e-13`).
pub fn compute_lamb_added_mass(
    semiaxes_m: [f64; 3],
) -> Result<LambAddedMassReceipt, EllipsoidFluidError> {
    validate_semiaxes(semiaxes_m)?;
    let [dx, dy, dz] = semiaxes_m;
    let volume_m3 = (4.0_f64 / 3.0_f64) * PI * dx * dy * dz;

    let (kx, ex, px) = lamb_kappa_adaptive_gk15(dx, dy, dz);
    let (ky, ey, py) = lamb_kappa_adaptive_gk15(dy, dz, dx);
    let (kz, ez, pz) = lamb_kappa_adaptive_gk15(dz, dx, dy);

    let dx2 = dx * dx;
    let dy2 = dy * dy;
    let dz2 = dz * dz;
    let yz = dy2 - dz2;
    let zx = dz2 - dx2;
    let xy = dx2 - dy2;

    let ix_fac = virtual_inertia_factor(yz, dy2 + dz2, ky, kz);
    let iy_fac = virtual_inertia_factor(zx, dz2 + dx2, kz, kx);
    let iz_fac = virtual_inertia_factor(xy, dx2 + dy2, kx, ky);

    let m_v_vol_m3 = [
        volume_m3 * kx / (2.0_f64 - kx).max(MIN_VAL),
        volume_m3 * ky / (2.0_f64 - ky).max(MIN_VAL),
        volume_m3 * kz / (2.0_f64 - kz).max(MIN_VAL),
    ];
    let i_v_vol_m5 = [
        (volume_m3 * ix_fac) / 5.0_f64,
        (volume_m3 * iy_fac) / 5.0_f64,
        (volume_m3 * iz_fac) / 5.0_f64,
    ];
    let kappa_sum_defect = (((kx + ky) + kz) - 2.0_f64).abs();

    Ok(LambAddedMassReceipt {
        semiaxes_m,
        volume_m3,
        kappa: [kx, ky, kz],
        kappa_error_est: [ex, ey, ez],
        kappa_sum_defect,
        panels_used: [px, py, pz],
        m_v_vol_m3,
        i_v_vol_m5,
    })
}

#[inline]
fn virtual_inertia_factor(diff_sq: f64, sum_sq: f64, k_a: f64, k_b: f64) -> f64 {
    let numer = (diff_sq * diff_sq) * (k_b - k_a).abs();
    if numer == 0.0_f64 {
        return 0.0_f64;
    }
    let denom = (2.0_f64 * diff_sq + sum_sq * (k_a - k_b)).abs();
    numer / denom.max(MIN_VAL)
}

// ---------------------------------------------------------------------------
// Per-geom ellipsoid fluid model + PSD implicit drag metric (`82196b63e`)
// ---------------------------------------------------------------------------

/// Empirical dimensionless interaction coefficients for [`EllipsoidFluid`].
///
/// Every drag/lift constant is explicitly tagged `fitted = true` with source
/// provenance (Operating Rule 2).
///
/// Note on sphere quadratic drag normalization (matching MuJoCo
/// `engine_passive.c:1539`): for a sphere of radius `R`, `A_proj = A_max = pi * R^2`,
/// so `F_quad = -c_blunt * rho * (pi * R^2) * |v| * v` (`c_blunt = 0.5 * C_d`).
#[derive(Debug, Clone, PartialEq)]
pub struct EllipsoidFluidCoefs {
    /// Overall fluid interaction multiplier (`1.0` default; `0.0` disables fluid forces).
    pub interaction_scale: f64,
    /// Blunt-body quadratic pressure drag coefficient (`c_blunt = 0.5 * C_d`).
    pub c_blunt: FittedCoefficient,
    /// Slender-body quadratic skin-friction drag coefficient.
    pub c_slender: FittedCoefficient,
    /// Angular quadratic rotational drag coefficient.
    pub c_angular: FittedCoefficient,
    /// Kutta–Joukowski circulation lift coefficient.
    pub c_kutta: FittedCoefficient,
    /// Magnus rotational circulation lift coefficient.
    pub c_magnus: FittedCoefficient,
}

/// Citation string for MuJoCo 4.1.1 default ellipsoid fluid coefficients.
pub const MUJOCO_FLUID_COEFS_SOURCE: &str =
    "MuJoCo 4.1.1 user_init.c:150-154; Andersen, Pesavento & Wang (JFM 541, 2005)";

impl EllipsoidFluidCoefs {
    /// MuJoCo 4.1.1 default fitted ellipsoid fluid coefficients
    /// (`c_blunt = 0.5`, `c_slender = 0.25`, `c_angular = 1.5`, `c_kutta = 1.0`,
    /// `c_magnus = 1.0`).
    #[must_use]
    pub const fn mujoco_default() -> Self {
        Self {
            interaction_scale: 1.0_f64,
            c_blunt: FittedCoefficient::new_fitted("c_blunt", 0.5_f64, MUJOCO_FLUID_COEFS_SOURCE),
            c_slender: FittedCoefficient::new_fitted(
                "c_slender",
                0.25_f64,
                MUJOCO_FLUID_COEFS_SOURCE,
            ),
            c_angular: FittedCoefficient::new_fitted(
                "c_angular",
                1.5_f64,
                MUJOCO_FLUID_COEFS_SOURCE,
            ),
            c_kutta: FittedCoefficient::new_fitted("c_kutta", 1.0_f64, MUJOCO_FLUID_COEFS_SOURCE),
            c_magnus: FittedCoefficient::new_fitted("c_magnus", 1.0_f64, MUJOCO_FLUID_COEFS_SOURCE),
        }
    }

    /// Construct custom empirically fitted coefficients with explicit provenance `source`.
    #[must_use]
    pub const fn custom_fitted(
        c_blunt: f64,
        c_slender: f64,
        c_angular: f64,
        c_kutta: f64,
        c_magnus: f64,
        source: &'static str,
    ) -> Self {
        Self {
            interaction_scale: 1.0_f64,
            c_blunt: FittedCoefficient::new_fitted("c_blunt", c_blunt, source),
            c_slender: FittedCoefficient::new_fitted("c_slender", c_slender, source),
            c_angular: FittedCoefficient::new_fitted("c_angular", c_angular, source),
            c_kutta: FittedCoefficient::new_fitted("c_kutta", c_kutta, source),
            c_magnus: FittedCoefficient::new_fitted("c_magnus", c_magnus, source),
        }
    }

    /// Validate all coefficients are finite, nonnegative, and sourced.
    pub fn validate(&self) -> Result<(), EllipsoidFluidError> {
        if !self.interaction_scale.is_finite() {
            return Err(EllipsoidFluidError::NonFinite {
                field: "interaction_scale",
            });
        }
        if self.interaction_scale < 0.0_f64 {
            return Err(EllipsoidFluidError::InvalidParameter {
                what: "interaction_scale must be >= 0",
            });
        }
        self.c_blunt.validate()?;
        self.c_slender.validate()?;
        self.c_angular.validate()?;
        self.c_kutta.validate()?;
        self.c_magnus.validate()
    }
}

impl Default for EllipsoidFluidCoefs {
    fn default() -> Self {
        Self::mujoco_default()
    }
}

/// Receipt emitted by [`EllipsoidFluid::dissipative_metric_block_6x6`] recording
/// both the raw symmetrized drag eigenvalues and the strictly PSD projected 6×6
/// implicit damping matrix (guarding against MuJoCo 4.1.0 bug `82196b63e`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DissipativeMetricReceipt {
    /// Strictly symmetric positive-semidefinite 6×6 damping block `D_psd`
    /// (`[angular(0..3), linear(3..6)]`) for implicit `M + h D_psd + h^2 K`.
    pub block_6x6: Matrix6x6,
    /// Ascending eigenvalues of the raw symmetrized angular block `-0.5*(J_ang + J_ang^T)`.
    pub raw_ang_eigenvalues: [f64; 3],
    /// Ascending eigenvalues of the raw symmetrized linear block `-0.5*(J_lin + J_lin^T)`.
    pub raw_lin_eigenvalues: [f64; 3],
    /// Clamped (`max(0.0, lambda)`) angular damping eigenvalues.
    pub clamped_ang_eigenvalues: [f64; 3],
    /// Clamped (`max(0.0, lambda)`) linear damping eigenvalues.
    pub clamped_lin_eigenvalues: [f64; 3],
    /// `true` if either raw symmetrized drag block had a strictly negative eigenvalue.
    pub was_indefinite: bool,
}

/// Precomputed per-geom closed-form triaxial ellipsoid fluid interaction model.
#[derive(Debug, Clone, PartialEq)]
pub struct EllipsoidFluid {
    semiaxes_m: [f64; 3],
    coefs: EllipsoidFluidCoefs,
    lamb: LambAddedMassReceipt,
    d_max: f64,
    norm_s: [f64; 3],
    a_max: f64,
    eq_sphere_diam: f64,
    lin_visc_geom: f64,
    ang_visc_geom: f64,
    mom_coef: [f64; 3],
}

impl EllipsoidFluid {
    /// Construct an [`EllipsoidFluid`] model and precompute its Lamb virtual
    /// added-mass factors via adaptive 15-point Gauss–Kronrod (`G7/K15`) quadrature.
    pub fn new(
        semiaxes_m: [f64; 3],
        coefs: EllipsoidFluidCoefs,
    ) -> Result<Self, EllipsoidFluidError> {
        validate_semiaxes(semiaxes_m)?;
        coefs.validate()?;
        let lamb = compute_lamb_added_mass(semiaxes_m)?;
        let [s0, s1, s2] = semiaxes_m;
        let d_max = s0.max(s1).max(s2);
        let d_min = s0.min(s1).min(s2);
        let d_mid = ((s0 + s1) + s2) - d_max - d_min;
        let inv_d_max = 1.0_f64 / d_max;
        let norm_s = [s0 * inv_d_max, s1 * inv_d_max, s2 * inv_d_max];
        let a_max = PI * d_max * d_mid;
        let eq_sphere_diam = (2.0_f64 / 3.0_f64) * ((s0 + s1) + s2);
        let lin_visc_geom = 3.0_f64 * PI * eq_sphere_diam;
        let ang_visc_geom = PI * (eq_sphere_diam * eq_sphere_diam * eq_sphere_diam);
        let i_max = (8.0_f64 / 15.0_f64) * PI * d_mid * pow4(d_max);
        let ii = [
            ellipsoid_max_moment(semiaxes_m, 0),
            ellipsoid_max_moment(semiaxes_m, 1),
            ellipsoid_max_moment(semiaxes_m, 2),
        ];
        let ca = coefs.c_angular.value;
        let cs = coefs.c_slender.value;
        let mom_coef = [
            ca * ii[0] + cs * (i_max - ii[0]),
            ca * ii[1] + cs * (i_max - ii[1]),
            ca * ii[2] + cs * (i_max - ii[2]),
        ];
        Ok(Self {
            semiaxes_m,
            coefs,
            lamb,
            d_max,
            norm_s,
            a_max,
            eq_sphere_diam,
            lin_visc_geom,
            ang_visc_geom,
            mom_coef,
        })
    }

    /// Semi-axes `[a, b, c]` `[m]`.
    #[inline]
    #[must_use]
    pub const fn semiaxes_m(&self) -> [f64; 3] {
        self.semiaxes_m
    }

    /// Empirical fitted interaction coefficients.
    #[inline]
    #[must_use]
    pub const fn coefs(&self) -> &EllipsoidFluidCoefs {
        &self.coefs
    }

    /// Precomputed Lamb added-mass factors and `G7/K15` quadrature receipt.
    #[inline]
    #[must_use]
    pub const fn lamb_added_mass(&self) -> &LambAddedMassReceipt {
        &self.lamb
    }

    /// Equivalent mean sphere diameter `D_eq = (2/3) * (a + b + c)` `[m]`.
    #[inline]
    #[must_use]
    pub const fn eq_sphere_diameter_m(&self) -> f64 {
        self.eq_sphere_diam
    }

    /// Physical fluid translational added mass `rho * m_v_vol_m3` `[kg]`.
    #[inline]
    #[must_use]
    pub fn physical_added_mass_kg(&self, fluid: &FluidCardSample) -> [f64; 3] {
        scale3(self.lamb.m_v_vol_m3, fluid.density_kg_m3)
    }

    /// Physical fluid rotational added inertia `rho * i_v_vol_m5` `[kg*m^2]`.
    #[inline]
    #[must_use]
    pub fn physical_added_inertia_kg_m2(&self, fluid: &FluidCardSample) -> [f64; 3] {
        scale3(self.lamb.i_v_vol_m5, fluid.density_kg_m3)
    }

    /// Evaluate all fluid wrench components expressed in the ellipsoid's local frame.
    ///
    /// Pass `rel_accel = Some(&a_rel)` to also include `-rho * diag(I_v, m_v) * a_rel`;
    /// pass `None` when added mass is assembled directly into the body's mass matrix
    /// (matching MuJoCo `engine_passive.c:1386`).
    pub fn eval_local(
        &self,
        fluid: &FluidCardSample,
        rel_vel: &SpatialTwist6,
        rel_accel: Option<&SpatialTwist6>,
    ) -> Result<FluidWrenchBreakdown, EllipsoidFluidError> {
        fluid.validate()?;
        rel_vel.validate("rel_vel")?;
        if let Some(acc) = rel_accel {
            acc.validate("rel_accel")?;
        }
        let gscale = self.coefs.interaction_scale;
        if gscale == 0.0_f64 {
            return Ok(FluidWrenchBreakdown {
                drag_viscous: SpatialWrench6::ZERO,
                drag_quadratic: SpatialWrench6::ZERO,
                drag_total: SpatialWrench6::ZERO,
                kutta_lift: SpatialWrench6::ZERO,
                magnus_lift: SpatialWrench6::ZERO,
                added_mass_gyro: SpatialWrench6::ZERO,
                added_mass_accel: SpatialWrench6::ZERO,
                total: SpatialWrench6::ZERO,
            });
        }

        let rho = fluid.density_kg_m3;
        let mu = fluid.dynamic_viscosity_pa_s;
        let w = rel_vel.angular;
        let v = rel_vel.linear;
        let mv = self.lamb.m_v_vol_m3;
        let iv = self.lamb.i_v_vol_m5;

        // 1. Kirchhoff inviscid added-mass gyroscopic + optional acceleration wrench.
        let p_v = [rho * mv[0] * v[0], rho * mv[1] * v[1], rho * mv[2] * v[2]];
        let l_v = [rho * iv[0] * w[0], rho * iv[1] * w[1], rho * iv[2] * w[2]];
        let added_mass_gyro = SpatialWrench6 {
            torque: add3(cross3(p_v, v), cross3(l_v, w)),
            force: cross3(p_v, w),
        }
        .scale(gscale);

        let added_mass_accel = match rel_accel {
            Some(acc) => SpatialWrench6 {
                torque: [
                    -rho * iv[0] * acc.angular[0],
                    -rho * iv[1] * acc.angular[1],
                    -rho * iv[2] * acc.angular[2],
                ],
                force: [
                    -rho * mv[0] * acc.linear[0],
                    -rho * mv[1] * acc.linear[1],
                    -rho * mv[2] * acc.linear[2],
                ],
            }
            .scale(gscale),
            None => SpatialWrench6::ZERO,
        };

        // 2. Magnus force: c_magnus * rho * V * (w x v) (orthogonal to v).
        let magnus_coef = gscale * self.coefs.c_magnus.value * rho * self.lamb.volume_m3;
        let magnus_lift = SpatialWrench6 {
            torque: [0.0_f64; 3],
            force: scale3(cross3(w, v), magnus_coef),
        };

        // 3. Projected cross-section A_proj and Kutta-Joukowski lift (orthogonal to v).
        let speed = norm3(v);
        let (a_proj, kutta_force) = if speed > MIN_VAL && rho > 0.0_f64 {
            let inv_speed = 1.0_f64 / speed;
            let vu = scale3(v, inv_speed);
            let s = self.norm_s;
            let a_raw = (s[1] * s[2]) * (s[1] * s[2]);
            let b_raw = (s[2] * s[0]) * (s[2] * s[0]);
            let c_raw = (s[0] * s[1]) * (s[0] * s[1]);
            let proj_num = (a_raw * vu[0] * vu[0] + b_raw * vu[1] * vu[1]) + c_raw * vu[2] * vu[2];
            let inv_pn = if proj_num > MIN_VAL {
                1.0_f64 / proj_num
            } else {
                0.0_f64
            };
            let a = a_raw * inv_pn;
            let b = b_raw * inv_pn;
            let c = c_raw * inv_pn;
            let proj_denom =
                (a * a * vu[0] * vu[0] + b * b * vu[1] * vu[1]) + c * c * vu[2] * vu[2];
            let ap = PI * (self.d_max * self.d_max) * det::sqrt(proj_num * proj_denom);
            let nrm = [a * vu[0], b * vu[1], c * vu[2]];
            let cos_alpha = if proj_denom > MIN_VAL {
                1.0_f64 / proj_denom
            } else {
                0.0_f64
            };
            let k_fac = gscale * self.coefs.c_kutta.value * rho * cos_alpha * ap;
            let circ = scale3(cross3(nrm, v), k_fac);
            (ap, cross3(circ, v))
        } else {
            (0.0_f64, [0.0_f64; 3])
        };
        let kutta_lift = SpatialWrench6 {
            torque: [0.0_f64; 3],
            force: kutta_force,
        };

        // 4. Stokes viscous drag + quadratic blunt/slender/angular drag (strictly passive).
        let visc_lin = gscale * mu * self.lin_visc_geom;
        let visc_ang = gscale * mu * self.ang_visc_geom;
        let drag_viscous = SpatialWrench6 {
            torque: scale3(w, -visc_ang),
            force: scale3(v, -visc_lin),
        };

        let cb = self.coefs.c_blunt.value;
        let cs = self.coefs.c_slender.value;
        let quad_lin = gscale * rho * speed * (a_proj * cb + cs * (self.a_max - a_proj));
        let mom_visc = [
            w[0] * self.mom_coef[0],
            w[1] * self.mom_coef[1],
            w[2] * self.mom_coef[2],
        ];
        let quad_ang = gscale * rho * norm3(mom_visc);
        let drag_quadratic = SpatialWrench6 {
            torque: scale3(w, -quad_ang),
            force: scale3(v, -quad_lin),
        };
        let drag_total = drag_viscous.add(drag_quadratic);

        let total = drag_total
            .add(kutta_lift)
            .add(magnus_lift)
            .add(added_mass_gyro)
            .add(added_mass_accel);

        Ok(FluidWrenchBreakdown {
            drag_viscous,
            drag_quadratic,
            drag_total,
            kutta_lift,
            magnus_lift,
            added_mass_gyro,
            added_mass_accel,
            total,
        })
    }

    /// Exact analytical 6×6 velocity Jacobian `J = dF_drag / dv_rel_local`
    /// (matching MuJoCo `engine_derivative.c:4576-4703`).
    ///
    /// Notice: `J` is **negative** on dissipative axes and its linear 3×3 block
    /// is **non-symmetric** (and its symmetric part can be indefinite!) for
    /// slender ellipsoids at low angles of attack because `A_proj(v)` varies
    /// rapidly with velocity direction.
    pub fn raw_drag_jacobian_6x6(
        &self,
        fluid: &FluidCardSample,
        rel_vel: &SpatialTwist6,
    ) -> Result<Matrix6x6, EllipsoidFluidError> {
        fluid.validate()?;
        rel_vel.validate("rel_vel")?;
        let mut jac = [[0.0_f64; 6]; 6];
        let gscale = self.coefs.interaction_scale;
        if gscale == 0.0_f64 {
            return Ok(jac);
        }

        let j_ang = self.raw_angular_drag_jacobian_3x3(fluid, rel_vel.angular, gscale);
        let j_lin = self.raw_linear_drag_jacobian_3x3(fluid, rel_vel.linear, gscale);
        for i in 0..3 {
            for j in 0..3 {
                jac[i][j] = j_ang[i][j];
                jac[i + 3][j + 3] = j_lin[i][j];
            }
        }
        Ok(jac)
    }

    /// Raw symmetrized damping block `D_sym = -0.5 * (J + J^T)` (positive = damping).
    ///
    /// **WARNING:** Can possess strictly negative eigenvalues for slender
    /// ellipsoids at small angles of attack (MuJoCo 4.1.0 bug `82196b63e`). Do
    /// **not** feed directly into Cholesky; use [`Self::dissipative_metric_block_6x6`].
    pub fn raw_symmetrized_damping_6x6(
        &self,
        fluid: &FluidCardSample,
        rel_vel: &SpatialTwist6,
    ) -> Result<Matrix6x6, EllipsoidFluidError> {
        let j = self.raw_drag_jacobian_6x6(fluid, rel_vel)?;
        let mut d = [[0.0_f64; 6]; 6];
        for r in 0..6 {
            for c in 0..6 {
                d[r][c] = -0.5_f64 * (j[r][c] + j[c][r]);
            }
        }
        Ok(d)
    }

    /// Strictly symmetric positive-semidefinite (PSD) 6×6 dissipative drag
    /// damping block `D_psd` for implicit `DiscreteMetric` (`M + h D_psd + h^2 K`).
    ///
    /// Implements the MuJoCo 4.1.0 `82196b63e` fix:
    /// 1. Excludes Kutta lift, Magnus force, and Kirchhoff added-mass gyroscopic
    ///    derivatives (kept explicit).
    /// 2. Symmetrizes each 3×3 drag Jacobian block `D = -0.5 * (J + J^T)`.
    /// 3. Computes its cyclic-Jacobi eigendecomposition and clamps every negative
    ///    eigenvalue to `0.0` (`V * diag(max(0, lambda)) * V^T`), adding a
    ///    negligible `8 * f64::EPSILON * max_lambda * I` guard only when clamping
    ///    triggers so floating-point reconstruction noise cannot produce a tiny
    ///    negative eigenvalue or break Cholesky.
    pub fn dissipative_metric_block_6x6(
        &self,
        fluid: &FluidCardSample,
        rel_vel: &SpatialTwist6,
    ) -> Result<DissipativeMetricReceipt, EllipsoidFluidError> {
        fluid.validate()?;
        rel_vel.validate("rel_vel")?;
        let gscale = self.coefs.interaction_scale;
        if gscale == 0.0_f64 {
            return Ok(DissipativeMetricReceipt {
                block_6x6: [[0.0_f64; 6]; 6],
                raw_ang_eigenvalues: [0.0_f64; 3],
                raw_lin_eigenvalues: [0.0_f64; 3],
                clamped_ang_eigenvalues: [0.0_f64; 3],
                clamped_lin_eigenvalues: [0.0_f64; 3],
                was_indefinite: false,
            });
        }

        let j_ang = self.raw_angular_drag_jacobian_3x3(fluid, rel_vel.angular, gscale);
        let j_lin = self.raw_linear_drag_jacobian_3x3(fluid, rel_vel.linear, gscale);
        let d_ang_sym = neg_symmetrize_3x3(&j_ang);
        let d_lin_sym = neg_symmetrize_3x3(&j_lin);

        let (d_ang_psd, raw_ang, clamped_ang, indef_ang) = project_3x3_psd(&d_ang_sym)?;
        let (d_lin_psd, raw_lin, clamped_lin, indef_lin) = project_3x3_psd(&d_lin_sym)?;

        let mut block = [[0.0_f64; 6]; 6];
        for i in 0..3 {
            for j in 0..3 {
                block[i][j] = d_ang_psd[i][j];
                block[i + 3][j + 3] = d_lin_psd[i][j];
            }
        }
        Ok(DissipativeMetricReceipt {
            block_6x6: block,
            raw_ang_eigenvalues: raw_ang,
            raw_lin_eigenvalues: raw_lin,
            clamped_ang_eigenvalues: clamped_ang,
            clamped_lin_eigenvalues: clamped_lin,
            was_indefinite: indef_ang || indef_lin,
        })
    }

    /// Evaluate the wrench breakdown and instantaneous energy receipt for step `dt_s`.
    pub fn step_receipt(
        &self,
        fluid: &FluidCardSample,
        rel_vel: &SpatialTwist6,
        rel_accel: Option<&SpatialTwist6>,
        dt_s: f64,
    ) -> Result<(FluidWrenchBreakdown, FluidStepReceipt), EllipsoidFluidError> {
        let wrench = self.eval_local(fluid, rel_vel, rel_accel)?;
        let receipt = FluidStepReceipt::from_instantaneous(
            fluid,
            &wrench,
            rel_vel,
            self.lamb.m_v_vol_m3,
            self.lamb.i_v_vol_m5,
            dt_s,
        )?;
        Ok((wrench, receipt))
    }

    fn raw_angular_drag_jacobian_3x3(
        &self,
        fluid: &FluidCardSample,
        w: [f64; 3],
        gscale: f64,
    ) -> Matrix3x3 {
        let lin_coef = gscale * fluid.dynamic_viscosity_pa_s * self.ang_visc_geom;
        let mc = self.mom_coef;
        let mom_visc = [w[0] * mc[0], w[1] * mc[1], w[2] * mc[2]];
        let m_norm = norm3(mom_visc);
        let mut d = [
            [-lin_coef, 0.0_f64, 0.0_f64],
            [0.0_f64, -lin_coef, 0.0_f64],
            [0.0_f64, 0.0_f64, -lin_coef],
        ];
        if fluid.density_kg_m3 <= 0.0_f64 || m_norm <= MIN_VAL {
            return d;
        }
        let inv_n = (gscale * fluid.density_kg_m3) / m_norm;
        let mom_sq = [
            -inv_n * w[0] * (mc[0] * mc[0]),
            -inv_n * w[1] * (mc[1] * mc[1]),
            -inv_n * w[2] * (mc[2] * mc[2]),
        ];
        let diag_quad = (w[0] * mom_sq[0] + w[1] * mom_sq[1]) + w[2] * mom_sq[2];
        for i in 0..3 {
            d[i][i] += diag_quad;
            for j in 0..3 {
                d[i][j] += w[i] * mom_sq[j];
            }
        }
        d
    }

    fn raw_linear_drag_jacobian_3x3(
        &self,
        fluid: &FluidCardSample,
        v: [f64; 3],
        gscale: f64,
    ) -> Matrix3x3 {
        let lin_coef = gscale * fluid.dynamic_viscosity_pa_s * self.lin_visc_geom;
        let mut d = [
            [-lin_coef, 0.0_f64, 0.0_f64],
            [0.0_f64, -lin_coef, 0.0_f64],
            [0.0_f64, 0.0_f64, -lin_coef],
        ];
        let speed = norm3(v);
        if fluid.density_kg_m3 <= 0.0_f64 || speed <= MIN_VAL {
            return d;
        }

        let inv_speed = 1.0_f64 / speed;
        let x = v[0] * inv_speed;
        let y = v[1] * inv_speed;
        let z = v[2] * inv_speed;
        let xx = x * x;
        let yy = y * y;
        let zz = z * z;
        let xy = x * y;
        let yz = y * z;
        let xz = x * z;

        let s = self.norm_s;
        let a_raw = (s[1] * s[2]) * (s[1] * s[2]);
        let b_raw = (s[2] * s[0]) * (s[2] * s[0]);
        let c_raw = (s[0] * s[1]) * (s[0] * s[1]);
        let proj_num = (a_raw * xx + b_raw * yy) + c_raw * zz;
        let inv_pn = if proj_num > MIN_VAL {
            1.0_f64 / proj_num
        } else {
            0.0_f64
        };
        let a = a_raw * inv_pn;
        let b = b_raw * inv_pn;
        let c = c_raw * inv_pn;
        let proj_denom = (a * a * xx + b * b * yy) + c * c * zz;
        let sqrt_pn = det::sqrt(proj_num);
        let sqrt_pd = det::sqrt(proj_denom);
        let area_scale = (self.d_max * self.d_max) * sqrt_pn;
        let da_coef = if proj_denom > MIN_VAL {
            (PI * area_scale) / sqrt_pd
        } else {
            0.0_f64
        };
        let a_proj = PI * area_scale * sqrt_pd;

        let rho_s = gscale * fluid.density_kg_m3;
        let cb = self.coefs.c_blunt.value;
        let cs = self.coefs.c_slender.value;
        let quad_coef = rho_s * (a_proj * cb + cs * (self.a_max - a_proj));
        let aproj_coef = rho_s * speed * (cb - cs);

        let daproj_dv = [
            aproj_coef * da_coef * a * x * (b * yy * (a - b) + c * zz * (a - c)),
            aproj_coef * da_coef * b * y * (a * xx * (b - a) + c * zz * (b - c)),
            aproj_coef * da_coef * c * z * (a * xx * (c - a) + b * yy * (c - b)),
        ];

        let inner = (xx + yy) + zz;
        let qn = -quad_coef * speed;
        let vu = [x, y, z];
        let outer = [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]];
        for i in 0..3 {
            for j in 0..3 {
                let base = if i == j {
                    outer[i][j] + inner
                } else {
                    outer[i][j]
                };
                d[i][j] += qn * base - vu[i] * daproj_dv[j];
            }
        }
        d
    }
}

/// Congruence transform mapping a local 6×6 metric block into world orientation:
/// `D_world = diag(R, R) * D_local * diag(R^T, R^T)` (preserves symmetry and PSD).
pub fn rotate_metric_block_6x6(
    rot_local_to_world: &Matrix3x3,
    local_block: &Matrix6x6,
) -> Result<Matrix6x6, EllipsoidFluidError> {
    validate_so3(rot_local_to_world, "rot_local_to_world")?;
    let mut out = [[0.0_f64; 6]; 6];
    for bi in 0..2 {
        for bj in 0..2 {
            let r0 = bi * 3;
            let c0 = bj * 3;
            let mut tmp = [[0.0_f64; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    tmp[i][j] = (rot_local_to_world[i][0] * local_block[r0][c0 + j]
                        + rot_local_to_world[i][1] * local_block[r0 + 1][c0 + j])
                        + rot_local_to_world[i][2] * local_block[r0 + 2][c0 + j];
                }
            }
            for i in 0..3 {
                for j in 0..3 {
                    out[r0 + i][c0 + j] = (tmp[i][0] * rot_local_to_world[j][0]
                        + tmp[i][1] * rot_local_to_world[j][1])
                        + tmp[i][2] * rot_local_to_world[j][2];
                }
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Deterministic symmetric 3×3 cyclic Jacobi eigensolver & PSD projection
// ---------------------------------------------------------------------------

/// Compute sorted ascending eigenvalues `[lambda_0 <= lambda_1 <= lambda_2]` of
/// a symmetric 3×3 matrix using deterministic FMA-off cyclic Jacobi rotations.
pub fn symmetric_3x3_eigenvalues(m: &Matrix3x3) -> Result<[f64; 3], EllipsoidFluidError> {
    let (vals, _) = jacobi_eigen_3x3(m)?;
    Ok(vals)
}

/// Compute ascending eigenvalues and orthonormal eigenvector columns (`V[:, k]`)
/// of a symmetric 3×3 matrix (`m = V * diag(vals) * V^T`).
fn jacobi_eigen_3x3(m: &Matrix3x3) -> Result<([f64; 3], Matrix3x3), EllipsoidFluidError> {
    let mut a = *m;
    for i in 0..3 {
        for j in 0..3 {
            if !a[i][j].is_finite() {
                return Err(EllipsoidFluidError::EigenFailed(
                    "matrix contains non-finite entry",
                ));
            }
        }
    }
    // Symmetrize exactly before scaling.
    let s01 = 0.5_f64 * (a[0][1] + a[1][0]);
    let s02 = 0.5_f64 * (a[0][2] + a[2][0]);
    let s12 = 0.5_f64 * (a[1][2] + a[2][1]);
    a[0][1] = s01;
    a[1][0] = s01;
    a[0][2] = s02;
    a[2][0] = s02;
    a[1][2] = s12;
    a[2][1] = s12;

    let mut scale = 0.0_f64;
    for row in &a {
        for &v in row {
            let av = v.abs();
            if av > scale {
                scale = av;
            }
        }
    }
    let mut v = [
        [1.0_f64, 0.0_f64, 0.0_f64],
        [0.0_f64, 1.0_f64, 0.0_f64],
        [0.0_f64, 0.0_f64, 1.0_f64],
    ];
    if scale == 0.0_f64 {
        return Ok(([0.0_f64; 3], v));
    }
    let inv_scale = 1.0_f64 / scale;
    for row in &mut a {
        for entry in row {
            *entry *= inv_scale;
        }
    }

    for _ in 0..JACOBI_MAX_SWEEPS {
        let mut max_off = 0.0_f64;
        let mut p = 0usize;
        let mut q = 1usize;
        for &(i, j) in &[(0usize, 1usize), (0, 2), (1, 2)] {
            let off = a[i][j].abs();
            if off > max_off {
                max_off = off;
                p = i;
                q = j;
            }
        }
        if max_off <= 1.0e-15_f64 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0_f64 * apq);
        let root = det::sqrt(1.0_f64 + tau * tau);
        let t = if tau >= 0.0_f64 {
            1.0_f64 / (tau + root)
        } else {
            -1.0_f64 / (-tau + root)
        };
        let c = 1.0_f64 / det::sqrt(1.0_f64 + t * t);
        let s = t * c;

        let r = 3 - p - q;
        let arp = a[r][p];
        let arq = a[r][q];
        a[r][p] = c * arp - s * arq;
        a[p][r] = a[r][p];
        a[r][q] = s * arp + c * arq;
        a[q][r] = a[r][q];
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0_f64;
        a[q][p] = 0.0_f64;

        for row in &mut v {
            let vp = row[p];
            let vq = row[q];
            row[p] = c * vp - s * vq;
            row[q] = s * vp + c * vq;
        }
    }

    let mut vals = [a[0][0] * scale, a[1][1] * scale, a[2][2] * scale];
    // Sort ascending, permuting eigenvector columns identically.
    for i in 1..3 {
        let mut j = i;
        while j > 0 && vals[j] < vals[j - 1] {
            vals.swap(j, j - 1);
            for row in &mut v {
                row.swap(j, j - 1);
            }
            j -= 1;
        }
    }
    Ok((vals, v))
}

fn project_3x3_psd(
    d_sym: &Matrix3x3,
) -> Result<(Matrix3x3, [f64; 3], [f64; 3], bool), EllipsoidFluidError> {
    let (raw, vecs) = jacobi_eigen_3x3(d_sym)?;
    if raw[0] >= 0.0_f64 {
        return Ok((*d_sym, raw, raw, false));
    }
    let clamped = [
        raw[0].max(0.0_f64),
        raw[1].max(0.0_f64),
        raw[2].max(0.0_f64),
    ];
    let mut out = [[0.0_f64; 3]; 3];
    for e in 0..3 {
        let lam = clamped[e];
        if lam <= 0.0_f64 {
            continue;
        }
        for i in 0..3 {
            for j in 0..3 {
                out[i][j] += lam * vecs[i][e] * vecs[j][e];
            }
        }
    }
    // Enforce exact symmetry and prevent sub-ULP negative reconstruction drift.
    let s01 = 0.5_f64 * (out[0][1] + out[1][0]);
    let s02 = 0.5_f64 * (out[0][2] + out[2][0]);
    let s12 = 0.5_f64 * (out[1][2] + out[2][1]);
    out[0][1] = s01;
    out[1][0] = s01;
    out[0][2] = s02;
    out[2][0] = s02;
    out[1][2] = s12;
    out[2][1] = s12;
    let max_lam = clamped[2];
    if max_lam > 0.0_f64 {
        let eps_shift = 8.0_f64 * f64::EPSILON * max_lam;
        out[0][0] += eps_shift;
        out[1][1] += eps_shift;
        out[2][2] += eps_shift;
    }
    Ok((out, raw, clamped, true))
}

#[inline]
fn neg_symmetrize_3x3(j: &Matrix3x3) -> Matrix3x3 {
    let d01 = -0.5_f64 * (j[0][1] + j[1][0]);
    let d02 = -0.5_f64 * (j[0][2] + j[2][0]);
    let d12 = -0.5_f64 * (j[1][2] + j[2][1]);
    [
        [-j[0][0], d01, d02],
        [d01, -j[1][1], d12],
        [d02, d12, -j[2][2]],
    ]
}

// ---------------------------------------------------------------------------
// Internal FMA-off small-vector & validation helpers
// ---------------------------------------------------------------------------

#[inline]
fn pow4(x: f64) -> f64 {
    let x2 = x * x;
    x2 * x2
}

#[inline]
fn ellipsoid_max_moment(size: [f64; 3], dir: usize) -> f64 {
    let d0 = size[dir];
    let d1 = size[(dir + 1) % 3];
    let d2 = size[(dir + 2) % 3];
    (8.0_f64 / 15.0_f64) * PI * d0 * pow4(d1.max(d2))
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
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
fn norm3(v: [f64; 3]) -> f64 {
    let ax = v[0].abs();
    let ay = v[1].abs();
    let az = v[2].abs();
    let m = ax.max(ay).max(az);
    if m == 0.0_f64 {
        return 0.0_f64;
    }
    let sx = ax / m;
    let sy = ay / m;
    let sz = az / m;
    m * det::sqrt((sx * sx + sy * sy) + sz * sz)
}

#[inline]
fn mat3_mul_vec(r: &Matrix3x3, v: [f64; 3]) -> [f64; 3] {
    [
        (r[0][0] * v[0] + r[0][1] * v[1]) + r[0][2] * v[2],
        (r[1][0] * v[0] + r[1][1] * v[1]) + r[1][2] * v[2],
        (r[2][0] * v[0] + r[2][1] * v[1]) + r[2][2] * v[2],
    ]
}

#[inline]
fn mat3_t_mul_vec(r: &Matrix3x3, v: [f64; 3]) -> [f64; 3] {
    [
        (r[0][0] * v[0] + r[1][0] * v[1]) + r[2][0] * v[2],
        (r[0][1] * v[0] + r[1][1] * v[1]) + r[2][1] * v[2],
        (r[0][2] * v[0] + r[1][2] * v[1]) + r[2][2] * v[2],
    ]
}

#[inline]
fn check_vec3_finite(v: [f64; 3], field: &'static str) -> Result<(), EllipsoidFluidError> {
    if v[0].is_finite() && v[1].is_finite() && v[2].is_finite() {
        Ok(())
    } else {
        Err(EllipsoidFluidError::NonFinite { field })
    }
}

#[inline]
fn validate_semiaxes(s: [f64; 3]) -> Result<(), EllipsoidFluidError> {
    check_vec3_finite(s, "semiaxes_m")?;
    if s[0] <= 0.0_f64 || s[1] <= 0.0_f64 || s[2] <= 0.0_f64 {
        return Err(EllipsoidFluidError::InvalidParameter {
            what: "ellipsoid semiaxes_m must all be > 0",
        });
    }
    Ok(())
}

#[inline]
fn validate_dt(dt_s: f64) -> Result<(), EllipsoidFluidError> {
    if !dt_s.is_finite() {
        return Err(EllipsoidFluidError::NonFinite { field: "dt_s" });
    }
    if dt_s < 0.0_f64 {
        return Err(EllipsoidFluidError::InvalidParameter {
            what: "dt_s must be >= 0",
        });
    }
    Ok(())
}

fn validate_so3(r: &Matrix3x3, field: &'static str) -> Result<(), EllipsoidFluidError> {
    for row in r {
        check_vec3_finite(*row, field)?;
    }
    let mut max_err = 0.0_f64;
    for i in 0..3 {
        for j in 0..3 {
            let d = (r[0][i] * r[0][j] + r[1][i] * r[1][j]) + r[2][i] * r[2][j];
            let target = if i == j { 1.0_f64 } else { 0.0_f64 };
            let err = (d - target).abs();
            if err > max_err {
                max_err = err;
            }
        }
    }
    let det_r = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
    max_err = max_err.max((det_r - 1.0_f64).abs());
    if max_err > ORTHONORMAL_TOL {
        return Err(EllipsoidFluidError::NotOrthonormal {
            field,
            max_error: max_err,
        });
    }
    Ok(())
}
