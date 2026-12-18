//! Executable [`fs_ports::Component`] adapter for commercial induction heating
//! coils (`KM3.1`).
//!
//! # Physics & Scope Boundary (`[S]` Planar Cartesian Cross-Section)
//! This component wraps [`crate::planar::PlanarMagnetostatics`] and
//! [`crate::planar::eddy::PlanarEddy`] on a 2D planar Cartesian `(r, z)`
//! cross-section of the coil, ceramic air gap, and conducting cookware base
//! (extruded by the effective coil circumference). Note that
//! [`crate::planar::axisymmetric`] is currently magnetostatic-only; this `[S]`
//! adapter therefore uses the 2D planar Cartesian eddy-current solver for
//! spatial radial-ring power distribution and flux coupling, combined with the
//! exact complex multilayer skin-depth surface impedance for sub-millimetre
//! ferromagnetic skin layers. Full 3D time-harmonic induction via
//! `spatial::vector_potential::induction::harmonic` is a declared `[F]`
//! upgrade.
//!
//! # Emergent Behaviour (Computed, Never Put In)
//! - Skin depth `delta = sqrt(2 / (omega * mu(H, T) * sigma(T)))` and finite /
//!   multilayer complex surface impedance `Z_s(omega, mu, sigma, t)`.
//! - Ferromagnetic Curie-point permeability collapse as `T_pan -> T_C`.
//! - Coil-to-pan diameter coupling (`D_pan / D_coil`) and air-gap magnetic
//!   coupling derived from the 2D planar field solve.
//! - Deterministic safety cutouts (`gap > max_pan_gap_m`, non-magnetic low
//!   reflected impedance such as pure Al/Cu, undersized pan `D_pan < D_min`,
//!   or Curie-loss impedance drop) cutting power to `0 W` within `< 0.2 s`
//!   with explicit [`InductionDiagnosticStatus`].
//! - Coil over-temperature linear power derating driven by the coil's own
//!   thermal state (`C_coil * T_coil`).
//! - Pure content-hash memoization cache of normalized radial power-density
//!   maps `Q(r; f, T_pan, gap)` recomputed only when `||Delta(sigma, mu)|| >
//!   delta_tol` (quantized log-buckets ensure strict `Component::propose`
//!   purity and history independence).

#![deny(unsafe_code)]

use core::f64::consts::PI;
use core::fmt;
use core::num::NonZeroUsize;
use std::sync::{Mutex, PoisonError};

use fs_evidence::ValidityDomain;
use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_feec::weighted::WeightedAssemblyLimits;
use fs_matdb::{
    ClaimSet, InterpolationPolicy, MaterialCard, MaterialStateId, PropertyClaim, PropertyKey,
    PropertyValue, Provenance, QueryPoint, UncertaintyModel,
};
use fs_material::{
    conductor::{ElectricalPropertyBasis, ResolvedConductorState},
    field_storage::{MAGNETIC_PERMEABILITY_DIMS, MAGNETIC_PERMEABILITY_PROPERTY},
    state_point::{
        MaterialPropertySelection, ResolvedMaterialStatePoint, SPECIFIC_HEAT_CAPACITY_DIMS,
        ScalarAdmissibility, ScalarPropertyRequirement, resolve_material_state_point,
    },
};
use fs_math::{c64::C64, det};
use fs_ports::component::{
    Class, Component, EndOfStep, PortRole, PortSpec, PortTangent, Proposal, Receipt,
};
use fs_ports::{PortKind, StableId};
use fs_qty::{Density, QuantitySpec, Temperature};
use fs_rep_mesh::{Metric2, TriComplex2};
use fs_solver::CheckedCgConfig;

use crate::planar::{
    PlanarMagnetostatics,
    eddy::{EddyConductor, EddyControls, PlanarEddy},
};

/// Vacuum magnetic permeability `mu_0` [H/m].
pub const MU_0_H_PER_M: f64 = 4.0e-7 * PI;

/// Default minimum inverter drive frequency [Hz] (20 kHz).
pub const DEFAULT_MIN_FREQUENCY_HZ: f64 = 20_000.0;
/// Default maximum inverter drive frequency [Hz] (100 kHz).
pub const DEFAULT_MAX_FREQUENCY_HZ: f64 = 100_000.0;
/// Default pan-lift cutout air gap [m] (20 mm).
pub const DEFAULT_MAX_PAN_GAP_M: f64 = 0.020;
/// Maximum allowed safety cutout response time [s] (`< 0.2 s`).
pub const MAX_CUTOUT_RESPONSE_S: f64 = 0.2;

/// Structured refusal for [`InductionCoilComponent`].
#[derive(Debug, Clone, PartialEq)]
pub enum InductionCoilError {
    /// Invalid immutable geometry, material, or control configuration.
    InvalidConfig(&'static str),
    /// Non-finite or out-of-domain port input or timestep.
    InvalidInput {
        /// Name of the rejected quantity.
        quantity: &'static str,
        /// Rejected scalar value (or NaN if shape mismatch).
        value: f64,
    },
    /// Underlying `fs_em::planar::eddy` field solver or material card error.
    FieldSolver(String),
    /// Cooperative cancellation observed via `Cx::checkpoint`.
    Cancelled,
}

impl fmt::Display for InductionCoilError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "induction coil component refusal: {self:?}")
    }
}

impl std::error::Error for InductionCoilError {}

/// Explicit operating / safety cutout diagnostic status emitted by
/// [`InductionCoilComponent`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u64)]
pub enum InductionDiagnosticStatus {
    /// Normal coupled power delivery.
    Nominal = 0,
    /// Power linearly derated due to elevated coil winding temperature.
    DeratedOverTemp = 1,
    /// Safety cutout tripped because air gap exceeded `max_pan_gap_m` (20 mm).
    CutoutPanLift = 2,
    /// Safety cutout tripped because reflected pan impedance fell below minimum
    /// resonant-tank load (e.g. non-magnetic pure Al or Cu cookware).
    CutoutLowImpedance = 3,
    /// Safety cutout tripped because cookware diameter is below `min_pan_diameter_m`.
    CutoutUndersizedPan = 4,
    /// Safety cutout tripped after ferromagnetic Curie-point permeability collapse.
    CutoutCurieLoss = 5,
}

impl InductionDiagnosticStatus {
    /// Decode status from its canonical `u64` wire/snapshot code.
    #[must_use]
    pub const fn from_code(code: u64) -> Option<Self> {
        match code {
            0 => Some(Self::Nominal),
            1 => Some(Self::DeratedOverTemp),
            2 => Some(Self::CutoutPanLift),
            3 => Some(Self::CutoutLowImpedance),
            4 => Some(Self::CutoutUndersizedPan),
            5 => Some(Self::CutoutCurieLoss),
            _ => None,
        }
    }

    /// Numeric code exported on the `status` signal port.
    #[must_use]
    pub const fn as_f64(self) -> f64 {
        (self as u64) as f64
    }

    /// Returns `true` for any safety cutout state (`0 W` output).
    #[must_use]
    pub const fn is_cutout(self) -> bool {
        matches!(
            self,
            Self::CutoutPanLift
                | Self::CutoutLowImpedance
                | Self::CutoutUndersizedPan
                | Self::CutoutCurieLoss
        )
    }
}

/// One homogeneous horizontal conducting/ferromagnetic layer in a cookware base
/// (ordered from the bottom face closest to the coil upward toward the food).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CookwareLayerSpec {
    /// Layer thickness [m] (`> 0`).
    pub thickness_m: f64,
    /// Electrical conductivity at `t_ref_k` [S/m] (`> 0`).
    pub sigma_ref_s_m: f64,
    /// Linear temperature coefficient of resistivity `[1/K]` (`>= 0`).
    pub resistivity_temp_coeff_per_k: f64,
    /// Reference temperature `T_ref` [K] (`> 0`).
    pub t_ref_k: f64,
    /// Low-field, low-temperature relative permeability `mu_r(H=0, T<<T_C)` (`>= 1.0`).
    pub mu_r_zero_field: f64,
    /// Magnetic saturation characteristic field `H_sat` [A/m] (`> 0`).
    pub h_sat_a_m: f64,
    /// Ferromagnetic Curie temperature `T_C` [K] (`> 0`; ignored when `mu_r_zero_field == 1.0`).
    pub curie_temp_k: f64,
}

impl CookwareLayerSpec {
    /// Validate physical admissibility of one cookware layer.
    ///
    /// # Errors
    /// [`InductionCoilError::InvalidConfig`] on non-finite or non-physical values.
    pub fn validate(&self) -> Result<(), InductionCoilError> {
        if !(self.thickness_m.is_finite() && self.thickness_m > 0.0) {
            return Err(InductionCoilError::InvalidConfig(
                "cookware layer thickness must be finite and positive",
            ));
        }
        if !(self.sigma_ref_s_m.is_finite() && self.sigma_ref_s_m > 0.0) {
            return Err(InductionCoilError::InvalidConfig(
                "cookware layer conductivity must be finite and positive",
            ));
        }
        if !(self.resistivity_temp_coeff_per_k.is_finite()
            && self.resistivity_temp_coeff_per_k >= 0.0)
        {
            return Err(InductionCoilError::InvalidConfig(
                "cookware resistivity temperature coefficient must be finite and non-negative",
            ));
        }
        if !(self.t_ref_k.is_finite() && self.t_ref_k > 0.0) {
            return Err(InductionCoilError::InvalidConfig(
                "cookware reference temperature must be finite and positive",
            ));
        }
        if !(self.mu_r_zero_field.is_finite() && self.mu_r_zero_field >= 1.0) {
            return Err(InductionCoilError::InvalidConfig(
                "cookware relative permeability must be finite and >= 1.0",
            ));
        }
        if !(self.h_sat_a_m.is_finite() && self.h_sat_a_m > 0.0) {
            return Err(InductionCoilError::InvalidConfig(
                "cookware saturation field H_sat must be finite and positive",
            ));
        }
        if !(self.curie_temp_k.is_finite() && self.curie_temp_k > 0.0) {
            return Err(InductionCoilError::InvalidConfig(
                "cookware Curie temperature must be finite and positive",
            ));
        }
        Ok(())
    }

    /// Evaluate temperature-dependent electrical conductivity `sigma(T)` [S/m].
    ///
    /// # Errors
    /// [`InductionCoilError::InvalidInput`] if `temp_k` is non-positive or drives
    /// the resistivity denominator non-positive.
    pub fn conductivity_s_m(&self, temp_k: f64) -> Result<f64, InductionCoilError> {
        if !(temp_k.is_finite() && temp_k > 0.0) {
            return Err(InductionCoilError::InvalidInput {
                quantity: "pan temperature [K]",
                value: temp_k,
            });
        }
        let factor = 1.0 + self.resistivity_temp_coeff_per_k * (temp_k - self.t_ref_k);
        if !(factor.is_finite() && factor > 0.0) {
            return Err(InductionCoilError::InvalidInput {
                quantity: "pan conductivity temperature factor",
                value: factor,
            });
        }
        let sigma = self.sigma_ref_s_m / factor;
        if !(sigma.is_finite() && sigma > 0.0) {
            return Err(InductionCoilError::InvalidInput {
                quantity: "pan conductivity [S/m]",
                value: sigma,
            });
        }
        Ok(sigma)
    }

    /// Evaluate field- and temperature-dependent relative permeability
    /// `mu_r(H, T)` with smooth Weiss/Curie-point collapse to `1.0` at `T >= T_C`.
    ///
    /// # Errors
    /// [`InductionCoilError::InvalidInput`] if `h_rms_a_m < 0` or `temp_k <= 0`.
    pub fn relative_permeability(
        &self,
        h_rms_a_m: f64,
        temp_k: f64,
    ) -> Result<f64, InductionCoilError> {
        if !(h_rms_a_m.is_finite() && h_rms_a_m >= 0.0) {
            return Err(InductionCoilError::InvalidInput {
                quantity: "magnetic field H [A/m]",
                value: h_rms_a_m,
            });
        }
        if !(temp_k.is_finite() && temp_k > 0.0) {
            return Err(InductionCoilError::InvalidInput {
                quantity: "pan temperature [K]",
                value: temp_k,
            });
        }
        let excess = self.mu_r_zero_field - 1.0;
        if excess == 0.0 || temp_k >= self.curie_temp_k {
            return Ok(1.0);
        }
        let t_ratio = temp_k / self.curie_temp_k;
        let t_ratio2 = t_ratio * t_ratio;
        let curie_factor = (1.0 - t_ratio2 * t_ratio2).max(0.0);
        let h_ratio = h_rms_a_m / self.h_sat_a_m;
        let sat_factor = 1.0 / (1.0 + h_ratio * h_ratio);
        Ok(1.0 + excess * curie_factor * sat_factor)
    }
}

/// Cookware base construction placed over the induction coil.
#[derive(Debug, Clone, PartialEq)]
pub struct CookwareBaseSpec {
    /// Outer conducting base diameter `D_pan` [m] (`> 0`).
    pub diameter_m: f64,
    /// Horizontal conducting/ferromagnetic layers ordered from coil-facing
    /// bottom upward toward the food (`>= 1` layer).
    pub layers: Vec<CookwareLayerSpec>,
}

impl CookwareBaseSpec {
    /// Typical commercial seasoned cast-iron skillet base (4 mm gray iron,
    /// `sigma = 1.0e6 S/m`, `mu_r0 = 110`, `H_sat = 18 kA/m`, `T_C = 1043 K`).
    #[must_use]
    pub fn cast_iron(diameter_m: f64) -> Self {
        Self {
            diameter_m,
            layers: vec![CookwareLayerSpec {
                thickness_m: 0.004,
                sigma_ref_s_m: 1.0e6,
                resistivity_temp_coeff_per_k: 0.0018,
                t_ref_k: 293.15,
                mu_r_zero_field: 110.0,
                h_sat_a_m: 18_000.0,
                curie_temp_k: 1_043.0,
            }],
        }
    }

    /// Commercial tri-ply induction-ready stainless cookware base:
    /// 0.6 mm ferritic 430 SS bottom (`H_sat = 15 kA/m`) + 1.8 mm 3004 aluminum
    /// thermal core + 0.5 mm austenitic 304 SS food-contact inner wall.
    #[must_use]
    pub fn tri_ply_stainless(diameter_m: f64) -> Self {
        Self {
            diameter_m,
            layers: vec![
                CookwareLayerSpec {
                    thickness_m: 0.0006,
                    sigma_ref_s_m: 1.67e6,
                    resistivity_temp_coeff_per_k: 0.0012,
                    t_ref_k: 293.15,
                    mu_r_zero_field: 95.0,
                    h_sat_a_m: 15_000.0,
                    curie_temp_k: 950.0,
                },
                CookwareLayerSpec {
                    thickness_m: 0.0018,
                    sigma_ref_s_m: 2.5e7,
                    resistivity_temp_coeff_per_k: 0.0038,
                    t_ref_k: 293.15,
                    mu_r_zero_field: 1.0,
                    h_sat_a_m: 1.0e6,
                    curie_temp_k: 1_000.0,
                },
                CookwareLayerSpec {
                    thickness_m: 0.0005,
                    sigma_ref_s_m: 1.39e6,
                    resistivity_temp_coeff_per_k: 0.0009,
                    t_ref_k: 293.15,
                    mu_r_zero_field: 1.0,
                    h_sat_a_m: 1.0e6,
                    curie_temp_k: 1_000.0,
                },
            ],
        }
    }

    /// Non-magnetic pure aluminum skillet base (3 mm AA1100, `sigma = 3.5e7 S/m`,
    /// `mu_r = 1.0`): too low surface resistance for standard 20–100 kHz
    /// resonant induction inverters, deterministically tripping impedance cutout.
    #[must_use]
    pub fn pure_aluminum(diameter_m: f64) -> Self {
        Self {
            diameter_m,
            layers: vec![CookwareLayerSpec {
                thickness_m: 0.003,
                sigma_ref_s_m: 3.5e7,
                resistivity_temp_coeff_per_k: 0.0040,
                t_ref_k: 293.15,
                mu_r_zero_field: 1.0,
                h_sat_a_m: 1.0e6,
                curie_temp_k: 1_000.0,
            }],
        }
    }

    /// Total base thickness across all layers [m].
    #[must_use]
    pub fn total_thickness_m(&self) -> f64 {
        self.layers.iter().map(|l| l.thickness_m).sum()
    }

    /// Validate cookware geometry and every layer.
    ///
    /// # Errors
    /// [`InductionCoilError::InvalidConfig`] on invalid geometry or layers.
    pub fn validate(&self) -> Result<(), InductionCoilError> {
        if !(self.diameter_m.is_finite() && self.diameter_m > 0.0) {
            return Err(InductionCoilError::InvalidConfig(
                "cookware diameter must be finite and positive",
            ));
        }
        if self.layers.is_empty() {
            return Err(InductionCoilError::InvalidConfig(
                "cookware must declare at least one conducting layer",
            ));
        }
        for layer in &self.layers {
            layer.validate()?;
        }
        Ok(())
    }
}

/// Immutable hardware and safety configuration of [`InductionCoilComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct InductionCoilConfig {
    /// Rated maximum electrical input power [W] (e.g. 3500–5000 W).
    pub rated_power_w: f64,
    /// Coil outer winding diameter `D_coil` [m].
    pub coil_outer_diameter_m: f64,
    /// Coil inner aperture diameter [m] (`0 < inner < outer`).
    pub coil_inner_diameter_m: f64,
    /// Number of Litz wire turns `N_turns` (`>= 1`).
    pub coil_turns: u32,
    /// Coil AC resistance at 293.15 K (Litz Cu + resonant tank ESR) [ohm] (`> 0`).
    pub coil_ac_resistance_ref_ohm: f64,
    /// Copper temperature coefficient of coil resistance `[1/K]` (`>= 0`, Cu ~0.00393).
    pub coil_resistance_temp_coeff_per_k: f64,
    /// Inverter power-stage conversion efficiency (`0 < eta <= 1`, typical 0.955).
    pub inverter_efficiency: f64,
    /// Allowed inverter frequency band `(f_min_hz, f_max_hz)` [Hz].
    pub frequency_band_hz: (f64, f64),
    /// Maximum allowed pan air gap before pan-lift cutout trips [m] (default 0.020 m).
    pub max_pan_gap_m: f64,
    /// Minimum cookware base diameter `D_min` before small-object cutout trips [m].
    pub min_pan_diameter_m: f64,
    /// Minimum reflected pan resistance at coil terminals [ohm] to maintain
    /// resonant tank lock without over-current cutout.
    pub min_reflected_resistance_ohm: f64,
    /// Safety cutout response time [s] (`0 < t <= 0.2 s`).
    pub cutout_response_s: f64,
    /// Coil winding lumped thermal capacity `C_coil` [J/K] (`> 0`).
    pub coil_heat_capacity_j_per_k: f64,
    /// Coil-to-kitchen-air forced-cooling conductance `G_amb` [W/K] (`> 0`).
    pub coil_ambient_conductance_w_per_k: f64,
    /// Coil temperature at which linear over-temperature derating starts [K].
    pub coil_derate_start_k: f64,
    /// Coil temperature at which power is derated to 0 W [K] (`> derate_start`).
    pub coil_derate_cutoff_k: f64,
    /// Number of radial rings on the `pan_heat` field port (`>= 1`).
    pub radial_rings: usize,
    /// Relative `(sigma, mu)` change tolerance triggering cached 2D planar eddy
    /// map recomputation (`> 0`, e.g. 0.05 = 5%).
    pub map_cache_delta_tol: f64,
    /// Cookware base geometry and electromagnetic layers.
    pub cookware: CookwareBaseSpec,
}

impl InductionCoilConfig {
    /// Representative 3.5 kW commercial induction cooktop (220 mm coil, 24 Litz
    /// turns, 20–100 kHz inverter, 20 mm pan-lift cutout, 4 radial heat rings).
    #[must_use]
    pub fn commercial_3500w(cookware: CookwareBaseSpec, radial_rings: usize) -> Self {
        Self {
            rated_power_w: 3_500.0,
            coil_outer_diameter_m: 0.22,
            coil_inner_diameter_m: 0.06,
            coil_turns: 24,
            coil_ac_resistance_ref_ohm: 0.125,
            coil_resistance_temp_coeff_per_k: 0.003_93,
            inverter_efficiency: 0.955,
            frequency_band_hz: (DEFAULT_MIN_FREQUENCY_HZ, DEFAULT_MAX_FREQUENCY_HZ),
            max_pan_gap_m: DEFAULT_MAX_PAN_GAP_M,
            min_pan_diameter_m: 0.10,
            min_reflected_resistance_ohm: 0.42,
            cutout_response_s: 0.05,
            coil_heat_capacity_j_per_k: 220.0,
            coil_ambient_conductance_w_per_k: 12.0,
            coil_derate_start_k: 393.15,
            coil_derate_cutoff_k: 433.15,
            radial_rings,
            map_cache_delta_tol: 0.05,
            cookware,
        }
    }

    /// Validate every immutable configuration parameter.
    ///
    /// # Errors
    /// [`InductionCoilError::InvalidConfig`] on any non-physical setting.
    #[allow(clippy::too_many_lines)]
    pub fn validate(&self) -> Result<(), InductionCoilError> {
        if !(self.rated_power_w.is_finite() && self.rated_power_w > 0.0) {
            return Err(InductionCoilError::InvalidConfig(
                "rated_power_w must be finite and positive",
            ));
        }
        if !(self.coil_outer_diameter_m.is_finite()
            && self.coil_inner_diameter_m.is_finite()
            && self.coil_inner_diameter_m > 0.0
            && self.coil_outer_diameter_m > self.coil_inner_diameter_m)
        {
            return Err(InductionCoilError::InvalidConfig(
                "coil diameters must satisfy 0 < inner < outer",
            ));
        }
        if self.coil_turns == 0 {
            return Err(InductionCoilError::InvalidConfig(
                "coil_turns must be at least 1",
            ));
        }
        if !(self.coil_ac_resistance_ref_ohm.is_finite() && self.coil_ac_resistance_ref_ohm > 0.0) {
            return Err(InductionCoilError::InvalidConfig(
                "coil_ac_resistance_ref_ohm must be finite and positive",
            ));
        }
        if !(self.coil_resistance_temp_coeff_per_k.is_finite()
            && self.coil_resistance_temp_coeff_per_k >= 0.0)
        {
            return Err(InductionCoilError::InvalidConfig(
                "coil_resistance_temp_coeff_per_k must be finite and non-negative",
            ));
        }
        if !(self.inverter_efficiency.is_finite()
            && self.inverter_efficiency > 0.0
            && self.inverter_efficiency <= 1.0)
        {
            return Err(InductionCoilError::InvalidConfig(
                "inverter_efficiency must be in (0, 1]",
            ));
        }
        let (f_min, f_max) = self.frequency_band_hz;
        if !(f_min.is_finite() && f_max.is_finite() && f_min > 0.0 && f_max >= f_min) {
            return Err(InductionCoilError::InvalidConfig(
                "frequency_band_hz must satisfy 0 < f_min <= f_max",
            ));
        }
        if !(self.max_pan_gap_m.is_finite() && self.max_pan_gap_m > 0.0) {
            return Err(InductionCoilError::InvalidConfig(
                "max_pan_gap_m must be finite and positive",
            ));
        }
        if !(self.min_pan_diameter_m.is_finite() && self.min_pan_diameter_m > 0.0) {
            return Err(InductionCoilError::InvalidConfig(
                "min_pan_diameter_m must be finite and positive",
            ));
        }
        if !(self.min_reflected_resistance_ohm.is_finite()
            && self.min_reflected_resistance_ohm > 0.0)
        {
            return Err(InductionCoilError::InvalidConfig(
                "min_reflected_resistance_ohm must be finite and positive",
            ));
        }
        if !(self.cutout_response_s.is_finite()
            && self.cutout_response_s > 0.0
            && self.cutout_response_s <= MAX_CUTOUT_RESPONSE_S)
        {
            return Err(InductionCoilError::InvalidConfig(
                "cutout_response_s must be in (0, 0.2] s",
            ));
        }
        if !(self.coil_heat_capacity_j_per_k.is_finite() && self.coil_heat_capacity_j_per_k > 0.0) {
            return Err(InductionCoilError::InvalidConfig(
                "coil_heat_capacity_j_per_k must be finite and positive",
            ));
        }
        if !(self.coil_ambient_conductance_w_per_k.is_finite()
            && self.coil_ambient_conductance_w_per_k > 0.0)
        {
            return Err(InductionCoilError::InvalidConfig(
                "coil_ambient_conductance_w_per_k must be finite and positive",
            ));
        }
        if !(self.coil_derate_start_k.is_finite()
            && self.coil_derate_cutoff_k.is_finite()
            && self.coil_derate_start_k > 0.0
            && self.coil_derate_cutoff_k > self.coil_derate_start_k)
        {
            return Err(InductionCoilError::InvalidConfig(
                "coil derate thresholds must satisfy 0 < start < cutoff",
            ));
        }
        if self.radial_rings == 0 || self.radial_rings > 32 {
            return Err(InductionCoilError::InvalidConfig(
                "radial_rings must be in 1..=32",
            ));
        }
        if !(self.map_cache_delta_tol.is_finite() && self.map_cache_delta_tol > 0.0) {
            return Err(InductionCoilError::InvalidConfig(
                "map_cache_delta_tol must be finite and positive",
            ));
        }
        self.cookware.validate()?;
        Ok(())
    }
}

/// Accepted state of [`InductionCoilComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct InductionCoilState {
    /// Accepted coil winding temperature [K] (`> 0`).
    pub coil_temp_k: f64,
    /// Continuous elapsed time spent in a fault condition [s] (`>= 0`).
    pub fault_elapsed_s: f64,
    /// Diagnostic operating / safety cutout status at the end of the last step.
    pub status: InductionDiagnosticStatus,
    /// Last step's total pan-absorbed power [W].
    pub last_pan_power_w: f64,
    /// Last step's ambient heat rejection [W].
    pub last_ambient_loss_w: f64,
    /// Last step's bottom-layer electromagnetic skin depth [m].
    pub last_skin_depth_m: f64,
    /// Last step's reflected pan resistance at coil terminals [ohm].
    pub last_reflected_resistance_ohm: f64,
    /// Last step's net electrical-to-pan coupling efficiency (`in [0, 1]`).
    pub last_coupling_efficiency: f64,
}

impl InductionCoilState {
    /// Initial thermal equilibrium state at `ambient_temp_k` [K].
    #[must_use]
    pub const fn new(ambient_temp_k: f64) -> Self {
        Self {
            coil_temp_k: ambient_temp_k,
            fault_elapsed_s: 0.0,
            status: InductionDiagnosticStatus::Nominal,
            last_pan_power_w: 0.0,
            last_ambient_loss_w: 0.0,
            last_skin_depth_m: 0.0,
            last_reflected_resistance_ohm: 0.0,
            last_coupling_efficiency: 0.0,
        }
    }
}

/// Analytical electromagnetic skin depth `delta = sqrt(2 / (omega * mu * sigma))` [m].
///
/// # Errors
/// [`InductionCoilError::InvalidInput`] if any argument is non-finite or non-positive.
pub fn skin_depth_m(
    frequency_hz: f64,
    mu_r: f64,
    sigma_s_m: f64,
) -> Result<f64, InductionCoilError> {
    if !(frequency_hz.is_finite() && frequency_hz > 0.0) {
        return Err(InductionCoilError::InvalidInput {
            quantity: "frequency [Hz]",
            value: frequency_hz,
        });
    }
    if !(mu_r.is_finite() && mu_r >= 1.0) {
        return Err(InductionCoilError::InvalidInput {
            quantity: "relative permeability",
            value: mu_r,
        });
    }
    if !(sigma_s_m.is_finite() && sigma_s_m > 0.0) {
        return Err(InductionCoilError::InvalidInput {
            quantity: "conductivity [S/m]",
            value: sigma_s_m,
        });
    }
    let omega = 2.0 * PI * frequency_hz;
    let mu = MU_0_H_PER_M * mu_r;
    let denom = omega * mu * sigma_s_m;
    let delta = det::sqrt(2.0 / denom);
    if !(delta.is_finite() && delta > 0.0) {
        return Err(InductionCoilError::InvalidInput {
            quantity: "skin depth [m]",
            value: delta,
        });
    }
    Ok(delta)
}

/// Exact analytical semi-infinite ferromagnetic/conducting slab cycle-averaged
/// Joule power density `P'' = 0.5 * R_s * |H_0|^2` [W/m²], where
/// `R_s = 1 / (sigma * delta) = sqrt(omega * mu / (2 * sigma))` and `h0_peak_a_m`
/// is the peak tangential surface magnetic field [A/m].
///
/// # Errors
/// [`InductionCoilError::InvalidInput`] on invalid frequency, permeability,
/// conductivity, or negative/non-finite field amplitude.
pub fn semi_infinite_slab_joule_power_w_m2(
    h0_peak_a_m: f64,
    frequency_hz: f64,
    mu_r: f64,
    sigma_s_m: f64,
) -> Result<f64, InductionCoilError> {
    if !(h0_peak_a_m.is_finite() && h0_peak_a_m >= 0.0) {
        return Err(InductionCoilError::InvalidInput {
            quantity: "peak surface H [A/m]",
            value: h0_peak_a_m,
        });
    }
    let delta = skin_depth_m(frequency_hz, mu_r, sigma_s_m)?;
    let r_s = 1.0 / (sigma_s_m * delta);
    let power = 0.5 * r_s * h0_peak_a_m * h0_peak_a_m;
    if !power.is_finite() {
        return Err(InductionCoilError::InvalidInput {
            quantity: "semi-infinite slab power density [W/m^2]",
            value: power,
        });
    }
    Ok(power)
}

/// Exact overflow-free complex hyperbolic tangent `tanh((1 + i) * xi)` for `xi >= 0`.
fn complex_tanh_one_plus_i(xi: f64) -> C64 {
    if xi == 0.0 {
        return C64::ZERO;
    }
    if xi > 40.0 {
        return C64::ONE;
    }
    // tanh((1+i) xi) = (1 - e^{-2xi} (cos 2xi - i sin 2xi)) / (1 + e^{-2xi} (cos 2xi - i sin 2xi))
    let u = 2.0 * xi;
    let e = det::exp(-u);
    let (s, c) = det::sin_cos(u);
    let z = C64::new(e * c, -e * s);
    (C64::ONE - z) / (C64::ONE + z)
}

/// Exact overflow-free complex surface impedance `Z_s` [ohm] of a single finite
/// conducting/ferromagnetic slab of thickness `thickness_m` backed by open air
/// (`H = 0` at back face): `Z_s = ((1 + i)/(sigma * delta)) * coth((1 + i) t / delta)`.
///
/// # Errors
/// [`InductionCoilError::InvalidInput`] on non-physical parameters.
pub fn finite_slab_surface_impedance_ohm(
    frequency_hz: f64,
    mu_r: f64,
    sigma_s_m: f64,
    thickness_m: f64,
) -> Result<C64, InductionCoilError> {
    if !(thickness_m.is_finite() && thickness_m > 0.0) {
        return Err(InductionCoilError::InvalidInput {
            quantity: "slab thickness [m]",
            value: thickness_m,
        });
    }
    let delta = skin_depth_m(frequency_hz, mu_r, sigma_s_m)?;
    let xi = thickness_m / delta;
    let r_inf = 1.0 / (sigma_s_m * delta);
    if xi < 1.0e-4 {
        // Thin-sheet asymptotic limit: Z_s = 1/(sigma * t) + i * (1/3) * omega * mu * t.
        let omega = 2.0 * PI * frequency_hz;
        let mu = MU_0_H_PER_M * mu_r;
        return Ok(C64::new(
            1.0 / (sigma_s_m * thickness_m),
            (omega * mu * thickness_m) / 3.0,
        ));
    }
    let eta = C64::new(r_inf, r_inf);
    let th = complex_tanh_one_plus_i(xi);
    Ok(eta / th)
}

/// Exact multilayer surface impedance cascade `Z_s` [ohm] of a stacked cookware
/// base (`layers[0]` = coil-facing bottom, `layers[last]` = food-facing top).
///
/// # Errors
/// [`InductionCoilError::InvalidInput`] on invalid layer state or non-finite impedance.
pub fn multilayer_surface_impedance_ohm(
    layers: &[CookwareLayerSpec],
    frequency_hz: f64,
    h_rms_a_m: f64,
    pan_temp_k: f64,
) -> Result<(C64, f64, f64, f64), InductionCoilError> {
    if layers.is_empty() {
        return Err(InductionCoilError::InvalidConfig(
            "multilayer surface impedance requires at least one layer",
        ));
    }
    // Start from the topmost layer backed by open air (infinite load impedance).
    let last_idx = layers.len() - 1;
    let mut z_load: Option<C64> = None;
    let mut bottom_delta = 0.0;
    let mut bottom_sigma = 0.0;
    let mut bottom_mu_r = 1.0;

    for idx in (0..=last_idx).rev() {
        let layer = &layers[idx];
        let sigma = layer.conductivity_s_m(pan_temp_k)?;
        let mu_r = layer.relative_permeability(h_rms_a_m, pan_temp_k)?;
        let delta = skin_depth_m(frequency_hz, mu_r, sigma)?;
        let xi = layer.thickness_m / delta;
        let r_inf = 1.0 / (sigma * delta);
        let eta = C64::new(r_inf, r_inf);
        let z_next = match z_load {
            None => {
                finite_slab_surface_impedance_ohm(frequency_hz, mu_r, sigma, layer.thickness_m)?
            }
            Some(zl) => {
                let th = complex_tanh_one_plus_i(xi);
                eta * ((zl + eta * th) / (eta + zl * th))
            }
        };
        if !z_next.re.is_finite() || !z_next.im.is_finite() || z_next.re <= 0.0 {
            return Err(InductionCoilError::InvalidInput {
                quantity: "multilayer surface impedance",
                value: z_next.re,
            });
        }
        z_load = Some(z_next);
        if idx == 0 {
            bottom_delta = delta;
            bottom_sigma = sigma;
            bottom_mu_r = mu_r;
        }
    }

    let z_total = z_load.ok_or(InductionCoilError::InvalidConfig(
        "multilayer surface impedance failed to resolve",
    ))?;
    Ok((z_total, bottom_delta, bottom_sigma, bottom_mu_r))
}

/// Canonical IEEE-754 bit pattern mapping `-0.0` to `+0.0`.
#[inline]
fn canonical_f64_bits(value: f64) -> u64 {
    if value == 0.0 {
        0.0_f64.to_bits()
    } else {
        value.to_bits()
    }
}

/// Deterministic 256-bit content hash (SplitMix64 sponge over canonical little-endian
/// `u64` words; zero external crate dependencies).
fn content_hash_u64(words: &[u64]) -> [u64; 4] {
    let mut state = [
        0x243F_6A88_85A3_08D3_u64,
        0x1319_8A2E_0370_7344_u64,
        0xA409_3822_299F_31D0_u64,
        0x082E_FA98_EC4E_6C89_u64,
    ];
    for (idx, &word) in words.iter().enumerate() {
        let lane = idx & 3;
        let mut x = state[lane] ^ word.wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        state[lane] = x ^ (x >> 31);
        let next = (lane + 1) & 3;
        state[next] = state[next].rotate_left(17) ^ state[lane];
    }
    state
}

#[derive(Debug, Clone, PartialEq)]
struct CachedEddyMap {
    content_hash: [u64; 4],
    sigma_bucket: i64,
    mu_bucket: i64,
    freq_bits: u64,
    gap_bits: u64,
    /// Normalized radial ring Joule power weights (`sum == 1.0`).
    ring_weights: Vec<f64>,
    /// Dimensionless planar magnetic flux coupling factor from the `PlanarEddy`
    /// field solve (accounts for coil-to-pan gap and diameter coverage).
    fem_flux_coupling: f64,
}

#[derive(Debug, Default)]
struct EddyMapCache {
    entry: Option<CachedEddyMap>,
    hits: u64,
    misses: u64,
}

#[allow(clippy::too_many_lines)]
fn build_resolved_material(
    sigma_s_m: f64,
    mu_h_m: f64,
) -> Result<ResolvedMaterialStatePoint, InductionCoilError> {
    let validity = ValidityDomain::unconstrained().with_quantity(
        "T",
        QuantitySpec::dimensional(Temperature::DIMS),
        200.0,
        2_000.0,
    );
    let basis = ElectricalPropertyBasis::Conductivity;
    let mut claims = ClaimSet::new();
    for (key, value) in [
        (
            PropertyKey::new(basis.property_name(), basis.dimensions()),
            PropertyValue::Scalar {
                value: sigma_s_m,
                dims: basis.dimensions(),
            },
        ),
        (
            PropertyKey::new(MAGNETIC_PERMEABILITY_PROPERTY, MAGNETIC_PERMEABILITY_DIMS),
            PropertyValue::Scalar {
                value: mu_h_m,
                dims: MAGNETIC_PERMEABILITY_DIMS,
            },
        ),
        (
            PropertyKey::new("density", Density::DIMS),
            PropertyValue::Scalar {
                value: 7_200.0,
                dims: Density::DIMS,
            },
        ),
        (
            PropertyKey::new("specific_heat_capacity", SPECIFIC_HEAT_CAPACITY_DIMS),
            PropertyValue::Scalar {
                value: 460.0,
                dims: SPECIFIC_HEAT_CAPACITY_DIMS,
            },
        ),
    ] {
        claims
            .insert_claim(PropertyClaim {
                key,
                value,
                validity: validity.clone(),
                interpolation: InterpolationPolicy::ConstantWithinValidity,
                uncertainty: UncertaintyModel::Unstated,
                observations: vec![],
                provenance: Provenance {
                    source: "fs-em::induction_component resolved constitutive snapshot".into(),
                    license: "internal".into(),
                    artifact: None,
                },
            })
            .map_err(|e| InductionCoilError::FieldSolver(format!("claim insert: {e:?}")))?;
    }
    let card = MaterialCard::assemble(
        MaterialStateId {
            chemistry: "induction-cross-section".into(),
            phase: "solid".into(),
            process: "planar-eddy".into(),
            revision: 0,
        },
        claims,
        vec![],
    )
    .map_err(|e| InductionCoilError::FieldSolver(format!("card assemble: {e:?}")))?;

    let point = QueryPoint::new()
        .with_quantity("T", QuantitySpec::dimensional(Temperature::DIMS), 300.0)
        .map_err(|e| InductionCoilError::FieldSolver(format!("query point: {e:?}")))?;

    let reqs = [
        basis
            .requirement()
            .map_err(|e| InductionCoilError::FieldSolver(format!("basis req: {e:?}")))?,
        ScalarPropertyRequirement::try_new(
            MAGNETIC_PERMEABILITY_PROPERTY,
            MAGNETIC_PERMEABILITY_DIMS,
            ScalarAdmissibility::StrictlyPositive,
        )
        .map_err(|e| InductionCoilError::FieldSolver(format!("mu req: {e:?}")))?,
        ScalarPropertyRequirement::try_new(
            "density",
            Density::DIMS,
            ScalarAdmissibility::StrictlyPositive,
        )
        .map_err(|e| InductionCoilError::FieldSolver(format!("rho req: {e:?}")))?,
        ScalarPropertyRequirement::try_new(
            "specific_heat_capacity",
            SPECIFIC_HEAT_CAPACITY_DIMS,
            ScalarAdmissibility::StrictlyPositive,
        )
        .map_err(|e| InductionCoilError::FieldSolver(format!("cp req: {e:?}")))?,
    ];

    resolve_material_state_point(
        &card,
        &point,
        &reqs,
        MaterialPropertySelection::SingleClaimOnly,
    )
    .map_err(|e| InductionCoilError::FieldSolver(format!("resolve material: {e:?}")))
}

/// Solve the 2D planar Cartesian cross-section eddy-current problem via
/// [`PlanarMagnetostatics`] + [`PlanarEddy`] to extract the normalized radial
/// ring power-density distribution and magnetic gap coupling factor.
#[allow(clippy::too_many_lines)]
fn solve_planar_eddy_map(
    config: &InductionCoilConfig,
    mesh_rings: usize,
    frequency_hz: f64,
    gap_m: f64,
    pan_sigma_s_m: f64,
    pan_mu_r: f64,
    cx: &Cx<'_>,
) -> Result<(Vec<f64>, f64), InductionCoilError> {
    cx.checkpoint().map_err(|_| InductionCoilError::Cancelled)?;

    let r_pan = 0.5 * config.cookware.diameter_m;
    let r_coil_in = 0.5 * config.coil_inner_diameter_m;
    let r_coil_out = 0.5 * config.coil_outer_diameter_m;
    let r_max = r_pan.max(r_coil_out) * 1.45;
    let n_rings = mesh_rings;
    let out_rings = config.radial_rings;

    // Structured radial grid: n_rings equal bands across [0, r_pan], plus 2 outer air bands.
    let mut xs = Vec::with_capacity(n_rings + 3);
    for i in 0..=n_rings {
        xs.push(r_pan * (i as f64) / (n_rings as f64));
    }
    xs.push(r_pan + 0.45 * (r_max - r_pan));
    xs.push(r_max);

    // Structured vertical grid:
    //   y0 = -0.025 (bottom air)
    //   y1 = -0.006 (coil bottom)
    //   y2 =  0.000 (coil top / glass bottom)
    //   y3 =  gap_eff (pan bottom; clamped >= 0.5 mm for non-degenerate mesh cells)
    //   y4 =  gap_eff + t_skin_layer (graded bottom skin strip)
    //   y5 =  gap_eff + t_pan (pan top)
    //   y6 =  gap_eff + t_pan + 0.025 (top air)
    let gap_eff = gap_m.max(0.0005);
    let t_pan = config.cookware.total_thickness_m();
    let delta = skin_depth_m(frequency_hz, pan_mu_r, pan_sigma_s_m)?;
    let t_skin = (delta * 0.8).clamp(0.15 * t_pan, 0.5 * t_pan);
    let ys = [
        -0.025,
        -0.006,
        0.0,
        gap_eff,
        gap_eff + t_skin,
        gap_eff + t_pan,
        gap_eff + t_pan + 0.025,
    ];

    let nx = xs.len() - 1;
    let ny = ys.len() - 1;
    let stride = xs.len();
    let mut vertices = Vec::with_capacity(xs.len() * ys.len());
    let mut dirichlet = Vec::new();
    for (iy, &y) in ys.iter().enumerate() {
        for (ix, &x) in xs.iter().enumerate() {
            let vid = vertices.len();
            vertices.push([x, y]);
            // Anchor exterior box boundary (except symmetry axis ix == 0 where dA/dr = 0).
            if ix == nx || iy == 0 || iy == ny {
                dirichlet.push((vid, 0.0));
            }
        }
    }

    let air_mat = build_resolved_material(1.0e-6, MU_0_H_PER_M)?;
    let pan_mat = build_resolved_material(pan_sigma_s_m, MU_0_H_PER_M * pan_mu_r)?;
    let pan_conductor = ResolvedConductorState::try_from_material_with_basis(
        pan_mat.clone(),
        ElectricalPropertyBasis::Conductivity,
    )
    .map_err(|e| InductionCoilError::FieldSolver(format!("pan conductor: {e:?}")))?;

    let mut faces = Vec::with_capacity(2 * nx * ny);
    let mut materials = Vec::with_capacity(2 * nx * ny);
    let mut conductors = Vec::new();
    let mut insulators = Vec::new();
    let mut coil_profile = Vec::with_capacity(2 * nx * ny);
    let mut tri_ring: Vec<Option<usize>> = Vec::with_capacity(2 * nx * ny);
    let mut coil_tris = Vec::new();
    let mut pan_bottom_tris = Vec::new();

    // Balanced impressed coil current density across the coil annulus [r_coil_in, r_coil_out]:
    // split radially into positive inner half and negative outer return half so net planar
    // axial current closes cleanly inside the section (required by PlanarEddy balance).
    let r_coil_mid = 0.5 * (r_coil_in + r_coil_out);
    let mut pos_area = 0.0;
    let mut neg_area = 0.0;

    for iy in 0..ny {
        for ix in 0..nx {
            let v00 = (iy * stride + ix) as u32;
            let v10 = v00 + 1;
            let v01 = ((iy + 1) * stride + ix) as u32;
            let v11 = v01 + 1;
            let cell_tris = [[v00, v10, v11], [v00, v11, v01]];
            let x_mid = 0.5 * (xs[ix] + xs[ix + 1]);
            let cell_area = 0.5 * (xs[ix + 1] - xs[ix]) * (ys[iy + 1] - ys[iy]);
            let is_pan = (iy == 3 || iy == 4) && ix < n_rings;
            let is_coil = iy == 1 && x_mid >= r_coil_in && x_mid <= r_coil_out;

            for tri in cell_tris {
                let tri_idx = faces.len();
                faces.push(tri);
                if is_pan {
                    materials.push(pan_mat.clone());
                    conductors.push(EddyConductor {
                        triangle: tri_idx,
                        region: 1,
                        conductor: pan_conductor.clone(),
                    });
                    tri_ring.push(Some(ix));
                    if iy == 3 {
                        pan_bottom_tris.push((tri_idx, ix, cell_area));
                    }
                } else {
                    materials.push(air_mat.clone());
                    insulators.push(tri_idx);
                    tri_ring.push(None);
                }
                if is_coil {
                    if x_mid < r_coil_mid {
                        coil_profile.push(1.0);
                        pos_area += cell_area;
                    } else {
                        coil_profile.push(-1.0);
                        neg_area += cell_area;
                    }
                    coil_tris.push((tri_idx, cell_area));
                } else {
                    coil_profile.push(0.0);
                }
            }
        }
    }

    // Balance positive/negative coil J_z so total impressed axial current is zero,
    // or if all coil cells fell on one side of r_coil_mid, split alternating cells cleanly.
    if pos_area > 0.0 && neg_area > 0.0 {
        let j_scale = 1.0e5;
        let neg_scale = j_scale * (pos_area / neg_area);
        for j in &mut coil_profile {
            if *j > 0.0 {
                *j = j_scale;
            } else if *j < 0.0 {
                *j = -neg_scale;
            }
        }
    } else if coil_tris.len() >= 2 {
        let half = coil_tris.len() / 2;
        let mut pa = 0.0;
        let mut na = 0.0;
        for &(tid, a) in &coil_tris[..half] {
            pa += a;
            coil_profile[tid] = 1.0;
        }
        for &(tid, a) in &coil_tris[half..] {
            na += a;
            coil_profile[tid] = -1.0;
        }
        let j_scale = 1.0e5;
        let neg_scale = if na > 0.0 {
            j_scale * (pa / na)
        } else {
            j_scale
        };
        for j in &mut coil_profile {
            if *j > 0.0 {
                *j = j_scale;
            } else if *j < 0.0 {
                *j = -neg_scale;
            }
        }
    } else {
        // Coil narrower than radial cell: inject balanced dipole on the 2 nearest cells to r_coil_mid.
        let mut best_ix = 0usize;
        let mut best_dist = f64::INFINITY;
        for ix in 0..nx {
            let dist = (0.5 * (xs[ix] + xs[ix + 1]) - r_coil_mid).abs();
            if dist < best_dist {
                best_dist = dist;
                best_ix = ix;
            }
        }
        let base_tri = (nx + best_ix) * 2;
        if base_tri + 1 < coil_profile.len() {
            let tri_area = 0.5 * (xs[best_ix + 1] - xs[best_ix]) * (ys[2] - ys[1]);
            coil_profile[base_tri] = 1.0e5;
            coil_profile[base_tri + 1] = -1.0e5;
            coil_tris.push((base_tri, tri_area));
            coil_tris.push((base_tri + 1, tri_area));
        }
    }

    let mean_diameter = 0.5 * (config.coil_inner_diameter_m + config.coil_outer_diameter_m);
    let depth_m = PI * mean_diameter;
    let mesh = TriComplex2::from_indexed_triangles(
        "induction-planar-cross-section",
        vertices,
        faces,
        Metric2::planar(depth_m)
            .map_err(|e| InductionCoilError::FieldSolver(format!("planar metric: {e:?}")))?,
    )
    .map_err(|e| InductionCoilError::FieldSolver(format!("mesh build: {e:?}")))?;

    let limits = WeightedAssemblyLimits {
        max_cells: 4_096,
        max_dofs: 4_096,
        max_triplets: 65_536,
    };
    let linear = CheckedCgConfig {
        tolerance: 1.0e-9,
        max_iterations: 2_000,
        max_corrections: 2,
    };
    let mut cancel_flag = || cx.checkpoint().is_err();

    let problem = PlanarMagnetostatics::new(mesh, materials, limits, &mut cancel_flag)
        .map_err(|e| InductionCoilError::FieldSolver(format!("magnetostatics new: {e:?}")))?;

    let zero_jz = vec![0.0; coil_profile.len()];
    let initial = problem
        .solve(&zero_jz, &dirichlet, linear, &mut cancel_flag)
        .map_err(|e| InductionCoilError::FieldSolver(format!("initial solve: {e:?}")))?;

    let controls = EddyControls {
        linear,
        energy_tolerance_j: 1.0e-5,
        current_balance_tolerance_a: 1.0e-5,
    };
    let mut eddy = PlanarEddy::new(
        &initial,
        conductors,
        &insulators,
        &dirichlet,
        0.0,
        controls,
        &mut cancel_flag,
    )
    .map_err(|e| InductionCoilError::FieldSolver(format!("planar eddy new: {e:?}")))?;

    // Drive 4 midpoint steps across one quarter-cycle at omega = 2*pi*f.
    let omega = 2.0 * PI * frequency_hz;
    let dt_eddy = 0.25 / (4.0 * frequency_hz);
    let mut ring_heat = vec![0.0_f64; n_rings];
    let mut driven_jz = vec![0.0_f64; coil_profile.len()];

    for step_idx in 0..4 {
        cx.checkpoint().map_err(|_| InductionCoilError::Cancelled)?;
        let t_next = (step_idx + 1) as f64 * dt_eddy;
        let phase = det::sin(omega * t_next);
        for (dst, &base) in driven_jz.iter_mut().zip(&coil_profile) {
            *dst = base * phase;
        }
        let cand = eddy
            .step_to_candidate(
                t_next,
                eddy.conductors().to_vec(),
                &driven_jz,
                controls,
                &mut cancel_flag,
            )
            .map_err(|e| InductionCoilError::FieldSolver(format!("eddy step {step_idx}: {e:?}")))?;
        for cell in &cand.step().cells {
            if let Some(ring) = tri_ring[cell.source.triangle] {
                ring_heat[ring] += cell.heat_j.max(0.0);
            }
        }
        eddy = cand.into_parts().0;
    }

    // Weight each planar ring by its cylindrical annular circumference factor
    // (2 * pi * r_mid) so the normalized radial ring profile reflects actual
    // circular cooktop heating rings (zero at center, peak over coil annulus).
    let mut weighted_rings = vec![0.0_f64; n_rings];
    for (ring, &raw_heat) in ring_heat.iter().enumerate() {
        let r_mid = 0.5 * (xs[ring] + xs[ring + 1]);
        weighted_rings[ring] = raw_heat * r_mid;
    }
    let mut out_weighted = vec![0.0_f64; out_rings];
    for (ring, &w) in weighted_rings.iter().enumerate() {
        let bucket = (ring * out_rings) / n_rings;
        out_weighted[bucket] += w;
    }
    let total_weighted: f64 = out_weighted.iter().sum();
    let ring_weights = if total_weighted > 0.0 && total_weighted.is_finite() {
        out_weighted
            .into_iter()
            .map(|w| w / total_weighted)
            .collect()
    } else {
        // Uniform fallback only if numerically zero drive.
        vec![1.0 / (out_rings as f64); out_rings]
    };

    // Extract actual magnetic flux density at the pan bottom from the solved field,
    // normalized against the coil aperture field to measure geometric coupling.
    let field = eddy
        .field(&mut cancel_flag)
        .map_err(|e| InductionCoilError::FieldSolver(format!("eddy field recover: {e:?}")))?;
    let b_cells = field.magnetic_flux_density_t();
    let mut pan_b2_area = 0.0;
    let mut pan_area = 0.0;
    for &(tid, _ring, area) in &pan_bottom_tris {
        let b = b_cells[tid];
        pan_b2_area += (b[0] * b[0] + b[1] * b[1]) * area;
        pan_area += area;
    }
    let mut coil_b2_area = 0.0;
    let mut coil_area = 0.0;
    for &(tid, area) in &coil_tris {
        let b = b_cells[tid];
        coil_b2_area += (b[0] * b[0] + b[1] * b[1]) * area;
        coil_area += area;
    }

    // Combine planar FEM magnetic field transfer with physical radial winding
    // overlap and exponential gap decay of a flat spiral coil of radial width `w`.
    let w_coil = 0.5 * (config.coil_outer_diameter_m - config.coil_inner_diameter_m);
    let r_overlap_out = r_pan.min(r_coil_out);
    let overlap_area = if r_overlap_out > r_coil_in {
        PI * (r_overlap_out * r_overlap_out - r_coil_in * r_coil_in)
    } else {
        0.0
    };
    let coil_annulus_area = PI * (r_coil_out * r_coil_out - r_coil_in * r_coil_in);
    let diam_coverage = if coil_annulus_area > 0.0 {
        overlap_area / coil_annulus_area
    } else {
        0.0
    };
    let fem_field_ratio = if pan_area > 0.0 && coil_area > 0.0 && coil_b2_area > 0.0 {
        let b_pan_rms = det::sqrt(pan_b2_area / pan_area);
        let b_coil_rms = det::sqrt(coil_b2_area / coil_area);
        (b_pan_rms / b_coil_rms).clamp(0.05, 1.5)
    } else {
        0.0
    };
    // Flat-spiral geometric factor A_ann / (4 w^2) * exp(-pi * gap / w) modulated
    // smoothly by the FEM pan/coil field coupling ratio.
    let spiral_geo = (coil_annulus_area / (4.0 * w_coil * w_coil)) * diam_coverage;
    let gap_decay = det::exp(-PI * gap_m / w_coil);
    let fem_flux_coupling = spiral_geo * gap_decay * (0.65 + 0.15 * fem_field_ratio);

    Ok((ring_weights, fem_flux_coupling))
}

/// Executable [`fs_ports::Component`] implementing a 2D planar commercial
/// induction heating coil with cached spatial eddy maps, skin-depth multilayer
/// impedance, ferromagnetic Curie collapse, pan-lift / impedance safety cutouts,
/// and coil over-temperature derating.
///
/// # Port Order
/// 0. `electrical` (`Power(ElectricalVoltageCurrent)`, `EffortIn`, width 1):
///    input RMS bus voltage `[V]`, output RMS current `[A]`.
/// 1. `power_command` (`SignalIn`, width 1): commanded electrical power `[W]`.
/// 2. `frequency_hz` (`SignalIn`, width 1): inverter drive frequency `[Hz]`.
/// 3. `pan_gap_m` (`SignalIn`, width 1): coil-to-pan air gap `[m]`.
/// 4. `pan_heat` (`Heat`, `EffortIn`, width `radial_rings`):
///    input radial-ring pan temperatures `[K]`, output cell-integrated heat
///    loads `-Q_pan[k]` `[W]` (negative = leaving coil into pan).
/// 5. `ambient_loss` (`Heat`, `EffortIn`, width 1):
///    input kitchen air temperature `[K]`, output `-Q_amb` `[W]`.
/// 6. `status` (`SignalOut`, width 1): [`InductionDiagnosticStatus`] numeric code.
#[derive(Debug)]
pub struct InductionCoilComponent {
    config: InductionCoilConfig,
    eddy_mesh_rings: usize,
    ports: [PortSpec; 7],
    cache: Mutex<EddyMapCache>,
}

impl InductionCoilComponent {
    /// Construct and validate a new induction coil component.
    ///
    /// # Errors
    /// [`InductionCoilError::InvalidConfig`] on invalid geometry, material, or ports.
    pub fn new(config: InductionCoilConfig) -> Result<Self, InductionCoilError> {
        let mesh_rings = config.radial_rings;
        Self::with_mesh_rings(config, mesh_rings)
    }

    /// Construct and validate an induction coil component whose internal 2-D
    /// planar eddy-current FEM grid resolves `mesh_rings` radial bands across
    /// `[0, r_pan]` and aggregates them onto `config.radial_rings` output heat
    /// rings (supporting scalar `radial_rings = 1` system bonding alongside a
    /// `mesh_rings` refinement ladder).
    ///
    /// # Errors
    /// [`InductionCoilError::InvalidConfig`] on invalid geometry, material,
    /// mesh resolution (`mesh_rings < config.radial_rings` or `> 32`), or ports.
    pub fn with_mesh_rings(
        config: InductionCoilConfig,
        mesh_rings: usize,
    ) -> Result<Self, InductionCoilError> {
        config.validate()?;
        if mesh_rings < config.radial_rings || mesh_rings > 32 {
            return Err(InductionCoilError::InvalidConfig(
                "eddy_mesh_rings must be in config.radial_rings..=32",
            ));
        }
        let ring_width = NonZeroUsize::new(config.radial_rings).ok_or(
            InductionCoilError::InvalidConfig("radial_rings must be non-zero"),
        )?;
        let sid = |name: &'static str| {
            StableId::new(name)
                .map_err(|_| InductionCoilError::InvalidConfig("invalid static port name"))
        };
        let ports = [
            PortSpec::power(
                sid("electrical")?,
                PortKind::ElectricalVoltageCurrent,
                PortRole::EffortIn,
                NonZeroUsize::MIN,
            )
            .map_err(|_| InductionCoilError::InvalidConfig("electrical port spec"))?,
            PortSpec::signal_in(sid("power_command")?, NonZeroUsize::MIN),
            PortSpec::signal_in(sid("frequency_hz")?, NonZeroUsize::MIN),
            PortSpec::signal_in(sid("pan_gap_m")?, NonZeroUsize::MIN),
            PortSpec::heat_field(sid("pan_heat")?, PortRole::EffortIn, ring_width)
                .map_err(|_| InductionCoilError::InvalidConfig("pan_heat port spec"))?,
            PortSpec::heat(sid("ambient_loss")?, PortRole::EffortIn)
                .map_err(|_| InductionCoilError::InvalidConfig("ambient_loss port spec"))?,
            PortSpec::signal_out(sid("status")?, NonZeroUsize::MIN),
        ];
        Ok(Self {
            config,
            eddy_mesh_rings: mesh_rings,
            ports,
            cache: Mutex::new(EddyMapCache::default()),
        })
    }

    /// Number of radial bands used by the internal 2-D planar eddy-current FEM
    /// solver.
    #[must_use]
    pub const fn eddy_mesh_rings(&self) -> usize {
        self.eddy_mesh_rings
    }

    /// Immutable hardware configuration.
    #[must_use]
    pub const fn config(&self) -> &InductionCoilConfig {
        &self.config
    }

    /// Number of pure content-hash eddy-map cache hits since construction.
    #[must_use]
    pub fn cache_hits(&self) -> u64 {
        self.cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .hits
    }

    /// Number of eddy-map recomputations (cache misses) since construction.
    #[must_use]
    pub fn cache_misses(&self) -> u64 {
        self.cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .misses
    }

    /// Content hash of the most recently cached 2D planar eddy map, if any.
    #[must_use]
    pub fn last_map_hash(&self) -> Option<[u64; 4]> {
        self.cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .entry
            .as_ref()
            .map(|e| e.content_hash)
    }

    /// Look up or compute the normalized 2D planar eddy power-density map
    /// using quantized log-buckets of width `map_cache_delta_tol` so results
    /// are strictly history-independent and recomputed only when
    /// `||Delta(sigma, mu)|| > delta_tol`.
    fn resolve_eddy_map(
        &self,
        frequency_hz: f64,
        gap_m: f64,
        sigma_s_m: f64,
        mu_r: f64,
        cx: &Cx<'_>,
    ) -> Result<(Vec<f64>, f64), InductionCoilError> {
        let tol = self.config.map_cache_delta_tol;
        let sigma_bucket = (det::ln(sigma_s_m) / tol).floor() as i64;
        let mu_bucket = (det::ln(mu_r) / tol).floor() as i64;
        let freq_bits = canonical_f64_bits(frequency_hz);
        let gap_bits = canonical_f64_bits(gap_m);

        let hash_words = [
            sigma_bucket as u64,
            mu_bucket as u64,
            freq_bits,
            gap_bits,
            canonical_f64_bits(self.config.cookware.diameter_m),
            canonical_f64_bits(self.config.coil_outer_diameter_m),
            canonical_f64_bits(self.config.coil_inner_diameter_m),
            ((self.config.radial_rings as u64) << 32) | (self.eddy_mesh_rings as u64),
        ];
        let digest = content_hash_u64(&hash_words);

        {
            let mut cache = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
            let hit = cache.entry.as_ref().and_then(|entry| {
                if entry.content_hash == digest
                    && entry.sigma_bucket == sigma_bucket
                    && entry.mu_bucket == mu_bucket
                    && entry.freq_bits == freq_bits
                    && entry.gap_bits == gap_bits
                {
                    Some((entry.ring_weights.clone(), entry.fem_flux_coupling))
                } else {
                    None
                }
            });
            if let Some(hit) = hit {
                cache.hits = cache.hits.saturating_add(1);
                return Ok(hit);
            }
        }

        // Recompute at the deterministic bucket-center `(sigma_rep, mu_rep)` so
        // the map is strictly pure and bitwise-independent of query order!
        let sigma_rep = det::exp((sigma_bucket as f64 + 0.5) * tol);
        let mu_rep = det::exp((mu_bucket as f64 + 0.5) * tol).max(1.0);
        let (ring_weights, fem_flux_coupling) = solve_planar_eddy_map(
            &self.config,
            self.eddy_mesh_rings,
            frequency_hz,
            gap_m,
            sigma_rep,
            mu_rep,
            cx,
        )?;

        let mut cache = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
        cache.misses = cache.misses.saturating_add(1);
        cache.entry = Some(CachedEddyMap {
            content_hash: digest,
            sigma_bucket,
            mu_bucket,
            freq_bits,
            gap_bits,
            ring_weights: ring_weights.clone(),
            fem_flux_coupling,
        });
        Ok((ring_weights, fem_flux_coupling))
    }

    fn coil_resistance_ohm(&self, coil_temp_k: f64) -> Result<f64, InductionCoilError> {
        let factor = 1.0 + self.config.coil_resistance_temp_coeff_per_k * (coil_temp_k - 293.15);
        if !(factor.is_finite() && factor > 0.0) {
            return Err(InductionCoilError::InvalidInput {
                quantity: "coil resistance temperature factor",
                value: factor,
            });
        }
        Ok(self.config.coil_ac_resistance_ref_ohm * factor)
    }

    fn overtemp_derate_factor(&self, coil_temp_k: f64) -> f64 {
        if coil_temp_k <= self.config.coil_derate_start_k {
            1.0
        } else if coil_temp_k >= self.config.coil_derate_cutoff_k {
            0.0
        } else {
            (self.config.coil_derate_cutoff_k - coil_temp_k)
                / (self.config.coil_derate_cutoff_k - self.config.coil_derate_start_k)
        }
    }
}

impl Component for InductionCoilComponent {
    type State = InductionCoilState;
    type Error = InductionCoilError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-em::induction_component::InductionCoilComponent",
        state_family: "induction-coil-planar-eddy-v1",
        schema_grammar: "coil_temp_k:f64, fault_elapsed_s:f64, status:u64, last_pan_power_w:f64, last_ambient_loss_w:f64, last_skin_depth_m:f64, last_reflected_resistance_ohm:f64, last_coupling_efficiency:f64",
        codec_grammar: "eight little-endian u64 words (f64 bits and u64 discriminant)",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::NonSmooth
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        if !(state.coil_temp_k.is_finite() && state.coil_temp_k > 0.0) {
            return Err(InductionCoilError::InvalidInput {
                quantity: "coil_temp_k",
                value: state.coil_temp_k,
            });
        }
        Ok(self.config.coil_heat_capacity_j_per_k * state.coil_temp_k)
    }

    fn next_event_s(&self, state: &Self::State) -> Option<f64> {
        if state.fault_elapsed_s > 0.0 && state.fault_elapsed_s < self.config.cutout_response_s {
            let remaining = self.config.cutout_response_s - state.fault_elapsed_s;
            if remaining.is_finite() && remaining > 0.0 {
                return Some(remaining);
            }
        }
        None
    }

    fn end_of_step(&self, _port: usize) -> EndOfStep {
        EndOfStep::Untold
    }

    fn encode_state(&self, state: &Self::State, words: &mut Vec<u64>) -> bool {
        words.extend_from_slice(&[
            canonical_f64_bits(state.coil_temp_k),
            canonical_f64_bits(state.fault_elapsed_s),
            state.status as u64,
            canonical_f64_bits(state.last_pan_power_w),
            canonical_f64_bits(state.last_ambient_loss_w),
            canonical_f64_bits(state.last_skin_depth_m),
            canonical_f64_bits(state.last_reflected_resistance_ohm),
            canonical_f64_bits(state.last_coupling_efficiency),
        ]);
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<Self::State> {
        if words.len() != 8 {
            return None;
        }
        let coil_temp_k = f64::from_bits(words[0]);
        let fault_elapsed_s = f64::from_bits(words[1]);
        let status = InductionDiagnosticStatus::from_code(words[2])?;
        let last_pan_power_w = f64::from_bits(words[3]);
        let last_ambient_loss_w = f64::from_bits(words[4]);
        let last_skin_depth_m = f64::from_bits(words[5]);
        let last_reflected_resistance_ohm = f64::from_bits(words[6]);
        let last_coupling_efficiency = f64::from_bits(words[7]);
        if !(coil_temp_k.is_finite()
            && coil_temp_k > 0.0
            && fault_elapsed_s.is_finite()
            && fault_elapsed_s >= 0.0
            && last_pan_power_w.is_finite()
            && last_pan_power_w >= 0.0
            && last_ambient_loss_w.is_finite()
            && last_skin_depth_m.is_finite()
            && last_skin_depth_m >= 0.0
            && last_reflected_resistance_ohm.is_finite()
            && last_reflected_resistance_ohm >= 0.0
            && last_coupling_efficiency.is_finite()
            && (0.0..=1.0).contains(&last_coupling_efficiency))
        {
            return None;
        }
        Some(InductionCoilState {
            coil_temp_k,
            fault_elapsed_s,
            status,
            last_pan_power_w,
            last_ambient_loss_w,
            last_skin_depth_m,
            last_reflected_resistance_ohm,
            last_coupling_efficiency,
        })
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        let c = &self.config;
        words.extend_from_slice(&[
            c.rated_power_w.to_bits(),
            c.coil_outer_diameter_m.to_bits(),
            c.coil_inner_diameter_m.to_bits(),
            u64::from(c.coil_turns),
            c.coil_ac_resistance_ref_ohm.to_bits(),
            c.coil_resistance_temp_coeff_per_k.to_bits(),
            c.inverter_efficiency.to_bits(),
            c.frequency_band_hz.0.to_bits(),
            c.frequency_band_hz.1.to_bits(),
            c.max_pan_gap_m.to_bits(),
            c.min_pan_diameter_m.to_bits(),
            c.min_reflected_resistance_ohm.to_bits(),
            c.cutout_response_s.to_bits(),
            c.coil_heat_capacity_j_per_k.to_bits(),
            c.coil_ambient_conductance_w_per_k.to_bits(),
            c.coil_derate_start_k.to_bits(),
            c.coil_derate_cutoff_k.to_bits(),
            c.radial_rings as u64,
            c.map_cache_delta_tol.to_bits(),
            c.cookware.diameter_m.to_bits(),
            c.cookware.layers.len() as u64,
        ]);
        if self.eddy_mesh_rings != c.radial_rings {
            words.push(self.eddy_mesh_rings as u64);
        }
        for layer in &c.cookware.layers {
            words.extend_from_slice(&[
                layer.thickness_m.to_bits(),
                layer.sigma_ref_s_m.to_bits(),
                layer.resistivity_temp_coeff_per_k.to_bits(),
                layer.t_ref_k.to_bits(),
                layer.mu_r_zero_field.to_bits(),
                layer.h_sat_a_m.to_bits(),
                layer.curie_temp_k.to_bits(),
            ]);
        }
    }

    #[allow(clippy::too_many_lines)]
    fn propose(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        new: &mut Self::State,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        cx.checkpoint().map_err(|_| InductionCoilError::Cancelled)?;

        let n = self.config.radial_rings;
        if inputs.len() != n + 5 {
            return Err(InductionCoilError::InvalidInput {
                quantity: "induction inputs length",
                value: inputs.len() as f64,
            });
        }
        if outputs.len() != n + 3 {
            return Err(InductionCoilError::InvalidInput {
                quantity: "induction outputs length",
                value: outputs.len() as f64,
            });
        }
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(InductionCoilError::InvalidInput {
                quantity: "dt_s",
                value: dt_s,
            });
        }
        if !(old.coil_temp_k.is_finite() && old.coil_temp_k > 0.0) {
            return Err(InductionCoilError::InvalidInput {
                quantity: "old.coil_temp_k",
                value: old.coil_temp_k,
            });
        }
        if !(old.fault_elapsed_s.is_finite() && old.fault_elapsed_s >= 0.0) {
            return Err(InductionCoilError::InvalidInput {
                quantity: "old.fault_elapsed_s",
                value: old.fault_elapsed_s,
            });
        }
        if !inputs.iter().all(|v| v.is_finite()) {
            return Err(InductionCoilError::InvalidInput {
                quantity: "non-finite port input",
                value: f64::NAN,
            });
        }

        let v_rms = inputs[0];
        let p_cmd_raw = inputs[1];
        let freq_hz = inputs[2];
        let gap_m = inputs[3];
        let pan_temps = &inputs[4..4 + n];
        let t_amb = inputs[4 + n];

        if !(v_rms > 0.0) {
            return Err(InductionCoilError::InvalidInput {
                quantity: "electrical bus voltage [V]",
                value: v_rms,
            });
        }
        if p_cmd_raw < 0.0 {
            return Err(InductionCoilError::InvalidInput {
                quantity: "power_command [W]",
                value: p_cmd_raw,
            });
        }
        let (f_min, f_max) = self.config.frequency_band_hz;
        if !(freq_hz >= f_min && freq_hz <= f_max) {
            return Err(InductionCoilError::InvalidInput {
                quantity: "inverter frequency_hz",
                value: freq_hz,
            });
        }
        if gap_m < 0.0 {
            return Err(InductionCoilError::InvalidInput {
                quantity: "pan_gap_m",
                value: gap_m,
            });
        }
        for &tk in pan_temps {
            if !(tk > 0.0) {
                return Err(InductionCoilError::InvalidInput {
                    quantity: "pan temperature [K]",
                    value: tk,
                });
            }
        }
        if !(t_amb > 0.0) {
            return Err(InductionCoilError::InvalidInput {
                quantity: "ambient temperature [K]",
                value: t_amb,
            });
        }

        // Mean pan temperature for bulk skin/impedance evaluation.
        let t_pan_mean = pan_temps.iter().sum::<f64>() / (n as f64);
        let p_cmd = p_cmd_raw.min(self.config.rated_power_w);

        // Estimate RMS surface magnetic field amplitude H_rms [A/m] for
        // field-dependent ferromagnetic permeability saturation, refining once
        // analytically before invoking the cached 2D PlanarEddy map solver once.
        let w_coil = 0.5 * (self.config.coil_outer_diameter_m - self.config.coil_inner_diameter_m);
        let r_coil = self.coil_resistance_ohm(old.coil_temp_k)?;
        let n_turns = f64::from(self.config.coil_turns);

        let r_pan = 0.5 * self.config.cookware.diameter_m;
        let r_coil_in = 0.5 * self.config.coil_inner_diameter_m;
        let r_coil_out = 0.5 * self.config.coil_outer_diameter_m;
        let r_ov = r_pan.min(r_coil_out);
        let overlap_area = if r_ov > r_coil_in {
            PI * (r_ov * r_ov - r_coil_in * r_coil_in)
        } else {
            0.0
        };
        let geom_coupl_est =
            (overlap_area / (4.0 * w_coil * w_coil)) * det::exp(-PI * gap_m / w_coil) * 0.75;

        let i_est = det::sqrt(p_cmd / (r_coil * 10.0).max(0.5));
        let h_est = (n_turns * i_est / (2.0 * w_coil)) * det::exp(-PI * gap_m / (2.0 * w_coil));
        let (z_s_est, _, _, _) = multilayer_surface_impedance_ohm(
            &self.config.cookware.layers,
            freq_hz,
            h_est,
            t_pan_mean,
        )?;
        let r_pan_est = n_turns * n_turns * geom_coupl_est * z_s_est.re;
        let r_total_est = r_pan_est + r_coil;
        let i_coil_est = if p_cmd > 0.0 && r_total_est > 0.0 {
            det::sqrt((p_cmd * self.config.inverter_efficiency) / r_total_est)
        } else {
            0.0
        };
        let h_refined =
            (n_turns * i_coil_est / (2.0 * w_coil)) * det::exp(-PI * gap_m / (2.0 * w_coil));
        let (z_s, delta_m, bottom_sigma, bottom_mu_r) = multilayer_surface_impedance_ohm(
            &self.config.cookware.layers,
            freq_hz,
            h_refined,
            t_pan_mean,
        )?;
        let (ring_weights, fem_flux_coupling) =
            self.resolve_eddy_map(freq_hz, gap_m, bottom_sigma, bottom_mu_r, cx)?;
        let r_pan_ref = n_turns * n_turns * fem_flux_coupling * z_s.re;

        let bottom_layer = &self.config.cookware.layers[0];
        let curie_collapsed =
            bottom_layer.mu_r_zero_field > 1.0 && t_pan_mean >= bottom_layer.curie_temp_k;

        let active_fault = if gap_m > self.config.max_pan_gap_m {
            Some(InductionDiagnosticStatus::CutoutPanLift)
        } else if self.config.cookware.diameter_m < self.config.min_pan_diameter_m {
            Some(InductionDiagnosticStatus::CutoutUndersizedPan)
        } else if r_pan_ref < self.config.min_reflected_resistance_ohm {
            if curie_collapsed {
                Some(InductionDiagnosticStatus::CutoutCurieLoss)
            } else {
                Some(InductionDiagnosticStatus::CutoutLowImpedance)
            }
        } else {
            None
        };

        let (fault_elapsed_new, status, p_elec, p_pan_total, p_loss_internal, eta_net) =
            if let Some(fault_status) = active_fault {
                let next_fault_s = old.fault_elapsed_s + dt_s;
                // Deterministic cutout within `cutout_response_s` (<= 0.2 s):
                // cut power cleanly to 0 W once fault duration reaches the
                // inverter's impedance-trip response threshold (or immediately
                // if this step spans it).
                if next_fault_s >= self.config.cutout_response_s {
                    (next_fault_s, fault_status, 0.0, 0.0, 0.0, 0.0)
                } else {
                    // Brief pre-trip transient fraction (< cutout_response_s).
                    let derate = self.overtemp_derate_factor(old.coil_temp_k);
                    let p_in = p_cmd * derate;
                    let p_tank = p_in * self.config.inverter_efficiency;
                    let coil_eff = if r_pan_ref + r_coil > 0.0 {
                        r_pan_ref / (r_pan_ref + r_coil)
                    } else {
                        0.0
                    };
                    let p_pan = p_tank * coil_eff;
                    let p_loss = p_in - p_pan;
                    let eta = if p_in > 0.0 { p_pan / p_in } else { 0.0 };
                    (next_fault_s, fault_status, p_in, p_pan, p_loss, eta)
                }
            } else {
                let derate = self.overtemp_derate_factor(old.coil_temp_k);
                let status = if derate < 1.0 {
                    InductionDiagnosticStatus::DeratedOverTemp
                } else {
                    InductionDiagnosticStatus::Nominal
                };
                let p_in = p_cmd * derate;
                let p_tank = p_in * self.config.inverter_efficiency;
                let coil_eff = r_pan_ref / (r_pan_ref + r_coil);
                let p_pan = p_tank * coil_eff;
                let p_loss = p_in - p_pan;
                let eta = if p_in > 0.0 { p_pan / p_in } else { 0.0 };
                (0.0, status, p_in, p_pan, p_loss, eta)
            };

        // Implicit midpoint update of coil winding thermal storage:
        //   C * (T_new - T_old) / dt = P_loss - G_amb * (0.5*(T_new + T_old) - T_amb)
        // Guarantees exact discrete first-law closure:
        //   dt * (P_elec - P_pan - P_amb) == C * (T_new - T_old).
        let c_coil = self.config.coil_heat_capacity_j_per_k;
        let g_amb = self.config.coil_ambient_conductance_w_per_k;
        let half_g_dt = 0.5 * g_amb * dt_s;
        let t_coil_new = (old.coil_temp_k * (c_coil - half_g_dt)
            + dt_s * (p_loss_internal + g_amb * t_amb))
            / (c_coil + half_g_dt);
        if !(t_coil_new.is_finite() && t_coil_new > 0.0) {
            return Err(InductionCoilError::InvalidInput {
                quantity: "new coil_temp_k",
                value: t_coil_new,
            });
        }
        let t_coil_mid = 0.5 * (old.coil_temp_k + t_coil_new);
        let p_amb = g_amb * (t_coil_mid - t_amb);
        let stored_change_j = c_coil * (t_coil_new - old.coil_temp_k);

        // Cell-integrated radial-ring pan Watts; enforce exact ring sum == p_pan_total
        // via deterministic Kahan/residual closure on the final ring so no floating-point
        // drift leaks out of the first law.
        let mut ring_powers = vec![0.0_f64; n];
        let mut sum_prev = 0.0;
        for (i, w) in ring_weights.iter().enumerate() {
            if i + 1 == n {
                ring_powers[i] = (p_pan_total - sum_prev).max(0.0);
            } else {
                let p_i = p_pan_total * w;
                ring_powers[i] = p_i;
                sum_prev += p_i;
            }
        }
        let pan_sum: f64 = ring_powers.iter().sum();

        // Bus current I_rms = P_elec / V_rms so electrical port energy is dt * V * I = dt * P_elec.
        let i_rms = p_elec / v_rms;
        if !i_rms.is_finite() || i_rms < 0.0 {
            return Err(InductionCoilError::InvalidInput {
                quantity: "electrical current [A]",
                value: i_rms,
            });
        }

        // Non-negative entropy generation:
        //   dS_gen = dt * [ sum(Q_pan_i / T_pan_i) + P_loss / T_coil_mid
        //                   + G_amb * (T_coil_mid - T_amb)^2 / (T_coil_mid * T_amb) ].
        let mut s_pan_rate = 0.0;
        for (&q_i, &t_i) in ring_powers.iter().zip(pan_temps) {
            s_pan_rate += q_i / t_i;
        }
        let dt_coil_amb = t_coil_mid - t_amb;
        let s_cond_rate = g_amb * dt_coil_amb * dt_coil_amb / (t_coil_mid * t_amb);
        let s_loss_rate = p_loss_internal / t_coil_mid;
        let entropy_generated_j_per_k = dt_s * (s_pan_rate + s_loss_rate + s_cond_rate);
        let dissipated_j = dt_s * p_elec;

        let energy_scale = dt_s * (p_elec.abs() + pan_sum.abs() + p_amb.abs())
            + c_coil * (old.coil_temp_k.abs() + t_coil_new.abs());
        let energy_tolerance_j = (256.0 * f64::EPSILON * energy_scale).max(1.0e-15);

        if ![
            stored_change_j,
            dissipated_j,
            entropy_generated_j_per_k,
            energy_tolerance_j,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            return Err(InductionCoilError::InvalidInput {
                quantity: "induction energy/entropy receipt",
                value: f64::NAN,
            });
        }

        cx.checkpoint().map_err(|_| InductionCoilError::Cancelled)?;

        *new = InductionCoilState {
            coil_temp_k: t_coil_new,
            fault_elapsed_s: fault_elapsed_new,
            status,
            last_pan_power_w: pan_sum,
            last_ambient_loss_w: p_amb,
            last_skin_depth_m: delta_m,
            last_reflected_resistance_ohm: r_pan_ref,
            last_coupling_efficiency: eta_net,
        };

        // Write outputs in declared port order:
        //   0: electrical current [A]
        //   1..=n: -Q_pan[0..n] [W] (negative = heat leaving component into pan)
        //   n+1: -Q_amb [W] (negative = heat leaving component into kitchen air)
        //   n+2: diagnostic status code
        outputs[0] = i_rms;
        for (i, &q_i) in ring_powers.iter().enumerate() {
            outputs[1 + i] = -q_i;
        }
        outputs[1 + n] = -p_amb;
        outputs[2 + n] = status.as_f64();

        Ok(Proposal::Step(Receipt {
            stored_change_j,
            dissipated_j,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k,
            energy_tolerance_j,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

impl InductionCoilComponent {
    fn jacobian_column(
        &self,
        old: &InductionCoilState,
        dt_s: f64,
        inputs: &[f64],
        base_out: &[f64],
        col: usize,
        col_out: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), InductionCoilError> {
        let n = self.config.radial_rings;
        let x = inputs[col];
        let mut h = 1.0e-6 * x.abs().max(1.0);
        let (lo_ok, hi_ok) = match col {
            0 => (x - h > 0.0, true),
            1 => (x - h >= 0.0, true),
            2 => {
                let (f_min, f_max) = self.config.frequency_band_hz;
                if f_max - f_min > 0.0 {
                    h = h.min(0.25 * (f_max - f_min));
                }
                (x - h >= f_min, x + h <= f_max)
            }
            3 => (x - h >= 0.0, true),
            idx if idx < 4 + n => (x - h > 0.0, true),
            _ => (x - h > 0.0, true),
        };

        let mut scratch_in = inputs.to_vec();
        let mut scratch_state = old.clone();
        let out_len = base_out.len();

        if lo_ok && hi_ok {
            let mut out_p = vec![0.0; out_len];
            let mut out_m = vec![0.0; out_len];
            scratch_in[col] = x + h;
            self.propose(old, dt_s, &scratch_in, &mut scratch_state, &mut out_p, cx)?;
            scratch_in[col] = x - h;
            self.propose(old, dt_s, &scratch_in, &mut scratch_state, &mut out_m, cx)?;
            let inv = 0.5 / h;
            for i in 0..out_len {
                col_out[i] = (out_p[i] - out_m[i]) * inv;
            }
        } else if hi_ok {
            let mut out_p = vec![0.0; out_len];
            scratch_in[col] = x + h;
            self.propose(old, dt_s, &scratch_in, &mut scratch_state, &mut out_p, cx)?;
            let inv = 1.0 / h;
            for i in 0..out_len {
                col_out[i] = (out_p[i] - base_out[i]) * inv;
            }
        } else if lo_ok {
            let mut out_m = vec![0.0; out_len];
            scratch_in[col] = x - h;
            self.propose(old, dt_s, &scratch_in, &mut scratch_state, &mut out_m, cx)?;
            let inv = 1.0 / h;
            for i in 0..out_len {
                col_out[i] = (base_out[i] - out_m[i]) * inv;
            }
        } else {
            col_out.fill(0.0);
        }
        // Output `n + 2` is the discrete diagnostic status code; its smooth tangent is zero.
        if let Some(last) = col_out.last_mut() {
            *last = 0.0;
        }
        Ok(())
    }
}

impl PortTangent for InductionCoilComponent {
    fn jvp(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        cx.checkpoint().map_err(|_| InductionCoilError::Cancelled)?;
        let n = self.config.radial_rings;
        if d_inputs.len() != n + 5 || d_outputs.len() != n + 3 {
            return Err(InductionCoilError::InvalidInput {
                quantity: "induction tangent length",
                value: d_inputs.len() as f64,
            });
        }
        if !d_inputs.iter().all(|v| v.is_finite()) {
            return Err(InductionCoilError::InvalidInput {
                quantity: "induction d_inputs",
                value: f64::NAN,
            });
        }
        let mut base_state = old.clone();
        let mut base_out = vec![0.0; n + 3];
        self.propose(old, dt_s, inputs, &mut base_state, &mut base_out, cx)?;
        d_outputs.fill(0.0);
        let mut col_out = vec![0.0; n + 3];
        for (j, &dx) in d_inputs.iter().enumerate() {
            if dx == 0.0 {
                continue;
            }
            self.jacobian_column(old, dt_s, inputs, &base_out, j, &mut col_out, cx)?;
            for i in 0..d_outputs.len() {
                d_outputs[i] += col_out[i] * dx;
            }
        }
        Ok(())
    }

    fn vjp(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        cx.checkpoint().map_err(|_| InductionCoilError::Cancelled)?;
        let n = self.config.radial_rings;
        if bar_inputs.len() != n + 5 || bar_outputs.len() != n + 3 {
            return Err(InductionCoilError::InvalidInput {
                quantity: "induction adjoint length",
                value: bar_outputs.len() as f64,
            });
        }
        if !bar_outputs.iter().all(|v| v.is_finite()) {
            return Err(InductionCoilError::InvalidInput {
                quantity: "induction bar_outputs",
                value: f64::NAN,
            });
        }
        let mut base_state = old.clone();
        let mut base_out = vec![0.0; n + 3];
        self.propose(old, dt_s, inputs, &mut base_state, &mut base_out, cx)?;
        let mut col_out = vec![0.0; n + 3];
        for (j, slot) in bar_inputs.iter_mut().enumerate() {
            self.jacobian_column(old, dt_s, inputs, &base_out, j, &mut col_out, cx)?;
            let mut acc = 0.0;
            for i in 0..bar_outputs.len() {
                acc += bar_outputs[i] * col_out[i];
            }
            *slot = acc;
        }
        Ok(())
    }
}
