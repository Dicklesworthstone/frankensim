//! Porous, capillary, membrane, multicomponent Maxwell-Stefan diffusion, and
//! Biot consolidation transport ladder (bead `frankensim-ext-porous-capillary-biz5`,
//! canonical phase contribution `e5.porous_capillary`).
//!
//! # Key Guarantees
//! - **PO-15 Type Discipline:** [`IntrinsicPermeabilityM2`],
//!   [`HydraulicConductivityMS`], [`MembranePermeability`], and
//!   [`MembranePermeance`] are distinct non-interchangeable types with zero
//!   silent `From`/`Into` conversions. Crosswalks require an explicit validated
//!   [`HydraulicCrosswalkReceipt`] or [`MembraneCrosswalkReceipt`] binding
//!   thickness, fluid/mixture identity, `(T, p, humidity)`, and test method.
//! - **PO-11 Multicomponent Entropy Production:** [`solve_maxwell_stefan`]
//!   declares an explicit [`DiffusionReferenceFrame`] (`BarycentricMass` or
//!   `MolarAverage`), validates exact Gibbs-Duhem closure `sum_i d_i == 0`,
//!   enforces the exact zero-sum flux constraint, constructs the reduced
//!   `(N_s - 1) x (N_s - 1)` symmetric Onsager resistance matrix on the
//!   independent-flux subspace, and proves strict positive definiteness via
//!   exact Cholesky factorization (extended to the `N_s x N_s` augmented system
//!   when optional Soret-Dufour Onsager reciprocal coupling is active).
//! - **Capillary & Wetting Ladder:** [`InterfaceSystemCard`] strictly models a
//!   3-phase solid-liquid-gas system with advancing/receding hysteresis (never
//!   a bare pair angle). [`evaluate_young_laplace_equilibrium`] explicitly tags
//!   its receipt [`WettingAuthority::LimitedEquilibriumOracle`], while
//!   [`evaluate_dynamic_contact_angle`] provides static pinning, Cox-Voinov,
//!   and Molecular-Kinetic (MKT) rungs, and
//!   [`evaluate_capillary_advance_recede_cycle`] reports mass, capillary work,
//!   and surface free energy in three separate receipts.
//! - **Cross-ISA Determinism:** All transcendentals route strictly through
//!   [`fs_math::det`].

use core::f64::consts::PI;

use fs_exec::Cx;
use fs_math::det::{acos, cos, exp, ln, pow, sin, sin_cos, sqrt, tanh};

use crate::PorousError;

/// Universal gas constant [J/(mol·K)] (2019 SI exact).
pub const UNIVERSAL_GAS_CONSTANT_J_MOL_K: f64 = 8.314_462_618_153_24;

/// Boltzmann constant [J/K] (2019 SI exact).
pub const BOLTZMANN_CONSTANT_J_K: f64 = 1.380_649e-23;

/// Exact SI conversion factor from `1 Barrer` (`1e-10 cm^3(STP)·cm/(cm^2·s·cmHg)`)
/// to molar permeability `[mol/(m·s·Pa)]` using IUPAC STP (`273.15 K`, `101325 Pa`,
/// molar volume `22.413_969_545_014e-3 m^3/mol`, `1 cmHg = 101325/76 Pa`).
pub const BARRER_TO_MOL_M_S_PA: f64 =
    1.0e-10 * (1.0e-6 / 22.413_969_545_014e-3) * 1.0e-2 / (1.0e-4 * (101_325.0 / 76.0));

/// Maximum number of layers admitted in [`LayeredAnisotropicSlab`].
pub const MAX_ANISOTROPIC_LAYERS: usize = 64;

/// Maximum number of species admitted in [`solve_maxwell_stefan`] and membrane breakthrough.
pub const MAX_MS_SPECIES: usize = 6;

/// Maximum finite-volume cell count for 1-D Brinkman, membrane, and Biot solvers.
pub const MAX_TRANSPORT_CELLS: usize = 256;

/// Maximum time steps admitted in transient membrane and Biot consolidation solvers.
pub const MAX_TRANSPORT_STEPS: usize = 50_000;

fn check_pos(quantity: &'static str, value: f64) -> Result<f64, PorousError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(PorousError::InvalidScalar {
            quantity,
            value,
            reason: "must be positive finite",
        })
    }
}

fn check_nonneg(quantity: &'static str, value: f64) -> Result<f64, PorousError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(PorousError::InvalidScalar {
            quantity,
            value,
            reason: "must be non-negative finite",
        })
    }
}

fn check_nonempty_str(parameter: &'static str, value: &str) -> Result<(), PorousError> {
    if value.trim().is_empty() {
        Err(PorousError::InvalidConfig {
            parameter,
            reason: "must be a non-empty identifier",
        })
    } else {
        Ok(())
    }
}

// ============================================================================
// Section 1: PO-15 Typed Permeability / Conductivity / Permeance & Crosswalks
// ============================================================================

/// Basis declaration for membrane permeability and permeance (PO-15).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PermeationBasis {
    /// Molar pressure-driven basis: permeability `[mol/(m·s·Pa)]`, permeance `[mol/(m^2·s·Pa)]`.
    MolarPa,
    /// Mass pressure-driven basis: permeability `[kg/(m·s·Pa)]`, permeance `[kg/(m^2·s·Pa)]`.
    MassPa,
}

/// Intrinsic porous-medium geometric permeability `k` `[m^2]` (PO-15).
///
/// Independent of the permeating fluid; cannot be converted to
/// [`HydraulicConductivityMS`] without an explicit [`HydraulicCrosswalkReceipt`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IntrinsicPermeabilityM2(f64);

impl IntrinsicPermeabilityM2 {
    /// Construct a validated intrinsic permeability `k > 0` `[m^2]`.
    pub fn new(value_m2: f64) -> Result<Self, PorousError> {
        Ok(Self(check_pos("intrinsic_permeability_m2", value_m2)?))
    }

    /// Return the underlying value in `[m^2]`.
    #[must_use]
    pub const fn value_m2(self) -> f64 {
        self.0
    }
}

/// Fluid- and gravity-dependent hydraulic conductivity `K_h = k rho g / mu` `[m/s]` (PO-15).
///
/// Distinct from [`IntrinsicPermeabilityM2`]; cannot crosswalk without an
/// explicit [`HydraulicCrosswalkReceipt`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HydraulicConductivityMS(f64);

impl HydraulicConductivityMS {
    /// Construct a validated hydraulic conductivity `K_h > 0` `[m/s]`.
    pub fn new(value_m_s: f64) -> Result<Self, PorousError> {
        Ok(Self(check_pos("hydraulic_conductivity_m_s", value_m_s)?))
    }

    /// Return the underlying value in `[m/s]`.
    #[must_use]
    pub const fn value_m_s(self) -> f64 {
        self.0
    }
}

/// Basis-specific membrane permeability `P = D * S` (PO-15).
///
/// Distinct from [`IntrinsicPermeabilityM2`] and [`MembranePermeance`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MembranePermeability {
    value_si: f64,
    basis: PermeationBasis,
}

impl MembranePermeability {
    /// Construct a validated basis-specific membrane permeability `P > 0`.
    pub fn new(value_si: f64, basis: PermeationBasis) -> Result<Self, PorousError> {
        Ok(Self {
            value_si: check_pos("membrane_permeability_si", value_si)?,
            basis,
        })
    }

    /// Construct a molar membrane permeability `[mol/(m·s·Pa)]` from Barrer units.
    pub fn from_barrer(barrer: f64) -> Result<Self, PorousError> {
        let b = check_pos("membrane_permeability_barrer", barrer)?;
        Self::new(b * BARRER_TO_MOL_M_S_PA, PermeationBasis::MolarPa)
    }

    /// Construct a membrane permeability from solution-diffusion factors `P = D * S`.
    ///
    /// - For [`PermeationBasis::MolarPa`], `solubility` has units `[mol/(m^3·Pa)]`.
    /// - For [`PermeationBasis::MassPa`], `solubility` has units `[kg/(m^3·Pa)]`.
    pub fn from_solution_diffusion(
        diffusivity_m2_s: f64,
        solubility_si: f64,
        basis: PermeationBasis,
    ) -> Result<Self, PorousError> {
        let d = check_pos("diffusivity_m2_s", diffusivity_m2_s)?;
        let s = check_pos("solubility_si", solubility_si)?;
        Self::new(d * s, basis)
    }

    /// Permeability value in SI units matching [`Self::basis`].
    #[must_use]
    pub const fn value_si(self) -> f64 {
        self.value_si
    }

    /// Declared permeation basis.
    #[must_use]
    pub const fn basis(self) -> PermeationBasis {
        self.basis
    }
}

/// Thickness-normalized membrane permeance `Q = P / delta` (PO-15).
///
/// Distinct from [`MembranePermeability`]; cannot crosswalk without an
/// explicit [`MembraneCrosswalkReceipt`] binding thickness, gas mixture,
/// `(T, p, humidity)`, and test method.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MembranePermeance {
    value_si: f64,
    basis: PermeationBasis,
}

impl MembranePermeance {
    /// Construct a validated thickness-normalized membrane permeance `Q > 0`.
    pub fn new(value_si: f64, basis: PermeationBasis) -> Result<Self, PorousError> {
        Ok(Self {
            value_si: check_pos("membrane_permeance_si", value_si)?,
            basis,
        })
    }

    /// Permeance value in SI units matching [`Self::basis`].
    #[must_use]
    pub const fn value_si(self) -> f64 {
        self.value_si
    }

    /// Declared permeance basis.
    #[must_use]
    pub const fn basis(self) -> PermeationBasis {
        self.basis
    }
}

/// Mandatory PO-15 crosswalk receipt binding fluid state and test protocol for
/// [`IntrinsicPermeabilityM2`] <-> [`HydraulicConductivityMS`].
#[derive(Debug, Clone, PartialEq)]
pub struct HydraulicCrosswalkReceipt {
    /// Fluid identifier (e.g. `"water-liquid-iapws95"`).
    pub fluid_id: String,
    /// Fluid temperature `[K]`.
    pub temperature_k: f64,
    /// Reference pressure `[Pa]`.
    pub pressure_pa: f64,
    /// Fluid mass density `rho` `[kg/m^3]`.
    pub fluid_density_kg_m3: f64,
    /// Fluid dynamic viscosity `mu` `[Pa·s]`.
    pub fluid_viscosity_pa_s: f64,
    /// Gravitational acceleration `g` `[m/s^2]`.
    pub gravity_m_s2: f64,
    /// Pinned test/measurement protocol (e.g. `"ASTM-D2434-22"`).
    pub test_method: String,
}

impl HydraulicCrosswalkReceipt {
    /// Validate that every required crosswalk provenance field is present and finite.
    pub fn validate(&self) -> Result<(), PorousError> {
        check_nonempty_str("po15_crosswalk_refused:fluid_id", &self.fluid_id)?;
        check_nonempty_str("po15_crosswalk_refused:test_method", &self.test_method)?;
        check_pos("po15_crosswalk_refused:temperature_k", self.temperature_k)?;
        check_pos("po15_crosswalk_refused:pressure_pa", self.pressure_pa)?;
        check_pos(
            "po15_crosswalk_refused:fluid_density_kg_m3",
            self.fluid_density_kg_m3,
        )?;
        check_pos(
            "po15_crosswalk_refused:fluid_viscosity_pa_s",
            self.fluid_viscosity_pa_s,
        )?;
        check_pos("po15_crosswalk_refused:gravity_m_s2", self.gravity_m_s2)?;
        Ok(())
    }
}

/// Mandatory PO-15 crosswalk receipt binding thickness, mixture, `(T, p, RH)`,
/// and test protocol for [`MembranePermeability`] <-> [`MembranePermeance`]
/// and molar/mass basis conversions.
#[derive(Debug, Clone, PartialEq)]
pub struct MembraneCrosswalkReceipt {
    /// Effective active membrane thickness `delta` `[m]`.
    pub thickness_m: f64,
    /// Gas or vapor mixture identifier (e.g. `"H2/N2-50-50-dry"`).
    pub gas_mixture_id: String,
    /// Test temperature `[K]`.
    pub temperature_k: f64,
    /// Feed/test pressure `[Pa]`.
    pub pressure_pa: f64,
    /// Relative humidity fraction in `[0, 1]`.
    pub relative_humidity: f64,
    /// Pinned test protocol (e.g. `"ASTM-D1434-2023"` or `"ISO-15105-1"`).
    pub test_method: String,
    /// Species molar mass `[kg/mol]`, required strictly for molar <-> mass basis conversion.
    pub molar_mass_kg_mol: Option<f64>,
}

impl MembraneCrosswalkReceipt {
    /// Validate that all required membrane crosswalk provenance fields are present and in bounds.
    pub fn validate(&self) -> Result<(), PorousError> {
        check_nonempty_str(
            "po15_crosswalk_refused:gas_mixture_id",
            &self.gas_mixture_id,
        )?;
        check_nonempty_str("po15_crosswalk_refused:test_method", &self.test_method)?;
        check_pos("po15_crosswalk_refused:thickness_m", self.thickness_m)?;
        check_pos("po15_crosswalk_refused:temperature_k", self.temperature_k)?;
        check_pos("po15_crosswalk_refused:pressure_pa", self.pressure_pa)?;
        if !(self.relative_humidity.is_finite() && (0.0..=1.0).contains(&self.relative_humidity)) {
            return Err(PorousError::InvalidScalar {
                quantity: "po15_crosswalk_refused:relative_humidity",
                value: self.relative_humidity,
                reason: "relative humidity must lie in [0, 1]",
            });
        }
        if let Some(m) = self.molar_mass_kg_mol {
            check_pos("po15_crosswalk_refused:molar_mass_kg_mol", m)?;
        }
        Ok(())
    }
}

/// Convert [`IntrinsicPermeabilityM2`] to [`HydraulicConductivityMS`] (`K_h = k rho g / mu`),
/// refusing unless a valid [`HydraulicCrosswalkReceipt`] is supplied.
pub fn intrinsic_to_hydraulic_conductivity(
    k: IntrinsicPermeabilityM2,
    receipt: Option<&HydraulicCrosswalkReceipt>,
) -> Result<HydraulicConductivityMS, PorousError> {
    let r = receipt.ok_or(PorousError::InvalidConfig {
        parameter: "po15_crosswalk_refused",
        reason: "intrinsic permeability to hydraulic conductivity requires HydraulicCrosswalkReceipt",
    })?;
    r.validate()?;
    let kh = k.value_m2() * r.fluid_density_kg_m3 * r.gravity_m_s2 / r.fluid_viscosity_pa_s;
    HydraulicConductivityMS::new(kh)
}

/// Convert [`HydraulicConductivityMS`] to [`IntrinsicPermeabilityM2`] (`k = K_h mu / (rho g)`),
/// refusing unless a valid [`HydraulicCrosswalkReceipt`] is supplied.
pub fn hydraulic_conductivity_to_intrinsic(
    kh: HydraulicConductivityMS,
    receipt: Option<&HydraulicCrosswalkReceipt>,
) -> Result<IntrinsicPermeabilityM2, PorousError> {
    let r = receipt.ok_or(PorousError::InvalidConfig {
        parameter: "po15_crosswalk_refused",
        reason: "hydraulic conductivity to intrinsic permeability requires HydraulicCrosswalkReceipt",
    })?;
    r.validate()?;
    let k = kh.value_m_s() * r.fluid_viscosity_pa_s / (r.fluid_density_kg_m3 * r.gravity_m_s2);
    IntrinsicPermeabilityM2::new(k)
}

/// Convert [`MembranePermeability`] to [`MembranePermeance`] (`Q = P / delta`),
/// refusing unless a valid [`MembraneCrosswalkReceipt`] is supplied.
pub fn permeability_to_permeance(
    p: MembranePermeability,
    receipt: Option<&MembraneCrosswalkReceipt>,
) -> Result<MembranePermeance, PorousError> {
    let r = receipt.ok_or(PorousError::InvalidConfig {
        parameter: "po15_crosswalk_refused",
        reason: "membrane permeability to permeance requires MembraneCrosswalkReceipt",
    })?;
    r.validate()?;
    MembranePermeance::new(p.value_si() / r.thickness_m, p.basis())
}

/// Convert [`MembranePermeance`] to [`MembranePermeability`] (`P = Q * delta`),
/// refusing unless a valid [`MembraneCrosswalkReceipt`] is supplied.
pub fn permeance_to_permeability(
    q: MembranePermeance,
    receipt: Option<&MembraneCrosswalkReceipt>,
) -> Result<MembranePermeability, PorousError> {
    let r = receipt.ok_or(PorousError::InvalidConfig {
        parameter: "po15_crosswalk_refused",
        reason: "membrane permeance to permeability requires MembraneCrosswalkReceipt",
    })?;
    r.validate()?;
    MembranePermeability::new(q.value_si() * r.thickness_m, q.basis())
}

/// Convert [`MembranePermeability`] between [`PermeationBasis::MolarPa`] and
/// [`PermeationBasis::MassPa`], refusing unless the receipt carries a positive molar mass.
pub fn convert_permeability_basis(
    p: MembranePermeability,
    target_basis: PermeationBasis,
    receipt: Option<&MembraneCrosswalkReceipt>,
) -> Result<MembranePermeability, PorousError> {
    let r = receipt.ok_or(PorousError::InvalidConfig {
        parameter: "po15_crosswalk_refused",
        reason: "membrane basis conversion requires MembraneCrosswalkReceipt",
    })?;
    r.validate()?;
    if p.basis() == target_basis {
        return Ok(p);
    }
    let molar_mass = r.molar_mass_kg_mol.ok_or(PorousError::InvalidConfig {
        parameter: "po15_crosswalk_refused:molar_mass_kg_mol",
        reason: "molar<->mass permeation conversion requires explicit molar_mass_kg_mol in receipt",
    })?;
    let val = match (p.basis(), target_basis) {
        (PermeationBasis::MolarPa, PermeationBasis::MassPa) => p.value_si() * molar_mass,
        (PermeationBasis::MassPa, PermeationBasis::MolarPa) => p.value_si() / molar_mass,
        _ => p.value_si(),
    };
    MembranePermeability::new(val, target_basis)
}

// ============================================================================
// Section 2: Anisotropic Darcy, Layered Anisotropy, Brinkman, Klinkenberg
// ============================================================================

/// Symmetric positive definite 2-D intrinsic permeability tensor `K` `[m^2]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PermeabilityTensor2d {
    /// `K_xx` component `[m^2]`.
    k_xx: f64,
    /// Off-diagonal `K_xy = K_yx` component `[m^2]`.
    k_xy: f64,
    /// `K_yy` component `[m^2]`.
    k_yy: f64,
}

impl PermeabilityTensor2d {
    /// Construct a validated symmetric positive-definite 2-D permeability tensor.
    pub fn new(k_xx: f64, k_xy: f64, k_yy: f64) -> Result<Self, PorousError> {
        check_pos("k_xx", k_xx)?;
        check_pos("k_yy", k_yy)?;
        if !k_xy.is_finite() {
            return Err(PorousError::InvalidScalar {
                quantity: "k_xy",
                value: k_xy,
                reason: "must be finite",
            });
        }
        // Scale-free SPD check |k_xy| < sqrt(k_xx) * sqrt(k_yy) avoids underflow on tight-rock k ~ 1e-170 m^2.
        let geo_mean = sqrt(k_xx) * sqrt(k_yy);
        if !(geo_mean.is_finite() && k_xy.abs() < geo_mean) {
            return Err(PorousError::InvalidScalar {
                quantity: "permeability_tensor_det",
                value: k_xx * k_yy - k_xy * k_xy,
                reason: "2D permeability tensor must be strictly symmetric positive definite",
            });
        }
        Ok(Self { k_xx, k_xy, k_yy })
    }

    /// Construct a diagonal principal-axis tensor `(k_1, k_2)` `[m^2]`.
    pub fn principal(k1: IntrinsicPermeabilityM2, k2: IntrinsicPermeabilityM2) -> Result<Self, PorousError> {
        Self::new(k1.value_m2(), 0.0, k2.value_m2())
    }

    /// Rotate the permeability tensor by angle `theta_rad` (`Q K Q^T`) via `fs_math::det`.
    pub fn rotated(self, theta_rad: f64) -> Result<Self, PorousError> {
        if !theta_rad.is_finite() {
            return Err(PorousError::InvalidScalar {
                quantity: "theta_rad",
                value: theta_rad,
                reason: "must be finite",
            });
        }
        let (s, c) = sin_cos(theta_rad);
        let k_xx = c * c * self.k_xx - 2.0 * s * c * self.k_xy + s * s * self.k_yy;
        let k_xy = s * c * (self.k_xx - self.k_yy) + (c * c - s * s) * self.k_xy;
        let k_yy = s * s * self.k_xx + 2.0 * s * c * self.k_xy + c * c * self.k_yy;
        Self::new(k_xx, k_xy, k_yy)
    }

    /// Component `K_xx` `[m^2]`.
    #[must_use]
    pub const fn k_xx(self) -> f64 {
        self.k_xx
    }

    /// Off-diagonal component `K_xy = K_yx` `[m^2]`.
    #[must_use]
    pub const fn k_xy(self) -> f64 {
        self.k_xy
    }

    /// Component `K_yy` `[m^2]`.
    #[must_use]
    pub const fn k_yy(self) -> f64 {
        self.k_yy
    }

    /// Evaluate Darcy superficial velocity `q = -(K / mu) grad(p)` `[m/s]` and
    /// volumetric viscous dissipation rate `phi_diss = -q · grad(p) >= 0` `[W/m^3]`.
    pub fn darcy_flux_m_s(
        self,
        grad_p_pa_m: [f64; 2],
        viscosity_pa_s: f64,
    ) -> Result<([f64; 2], f64), PorousError> {
        let mu = check_pos("viscosity_pa_s", viscosity_pa_s)?;
        if !(grad_p_pa_m[0].is_finite() && grad_p_pa_m[1].is_finite()) {
            return Err(PorousError::InvalidConfig {
                parameter: "grad_p_pa_m",
                reason: "pressure gradient components must be finite",
            });
        }
        let qx = -(self.k_xx * grad_p_pa_m[0] + self.k_xy * grad_p_pa_m[1]) / mu;
        let qy = -(self.k_xy * grad_p_pa_m[0] + self.k_yy * grad_p_pa_m[1]) / mu;
        let diss = -(qx * grad_p_pa_m[0] + qy * grad_p_pa_m[1]);
        if !(qx.is_finite() && qy.is_finite() && diss.is_finite() && diss >= -1.0e-30) {
            return Err(PorousError::InvalidScalar {
                quantity: "darcy_dissipation_w_m3",
                value: diss,
                reason: "non-finite or negative Darcy dissipation",
            });
        }
        Ok(([qx, qy], diss.max(0.0)))
    }
}

/// One homogeneous anisotropic layer inside [`LayeredAnisotropicSlab`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnisotropicLayer {
    /// Layer thickness normal to the bedding planes `[m]`.
    pub thickness_m: f64,
    /// Layer 2-D permeability tensor (`x` parallel to bedding, `y` normal to bedding) `[m^2]`.
    pub permeability: PermeabilityTensor2d,
}

/// Multi-layer anisotropic porous slab for parallel (arithmetic) and series (harmonic)
/// homogenization and interface-pressure reconstruction.
#[derive(Debug, Clone, PartialEq)]
pub struct LayeredAnisotropicSlab {
    layers: Vec<AnisotropicLayer>,
}

/// Receipt from solving steady normal flow across a [`LayeredAnisotropicSlab`].
#[derive(Debug, Clone, PartialEq)]
pub struct LayeredDarcyReceipt {
    /// Total slab thickness `L = sum_i L_i` `[m]`.
    pub total_thickness_m: f64,
    /// Exact arithmetic-mean parallel permeability `k_par` `[m^2]`.
    pub effective_parallel_k_m2: f64,
    /// Exact harmonic-mean series permeability `k_ser` `[m^2]`.
    pub effective_series_k_m2: f64,
    /// Uniform normal Darcy superficial flux `q_y` `[m/s]` across every layer.
    pub normal_flux_m_s: f64,
    /// Interface pressures `p_0, p_1, ..., p_N` `[Pa]` (`p_0 = p_left`, `p_N = p_right`).
    pub interface_pressures_pa: Vec<f64>,
    /// Maximum normal-flux jump across interior interfaces `[m/s]`.
    pub max_interface_flux_defect_m_s: f64,
    /// Global viscous dissipation `q_y * (p_left - p_right)` `[W/m^2]`.
    pub total_dissipation_w_m2: f64,
    /// Sum of per-layer viscous dissipations `[W/m^2]`.
    pub layer_sum_dissipation_w_m2: f64,
}

impl LayeredAnisotropicSlab {
    /// Construct a validated layered anisotropic slab (`1..=MAX_ANISOTROPIC_LAYERS`).
    pub fn new(layers: Vec<AnisotropicLayer>) -> Result<Self, PorousError> {
        if layers.is_empty() || layers.len() > MAX_ANISOTROPIC_LAYERS {
            return Err(PorousError::InvalidConfig {
                parameter: "layers",
                reason: "layered slab requires 1..=64 layers",
            });
        }
        for layer in &layers {
            check_pos("layer.thickness_m", layer.thickness_m)?;
        }
        Ok(Self { layers })
    }

    /// Total slab thickness `[m]`.
    #[must_use]
    pub fn total_thickness_m(&self) -> f64 {
        self.layers.iter().map(|l| l.thickness_m).sum()
    }

    /// Exact parallel-to-bedding arithmetic-mean effective permeability `k_par` `[m^2]`.
    #[must_use]
    pub fn effective_parallel_permeability_m2(&self) -> f64 {
        let total_l = self.total_thickness_m();
        let num: f64 = self
            .layers
            .iter()
            .map(|l| l.thickness_m * l.permeability.k_xx())
            .sum();
        num / total_l
    }

    /// Exact normal-to-bedding harmonic-mean effective permeability `k_ser` `[m^2]`.
    #[must_use]
    pub fn effective_series_permeability_m2(&self) -> f64 {
        let total_l = self.total_thickness_m();
        let denom: f64 = self
            .layers
            .iter()
            .map(|l| l.thickness_m / l.permeability.k_yy())
            .sum();
        total_l / denom
    }

    /// Solve exact series normal flow and interface pressures between `p_left_pa` and `p_right_pa`.
    pub fn solve_series_normal_flow(
        &self,
        p_left_pa: f64,
        p_right_pa: f64,
        viscosity_pa_s: f64,
        cx: &Cx<'_>,
    ) -> Result<LayeredDarcyReceipt, PorousError> {
        cx.checkpoint().map_err(PorousError::Cancelled)?;
        let mu = check_pos("viscosity_pa_s", viscosity_pa_s)?;
        if !(p_left_pa.is_finite() && p_right_pa.is_finite()) {
            return Err(PorousError::InvalidConfig {
                parameter: "boundary_pressures_pa",
                reason: "pressures must be finite",
            });
        }
        let total_l = self.total_thickness_m();
        let k_par = self.effective_parallel_permeability_m2();
        let k_ser = self.effective_series_permeability_m2();
        let total_resistance = (mu * total_l) / k_ser;
        if !(total_resistance.is_finite() && total_resistance > 0.0) {
            return Err(PorousError::InvalidScalar {
                quantity: "total_series_resistance",
                value: total_resistance,
                reason: "series hydraulic resistance overflowed finite range",
            });
        }
        let q_n = (p_left_pa - p_right_pa) / total_resistance;
        if !q_n.is_finite() {
            return Err(PorousError::InvalidScalar {
                quantity: "normal_flux_m_s",
                value: q_n,
                reason: "series normal Darcy flux overflowed finite range",
            });
        }
        let mut interface_pressures_pa = Vec::with_capacity(self.layers.len() + 1);
        interface_pressures_pa.push(p_left_pa);
        let mut p_curr = p_left_pa;
        let mut layer_sum_diss = 0.0;
        let mut max_flux_defect = 0.0_f64;
        for layer in &self.layers {
            cx.checkpoint().map_err(PorousError::Cancelled)?;
            let r_i = mu * layer.thickness_m / layer.permeability.k_yy();
            let dp_i = q_n * r_i;
            let p_next = p_curr - dp_i;
            let q_check = (p_curr - p_next) / r_i;
            if !(r_i.is_finite() && r_i > 0.0 && p_next.is_finite() && q_check.is_finite()) {
                return Err(PorousError::InvalidScalar {
                    quantity: "layer_series_resistance",
                    value: r_i,
                    reason: "layer hydraulic resistance or pressure step overflowed finite range",
                });
            }
            max_flux_defect = max_flux_defect.max((q_check - q_n).abs());
            layer_sum_diss += q_check * (p_curr - p_next);
            interface_pressures_pa.push(p_next);
            p_curr = p_next;
        }
        let total_diss = q_n * (p_left_pa - p_right_pa);
        if !(total_diss.is_finite() && layer_sum_diss.is_finite()) {
            return Err(PorousError::InvalidScalar {
                quantity: "total_dissipation_w_m2",
                value: total_diss,
                reason: "layered Darcy dissipation overflowed finite range",
            });
        }
        Ok(LayeredDarcyReceipt {
            total_thickness_m: total_l,
            effective_parallel_k_m2: k_par,
            effective_series_k_m2: k_ser,
            normal_flux_m_s: q_n,
            interface_pressures_pa,
            max_interface_flux_defect_m_s: max_flux_defect,
            total_dissipation_w_m2: total_diss,
            layer_sum_dissipation_w_m2: layer_sum_diss,
        })
    }
}

/// Steady 1-D Brinkman porous channel specification on `y in [-H, H]` with no-slip walls.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrinkmanChannelSpec {
    /// Channel half-width `H` `[m]`.
    pub half_width_m: f64,
    /// Intrinsic permeability `k` `[m^2]`.
    pub permeability: IntrinsicPermeabilityM2,
    /// Fluid dynamic viscosity `mu` `[Pa·s]`.
    pub viscosity_pa_s: f64,
    /// Effective Brinkman viscosity `mu_eff` `[Pa·s]`.
    pub effective_viscosity_pa_s: f64,
    /// Applied axial pressure gradient `dp/dx` `[Pa/m]` (negative drives `+x` flow).
    pub pressure_gradient_pa_m: f64,
}

impl BrinkmanChannelSpec {
    /// Validate physical parameters and return screening parameter `alpha = sqrt(mu/(mu_eff k))` `[1/m]`.
    pub fn alpha_per_m(&self) -> Result<f64, PorousError> {
        check_pos("half_width_m", self.half_width_m)?;
        let mu = check_pos("viscosity_pa_s", self.viscosity_pa_s)?;
        let mu_eff = check_pos("effective_viscosity_pa_s", self.effective_viscosity_pa_s)?;
        if !self.pressure_gradient_pa_m.is_finite() {
            return Err(PorousError::InvalidScalar {
                quantity: "pressure_gradient_pa_m",
                value: self.pressure_gradient_pa_m,
                reason: "must be finite",
            });
        }
        let alpha = sqrt(mu / (mu_eff * self.permeability.value_m2()));
        check_pos("brinkman_alpha_per_m", alpha)
    }

    /// Exact closed-form Brinkman axial velocity `u(y)` `[m/s]` at transverse coordinate `y in [-H, H]`.
    pub fn exact_velocity_m_s(&self, y_m: f64) -> Result<f64, PorousError> {
        let alpha = self.alpha_per_m()?;
        if !(y_m.is_finite() && y_m.abs() <= self.half_width_m + 1.0e-15 * self.half_width_m) {
            return Err(PorousError::InvalidScalar {
                quantity: "y_m",
                value: y_m,
                reason: "coordinate must lie within [-H, H]",
            });
        }
        let y_clamped = y_m.abs().min(self.half_width_m);
        let ay = alpha * y_clamped;
        let ah = alpha * self.half_width_m;
        if ah < 1.0e-4 {
            // Stable Poiseuille-limit series expansion avoiding 0/0 cancellation:
            // u(y) = -(dp/dx) * (H^2 - y^2) / (2 mu_eff) * (1 - alpha^2 (5 H^2 - y^2) / 12 + ...)
            let h2 = self.half_width_m * self.half_width_m;
            let y2 = y_clamped * y_clamped;
            let poiseuille = -self.pressure_gradient_pa_m * (h2 - y2) / (2.0 * self.effective_viscosity_pa_s);
            let corr = 1.0 - (alpha * alpha) * (5.0 * h2 - y2) / 12.0;
            return Ok(poiseuille * corr);
        }
        // Overflow-safe ratio cosh(ay) / cosh(ah) = exp(ay - ah) * (1 + exp(-2 ay)) / (1 + exp(-2 ah)).
        let ratio = exp(ay - ah) * (1.0 + exp(-2.0 * ay)) / (1.0 + exp(-2.0 * ah));
        let u_darcy = -(self.permeability.value_m2() / self.viscosity_pa_s) * self.pressure_gradient_pa_m;
        Ok(u_darcy * (1.0 - ratio))
    }

    /// Exact closed-form volumetric discharge per unit depth `Q = integral_{-H}^{H} u(y) dy` `[m^2/s]`.
    pub fn exact_discharge_m2_s(&self) -> Result<f64, PorousError> {
        let alpha = self.alpha_per_m()?;
        let z = alpha * self.half_width_m;
        if z < 1.0e-4 {
            let h3 = self.half_width_m * self.half_width_m * self.half_width_m;
            let poiseuille_q = -(2.0 / 3.0) * h3 * self.pressure_gradient_pa_m / self.effective_viscosity_pa_s;
            return Ok(poiseuille_q * (1.0 - 0.4 * z * z));
        }
        let u_darcy = -(self.permeability.value_m2() / self.viscosity_pa_s) * self.pressure_gradient_pa_m;
        Ok(2.0 * self.half_width_m * u_darcy * (1.0 - tanh(z) / z))
    }
}

/// Receipt from the 2nd-order finite-volume 1-D Brinkman solver.
#[derive(Debug, Clone, PartialEq)]
pub struct BrinkmanSolveReceipt {
    /// Number of half-channel finite-volume cells (`y in [0, H]`).
    pub n_cells: usize,
    /// Numerical cell-centered velocities `[m/s]`.
    pub velocity_m_s: Vec<f64>,
    /// Numerical discharge per unit depth `[m^2/s]`.
    pub numerical_discharge_m2_s: f64,
    /// Exact analytical discharge per unit depth `[m^2/s]`.
    pub exact_discharge_m2_s: f64,
    /// Relative L2 velocity error against the exact closed-form Brinkman solution.
    pub relative_l2_error: f64,
    /// Relative discharge error against the exact closed-form Brinkman solution.
    pub relative_discharge_error: f64,
}

/// Solve a strictly diagonally dominant tridiagonal system `lower[i]*x[i-1] + diag[i]*x[i] + upper[i]*x[i+1] = rhs[i]`.
fn solve_tridiagonal(
    lower: &[f64],
    diag: &[f64],
    upper: &[f64],
    rhs: &[f64],
) -> Result<Vec<f64>, PorousError> {
    let n = diag.len();
    if n == 0 || lower.len() != n || upper.len() != n || rhs.len() != n {
        return Err(PorousError::InvalidConfig {
            parameter: "tridiagonal_system",
            reason: "inconsistent tridiagonal dimensions",
        });
    }
    let mut c_prime = vec![0.0; n];
    let mut d_prime = vec![0.0; n];
    let mut x = vec![0.0; n];
    if !(diag[0].is_finite() && diag[0].abs() > 1.0e-30) {
        return Err(PorousError::SolverConvergence {
            stage: "tridiagonal_thomas",
            residual: diag[0],
            tolerance: 1.0e-30,
        });
    }
    c_prime[0] = upper[0] / diag[0];
    d_prime[0] = rhs[0] / diag[0];
    for i in 1..n {
        let denom = diag[i] - lower[i] * c_prime[i - 1];
        if !(denom.is_finite() && denom.abs() > 1.0e-30) {
            return Err(PorousError::SolverConvergence {
                stage: "tridiagonal_thomas",
                residual: denom,
                tolerance: 1.0e-30,
            });
        }
        c_prime[i] = upper[i] / denom;
        d_prime[i] = (rhs[i] - lower[i] * d_prime[i - 1]) / denom;
    }
    x[n - 1] = d_prime[n - 1];
    for i in (0..(n - 1)).rev() {
        x[i] = d_prime[i] - c_prime[i] * x[i + 1];
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(PorousError::SolverConvergence {
            stage: "tridiagonal_thomas",
            residual: f64::NAN,
            tolerance: 0.0,
        });
    }
    Ok(x)
}

/// Solve steady 1-D Brinkman flow on `y in [0, H]` via 2nd-order finite volumes and
/// compare against the exact analytical closed-form solution.
pub fn solve_brinkman_channel_fv(
    spec: &BrinkmanChannelSpec,
    n_cells: usize,
    cx: &Cx<'_>,
) -> Result<BrinkmanSolveReceipt, PorousError> {
    cx.checkpoint().map_err(PorousError::Cancelled)?;
    let _ = spec.alpha_per_m()?;
    if !(4..=MAX_TRANSPORT_CELLS).contains(&n_cells) {
        return Err(PorousError::InvalidConfig {
            parameter: "n_cells",
            reason: "Brinkman finite-volume solver requires 4..=256 cells",
        });
    }
    let dy = spec.half_width_m / (n_cells as f64);
    let diff = spec.effective_viscosity_pa_s / (dy * dy);
    let drag = spec.viscosity_pa_s / spec.permeability.value_m2();
    let mut lower = vec![0.0; n_cells];
    let mut diag = vec![0.0; n_cells];
    let mut upper = vec![0.0; n_cells];
    let rhs = vec![-spec.pressure_gradient_pa_m; n_cells];

    for i in 0..n_cells {
        if i == 0 {
            // Symmetry du/dy = 0 at y = 0: flux at left face is zero.
            diag[i] = diff + drag;
            upper[i] = -diff;
        } else if i == n_cells - 1 {
            // No-slip u(H) = 0 via ghost cell u_ghost = -u_{n-1} => diffusive flux = 2 * diff * u_{n-1}.
            lower[i] = -diff;
            diag[i] = 3.0 * diff + drag;
        } else {
            lower[i] = -diff;
            diag[i] = 2.0 * diff + drag;
            upper[i] = -diff;
        }
    }
    cx.checkpoint().map_err(PorousError::Cancelled)?;
    let velocity_m_s = solve_tridiagonal(&lower, &diag, &upper, &rhs)?;
    let numerical_discharge_m2_s = 2.0 * dy * velocity_m_s.iter().sum::<f64>();
    let exact_discharge_m2_s = spec.exact_discharge_m2_s()?;
    let mut err_sq = 0.0;
    let mut ref_sq = 0.0;
    for (i, &u_num) in velocity_m_s.iter().enumerate() {
        let y = (i as f64 + 0.5) * dy;
        let u_ex = spec.exact_velocity_m_s(y)?;
        let diff_u = u_num - u_ex;
        err_sq += diff_u * diff_u;
        ref_sq += u_ex * u_ex;
    }
    let relative_l2_error = if ref_sq > 0.0 {
        sqrt(err_sq / ref_sq)
    } else {
        sqrt(err_sq)
    };
    let relative_discharge_error = if exact_discharge_m2_s.abs() > 1.0e-30 {
        (numerical_discharge_m2_s - exact_discharge_m2_s).abs() / exact_discharge_m2_s.abs()
    } else {
        (numerical_discharge_m2_s - exact_discharge_m2_s).abs()
    };
    Ok(BrinkmanSolveReceipt {
        n_cells,
        velocity_m_s,
        numerical_discharge_m2_s,
        exact_discharge_m2_s,
        relative_l2_error,
        relative_discharge_error,
    })
}

/// Knudsen gas-transport regime classification for Klinkenberg slip correction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KnudsenRegime {
    /// `Kn <= 0.001`: continuum Darcy regime (negligible wall slip).
    Continuum,
    /// `0.001 < Kn <= 0.1`: validated Klinkenberg first-order gas-slip regime.
    KlinkenbergSlip,
    /// `0.1 < Kn <= 1.0`: transitional slip-Knudsen regime (reduced authority; explicit no-claim).
    TransitionalKnudsenBlend,
}

/// Receipt returned by [`evaluate_klinkenberg_slip`].
#[derive(Debug, Clone, PartialEq)]
pub struct KlinkenbergSlipReceipt {
    /// Local pore Knudsen number `Kn = lambda / d_pore`.
    pub knudsen_number: f64,
    /// Klinkenberg apparent gas permeability `k_app = k_inf * (1 + b_k / p)` `[m^2]`.
    pub apparent_permeability_m2: f64,
    /// Dimensionless slip enhancement factor `1 + b_k / p`.
    pub slip_factor: f64,
    /// Admitted Knudsen regime.
    pub regime: KnudsenRegime,
    /// Explicit authority/no-claim boundary note.
    pub authority_note: &'static str,
}

/// Evaluate Klinkenberg gas-slip apparent permeability `k_app(p) = k_inf * (1 + b_k / p)`,
/// refusing free-molecular regimes (`Kn > 1.0`) outside continuum-slip validity.
pub fn evaluate_klinkenberg_slip(
    k_inf: IntrinsicPermeabilityM2,
    klinkenberg_b_pa: f64,
    pore_diameter_m: f64,
    mean_free_path_m: f64,
    mean_pressure_pa: f64,
) -> Result<KlinkenbergSlipReceipt, PorousError> {
    let b = check_nonneg("klinkenberg_b_pa", klinkenberg_b_pa)?;
    let d_pore = check_pos("pore_diameter_m", pore_diameter_m)?;
    let lambda = check_pos("mean_free_path_m", mean_free_path_m)?;
    let p = check_pos("mean_pressure_pa", mean_pressure_pa)?;
    let kn = lambda / d_pore;
    if kn > 1.0 {
        return Err(PorousError::InvalidScalar {
            quantity: "knudsen_number",
            value: kn,
            reason: "free-molecular regime (Kn > 1.0) refused for continuum Darcy/Klinkenberg slip",
        });
    }
    let (regime, authority_note) = if kn <= 1.0e-3 {
        (KnudsenRegime::Continuum, "ContinuumDarcyValidated")
    } else if kn <= 0.1 {
        (KnudsenRegime::KlinkenbergSlip, "KlinkenbergSlipValidated")
    } else {
        (
            KnudsenRegime::TransitionalKnudsenBlend,
            "TransitionalKnudsenReducedAuthority/NoContinuumClaim",
        )
    };
    let slip_factor = 1.0 + b / p;
    let apparent_permeability_m2 = k_inf.value_m2() * slip_factor;
    check_pos("apparent_permeability_m2", apparent_permeability_m2)?;
    Ok(KlinkenbergSlipReceipt {
        knudsen_number: kn,
        apparent_permeability_m2,
        slip_factor,
        regime,
        authority_note,
    })
}

// ============================================================================
// Section 3: Multicomponent Maxwell-Stefan & Fick Diffusion (PO-11)
// ============================================================================

/// Declared velocity reference frame for multicomponent diffusion (PO-11).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiffusionReferenceFrame {
    /// Barycentric mass-average frame (`sum_i j_i^B = 0` `[kg/(m^2·s)]`).
    BarycentricMass,
    /// Molar-average frame (`sum_i J_i^M = 0` `[mol/(m^2·s)]`).
    MolarAverage,
}

/// Optional Onsager-reciprocal Soret-Dufour thermal-diffusion coupling on the
/// `(N_s - 1)` independent diffusion fluxes.
#[derive(Debug, Clone, PartialEq)]
pub struct SoretDufourCoupling {
    /// Fourier thermal conductivity `lambda` `[W/(m·K)]` (`L_qq = lambda * T^2 > 0` for `X_q = -grad(T)/T^2`).
    pub thermal_conductivity_w_m_k: f64,
    /// Logarithmic temperature gradient `grad(ln T)` `[1/m]`.
    pub grad_ln_temperature_per_m: f64,
    /// Thermal-to-mass Onsager off-diagonal vector `L_{q,k}` (`len == N_s - 1`).
    pub l_q_species: Vec<f64>,
    /// Mass-to-thermal Onsager off-diagonal vector `L_{k,q}` (`len == N_s - 1`);
    /// refused unless `|L_{q,k} - L_{k,q}| <= 1e-12 * scale` (Onsager reciprocity).
    pub l_species_q: Vec<f64>,
}

/// Multicomponent Maxwell-Stefan / Fick diffusion evaluation specification (PO-11).
#[derive(Debug, Clone, PartialEq)]
pub struct MaxwellStefanSpec {
    /// Declared reference frame (`BarycentricMass` or `MolarAverage`).
    pub frame: DiffusionReferenceFrame,
    /// Mixture temperature `T` `[K]`.
    pub temperature_k: f64,
    /// Total molar concentration `c` `[mol/m^3]`.
    pub total_molar_concentration_mol_m3: f64,
    /// Species molar masses `M_i` `[kg/mol]` (`2..=MAX_MS_SPECIES`).
    pub molar_masses_kg_mol: Vec<f64>,
    /// Strictly positive species mole fractions `x_i > 0` summing to `1.0`.
    pub mole_fractions: Vec<f64>,
    /// Symmetric positive `N_s x N_s` binary Maxwell-Stefan diffusivities `D_{ij} = D_{ji} > 0` `[m^2/s]`.
    pub binary_diffusivities_m2_s: Vec<Vec<f64>>,
    /// Chemical-potential driving forces `d_i = (x_i / (R T)) grad_T mu_i` `[1/m]`,
    /// validated against Gibbs-Duhem `sum_i d_i == 0`.
    pub driving_forces_per_m: Vec<f64>,
    /// Optional Onsager-reciprocal Soret-Dufour thermal-diffusion coupling.
    pub soret_dufour: Option<SoretDufourCoupling>,
}

/// Receipt from [`solve_maxwell_stefan`] carrying frame-specific zero-sum fluxes,
/// reduced `(N_s - 1) x (N_s - 1)` Onsager resistance/mobility matrices, exact
/// Cholesky PSD proof, and Second-Law entropy production.
#[derive(Debug, Clone, PartialEq)]
pub struct MaxwellStefanReceipt {
    /// Declared reference frame used for the reported diffusion fluxes.
    pub frame: DiffusionReferenceFrame,
    /// Diffusion velocities relative to the declared reference frame `[m/s]`.
    pub diffusion_velocities_m_s: Vec<f64>,
    /// Frame-consistent diffusion fluxes (`[kg/(m^2·s)]` for barycentric, `[mol/(m^2·s)]` for molar).
    pub frame_fluxes: Vec<f64>,
    /// Exact molar diffusion fluxes `J_i^M` `[mol/(m^2·s)]` (`sum_i J_i^M == 0`).
    pub molar_fluxes_mol_m2_s: Vec<f64>,
    /// Exact barycentric mass diffusion fluxes `j_i^B` `[kg/(m^2·s)]` (`sum_i j_i^B == 0`).
    pub mass_fluxes_kg_m2_s: Vec<f64>,
    /// Residual of the zero-sum flux constraint `|sum_i frame_fluxes[i]|`.
    pub zero_sum_flux_residual: f64,
    /// Residual of the Gibbs-Duhem driving-force closure `|sum_i d_i|`.
    pub gibbs_duhem_residual_per_m: f64,
    /// Reduced `(N_s - 1) x (N_s - 1)` symmetric positive-definite Onsager resistance matrix `R_red`.
    pub reduced_resistance_matrix: Vec<Vec<f64>>,
    /// Reduced `(N_s - 1) x (N_s - 1)` symmetric positive-definite Onsager mobility matrix `L_red = R_red^-1`.
    pub reduced_mobility_matrix: Vec<Vec<f64>>,
    /// Maximum relative symmetry asymmetry `max |R_red[i][j] - R_red[j][i]| / max(|R_red|, 1)`.
    pub reduced_symmetry_defect: f64,
    /// Minimum Cholesky diagonal pivot of `R_red` (`> 0` proves strict PSD on the `(N_s - 1)` subspace).
    pub min_subspace_cholesky_pivot: f64,
    /// Minimum Cholesky diagonal pivot of the augmented Soret-Dufour Onsager matrix (if active).
    pub min_soret_dufour_cholesky_pivot: Option<f64>,
    /// Coupled Fourier + Dufour heat flux `q` `[W/m^2]` (0 when Soret-Dufour is absent).
    pub heat_flux_w_m2: f64,
    /// Isothermal multicomponent diffusion entropy production rate `sigma_diff >= 0` `[W/(m^3·K)]`.
    pub diffusion_entropy_production_w_m3_k: f64,
    /// Total (diffusion + Soret-Dufour thermal) entropy production rate `sigma_tot >= 0` `[W/(m^3·K)]`.
    pub total_entropy_production_w_m3_k: f64,
}

/// Exact Cholesky factorization `A = L L^T` for a symmetric matrix `A` (`n x n`).
/// Returns `(L, min_pivot)` or refuses if non-SPD.
fn cholesky_spd(a: &[Vec<f64>], stage: &'static str) -> Result<(Vec<Vec<f64>>, f64), PorousError> {
    let n = a.len();
    let mut l = vec![vec![0.0; n]; n];
    let mut min_pivot = f64::INFINITY;
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i][j];
            for k in 0..j {
                sum -= l[i][k] * l[j][k];
            }
            if i == j {
                if !(sum.is_finite() && sum > 1.0e-30) {
                    return Err(PorousError::SolverConvergence {
                        stage,
                        residual: sum,
                        tolerance: 1.0e-30,
                    });
                }
                let diag = sqrt(sum);
                l[i][i] = diag;
                if diag < min_pivot {
                    min_pivot = diag;
                }
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    Ok((l, min_pivot))
}

/// Solve `L L^T x = b` given lower-triangular Cholesky factor `L`.
fn cholesky_solve(l: &[Vec<f64>], b: &[f64]) -> Result<Vec<f64>, PorousError> {
    let n = l.len();
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i][k] * y[k];
        }
        y[i] = s / l[i][i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for k in (i + 1)..n {
            s -= l[k][i] * x[k];
        }
        x[i] = s / l[i][i];
        if !x[i].is_finite() {
            return Err(PorousError::SolverConvergence {
                stage: "cholesky_solve",
                residual: f64::NAN,
                tolerance: 0.0,
            });
        }
    }
    Ok(x)
}

/// Compute chemical-potential driving forces `d_i = sum_j Gamma_{ij} grad(x_j)` `[1/m]` from a
/// non-ideal thermodynamic factor matrix `Gamma` and mole-fraction gradients `grad_x` (`sum grad_x == 0`),
/// verifying Gibbs-Duhem closure.
pub fn driving_forces_from_thermodynamic_factor(
    gamma: &[Vec<f64>],
    grad_x_per_m: &[f64],
) -> Result<Vec<f64>, PorousError> {
    let n = grad_x_per_m.len();
    if !(2..=MAX_MS_SPECIES).contains(&n) || gamma.len() != n || gamma.iter().any(|r| r.len() != n) {
        return Err(PorousError::InvalidConfig {
            parameter: "thermodynamic_factor",
            reason: "Gamma matrix must be square with 2..=6 species",
        });
    }
    let sum_gx: f64 = grad_x_per_m.iter().copied().sum();
    let gx_scale = grad_x_per_m
        .iter()
        .map(|v| v.abs())
        .fold(1.0_f64, f64::max);
    if !sum_gx.is_finite() || sum_gx.abs() > 1.0e-10 * gx_scale {
        return Err(PorousError::InvalidScalar {
            quantity: "sum_grad_x_per_m",
            value: sum_gx,
            reason: "mole-fraction gradients must sum to zero",
        });
    }
    let mut d = vec![0.0; n];
    for i in 0..n {
        let mut acc = 0.0;
        for j in 0..n {
            if !(gamma[i][j].is_finite() && grad_x_per_m[j].is_finite()) {
                return Err(PorousError::InvalidConfig {
                    parameter: "thermodynamic_factor",
                    reason: "non-finite Gamma or grad_x entry",
                });
            }
            acc += gamma[i][j] * grad_x_per_m[j];
        }
        d[i] = acc;
    }
    let gd_res: f64 = d.iter().copied().sum();
    let d_scale = d.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
    if gd_res.abs() > 1.0e-10 * d_scale {
        return Err(PorousError::InvalidScalar {
            quantity: "gibbs_duhem_residual_per_m",
            value: gd_res,
            reason: "thermodynamic factor Gamma violated Gibbs-Duhem closure sum_i d_i == 0",
        });
    }
    Ok(d)
}

/// Solve the multicomponent Maxwell-Stefan / Fick system in the declared reference frame,
/// proving strict positive-definiteness of the `(N_s - 1)` Onsager resistance/mobility
/// operator via exact Cholesky factorization (PO-11).
pub fn solve_maxwell_stefan(
    spec: &MaxwellStefanSpec,
    cx: &Cx<'_>,
) -> Result<MaxwellStefanReceipt, PorousError> {
    cx.checkpoint().map_err(PorousError::Cancelled)?;
    let n = spec.mole_fractions.len();
    if !(2..=MAX_MS_SPECIES).contains(&n) {
        return Err(PorousError::InvalidConfig {
            parameter: "species_count",
            reason: "Maxwell-Stefan solver requires 2..=6 species",
        });
    }
    if spec.molar_masses_kg_mol.len() != n
        || spec.driving_forces_per_m.len() != n
        || spec.binary_diffusivities_m2_s.len() != n
        || spec.binary_diffusivities_m2_s.iter().any(|r| r.len() != n)
    {
        return Err(PorousError::InvalidConfig {
            parameter: "maxwell_stefan_dims",
            reason: "all species arrays and binary diffusivity matrix must have matching size N_s",
        });
    }
    let temp_k = check_pos("temperature_k", spec.temperature_k)?;
    let c_tot = check_pos(
        "total_molar_concentration_mol_m3",
        spec.total_molar_concentration_mol_m3,
    )?;

    let mut x_sum = 0.0;
    let mut m_mix = 0.0;
    for i in 0..n {
        let xi = check_pos("mole_fraction", spec.mole_fractions[i])?;
        let mi = check_pos("molar_mass_kg_mol", spec.molar_masses_kg_mol[i])?;
        if !spec.driving_forces_per_m[i].is_finite() {
            return Err(PorousError::InvalidScalar {
                quantity: "driving_force_per_m",
                value: spec.driving_forces_per_m[i],
                reason: "must be finite",
            });
        }
        x_sum += xi;
        m_mix += xi * mi;
    }
    if (x_sum - 1.0).abs() > 1.0e-10 {
        return Err(PorousError::InvalidScalar {
            quantity: "mole_fraction_sum",
            value: x_sum,
            reason: "mole fractions must sum to 1.0 within 1e-10",
        });
    }

    // Explicit Gibbs-Duhem validation: sum_i d_i == 0.
    let gd_sum: f64 = spec.driving_forces_per_m.iter().copied().sum();
    let d_scale = spec
        .driving_forces_per_m
        .iter()
        .map(|v| v.abs())
        .fold(1.0_f64, f64::max);
    if gd_sum.abs() > 1.0e-10 * d_scale {
        return Err(PorousError::InvalidScalar {
            quantity: "gibbs_duhem_residual_per_m",
            value: gd_sum,
            reason: "driving forces violate Gibbs-Duhem closure sum_i d_i == 0",
        });
    }

    // Validate symmetric positive binary Maxwell-Stefan diffusivities D_ij = D_ji > 0.
    let mut m_lap = vec![vec![0.0; n]; n];
    for i in 0..n {
        if !spec.binary_diffusivities_m2_s[i][i].is_finite() {
            return Err(PorousError::InvalidScalar {
                quantity: "binary_diffusivity_diag_m2_s",
                value: spec.binary_diffusivities_m2_s[i][i],
                reason: "diagonal binary diffusivity slot must be finite",
            });
        }
        for j in (i + 1)..n {
            let dij = check_pos("binary_diffusivity_m2_s", spec.binary_diffusivities_m2_s[i][j])?;
            let dji = check_pos("binary_diffusivity_m2_s", spec.binary_diffusivities_m2_s[j][i])?;
            if (dij - dji).abs() > 1.0e-12 * dij.max(dji) {
                return Err(PorousError::InvalidConfig {
                    parameter: "binary_diffusivities_m2_s",
                    reason: "Maxwell-Stefan binary diffusivity matrix must be symmetric (D_ij == D_ji)",
                });
            }
            let w_ij = (spec.mole_fractions[i] * spec.mole_fractions[j]) / dij;
            m_lap[i][j] = -w_ij;
            m_lap[j][i] = -w_ij;
            m_lap[i][i] += w_ij;
            m_lap[j][j] += w_ij;
        }
    }

    // Construct lifting matrix P (n x (n - 1)) mapping independent frame fluxes J_ind -> u.
    let m = n - 1;
    let mut p_lift = vec![vec![0.0; m]; n];
    for k in 0..m {
        match spec.frame {
            DiffusionReferenceFrame::MolarAverage => {
                p_lift[k][k] = 1.0 / (c_tot * spec.mole_fractions[k]);
                p_lift[n - 1][k] = -1.0 / (c_tot * spec.mole_fractions[n - 1]);
            }
            DiffusionReferenceFrame::BarycentricMass => {
                p_lift[k][k] = 1.0 / (c_tot * spec.mole_fractions[k] * spec.molar_masses_kg_mol[k]);
                p_lift[n - 1][k] =
                    -1.0 / (c_tot * spec.mole_fractions[n - 1] * spec.molar_masses_kg_mol[n - 1]);
            }
        }
    }

    // Reduced Onsager resistance matrix R_red = c * R * P^T * M * P on the (N_s - 1) subspace.
    let cr = c_tot * UNIVERSAL_GAS_CONSTANT_J_MOL_K;
    let mut mp = vec![vec![0.0; m]; n];
    for i in 0..n {
        for col in 0..m {
            let mut s = 0.0;
            for r in 0..n {
                s += m_lap[i][r] * p_lift[r][col];
            }
            mp[i][col] = s;
        }
    }
    let mut r_red = vec![vec![0.0; m]; m];
    for a in 0..m {
        for b in 0..m {
            let mut s = 0.0;
            for i in 0..n {
                s += p_lift[i][a] * mp[i][b];
            }
            r_red[a][b] = cr * s;
        }
    }
    let mut max_abs_r = 1.0_f64;
    for row in &r_red {
        for &v in row {
            max_abs_r = max_abs_r.max(v.abs());
        }
    }
    let mut sym_defect = 0.0_f64;
    for a in 0..m {
        for b in (a + 1)..m {
            let diff = (r_red[a][b] - r_red[b][a]).abs() / max_abs_r;
            sym_defect = sym_defect.max(diff);
            let avg = 0.5 * (r_red[a][b] + r_red[b][a]);
            r_red[a][b] = avg;
            r_red[b][a] = avg;
        }
    }

    // Prove strict positive definiteness on the (N_s - 1) subspace via Cholesky.
    cx.checkpoint().map_err(PorousError::Cancelled)?;
    let (chol_r, min_subspace_cholesky_pivot) = cholesky_spd(&r_red, "maxwell_stefan_r_red_psd")?;

    // Compute exact inverse L_red = R_red^-1 (symmetric positive-definite Onsager mobility).
    let mut l_red = vec![vec![0.0; m]; m];
    for col in 0..m {
        let mut e = vec![0.0; m];
        e[col] = 1.0;
        let inv_col = cholesky_solve(&chol_r, &e)?;
        for row in 0..m {
            l_red[row][col] = inv_col[row];
        }
    }
    for a in 0..m {
        for b in (a + 1)..m {
            let avg = 0.5 * (l_red[a][b] + l_red[b][a]);
            l_red[a][b] = avg;
            l_red[b][a] = avg;
        }
    }

    // Reduced thermodynamic driving force X_ind = -c * R * P^T * d.
    let mut x_ind = vec![0.0; m];
    for a in 0..m {
        let mut s = 0.0;
        for i in 0..n {
            s += p_lift[i][a] * spec.driving_forces_per_m[i];
        }
        x_ind[a] = -cr * s;
    }

    // Solve isothermal independent fluxes J_ind_iso = L_red * X_ind.
    let mut j_ind = cholesky_solve(&chol_r, &x_ind)?;
    let mut sigma_diff = 0.0;
    for a in 0..m {
        sigma_diff += x_ind[a] * j_ind[a];
    }

    // Optional Soret-Dufour Onsager reciprocal coupling on augmented N_s x N_s matrix.
    let mut heat_flux_w_m2 = 0.0;
    let mut sigma_tot = sigma_diff;
    let mut min_soret_pivot = None;
    if let Some(sd) = &spec.soret_dufour {
        let lam = check_pos("thermal_conductivity_w_m_k", sd.thermal_conductivity_w_m_k)?;
        if !sd.grad_ln_temperature_per_m.is_finite() {
            return Err(PorousError::InvalidScalar {
                quantity: "grad_ln_temperature_per_m",
                value: sd.grad_ln_temperature_per_m,
                reason: "must be finite",
            });
        }
        if sd.l_q_species.len() != m || sd.l_species_q.len() != m {
            return Err(PorousError::InvalidConfig {
                parameter: "soret_dufour",
                reason: "Soret-Dufour vectors must have length N_s - 1",
            });
        }
        for k in 0..m {
            let lq = sd.l_q_species[k];
            let lk = sd.l_species_q[k];
            if !(lq.is_finite() && lk.is_finite()) {
                return Err(PorousError::InvalidConfig {
                    parameter: "soret_dufour",
                    reason: "Soret-Dufour coefficients must be finite",
                });
            }
            let scale = lq.abs().max(lk.abs()).max(1.0);
            if (lq - lk).abs() > 1.0e-12 * scale {
                return Err(PorousError::InvalidConfig {
                    parameter: "soret_dufour_onsager_reciprocity",
                    reason: "Soret-Dufour coupling violates Onsager reciprocity L_qk == L_kq",
                });
            }
        }
        // Thermal conjugate force X_q = -grad(T) / T^2 = -grad(ln T) / T [1/(m*K)];
        // Fourier diagonal L_qq = lambda * T^2 [W*K/m] gives q = L_qq * X_q = -lambda * grad(T) [W/m^2]
        // and entropy production sigma_q = X_q * q = lambda * (grad(T)/T)^2 [W/(m^3*K)].
        let l_qq = lam * temp_k * temp_k;
        let x_q = -sd.grad_ln_temperature_per_m / temp_k;
        let mut l_aug = vec![vec![0.0; n]; n];
        l_aug[0][0] = l_qq;
        let mut l_q_sym = vec![0.0; m];
        for a in 0..m {
            let l_sym = 0.5 * (sd.l_q_species[a] + sd.l_species_q[a]);
            l_q_sym[a] = l_sym;
            l_aug[0][a + 1] = l_sym;
            l_aug[a + 1][0] = l_sym;
            for b in 0..m {
                l_aug[a + 1][b + 1] = l_red[a][b];
            }
        }
        let (_, aug_min_pivot) = cholesky_spd(&l_aug, "soret_dufour_augmented_onsager_psd")?;
        min_soret_pivot = Some(aug_min_pivot);
        let mut q = l_qq * x_q;
        for a in 0..m {
            q += l_q_sym[a] * x_ind[a];
            j_ind[a] += l_q_sym[a] * x_q;
        }
        heat_flux_w_m2 = q;
        let mut total_s = x_q * q;
        for a in 0..m {
            total_s += x_ind[a] * j_ind[a];
        }
        sigma_tot = total_s;
    }

    // Reconstruct full N_s fluxes and both molar and barycentric representations.
    let mut frame_fluxes = vec![0.0; n];
    let mut ind_sum = 0.0;
    for a in 0..m {
        frame_fluxes[a] = j_ind[a];
        ind_sum += j_ind[a];
    }
    frame_fluxes[n - 1] = -ind_sum;
    let zero_sum_flux_residual = frame_fluxes.iter().copied().sum::<f64>().abs();

    let mut diffusion_velocities_m_s = vec![0.0; n];
    for i in 0..n {
        let mut u_i = 0.0;
        for a in 0..m {
            u_i += p_lift[i][a] * j_ind[a];
        }
        diffusion_velocities_m_s[i] = u_i;
    }

    // Convert cleanly between MolarAverage and BarycentricMass frames.
    let mut molar_fluxes_mol_m2_s = vec![0.0; n];
    let mut mass_fluxes_kg_m2_s = vec![0.0; n];
    match spec.frame {
        DiffusionReferenceFrame::MolarAverage => {
            molar_fluxes_mol_m2_s.clone_from(&frame_fluxes);
            let mut v_bary_rel_molar = 0.0;
            for i in 0..n {
                let w_i = (spec.mole_fractions[i] * spec.molar_masses_kg_mol[i]) / m_mix;
                v_bary_rel_molar += w_i * diffusion_velocities_m_s[i];
            }
            for i in 0..n {
                let u_bary = diffusion_velocities_m_s[i] - v_bary_rel_molar;
                mass_fluxes_kg_m2_s[i] =
                    c_tot * spec.mole_fractions[i] * spec.molar_masses_kg_mol[i] * u_bary;
            }
        }
        DiffusionReferenceFrame::BarycentricMass => {
            mass_fluxes_kg_m2_s.clone_from(&frame_fluxes);
            let mut v_molar_rel_bary = 0.0;
            for i in 0..n {
                v_molar_rel_bary += spec.mole_fractions[i] * diffusion_velocities_m_s[i];
            }
            v_molar_rel_bary /= x_sum;
            for i in 0..n {
                let u_molar = diffusion_velocities_m_s[i] - v_molar_rel_bary;
                molar_fluxes_mol_m2_s[i] = c_tot * spec.mole_fractions[i] * u_molar;
            }
        }
    }

    if !(sigma_diff.is_finite()
        && sigma_tot.is_finite()
        && sigma_diff >= -1.0e-24
        && sigma_tot >= -1.0e-24)
    {
        return Err(PorousError::InvalidScalar {
            quantity: "entropy_production_w_m3_k",
            value: sigma_tot,
            reason: "negative or non-finite multicomponent entropy production",
        });
    }

    Ok(MaxwellStefanReceipt {
        frame: spec.frame,
        diffusion_velocities_m_s,
        frame_fluxes,
        molar_fluxes_mol_m2_s,
        mass_fluxes_kg_m2_s,
        zero_sum_flux_residual,
        gibbs_duhem_residual_per_m: gd_sum.abs(),
        reduced_resistance_matrix: r_red,
        reduced_mobility_matrix: l_red,
        reduced_symmetry_defect: sym_defect,
        min_subspace_cholesky_pivot,
        min_soret_dufour_cholesky_pivot: min_soret_pivot,
        heat_flux_w_m2,
        diffusion_entropy_production_w_m3_k: sigma_diff.max(0.0),
        total_entropy_production_w_m3_k: sigma_tot.max(0.0),
    })
}

// ============================================================================
// Section 4: Solution-Diffusion Membrane Breakthrough Deck
// ============================================================================

/// Single permeating species specification inside [`MembraneBreakthroughSpec`].
#[derive(Debug, Clone, PartialEq)]
pub struct MembraneSpeciesSpec {
    /// Species identifier (e.g. `"H2"`, `"CO2"`).
    pub name: String,
    /// Molar mass `[kg/mol]`.
    pub molar_mass_kg_mol: f64,
    /// Dilute-limit Fickian diffusivity `D_0` `[m^2/s]`.
    pub base_diffusivity_m2_s: f64,
    /// Concentration-dependent sorption-swelling exponent `gamma >= 0` `[m^3/mol]`
    /// (`D(c) = D_0 * exp(gamma * c)`).
    pub swelling_exponent_m3_mol: f64,
    /// Henry solubility coefficient `S` `[mol/(m^3·Pa)]` (`c_eq = S * p`).
    pub henry_solubility_mol_m3_pa: f64,
    /// Optional finite feed-side interface mass-transfer conductance `k_feed` `[mol/(m^2·s·Pa)]`
    /// (`None` = zero interface resistance / exact Dirichlet equilibrium `c = S * p_feed`).
    pub feed_interface_conductance_mol_m2_s_pa: Option<f64>,
    /// Optional finite permeate-side interface mass-transfer conductance `k_perm` `[mol/(m^2·s·Pa)]`
    /// (`None` = zero interface resistance / exact Dirichlet equilibrium `c = S * p_perm`).
    pub permeate_interface_conductance_mol_m2_s_pa: Option<f64>,
}

/// Transient 1-D solution-diffusion membrane breakthrough simulation specification.
#[derive(Debug, Clone, PartialEq)]
pub struct MembraneBreakthroughSpec {
    /// Active membrane thickness `delta` `[m]`.
    pub thickness_m: f64,
    /// Active membrane area `A` `[m^2]`.
    pub area_m2: f64,
    /// Number of interior finite-volume cells (`4..=256`).
    pub n_cells: usize,
    /// Permeating species (`1..=6`).
    pub species: Vec<MembraneSpeciesSpec>,
    /// Upstream feed partial pressures `[Pa]` (one per species).
    pub feed_partial_pressures_pa: Vec<f64>,
    /// Downstream permeate partial pressures `[Pa]` (one per species).
    pub permeate_partial_pressures_pa: Vec<f64>,
    /// Fixed time step `dt` `[s]`.
    pub dt_s: f64,
    /// Number of time steps (`1..=50_000`).
    pub n_steps: usize,
}

/// Per-species breakthrough and conservation summary from [`simulate_membrane_breakthrough`].
#[derive(Debug, Clone, PartialEq)]
pub struct MembraneSpeciesReceipt {
    /// Species identifier.
    pub name: String,
    /// Cumulative moles entering from feed `[mol]`.
    pub feed_uptake_mol: f64,
    /// Final stored molar inventory inside the membrane `[mol]`.
    pub final_inventory_mol: f64,
    /// Cumulative moles exiting to permeate `[mol]`.
    pub cumulative_permeate_mol: f64,
    /// Direct species molar balance defect `|init_inventory + feed_uptake - final_inventory - cumulative_permeate|` `[mol]`.
    pub molar_balance_defect_mol: f64,
    /// Final permeate molar flux `J_perm(t_end)` `[mol/(m^2·s)]`.
    pub final_permeate_flux_mol_m2_s: f64,
    /// Exact steady-state dilute-limit series-resistance flux `[mol/(m^2·s)]`.
    pub analytic_dilute_steady_flux_mol_m2_s: f64,
    /// Extracted Daynes-Barrer time lag `t_end - (Q_perm / A) / J_perm(t_end)` `[s]`.
    pub observed_time_lag_s: f64,
    /// Analytical constant-`D`, zero-interface-resistance Daynes-Barrer time lag `delta^2 / (6 D_0)` `[s]`.
    pub analytic_daynes_barrer_lag_s: f64,
}

/// Full receipt from [`simulate_membrane_breakthrough`].
#[derive(Debug, Clone, PartialEq)]
pub struct MembraneBreakthroughReceipt {
    /// Final simulation time `t_end = dt * n_steps` `[s]`.
    pub final_time_s: f64,
    /// Per-species breakthrough and conservation receipts.
    pub species_receipts: Vec<MembraneSpeciesReceipt>,
    /// Total mass balance defect summed across all species `[kg]`.
    pub total_mass_balance_defect_kg: f64,
}

/// Simulate transient 1-D solution-diffusion membrane breakthrough with optional
/// concentration-dependent sorption swelling and feed/permeate interface resistances,
/// enforcing exact direct species and mass balance at every step.
pub fn simulate_membrane_breakthrough(
    spec: &MembraneBreakthroughSpec,
    cx: &Cx<'_>,
) -> Result<MembraneBreakthroughReceipt, PorousError> {
    cx.checkpoint().map_err(PorousError::Cancelled)?;
    let delta = check_pos("thickness_m", spec.thickness_m)?;
    let area = check_pos("area_m2", spec.area_m2)?;
    let dt = check_pos("dt_s", spec.dt_s)?;
    if !(4..=MAX_TRANSPORT_CELLS).contains(&spec.n_cells) {
        return Err(PorousError::InvalidConfig {
            parameter: "n_cells",
            reason: "membrane solver requires 4..=256 cells",
        });
    }
    if !(1..=MAX_TRANSPORT_STEPS).contains(&spec.n_steps) {
        return Err(PorousError::InvalidConfig {
            parameter: "n_steps",
            reason: "membrane solver requires 1..=50000 steps",
        });
    }
    let ns = spec.species.len();
    if !(1..=MAX_MS_SPECIES).contains(&ns)
        || spec.feed_partial_pressures_pa.len() != ns
        || spec.permeate_partial_pressures_pa.len() != ns
    {
        return Err(PorousError::InvalidConfig {
            parameter: "species",
            reason: "membrane solver requires 1..=6 species with matching feed/permeate pressure vectors",
        });
    }

    let dx = delta / (spec.n_cells as f64);
    let n = spec.n_cells;
    let mut species_receipts = Vec::with_capacity(ns);
    let mut total_mass_balance_defect_kg = 0.0;

    for s_idx in 0..ns {
        cx.checkpoint().map_err(PorousError::Cancelled)?;
        let sp = &spec.species[s_idx];
        check_nonempty_str("species.name", &sp.name)?;
        let molar_mass = check_pos("species.molar_mass_kg_mol", sp.molar_mass_kg_mol)?;
        let d0 = check_pos("species.base_diffusivity_m2_s", sp.base_diffusivity_m2_s)?;
        let gamma = check_nonneg("species.swelling_exponent_m3_mol", sp.swelling_exponent_m3_mol)?;
        let sol = check_pos(
            "species.henry_solubility_mol_m3_pa",
            sp.henry_solubility_mol_m3_pa,
        )?;
        let p_feed = check_nonneg("feed_partial_pressure_pa", spec.feed_partial_pressures_pa[s_idx])?;
        let p_perm = check_nonneg(
            "permeate_partial_pressure_pa",
            spec.permeate_partial_pressures_pa[s_idx],
        )?;
        let k_feed = match sp.feed_interface_conductance_mol_m2_s_pa {
            Some(k) => Some(check_pos("feed_interface_conductance_mol_m2_s_pa", k)?),
            None => None,
        };
        let k_perm = match sp.permeate_interface_conductance_mol_m2_s_pa {
            Some(k) => Some(check_pos("permeate_interface_conductance_mol_m2_s_pa", k)?),
            None => None,
        };

        let c_feed_eq = sol * p_feed;
        let c_perm_eq = sol * p_perm;
        let mut c = vec![c_perm_eq; n];
        let init_inv_mol = area * dx * c.iter().sum::<f64>();
        let mut cum_feed_mol = 0.0;
        let mut cum_perm_mol = 0.0;
        let mut last_perm_flux = 0.0;

        let diff_at = |conc: f64| -> Result<f64, PorousError> {
            let arg = gamma * conc.max(0.0);
            if !(arg.is_finite() && arg <= 40.0) {
                return Err(PorousError::InvalidScalar {
                    quantity: "swelling_exponent_product",
                    value: arg,
                    reason: "exponential swelling factor gamma * c exceeded safe validity bound 40.0",
                });
            }
            let val = d0 * exp(arg);
            if val.is_finite() && val > 0.0 {
                Ok(val)
            } else {
                Err(PorousError::InvalidScalar {
                    quantity: "swelling_diffusivity_m2_s",
                    value: val,
                    reason: "overflowed",
                })
            }
        };

        // Conservative backward-Euler finite-volume steps with exact telescoping fluxes.
        let mut lower = vec![0.0; n];
        let mut diag = vec![0.0; n];
        let mut upper = vec![0.0; n];
        let mut rhs = vec![0.0; n];
        let mut d_face = vec![0.0; n.saturating_sub(1)];

        for step in 0..spec.n_steps {
            if step % 64 == 0 {
                cx.checkpoint().map_err(PorousError::Cancelled)?;
            }
            // Picard update for concentration-dependent swelling D(c) (1 iter when gamma == 0).
            let max_picard = if gamma == 0.0 { 1 } else { 24 };
            let mut c_next = c.clone();
            let mut g_feed = 0.0;
            let mut g_perm = 0.0;
            let mut converged = gamma == 0.0;
            let mut last_delta = 0.0_f64;
            let tol = 1.0e-12 * c_feed_eq.max(c_perm_eq).max(1.0);
            for _iter in 0..max_picard {
                for f in 0..(n - 1) {
                    let c_mid = 0.5 * (c_next[f] + c_next[f + 1]);
                    d_face[f] = diff_at(c_mid)?;
                }
                let d_left = diff_at(0.5 * (c_feed_eq + c_next[0]))?;
                let d_right = diff_at(0.5 * (c_perm_eq + c_next[n - 1]))?;

                // Effective Robin boundary conductance g [m/s] such that
                // J_feed = g_feed * (c_feed_eq - c_0), J_perm = g_perm * (c_{n-1} - c_perm_eq).
                // Note: 1 / (k_if / S) + (dx / 2) / D_boundary.
                let r_half_l = 0.5 * dx / d_left;
                g_feed = match k_feed {
                    Some(kf) => 1.0 / (r_half_l + sol / kf),
                    None => 1.0 / r_half_l,
                };
                let r_half_r = 0.5 * dx / d_right;
                g_perm = match k_perm {
                    Some(kp) => 1.0 / (r_half_r + sol / kp),
                    None => 1.0 / r_half_r,
                };

                let alpha_t = dx / dt;
                for i in 0..n {
                    let g_l = if i == 0 { g_feed } else { d_face[i - 1] / dx };
                    let g_r = if i == n - 1 { g_perm } else { d_face[i] / dx };
                    lower[i] = if i == 0 { 0.0 } else { -g_l };
                    upper[i] = if i == n - 1 { 0.0 } else { -g_r };
                    diag[i] = alpha_t + g_l + g_r;
                    let mut b_i = alpha_t * c[i];
                    if i == 0 {
                        b_i += g_feed * c_feed_eq;
                    }
                    if i == n - 1 {
                        b_i += g_perm * c_perm_eq;
                    }
                    rhs[i] = b_i;
                }
                let candidate = solve_tridiagonal(&lower, &diag, &upper, &rhs)?;
                last_delta = candidate
                    .iter()
                    .zip(c_next.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                c_next = candidate;
                if last_delta <= tol {
                    converged = true;
                    break;
                }
            }
            if !converged {
                return Err(PorousError::SolverConvergence {
                    stage: "membrane_swelling_picard",
                    residual: last_delta,
                    tolerance: tol,
                });
            }
            let j_feed = g_feed * (c_feed_eq - c_next[0]);
            let j_perm = g_perm * (c_next[n - 1] - c_perm_eq);
            cum_feed_mol += area * dt * j_feed;
            cum_perm_mol += area * dt * j_perm;
            last_perm_flux = j_perm;
            c = c_next;
        }

        let final_inv_mol = area * dx * c.iter().sum::<f64>();
        let molar_balance_defect_mol =
            ((init_inv_mol + cum_feed_mol) - (final_inv_mol + cum_perm_mol)).abs();
        total_mass_balance_defect_kg += molar_balance_defect_mol * molar_mass;

        let r_tot_pa = delta / (d0 * sol)
            + k_feed.map_or(0.0, |k| 1.0 / k)
            + k_perm.map_or(0.0, |k| 1.0 / k);
        let analytic_dilute_steady_flux_mol_m2_s = (p_feed - p_perm) / r_tot_pa;
        let final_time_s = dt * (spec.n_steps as f64);
        let observed_time_lag_s = if last_perm_flux.abs() > 1.0e-30 {
            final_time_s - (cum_perm_mol / area) / last_perm_flux
        } else {
            0.0
        };
        let analytic_daynes_barrer_lag_s = (delta * delta) / (6.0 * d0);

        species_receipts.push(MembraneSpeciesReceipt {
            name: sp.name.clone(),
            feed_uptake_mol: cum_feed_mol,
            final_inventory_mol: final_inv_mol,
            cumulative_permeate_mol: cum_perm_mol,
            molar_balance_defect_mol,
            final_permeate_flux_mol_m2_s: last_perm_flux,
            analytic_dilute_steady_flux_mol_m2_s,
            observed_time_lag_s,
            analytic_daynes_barrer_lag_s,
        });
    }

    Ok(MembraneBreakthroughReceipt {
        final_time_s: dt * (spec.n_steps as f64),
        species_receipts,
        total_mass_balance_defect_kg,
    })
}

// ============================================================================
// Section 5: Capillary & Wetting Ladder + InterfaceSystemCard + Hysteresis
// ============================================================================

/// Explicit scientific authority classification for wetting evaluations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WettingAuthority {
    /// Young-Laplace / Young-Dupré static equilibrium oracle ONLY (zero rate/hysteresis claim).
    LimitedEquilibriumOracle,
    /// Dynamic solid-liquid-gas interface system rung with hysteresis and rate dependence.
    DynamicHysteresisRateModel,
}

/// Dynamic wetting formulation rung.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DynamicWettingRung {
    /// Static pinning band `[theta_r, theta_a]` with advancing/receding threshold only.
    StaticHysteresisBand,
    /// Hydrodynamic Cox-Voinov cube-law rung: `theta_d^3 = theta_{a,r}^3 + 9 Ca ln(L/l_m)`.
    CoxVoinov,
    /// Blake-Haynes Molecular-Kinetic Theory (MKT) rung:
    /// `cos(theta_{a,r}) - cos(theta_d) = (2 k_B T / (gamma lambda^2)) asinh(U / (2 kappa_0 lambda))`.
    MolecularKinetic,
}

/// Three-phase solid-liquid-gas [`InterfaceSystemCard`] with explicit advancing/receding
/// hysteresis, roughness, contamination, and dynamic rate parameters.
///
/// Wetting is always a property of the full 3-phase SYSTEM, never a bare pair angle.
#[derive(Debug, Clone, PartialEq)]
pub struct InterfaceSystemCard {
    /// Solid substrate phase identifier (must be non-empty).
    pub solid_id: String,
    /// Liquid phase identifier (must be non-empty).
    pub liquid_id: String,
    /// Gas/vapor phase identifier (must be non-empty).
    pub gas_id: String,
    /// Liquid-vapor surface tension `gamma_lv` `[N/m]`.
    pub surface_tension_n_m: f64,
    /// Solid-gas surface free energy `gamma_sg` `[N/m]`.
    pub solid_gas_surface_energy_n_m: f64,
    /// Liquid dynamic viscosity `mu` `[Pa·s]`.
    pub liquid_viscosity_pa_s: f64,
    /// Liquid mass density `rho` `[kg/m^3]`.
    pub liquid_density_kg_m3: f64,
    /// System temperature `T` `[K]`.
    pub temperature_k: f64,
    /// Wenzel surface roughness ratio `r >= 1.0` (`1.0` = smooth).
    pub roughness_wenzel_factor: f64,
    /// Surface contamination index in `[0.0, 1.0]` (`0.0` = clean reference).
    pub contamination_index: f64,
    /// Equilibrium Young contact angle `theta_eq` `[rad]` in `(0, pi)`.
    pub equilibrium_contact_angle_rad: f64,
    /// Advancing contact angle `theta_a` `[rad]` satisfying `theta_eq <= theta_a < pi`.
    pub advancing_contact_angle_rad: f64,
    /// Receding contact angle `theta_r` `[rad]` satisfying `0 < theta_r <= theta_eq`.
    pub receding_contact_angle_rad: f64,
    /// Cox-Voinov logarithmic slip-length ratio `ln(L / l_m) > 0`.
    pub cox_voinov_ln_ratio: f64,
    /// Molecular-Kinetic Theory equilibrium jump frequency `kappa_0` `[Hz]`.
    pub mkt_kappa0_hz: f64,
    /// Molecular-Kinetic Theory jump distance `lambda` `[m]`.
    pub mkt_lambda_m: f64,
}

impl InterfaceSystemCard {
    /// Validate all three-phase identities, surface energies, hysteresis ordering, and rate parameters.
    pub fn validate(&self) -> Result<(), PorousError> {
        check_nonempty_str("interface_system:solid_id", &self.solid_id)?;
        check_nonempty_str("interface_system:liquid_id", &self.liquid_id)?;
        check_nonempty_str("interface_system:gas_id", &self.gas_id)?;
        check_pos("surface_tension_n_m", self.surface_tension_n_m)?;
        check_pos("solid_gas_surface_energy_n_m", self.solid_gas_surface_energy_n_m)?;
        check_pos("liquid_viscosity_pa_s", self.liquid_viscosity_pa_s)?;
        check_pos("liquid_density_kg_m3", self.liquid_density_kg_m3)?;
        check_pos("temperature_k", self.temperature_k)?;
        check_pos("cox_voinov_ln_ratio", self.cox_voinov_ln_ratio)?;
        check_pos("mkt_kappa0_hz", self.mkt_kappa0_hz)?;
        check_pos("mkt_lambda_m", self.mkt_lambda_m)?;
        if !(self.roughness_wenzel_factor.is_finite() && self.roughness_wenzel_factor >= 1.0) {
            return Err(PorousError::InvalidScalar {
                quantity: "roughness_wenzel_factor",
                value: self.roughness_wenzel_factor,
                reason: "Wenzel roughness factor must be >= 1.0",
            });
        }
        if !(self.contamination_index.is_finite() && (0.0..=1.0).contains(&self.contamination_index)) {
            return Err(PorousError::InvalidScalar {
                quantity: "contamination_index",
                value: self.contamination_index,
                reason: "contamination index must lie in [0, 1]",
            });
        }
        let tr = self.receding_contact_angle_rad;
        let teq = self.equilibrium_contact_angle_rad;
        let ta = self.advancing_contact_angle_rad;
        if !(tr.is_finite() && teq.is_finite() && ta.is_finite() && tr > 0.0 && tr <= teq && teq <= ta && ta < PI) {
            return Err(PorousError::InvalidConfig {
                parameter: "contact_angle_hysteresis",
                reason: "must satisfy 0 < theta_r <= theta_eq <= theta_a < pi",
            });
        }
        Ok(())
    }
}

/// Receipt from the Young-Laplace / Young-Dupré limited equilibrium oracle.
#[derive(Debug, Clone, PartialEq)]
pub struct YoungLaplaceOracleReceipt {
    /// Explicitly tagged [`WettingAuthority::LimitedEquilibriumOracle`].
    pub authority: WettingAuthority,
    /// Equilibrium capillary pressure jump `Delta_p = 2 gamma_lv cos(theta_eq) / r` `[Pa]`.
    pub capillary_pressure_pa: f64,
    /// Equilibrium Jurin capillary rise height `h_eq = Delta_p / (rho g)` `[m]`.
    pub equilibrium_rise_m: f64,
    /// Young-Dupré reversible work of adhesion `W_a = gamma_lv (1 + cos(theta_eq))` `[J/m^2]`.
    pub work_of_adhesion_j_m2: f64,
    /// Solid-liquid interfacial energy `gamma_sl = gamma_sg - gamma_lv cos(theta_eq)` `[N/m]`.
    pub solid_liquid_surface_energy_n_m: f64,
    /// Explicit no-claim notice limiting this oracle to static equilibrium.
    pub no_claim_boundary: &'static str,
}

/// Evaluate Young-Laplace capillary rise and Young-Dupré work of adhesion as a
/// explicitly scoped limited-equilibrium oracle.
pub fn evaluate_young_laplace_equilibrium(
    card: &InterfaceSystemCard,
    tube_radius_m: f64,
    gravity_m_s2: f64,
) -> Result<YoungLaplaceOracleReceipt, PorousError> {
    card.validate()?;
    let r = check_pos("tube_radius_m", tube_radius_m)?;
    let g = check_pos("gravity_m_s2", gravity_m_s2)?;
    let cos_eq = cos(card.equilibrium_contact_angle_rad);
    let dp = 2.0 * card.surface_tension_n_m * cos_eq / r;
    let h_eq = dp / (card.liquid_density_kg_m3 * g);
    let w_a = card.surface_tension_n_m * (1.0 + cos_eq);
    let gamma_sl = card.solid_gas_surface_energy_n_m - card.surface_tension_n_m * cos_eq;
    Ok(YoungLaplaceOracleReceipt {
        authority: WettingAuthority::LimitedEquilibriumOracle,
        capillary_pressure_pa: dp,
        equilibrium_rise_m: h_eq,
        work_of_adhesion_j_m2: w_a,
        solid_liquid_surface_energy_n_m: gamma_sl,
        no_claim_boundary: "LimitedEquilibriumOracleOnly/NoDynamicRateOrHysteresisClaim",
    })
}

/// Receipt from [`evaluate_dynamic_contact_angle`].
#[derive(Debug, Clone, PartialEq)]
pub struct DynamicWettingReceipt {
    /// Authority classification (`DynamicHysteresisRateModel`).
    pub authority: WettingAuthority,
    /// Dynamic wetting rung evaluated.
    pub rung: DynamicWettingRung,
    /// Contact-line capillary number `Ca = mu U / gamma_lv` (signed).
    pub capillary_number: f64,
    /// Dynamic contact angle `theta_d` `[rad]` (or equilibrium angle when pinned at `U == 0`).
    pub dynamic_contact_angle_rad: f64,
    /// Effective pinned static threshold lower bound `theta_r_eff` `[rad]`.
    pub pinned_receding_rad: f64,
    /// Effective pinned static threshold upper bound `theta_a_eff` `[rad]`.
    pub pinned_advancing_rad: f64,
    /// True when the contact line is pinned (`U == 0`) inside `[theta_r, theta_a]`.
    pub is_pinned: bool,
}

/// Deterministic `asinh(x) = ln(x + sqrt(x^2 + 1))` using [`fs_math::det`].
fn det_asinh(x: f64) -> f64 {
    if x >= 0.0 {
        ln(x + sqrt(x * x + 1.0))
    } else {
        -ln(-x + sqrt(x * x + 1.0))
    }
}

/// Evaluate dynamic contact angle with advancing/receding hysteresis, roughness,
/// contamination, and Cox-Voinov or Molecular-Kinetic rate dependence.
pub fn evaluate_dynamic_contact_angle(
    card: &InterfaceSystemCard,
    contact_line_velocity_m_s: f64,
    rung: DynamicWettingRung,
) -> Result<DynamicWettingReceipt, PorousError> {
    card.validate()?;
    if !contact_line_velocity_m_s.is_finite() {
        return Err(PorousError::InvalidScalar {
            quantity: "contact_line_velocity_m_s",
            value: contact_line_velocity_m_s,
            reason: "must be finite",
        });
    }
    // Roughness + contamination widen hysteresis symmetrically around theta_eq while staying in (0, pi).
    let half_band_adv = card.advancing_contact_angle_rad - card.equilibrium_contact_angle_rad;
    let half_band_rec = card.equilibrium_contact_angle_rad - card.receding_contact_angle_rad;
    let hyster_scale = 1.0 + 0.15 * (card.roughness_wenzel_factor - 1.0) + 0.10 * card.contamination_index;
    let upper_cap = (PI - 1.0e-4).max(card.advancing_contact_angle_rad);
    let lower_cap = 1.0e-4_f64.min(card.receding_contact_angle_rad);
    let theta_a_eff = (card.equilibrium_contact_angle_rad + half_band_adv * hyster_scale).min(upper_cap);
    let theta_r_eff = (card.equilibrium_contact_angle_rad - half_band_rec * hyster_scale).max(lower_cap);

    let ca = (card.liquid_viscosity_pa_s * contact_line_velocity_m_s) / card.surface_tension_n_m;
    if contact_line_velocity_m_s == 0.0 {
        return Ok(DynamicWettingReceipt {
            authority: WettingAuthority::DynamicHysteresisRateModel,
            rung,
            capillary_number: 0.0,
            dynamic_contact_angle_rad: card.equilibrium_contact_angle_rad,
            pinned_receding_rad: theta_r_eff,
            pinned_advancing_rad: theta_a_eff,
            is_pinned: true,
        });
    }

    let theta_ref = if contact_line_velocity_m_s > 0.0 {
        theta_a_eff
    } else {
        theta_r_eff
    };

    let theta_d = match rung {
        DynamicWettingRung::StaticHysteresisBand => theta_ref,
        DynamicWettingRung::CoxVoinov => {
            let cube = theta_ref * theta_ref * theta_ref + 9.0 * ca * card.cox_voinov_ln_ratio;
            if cube <= 0.0 {
                return Err(PorousError::InvalidScalar {
                    quantity: "cox_voinov_theta_cubed",
                    value: cube,
                    reason: "receding Landau-Levich film-entrainment instability (theta_d^3 <= 0)",
                });
            }
            let th = pow(cube, 1.0 / 3.0);
            if !(th.is_finite() && th > 0.0 && th < PI) {
                return Err(PorousError::InvalidScalar {
                    quantity: "cox_voinov_dynamic_angle_rad",
                    value: th,
                    reason: "advancing air-entrainment limit reached (theta_d >= pi)",
                });
            }
            th
        }
        DynamicWettingRung::MolecularKinetic => {
            let arg = contact_line_velocity_m_s / (2.0 * card.mkt_kappa0_hz * card.mkt_lambda_m);
            let prefactor = (2.0 * BOLTZMANN_CONSTANT_J_K * card.temperature_k)
                / (card.surface_tension_n_m * card.mkt_lambda_m * card.mkt_lambda_m);
            let cos_d = cos(theta_ref) - prefactor * det_asinh(arg);
            if !(cos_d.is_finite() && cos_d > -1.0 && cos_d < 1.0) {
                return Err(PorousError::InvalidScalar {
                    quantity: "mkt_cos_dynamic_angle",
                    value: cos_d,
                    reason: "MKT dynamic contact angle exceeded physical wetting bounds (-1, 1)",
                });
            }
            acos(cos_d)
        }
    };

    Ok(DynamicWettingReceipt {
        authority: WettingAuthority::DynamicHysteresisRateModel,
        rung,
        capillary_number: ca,
        dynamic_contact_angle_rad: theta_d,
        pinned_receding_rad: theta_r_eff,
        pinned_advancing_rad: theta_a_eff,
        is_pinned: false,
    })
}

/// Separate mass-conservation receipt for a closed capillary advance/recede cycle.
#[derive(Debug, Clone, PartialEq)]
pub struct CapillaryMassReceipt {
    /// Liquid mass drawn into the capillary during advance `[kg]`.
    pub mass_advanced_kg: f64,
    /// Liquid mass expelled from the capillary during recede `[kg]`.
    pub mass_receded_kg: f64,
    /// Closed-cycle mass defect `|mass_advanced_kg - mass_receded_kg|` `[kg]`.
    pub net_mass_defect_kg: f64,
}

/// Separate mechanical capillary PV-work receipt for a closed advance/recede cycle.
#[derive(Debug, Clone, PartialEq)]
pub struct CapillaryWorkReceipt {
    /// Capillary driving work during advance `Delta_p_adv * V_stroke` `[J]`.
    pub advance_capillary_work_j: f64,
    /// Capillary opposing work during recede `-Delta_p_rec * V_stroke` `[J]`.
    pub recede_capillary_work_j: f64,
    /// Net external mechanical work supplied over the closed cycle `[J]` (`>= 0`).
    pub net_cycle_external_work_j: f64,
}

/// Separate thermodynamic surface-free-energy receipt for a closed advance/recede cycle.
#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceFreeEnergyReceipt {
    /// Equilibrium reversible surface-free-energy change during advance `(gamma_sl - gamma_sg) * A_wall` `[J]`.
    pub advance_reversible_delta_f_j: f64,
    /// Equilibrium reversible surface-free-energy change during recede `-(gamma_sl - gamma_sg) * A_wall` `[J]`.
    pub recede_reversible_delta_f_j: f64,
    /// Closed-cycle state-function surface-free-energy closure `|advance + recede|` `[J]`.
    pub net_reversible_delta_f_defect_j: f64,
    /// Irreversible contact-line hysteresis + viscous dissipation over the cycle `[J]` (`>= 0`).
    pub contact_line_dissipation_j: f64,
}

/// Combined receipt returning mass, capillary work, and surface free energy separately.
#[derive(Debug, Clone, PartialEq)]
pub struct CapillaryCycleReceipt {
    /// Dynamic advancing contact angle `[rad]`.
    pub advancing_angle_rad: f64,
    /// Dynamic receding contact angle `[rad]`.
    pub receding_angle_rad: f64,
    /// Separate mass-conservation receipt.
    pub mass_receipt: CapillaryMassReceipt,
    /// Separate capillary PV-work receipt.
    pub capillary_work_receipt: CapillaryWorkReceipt,
    /// Separate surface-free-energy and hysteresis-dissipation receipt.
    pub surface_free_energy_receipt: SurfaceFreeEnergyReceipt,
}

/// Evaluate a full advance (+`stroke_length_m`) and recede (-`stroke_length_m`)
/// meniscus cycle in a cylindrical pore, closing mass, capillary work, and
/// surface free energy in three separate explicit receipts.
pub fn evaluate_capillary_advance_recede_cycle(
    card: &InterfaceSystemCard,
    tube_radius_m: f64,
    stroke_length_m: f64,
    speed_m_s: f64,
    rung: DynamicWettingRung,
) -> Result<CapillaryCycleReceipt, PorousError> {
    card.validate()?;
    let r = check_pos("tube_radius_m", tube_radius_m)?;
    let l = check_pos("stroke_length_m", stroke_length_m)?;
    let u = check_pos("speed_m_s", speed_m_s)?;

    let adv = evaluate_dynamic_contact_angle(card, u, rung)?;
    let rec = evaluate_dynamic_contact_angle(card, -u, rung)?;

    let v_stroke = PI * r * r * l;
    let a_wall = 2.0 * PI * r * l;
    let mass_advanced_kg = card.liquid_density_kg_m3 * v_stroke;
    let mass_receded_kg = card.liquid_density_kg_m3 * (0.5 * a_wall * r);

    let dp_adv = 2.0 * card.surface_tension_n_m * cos(adv.dynamic_contact_angle_rad) / r;
    let dp_rec = 2.0 * card.surface_tension_n_m * cos(rec.dynamic_contact_angle_rad) / r;

    // Work done BY the capillary pressure during advance is +dp_adv * V, during recede is -dp_rec * V.
    // Hence net EXTERNAL mechanical work required to drive the closed cycle is (dp_rec - dp_adv) * V >= 0.
    let advance_capillary_work_j = dp_adv * v_stroke;
    let recede_capillary_work_j = -dp_rec * v_stroke;
    let net_cycle_external_work_j = -(advance_capillary_work_j + recede_capillary_work_j);

    // Reversible state-function surface free energy change per unit wall area is
    // gamma_sl - gamma_sg = -gamma_lv * cos(theta_eq) (Young-Dupre).
    let df_adv = -card.surface_tension_n_m * cos(card.equilibrium_contact_angle_rad) * a_wall;
    let df_rec = -df_adv;
    let net_reversible_delta_f_defect_j = (df_adv + df_rec).abs();
    let contact_line_dissipation_j = a_wall
        * card.surface_tension_n_m
        * (cos(rec.dynamic_contact_angle_rad) - cos(adv.dynamic_contact_angle_rad));

    if contact_line_dissipation_j < -1.0e-24 || net_cycle_external_work_j < -1.0e-24 {
        return Err(PorousError::InvalidScalar {
            quantity: "contact_line_dissipation_j",
            value: contact_line_dissipation_j,
            reason: "hysteresis cycle violated Second-Law non-negative dissipation",
        });
    }

    Ok(CapillaryCycleReceipt {
        advancing_angle_rad: adv.dynamic_contact_angle_rad,
        receding_angle_rad: rec.dynamic_contact_angle_rad,
        mass_receipt: CapillaryMassReceipt {
            mass_advanced_kg,
            mass_receded_kg,
            net_mass_defect_kg: (mass_advanced_kg - mass_receded_kg).abs(),
        },
        capillary_work_receipt: CapillaryWorkReceipt {
            advance_capillary_work_j,
            recede_capillary_work_j,
            net_cycle_external_work_j: net_cycle_external_work_j.max(0.0),
        },
        surface_free_energy_receipt: SurfaceFreeEnergyReceipt {
            advance_reversible_delta_f_j: df_adv,
            recede_reversible_delta_f_j: df_rec,
            net_reversible_delta_f_defect_j,
            contact_line_dissipation_j: contact_line_dissipation_j.max(0.0),
        },
    })
}

/// Drainage vs imbibition capillary-pressure / saturation hysteresis branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnsaturatedBranch {
    /// Primary/main drainage branch (higher capillary pressure at given saturation).
    Drainage,
    /// Primary/main imbibition branch (lower capillary pressure due to ink-bottle hysteresis).
    Imbibition,
}

/// Two-phase van Genuchten / Mualem unsaturated porous retention & relative-permeability card.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UnsaturatedRetentionCard {
    /// Residual wetting-phase saturation `S_wr in [0, 0.5)`.
    pub s_wr: f64,
    /// Residual non-wetting gas saturation `S_gr in [0, 0.5)`.
    pub s_gr: f64,
    /// Drainage van Genuchten inverse entry pressure `alpha_drain` `[1/Pa]`.
    pub alpha_drain_pa_inv: f64,
    /// Imbibition van Genuchten inverse entry pressure `alpha_imbibe >= alpha_drain` `[1/Pa]`.
    pub alpha_imbibe_pa_inv: f64,
    /// van Genuchten pore-size distribution index `n > 1.0`.
    pub n_vg: f64,
}

/// Evaluated two-phase capillary pressure and Mualem relative permeabilities.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UnsaturatedStateReceipt {
    /// Effective normalized wetting saturation `S_e in (0, 1)`.
    pub effective_saturation: f64,
    /// Capillary pressure `P_c = p_g - p_w` `[Pa]`.
    pub capillary_pressure_pa: f64,
    /// Wetting-phase Mualem relative permeability `k_rw in [0, 1]`.
    pub k_rw: f64,
    /// Non-wetting-phase Mualem relative permeability `k_rg in [0, 1]`.
    pub k_rg: f64,
}

impl UnsaturatedRetentionCard {
    /// Evaluate `(P_c, k_rw, k_rg)` at wetting saturation `s_w` on the declared hysteresis branch.
    pub fn evaluate(
        &self,
        s_w: f64,
        branch: UnsaturatedBranch,
    ) -> Result<UnsaturatedStateReceipt, PorousError> {
        check_nonneg("s_wr", self.s_wr)?;
        check_nonneg("s_gr", self.s_gr)?;
        let a_d = check_pos("alpha_drain_pa_inv", self.alpha_drain_pa_inv)?;
        let a_i = check_pos("alpha_imbibe_pa_inv", self.alpha_imbibe_pa_inv)?;
        if a_i < a_d {
            return Err(PorousError::InvalidConfig {
                parameter: "unsaturated_hysteresis",
                reason: "imbibition alpha_imbibe must be >= drainage alpha_drain (P_c_drain >= P_c_imbibe)",
            });
        }
        if !(self.n_vg.is_finite() && self.n_vg > 1.01) {
            return Err(PorousError::InvalidScalar {
                quantity: "n_vg",
                value: self.n_vg,
                reason: "van Genuchten exponent n must exceed 1.01",
            });
        }
        let span = 1.0 - self.s_wr - self.s_gr;
        if !(span.is_finite() && span > 1.0e-3) {
            return Err(PorousError::InvalidConfig {
                parameter: "unsaturated_residual_saturations",
                reason: "residual saturations must satisfy 1 - s_wr - s_gr > 1e-3",
            });
        }
        if !(s_w.is_finite() && s_w > self.s_wr && s_w < 1.0 - self.s_gr) {
            return Err(PorousError::InvalidScalar {
                quantity: "wetting_saturation",
                value: s_w,
                reason: "saturation must lie strictly inside (s_wr, 1 - s_gr)",
            });
        }
        let s_e = (s_w - self.s_wr) / span;
        let m = 1.0 - 1.0 / self.n_vg;
        let alpha = match branch {
            UnsaturatedBranch::Drainage => a_d,
            UnsaturatedBranch::Imbibition => a_i,
        };
        let s_e_inv_m = pow(s_e, -1.0 / m);
        let p_c = pow((s_e_inv_m - 1.0).max(0.0), 1.0 / self.n_vg) / alpha;
        let s_e_1_m = pow(s_e, 1.0 / m);
        let term = 1.0 - pow((1.0 - s_e_1_m).max(0.0), m);
        let k_rw = sqrt(s_e) * term * term;
        let k_rg = sqrt(1.0 - s_e) * pow((1.0 - s_e_1_m).max(0.0), 2.0 * m);
        if !(p_c.is_finite() && k_rw.is_finite() && k_rg.is_finite()) {
            return Err(PorousError::InvalidScalar {
                quantity: "capillary_pressure_pa",
                value: p_c,
                reason: "van Genuchten evaluation overflowed finite range near residual saturation",
            });
        }
        Ok(UnsaturatedStateReceipt {
            effective_saturation: s_e,
            capillary_pressure_pa: p_c,
            k_rw,
            k_rg,
        })
    }
}

// ============================================================================
// Section 6: Biot 1-D Terzaghi Consolidation Staged Fixture [F->M]
// ============================================================================

/// 1-D poroelastic Biot / Terzaghi consolidation specification (drained at `z = 0`,
/// impermeable at `z = H`, sudden vertical surcharge `sigma_0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiotConsolidationSpec {
    /// Porous layer thickness `H` `[m]`.
    pub thickness_m: f64,
    /// Cross-sectional column area `A` `[m^2]`.
    pub area_m2: f64,
    /// Intrinsic permeability `k` `[m^2]`.
    pub permeability: IntrinsicPermeabilityM2,
    /// Pore-fluid dynamic viscosity `mu` `[Pa·s]`.
    pub fluid_viscosity_pa_s: f64,
    /// Drained constrained (oedometer) modulus `M_d = K_d + 4/3 G` `[Pa]`.
    pub drained_constrained_modulus_pa: f64,
    /// Biot-Willis effective stress coefficient `alpha in (0, 1]`.
    pub biot_alpha: f64,
    /// Intrinsic constrained specific storage `S_eps = phi c_f + (alpha - phi) c_s >= 0` `[1/Pa]`.
    pub constrained_storage_pa_inv: f64,
    /// Applied sudden vertical surcharge `sigma_0` `[Pa]`.
    pub surcharge_pa: f64,
    /// Number of finite-volume cells (`4..=256`).
    pub n_cells: usize,
    /// Time step `dt` `[s]`.
    pub dt_s: f64,
    /// Number of Crank-Nicolson steps (`1..=50_000`).
    pub n_steps: usize,
}

/// Receipt from [`simulate_biot_consolidation_1d`].
#[derive(Debug, Clone, PartialEq)]
pub struct BiotConsolidationReceipt {
    /// Final simulation time `t_end` `[s]`.
    pub final_time_s: f64,
    /// Uniaxial consolidation diffusivity `c_v = (k / mu) / S_u` `[m^2/s]`.
    pub consolidation_diffusivity_m2_s: f64,
    /// Dimensionless Terzaghi time factor `T_v = c_v * t_end / H^2`.
    pub time_factor_tv: f64,
    /// Initial undrained pore-pressure jump `p_0 = B_u * sigma_0` `[Pa]`.
    pub initial_excess_pressure_pa: f64,
    /// Final cell-centered excess pore pressures `[Pa]`.
    pub final_pore_pressure_pa: Vec<f64>,
    /// Numerical average degree of consolidation `U_num` in `[0, 1]`.
    pub numerical_degree_of_consolidation: f64,
    /// Exact analytical Terzaghi Fourier series degree of consolidation `U_exact`.
    pub exact_degree_of_consolidation: f64,
    /// Relative L2 error of the excess pore-pressure profile against the exact Fourier solution.
    pub relative_pressure_l2_error: f64,
    /// Cumulative fluid volume expelled across the drained face `z = 0` `[m^3]`.
    pub fluid_volume_drained_m3: f64,
    /// Surface vertical consolidation settlement `s(t_end)` `[m]`.
    pub surface_settlement_m: f64,
    /// Exact Biot fluid-volume conservation defect `|V_drained - (-Delta_V_storage)|` `[m^3]`.
    pub fluid_volume_balance_defect_m3: f64,
}

impl BiotConsolidationSpec {
    /// Validate Biot consolidation parameters and return `(s_u, p_0, c_v)`.
    pub fn derived_parameters(&self) -> Result<(f64, f64, f64), PorousError> {
        check_pos("thickness_m", self.thickness_m)?;
        check_pos("area_m2", self.area_m2)?;
        let mu = check_pos("fluid_viscosity_pa_s", self.fluid_viscosity_pa_s)?;
        let m_d = check_pos(
            "drained_constrained_modulus_pa",
            self.drained_constrained_modulus_pa,
        )?;
        let s_eps = check_nonneg("constrained_storage_pa_inv", self.constrained_storage_pa_inv)?;
        let sigma0 = check_pos("surcharge_pa", self.surcharge_pa)?;
        if !(self.biot_alpha.is_finite() && self.biot_alpha > 0.0 && self.biot_alpha <= 1.0) {
            return Err(PorousError::InvalidScalar {
                quantity: "biot_alpha",
                value: self.biot_alpha,
                reason: "Biot coefficient alpha must lie in (0, 1]",
            });
        }
        let s_u = s_eps + (self.biot_alpha * self.biot_alpha) / m_d;
        let b_u = (self.biot_alpha / m_d) / s_u;
        let p_0 = b_u * sigma0;
        let c_v = (self.permeability.value_m2() / mu) / s_u;
        Ok((s_u, p_0, c_v))
    }

    /// Exact analytical Terzaghi excess pore pressure `p(z, t)` `[Pa]` via 200-term Fourier series.
    pub fn exact_pore_pressure_pa(&self, z_m: f64, time_s: f64) -> Result<f64, PorousError> {
        let (_, p_0, c_v) = self.derived_parameters()?;
        check_nonneg("time_s", time_s)?;
        if !(z_m.is_finite() && z_m >= 0.0 && z_m <= self.thickness_m + 1.0e-15 * self.thickness_m) {
            return Err(PorousError::InvalidScalar {
                quantity: "z_m",
                value: z_m,
                reason: "depth must lie in [0, H]",
            });
        }
        if time_s == 0.0 {
            return Ok(if z_m == 0.0 { 0.0 } else { p_0 });
        }
        let tv = c_v * time_s / (self.thickness_m * self.thickness_m);
        let mut sum = 0.0;
        for m in 0..200_u32 {
            let k = (2 * m + 1) as f64;
            let lam = 0.5 * k * PI;
            let decay = exp(-(lam * lam * tv).min(700.0));
            if decay < 1.0e-18 {
                break;
            }
            sum += (4.0 / (k * PI)) * sin(lam * (z_m / self.thickness_m)) * decay;
        }
        Ok(p_0 * sum)
    }

    /// Exact analytical Terzaghi average degree of consolidation `U(T_v)` in `[0, 1]`.
    pub fn exact_degree_of_consolidation(&self, time_s: f64) -> Result<f64, PorousError> {
        let (_, _, c_v) = self.derived_parameters()?;
        check_nonneg("time_s", time_s)?;
        if time_s == 0.0 {
            return Ok(0.0);
        }
        let tv = c_v * time_s / (self.thickness_m * self.thickness_m);
        let mut rem = 0.0;
        for m in 0..200_u32 {
            let k = (2 * m + 1) as f64;
            let lam = 0.5 * k * PI;
            let decay = exp(-(lam * lam * tv).min(700.0));
            if decay < 1.0e-18 {
                break;
            }
            rem += (2.0 / (lam * lam)) * decay;
        }
        Ok((1.0 - rem).clamp(0.0, 1.0))
    }
}

/// Simulate 1-D Biot/Terzaghi consolidation via conservative 2nd-order Crank-Nicolson
/// finite volumes, returning exact drainage/storage closure and Fourier oracle errors.
pub fn simulate_biot_consolidation_1d(
    spec: &BiotConsolidationSpec,
    cx: &Cx<'_>,
) -> Result<BiotConsolidationReceipt, PorousError> {
    cx.checkpoint().map_err(PorousError::Cancelled)?;
    let (s_u, p_0, c_v) = spec.derived_parameters()?;
    let dt = check_pos("dt_s", spec.dt_s)?;
    if !(4..=MAX_TRANSPORT_CELLS).contains(&spec.n_cells) {
        return Err(PorousError::InvalidConfig {
            parameter: "n_cells",
            reason: "Biot 1D solver requires 4..=256 cells",
        });
    }
    if !(1..=MAX_TRANSPORT_STEPS).contains(&spec.n_steps) {
        return Err(PorousError::InvalidConfig {
            parameter: "n_steps",
            reason: "Biot 1D solver requires 1..=50000 steps",
        });
    }

    let n = spec.n_cells;
    let dz = spec.thickness_m / (n as f64);
    let r = 0.5 * c_v * dt / (dz * dz);
    let k_over_mu = spec.permeability.value_m2() / spec.fluid_viscosity_pa_s;

    // Constant Crank-Nicolson tridiagonal matrix:
    // z = 0 drained (p(0) = 0 via ghost p_{-1} = -p_0 -> boundary flux = 2 * p_0 / dz);
    // z = H impermeable (dp/dz = 0 -> zero right flux).
    let mut lower = vec![0.0; n];
    let mut diag = vec![0.0; n];
    let mut upper = vec![0.0; n];
    for i in 0..n {
        if i == 0 {
            diag[i] = 1.0 + 3.0 * r;
            upper[i] = -r;
        } else if i == n - 1 {
            lower[i] = -r;
            diag[i] = 1.0 + r;
        } else {
            lower[i] = -r;
            diag[i] = 1.0 + 2.0 * r;
            upper[i] = -r;
        }
    }

    let mut p = vec![p_0; n];
    let mut rhs = vec![0.0; n];
    let mut v_drained_m3 = 0.0;

    for step in 0..spec.n_steps {
        if step % 64 == 0 {
            cx.checkpoint().map_err(PorousError::Cancelled)?;
        }
        for i in 0..n {
            if i == 0 {
                rhs[i] = (1.0 - 3.0 * r) * p[0] + r * p[1];
            } else if i == n - 1 {
                rhs[i] = r * p[n - 2] + (1.0 - r) * p[n - 1];
            } else {
                rhs[i] = r * p[i - 1] + (1.0 - 2.0 * r) * p[i] + r * p[i + 1];
            }
        }
        let p_next = solve_tridiagonal(&lower, &diag, &upper, &rhs)?;
        // Exact midpoint drainage Darcy velocity across z = 0: q_top = (k / mu) * (p_mid_0 / (dz / 2)).
        let p0_mid = 0.5 * (p[0] + p_next[0]);
        let q_top = k_over_mu * (2.0 * p0_mid / dz);
        v_drained_m3 += spec.area_m2 * dt * q_top;
        p = p_next;
    }

    let final_time_s = dt * (spec.n_steps as f64);
    let tv = c_v * final_time_s / (spec.thickness_m * spec.thickness_m);
    let mean_p = p.iter().sum::<f64>() / (n as f64);
    let numerical_degree_of_consolidation = 1.0 - mean_p / p_0;
    let exact_degree_of_consolidation = spec.exact_degree_of_consolidation(final_time_s)?;

    let mut err_sq = 0.0;
    let mut ref_sq = 0.0;
    for (i, &p_num) in p.iter().enumerate() {
        let z = (i as f64 + 0.5) * dz;
        let p_ex = spec.exact_pore_pressure_pa(z, final_time_s)?;
        let dp = p_num - p_ex;
        err_sq += dp * dp;
        ref_sq += p_ex * p_ex;
    }
    let relative_pressure_l2_error = if ref_sq > 0.0 {
        sqrt(err_sq / ref_sq)
    } else {
        sqrt(err_sq)
    };

    // Exact Biot storage release = A * S_u * sum_i dz * (p_0 - p_i).
    let storage_release_m3 = spec.area_m2 * s_u * dz * p.iter().map(|&pi| p_0 - pi).sum::<f64>();
    let fluid_volume_balance_defect_m3 = (v_drained_m3 - storage_release_m3).abs();
    let surface_settlement_m =
        (spec.biot_alpha / spec.drained_constrained_modulus_pa) * dz * p.iter().map(|&pi| p_0 - pi).sum::<f64>();

    Ok(BiotConsolidationReceipt {
        final_time_s,
        consolidation_diffusivity_m2_s: c_v,
        time_factor_tv: tv,
        initial_excess_pressure_pa: p_0,
        final_pore_pressure_pa: p,
        numerical_degree_of_consolidation,
        exact_degree_of_consolidation,
        relative_pressure_l2_error,
        fluid_volume_drained_m3: v_drained_m3,
        surface_settlement_m,
        fluid_volume_balance_defect_m3,
    })
}
