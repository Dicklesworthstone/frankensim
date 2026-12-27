//! Executable [`fs_ports::Component`] adapter for 1D microwave and RF
//! dielectric heating (`KM3.1`).
//!
//! # Physics & Scope Boundary (`[S]` 1D Multilayer Plane-Wave / Lambert-Beer)
//! Wraps [`crate::plane_wave::layers::PlanarDielectricLayers`] using
//! [`crate::plane_wave::DielectricResponse::DebyeWithOhmic`] (exact parallel
//! dipolar Debye relaxation + ionic Ohmic conduction) at 2.45 GHz or 915 MHz
//! (or any caller-declared ISM frequency), plus an optional analytical
//! Lambert-Beer attenuation mode (`P(z) = (1 - R) P_0 exp(-2 alpha z)`).
//! Emits **cell-integrated Watts** across `N` depth cells via
//! [`PortSpec::heat_field`] for direct composition with 1D `fs-porous`, plus
//! magnetron and unabsorbed cavity waste heat into kitchen air (`ambient_loss`).
//!
//! # Mandatory Model-Form Refusal (`EdgeFocusRefusal`)
//! A 1D plane-wave or Lambert-Beer model cannot capture 2D/3D electromagnetic
//! corner and edge focusing, which spikes edge power 2–4x when the food tray's
//! smallest lateral dimension `L_edge` is comparable to the power penetration
//! depth `D_p = 1 / (2 alpha)`. Whenever `L_edge / D_p < 4.0`, this component
//! deterministically returns [`DielectricHeatingError::EdgeFocusRefusal`]
//! demanding escalation to 2D/3D cavity EM (`KM3.2`).

#![deny(unsafe_code)]

use core::f64::consts::PI;
use core::fmt;
use core::num::NonZeroUsize;

use fs_evidence::ValidityDomain;
use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_matdb::{
    ClaimSet, InterpolationPolicy, MaterialCard, MaterialStateId, PropertyClaim, PropertyKey,
    PropertyValue, Provenance, QueryPoint, UncertaintyModel,
};
use fs_material::{
    conductor::{ElectricalPropertyBasis, ResolvedConductorState},
    field_storage::{
        ELECTRIC_PERMITTIVITY_DIMS, ELECTRIC_PERMITTIVITY_PROPERTY, MAGNETIC_PERMEABILITY_DIMS,
        MAGNETIC_PERMEABILITY_PROPERTY,
        dielectric::{DebyePoleProperties, ResolvedDebyeCapacitor},
    },
    state_point::{
        MaterialPropertySelection, ResolvedMaterialStatePoint, ScalarAdmissibility,
        ScalarPropertyRequirement, resolve_material_state_point,
    },
};
use fs_math::{c64::C64, det};
use fs_ports::component::{Class, Component, EndOfStep, PortRole, PortSpec, Proposal, Receipt};
use fs_ports::{PortKind, StableId};
use fs_qty::{Dims, Time};

use crate::plane_wave::{
    DielectricResponse, Polarization,
    layers::{DielectricLayer, MAX_LAYERS, PlanarDielectricLayers},
};

/// Vacuum speed of light `c_0` [m/s] (exact SI definition).
pub const SPEED_OF_LIGHT_M_PER_S: f64 = 299_792_458.0;
/// Vacuum magnetic permeability `mu_0` [H/m].
pub const MU_0_H_PER_M: f64 = 4.0e-7 * PI;
/// Vacuum electric permittivity `eps_0 = 1 / (mu_0 c_0^2)` [F/m].
pub const EPS_0_F_PER_M: f64 =
    1.0 / (MU_0_H_PER_M * SPEED_OF_LIGHT_M_PER_S * SPEED_OF_LIGHT_M_PER_S);

/// Standard commercial microwave ISM frequency [Hz] (2.45 GHz).
pub const MICROWAVE_2450_MHZ_HZ: f64 = 2.45e9;
/// Industrial microwave / thawing ISM frequency [Hz] (915 MHz).
pub const MICROWAVE_915_MHZ_HZ: f64 = 915.0e6;
/// Mandatory minimum lateral-edge-to-penetration-depth ratio for 1D validity.
pub const MIN_EDGE_TO_PENETRATION_RATIO: f64 = 4.0;

/// Structured refusal for [`DielectricHeating1dComponent`].
#[derive(Debug, Clone, PartialEq)]
pub enum DielectricHeatingError {
    /// Invalid immutable hardware, tray, or layer configuration.
    InvalidConfig(&'static str),
    /// Non-finite or out-of-domain port input, dielectric property, or timestep.
    InvalidInput {
        /// Name of the rejected quantity.
        quantity: &'static str,
        /// Rejected scalar value.
        value: f64,
    },
    /// Mandatory 1D model-form refusal: `L_edge / D_p < 4.0`, where 2D/3D
    /// corner edge-focusing invalidates 1D plane-wave / Lambert-Beer bounds
    /// (requires escalation to `KM3.2`).
    EdgeFocusRefusal {
        /// Minimum lateral tray dimension `L_edge` [m].
        edge_length_m: f64,
        /// Effective 1D power penetration depth `D_p` [m].
        penetration_depth_m: f64,
        /// Observed ratio `L_edge / D_p`.
        ratio: f64,
        /// Required minimum ratio (`4.0`).
        min_required_ratio: f64,
    },
    /// Underlying `fs_em::plane_wave` solver or constitutive card refusal.
    PlaneWave(String),
    /// Cooperative cancellation observed via `Cx::checkpoint`.
    Cancelled,
}

impl fmt::Display for DielectricHeatingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "1D dielectric heating refusal: {self:?}")
    }
}

impl std::error::Error for DielectricHeatingError {}

/// Microwave power modulation law.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PowerModulationMode {
    /// Inverter microwave delivering smooth continuous fractional power
    /// `P_eff = duty * P_cmd` throughout every step.
    InverterContinuous,
    /// Traditional magnetron switching ON at `100% P_cmd` for `duty * period_s`
    /// and OFF at `0 W` for `(1 - duty) * period_s` (e.g. `period_s = 30.0 s`
    /// => 15 s ON / 15 s OFF at 50% power for thermal equilibration).
    MagnetronDutyCycle {
        /// Full ON+OFF switching cycle period [s] (`> 0`).
        period_s: f64,
    },
}

/// 1D electromagnetic attenuation model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttenuationModel {
    /// Exact coherent multilayer plane-wave transfer matrix via
    /// [`PlanarDielectricLayers`] (`DebyeWithOhmic`), retaining multi-layer
    /// reflections, standing waves, and exact Poynting balance.
    CoherentPlaneWave,
    /// Incoherent surface-reflection + exponential Lambert-Beer decay
    /// `P(z) = (1 - R_surf) P_0 exp(-2 alpha z)` across layers.
    LambertBeer,
}

/// Instantaneous passive dielectric properties of one 1D food cell at angular
/// frequency `omega = 2 * pi * f`:
/// `eps_eff = eps_0 * (eps_prime - i * (eps_double_prime_dipolar + sigma_ionic / (omega * eps_0)))`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DielectricLayerProperties {
    /// Relative dielectric constant `eps'` (`>= 1.0`).
    pub eps_prime: f64,
    /// Dipolar dielectric loss factor `eps''_dipolar` (`>= 0.0`).
    pub eps_double_prime_dipolar: f64,
    /// Ionic Ohmic conductivity `sigma_ionic` [S/m] (`>= 0.0`).
    pub sigma_ionic_s_m: f64,
}

impl DielectricLayerProperties {
    /// Validate physical passivity (`eps' >= 1`, `eps''_dipolar >= 0`, `sigma >= 0`).
    ///
    /// # Errors
    /// [`DielectricHeatingError::InvalidInput`] on non-finite or non-passive values.
    pub fn validate(&self) -> Result<(), DielectricHeatingError> {
        if !(self.eps_prime.is_finite() && self.eps_prime >= 1.0) {
            return Err(DielectricHeatingError::InvalidInput {
                quantity: "eps_prime",
                value: self.eps_prime,
            });
        }
        if !(self.eps_double_prime_dipolar.is_finite() && self.eps_double_prime_dipolar >= 0.0) {
            return Err(DielectricHeatingError::InvalidInput {
                quantity: "eps_double_prime_dipolar",
                value: self.eps_double_prime_dipolar,
            });
        }
        if !(self.sigma_ionic_s_m.is_finite() && self.sigma_ionic_s_m >= 0.0) {
            return Err(DielectricHeatingError::InvalidInput {
                quantity: "sigma_ionic_s_m",
                value: self.sigma_ionic_s_m,
            });
        }
        Ok(())
    }

    /// Total effective relative dielectric loss factor
    /// `eps''_total = eps''_dipolar + sigma_ionic / (omega * eps_0)`.
    #[must_use]
    pub fn total_eps_double_prime(&self, frequency_hz: f64) -> f64 {
        let omega = 2.0 * PI * frequency_hz;
        self.eps_double_prime_dipolar + self.sigma_ionic_s_m / (omega * EPS_0_F_PER_M)
    }
}

/// Temperature-, moisture-, ice-, and salt-dependent food dielectric law
/// (Buffler 1993 / Datta & Anantheswaran 2001): smoothly transitions from
/// low-loss frozen food (`T < T_f`) to high-loss thawed aqueous food (`T > T_f`)
/// across the mushy freezing interval, capturing emergent microwave thawing
/// thermal runaway directly from cell temperatures on the `food_heat` port.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FoodDielectricComposition {
    /// Total water mass fraction `X_w in (0, 1]` (liquid + ice).
    pub water_mass_fraction: f64,
    /// Dissolved salt mass fraction `X_salt in [0, 0.25]`.
    pub salt_mass_fraction: f64,
    /// Freezing midpoint temperature `T_f` [K] (typical food ~271.5 K).
    pub freezing_temp_k: f64,
    /// Half-width of smooth mushy freezing transition [K] (`> 0`, e.g. 1.5 K).
    pub mushy_half_width_k: f64,
}

impl FoodDielectricComposition {
    /// Validate food dielectric composition bounds.
    ///
    /// # Errors
    /// [`DielectricHeatingError::InvalidConfig`] on invalid mass fractions or temperatures.
    pub fn validate(&self) -> Result<(), DielectricHeatingError> {
        if !(self.water_mass_fraction.is_finite()
            && self.water_mass_fraction > 0.0
            && self.water_mass_fraction <= 1.0)
        {
            return Err(DielectricHeatingError::InvalidConfig(
                "water_mass_fraction must be in (0, 1]",
            ));
        }
        if !(self.salt_mass_fraction.is_finite()
            && self.salt_mass_fraction >= 0.0
            && self.salt_mass_fraction <= 0.25)
        {
            return Err(DielectricHeatingError::InvalidConfig(
                "salt_mass_fraction must be in [0, 0.25]",
            ));
        }
        if !(self.freezing_temp_k.is_finite() && self.freezing_temp_k > 100.0) {
            return Err(DielectricHeatingError::InvalidConfig(
                "freezing_temp_k must be finite and > 100 K",
            ));
        }
        if !(self.mushy_half_width_k.is_finite() && self.mushy_half_width_k > 0.0) {
            return Err(DielectricHeatingError::InvalidConfig(
                "mushy_half_width_k must be finite and positive",
            ));
        }
        Ok(())
    }

    /// Evaluate `(eps', eps''_dipolar, sigma_ionic)` at cell temperature `temp_k` [K]
    /// and frequency `frequency_hz` [Hz].
    ///
    /// # Errors
    /// [`DielectricHeatingError::InvalidInput`] if `temp_k <= 0` or `frequency_hz <= 0`.
    pub fn evaluate(
        &self,
        temp_k: f64,
        frequency_hz: f64,
    ) -> Result<DielectricLayerProperties, DielectricHeatingError> {
        if !(temp_k.is_finite() && temp_k > 0.0) {
            return Err(DielectricHeatingError::InvalidInput {
                quantity: "food cell temperature [K]",
                value: temp_k,
            });
        }
        if !(frequency_hz.is_finite() && frequency_hz > 0.0) {
            return Err(DielectricHeatingError::InvalidInput {
                quantity: "frequency_hz",
                value: frequency_hz,
            });
        }

        // Smooth C^inf liquid water fraction across the freezing interval:
        // f_liq -> 0 (frozen) for T << T_f, f_liq -> 1 (thawed) for T >> T_f.
        let arg = (temp_k - self.freezing_temp_k) / self.mushy_half_width_k;
        let f_liq = 0.5 * (1.0 + det::tanh(arg));
        let x_w = self.water_mass_fraction;
        let x_s = self.salt_mass_fraction;

        // Pure water Debye relaxation around 20-80 C (Meissner & Wentz / Buffler):
        // static permittivity decreases slightly with temperature; relaxation time
        // decreases with temperature (tau ~ 8.3 ps at 25 C).
        let t_c = (temp_k - 273.15).clamp(-40.0, 140.0);
        let t_c_liq = t_c.max(0.0);
        let eps_s_water = (88.0 - 0.36 * t_c_liq).clamp(45.0, 88.0);
        let eps_inf_water = 4.9;
        let tau_water = 1.78e-11 * det::exp(-0.028 * t_c_liq);
        let omega = 2.0 * PI * frequency_hz;
        let wt = omega * tau_water;
        let denom = 1.0 + wt * wt;
        let eps_p_water = eps_inf_water + (eps_s_water - eps_inf_water) / denom;
        let eps_pp_water = (eps_s_water - eps_inf_water) * wt / denom;

        // Solid food matrix (protein/fat/carb): eps' ~ 3.2, eps'' ~ 0.15.
        let eps_p_thawed = (1.0 - x_w) * 3.2 + x_w * eps_p_water;
        let eps_pp_dip_thawed = (1.0 - x_w) * 0.15 + x_w * eps_pp_water;
        // Ionic conductivity of dissolved NaCl in liquid water phase [S/m].
        let sigma_thawed = x_w * x_s * 140.0 * (1.0 + 0.02 * (t_c_liq - 20.0)).max(0.2);

        // Frozen food with residual unfrozen bound water (~5-10%): low permittivity
        // and ~25-40x lower loss than thawed food (Buffler 1993).
        let eps_p_frozen = 3.2 + 1.8 * x_w;
        let eps_pp_dip_frozen = 0.15 + 0.45 * x_w;
        let sigma_frozen = 0.002 * x_w * (1.0 + 10.0 * x_s);

        let eps_prime = (eps_p_frozen + f_liq * (eps_p_thawed - eps_p_frozen)).max(1.0);
        let eps_double_prime_dipolar =
            (eps_pp_dip_frozen + f_liq * (eps_pp_dip_thawed - eps_pp_dip_frozen)).max(0.0);
        let sigma_ionic_s_m = (sigma_frozen + f_liq * (sigma_thawed - sigma_frozen)).max(0.0);

        let props = DielectricLayerProperties {
            eps_prime,
            eps_double_prime_dipolar,
            sigma_ionic_s_m,
        };
        props.validate()?;
        Ok(props)
    }
}

/// Source of dielectric properties for one 1D food cell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LayerDielectricSpec {
    /// Fixed passive dielectric properties (e.g. from `KM0.4` material cards
    /// or analytical G1 benchmarks).
    Fixed(DielectricLayerProperties),
    /// Temperature-dependent food dielectric law evaluated from the `food_heat`
    /// port temperature at every step.
    FoodComposition(FoodDielectricComposition),
}

/// One 1D depth cell in the food slab (ordered from incident top face downward).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DielectricCellSpec {
    /// Cell thickness `dz` [m] (`> 0`).
    pub thickness_m: f64,
    /// Dielectric property source for this cell.
    pub dielectric: LayerDielectricSpec,
}

/// Analytical plane-wave attenuation constant `alpha` [1/m] and power penetration
/// depth `D_p = 1 / (2 alpha)` [m] for a medium with relative permittivity
/// `(eps', eps''_total)` at `frequency_hz`.
///
/// # Errors
/// [`DielectricHeatingError::InvalidInput`] on non-physical parameters.
pub fn attenuation_and_penetration_depth(
    frequency_hz: f64,
    eps_prime: f64,
    eps_double_prime_total: f64,
) -> Result<(f64, f64), DielectricHeatingError> {
    if !(frequency_hz.is_finite() && frequency_hz > 0.0) {
        return Err(DielectricHeatingError::InvalidInput {
            quantity: "frequency_hz",
            value: frequency_hz,
        });
    }
    if !(eps_prime.is_finite() && eps_prime >= 1.0) {
        return Err(DielectricHeatingError::InvalidInput {
            quantity: "eps_prime",
            value: eps_prime,
        });
    }
    if !(eps_double_prime_total.is_finite() && eps_double_prime_total >= 0.0) {
        return Err(DielectricHeatingError::InvalidInput {
            quantity: "eps_double_prime_total",
            value: eps_double_prime_total,
        });
    }
    if eps_double_prime_total == 0.0 {
        return Ok((0.0, f64::INFINITY));
    }
    let omega = 2.0 * PI * frequency_hz;
    let loss_tan = eps_double_prime_total / eps_prime;
    // Overflow- and underflow-free identity:
    //   sqrt(0.5 * eps' * (sqrt(1 + tan^2) - 1)) = tan * sqrt(0.5 * eps' / (hypot(1, tan) + 1)).
    let root = det::hypot(1.0, loss_tan);
    let alpha =
        (omega / SPEED_OF_LIGHT_M_PER_S) * loss_tan * det::sqrt(0.5 * eps_prime / (root + 1.0));
    if !(alpha.is_finite() && alpha > 0.0) {
        return Err(DielectricHeatingError::InvalidInput {
            quantity: "attenuation constant alpha [1/m]",
            value: alpha,
        });
    }
    let dp = 1.0 / (2.0 * alpha);
    Ok((alpha, dp))
}

/// Complete 1D electromagnetic stack solution returned by
/// [`evaluate_1d_dielectric_stack`].
#[derive(Debug, Clone, PartialEq)]
pub struct DielectricStackSolution {
    /// Reflected normal RF power fraction (`in [0, 1]`).
    pub reflected_power_fraction: f64,
    /// Transmitted normal RF power fraction entering exit air (`in [0, 1]`).
    pub transmitted_power_fraction: f64,
    /// Total absorbed RF power fraction summed over all food layers (`in [0, 1]`).
    pub absorbed_power_fraction: f64,
    /// Per-layer absorbed fraction of incident RF power (`sum == absorbed_power_fraction`).
    pub layer_absorbed_fractions: Vec<f64>,
    /// Per-layer attenuation constant `alpha_k` [1/m].
    pub layer_alpha_per_m: Vec<f64>,
    /// Thickness-weighted effective slab power penetration depth `D_p,eff = 1/(2 alpha_bar)` [m].
    pub effective_penetration_depth_m: f64,
}

fn build_plane_wave_material(
    properties: &[(&str, Dims, f64)],
) -> Result<ResolvedMaterialStatePoint, DielectricHeatingError> {
    let validity = ValidityDomain::unconstrained();
    let point = QueryPoint::new();
    let mut claims = ClaimSet::new();
    let mut requirements = Vec::with_capacity(properties.len());
    for &(name, dims, value) in properties {
        claims
            .insert_claim(PropertyClaim {
                key: PropertyKey::new(name, dims),
                value: PropertyValue::Scalar { value, dims },
                validity: validity.clone(),
                interpolation: InterpolationPolicy::ConstantWithinValidity,
                uncertainty: UncertaintyModel::Unstated,
                observations: vec![],
                provenance: Provenance {
                    source: "fs-em::dielectric_component plane-wave layer snapshot".into(),
                    license: "internal".into(),
                    artifact: None,
                },
            })
            .map_err(|e| DielectricHeatingError::PlaneWave(format!("claim insert: {e:?}")))?;
        requirements.push(
            ScalarPropertyRequirement::try_new(name, dims, ScalarAdmissibility::StrictlyPositive)
                .map_err(|e| DielectricHeatingError::PlaneWave(format!("req {name}: {e:?}")))?,
        );
    }
    let card = MaterialCard::assemble(
        MaterialStateId {
            chemistry: "microwave-food-layer".into(),
            phase: "condensed".into(),
            process: "plane-wave-1d".into(),
            revision: 0,
        },
        claims,
        vec![],
    )
    .map_err(|e| DielectricHeatingError::PlaneWave(format!("card assemble: {e:?}")))?;

    resolve_material_state_point(
        &card,
        &point,
        &requirements,
        MaterialPropertySelection::SingleClaimOnly,
    )
    .map_err(|e| DielectricHeatingError::PlaneWave(format!("resolve material: {e:?}")))
}

enum OwnedLayerLaw {
    Lossless(ResolvedMaterialStatePoint),
    Ohmic(ResolvedConductorState),
    Debye(ResolvedDebyeCapacitor),
    DebyeWithOhmic {
        dielectric: ResolvedDebyeCapacitor,
        conductor: ResolvedConductorState,
    },
}

impl OwnedLayerLaw {
    fn as_response(&self) -> DielectricResponse<'_> {
        match self {
            Self::Lossless(m) => DielectricResponse::Lossless(m),
            Self::Ohmic(c) => DielectricResponse::Ohmic(c),
            Self::Debye(d) => DielectricResponse::Debye(d),
            Self::DebyeWithOhmic {
                dielectric,
                conductor,
            } => DielectricResponse::DebyeWithOhmic {
                dielectric,
                conductor,
            },
        }
    }
}

/// Refuse a stack the layered solver cannot take; else each layer's attenuation constant [1/m] and
/// the thickness-weighted penetration depth `D_p,eff` [m].
fn admit_stack(
    frequency_hz: f64,
    thicknesses_m: &[f64],
    properties: &[DielectricLayerProperties],
) -> Result<(Vec<f64>, f64), DielectricHeatingError> {
    if thicknesses_m.is_empty() || thicknesses_m.len() != properties.len() {
        return Err(DielectricHeatingError::InvalidConfig(
            "layer thicknesses and dielectric properties must be non-empty and equal length",
        ));
    }
    if thicknesses_m.len() > MAX_LAYERS {
        return Err(DielectricHeatingError::InvalidConfig(
            "layer count exceeds plane-wave MAX_LAYERS (64)",
        ));
    }
    if !(frequency_hz.is_finite() && frequency_hz > 0.0) {
        return Err(DielectricHeatingError::InvalidInput {
            quantity: "frequency_hz",
            value: frequency_hz,
        });
    }

    let n = thicknesses_m.len();
    let mut layer_alpha = Vec::with_capacity(n);
    let mut alpha_dz_sum = 0.0;
    let mut total_dz = 0.0;

    for (&dz, prop) in thicknesses_m.iter().zip(properties) {
        if !(dz.is_finite() && dz > 0.0) {
            return Err(DielectricHeatingError::InvalidInput {
                quantity: "layer thickness_m",
                value: dz,
            });
        }
        prop.validate()?;
        let eps_pp_tot = prop.total_eps_double_prime(frequency_hz);
        let (alpha, _dp) =
            attenuation_and_penetration_depth(frequency_hz, prop.eps_prime, eps_pp_tot)?;
        layer_alpha.push(alpha);
        alpha_dz_sum += alpha * dz;
        total_dz += dz;
    }

    let alpha_bar = alpha_dz_sum / total_dz;
    let effective_penetration_depth_m = if alpha_bar > 0.0 {
        1.0 / (2.0 * alpha_bar)
    } else {
        f64::INFINITY
    };
    Ok((layer_alpha, effective_penetration_depth_m))
}

/// Build the exact layered solver for an admitted stack with air on both sides and pass it to
/// `visit`: every angle and polarization of one stack shares its materials.
#[allow(clippy::too_many_lines)]
fn with_coherent_stack<T>(
    frequency_hz: f64,
    thicknesses_m: &[f64],
    properties: &[DielectricLayerProperties],
    visit: impl FnOnce(&PlanarDielectricLayers<'_>) -> Result<T, DielectricHeatingError>,
) -> Result<T, DielectricHeatingError> {
    let n = thicknesses_m.len();
    let omega = 2.0 * PI * frequency_hz;
    let air = build_plane_wave_material(&[
        (
            ELECTRIC_PERMITTIVITY_PROPERTY,
            ELECTRIC_PERMITTIVITY_DIMS,
            EPS_0_F_PER_M,
        ),
        (
            MAGNETIC_PERMEABILITY_PROPERTY,
            MAGNETIC_PERMEABILITY_DIMS,
            MU_0_H_PER_M,
        ),
    ])?;

    let basis = ElectricalPropertyBasis::Conductivity;
    let mut owned_laws = Vec::with_capacity(n);
    for prop in properties {
        let has_dip = prop.eps_double_prime_dipolar > 0.0;
        let has_ohm = prop.sigma_ionic_s_m > 0.0;
        let law = match (has_dip, has_ohm) {
            (false, false) => {
                let mat = build_plane_wave_material(&[
                    (
                        ELECTRIC_PERMITTIVITY_PROPERTY,
                        ELECTRIC_PERMITTIVITY_DIMS,
                        prop.eps_prime * EPS_0_F_PER_M,
                    ),
                    (
                        MAGNETIC_PERMEABILITY_PROPERTY,
                        MAGNETIC_PERMEABILITY_DIMS,
                        MU_0_H_PER_M,
                    ),
                ])?;
                OwnedLayerLaw::Lossless(mat)
            }
            (false, true) => {
                let mat = build_plane_wave_material(&[
                    (
                        ELECTRIC_PERMITTIVITY_PROPERTY,
                        ELECTRIC_PERMITTIVITY_DIMS,
                        prop.eps_prime * EPS_0_F_PER_M,
                    ),
                    (
                        MAGNETIC_PERMEABILITY_PROPERTY,
                        MAGNETIC_PERMEABILITY_DIMS,
                        MU_0_H_PER_M,
                    ),
                    (
                        basis.property_name(),
                        basis.dimensions(),
                        prop.sigma_ionic_s_m,
                    ),
                ])?;
                let cond = ResolvedConductorState::try_from_material_with_basis(mat, basis)
                    .map_err(|e| {
                        DielectricHeatingError::PlaneWave(format!("ohmic layer: {e:?}"))
                    })?;
                OwnedLayerLaw::Ohmic(cond)
            }
            (true, has_ohmic) => {
                // Exact single-pole Debye mapping reproducing
                // eps_prime - i * eps_dipolar at omega with strictly positive eps_inf:
                // choose omega*tau = max(1.0, 2 * eps_dipolar / eps_prime) so
                // eps_inf = eps_prime - eps_dipolar / (omega*tau) >= 0.5 * eps_prime > 0.
                let wt = (2.0 * prop.eps_double_prime_dipolar / prop.eps_prime).max(1.0);
                let tau = wt / omega;
                let delta_eps =
                    prop.eps_double_prime_dipolar * EPS_0_F_PER_M * (1.0 + wt * wt) / wt;
                let eps_inf = (prop.eps_prime * EPS_0_F_PER_M) - delta_eps / (1.0 + wt * wt);

                let mut props_vec = vec![
                    (
                        ELECTRIC_PERMITTIVITY_PROPERTY,
                        ELECTRIC_PERMITTIVITY_DIMS,
                        eps_inf,
                    ),
                    (
                        MAGNETIC_PERMEABILITY_PROPERTY,
                        MAGNETIC_PERMEABILITY_DIMS,
                        MU_0_H_PER_M,
                    ),
                    ("debye_delta_eps", ELECTRIC_PERMITTIVITY_DIMS, delta_eps),
                    ("debye_tau", Time::DIMS, tau),
                ];
                if has_ohmic {
                    props_vec.push((
                        basis.property_name(),
                        basis.dimensions(),
                        prop.sigma_ionic_s_m,
                    ));
                }
                let shared = build_plane_wave_material(&props_vec)?;
                let dielectric = ResolvedDebyeCapacitor::try_from_material(
                    shared.clone(),
                    ELECTRIC_PERMITTIVITY_PROPERTY,
                    &[DebyePoleProperties {
                        permittivity_increment: "debye_delta_eps".into(),
                        relaxation_time: "debye_tau".into(),
                    }],
                    0.01,
                    0.001,
                )
                .map_err(|e| DielectricHeatingError::PlaneWave(format!("debye layer: {e:?}")))?;
                if has_ohmic {
                    let conductor =
                        ResolvedConductorState::try_from_material_with_basis(shared, basis)
                            .map_err(|e| {
                                DielectricHeatingError::PlaneWave(format!(
                                    "debye-ohmic conductor: {e:?}"
                                ))
                            })?;
                    OwnedLayerLaw::DebyeWithOhmic {
                        dielectric,
                        conductor,
                    }
                } else {
                    OwnedLayerLaw::Debye(dielectric)
                }
            }
        };
        owned_laws.push(law);
    }

    let layers: Vec<DielectricLayer<'_>> = owned_laws
        .iter()
        .zip(thicknesses_m)
        .map(|(law, &thickness_m)| DielectricLayer {
            response: law.as_response(),
            thickness_m,
        })
        .collect();

    let stack =
        PlanarDielectricLayers::try_new(&air, DielectricResponse::Lossless(&air), omega, &layers)
            .map_err(|e| DielectricHeatingError::PlaneWave(format!("stack build: {e:?}")))?;
    visit(&stack)
}

/// Fractions of the normal power incoming on a stack's front face.
struct LitStack {
    reflected: f64,
    transmitted: f64,
    absorbed: f64,
    layers: Vec<f64>,
}

/// Light the front face of `stack` with one plane wave.
fn illuminate(
    stack: &PlanarDielectricLayers<'_>,
    incidence_cosine: f64,
    polarization: Polarization,
) -> Result<LitStack, DielectricHeatingError> {
    let n = stack.layer_count();

    let illumination = stack
        .prepare_illumination(incidence_cosine, polarization)
        .map_err(|e| DielectricHeatingError::PlaneWave(format!("illumination: {e:?}")))?;

    // Unit incident normal Poynting flux (1.0 W/m^2):
    // S_inc = 0.5 * Y_0 * |E_inc|^2 => E_inc = sqrt(2 / Y_0).
    let y0 = illumination.port_admittance_s()[0];
    let e_inc = det::sqrt(2.0 / y0);
    let mut layer_heat = vec![0.0_f64; n];
    let result = illumination
        .evaluate([C64::from_re(e_inc), C64::ZERO], &mut layer_heat)
        .map_err(|e| DielectricHeatingError::PlaneWave(format!("evaluate: {e:?}")))?;

    let p_inc = result.power.incoming_w_m2[0];
    if !(p_inc.is_finite() && p_inc > 0.0) {
        return Err(DielectricHeatingError::PlaneWave(
            "unit illumination produced non-positive incident flux".into(),
        ));
    }
    let reflected = result.power.outgoing_w_m2[0] / p_inc;
    let transmitted = result.power.outgoing_w_m2[1] / p_inc;
    let absorbed = result.power.absorbed_w_m2 / p_inc;
    let layer_abs: Vec<f64> = layer_heat.into_iter().map(|q| q / p_inc).collect();

    Ok(LitStack {
        reflected,
        transmitted,
        absorbed,
        layers: layer_abs,
    })
}

/// Nodes and weights of the eight-point Gauss-Legendre rule on `(0, 1)`.
const GAUSS_8: [(f64, f64); 8] = [
    (0.019855071751231856, 0.05061426814518809),
    (0.10166676129318658, 0.11119051722668723),
    (0.2372337950418355, 0.1568533229389437),
    (0.4082826787521751, 0.181341891689181),
    (0.591717321247825, 0.181341891689181),
    (0.7627662049581645, 0.1568533229389437),
    (0.8983332387068135, 0.11119051722668723),
    (0.9801449282487682, 0.05061426814518809),
];

/// What a stack with air on both sides takes from a diffuse field on its front face: waves from
/// every direction of the half space before it, of every polarization, all equally strong, as in
/// a cavity whose modes a turntable or a stirrer keeps mixing. Fractions of the power incoming on
/// the face.
#[derive(Debug, Clone, PartialEq)]
pub struct DiffuseStackSolution {
    /// Absorbed in the layers (`in [0, 1]`).
    pub absorbed_power_fraction: f64,
    /// Left through the back face (`in [0, 1]`).
    pub transmitted_power_fraction: f64,
    /// Each layer's part of the absorbed power, front first.
    pub layer_absorbed_fractions: Vec<f64>,
}

/// Mean over a diffuse field of the coherent layered solution
/// ([`evaluate_1d_dielectric_stack`] gives it at normal incidence): the cosine-weighted average
/// over the half space of the mean of both polarizations, by eight Gauss-Legendre points in the
/// incidence cosine.
///
/// # Errors
/// [`DielectricHeatingError`] on invalid inputs or plane-wave solver refusal.
pub fn evaluate_diffuse_dielectric_stack(
    frequency_hz: f64,
    thicknesses_m: &[f64],
    properties: &[DielectricLayerProperties],
) -> Result<DiffuseStackSolution, DielectricHeatingError> {
    admit_stack(frequency_hz, thicknesses_m, properties)?;
    with_coherent_stack(frequency_hz, thicknesses_m, properties, |stack| {
        let mut sum = DiffuseStackSolution {
            absorbed_power_fraction: 0.0,
            transmitted_power_fraction: 0.0,
            layer_absorbed_fractions: vec![0.0; thicknesses_m.len()],
        };
        for (cosine, weight) in GAUSS_8 {
            for polarization in [Polarization::Te, Polarization::Tm] {
                // 2 mu dmu over the half space, half of it to each polarization.
                let part = weight * cosine;
                let lit = illuminate(stack, cosine, polarization)?;
                sum.absorbed_power_fraction += part * lit.absorbed;
                sum.transmitted_power_fraction += part * lit.transmitted;
                for (total, layer) in sum.layer_absorbed_fractions.iter_mut().zip(&lit.layers) {
                    *total += part * layer;
                }
            }
        }
        Ok(sum)
    })
}

/// Fraction of a diffuse field's incoming power that enters a half space of `properties` from
/// air: `1 - R` averaged as in [`evaluate_diffuse_dielectric_stack`].
///
/// # Errors
/// [`DielectricHeatingError`] on invalid properties or frequency.
pub fn diffuse_half_space_transmission(
    frequency_hz: f64,
    properties: DielectricLayerProperties,
) -> Result<f64, DielectricHeatingError> {
    properties.validate()?;
    if !(frequency_hz.is_finite() && frequency_hz > 0.0) {
        return Err(DielectricHeatingError::InvalidInput {
            quantity: "frequency_hz",
            value: frequency_hz,
        });
    }
    let eps = C64::new(
        properties.eps_prime,
        -properties.total_eps_double_prime(frequency_hz),
    );
    let mut entered = 0.0;
    for (cosine, weight) in GAUSS_8 {
        let c = C64::from_re(cosine);
        let q = (eps - C64::from_re(1.0 - cosine * cosine)).sqrt();
        let te = (c - q) / (c + q);
        let tm = (eps * c - q) / (eps * c + q);
        entered += weight * cosine * (2.0 - te.norm_sq() - tm.norm_sq());
    }
    Ok(entered)
}

/// Evaluate exact 1D multilayer microwave scattering and per-layer absorption
/// using [`PlanarDielectricLayers`] (`DebyeWithOhmic`) or [`AttenuationModel::LambertBeer`].
///
/// # Errors
/// [`DielectricHeatingError`] on invalid inputs or plane-wave solver refusal.
#[allow(clippy::too_many_lines)]
pub fn evaluate_1d_dielectric_stack(
    frequency_hz: f64,
    thicknesses_m: &[f64],
    properties: &[DielectricLayerProperties],
    model: AttenuationModel,
) -> Result<DielectricStackSolution, DielectricHeatingError> {
    let (layer_alpha, effective_penetration_depth_m) =
        admit_stack(frequency_hz, thicknesses_m, properties)?;

    match model {
        AttenuationModel::LambertBeer => {
            // Normal-incidence Fresnel air-to-top-layer surface reflection:
            // r = (1 - sqrt(eps_r_complex)) / (1 + sqrt(eps_r_complex)), R = |r|^2.
            let p0 = properties[0];
            let eps_c = C64::new(p0.eps_prime, -p0.total_eps_double_prime(frequency_hz));
            let n_c = eps_c.sqrt();
            let r = (C64::ONE - n_c) / (C64::ONE + n_c);
            let reflected = r.norm_sq().clamp(0.0, 1.0);
            let mut flux = 1.0 - reflected;
            let mut layer_abs = Vec::with_capacity(layer_alpha.len());
            let mut absorbed_total = 0.0;
            for (&dz, &alpha) in thicknesses_m.iter().zip(&layer_alpha) {
                let atten = det::exp(-2.0 * alpha * dz);
                let cell_abs = flux * (1.0 - atten);
                layer_abs.push(cell_abs);
                absorbed_total += cell_abs;
                flux *= atten;
            }
            Ok(DielectricStackSolution {
                reflected_power_fraction: reflected,
                transmitted_power_fraction: flux,
                absorbed_power_fraction: absorbed_total,
                layer_absorbed_fractions: layer_abs,
                layer_alpha_per_m: layer_alpha,
                effective_penetration_depth_m,
            })
        }
        AttenuationModel::CoherentPlaneWave => {
            with_coherent_stack(frequency_hz, thicknesses_m, properties, |stack| {
                let lit = illuminate(stack, 1.0, Polarization::Te)?;
                Ok(DielectricStackSolution {
                    reflected_power_fraction: lit.reflected,
                    transmitted_power_fraction: lit.transmitted,
                    absorbed_power_fraction: lit.absorbed,
                    layer_absorbed_fractions: lit.layers,
                    layer_alpha_per_m: layer_alpha,
                    effective_penetration_depth_m,
                })
            })
        }
    }
}

/// Immutable hardware and tray configuration of [`DielectricHeating1dComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct DielectricHeating1dConfig {
    /// Rated maximum electrical input power [W] (e.g. 1700–3200 W).
    pub rated_power_w: f64,
    /// Microwave operating frequency [Hz] (e.g. `2.45e9` or `915e6`).
    pub frequency_hz: f64,
    /// Magnetron + power-supply RF conversion efficiency `eta_mag in (0, 1]`
    /// (typical commercial magnetron ~0.62–0.70).
    pub magnetron_efficiency: f64,
    /// Power modulation mode (continuous inverter vs periodic magnetron duty cycle).
    pub modulation: PowerModulationMode,
    /// 1D electromagnetic attenuation law (coherent `PlanarDielectricLayers` vs Lambert-Beer).
    pub attenuation_model: AttenuationModel,
    /// Lateral food tray length `L_x` [m] (`> 0`).
    pub tray_length_m: f64,
    /// Lateral food tray width `L_y` [m] (`> 0`).
    pub tray_width_m: f64,
    /// Ordered 1D food depth cells (from incident face downward; `1..=64`).
    pub cells: Vec<DielectricCellSpec>,
}

impl DielectricHeating1dConfig {
    /// Validate every immutable configuration parameter.
    ///
    /// # Errors
    /// [`DielectricHeatingError::InvalidConfig`] on invalid settings.
    pub fn validate(&self) -> Result<(), DielectricHeatingError> {
        if !(self.rated_power_w.is_finite() && self.rated_power_w > 0.0) {
            return Err(DielectricHeatingError::InvalidConfig(
                "rated_power_w must be finite and positive",
            ));
        }
        if !(self.frequency_hz.is_finite() && self.frequency_hz > 0.0) {
            return Err(DielectricHeatingError::InvalidConfig(
                "frequency_hz must be finite and positive",
            ));
        }
        if !(self.magnetron_efficiency.is_finite()
            && self.magnetron_efficiency > 0.0
            && self.magnetron_efficiency <= 1.0)
        {
            return Err(DielectricHeatingError::InvalidConfig(
                "magnetron_efficiency must be in (0, 1]",
            ));
        }
        if let PowerModulationMode::MagnetronDutyCycle { period_s } = self.modulation
            && !(period_s.is_finite() && period_s > 0.0)
        {
            return Err(DielectricHeatingError::InvalidConfig(
                "magnetron duty-cycle period_s must be finite and positive",
            ));
        }
        if !(self.tray_length_m.is_finite()
            && self.tray_length_m > 0.0
            && self.tray_width_m.is_finite()
            && self.tray_width_m > 0.0)
        {
            return Err(DielectricHeatingError::InvalidConfig(
                "tray lateral dimensions must be finite and positive",
            ));
        }
        if self.cells.is_empty() || self.cells.len() > MAX_LAYERS {
            return Err(DielectricHeatingError::InvalidConfig(
                "cell count must be in 1..=64",
            ));
        }
        for cell in &self.cells {
            if !(cell.thickness_m.is_finite() && cell.thickness_m > 0.0) {
                return Err(DielectricHeatingError::InvalidConfig(
                    "cell thickness must be finite and positive",
                ));
            }
            match cell.dielectric {
                LayerDielectricSpec::Fixed(props) => props.validate().map_err(|_| {
                    DielectricHeatingError::InvalidConfig("invalid fixed layer dielectric")
                })?,
                LayerDielectricSpec::FoodComposition(comp) => comp.validate()?,
            }
        }
        Ok(())
    }

    /// Smallest lateral tray edge dimension `min(L_x, L_y)` [m].
    #[must_use]
    pub fn min_edge_length_m(&self) -> f64 {
        self.tray_length_m.min(self.tray_width_m)
    }
}

/// Accepted state of [`DielectricHeating1dComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct DielectricHeating1dState {
    /// Phase clock within the magnetron switching cycle `[0, period_s)` [s]
    /// (always `0.0` in [`PowerModulationMode::InverterContinuous`]).
    pub cycle_clock_s: f64,
    /// Most recently commanded duty fraction (`in [0, 1]`), used by
    /// `next_event_s` to schedule the next magnetron ON/OFF edge.
    pub last_duty_fraction: f64,
    /// Step-averaged RF active fraction over the last step (`in [0, 1]`).
    pub last_rf_active_fraction: f64,
    /// Total cell-integrated food absorbed power over the last step [W].
    pub last_food_power_w: f64,
    /// Total ambient waste heat rejected to kitchen air over the last step [W].
    pub last_ambient_loss_w: f64,
    /// Last step's reflected RF power fraction (`in [0, 1]`).
    pub last_reflected_fraction: f64,
    /// Last step's transmitted RF power fraction (`in [0, 1]`).
    pub last_transmitted_fraction: f64,
    /// Last step's effective power penetration depth `D_p,eff` [m].
    pub last_effective_dp_m: f64,
}

impl Default for DielectricHeating1dState {
    fn default() -> Self {
        Self::new()
    }
}

impl DielectricHeating1dState {
    /// Fresh initial state at start of cycle (`cycle_clock_s = 0.0`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cycle_clock_s: 0.0,
            last_duty_fraction: 0.0,
            last_rf_active_fraction: 0.0,
            last_food_power_w: 0.0,
            last_ambient_loss_w: 0.0,
            last_reflected_fraction: 0.0,
            last_transmitted_fraction: 0.0,
            last_effective_dp_m: 0.0,
        }
    }
}

/// Canonical IEEE-754 bit pattern mapping `-0.0` to `+0.0`.
#[inline]
fn canonical_f64_bits(v: f64) -> u64 {
    if v == 0.0 {
        0.0_f64.to_bits()
    } else {
        v.to_bits()
    }
}

/// Exact time-averaged ON fraction over `[clock_s, clock_s + dt_s]` for a
/// periodic magnetron duty cycle (`ON` on `[0, duty * period_s)`, `OFF` on
/// `[duty * period_s, period_s)`), plus updated phase clock modulo `period_s`.
fn duty_cycle_step(clock_s: f64, dt_s: f64, duty: f64, period_s: f64) -> (f64, f64) {
    let t_on = duty * period_s;
    let total = clock_s + dt_s;
    let mut full_cycles = (total / period_s).floor();
    let mut end_phase = (total - full_cycles * period_s).clamp(0.0, period_s);
    if end_phase >= period_s {
        full_cycles += 1.0;
        end_phase = 0.0;
    }

    if duty <= 0.0 {
        return (0.0, end_phase);
    }
    if duty >= 1.0 {
        return (1.0, end_phase);
    }

    // Integrate indicator 1_{[0, t_on)} from clock_s to clock_s + dt_s.
    let on_before = clock_s.min(t_on);
    let on_total_to_end = full_cycles * t_on + end_phase.min(t_on);
    let on_time = (on_total_to_end - on_before).clamp(0.0, dt_s);
    (on_time / dt_s, end_phase)
}

/// Executable [`fs_ports::Component`] implementing 1D microwave/RF dielectric
/// heating via [`PlanarDielectricLayers`] (`DebyeWithOhmic`) or Lambert-Beer,
/// with continuous inverter vs pulsed magnetron modulation and mandatory
/// `L_edge / D_p < 4.0` [`DielectricHeatingError::EdgeFocusRefusal`].
///
/// # Port Order
/// 0. `electrical` (`Power(ElectricalVoltageCurrent)`, `EffortIn`, width 1):
///    input RMS supply voltage `[V]`, output RMS current `[A]`.
/// 1. `power_command` (`SignalIn`, width 1): rated/commanded electrical power `[W]`.
/// 2. `duty_fraction` (`SignalIn`, width 1): power fraction `in [0, 1]`.
/// 3. `food_heat` (`Heat`, `EffortIn`, width `cells.len()`):
///    input 1D food cell temperatures `[K]`, output cell-integrated heat loads
///    `-Q_food[0..N]` `[W]` (negative = leaving EM into food).
/// 4. `ambient_loss` (`Heat`, `EffortIn`, width 1):
///    input kitchen air temperature `[K]`, output `-Q_amb` `[W]` (magnetron
///    waste heat `(1 - eta_mag) * P_elec` + unabsorbed cavity RF loss).
/// 5. `rf_on_state` (`SignalOut`, width 1): step-averaged RF active fraction.
#[derive(Debug, Clone)]
pub struct DielectricHeating1dComponent {
    config: DielectricHeating1dConfig,
    ports: [PortSpec; 6],
}

impl DielectricHeating1dComponent {
    /// Construct and validate a new 1D dielectric heating component.
    ///
    /// # Errors
    /// [`DielectricHeatingError::InvalidConfig`] on invalid geometry, frequency,
    /// efficiency, or cell definitions.
    pub fn new(config: DielectricHeating1dConfig) -> Result<Self, DielectricHeatingError> {
        config.validate()?;
        let n_cells = NonZeroUsize::new(config.cells.len()).ok_or(
            DielectricHeatingError::InvalidConfig("cells must be non-empty"),
        )?;
        let sid = |name: &'static str| {
            StableId::new(name)
                .map_err(|_| DielectricHeatingError::InvalidConfig("invalid static port name"))
        };
        let ports = [
            PortSpec::power(
                sid("electrical")?,
                PortKind::ElectricalVoltageCurrent,
                PortRole::EffortIn,
                NonZeroUsize::MIN,
            )
            .map_err(|_| DielectricHeatingError::InvalidConfig("electrical port spec"))?,
            PortSpec::signal_in(sid("power_command")?, NonZeroUsize::MIN),
            PortSpec::signal_in(sid("duty_fraction")?, NonZeroUsize::MIN),
            PortSpec::heat_field(sid("food_heat")?, PortRole::EffortIn, n_cells)
                .map_err(|_| DielectricHeatingError::InvalidConfig("food_heat port spec"))?,
            PortSpec::heat(sid("ambient_loss")?, PortRole::EffortIn)
                .map_err(|_| DielectricHeatingError::InvalidConfig("ambient_loss port spec"))?,
            PortSpec::signal_out(sid("rf_on_state")?, NonZeroUsize::MIN),
        ];
        Ok(Self { config, ports })
    }

    /// Immutable hardware and food-stack configuration.
    #[must_use]
    pub const fn config(&self) -> &DielectricHeating1dConfig {
        &self.config
    }

    /// Resolve per-cell dielectric properties at the supplied cell temperatures
    /// and solve the 1D electromagnetic stack, enforcing the mandatory
    /// `L_edge / D_p >= 4.0` model-form validity gate.
    ///
    /// # Errors
    /// [`DielectricHeatingError::EdgeFocusRefusal`] when `L_edge / D_p < 4.0`,
    /// or [`DielectricHeatingError::InvalidInput`] / [`DielectricHeatingError::PlaneWave`].
    pub fn solve_stack_at_temperatures(
        &self,
        cell_temps_k: &[f64],
    ) -> Result<DielectricStackSolution, DielectricHeatingError> {
        let n = self.config.cells.len();
        if cell_temps_k.len() != n {
            return Err(DielectricHeatingError::InvalidInput {
                quantity: "cell_temps_k length",
                value: cell_temps_k.len() as f64,
            });
        }
        let mut thicknesses = Vec::with_capacity(n);
        let mut props = Vec::with_capacity(n);
        for (cell, &temp_k) in self.config.cells.iter().zip(cell_temps_k) {
            if !(temp_k.is_finite() && temp_k > 0.0) {
                return Err(DielectricHeatingError::InvalidInput {
                    quantity: "food cell temperature [K]",
                    value: temp_k,
                });
            }
            thicknesses.push(cell.thickness_m);
            let p = match cell.dielectric {
                LayerDielectricSpec::Fixed(fixed) => {
                    fixed.validate()?;
                    fixed
                }
                LayerDielectricSpec::FoodComposition(comp) => {
                    comp.evaluate(temp_k, self.config.frequency_hz)?
                }
            };
            props.push(p);
        }

        let sol = evaluate_1d_dielectric_stack(
            self.config.frequency_hz,
            &thicknesses,
            &props,
            self.config.attenuation_model,
        )?;

        // Mandatory 1D edge-focusing model-form refusal gate (`L_edge / D_p < 4.0`).
        let edge_length_m = self.config.min_edge_length_m();
        let dp = sol.effective_penetration_depth_m;
        let ratio = if dp.is_finite() && dp > 0.0 {
            edge_length_m / dp
        } else {
            0.0
        };
        if ratio < MIN_EDGE_TO_PENETRATION_RATIO {
            return Err(DielectricHeatingError::EdgeFocusRefusal {
                edge_length_m,
                penetration_depth_m: dp,
                ratio,
                min_required_ratio: MIN_EDGE_TO_PENETRATION_RATIO,
            });
        }

        Ok(sol)
    }
}

impl Component for DielectricHeating1dComponent {
    type State = DielectricHeating1dState;
    type Error = DielectricHeatingError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-em::dielectric_component::DielectricHeating1dComponent",
        state_family: "dielectric-heating-1d-plane-wave-v1",
        schema_grammar: "cycle_clock_s:f64, last_duty_fraction:f64, last_rf_active_fraction:f64, last_food_power_w:f64, last_ambient_loss_w:f64, last_reflected_fraction:f64, last_transmitted_fraction:f64, last_effective_dp_m:f64",
        codec_grammar: "eight little-endian u64 words (IEEE-754 f64 bits)",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        match self.config.modulation {
            PowerModulationMode::InverterContinuous => Class::Smooth,
            PowerModulationMode::MagnetronDutyCycle { .. } => Class::NonSmooth,
        }
    }

    fn stored_energy_j(&self, _state: &Self::State) -> Result<f64, Self::Error> {
        Ok(0.0)
    }

    fn next_event_s(&self, state: &Self::State) -> Option<f64> {
        let PowerModulationMode::MagnetronDutyCycle { period_s } = self.config.modulation else {
            return None;
        };
        let duty = state.last_duty_fraction;
        if !(duty.is_finite() && duty > 0.0 && duty < 1.0) {
            return None;
        }
        let t_on = duty * period_s;
        let clock = state.cycle_clock_s;
        if !(clock.is_finite() && clock >= 0.0 && clock < period_s) {
            return None;
        }
        let dt_event = if clock < t_on {
            t_on - clock
        } else {
            period_s - clock
        };
        (dt_event.is_finite() && dt_event > 0.0).then_some(dt_event)
    }

    fn end_of_step(&self, _port: usize) -> EndOfStep {
        EndOfStep::Untold
    }

    fn encode_state(&self, state: &Self::State, words: &mut Vec<u64>) -> bool {
        words.extend_from_slice(&[
            canonical_f64_bits(state.cycle_clock_s),
            canonical_f64_bits(state.last_duty_fraction),
            canonical_f64_bits(state.last_rf_active_fraction),
            canonical_f64_bits(state.last_food_power_w),
            canonical_f64_bits(state.last_ambient_loss_w),
            canonical_f64_bits(state.last_reflected_fraction),
            canonical_f64_bits(state.last_transmitted_fraction),
            canonical_f64_bits(state.last_effective_dp_m),
        ]);
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<Self::State> {
        if words.len() != 8 {
            return None;
        }
        let cycle_clock_s = f64::from_bits(words[0]);
        let last_duty_fraction = f64::from_bits(words[1]);
        let last_rf_active_fraction = f64::from_bits(words[2]);
        let last_food_power_w = f64::from_bits(words[3]);
        let last_ambient_loss_w = f64::from_bits(words[4]);
        let last_reflected_fraction = f64::from_bits(words[5]);
        let last_transmitted_fraction = f64::from_bits(words[6]);
        let last_effective_dp_m = f64::from_bits(words[7]);
        let clock_ok = match self.config.modulation {
            PowerModulationMode::InverterContinuous => cycle_clock_s == 0.0,
            PowerModulationMode::MagnetronDutyCycle { period_s } => {
                cycle_clock_s.is_finite() && cycle_clock_s >= 0.0 && cycle_clock_s < period_s
            }
        };
        if !(clock_ok
            && last_duty_fraction.is_finite()
            && (0.0..=1.0).contains(&last_duty_fraction)
            && last_rf_active_fraction.is_finite()
            && (0.0..=1.0).contains(&last_rf_active_fraction)
            && last_food_power_w.is_finite()
            && last_food_power_w >= 0.0
            && last_ambient_loss_w.is_finite()
            && last_ambient_loss_w >= 0.0
            && last_reflected_fraction.is_finite()
            && (0.0..=1.0).contains(&last_reflected_fraction)
            && last_transmitted_fraction.is_finite()
            && (0.0..=1.0).contains(&last_transmitted_fraction)
            && last_effective_dp_m.is_finite()
            && last_effective_dp_m >= 0.0)
        {
            return None;
        }
        Some(DielectricHeating1dState {
            cycle_clock_s,
            last_duty_fraction,
            last_rf_active_fraction,
            last_food_power_w,
            last_ambient_loss_w,
            last_reflected_fraction,
            last_transmitted_fraction,
            last_effective_dp_m,
        })
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        let c = &self.config;
        words.extend_from_slice(&[
            c.rated_power_w.to_bits(),
            c.frequency_hz.to_bits(),
            c.magnetron_efficiency.to_bits(),
            match c.modulation {
                PowerModulationMode::InverterContinuous => 0,
                PowerModulationMode::MagnetronDutyCycle { .. } => 1,
            },
            match c.modulation {
                PowerModulationMode::InverterContinuous => 0,
                PowerModulationMode::MagnetronDutyCycle { period_s } => period_s.to_bits(),
            },
            match c.attenuation_model {
                AttenuationModel::CoherentPlaneWave => 0,
                AttenuationModel::LambertBeer => 1,
            },
            c.tray_length_m.to_bits(),
            c.tray_width_m.to_bits(),
            c.cells.len() as u64,
        ]);
        for cell in &c.cells {
            words.push(cell.thickness_m.to_bits());
            match cell.dielectric {
                LayerDielectricSpec::Fixed(p) => {
                    words.extend_from_slice(&[
                        0,
                        p.eps_prime.to_bits(),
                        p.eps_double_prime_dipolar.to_bits(),
                        p.sigma_ionic_s_m.to_bits(),
                    ]);
                }
                LayerDielectricSpec::FoodComposition(f) => {
                    words.extend_from_slice(&[
                        1,
                        f.water_mass_fraction.to_bits(),
                        f.salt_mass_fraction.to_bits(),
                        f.freezing_temp_k.to_bits(),
                        f.mushy_half_width_k.to_bits(),
                    ]);
                }
            }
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
        cx.checkpoint()
            .map_err(|_| DielectricHeatingError::Cancelled)?;

        let n = self.config.cells.len();
        if inputs.len() != n + 4 {
            return Err(DielectricHeatingError::InvalidInput {
                quantity: "dielectric inputs length",
                value: inputs.len() as f64,
            });
        }
        if outputs.len() != n + 3 {
            return Err(DielectricHeatingError::InvalidInput {
                quantity: "dielectric outputs length",
                value: outputs.len() as f64,
            });
        }
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(DielectricHeatingError::InvalidInput {
                quantity: "dt_s",
                value: dt_s,
            });
        }
        if !inputs.iter().all(|v| v.is_finite()) {
            return Err(DielectricHeatingError::InvalidInput {
                quantity: "non-finite port input",
                value: f64::NAN,
            });
        }

        let v_rms = inputs[0];
        let p_cmd_raw = inputs[1];
        let duty = inputs[2];
        let food_temps = &inputs[3..3 + n];
        let t_amb = inputs[3 + n];

        if !(v_rms > 0.0) {
            return Err(DielectricHeatingError::InvalidInput {
                quantity: "electrical bus voltage [V]",
                value: v_rms,
            });
        }
        if p_cmd_raw < 0.0 {
            return Err(DielectricHeatingError::InvalidInput {
                quantity: "power_command [W]",
                value: p_cmd_raw,
            });
        }
        if !(0.0..=1.0).contains(&duty) {
            return Err(DielectricHeatingError::InvalidInput {
                quantity: "duty_fraction",
                value: duty,
            });
        }
        for &tk in food_temps {
            if !(tk > 0.0) {
                return Err(DielectricHeatingError::InvalidInput {
                    quantity: "food cell temperature [K]",
                    value: tk,
                });
            }
        }
        if !(t_amb > 0.0) {
            return Err(DielectricHeatingError::InvalidInput {
                quantity: "ambient temperature [K]",
                value: t_amb,
            });
        }

        // Solve 1D plane-wave / Lambert-Beer dielectric stack and enforce the
        // mandatory L_edge / D_p >= 4.0 model-form refusal gate.
        let sol = self.solve_stack_at_temperatures(food_temps)?;
        cx.checkpoint()
            .map_err(|_| DielectricHeatingError::Cancelled)?;

        let (active_fraction, next_clock_s) = match self.config.modulation {
            PowerModulationMode::InverterContinuous => (duty, 0.0),
            PowerModulationMode::MagnetronDutyCycle { period_s } => {
                if !(old.cycle_clock_s.is_finite()
                    && old.cycle_clock_s >= 0.0
                    && old.cycle_clock_s < period_s)
                {
                    return Err(DielectricHeatingError::InvalidInput {
                        quantity: "old.cycle_clock_s",
                        value: old.cycle_clock_s,
                    });
                }
                duty_cycle_step(old.cycle_clock_s, dt_s, duty, period_s)
            }
        };

        let p_cmd = p_cmd_raw.min(self.config.rated_power_w);
        let p_elec = p_cmd * active_fraction;
        let p_rf = p_elec * self.config.magnetron_efficiency;

        // Cell-integrated food Watts: Q_food[k] = P_rf * layer_absorbed_fractions[k].
        let mut cell_powers = vec![0.0_f64; n];
        let mut food_sum = 0.0;
        for (slot, &frac) in cell_powers.iter_mut().zip(&sol.layer_absorbed_fractions) {
            let p_k = (p_rf * frac).max(0.0);
            *slot = p_k;
            food_sum += p_k;
        }
        // Magnetron waste heat (1 - eta_mag) * P_elec plus unabsorbed cavity RF
        // reflection/transmission loss rejected to kitchen air: exact G0 closure!
        let p_amb = (p_elec - food_sum).max(0.0);
        let p_elec_closed = food_sum + p_amb;
        let i_rms = p_elec_closed / v_rms;
        if !(i_rms.is_finite() && i_rms >= 0.0) {
            return Err(DielectricHeatingError::InvalidInput {
                quantity: "electrical current [A]",
                value: i_rms,
            });
        }

        let mut s_food_rate = 0.0;
        for (&q_k, &t_k) in cell_powers.iter().zip(food_temps) {
            s_food_rate += q_k / t_k;
        }
        let entropy_generated_j_per_k = dt_s * (s_food_rate + p_amb / t_amb);
        let dissipated_j = dt_s * p_elec_closed;
        let energy_tolerance_j = (128.0 * f64::EPSILON * dissipated_j).max(1.0e-15);

        if ![dissipated_j, entropy_generated_j_per_k, energy_tolerance_j]
            .iter()
            .all(|v| v.is_finite())
        {
            return Err(DielectricHeatingError::InvalidInput {
                quantity: "dielectric energy/entropy receipt",
                value: f64::NAN,
            });
        }

        *new = DielectricHeating1dState {
            cycle_clock_s: next_clock_s,
            last_duty_fraction: duty,
            last_rf_active_fraction: active_fraction,
            last_food_power_w: food_sum,
            last_ambient_loss_w: p_amb,
            last_reflected_fraction: sol.reflected_power_fraction,
            last_transmitted_fraction: sol.transmitted_power_fraction,
            last_effective_dp_m: sol.effective_penetration_depth_m,
        };

        // Outputs in declared port order:
        //   0: electrical current [A]
        //   1..=n: -Q_food[0..n] [W] (negative = heat leaving EM into food)
        //   n+1: -Q_amb [W] (negative = waste heat leaving EM into kitchen air)
        //   n+2: rf_on_state active fraction [0, 1]
        outputs[0] = i_rms;
        for (k, &q_k) in cell_powers.iter().enumerate() {
            outputs[1 + k] = -q_k;
        }
        outputs[1 + n] = -p_amb;
        outputs[2 + n] = active_fraction;

        Ok(Proposal::Step(Receipt {
            stored_change_j: 0.0,
            dissipated_j,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k,
            energy_tolerance_j,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}
