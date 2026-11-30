//! Mechanical food cutting, rotary slicing, grating/shredding, population-balance
//! comminution, and feature-gated topological epoch splitting (`KM5.1`).
//!
//! Physics owners:
//! - [`blade`]: `[S]` Atkins (2004, 2006) slice-push cutting mechanics, Archard
//!   edge-radius dulling, cellular-bruising free-moisture release, Round-2 #8 exact
//!   work/heat partition, and high-`xi` commercial rotary slicer mode with
//!   fat-smearing prediction.
//! - [`grater`]: `[S]` Multi-tooth box grater & shredding disc producing
//!   monodisperse cylindrical/ribbon shreds (`L_c = r/2`, `A/V ~ 2/r`) with
//!   tooth-flank friction heating predicting warm-cheese clumping vs chilled clean shred.
//! - [`comminution`]: `[S]` Population-balance breakage/selection ODE for S-blade
//!   bowl food processors evolving binned PSD (`d_50`, `d_32`, `A/V`, `L_c`) with
//!   exact mass closure and viscous/impeller shear heating. Explicitly labeled
//!   population-balance (no DEM individual-particle trajectory claim).
//! - `split` (`#[cfg(feature = "cutting-split")]`): `[F]` Deterministic
//!   `1 -> 2 -> 4 -> 8` planar topological splits conserving mass, moisture,
//!   elements, enthalpy, and kinetic state across KM6.2 epoch boundaries while
//!   debiting `W_cut = G_c * Delta_A` and emitting KM6.2-compatible work records.

#![deny(unsafe_code)]
#![warn(missing_docs)]

use std::fmt;

use fs_matdb::ConstitutiveModelCard;
use fs_math::det;
use fs_qty::Dims;

/// `[S]` Atkins slice-push blade cutting, Archard dulling, and rotary slicer mode.
pub mod blade;
/// `[S]` Population-balance breakage/selection PSD comminution for S-blade processors.
pub mod comminution;
/// `[S]` Multi-tooth box grater and shredding disc mechanics with flank friction heating.
pub mod grater;
/// `[F]` Deterministic planar `1 -> 2 -> 4 -> 8` topological epoch splits.
#[cfg(feature = "cutting-split")]
pub mod split;

pub use blade::{
    BladeCuttingComponent, BladeCuttingState, BladeGeometry, CutStepInput, CutStepOutcome,
    RotarySlicerConfig, RotarySlicerOutcome,
};
pub use comminution::{
    ComminutionBatchComponent, ComminutionBatchConfig, ComminutionBatchState, ComminutionMetrics,
    ComminutionStepOutcome,
};
pub use grater::{
    GraterShredderComponent, GraterShredderConfig, GraterShredderState, GraterStepInput,
    GraterStepOutcome,
};
#[cfg(feature = "cutting-split")]
pub use split::{
    CuttingWorkTransferRecord, EpochTopologicalSplit, FoodPieceState, MAX_RECURSIVE_SPLIT_STAGES,
    RecursiveSplitOutcome, SplitAxis, SplitConservationAudit, SplitPlaneSpec,
    TopologicalSplitResult,
};

/// Law identifier matching `data/matdb/kitchen-v1/surfaces/atkins-blade-food-cutting`.
pub const ATKINS_CUTTING_LAW_ID: &str = "kitchen-atkins-cutting-v1";

const DIMS_TOUGHNESS: Dims = Dims([0, 1, -2, 0, 0, 0]);
const DIMS_PRESSURE: Dims = Dims([-1, 1, -2, 0, 0, 0]);
const DIMS_INV_PRESSURE: Dims = Dims([1, -1, 2, 0, 0, 0]);
const DIMS_LENGTH: Dims = Dims([1, 0, 0, 0, 0, 0]);

/// Structured cutting & comminution refusal (Decalogue P10).
#[derive(Debug, Clone, PartialEq)]
pub enum CuttingError {
    /// Non-finite or out-of-domain physical parameter or step input.
    InvalidInput {
        /// Parameter or field name.
        field: &'static str,
        /// Actionable explanation.
        detail: String,
    },
    /// Supplied `fs-matdb` card does not match the `kitchen-atkins-cutting-v1` schema.
    InvalidMaterialCard {
        /// Diagnosis.
        detail: String,
    },
    /// Encoded state word stream has wrong length or non-canonical/invalid values.
    StateDecode {
        /// Owning component name.
        owner: &'static str,
        /// Diagnosis.
        detail: String,
    },
    /// Conservation invariant violated beyond numerical closure tolerance.
    ConservationViolation {
        /// Violated quantity (`mass`, `energy`, `moisture`, `elements`).
        quantity: &'static str,
        /// Measured residual magnitude.
        residual: f64,
    },
}

impl fmt::Display for CuttingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput { field, detail } => {
                write!(f, "cutting invalid input `{field}`: {detail}")
            }
            Self::InvalidMaterialCard { detail } => {
                write!(f, "cutting invalid material card: {detail}")
            }
            Self::StateDecode { owner, detail } => {
                write!(f, "cutting state decode failed for `{owner}`: {detail}")
            }
            Self::ConservationViolation { quantity, residual } => {
                write!(
                    f,
                    "cutting conservation violation in `{quantity}`: residual={residual:e}"
                )
            }
        }
    }
}

impl std::error::Error for CuttingError {}

/// Atkins (2004, 2006) food fracture, yield, friction, and Archard wear properties.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FoodCuttingParams {
    /// Mode-I/III fracture toughness `G_c` [J/m^2].
    pub fracture_toughness_gc_j_m2: f64,
    /// Shear yield stress `k` [Pa] (uniaxial von Mises yield `sigma_y = sqrt(3) * k`).
    pub shear_yield_k_pa: f64,
    /// Small-strain Young's modulus `E` [Pa].
    pub youngs_modulus_e_pa: f64,
    /// Blade-flank Coulomb friction coefficient `mu` (`>= 0`).
    pub flank_friction_mu: f64,
    /// Archard abrasive wear coefficient `K_a` [Pa^-1] (`>= 0`).
    pub archard_wear_coeff_inv_pa: f64,
    /// Reference sharp blade edge radius `rho_ref` [m] (`> 0`).
    pub edge_radius_ref_m: f64,
    /// Taylor-Quinney plastic-work-to-heat conversion fraction `beta in [0, 1]`.
    pub taylor_quinney_beta: f64,
    /// Food bulk density [kg/m^3] (`> 0`).
    pub density_kg_m3: f64,
    /// Food specific heat capacity `c_p` [J/(kg K)] (`> 0`).
    pub specific_heat_j_kg_k: f64,
    /// Food thermal conductivity `k_th` [W/(m K)] (`> 0`).
    pub thermal_conductivity_w_m_k: f64,
    /// Free/total water mass fraction `X_w in [0, 1]` for bruising moisture accounting.
    pub water_mass_fraction: f64,
    /// Fat-smearing / melting onset temperature `T_fat_melt` [K] (`> 0`).
    pub fat_melt_temp_k: f64,
}

impl FoodCuttingParams {
    /// Validate finiteness and physical positivity of all food cutting parameters.
    pub fn validate(&self) -> Result<(), CuttingError> {
        require_pos(
            "fracture_toughness_gc_j_m2",
            self.fracture_toughness_gc_j_m2,
        )?;
        require_pos("shear_yield_k_pa", self.shear_yield_k_pa)?;
        require_pos("youngs_modulus_e_pa", self.youngs_modulus_e_pa)?;
        require_nonneg("flank_friction_mu", self.flank_friction_mu)?;
        require_nonneg("archard_wear_coeff_inv_pa", self.archard_wear_coeff_inv_pa)?;
        require_pos("edge_radius_ref_m", self.edge_radius_ref_m)?;
        require_unit_interval("taylor_quinney_beta", self.taylor_quinney_beta)?;
        require_pos("density_kg_m3", self.density_kg_m3)?;
        require_pos("specific_heat_j_kg_k", self.specific_heat_j_kg_k)?;
        require_pos(
            "thermal_conductivity_w_m_k",
            self.thermal_conductivity_w_m_k,
        )?;
        require_unit_interval("water_mass_fraction", self.water_mass_fraction)?;
        require_pos("fat_melt_temp_k", self.fat_melt_temp_k)?;
        Ok(())
    }

    /// Construct from a verified `fs-matdb` `kitchen-atkins-cutting-v1` card plus
    /// bulk thermophysical properties `(rho, c_p, k_th, water_fraction, T_fat_melt, beta)`.
    pub fn from_matdb_card(
        card: &ConstitutiveModelCard,
        density_kg_m3: f64,
        specific_heat_j_kg_k: f64,
        thermal_conductivity_w_m_k: f64,
        water_mass_fraction: f64,
        fat_melt_temp_k: f64,
        taylor_quinney_beta: f64,
    ) -> Result<Self, CuttingError> {
        if card.law.0 != ATKINS_CUTTING_LAW_ID {
            return Err(CuttingError::InvalidMaterialCard {
                detail: format!(
                    "expected law `{ATKINS_CUTTING_LAW_ID}`, found `{}`",
                    card.law.0
                ),
            });
        }
        let params = Self {
            fracture_toughness_gc_j_m2: card_param(card, "fracture_toughness_gc", DIMS_TOUGHNESS)?,
            shear_yield_k_pa: card_param(card, "shear_yield_k", DIMS_PRESSURE)?,
            youngs_modulus_e_pa: card_param(card, "youngs_modulus_e", DIMS_PRESSURE)?,
            flank_friction_mu: card_param(card, "flank_friction_mu", Dims::NONE)?,
            archard_wear_coeff_inv_pa: card_param(card, "archard_wear_coeff", DIMS_INV_PRESSURE)?,
            edge_radius_ref_m: card_param(card, "edge_radius_ref_m", DIMS_LENGTH)?,
            taylor_quinney_beta,
            density_kg_m3,
            specific_heat_j_kg_k,
            thermal_conductivity_w_m_k,
            water_mass_fraction,
            fat_melt_temp_k,
        };
        params.validate()?;
        Ok(params)
    }

    /// Uniaxial von Mises yield stress `sigma_y = sqrt(3) * k` [Pa].
    #[must_use]
    pub fn uniaxial_yield_pa(&self) -> f64 {
        det::sqrt(3.0) * self.shear_yield_k_pa
    }

    /// Critical bluntness tip radius `rho_crit = G_c / sigma_y` [m] separating
    /// clean sharp crack propagation from blunt plastic crushing.
    #[must_use]
    pub fn critical_tip_radius_m(&self) -> f64 {
        self.fracture_toughness_gc_j_m2 / self.uniaxial_yield_pa()
    }

    /// Thermal effusivity `e = sqrt(k_th * rho * c_p)` [J / (m^2 K s^(1/2))].
    #[must_use]
    pub fn thermal_effusivity(&self) -> f64 {
        det::sqrt(self.thermal_conductivity_w_m_k * self.density_kg_m3 * self.specific_heat_j_kg_k)
    }

    /// Thermal diffusivity `alpha = k_th / (rho * c_p)` [m^2/s].
    #[must_use]
    pub fn thermal_diffusivity_m2_s(&self) -> f64 {
        self.thermal_conductivity_w_m_k / (self.density_kg_m3 * self.specific_heat_j_kg_k)
    }
}

/// Exact Round-2 Physics #8 Atkins (2004) cutting-work energy partition matching
/// KM6.2's `CuttingWorkRecord`:
/// `W_mech = G_c * Delta_A + Q_fric + W_plast`
/// `Q_thermal = Q_fric + beta * W_plast`
/// `E_nonthermal = G_c * Delta_A + (1 - beta) * W_plast`
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CuttingEnergySplit {
    /// Cut-plane advance area `Delta_A` [m^2].
    pub delta_area_m2: f64,
    /// Pure Mode-I/III fracture surface energy `G_c * Delta_A` [J].
    pub fracture_work_j: f64,
    /// Blade-flank sliding frictional heating `Q_fric(xi, mu)` [J].
    pub friction_heat_j: f64,
    /// Tip-bluntness plastic deformation work `W_plast(rho)` [J].
    pub plastic_work_j: f64,
    /// Taylor-Quinney thermal conversion fraction `beta in [0, 1]`.
    pub plastic_thermal_fraction_beta: f64,
    /// Total mechanical work `W_mech = W_frac + Q_fric + W_plast` [J].
    pub total_mechanical_work_j: f64,
    /// Thermal enthalpy deposit `Q_thermal = Q_fric + beta * W_plast` [J].
    pub thermal_enthalpy_deposit_j: f64,
    /// Non-thermal surface/plastic energy debit `G_c * Delta_A + (1 - beta) * W_plast` [J].
    pub nonthermal_energy_debit_j: f64,
    /// Blade tip radius `rho` [m].
    pub tip_radius_m: f64,
    /// Critical bluntness radius `rho_crit = G_c / sigma_y` [m].
    pub critical_tip_radius_m: f64,
    /// True when `tip_radius_m > critical_tip_radius_m` (blunt crushing regime).
    pub blunt_crushing_regime: bool,
}

impl CuttingEnergySplit {
    /// Construct an exactly closed Round-2 Physics #8 energy split.
    #[must_use]
    pub fn from_components(
        delta_area_m2: f64,
        fracture_work_j: f64,
        friction_heat_j: f64,
        plastic_work_j: f64,
        beta: f64,
        tip_radius_m: f64,
        critical_tip_radius_m: f64,
    ) -> Self {
        let total_mechanical_work_j = fracture_work_j + friction_heat_j + plastic_work_j;
        let thermal_enthalpy_deposit_j = friction_heat_j + beta * plastic_work_j;
        let nonthermal_energy_debit_j = fracture_work_j + (1.0 - beta) * plastic_work_j;
        Self {
            delta_area_m2,
            fracture_work_j,
            friction_heat_j,
            plastic_work_j,
            plastic_thermal_fraction_beta: beta,
            total_mechanical_work_j,
            thermal_enthalpy_deposit_j,
            nonthermal_energy_debit_j,
            tip_radius_m,
            critical_tip_radius_m,
            blunt_crushing_regime: tip_radius_m > critical_tip_radius_m,
        }
    }

    /// Exact energy balance residual `|(Q_thermal + E_nonthermal) - W_mech|` [J].
    #[must_use]
    pub fn closure_residual_j(&self) -> f64 {
        ((self.thermal_enthalpy_deposit_j + self.nonthermal_energy_debit_j)
            - self.total_mechanical_work_j)
            .abs()
    }
}

fn card_param(
    card: &ConstitutiveModelCard,
    name: &str,
    expected_dims: Dims,
) -> Result<f64, CuttingError> {
    let param = card
        .parameters
        .get(name)
        .ok_or_else(|| CuttingError::InvalidMaterialCard {
            detail: format!("card `{}` missing parameter `{name}`", card.law.0),
        })?;
    if param.dims != expected_dims {
        return Err(CuttingError::InvalidMaterialCard {
            detail: format!(
                "parameter `{name}` has dims {:?}, expected {expected_dims:?}",
                param.dims
            ),
        });
    }
    Ok(param.value)
}

pub(crate) fn require_pos(field: &'static str, value: f64) -> Result<(), CuttingError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(CuttingError::InvalidInput {
            field,
            detail: format!("must be finite and > 0, got {value}"),
        })
    }
}

pub(crate) fn require_nonneg(field: &'static str, value: f64) -> Result<(), CuttingError> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(CuttingError::InvalidInput {
            field,
            detail: format!("must be finite and >= 0, got {value}"),
        })
    }
}

pub(crate) fn require_unit_interval(field: &'static str, value: f64) -> Result<(), CuttingError> {
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(())
    } else {
        Err(CuttingError::InvalidInput {
            field,
            detail: format!("must be finite and in [0, 1], got {value}"),
        })
    }
}

pub(crate) fn canonical_f64_word(value: f64) -> u64 {
    if value.to_bits() == (-0.0_f64).to_bits() {
        0.0_f64.to_bits()
    } else {
        value.to_bits()
    }
}

pub(crate) fn decode_finite_f64_word(
    owner: &'static str,
    field: &'static str,
    word: u64,
) -> Result<f64, CuttingError> {
    let val = f64::from_bits(word);
    if !val.is_finite() {
        return Err(CuttingError::StateDecode {
            owner,
            detail: format!("decoded non-finite `{field}` from word 0x{word:016x}"),
        });
    }
    Ok(val)
}
