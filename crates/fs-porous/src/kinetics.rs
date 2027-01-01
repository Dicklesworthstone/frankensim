//! Card-driven non-isothermal condensed-phase and biological kinetics with
//! internal L-stable Rosenbrock (`ROS2`) adaptive subcycling.
//!
//! Chemical and thermal-inactivation eigenvalues up to `10^6 s^-1` are
//! integrated strictly inside each cell step so kinetics stiffness never clamps
//! `fs-system::limit_dt_s`. Every reaction enthalpy `Delta_H_r` is accounted in
//! cell total enthalpy `H_i` (single-accounting First Law), and yeast glucose
//! fermentation closes exact `C6H12O6 -> 2 C2H5OH + 2 CO2` mass and elemental
//! stoichiometry (retaining 51.14% ethanol mass).
//!
//! All transcendentals route strictly through [`fs_math::det`].

use crate::PorousError;
use fs_exec::Cx;
use fs_matdb::{ConstitutiveModelCard, InitialStatePolicy};
use fs_math::det::{exp, ln, pow, sqrt};
use fs_qty::Dims;

/// Universal gas constant [J/(mol K)] (post-2019 SI exact).
pub const UNIVERSAL_GAS_CONSTANT_J_MOL_K: f64 = 8.314_462_618_153_24;
/// Consistent atomic mass of carbon [kg/mol].
pub const ATOMIC_MASS_C_KG_MOL: f64 = 0.012_011;
/// Consistent atomic mass of hydrogen [kg/mol].
pub const ATOMIC_MASS_H_KG_MOL: f64 = 0.001_008;
/// Consistent atomic mass of oxygen [kg/mol].
pub const ATOMIC_MASS_O_KG_MOL: f64 = 0.015_999;
/// Molar mass of ordinary water `H2O` [kg/mol] from atomic weights.
pub const MOLAR_MASS_H2O_KG_MOL: f64 = 2.0 * ATOMIC_MASS_H_KG_MOL + ATOMIC_MASS_O_KG_MOL;
/// Molar mass of carbon dioxide `CO2` [kg/mol].
pub const MOLAR_MASS_CO2_KG_MOL: f64 = ATOMIC_MASS_C_KG_MOL + 2.0 * ATOMIC_MASS_O_KG_MOL;
/// Molar mass of ethanol `C2H5OH` [kg/mol].
pub const MOLAR_MASS_ETOH_KG_MOL: f64 =
    2.0 * ATOMIC_MASS_C_KG_MOL + 6.0 * ATOMIC_MASS_H_KG_MOL + ATOMIC_MASS_O_KG_MOL;
/// Molar mass of D-glucose `C6H12O6` [kg/mol] (`2*M_EtOH + 2*M_CO2` exactly).
pub const MOLAR_MASS_GLUCOSE_KG_MOL: f64 =
    6.0 * ATOMIC_MASS_C_KG_MOL + 12.0 * ATOMIC_MASS_H_KG_MOL + 6.0 * ATOMIC_MASS_O_KG_MOL;
/// Molar mass of dry air [kg/mol].
pub const MOLAR_MASS_AIR_KG_MOL: f64 = 0.028_964_7;

/// Number of scalar fields stored in [`KineticsState`] for durable snapshots.
pub const KINETICS_FIELD_COUNT: usize = 16;
/// Lower temperature bound of FDA Food Code danger zone (`41 F = 5.0 C`) [K].
pub const FDA_DANGER_ZONE_LOW_K: f64 = 278.15;
/// Upper temperature bound of FDA Food Code danger zone (`135 F = 57.222 C`) [K].
pub const FDA_DANGER_ZONE_HIGH_K: f64 = 330.372_222_222_222_2;
/// Expected `fs-matdb` law id for a culinary kinetics pack card.
pub const KINETICS_CARD_LAW_ID: &str = "porous-culinary-kinetics";
/// Supported semantic law version for [`KINETICS_CARD_LAW_ID`].
pub const KINETICS_CARD_LAW_VERSION: u32 = 1;

/// L-stable 2-stage Rosenbrock parameter `gamma = 1 - 1/sqrt(2)`.
const ROS2_GAMMA: f64 = 0.292_893_218_813_452_5;
/// Maximum internal substeps per macro step (bounded cancellation-safe work).
const MAX_SUBSTEPS: u32 = 512;
/// Minimum substep relative to macro step.
const MIN_SUBSTEP_FRACTION: f64 = 1.0e-6;
/// Dimensionless Arrhenius exponent clamp preventing IEEE-754 overflow.
const MAX_EXP_ARG: f64 = 80.0;
const MIN_EXP_ARG: f64 = -700.0;
/// SI molar energy dimensions `J/mol`.
const MOLAR_ENERGY_DIMS: Dims = Dims([2, 1, -2, 0, 0, -1]);
/// SI specific energy dimensions `J/kg`.
const SPECIFIC_ENERGY_DIMS: Dims = Dims([2, 0, -2, 0, 0, 0]);
/// SI inverse time dimensions `1/s`.
const RATE_DIMS: Dims = Dims([0, 0, -1, 0, 0, 0]);
/// SI temperature dimensions `K`.
const TEMP_DIMS: Dims = Dims([0, 0, 0, 1, 0, 0]);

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

/// First- or `n`-th order Arrhenius kinetic parameterization anchored at a
/// reference temperature `T_ref` (`k(T) = k_ref * exp(-(E_a / R) * (1/T - 1/T_ref))`).
///
/// Using `(k_ref, T_ref, E_a)` avoids `10^40` overflow in pre-exponential
/// factors while remaining mathematically identical to `A * exp(-E_a / (R T))`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArrheniusReaction {
    /// Whether this kinetic channel is enabled.
    pub enabled: bool,
    /// Reference rate constant `k(T_ref)` [1/s].
    pub k_ref_per_s: f64,
    /// Reference temperature `T_ref` [K].
    pub t_ref_k: f64,
    /// Activation energy `E_a` [J/mol].
    pub activation_energy_j_mol: f64,
    /// Reaction order `n >= 1.0`.
    pub order: f64,
    /// Reaction enthalpy `Delta_H_r` [J / kg dry solid] (`>0` endothermic, `<0` exothermic).
    pub delta_h_j_per_kg_solid: f64,
}

impl ArrheniusReaction {
    /// Construct a disabled no-op kinetic channel.
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            k_ref_per_s: 0.0,
            t_ref_k: 300.0,
            activation_energy_j_mol: 0.0,
            order: 1.0,
            delta_h_j_per_kg_solid: 0.0,
        }
    }

    /// Validate physical admissibility of parameters.
    pub fn validate(&self, name: &'static str) -> Result<(), PorousError> {
        check_nonneg(name, self.k_ref_per_s)?;
        check_pos(name, self.t_ref_k)?;
        check_nonneg(name, self.activation_energy_j_mol)?;
        check_finite(name, self.order)?;
        if self.order < 1.0 {
            return Err(PorousError::InvalidConfig {
                parameter: name,
                reason: "reaction order must be >= 1.0",
            });
        }
        check_finite(name, self.delta_h_j_per_kg_solid)?;
        Ok(())
    }

    /// Evaluate the Arrhenius rate constant `k(T)` [1/s] deterministically.
    #[must_use]
    pub fn rate_per_s(&self, temperature_k: f64) -> f64 {
        if !self.enabled || self.k_ref_per_s <= 0.0 || temperature_k <= 0.0 {
            return 0.0;
        }
        let exponent = -(self.activation_energy_j_mol / UNIVERSAL_GAS_CONSTANT_J_MOL_K)
            * (1.0 / temperature_k - 1.0 / self.t_ref_k);
        let clamped = exponent.clamp(MIN_EXP_ARG, MAX_EXP_ARG);
        self.k_ref_per_s * exp(clamped)
    }
}

/// Maillard non-enzymatic browning card (`k(T, a_w) = k_arr(T) * f_bell(a_w)`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaillardCard {
    /// Base Arrhenius rate and reaction enthalpy.
    pub reaction: ArrheniusReaction,
    /// Optimal water activity `a_{w,opt}` (typically `0.65 - 0.75`).
    pub optimal_aw: f64,
    /// Bell-curve width `sigma_{a_w}` around `a_{w,opt}`.
    pub aw_sigma: f64,
    /// Saturation CIE color shift `Delta_E_max` at `xi_maillard = 1.0`.
    pub delta_e_max: f64,
}

impl MaillardCard {
    /// Disabled Maillard card.
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            reaction: ArrheniusReaction::disabled(),
            optimal_aw: 0.70,
            aw_sigma: 0.25,
            delta_e_max: 45.0,
        }
    }

    /// Empirical literature baseline for roasted/seared proteins and baked crusts
    /// (van Boekel 2001; Purlis & Salvadori 2009).
    #[must_use]
    pub const fn culinary_default() -> Self {
        Self {
            reaction: ArrheniusReaction {
                enabled: true,
                k_ref_per_s: 0.012,
                t_ref_k: 423.15, // 150 C
                activation_energy_j_mol: 115_000.0,
                order: 1.0,
                delta_h_j_per_kg_solid: 0.0,
            },
            optimal_aw: 0.70,
            aw_sigma: 0.28,
            delta_e_max: 50.0,
        }
    }

    /// Validate parameters.
    pub fn validate(&self) -> Result<(), PorousError> {
        self.reaction.validate("maillard.reaction")?;
        check_pos("maillard.optimal_aw", self.optimal_aw)?;
        if self.optimal_aw >= 1.0 {
            return Err(PorousError::InvalidConfig {
                parameter: "maillard.optimal_aw",
                reason: "optimal_aw must lie in (0, 1)",
            });
        }
        check_pos("maillard.aw_sigma", self.aw_sigma)?;
        check_nonneg("maillard.delta_e_max", self.delta_e_max)?;
        Ok(())
    }

    /// Water-activity bell modulation `f(a_w) in [0, 1]`.
    ///
    /// Maillard condensation (`sugar + amine <-> glycosylamine + H2O`) vanishes at both ends:
    /// dry-limit reactant immobility (`a_w -> 0`) and wet-limit free-water dilution / mass-action
    /// inhibition (`a_w -> 1`, so steamed or boiled food in saturated liquid water does not
    /// brown; Labuza & Saltmarch 1981; van Boekel 2001).
    #[must_use]
    pub fn aw_factor(&self, water_activity: f64) -> f64 {
        let aw = water_activity.clamp(0.0, 1.0);
        if aw <= 0.0 || aw >= 1.0 {
            return 0.0;
        }
        let z = (aw - self.optimal_aw) / self.aw_sigma;
        let bell = exp((-0.5 * z * z).clamp(MIN_EXP_ARG, 0.0));
        // Dry-limit reactant-mobility cutoff: Maillard requires residual moisture.
        let mobility = aw / (aw + 0.05);
        // Wet-limit dilution / mass-action cutoff: free liquid water suppresses Maillard.
        let dilution = (1.0 - aw) / ((1.0 - aw) + 0.015);
        bell * mobility * dilution
    }

    /// Water-activity modulation at temperature `T`. At and below the boiling point it is the
    /// bell of [`Self::aw_factor`]. Its fall on the dry side of the optimum is a storage-
    /// temperature effect (reactant mobility in a glassy matrix), and a surface above the
    /// boiling point is a crust that browns on temperature alone: bread-crust browning follows
    /// an Arrhenius law in crust temperature with no water term (Lebensm.-Wiss. Technol. 1995),
    /// and bakery crusts start to colour once above about 120 C (J. Food Eng. 2010 review).
    /// The dry side therefore rises linearly from the bell at 100 C to its value at the optimum
    /// at 120 C; the wet side (dilution above the optimum) is unchanged at every temperature.
    #[must_use]
    pub fn aw_factor_at(&self, water_activity: f64, temperature_k: f64) -> f64 {
        let f = self.aw_factor(water_activity);
        let aw = water_activity.clamp(0.0, 1.0);
        if aw <= 0.0 || aw >= self.optimal_aw {
            return f;
        }
        let crust = ((temperature_k - MAILLARD_CRUST_FROM_K)
            / (MAILLARD_CRUST_FULL_K - MAILLARD_CRUST_FROM_K))
            .clamp(0.0, 1.0);
        f + crust * (self.aw_factor(self.optimal_aw) - f).max(0.0)
    }

    /// Effective browning rate constant [1/s] at `(T, a_w)`.
    #[must_use]
    pub fn effective_rate_per_s(&self, temperature_k: f64, water_activity: f64) -> f64 {
        self.reaction.rate_per_s(temperature_k) * self.aw_factor_at(water_activity, temperature_k)
    }
}

/// Crust temperature from which Maillard browning starts to lose its dry-side water limit:
/// water's normal boiling point (a surface above it no longer holds liquid water).
const MAILLARD_CRUST_FROM_K: f64 = 373.15;
/// Crust temperature at which browning runs on temperature alone (about 120 C, where bakery
/// crusts begin to colour).
const MAILLARD_CRUST_FULL_K: f64 = 393.15;

/// High-temperature caramelization and pyrolysis/charring kinetics card.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalDegradationCard {
    /// Sugar caramelization kinetics (onset ~160 C).
    pub caramelization: ArrheniusReaction,
    /// Surface pyrolysis / charring kinetics (onset ~220-250 C, exothermic).
    pub pyrolysis: ArrheniusReaction,
}

impl ThermalDegradationCard {
    /// Disabled thermal degradation card.
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            caramelization: ArrheniusReaction::disabled(),
            pyrolysis: ArrheniusReaction::disabled(),
        }
    }

    /// Literature-sourced culinary baseline for caramelization and surface charring.
    #[must_use]
    pub const fn culinary_default() -> Self {
        Self {
            caramelization: ArrheniusReaction {
                enabled: true,
                k_ref_per_s: 0.004,
                t_ref_k: 443.15, // 170 C
                activation_energy_j_mol: 125_000.0,
                order: 1.0,
                delta_h_j_per_kg_solid: 12_000.0,
            },
            pyrolysis: ArrheniusReaction {
                enabled: true,
                k_ref_per_s: 0.0025,
                t_ref_k: 513.15, // 240 C
                activation_energy_j_mol: 150_000.0,
                order: 1.0,
                delta_h_j_per_kg_solid: -150_000.0, // exothermic char oxidation/decomposition
            },
        }
    }

    /// Validate parameters.
    pub fn validate(&self) -> Result<(), PorousError> {
        self.caramelization.validate("degradation.caramelization")?;
        self.pyrolysis.validate("degradation.pyrolysis")?;
        Ok(())
    }
}

/// Meat myofibrillar and connective-tissue protein denaturation card.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProteinDenaturationCard {
    /// Myosin denaturation (~50-60 C).
    pub myosin: ArrheniusReaction,
    /// Actin denaturation (~70-80 C, primary shrinkage & expulsion driver).
    pub actin: ArrheniusReaction,
    /// Collagen-to-gelatin slow braising hydrolysis (~65-85 C).
    pub collagen: ArrheniusReaction,
    /// Volumetric shrinkage coefficient coupled to `d(xi_myosin)` (`>= 0`).
    pub shrinkage_myosin: f64,
    /// Volumetric shrinkage coefficient coupled to `d(xi_actin)` (`>= 0`).
    pub shrinkage_actin: f64,
    /// Volumetric shrinkage coefficient coupled to `d(xi_collagen)` (`>= 0`).
    pub shrinkage_collagen: f64,
}

impl ProteinDenaturationCard {
    /// Disabled protein denaturation card.
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            myosin: ArrheniusReaction::disabled(),
            actin: ArrheniusReaction::disabled(),
            collagen: ArrheniusReaction::disabled(),
            shrinkage_myosin: 0.0,
            shrinkage_actin: 0.0,
            shrinkage_collagen: 0.0,
        }
    }

    /// Empirical beef/poultry muscle protein denaturation card (Wright et al. 1977;
    /// Tornberg 2005; van der Sman 2007).
    #[must_use]
    pub const fn muscle_meat_default() -> Self {
        Self {
            myosin: ArrheniusReaction {
                enabled: true,
                k_ref_per_s: 0.015,
                t_ref_k: 330.15, // 57 C
                activation_energy_j_mol: 260_000.0,
                order: 1.0,
                delta_h_j_per_kg_solid: 4_500.0,
            },
            actin: ArrheniusReaction {
                enabled: true,
                k_ref_per_s: 0.012,
                t_ref_k: 348.15, // 75 C
                activation_energy_j_mol: 340_000.0,
                order: 1.0,
                delta_h_j_per_kg_solid: 5_000.0,
            },
            collagen: ArrheniusReaction {
                enabled: true,
                k_ref_per_s: 0.000_8,
                t_ref_k: 345.15, // 72 C
                activation_energy_j_mol: 140_000.0,
                order: 1.0,
                delta_h_j_per_kg_solid: 3_500.0,
            },
            shrinkage_myosin: 0.08,
            shrinkage_actin: 0.22,
            shrinkage_collagen: 0.06,
        }
    }

    /// Validate parameters.
    pub fn validate(&self) -> Result<(), PorousError> {
        self.myosin.validate("protein.myosin")?;
        self.actin.validate("protein.actin")?;
        self.collagen.validate("protein.collagen")?;
        check_nonneg("protein.shrinkage_myosin", self.shrinkage_myosin)?;
        check_nonneg("protein.shrinkage_actin", self.shrinkage_actin)?;
        check_nonneg("protein.shrinkage_collagen", self.shrinkage_collagen)?;
        if self.shrinkage_myosin + self.shrinkage_actin + self.shrinkage_collagen >= 0.85 {
            return Err(PorousError::InvalidConfig {
                parameter: "protein.shrinkage",
                reason: "total protein volumetric shrinkage cannot reach or exceed 0.85",
            });
        }
        Ok(())
    }
}

/// Two-stage egg white (ovotransferrin 62 C + ovalbumin 82 C syneresis) and egg
/// yolk (65-70 C) coagulation card.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EggCoagulationCard {
    /// Stage 1 egg white: ovotransferrin gelation (~62 C).
    pub ovotransferrin: ArrheniusReaction,
    /// Stage 2 egg white: ovalbumin coagulation & syneresis weeping (~82 C).
    pub ovalbumin: ArrheniusReaction,
    /// Egg yolk lipoprotein coagulation (~65-70 C).
    pub yolk: ArrheniusReaction,
    /// Syneresis shrinkage coefficient driven by stage-2 ovalbumin coagulation.
    pub syneresis_shrinkage: f64,
}

impl EggCoagulationCard {
    /// Disabled egg coagulation card.
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            ovotransferrin: ArrheniusReaction::disabled(),
            ovalbumin: ArrheniusReaction::disabled(),
            yolk: ArrheniusReaction::disabled(),
            syneresis_shrinkage: 0.0,
        }
    }

    /// Two-stage egg white + yolk coagulation baseline (Donovan et al. 1975;
    /// Vega & Mercade-Prieto 2011).
    #[must_use]
    pub const fn egg_default() -> Self {
        Self {
            ovotransferrin: ArrheniusReaction {
                enabled: true,
                k_ref_per_s: 0.015,
                t_ref_k: 335.15, // 62 C
                activation_energy_j_mol: 340_000.0,
                order: 1.0,
                delta_h_j_per_kg_solid: 4_000.0,
            },
            ovalbumin: ArrheniusReaction {
                enabled: true,
                k_ref_per_s: 0.015,
                t_ref_k: 355.15, // 82 C
                activation_energy_j_mol: 380_000.0,
                order: 1.0,
                delta_h_j_per_kg_solid: 6_000.0,
            },
            yolk: ArrheniusReaction {
                enabled: true,
                k_ref_per_s: 0.010,
                t_ref_k: 340.15, // 67 C
                activation_energy_j_mol: 320_000.0,
                order: 1.0,
                delta_h_j_per_kg_solid: 3_000.0,
            },
            syneresis_shrinkage: 0.14,
        }
    }

    /// Validate parameters.
    pub fn validate(&self) -> Result<(), PorousError> {
        self.ovotransferrin.validate("egg.ovotransferrin")?;
        self.ovalbumin.validate("egg.ovalbumin")?;
        self.yolk.validate("egg.yolk")?;
        check_nonneg("egg.syneresis_shrinkage", self.syneresis_shrinkage)?;
        if self.syneresis_shrinkage >= 0.60 {
            return Err(PorousError::InvalidConfig {
                parameter: "egg.syneresis_shrinkage",
                reason: "syneresis_shrinkage must be < 0.60",
            });
        }
        Ok(())
    }
}

/// Starch gelatinization (endothermic, moisture-gated) and post-bake
/// retrogradation (staling) kinetics card.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StarchKineticsCard {
    /// Gelatinization Arrhenius kinetics (~60-75 C, endothermic).
    pub gelatinization: ArrheniusReaction,
    /// Half-saturation dry-basis moisture `X_{w,half}` gating gelatinization.
    pub moisture_half_saturation: f64,
    /// Enable post-bake retrogradation (staling) peaking near `t_retro_opt_k`.
    pub retrogradation_enabled: bool,
    /// Peak retrogradation rate constant [1/s] at `t_retro_opt_k` (~4 C).
    pub k_retro_max_per_s: f64,
    /// Optimal retrogradation temperature [K] (~277.15 K = 4 C).
    pub t_retro_opt_k: f64,
    /// Gaussian width of retrogradation temperature window [K].
    pub t_retro_sigma_k: f64,
}

impl StarchKineticsCard {
    /// Disabled starch kinetics card.
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            gelatinization: ArrheniusReaction::disabled(),
            moisture_half_saturation: 0.30,
            retrogradation_enabled: false,
            k_retro_max_per_s: 0.0,
            t_retro_opt_k: 277.15,
            t_retro_sigma_k: 12.0,
        }
    }

    /// Wheat/potato starch gelatinization & staling baseline (Zanoni et al. 1995;
    /// Zhang & Datta 2006).
    #[must_use]
    pub const fn bakery_potato_default() -> Self {
        Self {
            gelatinization: ArrheniusReaction {
                enabled: true,
                k_ref_per_s: 0.025,
                t_ref_k: 343.15, // 70 C
                activation_energy_j_mol: 138_000.0,
                order: 1.0,
                delta_h_j_per_kg_solid: 14_000.0, // endothermic gelatinization
            },
            moisture_half_saturation: 0.25,
            retrogradation_enabled: true,
            k_retro_max_per_s: 2.0e-5,
            t_retro_opt_k: 277.15, // 4 C peak staling rate
            t_retro_sigma_k: 14.0,
        }
    }

    /// Validate parameters.
    pub fn validate(&self) -> Result<(), PorousError> {
        self.gelatinization.validate("starch.gelatinization")?;
        check_pos(
            "starch.moisture_half_saturation",
            self.moisture_half_saturation,
        )?;
        check_nonneg("starch.k_retro_max_per_s", self.k_retro_max_per_s)?;
        check_pos("starch.t_retro_opt_k", self.t_retro_opt_k)?;
        check_pos("starch.t_retro_sigma_k", self.t_retro_sigma_k)?;
        Ok(())
    }

    /// Effective gelatinization rate constant [1/s] gated by dry-basis moisture.
    #[must_use]
    pub fn gelatinization_rate_per_s(&self, temperature_k: f64, moisture_dry_basis: f64) -> f64 {
        let xw = moisture_dry_basis.max(0.0);
        let gate = xw / (xw + self.moisture_half_saturation);
        self.gelatinization.rate_per_s(temperature_k) * gate
    }

    /// Retrogradation rate constant [1/s] peaking near cool storage (`~4 C`).
    #[must_use]
    pub fn retrogradation_rate_per_s(&self, temperature_k: f64) -> f64 {
        if !self.retrogradation_enabled || self.k_retro_max_per_s <= 0.0 || temperature_k <= 273.15
        {
            return 0.0;
        }
        let z = (temperature_k - self.t_retro_opt_k) / self.t_retro_sigma_k;
        self.k_retro_max_per_s * exp((-0.5 * z * z).clamp(MIN_EXP_ARG, 0.0))
    }
}

/// Vegetable cell-wall pectin thermal softening card.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PectinCard {
    /// Pectin beta-elimination softening kinetics (~85-100 C).
    pub softening: ArrheniusReaction,
}

impl PectinCard {
    /// Disabled pectin softening card.
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            softening: ArrheniusReaction::disabled(),
        }
    }

    /// Empirical vegetable pectin softening baseline (Huang & Bourne 1983).
    #[must_use]
    pub const fn vegetable_default() -> Self {
        Self {
            softening: ArrheniusReaction {
                enabled: true,
                k_ref_per_s: 0.003,
                t_ref_k: 368.15, // 95 C
                activation_energy_j_mol: 105_000.0,
                order: 1.0,
                delta_h_j_per_kg_solid: 0.0,
            },
        }
    }

    /// Validate parameters.
    pub fn validate(&self) -> Result<(), PorousError> {
        self.softening.validate("pectin.softening")
    }
}

/// Rosso cardinal-temperature yeast fermentation (`C6H12O6 -> 2 C2H5OH + 2 CO2`,
/// exothermic `Delta_H_ferm = -50 kJ/mol CO2`), thermal inactivation, and LAB
/// cold-retarding acid development card.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FermentationCard {
    /// Enable yeast glucose fermentation.
    pub yeast_enabled: bool,
    /// Peak glucose consumption rate [mol glucose / (kg dry dough * s)] at `T_opt`.
    pub max_glucose_rate_mol_per_kg_s: f64,
    /// Michaelis-Menten half-saturation sugar mass ratio `K_m` [kg sugar / kg dry solid].
    pub sugar_km_dry_basis: f64,
    /// Rosso minimum yeast fermentation temperature `T_min` [K] (~0 C).
    pub yeast_t_min_k: f64,
    /// Rosso optimal yeast fermentation temperature `T_opt` [K] (~35 C).
    pub yeast_t_opt_k: f64,
    /// Rosso maximum yeast fermentation temperature `T_max` [K] (~55 C).
    pub yeast_t_max_k: f64,
    /// Yeast thermal inactivation Arrhenius kinetics (kill above ~50-60 C).
    pub yeast_inactivation: ArrheniusReaction,
    /// Exothermic fermentation enthalpy [J / mol CO2 produced] (`-50_000.0` default).
    pub delta_h_ferm_j_per_mol_co2: f64,
    /// Enable lactic acid bacteria (LAB) cold-retarding acid progression.
    pub lab_enabled: bool,
    /// Peak LAB acidification rate [1/s] at `lab_t_opt_k`.
    pub lab_max_rate_per_s: f64,
    /// Rosso minimum LAB temperature [K] (~-2 C / 271.15 K for cold-retarding activity).
    pub lab_t_min_k: f64,
    /// Rosso optimal LAB temperature [K] (~30 C).
    pub lab_t_opt_k: f64,
    /// Rosso maximum LAB temperature [K] (~45 C).
    pub lab_t_max_k: f64,
}

impl FermentationCard {
    /// Disabled fermentation card.
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            yeast_enabled: false,
            max_glucose_rate_mol_per_kg_s: 0.0,
            sugar_km_dry_basis: 0.01,
            yeast_t_min_k: 273.15,
            yeast_t_opt_k: 308.15,
            yeast_t_max_k: 328.15,
            yeast_inactivation: ArrheniusReaction::disabled(),
            delta_h_ferm_j_per_mol_co2: -50_000.0,
            lab_enabled: false,
            lab_max_rate_per_s: 0.0,
            lab_t_min_k: 271.15,
            lab_t_opt_k: 303.15,
            lab_t_max_k: 318.15,
        }
    }

    /// Baker's yeast (*S. cerevisiae*) + sourdough LAB cold-retarding baseline
    /// (Rosso et al. 1993; Zhang & Datta 2006; exothermic `-50 kJ/mol CO2`).
    #[must_use]
    pub const fn bread_yeast_default() -> Self {
        Self {
            yeast_enabled: true,
            // 2 g fresh yeast per 100 g flour; the rate goes with the yeast. Measured: 315 g of
            // such dough (64 g water per 100 g flour, 53 % dry) gave 1150-1659 mL CO2 in 4.5 h
            // at 30 C, mean of four 1435 mL (rheofermentometer; Foods 2020, 9(8):1035, sections
            // 2.3.3 and 3.5) = 2.1e-5 mol CO2/(kg_solid s), two per glucose. Over the Rosso
            // factor at 30 C (0.958) and the sugar factor at the preset's 6 % sugar (0.92):
            // 1.2e-5 (0.96e-5 to 1.4e-5), which doubles the dough in about an hour at 30 C.
            max_glucose_rate_mol_per_kg_s: 1.2e-5,
            sugar_km_dry_basis: 0.005,
            yeast_t_min_k: 272.15, // -1 C (nonzero metabolic activity at 4 C cold retard)
            yeast_t_opt_k: 308.15, // 35 C
            yeast_t_max_k: 330.15, // 57 C
            yeast_inactivation: ArrheniusReaction {
                enabled: true,
                k_ref_per_s: 0.03,
                t_ref_k: 331.15, // 58 C thermal death
                activation_energy_j_mol: 360_000.0,
                order: 1.0,
                delta_h_j_per_kg_solid: 0.0,
            },
            delta_h_ferm_j_per_mol_co2: -50_000.0,
            lab_enabled: true,
            lab_max_rate_per_s: 1.5e-4,
            lab_t_min_k: 271.15, // -2 C
            lab_t_opt_k: 303.15, // 30 C
            lab_t_max_k: 318.15, // 45 C
        }
    }

    /// Validate parameters, ensuring ordered Rosso cardinal temperatures.
    pub fn validate(&self) -> Result<(), PorousError> {
        check_nonneg(
            "fermentation.max_glucose_rate_mol_per_kg_s",
            self.max_glucose_rate_mol_per_kg_s,
        )?;
        check_pos("fermentation.sugar_km_dry_basis", self.sugar_km_dry_basis)?;
        validate_cardinal_triplet(
            "fermentation.yeast",
            self.yeast_t_min_k,
            self.yeast_t_opt_k,
            self.yeast_t_max_k,
        )?;
        self.yeast_inactivation
            .validate("fermentation.yeast_inactivation")?;
        check_finite(
            "fermentation.delta_h_ferm_j_per_mol_co2",
            self.delta_h_ferm_j_per_mol_co2,
        )?;
        if self.delta_h_ferm_j_per_mol_co2 > 0.0 {
            return Err(PorousError::InvalidConfig {
                parameter: "fermentation.delta_h_ferm_j_per_mol_co2",
                reason: "yeast fermentation enthalpy must be <= 0 (exothermic)",
            });
        }
        check_nonneg("fermentation.lab_max_rate_per_s", self.lab_max_rate_per_s)?;
        validate_cardinal_triplet(
            "fermentation.lab",
            self.lab_t_min_k,
            self.lab_t_opt_k,
            self.lab_t_max_k,
        )?;
        Ok(())
    }
}

fn validate_cardinal_triplet(
    name: &'static str,
    t_min_k: f64,
    t_opt_k: f64,
    t_max_k: f64,
) -> Result<(), PorousError> {
    check_pos(name, t_min_k)?;
    check_pos(name, t_opt_k)?;
    check_pos(name, t_max_k)?;
    if !(t_min_k < t_opt_k && t_opt_k < t_max_k) {
        return Err(PorousError::InvalidConfig {
            parameter: name,
            reason: "Rosso cardinal temperatures must satisfy 0 < T_min < T_opt < T_max",
        });
    }
    Ok(())
}

/// Exact Rosso et al. (1993) cardinal-temperature modulation factor in `[0, 1]`.
///
/// Returns `0.0` outside `(t_min_k, t_max_k)` and `1.0` identically at
/// `temperature_k == t_opt_k`.
#[must_use]
pub fn rosso_cardinal_factor(temperature_k: f64, t_min_k: f64, t_opt_k: f64, t_max_k: f64) -> f64 {
    if !(temperature_k.is_finite() && t_min_k < t_opt_k && t_opt_k < t_max_k)
        || temperature_k <= t_min_k
        || temperature_k >= t_max_k
    {
        return 0.0;
    }
    let dt_min = temperature_k - t_min_k;
    let dt_max = temperature_k - t_max_k;
    let opt_minus_min = t_opt_k - t_min_k;
    let opt_minus_max = t_opt_k - t_max_k;
    let numerator = dt_max * dt_min * dt_min;
    let denominator = opt_minus_min
        * (opt_minus_min * (temperature_k - t_opt_k)
            - opt_minus_max * (t_opt_k + t_min_k - 2.0 * temperature_k));
    if denominator == 0.0 || !denominator.is_finite() {
        return 0.0;
    }
    (numerator / denominator).clamp(0.0, 1.0)
}

/// USDA FSIS Appendix A pasteurization integral `P_{T_ref}^z` and FDA danger-zone
/// tracking card.
///
/// Strictly `PreOperationalDesignScreen / NoRegulatoryCertification`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MicrobialSafetyCard {
    /// Reference temperature `T_ref` [K].
    pub t_ref_k: f64,
    /// Thermal death-time slope `z` [K].
    pub z_k: f64,
    /// Decimal reduction time `D_ref` at `T_ref` [s].
    pub d_ref_s: f64,
    /// Minimum temperature [K] above which thermal lethality accumulates.
    pub t_lethal_min_k: f64,
    /// Target log10 reduction for design-screen advisory (e.g., `6.5` beef, `7.0` poultry).
    pub target_log10_reduction: f64,
}

impl MicrobialSafetyCard {
    /// USDA FSIS Appendix A beef *Salmonella* 6.5-log10 lethality parameters
    /// (`T_ref = 60.0 C / 140 F`, `z = 5.6 K`, `D_ref = 110.8 s` -> 12 min at 140 F,
    /// ~118 min at 130 F, ~73 s at 150 F).
    #[must_use]
    pub const fn usda_fsis_beef_salmonella() -> Self {
        Self {
            t_ref_k: 333.15,        // 60.0 C (140 F)
            z_k: 5.6,               // K
            d_ref_s: 110.8,         // s (6.5 * D_ref = 720.2 s = 12.0 min at 60 C)
            t_lethal_min_k: 326.15, // 53.0 C (~127.4 F cutoff below 130 F table floor)
            target_log10_reduction: 6.5,
        }
    }

    /// USDA FSIS Appendix A lean poultry *Salmonella* 7.0-log10 lethality parameters
    /// (`T_ref = 70.0 C / 158 F`, `z = 5.5 K`, `D_ref = 2.0 s` -> 14 s at 158 F,
    /// <3 s at 165 F, ~15 min at 140 F).
    #[must_use]
    pub const fn usda_fsis_poultry_salmonella() -> Self {
        Self {
            t_ref_k: 343.15,        // 70.0 C (158 F)
            z_k: 5.5,               // K
            d_ref_s: 2.0,           // s (7.0 * D_ref = 14.0 s at 70 C)
            t_lethal_min_k: 329.15, // 56.0 C
            target_log10_reduction: 7.0,
        }
    }

    /// Validate parameters.
    pub fn validate(&self) -> Result<(), PorousError> {
        check_pos("safety.t_ref_k", self.t_ref_k)?;
        check_pos("safety.z_k", self.z_k)?;
        check_pos("safety.d_ref_s", self.d_ref_s)?;
        check_pos("safety.t_lethal_min_k", self.t_lethal_min_k)?;
        check_pos("safety.target_log10_reduction", self.target_log10_reduction)?;
        Ok(())
    }

    /// Instantaneous lethality rate `10^((T - T_ref) / z)` [s_eq / s].
    #[must_use]
    pub fn lethality_rate(&self, temperature_k: f64) -> f64 {
        if !temperature_k.is_finite() || temperature_k < self.t_lethal_min_k {
            return 0.0;
        }
        let exponent = ((temperature_k - self.t_ref_k) / self.z_k).clamp(-30.0, 12.0);
        pow(10.0, exponent)
    }

    /// Log10 reduction `Delta log10 N = P_{T_ref}^z / D_ref` for accumulated
    /// equivalent time `p_value_s` [s].
    #[must_use]
    pub fn log10_reduction(&self, p_value_s: f64) -> f64 {
        if !p_value_s.is_finite() || p_value_s <= 0.0 {
            return 0.0;
        }
        p_value_s / self.d_ref_s
    }

    /// Required isothermal dwell time [s] to achieve `target_log10_reduction` at
    /// constant `temperature_k`.
    pub fn required_isothermal_dwell_s(&self, temperature_k: f64) -> Result<f64, PorousError> {
        self.validate()?;
        check_pos("temperature_k", temperature_k)?;
        let rate = self.lethality_rate(temperature_k);
        if rate <= 0.0 {
            return Err(PorousError::InvalidScalar {
                quantity: "temperature_k",
                value: temperature_k,
                reason: "temperature is below lethal threshold t_lethal_min_k",
            });
        }
        Ok((self.target_log10_reduction * self.d_ref_s) / rate)
    }
}

/// Integrate `P_{T_ref}^z` over `[t, t + dt_s]` using Simpson's rule across a
/// linear temperature ramp `temp_start_k -> temp_end_k`.
pub fn pasteurization_step_s(
    card: &MicrobialSafetyCard,
    temp_start_k: f64,
    temp_end_k: f64,
    dt_s: f64,
) -> Result<f64, PorousError> {
    card.validate()?;
    check_pos("temp_start_k", temp_start_k)?;
    check_pos("temp_end_k", temp_end_k)?;
    check_nonneg("dt_s", dt_s)?;
    if dt_s == 0.0 {
        return Ok(0.0);
    }
    let t_mid = 0.5 * (temp_start_k + temp_end_k);
    let r0 = card.lethality_rate(temp_start_k);
    let rm = card.lethality_rate(t_mid);
    let r1 = card.lethality_rate(temp_end_k);
    Ok((dt_s / 6.0) * (r0 + 4.0 * rm + r1))
}

/// Gordon-Taylor crust glass-transition card `T_g(w_w)` strictly parameterized
/// on wet-basis moisture mass fraction `w_w = X_w / (1 + X_w)` (never `a_w`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GordonTaylorCard {
    /// Dry amorphous solid glass-transition temperature `T_{g,s}` [K] (e.g. `430 K`).
    pub tg_solid_k: f64,
    /// Amorphous water glass-transition temperature `T_{g,w}` [K] (`136.0 K`).
    pub tg_water_k: f64,
    /// Gordon-Taylor interaction constant `k_GT > 0` (typically `4.5 - 6.5`).
    pub k_gt: f64,
}

impl GordonTaylorCard {
    /// Starch/bread/fried-potato crust baseline (Roos 1995; Roudaut et al. 2004).
    #[must_use]
    pub const fn starch_crust_default() -> Self {
        Self {
            tg_solid_k: 430.0,
            tg_water_k: 136.0,
            k_gt: 5.2,
        }
    }

    /// Validate parameters.
    pub fn validate(&self) -> Result<(), PorousError> {
        check_pos("gordon_taylor.tg_solid_k", self.tg_solid_k)?;
        check_pos("gordon_taylor.tg_water_k", self.tg_water_k)?;
        check_pos("gordon_taylor.k_gt", self.k_gt)?;
        if self.tg_solid_k <= self.tg_water_k {
            return Err(PorousError::InvalidConfig {
                parameter: "gordon_taylor",
                reason: "tg_solid_k must exceed tg_water_k",
            });
        }
        Ok(())
    }
}

/// Evaluate Gordon-Taylor glass-transition temperature `T_g(w_w)` [K] from
/// dry-basis moisture content `X_w` [kg water / kg dry solid] via exact
/// wet-basis conversion `w_w = X_w / (1 + X_w)`.
pub fn gordon_taylor_tg_k(
    card: &GordonTaylorCard,
    moisture_dry_basis: f64,
) -> Result<f64, PorousError> {
    card.validate()?;
    check_nonneg("moisture_dry_basis", moisture_dry_basis)?;
    let w_w = moisture_dry_basis / (1.0 + moisture_dry_basis);
    let w_s = 1.0 - w_w;
    let denom = w_s + card.k_gt * w_w;
    Ok((w_s * card.tg_solid_k + card.k_gt * w_w * card.tg_water_k) / denom)
}

/// Evaluate crust crispness margin `Delta_T_crisp = T_g(w_{w,crust}) - T_crust` [K].
///
/// Positive margin indicates a glassy/crisp crust; negative margin indicates
/// rubbery/soggy collapse.
pub fn crust_crispness_margin_k(
    card: &GordonTaylorCard,
    moisture_dry_basis: f64,
    crust_temp_k: f64,
) -> Result<f64, PorousError> {
    check_pos("crust_temp_k", crust_temp_k)?;
    let tg = gordon_taylor_tg_k(card, moisture_dry_basis)?;
    Ok(tg - crust_temp_k)
}

/// Complete card-driven culinary kinetics pack for a porous body.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KineticsPack {
    /// Maillard browning card.
    pub maillard: MaillardCard,
    /// Caramelization & pyrolysis card.
    pub degradation: ThermalDegradationCard,
    /// Muscle protein denaturation card.
    pub protein: ProteinDenaturationCard,
    /// Two-stage egg white + yolk coagulation card.
    pub egg: EggCoagulationCard,
    /// Starch gelatinization & retrogradation card.
    pub starch: StarchKineticsCard,
    /// Vegetable pectin softening card.
    pub pectin: PectinCard,
    /// Rosso yeast fermentation & LAB cold-retarding card.
    pub fermentation: FermentationCard,
    /// USDA FSIS pasteurization & FDA danger-zone card.
    pub safety: MicrobialSafetyCard,
    /// Gordon-Taylor crust glass-transition card.
    pub gordon_taylor: GordonTaylorCard,
    /// Relative tolerance for internal adaptive ROS2 kinetics subcycling.
    pub subcycle_rtol: f64,
    /// Absolute tolerance for internal adaptive ROS2 kinetics subcycling.
    pub subcycle_atol: f64,
}

impl KineticsPack {
    /// Inert benchmark pack (all reactions disabled; retains safety & Gordon-Taylor probes).
    #[must_use]
    pub const fn inert() -> Self {
        Self {
            maillard: MaillardCard::disabled(),
            degradation: ThermalDegradationCard::disabled(),
            protein: ProteinDenaturationCard::disabled(),
            egg: EggCoagulationCard::disabled(),
            starch: StarchKineticsCard::disabled(),
            pectin: PectinCard::disabled(),
            fermentation: FermentationCard::disabled(),
            safety: MicrobialSafetyCard::usda_fsis_beef_salmonella(),
            gordon_taylor: GordonTaylorCard::starch_crust_default(),
            subcycle_rtol: 1.0e-6,
            subcycle_atol: 1.0e-9,
        }
    }

    /// Whether every chemical/denaturation/fermentation reaction in this pack is disabled.
    #[must_use]
    pub(crate) const fn is_chemically_inert(&self) -> bool {
        !self.maillard.reaction.enabled
            && !self.degradation.caramelization.enabled
            && !self.degradation.pyrolysis.enabled
            && !self.protein.myosin.enabled
            && !self.protein.actin.enabled
            && !self.protein.collagen.enabled
            && !self.egg.ovotransferrin.enabled
            && !self.egg.ovalbumin.enabled
            && !self.egg.yolk.enabled
            && !self.starch.gelatinization.enabled
            && !self.starch.retrogradation_enabled
            && !self.pectin.softening.enabled
            && !self.fermentation.yeast_enabled
            && !self.fermentation.lab_enabled
            && !self.fermentation.yeast_inactivation.enabled
    }

    /// Beef/braise preset (Maillard + degradation + myosin/actin/collagen + USDA beef safety).
    #[must_use]
    pub const fn beef_steak() -> Self {
        Self {
            maillard: MaillardCard::culinary_default(),
            degradation: ThermalDegradationCard::culinary_default(),
            protein: ProteinDenaturationCard::muscle_meat_default(),
            egg: EggCoagulationCard::disabled(),
            starch: StarchKineticsCard::disabled(),
            pectin: PectinCard::disabled(),
            fermentation: FermentationCard::disabled(),
            safety: MicrobialSafetyCard::usda_fsis_beef_salmonella(),
            gordon_taylor: GordonTaylorCard::starch_crust_default(),
            subcycle_rtol: 1.0e-6,
            subcycle_atol: 1.0e-9,
        }
    }

    /// Poultry preset (Maillard + muscle protein + USDA poultry 7-log10 safety).
    #[must_use]
    pub const fn poultry_breast() -> Self {
        let mut pack = Self::beef_steak();
        pack.safety = MicrobialSafetyCard::usda_fsis_poultry_salmonella();
        pack
    }

    /// Whole-egg preset (2-stage ovotransferrin/ovalbumin + yolk).
    #[must_use]
    pub const fn egg_whole() -> Self {
        Self {
            maillard: MaillardCard::disabled(),
            degradation: ThermalDegradationCard::disabled(),
            protein: ProteinDenaturationCard::disabled(),
            egg: EggCoagulationCard::egg_default(),
            starch: StarchKineticsCard::disabled(),
            pectin: PectinCard::disabled(),
            fermentation: FermentationCard::disabled(),
            safety: MicrobialSafetyCard::usda_fsis_poultry_salmonella(),
            gordon_taylor: GordonTaylorCard::starch_crust_default(),
            subcycle_rtol: 1.0e-6,
            subcycle_atol: 1.0e-9,
        }
    }

    /// Deep-fried / roasted potato preset (Maillard + starch + pectin + Gordon-Taylor crust).
    #[must_use]
    pub const fn potato_fry() -> Self {
        Self {
            maillard: MaillardCard::culinary_default(),
            degradation: ThermalDegradationCard::culinary_default(),
            protein: ProteinDenaturationCard::disabled(),
            egg: EggCoagulationCard::disabled(),
            starch: StarchKineticsCard::bakery_potato_default(),
            pectin: PectinCard::vegetable_default(),
            fermentation: FermentationCard::disabled(),
            safety: MicrobialSafetyCard::usda_fsis_beef_salmonella(),
            gordon_taylor: GordonTaylorCard::starch_crust_default(),
            subcycle_rtol: 1.0e-6,
            subcycle_atol: 1.0e-9,
        }
    }

    /// Yeast bread dough preset (Maillard + caramelization + starch + Rosso yeast + LAB).
    #[must_use]
    pub const fn bread_dough() -> Self {
        Self {
            maillard: MaillardCard::culinary_default(),
            degradation: ThermalDegradationCard::culinary_default(),
            protein: ProteinDenaturationCard::disabled(),
            egg: EggCoagulationCard::disabled(),
            starch: StarchKineticsCard::bakery_potato_default(),
            pectin: PectinCard::disabled(),
            fermentation: FermentationCard::bread_yeast_default(),
            safety: MicrobialSafetyCard::usda_fsis_beef_salmonella(),
            gordon_taylor: GordonTaylorCard::starch_crust_default(),
            subcycle_rtol: 1.0e-6,
            subcycle_atol: 1.0e-9,
        }
    }

    /// Load a validated [`KineticsPack`] from an immutable `fs-matdb`
    /// `ConstitutiveModelCard` (`law = "porous-culinary-kinetics"`, `law_version = 1`),
    /// overriding fields declared on the card over `base`.
    pub fn from_card_with_base(
        card: &ConstitutiveModelCard,
        mut base: Self,
    ) -> Result<Self, PorousError> {
        card.validate().map_err(|_| PorousError::InvalidCard {
            context: "kinetics",
            reason: "ConstitutiveModelCard failed fs-matdb validation",
        })?;
        if card.law.0 != KINETICS_CARD_LAW_ID {
            return Err(PorousError::InvalidCard {
                context: "kinetics.law",
                reason: "expected law id `porous-culinary-kinetics`",
            });
        }
        if card.law_version != KINETICS_CARD_LAW_VERSION {
            return Err(PorousError::InvalidCard {
                context: "kinetics.law_version",
                reason: "expected law_version == 1",
            });
        }
        if card.initial_state != InitialStatePolicy::ZeroInternalState {
            return Err(PorousError::InvalidCard {
                context: "kinetics.initial_state",
                reason: "kinetics card requires ZeroInternalState policy",
            });
        }
        apply_optional_card_param(card, "maillard_k_ref", RATE_DIMS, |v| {
            base.maillard.reaction.enabled = v > 0.0;
            base.maillard.reaction.k_ref_per_s = v;
        })?;
        apply_optional_card_param(card, "maillard_ea", MOLAR_ENERGY_DIMS, |v| {
            base.maillard.reaction.activation_energy_j_mol = v;
        })?;
        apply_optional_card_param(card, "maillard_t_ref", TEMP_DIMS, |v| {
            base.maillard.reaction.t_ref_k = v;
        })?;
        apply_optional_card_param(card, "starch_gel_dh", SPECIFIC_ENERGY_DIMS, |v| {
            base.starch.gelatinization.delta_h_j_per_kg_solid = v;
        })?;
        apply_optional_card_param(card, "ferm_delta_h_co2", MOLAR_ENERGY_DIMS, |v| {
            base.fermentation.delta_h_ferm_j_per_mol_co2 = v;
        })?;
        apply_optional_card_param(card, "tg_solid_k", TEMP_DIMS, |v| {
            base.gordon_taylor.tg_solid_k = v;
        })?;
        apply_optional_card_param(card, "k_gt", Dims::NONE, |v| {
            base.gordon_taylor.k_gt = v;
        })?;
        base.validate()?;
        Ok(base)
    }

    /// Validate all kinetic sub-cards and tolerances.
    pub fn validate(&self) -> Result<(), PorousError> {
        self.maillard.validate()?;
        self.degradation.validate()?;
        self.protein.validate()?;
        self.egg.validate()?;
        self.starch.validate()?;
        self.pectin.validate()?;
        self.fermentation.validate()?;
        self.safety.validate()?;
        self.gordon_taylor.validate()?;
        check_pos("kinetics.subcycle_rtol", self.subcycle_rtol)?;
        check_pos("kinetics.subcycle_atol", self.subcycle_atol)?;
        Ok(())
    }

    /// Condensed-phase reaction enthalpy `sum_r Delta_H_r * xi_r` [J / kg dry solid]
    /// included directly inside total cell enthalpy `H_i` (single accounting).
    #[must_use]
    pub fn reaction_enthalpy_j_per_kg_solid(&self, state: &KineticsState) -> f64 {
        self.maillard.reaction.delta_h_j_per_kg_solid * state.maillard
            + self.degradation.caramelization.delta_h_j_per_kg_solid * state.caramelization
            + self.degradation.pyrolysis.delta_h_j_per_kg_solid * state.pyrolysis
            + self.protein.myosin.delta_h_j_per_kg_solid * state.myosin
            + self.protein.actin.delta_h_j_per_kg_solid * state.actin
            + self.protein.collagen.delta_h_j_per_kg_solid * state.collagen
            + self.egg.ovotransferrin.delta_h_j_per_kg_solid * state.egg_ovotransferrin
            + self.egg.ovalbumin.delta_h_j_per_kg_solid * state.egg_ovalbumin
            + self.egg.yolk.delta_h_j_per_kg_solid * state.egg_yolk
            + self.starch.gelatinization.delta_h_j_per_kg_solid * state.starch_gelatinization
            + self.pectin.softening.delta_h_j_per_kg_solid * state.pectin_softening
    }
}

fn apply_optional_card_param(
    card: &ConstitutiveModelCard,
    name: &'static str,
    expected_dims: Dims,
    mut apply: impl FnMut(f64),
) -> Result<(), PorousError> {
    if let Some(param) = card.parameters.get(name) {
        if param.dims != expected_dims {
            return Err(PorousError::InvalidCard {
                context: name,
                reason: "parameter SI dimensions mismatch",
            });
        }
        check_finite(name, param.value)?;
        apply(param.value);
    }
    Ok(())
}

/// Per-cell non-isothermal chemical, biological, and safety kinetic state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KineticsState {
    /// Maillard browning extent in `[0, 1]`.
    pub maillard: f64,
    /// Sugar caramelization extent in `[0, 1]`.
    pub caramelization: f64,
    /// Surface pyrolysis / charring extent in `[0, 1]`.
    pub pyrolysis: f64,
    /// Myosin denaturation extent in `[0, 1]`.
    pub myosin: f64,
    /// Actin denaturation extent in `[0, 1]`.
    pub actin: f64,
    /// Collagen-to-gelatin conversion extent in `[0, 1]`.
    pub collagen: f64,
    /// Stage-1 egg white ovotransferrin coagulation extent in `[0, 1]`.
    pub egg_ovotransferrin: f64,
    /// Stage-2 egg white ovalbumin coagulation / syneresis extent in `[0, 1]`.
    pub egg_ovalbumin: f64,
    /// Egg yolk coagulation extent in `[0, 1]`.
    pub egg_yolk: f64,
    /// Starch gelatinization extent in `[0, 1]`.
    pub starch_gelatinization: f64,
    /// Post-bake starch retrogradation (staling) extent in `[0, 1]`.
    pub starch_retrogradation: f64,
    /// Vegetable pectin cell-wall softening extent in `[0, 1]`.
    pub pectin_softening: f64,
    /// Viable yeast fraction in `[0, 1]` (starts at `1.0`; decays thermally).
    pub yeast_viability: f64,
    /// Lactic acid bacteria (LAB) cold-retarding acid development extent in `[0, 1]`.
    pub lab_acid: f64,
    /// Cumulative USDA FSIS pasteurization integral `P_{T_ref}^z` [s].
    pub pasteurization_s: f64,
    /// Cumulative FDA Food Code danger-zone residence time (`41-135 F`) [s].
    pub fda_danger_zone_s: f64,
}

impl Default for KineticsState {
    fn default() -> Self {
        Self::fresh()
    }
}

impl KineticsState {
    /// Virgin uncooked food state (`xi = 0`, viable yeast `1.0`, zero lethality).
    #[must_use]
    pub const fn fresh() -> Self {
        Self {
            maillard: 0.0,
            caramelization: 0.0,
            pyrolysis: 0.0,
            myosin: 0.0,
            actin: 0.0,
            collagen: 0.0,
            egg_ovotransferrin: 0.0,
            egg_ovalbumin: 0.0,
            egg_yolk: 0.0,
            starch_gelatinization: 0.0,
            starch_retrogradation: 0.0,
            pectin_softening: 0.0,
            yeast_viability: 1.0,
            lab_acid: 0.0,
            pasteurization_s: 0.0,
            fda_danger_zone_s: 0.0,
        }
    }

    /// Validate all extents lie in `[0, 1]` and integrals are finite nonnegative.
    pub fn validate(&self) -> Result<(), PorousError> {
        let unit_fields = [
            ("maillard", self.maillard),
            ("caramelization", self.caramelization),
            ("pyrolysis", self.pyrolysis),
            ("myosin", self.myosin),
            ("actin", self.actin),
            ("collagen", self.collagen),
            ("egg_ovotransferrin", self.egg_ovotransferrin),
            ("egg_ovalbumin", self.egg_ovalbumin),
            ("egg_yolk", self.egg_yolk),
            ("starch_gelatinization", self.starch_gelatinization),
            ("starch_retrogradation", self.starch_retrogradation),
            ("pectin_softening", self.pectin_softening),
            ("yeast_viability", self.yeast_viability),
            ("lab_acid", self.lab_acid),
        ];
        for (name, v) in unit_fields {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(PorousError::InvalidScalar {
                    quantity: name,
                    value: v,
                    reason: "kinetic extent must be finite and in [0, 1]",
                });
            }
        }
        check_nonneg("pasteurization_s", self.pasteurization_s)?;
        check_nonneg("fda_danger_zone_s", self.fda_danger_zone_s)?;
        Ok(())
    }

    /// Encode all 16 kinetic fields deterministically as `u64` IEEE-754 words.
    pub fn encode_words(&self, words: &mut Vec<u64>) {
        let vals = [
            self.maillard,
            self.caramelization,
            self.pyrolysis,
            self.myosin,
            self.actin,
            self.collagen,
            self.egg_ovotransferrin,
            self.egg_ovalbumin,
            self.egg_yolk,
            self.starch_gelatinization,
            self.starch_retrogradation,
            self.pectin_softening,
            self.yeast_viability,
            self.lab_acid,
            self.pasteurization_s,
            self.fda_danger_zone_s,
        ];
        words.extend(vals.iter().map(|v| v.to_bits()));
    }

    /// Decode and validate a 16-word slice written by [`Self::encode_words`].
    #[must_use]
    pub fn decode_words(words: &[u64]) -> Option<Self> {
        if words.len() != 16 {
            return None;
        }
        let state = Self {
            maillard: f64::from_bits(words[0]),
            caramelization: f64::from_bits(words[1]),
            pyrolysis: f64::from_bits(words[2]),
            myosin: f64::from_bits(words[3]),
            actin: f64::from_bits(words[4]),
            collagen: f64::from_bits(words[5]),
            egg_ovotransferrin: f64::from_bits(words[6]),
            egg_ovalbumin: f64::from_bits(words[7]),
            egg_yolk: f64::from_bits(words[8]),
            starch_gelatinization: f64::from_bits(words[9]),
            starch_retrogradation: f64::from_bits(words[10]),
            pectin_softening: f64::from_bits(words[11]),
            yeast_viability: f64::from_bits(words[12]),
            lab_acid: f64::from_bits(words[13]),
            pasteurization_s: f64::from_bits(words[14]),
            fda_danger_zone_s: f64::from_bits(words[15]),
        };
        state.validate().ok().map(|()| state)
    }

    /// CIE color shift `Delta_E` under `card`.
    #[must_use]
    pub fn maillard_delta_e(&self, card: &MaillardCard) -> f64 {
        card.delta_e_max * self.maillard
    }
}

/// Output of one internal stiff-subcycled cell kinetics integration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KineticsStepOutput {
    /// Updated cell kinetic state.
    pub state: KineticsState,
    /// Fermentable glucose (`C6H12O6`) mass consumed during the step [kg] (`>= 0`).
    pub dm_sugar_consumed_kg: f64,
    /// Liquid ethanol (`C2H5OH`) mass produced (`51.14%` of glucose) [kg] (`>= 0`).
    pub dm_etoh_produced_kg: f64,
    /// Carbon dioxide (`CO2`) mass produced (`48.86%` of glucose) [kg] (`>= 0`).
    pub dm_co2_produced_kg: f64,
    /// Denaturation / syneresis volumetric contraction increment (`<= 0`).
    pub d_shrink_strain: f64,
    /// Number of internal Rosenbrock substeps executed.
    pub substeps_taken: u32,
}

/// Integrate one scalar reaction `dxi/dt = rate * (1 - xi)^order` over `h` via
/// L-stable 2-stage Rosenbrock (`ROS2`) with exact 1st-order analytical fallback
/// for extreme stiffness. Returns `(xi_new, error_est)`.
fn ros2_progress_step(xi: f64, rate: f64, order: f64, h: f64) -> (f64, f64) {
    if rate <= 0.0 || h <= 0.0 || xi >= 1.0 {
        return (xi.clamp(0.0, 1.0), 0.0);
    }
    let rem = (1.0 - xi).max(0.0);
    if (order - 1.0).abs() <= 1.0e-12 {
        // Exact solution for linear first-order kinetics is L-stable for all k*h in [0, inf).
        let decay = exp((-rate * h).clamp(MIN_EXP_ARG, 0.0));
        let xi_new = (1.0 - rem * decay).clamp(0.0, 1.0);
        return (xi_new, 0.0);
    }
    let f0 = rate * pow(rem, order);
    let jac = -rate * order * pow(rem, order - 1.0);
    let denom = 1.0 - ROS2_GAMMA * h * jac;
    let k1 = f0 / denom;
    let rem1 = (1.0 - (xi + h * k1)).max(0.0);
    let f1 = rate * pow(rem1, order);
    let k2 = (f1 - 2.0 * k1) / denom;
    let xi_new = (xi + 0.5 * h * (3.0 * k1 + k2)).clamp(0.0, 1.0);
    let err = 0.5 * h * (k1 + k2).abs();
    (xi_new, err)
}

/// Integrate Michaelis-Menten glucose consumption
/// `dm/dt = -r_max * m / (m + k_m_kg)` via L-stable 2-stage Rosenbrock (`ROS2`).
fn ros2_michaelis_menten_decay(
    m_sugar: f64,
    max_mass_rate_kg_s: f64,
    km_kg: f64,
    h: f64,
) -> (f64, f64) {
    if m_sugar <= 0.0 || max_mass_rate_kg_s <= 0.0 || h <= 0.0 {
        return (m_sugar.max(0.0), 0.0);
    }
    let eval_f = |m: f64| -> f64 {
        let m_pos = m.max(0.0);
        -max_mass_rate_kg_s * m_pos / (m_pos + km_kg)
    };
    let denom_m = m_sugar + km_kg;
    let f0 = -max_mass_rate_kg_s * m_sugar / denom_m;
    let jac = -max_mass_rate_kg_s * km_kg / (denom_m * denom_m);
    let lhs = 1.0 - ROS2_GAMMA * h * jac;
    let k1 = f0 / lhs;
    let f1 = eval_f(m_sugar + h * k1);
    let k2 = (f1 - 2.0 * k1) / lhs;
    let m_new = (m_sugar + 0.5 * h * (3.0 * k1 + k2)).clamp(0.0, m_sugar);
    let err = 0.5 * h * (k1 + k2).abs();
    (m_new, err)
}

/// Integrate retrogradation `d(xi_r)/dt = k_r * max(xi_gel - xi_r, 0)` over `h`.
fn integrate_retrogradation(xi_retro: f64, xi_gel: f64, k_retro: f64, h: f64) -> f64 {
    if k_retro <= 0.0 || h <= 0.0 || xi_retro >= xi_gel {
        return xi_retro.clamp(0.0, 1.0);
    }
    let gap = (xi_gel - xi_retro).max(0.0);
    let decay = exp((-k_retro * h).clamp(MIN_EXP_ARG, 0.0));
    (xi_gel - gap * decay).clamp(0.0, 1.0)
}

/// Advance all chemical, biological, and safety kinetics for one cell across
/// `[t, t + dt_s]` using adaptive L-stable Rosenbrock (`ROS2`) internal
/// subcycling.
///
/// Guarantees:
/// - Never leaks `10^6 s^-1` stiffness to the macro time step `dt_s`.
/// - Preserves exact glucose fermentation stoichiometry
///   `dm_etoh_produced_kg + dm_co2_produced_kg == dm_sugar_consumed_kg`
///   (`C6H12O6 -> 2 C2H5OH + 2 CO2`).
/// - Polls `cx.checkpoint()` on entry and every bounded substep.
#[allow(clippy::too_many_arguments)]
pub fn integrate_kinetics_subcycled(
    pack: &KineticsPack,
    old: &KineticsState,
    temperature_k: f64,
    water_activity: f64,
    moisture_dry_basis: f64,
    m_solid_kg: f64,
    m_sugar_kg: f64,
    dt_s: f64,
    cx: &Cx<'_>,
) -> Result<KineticsStepOutput, PorousError> {
    integrate_kinetics_subcycled_at(
        pack,
        old,
        temperature_k,
        temperature_k,
        water_activity,
        moisture_dry_basis,
        m_solid_kg,
        m_sugar_kg,
        dt_s,
        cx,
    )
}

/// Same as [`integrate_kinetics_subcycled`], evaluating surface Maillard browning at
/// `maillard_temp_k` (the reconstructed exposed face temperature for boundary cells) while
/// keeping bulk denaturation, starch, microbial pasteurization, and danger-zone kinetics on
/// cell-center `temperature_k`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn integrate_kinetics_subcycled_at(
    pack: &KineticsPack,
    old: &KineticsState,
    temperature_k: f64,
    maillard_temp_k: f64,
    water_activity: f64,
    moisture_dry_basis: f64,
    m_solid_kg: f64,
    m_sugar_kg: f64,
    dt_s: f64,
    cx: &Cx<'_>,
) -> Result<KineticsStepOutput, PorousError> {
    cx.checkpoint()?;
    pack.validate()?;
    old.validate()?;
    check_pos("temperature_k", temperature_k)?;
    check_pos("maillard_temp_k", maillard_temp_k)?;
    check_finite("water_activity", water_activity)?;
    if !(0.0..=1.0).contains(&water_activity) {
        return Err(PorousError::InvalidScalar {
            quantity: "water_activity",
            value: water_activity,
            reason: "must lie in [0, 1]",
        });
    }
    check_nonneg("moisture_dry_basis", moisture_dry_basis)?;
    check_nonneg("m_solid_kg", m_solid_kg)?;
    check_nonneg("m_sugar_kg", m_sugar_kg)?;
    check_nonneg("dt_s", dt_s)?;

    if dt_s == 0.0 {
        return Ok(KineticsStepOutput {
            state: *old,
            dm_sugar_consumed_kg: 0.0,
            dm_etoh_produced_kg: 0.0,
            dm_co2_produced_kg: 0.0,
            d_shrink_strain: 0.0,
            substeps_taken: 0,
        });
    }

    let rates = evaluate_cell_rates(
        pack,
        temperature_k,
        maillard_temp_k,
        water_activity,
        moisture_dry_basis,
    );
    let mut state = *old;
    let mut sugar_rem = m_sugar_kg;
    let km_kg = (pack.fermentation.sugar_km_dry_basis * m_solid_kg).max(1.0e-9);

    let mut t_elapsed = 0.0;
    let mut h = initial_substep(dt_s, &rates);
    let h_min = (dt_s * MIN_SUBSTEP_FRACTION).max(1.0e-12);
    let mut substeps_taken: u32 = 0;

    while t_elapsed < dt_s && substeps_taken < MAX_SUBSTEPS {
        cx.checkpoint()?;
        let remaining = dt_s - t_elapsed;
        let step_h = if substeps_taken + 1 == MAX_SUBSTEPS {
            remaining
        } else {
            h.min(remaining)
        };
        let (trial_state, trial_sugar, max_err) =
            advance_ros2_substep(pack, &state, sugar_rem, m_solid_kg, km_kg, &rates, step_h);

        let tol = pack.subcycle_atol + pack.subcycle_rtol;
        if max_err <= tol || step_h <= h_min || substeps_taken + 1 == MAX_SUBSTEPS {
            state = trial_state;
            sugar_rem = trial_sugar;
            t_elapsed += step_h;
            substeps_taken += 1;
            if max_err > 0.0 {
                let factor = (0.9 * sqrt(tol / max_err)).clamp(0.5, 2.5);
                h = (step_h * factor).max(h_min);
            } else {
                h = (step_h * 2.0).min(dt_s);
            }
        } else {
            let factor = (0.8 * sqrt(tol / max_err)).clamp(0.2, 0.5);
            h = (step_h * factor).max(h_min);
        }
    }

    // Exact pasteurization integral and FDA danger-zone accumulator over macro dt_s.
    state.pasteurization_s +=
        pasteurization_step_s(&pack.safety, temperature_k, temperature_k, dt_s)?;
    if temperature_k > FDA_DANGER_ZONE_LOW_K && temperature_k < FDA_DANGER_ZONE_HIGH_K {
        state.fda_danger_zone_s += dt_s;
    }

    let dm_sugar_consumed_kg = (m_sugar_kg - sugar_rem).max(0.0);
    let dm_etoh_produced_kg =
        dm_sugar_consumed_kg * (2.0 * MOLAR_MASS_ETOH_KG_MOL / MOLAR_MASS_GLUCOSE_KG_MOL);
    let dm_co2_produced_kg =
        dm_sugar_consumed_kg * (2.0 * MOLAR_MASS_CO2_KG_MOL / MOLAR_MASS_GLUCOSE_KG_MOL);

    // Denaturation + egg syneresis volumetric contraction increment (<= 0).
    let d_myosin = (state.myosin - old.myosin).max(0.0);
    let d_actin = (state.actin - old.actin).max(0.0);
    let d_collagen = (state.collagen - old.collagen).max(0.0);
    let d_ovalb = (state.egg_ovalbumin - old.egg_ovalbumin).max(0.0);
    let d_shrink_strain = -(pack.protein.shrinkage_myosin * d_myosin
        + pack.protein.shrinkage_actin * d_actin
        + pack.protein.shrinkage_collagen * d_collagen
        + pack.egg.syneresis_shrinkage * d_ovalb);

    Ok(KineticsStepOutput {
        state,
        dm_sugar_consumed_kg,
        dm_etoh_produced_kg,
        dm_co2_produced_kg,
        d_shrink_strain,
        substeps_taken,
    })
}

struct CellRates {
    maillard: f64,
    caramel: f64,
    pyrolysis: f64,
    myosin: f64,
    actin: f64,
    collagen: f64,
    egg_ovo: f64,
    egg_ovalb: f64,
    egg_yolk: f64,
    starch_gel: f64,
    starch_retro: f64,
    pectin: f64,
    yeast_kill: f64,
    yeast_glucose_mol_per_kg_s: f64,
    lab: f64,
}

fn evaluate_cell_rates(
    pack: &KineticsPack,
    temperature_k: f64,
    maillard_temp_k: f64,
    water_activity: f64,
    moisture_dry_basis: f64,
) -> CellRates {
    let yeast_gamma = if pack.fermentation.yeast_enabled {
        rosso_cardinal_factor(
            temperature_k,
            pack.fermentation.yeast_t_min_k,
            pack.fermentation.yeast_t_opt_k,
            pack.fermentation.yeast_t_max_k,
        )
    } else {
        0.0
    };
    let lab_gamma = if pack.fermentation.lab_enabled {
        rosso_cardinal_factor(
            temperature_k,
            pack.fermentation.lab_t_min_k,
            pack.fermentation.lab_t_opt_k,
            pack.fermentation.lab_t_max_k,
        )
    } else {
        0.0
    };
    CellRates {
        maillard: pack
            .maillard
            .effective_rate_per_s(maillard_temp_k, water_activity),
        caramel: pack.degradation.caramelization.rate_per_s(temperature_k),
        pyrolysis: pack.degradation.pyrolysis.rate_per_s(temperature_k),
        myosin: pack.protein.myosin.rate_per_s(temperature_k),
        actin: pack.protein.actin.rate_per_s(temperature_k),
        collagen: pack.protein.collagen.rate_per_s(temperature_k),
        egg_ovo: pack.egg.ovotransferrin.rate_per_s(temperature_k),
        egg_ovalb: pack.egg.ovalbumin.rate_per_s(temperature_k),
        egg_yolk: pack.egg.yolk.rate_per_s(temperature_k),
        starch_gel: pack
            .starch
            .gelatinization_rate_per_s(temperature_k, moisture_dry_basis),
        starch_retro: pack.starch.retrogradation_rate_per_s(temperature_k),
        pectin: pack.pectin.softening.rate_per_s(temperature_k),
        yeast_kill: pack
            .fermentation
            .yeast_inactivation
            .rate_per_s(temperature_k),
        yeast_glucose_mol_per_kg_s: pack.fermentation.max_glucose_rate_mol_per_kg_s * yeast_gamma,
        lab: pack.fermentation.lab_max_rate_per_s * lab_gamma,
    }
}

fn initial_substep(dt_s: f64, rates: &CellRates) -> f64 {
    let max_nonlinear_rate = rates
        .maillard
        .max(rates.caramel)
        .max(rates.pyrolysis)
        .max(rates.myosin)
        .max(rates.actin)
        .max(rates.egg_ovo)
        .max(rates.egg_ovalb)
        .max(rates.starch_gel)
        .max(rates.yeast_kill);
    if max_nonlinear_rate * dt_s > 10.0 {
        (dt_s / (1.0 + ln(1.0 + max_nonlinear_rate * dt_s))).max(dt_s / 32.0)
    } else {
        dt_s
    }
}

#[allow(clippy::too_many_arguments)]
fn advance_ros2_substep(
    pack: &KineticsPack,
    state: &KineticsState,
    sugar_kg: f64,
    m_solid_kg: f64,
    km_kg: f64,
    rates: &CellRates,
    h: f64,
) -> (KineticsState, f64, f64) {
    let mut max_err = 0.0_f64;
    let mut step_rxn = |xi: f64, rate: f64, order: f64| -> f64 {
        let (v, err) = ros2_progress_step(xi, rate, order, h);
        max_err = max_err.max(err);
        v
    };

    let mut next = *state;
    next.maillard = step_rxn(state.maillard, rates.maillard, pack.maillard.reaction.order);
    next.caramelization = step_rxn(
        state.caramelization,
        rates.caramel,
        pack.degradation.caramelization.order,
    );
    next.pyrolysis = step_rxn(
        state.pyrolysis,
        rates.pyrolysis,
        pack.degradation.pyrolysis.order,
    );
    next.myosin = step_rxn(state.myosin, rates.myosin, pack.protein.myosin.order);
    next.actin = step_rxn(state.actin, rates.actin, pack.protein.actin.order);
    next.collagen = step_rxn(state.collagen, rates.collagen, pack.protein.collagen.order);
    next.egg_ovotransferrin = step_rxn(
        state.egg_ovotransferrin,
        rates.egg_ovo,
        pack.egg.ovotransferrin.order,
    );
    next.egg_ovalbumin = step_rxn(
        state.egg_ovalbumin,
        rates.egg_ovalb,
        pack.egg.ovalbumin.order,
    );
    next.egg_yolk = step_rxn(state.egg_yolk, rates.egg_yolk, pack.egg.yolk.order);
    next.starch_gelatinization = step_rxn(
        state.starch_gelatinization,
        rates.starch_gel,
        pack.starch.gelatinization.order,
    );
    next.starch_retrogradation = integrate_retrogradation(
        state.starch_retrogradation,
        next.starch_gelatinization,
        rates.starch_retro,
        h,
    );
    next.pectin_softening = step_rxn(
        state.pectin_softening,
        rates.pectin,
        pack.pectin.softening.order,
    );
    next.lab_acid = step_rxn(state.lab_acid, rates.lab, 1.0);

    // Exact L-stable yeast thermal death; use step-mean viability for fermentation.
    let kill_decay = exp((-rates.yeast_kill * h).clamp(MIN_EXP_ARG, 0.0));
    let v_end = (state.yeast_viability * kill_decay).clamp(0.0, 1.0);
    let v_mean = if rates.yeast_kill * h > 1.0e-8 {
        state.yeast_viability * (1.0 - kill_decay) / (rates.yeast_kill * h)
    } else {
        0.5 * (state.yeast_viability + v_end)
    };
    next.yeast_viability = v_end;

    let max_sugar_rate_kg_s =
        rates.yeast_glucose_mol_per_kg_s * m_solid_kg * v_mean * MOLAR_MASS_GLUCOSE_KG_MOL;
    let (next_sugar, sugar_err) =
        ros2_michaelis_menten_decay(sugar_kg, max_sugar_rate_kg_s, km_kg, h);
    let rel_sugar_err = sugar_err / (sugar_kg + km_kg);
    max_err = max_err.max(rel_sugar_err);

    (next, next_sugar, max_err)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dry_crust_above_boiling_browns_on_temperature_alone() {
        let m = MaillardCard::culinary_default();
        let peak = m.aw_factor(m.optimal_aw);
        let same = |a: f64, b: f64| a.to_bits() == b.to_bits();
        // At and below the boiling point the water-activity bell, with its dry-side mobility
        // cut-off, holds unchanged.
        for t in [293.15, 353.15, MAILLARD_CRUST_FROM_K] {
            for aw in [0.01, 0.3, 0.7, 0.95] {
                assert!(same(m.aw_factor_at(aw, t), m.aw_factor(aw)), "{aw} {t}");
            }
        }
        // Halfway through the crust range the dry side is halfway to the optimum's value.
        let half = m.aw_factor_at(0.05, 0.5 * (MAILLARD_CRUST_FROM_K + MAILLARD_CRUST_FULL_K));
        assert!(
            (half - 0.5 * (m.aw_factor(0.05) + peak)).abs() < 1e-12,
            "{half}"
        );
        // From 120 C a dry crust browns at the optimum's rate whatever its water activity.
        for aw in [0.01, 0.2, 0.5] {
            for t in [MAILLARD_CRUST_FULL_K, 450.0] {
                assert!((m.aw_factor_at(aw, t) - peak).abs() < 1e-12, "{aw} {t}");
            }
        }
        // The wet side (dilution above the optimum) is the bell at every temperature, and a
        // surface with no water at all does not brown.
        for t in [300.0, 380.0, 450.0] {
            assert!(same(m.aw_factor_at(0.95, t), m.aw_factor(0.95)));
        }
        assert!(same(m.aw_factor_at(0.0, 450.0), 0.0));
        // Saturated free water (steamed/boiled surface at a_w = 1.0) suppresses Maillard.
        assert!(same(m.aw_factor_at(1.0, 373.15), 0.0));
        assert!(same(m.aw_factor_at(1.0, 450.0), 0.0));
        // The rate is the Arrhenius rate times that factor: 0.012/s at 150 C with 115 kJ/mol is
        // 0.085/s at 177 C, times the bell's 0.93 at its optimum.
        let k = m.effective_rate_per_s(450.15, 0.01);
        assert!(
            (k - m.reaction.rate_per_s(450.15) * peak).abs() <= 1e-15,
            "{k}"
        );
        assert!((0.075..0.085).contains(&k), "{k}");
    }
}
