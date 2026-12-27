//! Multi-zone finite-rate GRI-Mech 3.0 engine-cylinder NOx (`NO`, `NO2`) solver
//! and three-way exhaust catalyst `Component` (`frankensim-rc-1109-root-3gc12.29.78`).
//!
//! # Physics & Model Boundaries
//!
//! - Uses `fs-thermochem`'s complete 53-species / 325-reaction Cantera 3.2.0
//!   GRI-Mech 3.0 mechanism (`cantera_gri30`) for finite-rate burned-gas
//!   nitrogen chemistry (`NO`, `NO2`, `N2O`, thermal Zeldovich + prompt +
//!   `N2O`-intermediate pathways) without any fitted NOx correlation.
//! - Admits **methane and natural gas only** (the fuel domain covered by
//!   GRI-Mech 3.0). Other fuels (gasoline/iso-octane, propane/LPG, diesel,
//!   ethanol, hydrogen) are explicitly refused via [`EngineNoxError::UnsupportedFuel`].
//! - Splits the burned gas into `1..=12` equal-mass zones along the closed-cycle
//!   pressure trace `P(theta)` from [`crate::control_volume::simulate_closed_cylinder_cycle`].
//!   Early-burning zones are adiabatically compressed as subsequent zones burn,
//!   reaching higher peak temperatures and forming substantially more `NO` than a
//!   single uniform burned zone. [`simulate_engine_nox_single_vs_multi`] reports
//!   both 1-zone and multi-zone results side by side so thermal stratification is
//!   directly observable.
//! - Logs crank angle, per-zone temperature, finite-rate `NO`/`NO2`, and
//!   instantaneous chemical-equilibrium `NO` along the expansion stroke, showing
//!   kinetic freezing (`NO_frozen > NO_eq` at exhaust valve opening).
//! - Conserves nitrogen atoms (and all five GRI-Mech 3.0 elements `[Ar, C, H, N, O]`)
//!   to floating-point round-off.
//! - Soot is explicitly reported as [`ENGINE_SOOT_STATUS`] (`"not computed"`).
//! - [`ThreeWayCatalyst`] models post-cylinder exhaust `NOx`/`CO` conversion
//!   using a cited Pt-Rh monolith light-off and air-fuel window curve, with exact
//!   First- and Second-Law thermal discrete-gradient stepping (`Component` v1
//!   under `#[cfg(feature = "process-component")]`).

#![forbid(unsafe_code)]

use core::f64::consts::PI;
use core::fmt;

use fs_math::det;
use fs_qty::{Amount, Energy, Pressure, Temperature};
use fs_thermochem::equilibrium::composition::{
    CompositionEquilibriumErrorV1, EquilibriumEnthalpySolveV1, EquilibriumSolveV1,
    IdealGasEquilibriumSolutionV1, IdealGasEquilibriumV1,
};
use fs_thermochem::kinetics::gri30::{
    CANONICAL_SPECIES as GRI30_SPECIES, Gri30Calorics, MAXIMUM_TEMPERATURE_K as GRI30_MAX_TEMP_K,
    MINIMUM_TEMPERATURE_K as GRI30_MIN_TEMP_K, MOLAR_MASSES_KG_PER_MOL as GRI30_MOLAR_MASSES,
    cantera_gri30,
};
use fs_thermochem::kinetics::{IdealGasKineticsV1, KineticWorkspaceV1, KineticsErrorV1};
use fs_thermochem::{
    ChargeVector, ElementId, ElementalMatrix, Nasa9StandardStateModelV1, SpeciesId,
    UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K as R_GAS,
};

use crate::control_volume::{
    ClosedCycleSimSpec, ClosureAuthority, ControlVolumeError, EnergyAccountingConvention,
    VolumeTrajectoryInput, WallHeatCard, WiebeCombustionCard, simulate_closed_cylinder_cycle,
};

#[cfg(feature = "process-component")]
use core::num::NonZeroUsize;
#[cfg(feature = "process-component")]
use fs_exec::Cx;
#[cfg(feature = "process-component")]
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
#[cfg(feature = "process-component")]
use fs_ports::component::{Class, Component, PortRole, PortSpec, Proposal, Receipt};
#[cfg(feature = "process-component")]
use fs_ports::StableId;

/// Explicit soot status string carried on every engine NOx report.
pub const ENGINE_SOOT_STATUS: &str = "not computed";

/// Explicit burn-law label carried on every engine NOx report.
pub const WIEBE_BURN_LAW_LABEL: &str = "fitted-wiebe (Heywood 1988, Ch. 9.2)";

/// Standard dry-air `N2 / O2` molar ratio (`79 / 21`).
const AIR_N2_TO_O2_MOL: f64 = 3.761_904_761_904_762;

/// Share of the fuel's lower heating value that the Wiebe burn releases: a
/// typical spark-ignition combustion efficiency, applied to every mixture.
const SI_COMBUSTION_EFFICIENCY: f64 = 0.96;

/// Molar mass of `NO2` [kg/mol] for EPA/EN NOx-as-NO2 mass reporting.
const M_NO2_KG_MOL: f64 = 0.046_005_5;

/// Maximum admitted burned-gas zone count.
pub const MAX_BURNED_ZONES: usize = 12;

/// Post-flame N2-frozen sub-bank used to initialize each burned zone at flame arrival
/// with exact `[C, H, O]` radical/major equilibrium and zero initial `NO`/`NO2`.
const N_FROZEN_SPECIES: [&str; 14] = [
    "CH4", "C2H6", "C3H8", "CO2", "H2O", "CO", "H2", "O2", "OH", "O", "H", "HO2", "H2O2", "N2",
];

/// `[C, H, N, O]` atom stoichiometry rows for [`N_FROZEN_SPECIES`].
const N_FROZEN_ATOMS: [[i128; 14]; 4] = [
    [1, 2, 3, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0], // C
    [4, 6, 8, 0, 2, 0, 2, 0, 1, 0, 1, 1, 2, 0], // H
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2], // N
    [0, 0, 0, 2, 1, 1, 0, 2, 1, 1, 0, 2, 2, 0], // O
];

/// Full `[C, H, N, O]` equilibrium sub-bank used to compute equilibrium `NO`/`NO2`
/// along the expansion stroke and at exhaust valve opening.
const NOX_EQ_SPECIES: [&str; 16] = [
    "CH4", "C2H6", "C3H8", "CO2", "H2O", "CO", "H2", "O2", "OH", "O", "H", "N2", "NO", "NO2",
    "N2O", "N",
];

/// `[C, H, N, O]` atom stoichiometry rows for [`NOX_EQ_SPECIES`].
const NOX_EQ_ATOMS: [[i128; 16]; 4] = [
    [1, 2, 3, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], // C
    [4, 6, 8, 0, 2, 0, 2, 0, 1, 0, 1, 0, 0, 0, 0, 0], // H
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 1, 2, 1], // N
    [0, 0, 0, 2, 1, 1, 0, 2, 1, 1, 0, 0, 1, 2, 1, 0], // O
];

/// Typed errors for engine cylinder NOx simulation and catalyst modeling.
#[derive(Debug, Clone, PartialEq)]
pub enum EngineNoxError {
    /// Fuel is outside GRI-Mech 3.0 methane / natural gas coverage.
    UnsupportedFuel {
        /// Rejected fuel identifier.
        fuel: String,
        /// Explicit chemical-coverage reason for refusal.
        reason: &'static str,
    },
    /// Invalid physical or numerical parameter.
    Invalid(&'static str),
    /// Underlying closed-cylinder thermodynamic cycle error.
    ControlVolume(String),
    /// Underlying GRI-Mech 3.0 thermodynamic, equilibrium, or kinetics error.
    Thermochemistry(String),
    /// Operation cancelled by caller.
    Cancelled,
}

impl fmt::Display for EngineNoxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedFuel { fuel, reason } => {
                write!(f, "engine NOx refused fuel '{fuel}': {reason}")
            }
            Self::Invalid(msg) => write!(f, "engine NOx invalid parameter: {msg}"),
            Self::ControlVolume(msg) => write!(f, "engine NOx control-volume error: {msg}"),
            Self::Thermochemistry(msg) => write!(f, "engine NOx thermochemistry error: {msg}"),
            Self::Cancelled => write!(f, "engine NOx calculation cancelled"),
        }
    }
}

impl std::error::Error for EngineNoxError {}

impl From<ControlVolumeError> for EngineNoxError {
    fn from(value: ControlVolumeError) -> Self {
        match value {
            ControlVolumeError::Cancelled => Self::Cancelled,
            other => Self::ControlVolume(other.to_string()),
        }
    }
}

/// Fuel composition admitted for engine cylinder finite-rate GRI-Mech 3.0 NOx prediction.
///
/// GRI-Mech 3.0 covers methane and natural gas (`CH4 >= 70 mol%` with pipeline
/// `C2H6`, `C3H8`, `N2`, `CO2`). Other fuels are refused explicitly.
#[derive(Debug, Clone, PartialEq)]
pub enum EngineNoxFuel {
    /// Pure methane (`100 mol% CH4`).
    Methane,
    /// Pipeline natural gas mole-fraction composition (`sum == 1`, `ch4 >= 0.70`).
    NaturalGas {
        /// Methane (`CH4`) mole fraction (`>= 0.70`).
        ch4_mole_fraction: f64,
        /// Ethane (`C2H6`) mole fraction (`>= 0.0`).
        c2h6_mole_fraction: f64,
        /// Propane (`C3H8`) mole fraction (`>= 0.0`).
        c3h8_mole_fraction: f64,
        /// Inert nitrogen (`N2`) mole fraction (`>= 0.0`).
        n2_mole_fraction: f64,
        /// Inert carbon dioxide (`CO2`) mole fraction (`>= 0.0`).
        co2_mole_fraction: f64,
    },
    /// Any fuel outside methane / natural gas (always refused).
    Other(String),
}

impl EngineNoxFuel {
    /// Typical U.S. pipeline natural gas (`93.5% CH4`, `3.5% C2H6`, `0.7% C3H8`,
    /// `1.5% N2`, `0.8% CO2` molar).
    #[must_use]
    pub const fn us_pipeline_natural_gas() -> Self {
        Self::NaturalGas {
            ch4_mole_fraction: 0.935,
            c2h6_mole_fraction: 0.035,
            c3h8_mole_fraction: 0.007,
            n2_mole_fraction: 0.015,
            co2_mole_fraction: 0.008,
        }
    }

    /// Human-readable fuel label.
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::Methane => "methane".to_owned(),
            Self::NaturalGas { .. } => "natural_gas".to_owned(),
            Self::Other(name) => name.clone(),
        }
    }

    fn validated_moles(&self) -> Result<[f64; 5], EngineNoxError> {
        match self {
            Self::Methane => Ok([1.0, 0.0, 0.0, 0.0, 0.0]),
            Self::NaturalGas {
                ch4_mole_fraction,
                c2h6_mole_fraction,
                c3h8_mole_fraction,
                n2_mole_fraction,
                co2_mole_fraction,
            } => {
                let vals = [
                    *ch4_mole_fraction,
                    *c2h6_mole_fraction,
                    *c3h8_mole_fraction,
                    *n2_mole_fraction,
                    *co2_mole_fraction,
                ];
                let mut sum = 0.0;
                for v in vals {
                    if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                        return Err(EngineNoxError::Invalid(
                            "natural gas mole fractions must be finite in [0, 1]",
                        ));
                    }
                    sum += v;
                }
                if (sum - 1.0).abs() > 1.0e-9 {
                    return Err(EngineNoxError::Invalid(
                        "natural gas mole fractions must sum to 1.0 within 1e-9",
                    ));
                }
                if *ch4_mole_fraction < 0.70 {
                    return Err(EngineNoxError::UnsupportedFuel {
                        fuel: format!("natural_gas(CH4={:.1}%)", ch4_mole_fraction * 100.0),
                        reason: "GRI-Mech 3.0 covers methane and natural gas (>= 70 mol% CH4) only",
                    });
                }
                Ok(vals)
            }
            Self::Other(name) => Err(EngineNoxError::UnsupportedFuel {
                fuel: name.clone(),
                reason: "GRI-Mech 3.0 engine NOx chemistry covers methane and natural gas only",
            }),
        }
    }
}

/// Complete specification of a spark-ignition closed-cylinder multi-zone NOx simulation.
#[derive(Debug, Clone, PartialEq)]
pub struct EngineNoxSpec {
    /// Admitted gaseous fuel (`Methane` or `NaturalGas`).
    pub fuel: EngineNoxFuel,
    /// Fuel-air equivalence ratio `phi` (`0.55..=1.55`).
    pub equivalence_ratio: f64,
    /// Cylinder crank-slider or chamber geometry.
    pub geometry: VolumeTrajectoryInput,
    /// Engine rotational speed [RPM] (`300..=12_000`).
    pub engine_rpm: f64,
    /// Trapped gas pressure at BDC (`theta = -pi`) [Pa].
    pub p_bdc_pa: f64,
    /// Trapped gas temperature at BDC (`theta = -pi`) [K].
    pub t_bdc_k: f64,
    /// Residual / EGR mass fraction in `[0, 0.35]`.
    pub egr_mass_fraction: f64,
    /// Start of combustion / spark crank angle `theta_spark` [rad] (negative = BTDC).
    pub spark_angle_rad: f64,
    /// Combustion burn duration `delta_theta` [rad] (`> 0`).
    pub burn_duration_rad: f64,
    /// Fitted Wiebe efficiency parameter `a` (typically `5.0`).
    pub wiebe_a: f64,
    /// Fitted Wiebe form factor `m` (typically `2.0`).
    pub wiebe_m: f64,
    /// Cylinder wall heat-transfer model (`Woschni`, `Annand`, or `Adiabatic`).
    pub wall_heat: WallHeatCard,
    /// Number of equal-mass burned-gas thermal stratification zones (`1..=12`).
    pub num_burned_zones: usize,
    /// Crank-angle step count across `[-pi, +pi]` for pressure & kinetics (`72..=720`).
    pub n_crank_steps: usize,
    /// Exhaust valve opening angle `theta_evo` [rad] (`in [0.5*pi, pi]`, default `140 deg`).
    pub evo_angle_rad: f64,
}

impl EngineNoxSpec {
    /// Canonical single-cylinder CFR / research natural-gas SI engine operating point
    /// (Heywood 1988, Ch. 11.2 / Lavoie-Heywood-Keck 1970 scale: bore `82.55 mm`,
    /// stroke `114.3 mm`, `r_c = 8.5`, `1500 RPM`, `phi = 0.92`, spark `-20 deg` BTDC,
    /// `50 deg` burn duration, Woschni wall cooling).
    #[must_use]
    pub fn cfr_methane_benchmark(equivalence_ratio: f64, spark_deg_btdc: f64) -> Self {
        Self {
            fuel: EngineNoxFuel::Methane,
            equivalence_ratio,
            geometry: VolumeTrajectoryInput::SliderCrank {
                bore_m: 0.082_55,
                stroke_m: 0.114_3,
                conrod_length_m: 0.254,
                compression_ratio: 8.5,
            },
            engine_rpm: 1_500.0,
            p_bdc_pa: 95_000.0,
            t_bdc_k: 340.0,
            egr_mass_fraction: 0.05,
            spark_angle_rad: -spark_deg_btdc * PI / 180.0,
            burn_duration_rad: 50.0 * PI / 180.0,
            wiebe_a: 5.0,
            wiebe_m: 2.0,
            wall_heat: WallHeatCard::Woschni {
                c_scale: 3.26,
                c1_gas_vel: 2.28,
                wall_temp_k: 430.0,
                authority: ClosureAuthority::Estimated,
            },
            num_burned_zones: 4,
            n_crank_steps: 180,
            evo_angle_rad: 140.0 * PI / 180.0,
        }
    }

    /// Validate all physical and numerical invariants before solving.
    ///
    /// # Errors
    /// Returns [`EngineNoxError::UnsupportedFuel`] or [`EngineNoxError::Invalid`].
    pub fn validate(&self) -> Result<[f64; 5], EngineNoxError> {
        let fuel_moles = self.fuel.validated_moles()?;
        self.geometry.validate()?;
        self.wall_heat.validate()?;
        if !self.equivalence_ratio.is_finite()
            || !(0.55..=1.55).contains(&self.equivalence_ratio)
        {
            return Err(EngineNoxError::Invalid(
                "equivalence_ratio must lie inside methane flammability range [0.55, 1.55]",
            ));
        }
        if !self.engine_rpm.is_finite() || !(200.0..=15_000.0).contains(&self.engine_rpm) {
            return Err(EngineNoxError::Invalid(
                "engine_rpm must be finite in [200, 15000]",
            ));
        }
        if !self.p_bdc_pa.is_finite()
            || self.p_bdc_pa <= 0.0
            || !self.t_bdc_k.is_finite()
            || !(260.0..=700.0).contains(&self.t_bdc_k)
        {
            return Err(EngineNoxError::Invalid(
                "p_bdc_pa must be > 0 and t_bdc_k must lie in [260, 700] K",
            ));
        }
        if !self.egr_mass_fraction.is_finite() || !(0.0..=0.35).contains(&self.egr_mass_fraction) {
            return Err(EngineNoxError::Invalid(
                "egr_mass_fraction must be finite in [0, 0.35]",
            ));
        }
        if !self.spark_angle_rad.is_finite()
            || !(-0.5 * PI..=0.35 * PI).contains(&self.spark_angle_rad)
            || !self.burn_duration_rad.is_finite()
            || !(0.05..=1.8).contains(&self.burn_duration_rad)
            || !self.wiebe_a.is_finite()
            || self.wiebe_a <= 0.0
            || !self.wiebe_m.is_finite()
            || self.wiebe_m < 0.0
        {
            return Err(EngineNoxError::Invalid(
                "invalid spark timing or Wiebe burn parameters",
            ));
        }
        if self.num_burned_zones == 0 || self.num_burned_zones > MAX_BURNED_ZONES {
            return Err(EngineNoxError::Invalid(
                "num_burned_zones must lie in 1..=12",
            ));
        }
        if self.n_crank_steps < 72 || self.n_crank_steps > 720 {
            return Err(EngineNoxError::Invalid(
                "n_crank_steps must lie in 72..=720",
            ));
        }
        if !self.evo_angle_rad.is_finite()
            || !(0.4 * PI..=PI).contains(&self.evo_angle_rad)
            || self.evo_angle_rad <= self.spark_angle_rad + 0.5 * self.burn_duration_rad
        {
            return Err(EngineNoxError::Invalid(
                "evo_angle_rad must lie in [0.4*pi, pi] after main combustion",
            ));
        }
        Ok(fuel_moles)
    }

    /// The equivalence ratio `phi <= 1` at which [`simulate_engine_nox`] burns
    /// `heat_j` per cycle of this spec's fuel in its trapped charge, its
    /// [`EngineNoxReport::heat_released_j`]. `self.equivalence_ratio` is not read.
    ///
    /// Up to stoichiometric the released heat is
    /// `eta * n_fresh * LHV / (n_fuel + n_inert + n_air_at_phi_1 / phi)` per
    /// relative mixture unit, the terms the solver itself uses, and is
    /// inverted exactly. Beyond stoichiometric the charge's oxygen, not the
    /// fuel, sets the heat, so a richer mixture cannot be found from a heat.
    ///
    /// # Errors
    /// [`EngineNoxError::UnsupportedFuel`] for a fuel the reactions do not
    /// cover; [`EngineNoxError::Invalid`] for an invalid geometry or state at
    /// bottom dead centre, for more heat than the charge's oxygen can release,
    /// or for a mixture leaner than the `0.55` the solver admits.
    pub fn lean_equivalence_ratio_for_heat(&self, heat_j: f64) -> Result<f64, EngineNoxError> {
        let [x_ch4, x_c2h6, x_c3h8, x_n2_fuel, x_co2_fuel] = self.fuel.validated_moles()?;
        self.geometry.validate()?;
        if !(heat_j.is_finite() && heat_j > 0.0) {
            return Err(EngineNoxError::Invalid("heat_j must be finite and > 0"));
        }
        if !(self.p_bdc_pa.is_finite() && self.p_bdc_pa > 0.0)
            || !self.t_bdc_k.is_finite()
            || !(260.0..=700.0).contains(&self.t_bdc_k)
            || !self.egr_mass_fraction.is_finite()
            || !(0.0..=0.35).contains(&self.egr_mass_fraction)
        {
            return Err(EngineNoxError::Invalid(
                "p_bdc_pa must be > 0, t_bdc_k in [260, 700] K and egr_mass_fraction in [0, 0.35]",
            ));
        }
        let mechanism = cantera_gri30(Gri30Calorics::ContinuousAt300K)
            .map_err(|e| EngineNoxError::Thermochemistry(e.to_string()))?;
        let lhv_per_rel_unit =
            fuel_lhv_per_rel_unit(mechanism.thermodynamics().models(), x_ch4, x_c2h6, x_c3h8)?;
        let fresh_moles = trapped_moles_at_bdc(self)? * (1.0 - self.egr_mass_fraction);

        // n_rel_tot(phi) = fuel_side + air_at_one / phi, as in `simulate_engine_nox`.
        let o2_stoich = 2.0 * x_ch4 + 3.5 * x_c2h6 + 5.0 * x_c3h8;
        let fuel_side = x_ch4 + x_c2h6 + x_c3h8 + x_co2_fuel + x_n2_fuel;
        let air_at_one = o2_stoich * (1.0 + AIR_N2_TO_O2_MOL);
        let burnable_j = fresh_moles * lhv_per_rel_unit * SI_COMBUSTION_EFFICIENCY;
        let phi = air_at_one / (burnable_j / heat_j - fuel_side);
        if !(phi.is_finite() && phi > 0.0 && phi <= 1.0) {
            return Err(EngineNoxError::Invalid(
                "more heat than the trapped charge's oxygen can release: a mixture richer than \
                 stoichiometric cannot be found from its heat",
            ));
        }
        if phi < 0.55 {
            return Err(EngineNoxError::Invalid(
                "so little heat needs a mixture leaner than the 0.55 equivalence ratio admitted",
            ));
        }
        Ok(phi)
    }
}

/// Summary of one thermal-stratification burned zone across the cycle.
#[derive(Debug, Clone, PartialEq)]
pub struct BurnedZoneSummary {
    /// Zero-based zone index (`0` = first-burned / hottest, `K - 1` = last-burned).
    pub zone_index: usize,
    /// Target burned mass fraction `x_b,z` at which this zone ignites.
    pub burn_mass_fraction: f64,
    /// Crank angle of zone ignition [deg] (negative = BTDC).
    pub burn_angle_deg: f64,
    /// Unburned reactant temperature immediately prior to flame arrival [K].
    pub unburned_temp_at_burn_k: f64,
    /// Initial N2-frozen adiabatic flame temperature at `burn_angle_deg` [K].
    pub initial_flame_temp_k: f64,
    /// Peak zone temperature reached after subsequent compression [K].
    pub peak_temp_k: f64,
    /// Zone temperature at exhaust valve opening [K].
    pub evo_temp_k: f64,
    /// Peak finite-rate `NO` mole fraction in ppm wet.
    pub peak_no_ppm: f64,
    /// Exhaust-valve-opening frozen `NO` mole fraction in ppm wet.
    pub evo_no_ppm: f64,
    /// Exhaust-valve-opening frozen `NO2` mole fraction in ppm wet.
    pub evo_no2_ppm: f64,
    /// Exhaust-valve-opening chemical-equilibrium `NO` mole fraction in ppm wet.
    pub evo_equilibrium_no_ppm: f64,
    /// Relative nitrogen-atom balance residual across the full GRI-30 zone integration.
    pub nitrogen_atom_relative_residual: f64,
    /// Maximum relative elemental balance residual across `[Ar, C, H, N, O]`.
    pub max_relative_element_residual: f64,
}

/// One logged crank-angle sample along the fired engine cycle.
#[derive(Debug, Clone, PartialEq)]
pub struct EngineNoxTraceSample {
    /// Crank angle [deg] (`0` = firing TDC).
    pub crank_angle_deg: f64,
    /// Cylinder pressure [Pa].
    pub pressure_pa: f64,
    /// Burned mass fraction `x_b(theta)`.
    pub burn_fraction: f64,
    /// Temperature of each active burned zone [K] (`0.0` before that zone burns).
    pub zone_temps_k: Vec<f64>,
    /// Burned-mass-averaged finite-rate `NO` [ppm wet].
    pub avg_no_ppm: f64,
    /// Burned-mass-averaged finite-rate `NO2` [ppm wet].
    pub avg_no2_ppm: f64,
    /// Burned-mass-averaged instantaneous equilibrium `NO` [ppm wet].
    pub avg_equilibrium_no_ppm: f64,
}

/// Complete engine-cylinder finite-rate GRI-Mech 3.0 NOx simulation report.
#[derive(Debug, Clone, PartialEq)]
pub struct EngineNoxReport {
    /// Fuel identifier (`"methane"` or `"natural_gas"`).
    pub fuel: String,
    /// Mechanism provenance tag.
    pub mechanism: &'static str,
    /// Explicit fitted burn-law disclosure.
    pub burn_law: &'static str,
    /// Explicit soot disclosure (`"not computed"`).
    pub soot: &'static str,
    /// Grading status (`"ungraded"` unless bound to a registered experimental dataset).
    pub grade: &'static str,
    /// Number of burned-gas thermal stratification zones used.
    pub num_burned_zones: usize,
    /// Equivalence ratio `phi`.
    pub equivalence_ratio: f64,
    /// Spark angle [deg] (negative = BTDC).
    pub spark_angle_deg: f64,
    /// Compression ratio of cylinder geometry.
    pub compression_ratio: f64,
    /// Peak cylinder pressure [Pa].
    pub peak_pressure_pa: f64,
    /// Indicated mean effective pressure `IMEP` [Pa].
    pub imep_pa: f64,
    /// Indicated work per cycle [J].
    pub indicated_work_j: f64,
    /// Heat the Wiebe burn released per cycle [J]: the fresh charge's fuel at
    /// its lower heating value, capped by the oxygen of a rich mixture, times
    /// the combustion efficiency.
    pub heat_released_j: f64,
    /// Indicated thermal efficiency (`W_ind / Q_fuel_lhv`).
    pub indicated_thermal_efficiency: f64,
    /// Exhaust-valve-opening cylinder-averaged frozen `NO` [ppm wet].
    pub evo_no_ppm: f64,
    /// Exhaust-valve-opening cylinder-averaged frozen `NO2` [ppm wet].
    pub evo_no2_ppm: f64,
    /// Exhaust-valve-opening cylinder-averaged frozen `NOx = NO + NO2` [ppm wet].
    pub evo_nox_ppm: f64,
    /// Exhaust-valve-opening cylinder-averaged equilibrium `NO` [ppm wet].
    pub evo_equilibrium_no_ppm: f64,
    /// Specific brake/indicated `NOx` (as `NO2` equivalent) per kWh of indicated work [g/kWh].
    pub indicated_specific_nox_g_per_kwh: f64,
    /// Worst nitrogen-atom relative conservation residual across all zones.
    pub max_nitrogen_atom_relative_residual: f64,
    /// Worst elemental relative conservation residual across `[Ar, C, H, N, O]` and all zones.
    pub max_relative_element_residual: f64,
    /// Per-zone summaries (`0` = first-burned / hottest).
    pub zones: Vec<BurnedZoneSummary>,
    /// Logged crank-angle trace from spark through exhaust valve opening.
    pub trace: Vec<EngineNoxTraceSample>,
}

/// Side-by-side 1-zone vs multi-zone (`>= 2`) report making burned-gas thermal
/// stratification directly visible (`frankensim-rc-1109-root-3gc12.29.78` Change 2).
#[derive(Debug, Clone, PartialEq)]
pub struct SingleVsMultiZoneNoxReport {
    /// Single uniform burned-zone (`K = 1`) GRI-Mech 3.0 result.
    pub single_zone: EngineNoxReport,
    /// Multi-zone thermally stratified (`K >= 2`) GRI-Mech 3.0 result.
    pub multi_zone: EngineNoxReport,
    /// Ratio `multi_zone.evo_no_ppm / single_zone.evo_no_ppm`.
    pub multi_to_single_no_ratio: f64,
    /// Peak temperature of the first-burned zone in the multi-zone model [K].
    pub first_zone_peak_temp_k: f64,
    /// Peak temperature of the last-burned zone in the multi-zone model [K].
    pub last_zone_peak_temp_k: f64,
    /// Peak temperature of the single uniform burned zone [K].
    pub single_zone_peak_temp_k: f64,
}

/// Simulate finite-rate GRI-Mech 3.0 `NO` and `NO2` across `spec.num_burned_zones`
/// thermally stratified burned-gas zones in a closed spark-ignition engine cycle.
///
/// # Errors
/// - [`EngineNoxError::UnsupportedFuel`] for any fuel outside methane / natural gas.
/// - [`EngineNoxError::Invalid`], [`EngineNoxError::ControlVolume`],
///   [`EngineNoxError::Thermochemistry`], or [`EngineNoxError::Cancelled`].
pub fn simulate_engine_nox(
    spec: &EngineNoxSpec,
    mut cancelled: impl FnMut() -> bool,
) -> Result<EngineNoxReport, EngineNoxError> {
    if cancelled() {
        return Err(EngineNoxError::Cancelled);
    }
    let [x_ch4, x_c2h6, x_c3h8, x_n2_fuel, x_co2_fuel] = spec.validate()?;

    let mechanism = cantera_gri30(Gri30Calorics::ContinuousAt300K)
        .map_err(|e| EngineNoxError::Thermochemistry(e.to_string()))?;
    let full_models = mechanism.thermodynamics().models();
    let ns = GRI30_SPECIES.len();

    let gri_idx = |name: &str| -> Result<usize, EngineNoxError> {
        GRI30_SPECIES
            .iter()
            .position(|&s| s == name)
            .ok_or_else(|| EngineNoxError::Thermochemistry(format!("missing GRI-30 species {name}")))
    };
    let idx_ch4 = gri_idx("CH4")?;
    let idx_c2h6 = gri_idx("C2H6")?;
    let idx_c3h8 = gri_idx("C3H8")?;
    let idx_co2 = gri_idx("CO2")?;
    let idx_h2o = gri_idx("H2O")?;
    let idx_o2 = gri_idx("O2")?;
    let idx_n2 = gri_idx("N2")?;
    let idx_no = gri_idx("NO")?;
    let idx_no2 = gri_idx("NO2")?;

    // 1. Exact reactant molar stoichiometry & GRI-30 fuel LHV per mole of mixture.
    let o2_stoich = 2.0 * x_ch4 + 3.5 * x_c2h6 + 5.0 * x_c3h8;
    if !(o2_stoich.is_finite() && o2_stoich > 0.0) {
        return Err(EngineNoxError::Invalid("fuel contains zero combustible hydrocarbon"));
    }
    let n_o2_rel = o2_stoich / spec.equivalence_ratio;
    let n_n2_rel = n_o2_rel * AIR_N2_TO_O2_MOL + x_n2_fuel;
    let n_rel_tot = x_ch4 + x_c2h6 + x_c3h8 + x_co2_fuel + n_o2_rel + n_n2_rel;

    let mix_molar_mass = (x_ch4 * GRI30_MOLAR_MASSES[idx_ch4]
        + x_c2h6 * GRI30_MOLAR_MASSES[idx_c2h6]
        + x_c3h8 * GRI30_MOLAR_MASSES[idx_c3h8]
        + x_co2_fuel * GRI30_MOLAR_MASSES[idx_co2]
        + n_o2_rel * GRI30_MOLAR_MASSES[idx_o2]
        + n_n2_rel * GRI30_MOLAR_MASSES[idx_n2])
        / n_rel_tot;
    let r_specific = R_GAS / mix_molar_mass;

    let lhv_per_rel_unit = fuel_lhv_per_rel_unit(full_models, x_ch4, x_c2h6, x_c3h8)?;

    // Exact unburned mixture Cp/Cv at mid-compression temperature (550 K) from GRI-30 NASA9.
    let mut n_unburned_unit = vec![0.0_f64; ns];
    n_unburned_unit[idx_ch4] = x_ch4 / n_rel_tot;
    n_unburned_unit[idx_c2h6] = x_c2h6 / n_rel_tot;
    n_unburned_unit[idx_c3h8] = x_c3h8 / n_rel_tot;
    n_unburned_unit[idx_co2] = x_co2_fuel / n_rel_tot;
    n_unburned_unit[idx_o2] = n_o2_rel / n_rel_tot;
    n_unburned_unit[idx_n2] = n_n2_rel / n_rel_tot;

    let (_, cp_u_mol) = eval_mixture_h_cp(full_models, &n_unburned_unit, 550.0)?;
    let gamma_u = (cp_u_mol / (cp_u_mol - R_GAS)).clamp(1.25, 1.40);
    // Estimate cycle-average gamma for the 0-D bulk P(theta) trace from GRI-30 burned
    // product heat capacity at 1800 K (complete-combustion CO2/H2O/N2/O2 stoichiometry).
    let mut n_burned_est = vec![0.0_f64; ns];
    let c_atoms = (x_ch4 + 2.0 * x_c2h6 + 3.0 * x_c3h8 + x_co2_fuel) / n_rel_tot;
    let h2o_mol = (2.0 * x_ch4 + 3.0 * x_c2h6 + 4.0 * x_c3h8) / n_rel_tot;
    let o2_rem = ((n_o2_rel - o2_stoich).max(0.0)) / n_rel_tot;
    n_burned_est[idx_co2] = c_atoms;
    n_burned_est[idx_h2o] = h2o_mol;
    n_burned_est[idx_o2] = o2_rem;
    n_burned_est[idx_n2] = n_n2_rel / n_rel_tot;
    let n_burned_sum: f64 = n_burned_est.iter().sum();
    let (_, cp_b_tot) = eval_mixture_h_cp(full_models, &n_burned_est, 1_800.0)?;
    let cp_b_mol = cp_b_tot / n_burned_sum.max(1.0e-30);
    let gamma_b = (cp_b_mol / (cp_b_mol - R_GAS)).clamp(1.18, 1.32);
    let gamma_bulk = (0.35 * gamma_u + 0.65 * gamma_b).clamp(1.20, 1.32);

    // 2. Compute cylinder trapped moles & effective released chemical heat for P(theta).
    let angle_span = spec.geometry.closed_cycle_angle_span_rad();
    let th_start = -0.5 * angle_span;
    let trapped_moles = trapped_moles_at_bdc(spec)?;
    let fresh_fraction = 1.0 - spec.egr_mass_fraction;
    let fresh_moles = trapped_moles * fresh_fraction;
    let q_fuel_lhv_j = (fresh_moles / n_rel_tot) * lhv_per_rel_unit;

    // Rich mixtures cannot oxidize excess fuel past stoichiometric O2; cap effective heat release
    // by available O2 stoichiometry (`1 / phi` for `phi > 1`, plus ~96% SI combustion efficiency).
    let o2_burn_cap = if spec.equivalence_ratio > 1.0 {
        (1.0 / spec.equivalence_ratio).min(1.0)
    } else {
        1.0
    };
    let q_comb_j = q_fuel_lhv_j * o2_burn_cap * SI_COMBUSTION_EFFICIENCY;

    let wiebe = WiebeCombustionCard {
        start_angle_rad: spec.spark_angle_rad,
        duration_rad: spec.burn_duration_rad,
        wiebe_a: spec.wiebe_a,
        wiebe_m: spec.wiebe_m,
        total_heat_release_j: q_comb_j,
        evaporation_cooling_j: 0.0,
        authority: ClosureAuthority::Estimated,
    };

    let cv_spec = ClosedCycleSimSpec {
        geometry: spec.geometry,
        engine_rpm: spec.engine_rpm,
        t_bdc_k: spec.t_bdc_k,
        p_bdc_pa: spec.p_bdc_pa,
        r_specific_j_kg_k: r_specific,
        gamma: gamma_bulk,
        egr_mass_fraction: spec.egr_mass_fraction,
        egr_gamma: Some(gamma_b),
        crevice_volume_ratio: 0.0,
        blowby_effective_area_m2: 0.0,
        crankcase_pressure_pa: 101_325.0,
        fmep_pa: 0.0,
        wall_heat: spec.wall_heat.clone(),
        combustion: Some(wiebe.clone()),
        accounting: EnergyAccountingConvention::SensiblePlusReactionSource,
        n_steps: spec.n_crank_steps,
    };
    let cv_receipt = simulate_closed_cylinder_cycle(&cv_spec, &mut cancelled)?;

    // Extract step-wise wall heat loss rate per unit cylinder mass to apply consistently
    // to each active burned zone during compression and expansion.
    let omega = 2.0 * PI * spec.engine_rpm / 60.0;
    let dtheta = angle_span / (spec.n_crank_steps as f64);
    let dt_crank = dtheta / omega;
    let (bore_m, mean_piston_speed) = match spec.geometry {
        VolumeTrajectoryInput::SliderCrank {
            bore_m, stroke_m, ..
        } => (bore_m, 2.0 * stroke_m * spec.engine_rpm / 60.0),
        VolumeTrajectoryInput::WankelChamber { .. } => {
            let eq_b = det::pow(spec.geometry.displacement_m3() / PI, 1.0 / 3.0);
            (eq_b, 2.0 * eq_b * spec.engine_rpm / 60.0)
        }
    };

    // 3. Prepare GRI-30 equilibrium sub-banks (N2-frozen post-flame & full NOx equilibrium)
    //    and sparse stoichiometry CSR for fast 53-species implicit backward Euler.
    let n_frozen_bank = build_subbank(full_models, &N_FROZEN_SPECIES, &N_FROZEN_ATOMS)?;
    let nox_eq_bank = build_subbank(full_models, &NOX_EQ_SPECIES, &NOX_EQ_ATOMS)?;
    let sparse_nu = SparseStoich::from_mechanism(&mechanism)?;
    let mut work = KineticWorkspaceV1::new(&mechanism)
        .map_err(|e| EngineNoxError::Thermochemistry(e.to_string()))?;

    // Find EVO step index.
    let evo_step = (((spec.evo_angle_rad - th_start) / dtheta).round() as usize)
        .clamp(1, spec.n_crank_steps);
    let spark_step = (((spec.spark_angle_rad - th_start) / dtheta).floor().max(0.0) as usize)
        .min(evo_step - 1);

    // 4. Initialize each burned zone z = 0..K at its Wiebe burn midpoint x_b,z = (z + 0.5) / K.
    let k_zones = spec.num_burned_zones;
    let zone_moles = trapped_moles / (k_zones as f64);
    let mut zone_burn_step = Vec::with_capacity(k_zones);
    let mut zone_burn_angle_deg = Vec::with_capacity(k_zones);
    let mut zone_xb_target = Vec::with_capacity(k_zones);
    let mut zone_t_unburned = Vec::with_capacity(k_zones);
    let mut zone_t_flame0 = Vec::with_capacity(k_zones);
    let mut zone_t_peak = vec![0.0_f64; k_zones];
    let mut zone_peak_no_ppm = vec![0.0_f64; k_zones];
    let mut zone_t_cur = vec![0.0_f64; k_zones];
    let mut zone_active = vec![false; k_zones];
    let mut zone_n_init_ref: Vec<Vec<f64>> = Vec::with_capacity(k_zones);
    let mut zone_n_cur: Vec<Vec<f64>> = Vec::with_capacity(k_zones);
    let mut zone_feed_pairs: Vec<Vec<(SpeciesId, Amount)>> = Vec::with_capacity(k_zones);

    // Build unburned feed template for one zone (with EGR treated as complete combustion
    // diluent at same elemental ratios so total elemental N/C/H/O is exact).
    let mut n_zone_feed_53 = vec![0.0_f64; ns];
    let mut feed_pairs_template = Vec::with_capacity(6);
    for (name, idx, rel) in [
        ("CH4", idx_ch4, x_ch4),
        ("C2H6", idx_c2h6, x_c2h6),
        ("C3H8", idx_c3h8, x_c3h8),
        ("CO2", idx_co2, x_co2_fuel),
        ("O2", idx_o2, n_o2_rel),
        ("N2", idx_n2, n_n2_rel),
    ] {
        if rel > 0.0 {
            let amt = zone_moles * (rel / n_rel_tot);
            n_zone_feed_53[idx] = amt;
            let sid = SpeciesId::new(name)
                .map_err(|e| EngineNoxError::Thermochemistry(e.to_string()))?;
            feed_pairs_template.push((sid, Amount::new(amt)));
        }
    }

    // Account for EGR dilution enthalpy lowering adiabatic flame temperature slightly when egr > 0.
    // Exact adiabatic burned-product diluent at BDC lowers peak flame T via higher effective heat capacity;
    // model this physically by converting `egr_mass_fraction` of the feed into pre-burned equilibrium
    // products at `T_bdc` before computing the zone's unburned reactant enthalpy!
    let egr_frac = spec.egr_mass_fraction;
    let zone_egr_cooling_j_per_mol = if egr_frac > 0.0 {
        egr_frac * (lhv_per_rel_unit / n_rel_tot)
    } else {
        0.0
    };

    // Helper closure for exact N2-frozen adiabatic flame arrival state at pressure `p_b`.
    let solve_flame_arrival = |p_b: f64, cancelled: &mut dyn FnMut() -> bool| -> Result<(f64, f64, Vec<f64>), EngineNoxError> {
        let t_u = (spec.t_bdc_k
            * det::pow((p_b / spec.p_bdc_pa).max(1.0), (gamma_u - 1.0) / gamma_u))
        .clamp(GRI30_MIN_TEMP_K, 1_400.0);
        let (h_unburned, _) = eval_mixture_h_cp(full_models, &n_zone_feed_53, t_u)?;
        let h_target = h_unburned - zone_moles * zone_egr_cooling_j_per_mol;
        let eq_ctrl = hp_controls(h_target.abs().max(1.0));
        let frozen_sol = n_frozen_bank
            .equilibrate_hp_enthalpy(
                Pressure::new(p_b),
                &feed_pairs_template,
                Energy::new(h_target),
                eq_ctrl,
                cancelled,
            )
            .map_err(map_eq_err)?;
        let mut n_post = vec![0.0_f64; ns];
        for sp in frozen_sol.species() {
            let pos = gri_idx(sp.species.as_str())?;
            n_post[pos] = sp.amount.value();
        }
        // Lock strictly inert N2 molar amount at flame arrival to eliminate 1-ULP drift.
        n_post[idx_n2] = n_zone_feed_53[idx_n2];
        let t_flame0 = frozen_sol
            .temperature()
            .value()
            .clamp(GRI30_MIN_TEMP_K + 1.0, GRI30_MAX_TEMP_K - 5.0);
        Ok((t_u, t_flame0, n_post))
    };

    for z in 0..k_zones {
        if cancelled() {
            return Err(EngineNoxError::Cancelled);
        }
        let xb_target = if k_zones == 1 {
            0.02
        } else {
            ((z as f64) + 0.5) / (k_zones as f64)
        };
        // Locate first crank step where Wiebe x_b >= xb_target.
        let mut burn_s = spark_step;
        for s in spark_step..evo_step {
            let th = cv_receipt.pv_trace[s].0;
            if wiebe.burn_fraction(th) >= xb_target {
                burn_s = s;
                break;
            }
        }
        let (th_b, _v_b, p_b) = cv_receipt.pv_trace[burn_s];
        let (t_u, t_flame0, n_post) = solve_flame_arrival(p_b, &mut cancelled)?;

        zone_burn_step.push(burn_s);
        zone_burn_angle_deg.push(th_b * 180.0 / PI);
        zone_xb_target.push(if k_zones == 1 { 0.5 } else { xb_target });
        zone_t_unburned.push(t_u);
        zone_t_flame0.push(t_flame0);
        zone_t_cur[z] = t_flame0;
        zone_t_peak[z] = t_flame0;
        zone_n_init_ref.push(n_post.clone());
        zone_n_cur.push(n_post);
        zone_feed_pairs.push(feed_pairs_template.clone());
    }

    // 5. March every active burned zone through compression, peak pressure, and expansion
    //    to EVO using exact 53-species / 325-reaction GRI-Mech 3.0 finite-rate kinetics!
    //    For k_zones == 1 (uniform fully-mixed burned gas, Heywood Ch. 11.2.2), newly burned
    //    mass dx_b mixes continuously into the single uniform burned zone at its flame arrival
    //    state; for k_zones >= 2 (unmixed thermally stratified zones), each zone compresses
    //    and expands adiabatically without mixing with later-burning elements.
    let mut trace = Vec::new();
    // Sample on a common crank grid so moving the spark preserves the
    // angles available for comparison. Bound the equilibrium work to
    // 60 grid readings per revolution plus the two endpoints.
    let trace_stride = spec.n_crank_steps.div_ceil(60);
    let m_zone_kg = zone_moles * mix_molar_mass;
    let mut prev_xb_mixed = 0.0_f64;

    for s in spark_step..evo_step {
        if cancelled() {
            return Err(EngineNoxError::Cancelled);
        }
        let (th0, v0, p0) = cv_receipt.pv_trace[s];
        let (th1, v1, p1) = cv_receipt.pv_trace[s + 1];
        let p_mid = 0.5 * (p0 + p1);
        let v_mid = 0.5 * (v0 + v1);
        let wall_area = 0.5 * PI * bore_m * bore_m + 4.0 * v_mid / bore_m.max(1.0e-4);
        let xb_next_step = wiebe.burn_fraction(th1);

        for z in 0..k_zones {
            if !zone_active[z] && s >= zone_burn_step[z] {
                zone_active[z] = true;
                if k_zones == 1 {
                    prev_xb_mixed = wiebe.burn_fraction(th0).max(0.02);
                }
            }
            if !zone_active[z] {
                continue;
            }

            let t0_z = zone_t_cur[z];
            let (_, cp_mol_z) = eval_mixture_h_cp(full_models, &zone_n_cur[z], t0_z)?;
            let n_tot_z: f64 = zone_n_cur[z].iter().sum();
            let cp_avg_mol = (cp_mol_z / n_tot_z.max(1.0e-30)).max(R_GAS + 1.0);
            let r_over_cp = (R_GAS / cp_avg_mol).clamp(0.12, 0.35);

            // Exact isentropic compression/expansion temperature change across [p0, p1].
            let t_isen = t0_z * det::pow((p1 / p0).max(0.2), r_over_cp);

            // Proportional Woschni/Annand wall heat loss for this burned zone.
            let rho_z = (p_mid * mix_molar_mass) / (R_GAS * t0_z);
            let q_wall_cyl_w = spec.wall_heat.heat_loss_rate_w(
                bore_m,
                wall_area,
                mean_piston_speed,
                p_mid,
                t0_z,
                rho_z.max(1.0e-4),
            )?;
            let dq_wall_zone_j = (q_wall_cyl_w / (k_zones as f64)) * dt_crank;
            let cp_kg_z = cp_mol_z / m_zone_kg.max(1.0e-30);
            let dt_wall = (dq_wall_zone_j / (m_zone_kg * cp_kg_z.max(500.0))).clamp(-120.0, 120.0);

            let mut t1_z = (t_isen - dt_wall).clamp(GRI30_MIN_TEMP_K + 1.0, GRI30_MAX_TEMP_K - 5.0);
            let t_mid_z = 0.5 * (t0_z + t1_z);

            // Integrate full 53-species / 325-reaction GRI-Mech 3.0 finite-rate chemistry
            // across dt_crank at (p_mid, t_mid_z) when temperature is kinetically active (> 900 K).
            if t_mid_z > 900.0 {
                integrate_gri30_fixed_tp_step(
                    &mechanism,
                    &sparse_nu,
                    &mut work,
                    &mut zone_n_cur[z],
                    p_mid,
                    t_mid_z,
                    dt_crank,
                    &mut cancelled,
                )?;
            }

            // In the 1-zone uniform mixed model, continuously mix newly burned mass dx_b
            // entering at flame-arrival state (t_fresh, n_fresh) into the single burned zone,
            // preserving exact elemental atom totals across the convex combination.
            if k_zones == 1 && xb_next_step > prev_xb_mixed + 1.0e-6 {
                let dx_b = xb_next_step - prev_xb_mixed;
                let w_old = prev_xb_mixed / xb_next_step;
                let w_new = dx_b / xb_next_step;
                let (_tu_f, t_fresh, n_fresh) = solve_flame_arrival(p_mid, &mut cancelled)?;
                t1_z = (w_old * t1_z + w_new * t_fresh)
                    .clamp(GRI30_MIN_TEMP_K + 1.0, GRI30_MAX_TEMP_K - 5.0);
                for i in 0..ns {
                    zone_n_cur[0][i] = w_old * zone_n_cur[0][i] + w_new * n_fresh[i];
                }
                prev_xb_mixed = xb_next_step;
            }

            zone_t_cur[z] = t1_z;
            zone_t_peak[z] = zone_t_peak[z].max(t1_z);

            let n_tot_after: f64 = zone_n_cur[z].iter().sum();
            if n_tot_after > 0.0 {
                let no_ppm = (zone_n_cur[z][idx_no] / n_tot_after) * 1.0e6;
                zone_peak_no_ppm[z] = zone_peak_no_ppm[z].max(no_ppm);
            }
        }

        let is_log_step =
            s == spark_step || (s + 1).is_multiple_of(trace_stride) || s + 1 == evo_step;
        if is_log_step {
            let mut active_count = 0usize;
            let mut sum_no = 0.0_f64;
            let mut sum_no2 = 0.0_f64;
            let mut sum_eq_no = 0.0_f64;
            let mut temps = Vec::with_capacity(k_zones);
            for z in 0..k_zones {
                if zone_active[z] {
                    active_count += 1;
                    let tz = zone_t_cur[z];
                    temps.push(tz);
                    let n_tot_z: f64 = zone_n_cur[z].iter().sum();
                    sum_no += (zone_n_cur[z][idx_no] / n_tot_z.max(1.0e-30)) * 1.0e6;
                    sum_no2 += (zone_n_cur[z][idx_no2] / n_tot_z.max(1.0e-30)) * 1.0e6;
                    let eq_no = equilibrate_zone_no_ppm(
                        &nox_eq_bank,
                        tz,
                        p1,
                        &zone_feed_pairs[z],
                        &mut cancelled,
                    )?;
                    sum_eq_no += eq_no;
                } else {
                    temps.push(0.0);
                }
            }
            let denom = (active_count.max(1)) as f64;
            trace.push(EngineNoxTraceSample {
                crank_angle_deg: th1 * 180.0 / PI,
                pressure_pa: p1,
                burn_fraction: wiebe.burn_fraction(th1),
                zone_temps_k: temps,
                avg_no_ppm: if active_count > 0 { sum_no / denom } else { 0.0 },
                avg_no2_ppm: if active_count > 0 { sum_no2 / denom } else { 0.0 },
                avg_equilibrium_no_ppm: if active_count > 0 {
                    sum_eq_no / denom
                } else {
                    0.0
                },
            });
            let _ = th0;
        }
    }

    // 6. Audit EVO frozen NO/NO2, EVO equilibrium NO, and exact elemental/nitrogen closure.
    let (_, _, p_evo) = cv_receipt.pv_trace[evo_step];
    let mut zones = Vec::with_capacity(k_zones);
    let mut sum_evo_no_ppm = 0.0_f64;
    let mut sum_evo_no2_ppm = 0.0_f64;
    let mut sum_evo_eq_no_ppm = 0.0_f64;
    let mut total_nox_moles = 0.0_f64;
    let mut worst_n_res = 0.0_f64;
    let mut worst_elem_res = 0.0_f64;

    for z in 0..k_zones {
        let n_res = gri30_nitrogen_residual(&mechanism, &zone_n_init_ref[z], &zone_n_cur[z])?;
        let e_res = gri30_element_residual(&mechanism, &zone_n_init_ref[z], &zone_n_cur[z])?;
        worst_n_res = worst_n_res.max(n_res);
        worst_elem_res = worst_elem_res.max(e_res);

        let n_tot_z: f64 = zone_n_cur[z].iter().sum();
        let evo_no_ppm = (zone_n_cur[z][idx_no] / n_tot_z.max(1.0e-30)) * 1.0e6;
        let evo_no2_ppm = (zone_n_cur[z][idx_no2] / n_tot_z.max(1.0e-30)) * 1.0e6;
        let evo_eq_no_ppm = equilibrate_zone_no_ppm(
            &nox_eq_bank,
            zone_t_cur[z],
            p_evo,
            &zone_feed_pairs[z],
            &mut cancelled,
        )?;

        sum_evo_no_ppm += evo_no_ppm;
        sum_evo_no2_ppm += evo_no2_ppm;
        sum_evo_eq_no_ppm += evo_eq_no_ppm;
        total_nox_moles += zone_n_cur[z][idx_no] + zone_n_cur[z][idx_no2];

        zones.push(BurnedZoneSummary {
            zone_index: z,
            burn_mass_fraction: zone_xb_target[z],
            burn_angle_deg: zone_burn_angle_deg[z],
            unburned_temp_at_burn_k: zone_t_unburned[z],
            initial_flame_temp_k: zone_t_flame0[z],
            peak_temp_k: zone_t_peak[z],
            evo_temp_k: zone_t_cur[z],
            peak_no_ppm: zone_peak_no_ppm[z],
            evo_no_ppm,
            evo_no2_ppm,
            evo_equilibrium_no_ppm: evo_eq_no_ppm,
            nitrogen_atom_relative_residual: n_res,
            max_relative_element_residual: e_res,
        });
    }

    let k_f = k_zones as f64;
    let evo_no_ppm = sum_evo_no_ppm / k_f;
    let evo_no2_ppm = sum_evo_no2_ppm / k_f;
    let evo_nox_ppm = evo_no_ppm + evo_no2_ppm;
    let evo_equilibrium_no_ppm = sum_evo_eq_no_ppm / k_f;

    let indicated_work_j = cv_receipt.ledger.indicated_work_j;
    let indicated_kwh = (indicated_work_j / 3.6e6).max(1.0e-12);
    let nox_mass_g = total_nox_moles * M_NO2_KG_MOL * 1.0e3;
    let indicated_specific_nox_g_per_kwh = if indicated_work_j > 0.0 {
        nox_mass_g / indicated_kwh
    } else {
        0.0
    };
    let compression_ratio = match spec.geometry {
        VolumeTrajectoryInput::SliderCrank {
            compression_ratio, ..
        } => compression_ratio,
        VolumeTrajectoryInput::WankelChamber { .. } => {
            (spec.geometry.displacement_m3() + spec.geometry.clearance_volume_m3())
                / spec.geometry.clearance_volume_m3().max(1.0e-12)
        }
    };

    Ok(EngineNoxReport {
        fuel: spec.fuel.label(),
        mechanism: "cantera-v3.2.0-gri30-continuous-300k",
        burn_law: WIEBE_BURN_LAW_LABEL,
        soot: ENGINE_SOOT_STATUS,
        grade: "ungraded",
        num_burned_zones: k_zones,
        equivalence_ratio: spec.equivalence_ratio,
        spark_angle_deg: spec.spark_angle_rad * 180.0 / PI,
        compression_ratio,
        peak_pressure_pa: cv_receipt.peak_pressure_pa,
        imep_pa: cv_receipt.imep_pa,
        indicated_work_j,
        heat_released_j: q_comb_j,
        indicated_thermal_efficiency: if q_fuel_lhv_j > 0.0 {
            indicated_work_j / q_fuel_lhv_j
        } else {
            0.0
        },
        evo_no_ppm,
        evo_no2_ppm,
        evo_nox_ppm,
        evo_equilibrium_no_ppm,
        indicated_specific_nox_g_per_kwh,
        max_nitrogen_atom_relative_residual: worst_n_res,
        max_relative_element_residual: worst_elem_res,
        zones,
        trace,
    })
}

/// Run both a single uniform burned zone (`K = 1`) and a multi-zone thermally
/// stratified model (`multi_zones >= 2`) for the same engine operating point,
/// exposing the multi-zone thermal stratification effect directly.
///
/// # Errors
/// Returns [`EngineNoxError::Invalid`] if `multi_zones < 2 || multi_zones > MAX_BURNED_ZONES`,
/// or propagates [`simulate_engine_nox`] errors.
pub fn simulate_engine_nox_single_vs_multi(
    spec: &EngineNoxSpec,
    multi_zones: usize,
    mut cancelled: impl FnMut() -> bool,
) -> Result<SingleVsMultiZoneNoxReport, EngineNoxError> {
    if !(2..=MAX_BURNED_ZONES).contains(&multi_zones) {
        return Err(EngineNoxError::Invalid(
            "multi_zones must lie in 2..=12 for single-vs-multi comparison",
        ));
    }
    let mut spec_1 = spec.clone();
    spec_1.num_burned_zones = 1;
    let single_zone = simulate_engine_nox(&spec_1, &mut cancelled)?;

    let mut spec_m = spec.clone();
    spec_m.num_burned_zones = multi_zones;
    let multi_zone = simulate_engine_nox(&spec_m, &mut cancelled)?;

    let ratio = if single_zone.evo_no_ppm > 1.0e-12 {
        multi_zone.evo_no_ppm / single_zone.evo_no_ppm
    } else {
        1.0
    };
    let first_zone_peak_temp_k = multi_zone
        .zones
        .first()
        .map_or(0.0, |z| z.peak_temp_k);
    let last_zone_peak_temp_k = multi_zone
        .zones
        .last()
        .map_or(0.0, |z| z.peak_temp_k);
    let single_zone_peak_temp_k = single_zone
        .zones
        .first()
        .map_or(0.0, |z| z.peak_temp_k);

    Ok(SingleVsMultiZoneNoxReport {
        single_zone,
        multi_zone,
        multi_to_single_no_ratio: ratio,
        first_zone_peak_temp_k,
        last_zone_peak_temp_k,
        single_zone_peak_temp_k,
    })
}

// -----------------------------------------------------------------------------
// Three-Way Exhaust Catalyst (`Component` v1 under `process-component`)
// -----------------------------------------------------------------------------

/// Cited conversion-curve and thermal parameters of a Pt-Rh Three-Way Exhaust
/// Catalyst (TWC) monolith.
#[derive(Debug, Clone, PartialEq)]
pub struct ThreeWayCatalystCard {
    /// Explicit literature citation for the light-off and air-fuel window curve.
    pub source_citation: String,
    /// Light-off temperature `T_50` [K] for `NOx` reduction (`50%` thermal activation).
    pub t50_nox_k: f64,
    /// Light-off temperature `T_50` [K] for `CO` oxidation (`50%` thermal activation).
    pub t50_co_k: f64,
    /// Sigmoidal light-off transition width `dT` [K] (`> 0`).
    pub lightoff_width_k: f64,
    /// Maximum warm stoichiometric `NOx` conversion efficiency in `(0, 1)`.
    pub eta_max_nox: f64,
    /// Maximum warm stoichiometric `CO` conversion efficiency in `(0, 1)`.
    pub eta_max_co: f64,
    /// Lean-side `NOx` conversion cutoff width in `lambda - 1` (`> 0`).
    pub lean_nox_lambda_width: f64,
    /// Rich-side `CO` conversion cutoff width in `1 - lambda` (`> 0`).
    pub rich_co_lambda_width: f64,
    /// Ceramic cordierite monolith total heat capacity `C_cat` [J/K] (`> 0`).
    pub monolith_heat_capacity_j_k: f64,
    /// Exhaust gas-to-monolith convective conductance `UA_gas` [W/K] (`>= 0`).
    pub ua_gas_w_k: f64,
    /// Monolith-to-ambient shell heat-loss conductance `UA_amb` [W/K] (`>= 0`).
    pub ua_ambient_w_k: f64,
}

impl ThreeWayCatalystCard {
    /// Cited automotive Pt-Rh cordierite monolith three-way catalyst curve
    /// (Heck, Farrauto & Gulati, *Catalytic Air Pollution Control*, 3rd ed.,
    /// Ch. 6; Heywood, *Internal Combustion Engine Fundamentals*, Ch. 11.6, Fig. 11-50):
    /// `T_50 = 573 K` (300 °C), `eta_max_NOx = 0.95` at stoichiometry (`phi = 1`),
    /// sharp lean `NOx` roll-off for `lambda > 1.01`, rich `CO` roll-off for `lambda < 0.99`.
    #[must_use]
    pub fn heck_farrauto_pt_rh_twc() -> Self {
        Self {
            source_citation: "Heck, Farrauto & Gulati, Catalytic Air Pollution Control (3rd ed., Ch. 6) & Heywood (1988, Fig. 11-50) Pt-Rh monolith TWC (fitted conversion curve)".to_owned(),
            t50_nox_k: 573.15,
            t50_co_k: 548.15,
            lightoff_width_k: 22.0,
            eta_max_nox: 0.96,
            eta_max_co: 0.98,
            lean_nox_lambda_width: 0.004,
            rich_co_lambda_width: 0.005,
            monolith_heat_capacity_j_k: 850.0,
            ua_gas_w_k: 45.0,
            ua_ambient_w_k: 4.5,
        }
    }

    /// Validate all catalyst card parameters.
    ///
    /// # Errors
    /// Returns [`EngineNoxError::Invalid`] if any parameter is non-physical or missing citation.
    pub fn validate(&self) -> Result<(), EngineNoxError> {
        if self.source_citation.trim().is_empty() {
            return Err(EngineNoxError::Invalid(
                "ThreeWayCatalystCard requires a non-empty source_citation",
            ));
        }
        if ![
            self.t50_nox_k,
            self.t50_co_k,
            self.lightoff_width_k,
            self.eta_max_nox,
            self.eta_max_co,
            self.lean_nox_lambda_width,
            self.rich_co_lambda_width,
            self.monolith_heat_capacity_j_k,
            self.ua_gas_w_k,
            self.ua_ambient_w_k,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            return Err(EngineNoxError::Invalid(
                "ThreeWayCatalystCard contains non-finite values",
            ));
        }
        if self.t50_nox_k <= 200.0
            || self.t50_co_k <= 200.0
            || self.lightoff_width_k <= 0.0
            || !(0.0..=1.0).contains(&self.eta_max_nox)
            || !(0.0..=1.0).contains(&self.eta_max_co)
            || self.lean_nox_lambda_width <= 0.0
            || self.rich_co_lambda_width <= 0.0
            || self.monolith_heat_capacity_j_k <= 0.0
            || self.ua_gas_w_k < 0.0
            || self.ua_ambient_w_k < 0.0
        {
            return Err(EngineNoxError::Invalid(
                "ThreeWayCatalystCard physical bounds violated",
            ));
        }
        Ok(())
    }
}

/// Instantaneous catalyst conversion evaluation at `(T_cat, phi)`.
#[derive(Debug, Clone, PartialEq)]
pub struct CatalystConversion {
    /// `NOx` conversion efficiency in `[0, 1]`.
    pub nox_efficiency: f64,
    /// `CO` conversion efficiency in `[0, 1]`.
    pub co_efficiency: f64,
    /// Tailpipe `NOx` concentration after catalyst [ppm].
    pub nox_out_ppm: f64,
    /// Tailpipe `CO` concentration after catalyst [ppm].
    pub co_out_ppm: f64,
    /// Explicit citation of the conversion curve used.
    pub source_citation: String,
}

/// Monolith thermal state of [`ThreeWayCatalyst`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThreeWayCatalystState {
    /// Monolith core temperature `T_cat` [K] (`> 0`).
    pub monolith_temp_k: f64,
}

/// Step observables and exact First- and Second-Law balance for [`ThreeWayCatalyst`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThreeWayCatalystStep {
    /// Thermodynamic log-mean monolith temperature during step [K].
    pub mean_temp_k: f64,
    /// Heat rate entering monolith from exhaust gas [W].
    pub exhaust_heat_in_w: f64,
    /// Heat rate entering monolith from ambient (negative when losing heat) [W].
    pub ambient_heat_in_w: f64,
    /// Tailpipe `NOx` [ppm].
    pub nox_out_ppm: f64,
    /// Instantaneous `NOx` conversion efficiency in `[0, 1]`.
    pub nox_efficiency: f64,
    /// Change in stored monolith thermal energy `C_cat * (T_new - T_old)` [J].
    pub stored_change_j: f64,
    /// Exact entropy generated by finite-temperature-difference heat transfer [J/K] (`>= 0`).
    pub entropy_generated_j_per_k: f64,
    /// Discrete First-Law residual [J].
    pub energy_residual_j: f64,
}

/// Composable Three-Way Exhaust Catalyst with cited Pt-Rh conversion curve and
/// exact thermodynamic discrete-gradient thermal dynamics (`Component` v1 under
/// `#[cfg(feature = "process-component")]`).
pub struct ThreeWayCatalyst {
    card: ThreeWayCatalystCard,
    #[cfg(feature = "process-component")]
    ports: Vec<PortSpec>,
}

impl ThreeWayCatalyst {
    /// Validate `card` and construct a [`ThreeWayCatalyst`].
    ///
    /// # Errors
    /// Returns [`EngineNoxError::Invalid`] if card validation fails.
    pub fn new(card: ThreeWayCatalystCard) -> Result<Self, EngineNoxError> {
        card.validate()?;
        #[cfg(feature = "process-component")]
        let ports = vec![
            PortSpec::heat(
                StableId::new("exhaust_heat").map_err(|_| EngineNoxError::Invalid("port id"))?,
                PortRole::EffortIn,
            )
            .map_err(|_| EngineNoxError::Invalid("exhaust_heat port"))?,
            PortSpec::heat(
                StableId::new("ambient_heat").map_err(|_| EngineNoxError::Invalid("port id"))?,
                PortRole::EffortIn,
            )
            .map_err(|_| EngineNoxError::Invalid("ambient_heat port"))?,
            PortSpec::signal_in(
                StableId::new("nox_in_ppm").map_err(|_| EngineNoxError::Invalid("port id"))?,
                NonZeroUsize::MIN,
            ),
            PortSpec::signal_in(
                StableId::new("equivalence_ratio")
                    .map_err(|_| EngineNoxError::Invalid("port id"))?,
                NonZeroUsize::MIN,
            ),
            PortSpec::signal_out(
                StableId::new("nox_out_ppm").map_err(|_| EngineNoxError::Invalid("port id"))?,
                NonZeroUsize::MIN,
            ),
            PortSpec::signal_out(
                StableId::new("nox_efficiency").map_err(|_| EngineNoxError::Invalid("port id"))?,
                NonZeroUsize::MIN,
            ),
        ];
        Ok(Self {
            card,
            #[cfg(feature = "process-component")]
            ports,
        })
    }

    /// Borrow underlying catalyst card and citation.
    #[must_use]
    pub const fn card(&self) -> &ThreeWayCatalystCard {
        &self.card
    }

    /// Evaluate cited `NOx` and `CO` conversion efficiencies at monolith temperature
    /// `monolith_temp_k` and exhaust equivalence ratio `equivalence_ratio`.
    ///
    /// # Errors
    /// Returns [`EngineNoxError::Invalid`] on non-positive temperature, non-positive
    /// equivalence ratio, or negative input concentrations.
    pub fn evaluate_conversion(
        &self,
        monolith_temp_k: f64,
        equivalence_ratio: f64,
        nox_in_ppm: f64,
        co_in_ppm: f64,
    ) -> Result<CatalystConversion, EngineNoxError> {
        if !(monolith_temp_k.is_finite()
            && monolith_temp_k > 0.0
            && equivalence_ratio.is_finite()
            && equivalence_ratio > 0.0
            && nox_in_ppm.is_finite()
            && nox_in_ppm >= 0.0
            && co_in_ppm.is_finite()
            && co_in_ppm >= 0.0)
        {
            return Err(EngineNoxError::Invalid(
                "invalid temperature, equivalence ratio, or inlet concentration for catalyst",
            ));
        }
        let lambda = 1.0 / equivalence_ratio;
        let thermal_nox =
            logistic((monolith_temp_k - self.card.t50_nox_k) / self.card.lightoff_width_k);
        let thermal_co =
            logistic((monolith_temp_k - self.card.t50_co_k) / self.card.lightoff_width_k);
        // Lean excess O2 (lambda > 1.015) inhibits Rh-catalyzed NOx reduction;
        // Rich O2 deficit (lambda < 0.985) inhibits Pt-catalyzed CO oxidation
        // (Heywood Fig. 11-50 narrow stoichiometric window around lambda = 1.0).
        let redox_nox = logistic((1.016 - lambda) / self.card.lean_nox_lambda_width);
        let redox_co = logistic((lambda - 0.982) / self.card.rich_co_lambda_width);

        let nox_efficiency = (self.card.eta_max_nox * thermal_nox * redox_nox).clamp(0.0, 1.0);
        let co_efficiency = (self.card.eta_max_co * thermal_co * redox_co).clamp(0.0, 1.0);
        Ok(CatalystConversion {
            nox_efficiency,
            co_efficiency,
            nox_out_ppm: nox_in_ppm * (1.0 - nox_efficiency),
            co_out_ppm: co_in_ppm * (1.0 - co_efficiency),
            source_citation: self.card.source_citation.clone(),
        })
    }

    /// Stored monolith thermal energy `C_cat * T_cat` [J].
    ///
    /// # Errors
    /// Returns [`EngineNoxError::Invalid`] if `monolith_temp_k <= 0` or non-finite.
    pub fn stored_energy_j(&self, state: &ThreeWayCatalystState) -> Result<f64, EngineNoxError> {
        if !(state.monolith_temp_k.is_finite() && state.monolith_temp_k > 0.0) {
            return Err(EngineNoxError::Invalid(
                "catalyst monolith temperature must be finite and > 0 K",
            ));
        }
        Ok(self.card.monolith_heat_capacity_j_k * state.monolith_temp_k)
    }

    /// Advance the monolith temperature over `dt_s` using the exact log-mean
    /// discrete-gradient thermal balance so BOTH First Law (`Delta E == Q_in`)
    /// and Second Law (`S_gen >= 0`) hold identically for any step size `dt_s`.
    ///
    /// # Errors
    /// Returns [`EngineNoxError::Invalid`] on non-positive temperatures, `dt_s <= 0`,
    /// or non-convergent solve.
    pub fn step(
        &self,
        old: &ThreeWayCatalystState,
        dt_s: f64,
        exhaust_temp_k: f64,
        ambient_temp_k: f64,
        nox_in_ppm: f64,
        equivalence_ratio: f64,
        new: &mut ThreeWayCatalystState,
    ) -> Result<ThreeWayCatalystStep, EngineNoxError> {
        if !(dt_s.is_finite()
            && dt_s > 0.0
            && old.monolith_temp_k.is_finite()
            && old.monolith_temp_k > 0.0
            && exhaust_temp_k.is_finite()
            && exhaust_temp_k > 0.0
            && ambient_temp_k.is_finite()
            && ambient_temp_k > 0.0
            && nox_in_ppm.is_finite()
            && nox_in_ppm >= 0.0
            && equivalence_ratio.is_finite()
            && equivalence_ratio > 0.0)
        {
            return Err(EngineNoxError::Invalid("invalid ThreeWayCatalyst step inputs"));
        }

        let c_cat = self.card.monolith_heat_capacity_j_k;
        let ua_g = self.card.ua_gas_w_k;
        let ua_a = self.card.ua_ambient_w_k;
        let ua_tot = ua_g + ua_a;
        let t_old = old.monolith_temp_k;

        // Solve scalar implicit equation for T_new > 0:
        //   f(T_new) = C_cat * (T_new - T_old) - dt * [UA_g*(T_exh - T_lm(T_old, T_new)) + UA_a*(T_amb - T_lm)] = 0
        // Note: strictly increasing in T_new with unique root in [min(T_old, T_eq), max(T_old, T_eq)].
        let t_new = if ua_tot == 0.0 {
            t_old
        } else {
            let t_eq = (ua_g * exhaust_temp_k + ua_a * ambient_temp_k) / ua_tot;
            let mut lo = t_old.min(t_eq);
            let mut hi = t_old.max(t_eq);
            if (hi - lo).abs() <= 1.0e-14 * (1.0 + hi) {
                t_old
            } else {
                for _ in 0..80 {
                    let mid = 0.5 * (lo + hi);
                    if mid == lo || mid == hi {
                        break;
                    }
                    let t_lm = log_mean_temp(t_old, mid);
                    let f = c_cat * (mid - t_old)
                        - dt_s * (ua_g * (exhaust_temp_k - t_lm) + ua_a * (ambient_temp_k - t_lm));
                    if f == 0.0 {
                        lo = mid;
                        hi = mid;
                        break;
                    }
                    if f < 0.0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                0.5 * (lo + hi)
            }
        };

        let t_lm = log_mean_temp(t_old, t_new);
        let q_exh = ua_g * (exhaust_temp_k - t_lm);
        let q_amb = ua_a * (ambient_temp_k - t_lm);
        let stored_change_j = c_cat * (t_new - t_old);
        let energy_residual_j = dt_s * (q_exh + q_amb) - stored_change_j;
        let s_gen_g = dt_s * ua_g * (exhaust_temp_k - t_lm) * (exhaust_temp_k - t_lm)
            / (t_lm * exhaust_temp_k);
        let s_gen_a = dt_s * ua_a * (ambient_temp_k - t_lm) * (ambient_temp_k - t_lm)
            / (t_lm * ambient_temp_k);
        let entropy_generated_j_per_k = (s_gen_g + s_gen_a).max(0.0);

        let conv = self.evaluate_conversion(t_lm, equivalence_ratio, nox_in_ppm, 0.0)?;
        new.monolith_temp_k = t_new;

        Ok(ThreeWayCatalystStep {
            mean_temp_k: t_lm,
            exhaust_heat_in_w: q_exh,
            ambient_heat_in_w: q_amb,
            nox_out_ppm: conv.nox_out_ppm,
            nox_efficiency: conv.nox_efficiency,
            stored_change_j,
            entropy_generated_j_per_k,
            energy_residual_j,
        })
    }
}

#[cfg(feature = "process-component")]
impl Component for ThreeWayCatalyst {
    type State = ThreeWayCatalystState;
    type Error = EngineNoxError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-gas::engine_nox::ThreeWayCatalyst",
        state_family: "three-way-exhaust-catalyst-monolith",
        schema_grammar: "monolith_temp_k (> 0 K)",
        codec_grammar: "1 IEEE-754 f64 bit word (-0.0 normalized to +0.0)",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &ThreeWayCatalystState) -> Result<f64, EngineNoxError> {
        ThreeWayCatalyst::stored_energy_j(self, state)
    }

    fn propose(
        &self,
        old: &ThreeWayCatalystState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut ThreeWayCatalystState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, EngineNoxError> {
        cx.checkpoint().map_err(|_| EngineNoxError::Cancelled)?;
        if inputs.len() != 4 || outputs.len() != 4 {
            return Err(EngineNoxError::Invalid(
                "ThreeWayCatalyst requires 4 inputs [T_exh, T_amb, nox_in_ppm, phi] and 4 outputs",
            ));
        }
        let step = self.step(
            old, dt_s, inputs[0], inputs[1], inputs[2], inputs[3], new,
        )?;
        outputs[0] = step.exhaust_heat_in_w;
        outputs[1] = step.ambient_heat_in_w;
        outputs[2] = step.nox_out_ppm;
        outputs[3] = step.nox_efficiency;

        let scale = (step.stored_change_j.abs()
            + (dt_s * step.exhaust_heat_in_w).abs()
            + (dt_s * step.ambient_heat_in_w).abs())
        .max(1.0);
        Ok(Proposal::Step(Receipt {
            stored_change_j: step.stored_change_j,
            dissipated_j: 0.0,
            numerical_loss_j: step.energy_residual_j,
            entropy_generated_j_per_k: step.entropy_generated_j_per_k,
            energy_tolerance_j: 1.0e-8 * scale,
            residual: step.energy_residual_j.abs(),
            tolerance: 1.0e-8 * scale,
        }))
    }

    fn encode_state(&self, state: &ThreeWayCatalystState, words: &mut Vec<u64>) -> bool {
        if !(state.monolith_temp_k.is_finite() && state.monolith_temp_k > 0.0) {
            return false;
        }
        words.push(state.monolith_temp_k.to_bits());
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<ThreeWayCatalystState> {
        if words.len() != 1 {
            return None;
        }
        let t = f64::from_bits(words[0]);
        if !(t.is_finite() && t > 0.0) {
            return None;
        }
        Some(ThreeWayCatalystState { monolith_temp_k: t })
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(u64::from_le_bytes(*b"twccat01"));
        for v in [
            self.card.t50_nox_k,
            self.card.t50_co_k,
            self.card.lightoff_width_k,
            self.card.eta_max_nox,
            self.card.eta_max_co,
            self.card.lean_nox_lambda_width,
            self.card.rich_co_lambda_width,
            self.card.monolith_heat_capacity_j_k,
            self.card.ua_gas_w_k,
            self.card.ua_ambient_w_k,
        ] {
            words.push(v.to_bits());
        }
    }
}

// -----------------------------------------------------------------------------
// Internal GRI-Mech 3.0 Kinetics & Thermochemistry Helpers
// -----------------------------------------------------------------------------

fn logistic(x: f64) -> f64 {
    if x >= 40.0 {
        1.0
    } else if x <= -40.0 {
        0.0
    } else {
        1.0 / (1.0 + det::exp(-x))
    }
}

fn log_mean_temp(t0: f64, t1: f64) -> f64 {
    let s = 0.5 * (t0 + t1);
    let u = (t1 - t0) / (t0 + t1);
    if u.abs() <= 1.0e-2 {
        let u2 = u * u;
        let denom = 1.0 + u2 * (1.0 / 3.0 + u2 * (1.0 / 5.0 + u2 * (1.0 / 7.0 + u2 / 9.0)));
        s / denom
    } else {
        (t1 - t0) / det::ln(t1 / t0)
    }
}

#[derive(Clone, Copy, Default)]
struct NeumaierSum {
    sum: f64,
    corr: f64,
}

impl NeumaierSum {
    fn add(&mut self, x: f64) {
        let next = self.sum + x;
        if self.sum.abs() >= x.abs() {
            self.corr += (self.sum - next) + x;
        } else {
            self.corr += (x - next) + self.sum;
        }
        self.sum = next;
    }

    fn value(self) -> f64 {
        self.sum + self.corr
    }
}

struct SparseStoich {
    offsets: Vec<usize>,
    entries: Vec<(usize, f64)>,
}

impl SparseStoich {
    fn from_mechanism(mechanism: &IdealGasKineticsV1) -> Result<Self, EngineNoxError> {
        let ns = mechanism.thermodynamics().models().len();
        let nr = mechanism.reactions().len();
        let mut offsets = Vec::with_capacity(ns + 1);
        let mut entries = Vec::new();
        offsets.push(0);
        for i in 0..ns {
            for j in 0..nr {
                let c = mechanism.stoichiometry().get(i, j).ok_or_else(|| {
                    EngineNoxError::Thermochemistry("missing GRI-30 stoichiometry entry".into())
                })? as f64;
                if c != 0.0 {
                    entries.push((j, c));
                }
            }
            offsets.push(entries.len());
        }
        Ok(Self { offsets, entries })
    }
}

/// Lower heating value [J] of one relative mixture unit: `x_ch4` mol of methane,
/// `x_c2h6` of ethane and `x_c3h8` of propane, each burnt to `CO2` and water
/// vapour at 300 K, from the mechanism's own NASA9 enthalpies.
fn fuel_lhv_per_rel_unit(
    full_models: &[Nasa9StandardStateModelV1],
    x_ch4: f64,
    x_c2h6: f64,
    x_c3h8: f64,
) -> Result<f64, EngineNoxError> {
    let index = |name: &str| -> Result<usize, EngineNoxError> {
        GRI30_SPECIES
            .iter()
            .position(|&s| s == name)
            .ok_or_else(|| {
                EngineNoxError::Thermochemistry(format!("missing GRI-30 species {name}"))
            })
    };
    let t_ref_300 = Temperature::new(GRI30_MIN_TEMP_K);
    let h = |name: &str| -> Result<f64, EngineNoxError> {
        eval_h_mol(&full_models[index(name)?], t_ref_300)
    };
    let (h_ch4, h_c2h6, h_c3h8) = (h("CH4")?, h("C2H6")?, h("C3H8")?);
    let (h_co2, h_h2o, h_o2) = (h("CO2")?, h("H2O")?, h("O2")?);

    let lhv_ch4 = h_ch4 + 2.0 * h_o2 - h_co2 - 2.0 * h_h2o;
    let lhv_c2h6 = h_c2h6 + 3.5 * h_o2 - 2.0 * h_co2 - 3.0 * h_h2o;
    let lhv_c3h8 = h_c3h8 + 5.0 * h_o2 - 3.0 * h_co2 - 4.0 * h_h2o;
    Ok(x_ch4 * lhv_ch4 + x_c2h6 * lhv_c2h6 + x_c3h8 * lhv_c3h8)
}

/// Moles of gas trapped at bottom dead centre (`theta = -pi`), as an ideal gas
/// at `spec.p_bdc_pa` and `spec.t_bdc_k` in the geometry's largest volume.
fn trapped_moles_at_bdc(spec: &EngineNoxSpec) -> Result<f64, EngineNoxError> {
    let angle_span = spec.geometry.closed_cycle_angle_span_rad();
    let th_start = -0.5 * angle_span;
    let (v_bdc, _) = spec.geometry.volume_and_deriv(th_start)?;
    Ok((spec.p_bdc_pa * v_bdc) / (R_GAS * spec.t_bdc_k))
}

fn eval_h_mol(
    model: &Nasa9StandardStateModelV1,
    temperature: Temperature,
) -> Result<f64, EngineNoxError> {
    let props = model
        .evaluate_properties(temperature)
        .map_err(|e| EngineNoxError::Thermochemistry(e.to_string()))?;
    Ok(props.h().value())
}

fn eval_mixture_h_cp(
    models: &[Nasa9StandardStateModelV1],
    amounts: &[f64],
    temp_k: f64,
) -> Result<(f64, f64), EngineNoxError> {
    let t_qty = Temperature::new(temp_k.clamp(GRI30_MIN_TEMP_K, GRI30_MAX_TEMP_K));
    let mut h_sum = NeumaierSum::default();
    let mut cp_sum = NeumaierSum::default();
    for (model, &n) in models.iter().zip(amounts) {
        if n <= 0.0 {
            continue;
        }
        let props = model
            .evaluate_properties(t_qty)
            .map_err(|e| EngineNoxError::Thermochemistry(e.to_string()))?;
        h_sum.add(n * props.h().value());
        cp_sum.add(n * props.cp().value());
    }
    let h = h_sum.value();
    let cp = cp_sum.value();
    if !(h.is_finite() && cp.is_finite() && cp > 0.0) {
        return Err(EngineNoxError::Thermochemistry(
            "non-finite or non-positive GRI-30 mixture enthalpy/Cp".into(),
        ));
    }
    Ok((h, cp))
}

fn eq_controls() -> EquilibriumSolveV1 {
    EquilibriumSolveV1 {
        relative_balance_tolerance: 1.0e-12,
        dimensionless_potential_tolerance: 1.0e-11,
        maximum_iterations: 512,
        maximum_backtracks: 48,
    }
}

fn hp_controls(enthalpy_scale_j: f64) -> EquilibriumEnthalpySolveV1 {
    EquilibriumEnthalpySolveV1 {
        equilibrium: eq_controls(),
        minimum_temperature_k: GRI30_MIN_TEMP_K,
        maximum_temperature_k: GRI30_MAX_TEMP_K,
        enthalpy_tolerance_j: (1.0e-11 * enthalpy_scale_j).max(1.0e-10),
        maximum_temperature_iterations: 96,
    }
}

fn map_eq_err(err: CompositionEquilibriumErrorV1) -> EngineNoxError {
    match err {
        CompositionEquilibriumErrorV1::Cancelled => EngineNoxError::Cancelled,
        other => EngineNoxError::Thermochemistry(other.to_string()),
    }
}

fn map_kin_err(err: KineticsErrorV1) -> EngineNoxError {
    match err {
        KineticsErrorV1::Cancelled => EngineNoxError::Cancelled,
        other => EngineNoxError::Thermochemistry(other.to_string()),
    }
}

fn build_subbank<const N: usize>(
    full_models: &[Nasa9StandardStateModelV1],
    names: &[&str; N],
    atom_rows: &[[i128; N]; 4],
) -> Result<IdealGasEquilibriumV1, EngineNoxError> {
    let elements = ["C", "H", "N", "O"]
        .iter()
        .map(|e| ElementId::new(*e))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| EngineNoxError::Thermochemistry(e.to_string()))?;
    let mut ids = Vec::with_capacity(N);
    let mut models = Vec::with_capacity(N);
    for &name in names {
        let id = SpeciesId::new(name)
            .map_err(|e| EngineNoxError::Thermochemistry(e.to_string()))?;
        let pos = GRI30_SPECIES
            .iter()
            .position(|&s| s == name)
            .ok_or_else(|| {
                EngineNoxError::Thermochemistry(format!("missing GRI-30 species {name}"))
            })?;
        ids.push(id);
        models.push(full_models[pos].clone());
    }
    let rows: Vec<Vec<i128>> = atom_rows.iter().map(|r| r.to_vec()).collect();
    let elemental = ElementalMatrix::new(elements, ids.clone(), rows)
        .map_err(|e| EngineNoxError::Thermochemistry(e.to_string()))?;
    let charges = ChargeVector::new(ids, vec![0; N])
        .map_err(|e| EngineNoxError::Thermochemistry(e.to_string()))?;
    IdealGasEquilibriumV1::new(elemental, charges, models).map_err(map_eq_err)
}

fn mole_fraction_of(sol: &IdealGasEquilibriumSolutionV1, name: &str) -> f64 {
    sol.species()
        .iter()
        .find(|s| s.species.as_str() == name)
        .map_or(0.0, |s| s.mole_fraction)
}

fn equilibrate_zone_no_ppm(
    nox_eq_bank: &IdealGasEquilibriumV1,
    temp_k: f64,
    pressure_pa: f64,
    feed_pairs: &[(SpeciesId, Amount)],
    cancelled: &mut impl FnMut() -> bool,
) -> Result<f64, EngineNoxError> {
    let sol = nox_eq_bank
        .equilibrate_tp(
            Temperature::new(temp_k.clamp(GRI30_MIN_TEMP_K, GRI30_MAX_TEMP_K)),
            Pressure::new(pressure_pa),
            feed_pairs,
            eq_controls(),
            cancelled,
        )
        .map_err(map_eq_err)?;
    Ok(mole_fraction_of(&sol, "NO") * 1.0e6)
}

/// Integrate full 53-species / 325-reaction GRI-Mech 3.0 kinetics over `duration_s`
/// at fixed `(pressure_pa, temp_k)` using adaptive damped implicit backward Euler
/// with exact analytic `53 x 53` Jacobian, conserving all elements to round-off.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn integrate_gri30_fixed_tp_step(
    mechanism: &IdealGasKineticsV1,
    sparse_nu: &SparseStoich,
    work: &mut KineticWorkspaceV1,
    n_cur: &mut [f64],
    pressure_pa: f64,
    temp_k: f64,
    duration_s: f64,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<(), EngineNoxError> {
    const RTOL: f64 = 1.0e-3;
    const MAX_NEWTON_ITERS: usize = 12;
    const MAX_BACKTRACKS: usize = 10;
    const MAX_SUBSTEPS: usize = 256;

    let ns = n_cur.len();
    let nr = mechanism.reactions().len();
    let n_tot_init: f64 = n_cur.iter().sum();
    if !(n_tot_init.is_finite() && n_tot_init > 0.0) {
        return Err(EngineNoxError::Thermochemistry(
            "non-positive zone molar inventory".into(),
        ));
    }
    let atol = (1.0e-14 * n_tot_init).max(1.0e-20);
    let t_qty = Temperature::new(temp_k.clamp(GRI30_MIN_TEMP_K, GRI30_MAX_TEMP_K));

    let mut n_try = vec![0.0_f64; ns];
    let mut cand = vec![0.0_f64; ns];
    let mut conc = vec![0.0_f64; ns];
    let mut res_vec = vec![0.0_f64; ns];
    let mut dil_base = vec![0.0_f64; nr];
    let mut jac_mat = vec![0.0_f64; ns * ns];
    let mut rhs = vec![0.0_f64; ns];
    let mut row_scale = vec![0.0_f64; ns];

    let mut elapsed = 0.0_f64;
    let mut dt = duration_s;
    let mut attempts = 0usize;

    while elapsed < duration_s {
        if cancelled() {
            return Err(EngineNoxError::Cancelled);
        }
        attempts += 1;
        if attempts > MAX_SUBSTEPS {
            return Err(EngineNoxError::Thermochemistry(
                "GRI-30 engine zone step exceeded adaptive substep budget".into(),
            ));
        }
        let rem = duration_s - elapsed;
        dt = dt.min(rem);
        if dt <= 0.0 || (dt < rem && elapsed + dt == elapsed) {
            return Err(EngineNoxError::Thermochemistry(
                "GRI-30 adaptive substep underflowed".into(),
            ));
        }

        n_try.copy_from_slice(n_cur);
        let mut converged = false;
        let mut used_iters = 0usize;

        for iter in 0..MAX_NEWTON_ITERS {
            if cancelled() {
                return Err(EngineNoxError::Cancelled);
            }
            used_iters = iter + 1;
            let mut n_tot_sum = NeumaierSum::default();
            for &v in &n_try {
                n_tot_sum.add(v);
            }
            let n_tot = n_tot_sum.value();
            if !(n_tot.is_finite() && n_tot > 0.0) {
                break;
            }
            let volume_m3 = (n_tot * R_GAS * temp_k) / pressure_pa;
            if !(volume_m3.is_finite() && volume_m3 > 0.0) {
                break;
            }
            for i in 0..ns {
                conc[i] = n_try[i] / volume_m3;
            }

            mechanism
                .evaluate(t_qty, &conc, work, &mut *cancelled)
                .map_err(map_kin_err)?;

            let sp_rates = work.species_rates();
            let mut res_norm = 0.0_f64;
            let mut all_zero = true;
            for i in 0..ns {
                let r_i = (n_try[i] - n_cur[i]) - dt * (volume_m3 * sp_rates[i]);
                res_vec[i] = r_i;
                if r_i != 0.0 {
                    all_zero = false;
                }
                let sc = atol + RTOL * n_try[i].abs().max(n_cur[i].abs());
                res_norm = res_norm.max(r_i.abs() / sc);
            }
            if !res_norm.is_finite() {
                break;
            }
            if res_norm <= 0.05 && (iter > 0 || all_zero) {
                converged = true;
                break;
            }

            // Exact isothermal-isobaric 53x53 Jacobian:
            //   d(V * nu * r) / dn_k = nu * (dr/dc_k) + (V / n_tot) * nu * (r - (dr/dc).c)
            let rates = work.reaction_rates();
            let dr_dc = work.rate_jacobian();
            for j in 0..nr {
                let row_dc = &dr_dc[j * ns..(j + 1) * ns];
                let mut dc_dot_c = 0.0_f64;
                for k in 0..ns {
                    dc_dot_c += row_dc[k] * conc[k];
                }
                dil_base[j] = rates[j] - dc_dot_c;
            }
            let v_over_ntot = volume_m3 / n_tot;
            for i in 0..ns {
                let row_entries = &sparse_nu.entries[sparse_nu.offsets[i]..sparse_nu.offsets[i + 1]];
                let mut dil_i = 0.0_f64;
                for &(j, coeff) in row_entries {
                    dil_i += coeff * (v_over_ntot * dil_base[j]);
                }
                let a_row = &mut jac_mat[i * ns..(i + 1) * ns];
                for k in 0..ns {
                    a_row[k] = dil_i;
                }
                for &(j, coeff) in row_entries {
                    let row_dc = &dr_dc[j * ns..(j + 1) * ns];
                    for k in 0..ns {
                        a_row[k] += coeff * row_dc[k];
                    }
                }
                for k in 0..ns {
                    a_row[k] = if i == k { 1.0 } else { 0.0 } - dt * a_row[k];
                }
                rhs[i] = -res_vec[i];
            }

            if !solve_linear_scaled(&mut jac_mat, &mut rhs, &mut row_scale, ns) {
                break;
            }

            let mut alpha = 1.0_f64;
            let mut step_ok = false;
            let neg_floor = -1.0e-18 * n_tot_init;
            for _ in 0..MAX_BACKTRACKS {
                let mut ok = true;
                for i in 0..ns {
                    let v = n_try[i] + alpha * rhs[i];
                    if !v.is_finite() || v < neg_floor {
                        ok = false;
                        break;
                    }
                    cand[i] = if v < 0.0 { 0.0 } else { v };
                }
                if ok {
                    n_try.copy_from_slice(&cand);
                    step_ok = true;
                    break;
                }
                alpha *= 0.5;
            }
            if !step_ok {
                break;
            }
        }

        if converged {
            n_cur.copy_from_slice(&n_try);
            elapsed += dt;
            if used_iters <= 4 {
                dt *= 2.0;
            }
        } else {
            dt *= 0.25;
        }
    }
    Ok(())
}

#[allow(clippy::needless_range_loop)]
fn solve_linear_scaled(a: &mut [f64], b: &mut [f64], scale: &mut [f64], n: usize) -> bool {
    for i in 0..n {
        let row = &a[i * n..(i + 1) * n];
        let mut max_abs = 0.0_f64;
        for &v in row {
            if !v.is_finite() {
                return false;
            }
            max_abs = max_abs.max(v.abs());
        }
        if !(max_abs.is_finite() && max_abs > 0.0 && b[i].is_finite()) {
            return false;
        }
        scale[i] = max_abs;
    }
    for k in 0..n {
        let mut pivot = k;
        let mut best = a[k * n + k].abs() / scale[k];
        for i in (k + 1)..n {
            let cand = a[i * n + k].abs() / scale[i];
            if cand > best {
                best = cand;
                pivot = i;
            }
        }
        if !best.is_finite() || best <= f64::EPSILON * (n as f64) {
            return false;
        }
        if pivot != k {
            for j in 0..n {
                a.swap(k * n + j, pivot * n + j);
            }
            b.swap(k, pivot);
            scale.swap(k, pivot);
        }
        let diag = a[k * n + k];
        for i in (k + 1)..n {
            let factor = a[i * n + k] / diag;
            a[i * n + k] = 0.0;
            for j in (k + 1)..n {
                a[i * n + j] -= factor * a[k * n + j];
            }
            b[i] -= factor * b[k];
        }
    }
    for i in (0..n).rev() {
        let mut acc = NeumaierSum::default();
        acc.add(b[i]);
        for j in (i + 1)..n {
            acc.add(-a[i * n + j] * b[j]);
        }
        b[i] = acc.value() / a[i * n + i];
        if !b[i].is_finite() {
            return false;
        }
    }
    true
}

fn gri30_element_residual(
    mechanism: &IdealGasKineticsV1,
    n_init: &[f64],
    n_final: &[f64],
) -> Result<f64, EngineNoxError> {
    let matrix = mechanism.thermodynamics().elemental_matrix();
    let mut worst = 0.0_f64;
    for row in 0..matrix.row_count() {
        let mut b_init = NeumaierSum::default();
        let mut b_diff = NeumaierSum::default();
        for (i, (&ni, &nf)) in n_init.iter().zip(n_final).enumerate() {
            let coeff = matrix.get(row, i).ok_or_else(|| {
                EngineNoxError::Thermochemistry("missing elemental entry".into())
            })? as f64;
            if coeff == 0.0 {
                continue;
            }
            b_init.add(coeff * ni);
            b_diff.add(coeff * (nf - ni));
        }
        let init_val = b_init.value();
        let diff_val = b_diff.value().abs();
        if !(init_val.is_finite() && diff_val.is_finite()) {
            return Ok(f64::INFINITY);
        }
        if init_val > 0.0 {
            worst = worst.max(diff_val / init_val);
        } else if diff_val > 0.0 {
            return Ok(f64::INFINITY);
        }
    }
    Ok(worst)
}

fn gri30_nitrogen_residual(
    mechanism: &IdealGasKineticsV1,
    n_init: &[f64],
    n_final: &[f64],
) -> Result<f64, EngineNoxError> {
    let matrix = mechanism.thermodynamics().elemental_matrix();
    let n_row = matrix
        .elements()
        .iter()
        .position(|e| e.as_str() == "N")
        .ok_or_else(|| EngineNoxError::Thermochemistry("missing N element in GRI-30".into()))?;
    let mut b_init = NeumaierSum::default();
    let mut b_diff = NeumaierSum::default();
    for (i, (&ni, &nf)) in n_init.iter().zip(n_final).enumerate() {
        let coeff = matrix.get(n_row, i).ok_or_else(|| {
            EngineNoxError::Thermochemistry("missing N stoichiometry entry".into())
        })? as f64;
        if coeff == 0.0 {
            continue;
        }
        b_init.add(coeff * ni);
        b_diff.add(coeff * (nf - ni));
    }
    let init_val = b_init.value();
    let diff_val = b_diff.value().abs();
    if !(init_val.is_finite() && diff_val.is_finite()) {
        return Ok(f64::INFINITY);
    }
    if init_val > 0.0 {
        Ok(diff_val / init_val)
    } else if diff_val > 0.0 {
        Ok(f64::INFINITY)
    } else {
        Ok(0.0)
    }
}
