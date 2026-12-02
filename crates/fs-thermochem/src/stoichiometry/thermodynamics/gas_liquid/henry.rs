//! Temperature-dependent Henry's-law solubility of atmospheric gases in pure
//! liquid water, executing the shared ideal gas/aqueous partition law.
//!
//! Primary source: International Association for the Properties of Water and
//! Steam (IAPWS), *Guideline on the Henry's Constant and Vapor-Liquid
//! Distribution Constant for Gases in H2O and D2O at High Temperatures*
//! (IAPWS G7-04, Kyoto, September 2004; based on Fernández-Prini, Alvarez &
//! Harvey, *J. Phys. Chem. Ref. Data* 32, 903–916, 2003), Eq. (3) and Table 2.
//! Solvent vapor pressure `p1*(T)` and saturated liquid density `rho_l*(T)`
//! are evaluated directly through [`crate::water::SaturatedWaterState`]
//! (IAPWS SR1-86(1992) / Wagner & Pruss 1993), matching Eq. (4) and Table 1
//! of IAPWS G7-04 without duplicating saturation correlations.
//!
//! Connection to [`super::IdealGasLiquidPartition`]: in the ideal-dilute limit
//! `x_2 = n_aq / n_H2O`, IAPWS Henry volatility `k_H(T) = lim_{x2->0} (f_2/x_2)`
//! gives `ln K_x(T) = ln(p_ref / k_H(T))` at reference pressure `p_ref` with
//! aqueous unit-activity stock `n_ref = n_H2O = rho_l*(T) * V_l / M_H2O`. Both
//! open-headspace solubility, equilibrium release on an absolute pressure drop,
//! and closed finite-headspace partitioning call the exact same partition law
//! helpers as `IdealGasLiquidPartition`.
//!
//! Scope boundaries (explicit no-claims):
//! - Pure ordinary liquid water (`H2O`) along its saturation boundary; no
//!   salinity / Sechenov salting-out correction is applied.
//! - Per IAPWS G7-04 Section 4, wide-range Eqs. (3)/(5) do not reproduce
//!   high-precision low-temperature (near-ambient) experimental solubility
//!   data to within their experimental uncertainty.
//! - Ideal gas fugacity and ideal-dilute liquid limit without Poynting
//!   high-pressure liquid fugacity corrections.
//! - [`GasHeadspaceBasis::TotalGasMoleFraction`] computes `y_i * P_abs`
//!   directly without refusing `P_abs < p1*(T)` or checking liquid boiling /
//!   cavitation; callers requiring vapor-pressure enforcement should use
//!   [`GasHeadspaceBasis::WaterSaturatedDryGasMoleFraction`] or enforce
//!   `P_abs >= point.water_vapor_pressure()` themselves.
//! - Physical molecular dissolution only; aqueous CO2 hydration and carbonate
//!   acid-base speciation belong to `acid_base::gas_liquid`.
//! - Equilibrium states and equilibrium release differences only; no bubble
//!   nucleation, mass-transfer kinetics, or cavitation dynamics.
//! - Temperatures outside each species' IAPWS G7-04 Table 2 fitted interval
//!   `[T_min, T_max]` are refused with [`GasLiquidError::OutsideValidity`]
//!   (`code == "outside_validity"`).

use super::{
    GasHeadspaceBasis, GasLiquidError, OUTSIDE_VALIDITY_CODE, Result,
    equilibrium_aqueous_amount_from_log_k, equilibrium_release_from_log_k, exp_positive,
    finite_equilibrium_from_log_k, nonnegative, partial_pressure_from_absolute, positive, sum,
    sum_slice, unit_interval,
};
use crate::water::{CRITICAL_TEMPERATURE_K, SaturatedWaterState};
use fs_math::det;
use fs_qty::{
    Amount, AmountConcentration, Density, Dimensionless, Mass, MolarMass, Pressure, Qty,
    Temperature, Volume,
};

/// Primary literature citation for the implemented Henry's-law correlation.
pub const IAPWS_G7_04_CITATION: &str = "IAPWS G7-04 (2004); Fernandez-Prini, Alvarez, and Harvey, J. Phys. Chem. Ref. Data 32, 903-916 (2003)";

/// Official IAPWS publication URL for Guideline G7-04.
pub const IAPWS_G7_04_URL: &str = "https://iapws.org/technical-guidance/release/HenGuide";

/// Standard molar mass of ordinary water (`H2O`) per IAPWS-95 [kg/mol].
pub const WATER_MOLAR_MASS_IAPWS95: MolarMass = MolarMass::new(0.018_015_268);

/// Standard reference pressure (`1 bar = 100 kPa`) used when expressing the
/// dimensionless mole-fraction equilibrium constant `K_x(T) = p_ref / k_H(T)`.
pub const IAPWS_G7_04_REFERENCE_PRESSURE: Pressure = Pressure::new(100_000.0);

/// IAPWS Henry volatility constant `k_H = lim_{x2->0}(f_2 / x_2)` [Pa].
pub type HenryVolatilityConstant = Pressure;

/// IUPAC concentration-basis Henry solubility constant `H^{cp} = c_aq / p`
/// [mol m^-3 Pa^-1].
pub type HenrySolubilityConcentration = Qty<-2, -1, 2, 0, 0, 1>;

/// Aqueous molality `b = n_aq / m_solvent` [mol kg^-1].
pub type Molality = Qty<0, -1, 0, 0, 0, 1>;

/// IUPAC molality-basis Henry solubility constant `H^{bp} = b_aq / p`
/// [mol kg^-1 Pa^-1].
pub type HenrySolubilityMolality = Qty<1, -2, 2, 0, 0, 1>;

/// Air components parameterized by IAPWS G7-04 Table 2 in pure liquid water.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DissolvedGasSpecies {
    /// Molecular nitrogen (`N2`, CAS 7727-37-9).
    Nitrogen,
    /// Molecular oxygen (`O2`, CAS 7782-44-7).
    Oxygen,
    /// Argon (`Ar`, CAS 7440-37-1).
    Argon,
    /// Carbon dioxide (`CO2`, CAS 124-38-9, physical molecular dissolution).
    CarbonDioxide,
}

#[derive(Clone, Copy)]
struct IapwsHenryParams {
    a: f64,
    b: f64,
    c: f64,
    t_min_k: f64,
    t_max_k: f64,
    rms_ln_kh: f64,
    citation: &'static str,
}

impl DissolvedGasSpecies {
    /// All four air components covered by this Henry's-law owner.
    pub const ALL: [Self; 4] = [
        Self::Nitrogen,
        Self::Oxygen,
        Self::Argon,
        Self::CarbonDioxide,
    ];

    /// Chemical formula symbol for diagnostics and structured logs.
    #[must_use]
    pub const fn formula(self) -> &'static str {
        match self {
            Self::Nitrogen => "N2",
            Self::Oxygen => "O2",
            Self::Argon => "Ar",
            Self::CarbonDioxide => "CO2",
        }
    }

    /// CAS registry number of the pure gas component.
    #[must_use]
    pub const fn cas_number(self) -> &'static str {
        match self {
            Self::Nitrogen => "7727-37-9",
            Self::Oxygen => "7782-44-7",
            Self::Argon => "7440-37-1",
            Self::CarbonDioxide => "124-38-9",
        }
    }

    /// Inclusive IAPWS G7-04 Table 2 fitted temperature validity bounds
    /// `(T_min, T_max)` [K].
    #[must_use]
    pub const fn temperature_bounds(self) -> (Temperature, Temperature) {
        let p = self.params();
        (Temperature::new(p.t_min_k), Temperature::new(p.t_max_k))
    }

    /// IAPWS G7-04 Table 5 root-mean-square deviation in `ln(k_H)` against the
    /// selected high-temperature data (`T > 333.15 K`).
    #[must_use]
    pub const fn iapws_high_temperature_rms_ln_kh(self) -> f64 {
        self.params().rms_ln_kh
    }

    /// Primary source citation for this species' correlation parameters.
    #[must_use]
    pub const fn source_citation(self) -> &'static str {
        self.params().citation
    }

    const fn index(self) -> usize {
        match self {
            Self::Nitrogen => 0,
            Self::Oxygen => 1,
            Self::Argon => 2,
            Self::CarbonDioxide => 3,
        }
    }

    const fn params(self) -> IapwsHenryParams {
        // Exact coefficients, fitted bounds, and Table 5 RMS deviations from
        // IAPWS G7-04 (2004), Tables 2 and 5 (H2O solvent).
        match self {
            Self::Nitrogen => IapwsHenryParams {
                a: -9.675_78,
                b: 4.721_62,
                c: 11.705_85,
                t_min_k: 278.12,
                t_max_k: 636.46,
                rms_ln_kh: 0.0372,
                citation: IAPWS_G7_04_CITATION,
            },
            Self::Oxygen => IapwsHenryParams {
                a: -9.448_33,
                b: 4.438_22,
                c: 11.420_05,
                t_min_k: 274.15,
                t_max_k: 616.52,
                rms_ln_kh: 0.0377,
                citation: IAPWS_G7_04_CITATION,
            },
            Self::Argon => IapwsHenryParams {
                a: -8.409_54,
                b: 4.295_87,
                c: 10.527_79,
                t_min_k: 273.19,
                t_max_k: 568.36,
                rms_ln_kh: 0.0443,
                citation: IAPWS_G7_04_CITATION,
            },
            Self::CarbonDioxide => IapwsHenryParams {
                a: -8.554_45,
                b: 4.011_95,
                c: 9.523_45,
                t_min_k: 274.19,
                t_max_k: 642.66,
                rms_ln_kh: 0.0528,
                citation: IAPWS_G7_04_CITATION,
            },
        }
    }
}

impl core::fmt::Display for DissolvedGasSpecies {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.formula())
    }
}

/// Temperature-evaluated IAPWS G7-04 Henry's-law partition point in pure
/// liquid water, executing the shared ideal gas/aqueous partition law.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HenrySolubilityPoint {
    species: DissolvedGasSpecies,
    temperature: Temperature,
    reference_pressure: Pressure,
    water_vapor_pressure: Pressure,
    water_liquid_density: Density,
    henry_volatility: HenryVolatilityConstant,
    ln_kh_pa: f64,
    ln_kh_over_1gpa: Dimensionless,
    henry_solubility_concentration: HenrySolubilityConcentration,
    henry_solubility_molality: HenrySolubilityMolality,
}

/// Equilibrium dissolved content of one gas species in pure liquid water at a
/// declared temperature, partial pressure, and liquid solvent volume.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DissolvedGasState {
    /// Dissolved gas component.
    pub species: DissolvedGasSpecies,
    /// Liquid temperature [K].
    pub temperature: Temperature,
    /// Equilibrium species partial pressure in the gas phase [Pa].
    pub partial_pressure: Pressure,
    /// Pure liquid water volume [m3].
    pub solvent_volume: Volume,
    /// Pure liquid water mass `rho_l*(T) * V_l` [kg].
    pub solvent_mass: Mass,
    /// Pure liquid water molar inventory `m_H2O / M_H2O` [mol].
    pub solvent_amount: Amount,
    /// Equilibrium dissolved gas amount [mol].
    pub amount: Amount,
    /// Equilibrium dissolved gas molar concentration [mol/m3].
    pub concentration: AmountConcentration,
    /// Equilibrium dissolved gas molality [mol/kg].
    pub molality: Molality,
}

/// Equilibrium dissolved-gas release of one species across a declared drop in
/// absolute headspace pressure at constant liquid temperature.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DissolvedGasRelease {
    /// Dissolved gas component.
    pub species: DissolvedGasSpecies,
    /// Constant liquid temperature [K].
    pub temperature: Temperature,
    /// Initial absolute total pressure before depressurization [Pa].
    pub initial_total_pressure: Pressure,
    /// Final absolute total pressure after depressurization [Pa].
    pub final_total_pressure: Pressure,
    /// Headspace mole-fraction basis applied at both pressures.
    pub basis: GasHeadspaceBasis,
    /// Equilibrium dissolved state at the initial pressure.
    pub initial: DissolvedGasState,
    /// Equilibrium dissolved state at the final pressure.
    pub final_state: DissolvedGasState,
    /// Equilibrium released amount, `initial.amount - final_state.amount` [mol].
    pub released_amount: Amount,
    /// Equilibrium released concentration per liquid volume [mol/m3].
    pub released_concentration: AmountConcentration,
    /// Equilibrium released molality per solvent mass [mol/kg].
    pub released_molality: Molality,
}

/// Closed finite-headspace equilibrium for a single gas species at its
/// temperature-bound IAPWS G7-04 Henry's-law partition point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DissolvedGasFiniteEquilibrium {
    /// Evaluated Henry's-law partition point at the liquid/gas temperature.
    pub point: HenrySolubilityPoint,
    /// Supplied total of gas plus aqueous species amounts [mol].
    pub total_amount: Amount,
    /// Liquid solvent volume [m3].
    pub solvent_volume: Volume,
    /// Liquid solvent mass [kg].
    pub solvent_mass: Mass,
    /// Liquid solvent molar inventory used as `n_ref` [mol].
    pub solvent_amount: Amount,
    /// Ideal-gas headspace volume [m3].
    pub gas_volume: Volume,
    /// Equilibrium gas-phase amount [mol].
    pub gas_amount: Amount,
    /// Equilibrium aqueous amount [mol].
    pub aqueous_amount: Amount,
    /// Equilibrium aqueous concentration [mol/m3].
    pub aqueous_concentration: AmountConcentration,
    /// Equilibrium aqueous molality [mol/kg].
    pub aqueous_molality: Molality,
    /// Equilibrium species partial pressure in the headspace [Pa].
    pub partial_pressure: Pressure,
    /// Independently reduced `gas + aqueous - total` [mol].
    pub component_balance_residual: Amount,
    /// Recomputed `ln((n_aq / n_H2O) / (p_partial / k_H))`; `None` if total is 0.
    pub log_equilibrium_residual: Option<Dimensionless>,
}

/// Caller-declared component and mole fraction for multi-component dissolved-gas
/// equilibrium calculations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GasComponentFraction {
    /// Gas species in the headspace mixture.
    pub species: DissolvedGasSpecies,
    /// Component mole fraction in `[0, 1]` on the declared [`GasHeadspaceBasis`].
    pub mole_fraction: Dimensionless,
}

/// Multi-component equilibrium dissolved gas state in pure liquid water at one
/// temperature and absolute total pressure.
#[derive(Clone, Debug, PartialEq)]
pub struct DissolvedGasMixtureState {
    /// Liquid temperature [K].
    pub temperature: Temperature,
    /// Absolute total headspace pressure [Pa].
    pub total_absolute_pressure: Pressure,
    /// Headspace mole-fraction basis applied to every component.
    pub basis: GasHeadspaceBasis,
    /// Pure liquid water volume [m3].
    pub solvent_volume: Volume,
    /// Saturation vapor pressure of pure water at `temperature` [Pa].
    pub water_vapor_pressure: Pressure,
    /// Per-component equilibrium dissolved states in caller order.
    pub components: Vec<DissolvedGasState>,
    /// Sum of dissolved gas amounts across all declared components [mol].
    pub total_amount: Amount,
    /// Sum of dissolved gas concentrations across all declared components [mol/m3].
    pub total_concentration: AmountConcentration,
    /// Sum of dissolved gas molalities across all declared components [mol/kg].
    pub total_molality: Molality,
}

/// Multi-component equilibrium dissolved-gas release across a declared drop in
/// absolute total pressure at constant liquid temperature.
#[derive(Clone, Debug, PartialEq)]
pub struct DissolvedGasMixtureRelease {
    /// Constant liquid temperature [K].
    pub temperature: Temperature,
    /// Initial absolute total headspace pressure [Pa].
    pub initial_total_pressure: Pressure,
    /// Final absolute total headspace pressure [Pa].
    pub final_total_pressure: Pressure,
    /// Headspace mole-fraction basis applied at both pressures.
    pub basis: GasHeadspaceBasis,
    /// Pure liquid water volume [m3].
    pub solvent_volume: Volume,
    /// Saturation vapor pressure of pure water at `temperature` [Pa].
    pub water_vapor_pressure: Pressure,
    /// Per-component equilibrium release results in caller order.
    pub components: Vec<DissolvedGasRelease>,
    /// Total equilibrium released gas amount across all declared components [mol].
    pub total_released_amount: Amount,
    /// Total equilibrium released gas concentration per liquid volume [mol/m3].
    pub total_released_concentration: AmountConcentration,
    /// Total equilibrium released gas molality per solvent mass [mol/kg].
    pub total_released_molality: Molality,
}

impl HenrySolubilityPoint {
    /// Evaluate IAPWS G7-04 Eq. (3) for `species` in pure liquid water at
    /// `temperature`.
    ///
    /// Refuses nonfinite temperatures and temperatures outside the species'
    /// inclusive IAPWS G7-04 Table 2 fitted interval `[T_min, T_max]` with
    /// [`GasLiquidError::OutsideValidity`] (`code == "outside_validity"`).
    pub fn at_temperature(species: DissolvedGasSpecies, temperature: Temperature) -> Result<Self> {
        let params = species.params();
        let t = temperature.value();
        if !t.is_finite() || !(params.t_min_k..=params.t_max_k).contains(&t) {
            return Err(GasLiquidError::OutsideValidity {
                code: OUTSIDE_VALIDITY_CODE,
                axis: "temperature",
                value: t,
                min: params.t_min_k,
                max: params.t_max_k,
            });
        }
        let water = SaturatedWaterState::at_temperature(temperature).map_err(|_| {
            GasLiquidError::OutsideValidity {
                code: OUTSIDE_VALIDITY_CODE,
                axis: "temperature",
                value: t,
                min: params.t_min_k,
                max: params.t_max_k,
            }
        })?;
        let tr = t / CRITICAL_TEMPERATURE_K;
        let tau = 1.0 - tr;
        // IAPWS G7-04 Eq. (3):
        // ln(k_H / p1*) = A / T_R + B * tau^0.355 / T_R + C * T_R^(-0.41) * exp(tau)
        let ln_kh_over_p1 = sum([
            params.a / tr,
            params.b * det::pow(tau, 0.355) / tr,
            params.c * det::pow(tr, -0.41) * det::exp(tau),
        ])?;
        let water_vapor_pressure = water.pressure();
        let water_liquid_density = water.liquid_density();
        let ln_kh_pa = sum([ln_kh_over_p1, det::ln(water_vapor_pressure.value())])?;
        let kh_pa = exp_positive(ln_kh_pa, "Henry volatility constant loses range")?;
        let ln_kh_over_1gpa = sum([ln_kh_pa, -det::ln(1.0e9)])?;

        let henry_volatility: HenryVolatilityConstant = Pressure::new(kh_pa);
        let henry_solubility_molality: HenrySolubilityMolality =
            Dimensionless::new(1.0) / (WATER_MOLAR_MASS_IAPWS95 * henry_volatility);
        let henry_solubility_concentration: HenrySolubilityConcentration =
            henry_solubility_molality * water_liquid_density;
        if !henry_solubility_molality.value().is_finite()
            || henry_solubility_molality.value() <= 0.0
            || !henry_solubility_concentration.value().is_finite()
            || henry_solubility_concentration.value() <= 0.0
        {
            return Err(GasLiquidError::Arithmetic(
                "Henry solubility constant loses positive range",
            ));
        }

        Ok(Self {
            species,
            temperature,
            reference_pressure: IAPWS_G7_04_REFERENCE_PRESSURE,
            water_vapor_pressure,
            water_liquid_density,
            henry_volatility,
            ln_kh_pa,
            ln_kh_over_1gpa: Dimensionless::new(ln_kh_over_1gpa),
            henry_solubility_concentration,
            henry_solubility_molality,
        })
    }

    /// Evaluated dissolved-gas species.
    #[must_use]
    pub const fn species(&self) -> DissolvedGasSpecies {
        self.species
    }

    /// Evaluated liquid temperature [K].
    #[must_use]
    pub const fn temperature(&self) -> Temperature {
        self.temperature
    }

    /// Pure-water saturation vapor pressure `p1*(T)` from IAPWS SR1-86(1992) [Pa].
    #[must_use]
    pub const fn water_vapor_pressure(&self) -> Pressure {
        self.water_vapor_pressure
    }

    /// Pure-water saturated liquid density `rho_l*(T)` from IAPWS SR1-86(1992) [kg/m3].
    #[must_use]
    pub const fn water_liquid_density(&self) -> Density {
        self.water_liquid_density
    }

    /// IAPWS Henry volatility constant `k_H(T) = lim_{x2->0}(f_2 / x_2)` [Pa].
    #[must_use]
    pub const fn henry_volatility(&self) -> HenryVolatilityConstant {
        self.henry_volatility
    }

    /// Dimensionless `ln(k_H(T) / 1 GPa)` matching IAPWS G7-04 Table 6.
    #[must_use]
    pub const fn ln_kh_over_1gpa(&self) -> Dimensionless {
        self.ln_kh_over_1gpa
    }

    /// Concentration-basis Henry solubility `H^{cp}(T) = c_aq / p` [mol m^-3 Pa^-1].
    #[must_use]
    pub const fn henry_solubility_concentration(&self) -> HenrySolubilityConcentration {
        self.henry_solubility_concentration
    }

    /// Molality-basis Henry solubility `H^{bp}(T) = b_aq / p` [mol kg^-1 Pa^-1].
    #[must_use]
    pub const fn henry_solubility_molality(&self) -> HenrySolubilityMolality {
        self.henry_solubility_molality
    }

    /// Standard reference pressure used by [`Self::log_mole_fraction_equilibrium_constant`].
    #[must_use]
    pub const fn reference_pressure(&self) -> Pressure {
        self.reference_pressure
    }

    /// Dimensionless `ln K_x(T) = ln(p_ref / k_H(T))` feeding the shared ideal
    /// gas/aqueous partition law with unit-activity solvent stock `n_ref = n_H2O`.
    #[must_use]
    pub fn log_mole_fraction_equilibrium_constant(&self) -> Dimensionless {
        Dimensionless::new(det::ln(self.reference_pressure.value()) - self.ln_kh_pa)
    }

    /// Primary source citation for this Henry's-law evaluation.
    #[must_use]
    pub const fn source_citation(&self) -> &'static str {
        self.species.source_citation()
    }

    /// Pure-water solvent mass and molar stock corresponding to `solvent_volume`
    /// at the evaluated liquid temperature.
    pub fn solvent_mass_and_amount(&self, solvent_volume: Volume) -> Result<(Mass, Amount)> {
        positive(
            solvent_volume.value(),
            "positive liquid solvent volume required",
        )?;
        let solvent_mass: Mass = self.water_liquid_density * solvent_volume;
        let solvent_amount: Amount = solvent_mass / WATER_MOLAR_MASS_IAPWS95;
        if !solvent_mass.value().is_finite()
            || solvent_mass.value() <= 0.0
            || !solvent_amount.value().is_finite()
            || solvent_amount.value() <= 0.0
        {
            return Err(GasLiquidError::Arithmetic(
                "liquid solvent inventory loses positive range",
            ));
        }
        Ok((solvent_mass, solvent_amount))
    }

    /// Compute the component partial pressure from an absolute total headspace
    /// pressure and mole fraction under the declared [`GasHeadspaceBasis`].
    ///
    /// Note that [`GasHeadspaceBasis::TotalGasMoleFraction`] returns
    /// `y_i * P_abs` without checking `P_abs >= p1*(T)`; use
    /// [`GasHeadspaceBasis::WaterSaturatedDryGasMoleFraction`] (or guard
    /// `P_abs >= self.water_vapor_pressure()`) when liquid stability above the
    /// solvent vapor pressure must be enforced.
    pub fn partial_pressure(
        &self,
        total_absolute_pressure: Pressure,
        mole_fraction: Dimensionless,
        basis: GasHeadspaceBasis,
    ) -> Result<Pressure> {
        partial_pressure_from_absolute(
            total_absolute_pressure,
            mole_fraction,
            basis,
            Some(self.water_vapor_pressure),
        )
    }

    /// Equilibrium dissolved content at a declared species partial pressure and
    /// liquid solvent volume, computed via the shared ideal gas/aqueous
    /// partition law.
    pub fn equilibrium_dissolved(
        &self,
        partial_pressure: Pressure,
        solvent_volume: Volume,
    ) -> Result<DissolvedGasState> {
        let (solvent_mass, solvent_amount) = self.solvent_mass_and_amount(solvent_volume)?;
        let amount = equilibrium_aqueous_amount_from_log_k(
            self.log_mole_fraction_equilibrium_constant().value(),
            self.reference_pressure.value(),
            partial_pressure,
            solvent_amount,
        )?;
        self.build_dissolved_state(
            partial_pressure,
            solvent_volume,
            solvent_mass,
            solvent_amount,
            amount,
        )
    }

    /// Equilibrium dissolved content from absolute total headspace pressure,
    /// component mole fraction, headspace basis, and liquid solvent volume.
    pub fn equilibrium_dissolved_at_total_pressure(
        &self,
        total_absolute_pressure: Pressure,
        mole_fraction: Dimensionless,
        basis: GasHeadspaceBasis,
        solvent_volume: Volume,
    ) -> Result<DissolvedGasState> {
        let partial_pressure =
            self.partial_pressure(total_absolute_pressure, mole_fraction, basis)?;
        self.equilibrium_dissolved(partial_pressure, solvent_volume)
    }

    /// Equilibrium dissolved amount released across a declared drop in absolute
    /// total pressure (`final_total_pressure <= initial_total_pressure`) at the
    /// constant liquid temperature, computed via the shared partition law.
    pub fn equilibrium_release_on_pressure_drop(
        &self,
        initial_total_pressure: Pressure,
        final_total_pressure: Pressure,
        mole_fraction: Dimensionless,
        basis: GasHeadspaceBasis,
        solvent_volume: Volume,
    ) -> Result<DissolvedGasRelease> {
        let p_init = nonnegative(
            initial_total_pressure.value(),
            "invalid initial absolute total pressure",
        )?;
        let p_final = nonnegative(
            final_total_pressure.value(),
            "invalid final absolute total pressure",
        )?;
        if p_final > p_init {
            return Err(GasLiquidError::Invalid(
                "final absolute pressure must not exceed initial absolute pressure for a pressure drop",
            ));
        }
        let initial_partial =
            self.partial_pressure(initial_total_pressure, mole_fraction, basis)?;
        let final_partial = self.partial_pressure(final_total_pressure, mole_fraction, basis)?;
        let (solvent_mass, solvent_amount) = self.solvent_mass_and_amount(solvent_volume)?;
        let release = equilibrium_release_from_log_k(
            self.log_mole_fraction_equilibrium_constant().value(),
            self.reference_pressure.value(),
            initial_partial,
            final_partial,
            solvent_amount,
        )?;
        let initial = self.build_dissolved_state(
            initial_partial,
            solvent_volume,
            solvent_mass,
            solvent_amount,
            release.initial_aqueous_amount,
        )?;
        let final_state = self.build_dissolved_state(
            final_partial,
            solvent_volume,
            solvent_mass,
            solvent_amount,
            release.final_aqueous_amount,
        )?;
        let released_concentration: AmountConcentration = release.released_amount / solvent_volume;
        let released_molality: Molality = release.released_amount / solvent_mass;
        if !released_concentration.value().is_finite()
            || released_concentration.value() < 0.0
            || !released_molality.value().is_finite()
            || released_molality.value() < 0.0
        {
            return Err(GasLiquidError::Arithmetic(
                "released dissolved-gas density loses range",
            ));
        }
        Ok(DissolvedGasRelease {
            species: self.species,
            temperature: self.temperature,
            initial_total_pressure,
            final_total_pressure,
            basis,
            initial,
            final_state,
            released_amount: release.released_amount,
            released_concentration,
            released_molality,
        })
    }

    /// Close a finite gas-plus-aqueous species total across `solvent_volume`
    /// and ideal-gas `gas_volume` using the exact same partition law as
    /// [`super::IdealGasLiquidPartition::finite_equilibrium`].
    pub fn finite_headspace_equilibrium(
        &self,
        total_amount: Amount,
        solvent_volume: Volume,
        gas_volume: Volume,
    ) -> Result<DissolvedGasFiniteEquilibrium> {
        let (solvent_mass, solvent_amount) = self.solvent_mass_and_amount(solvent_volume)?;
        let solved = finite_equilibrium_from_log_k(
            self.log_mole_fraction_equilibrium_constant().value(),
            self.temperature.value(),
            self.reference_pressure.value(),
            total_amount,
            solvent_amount,
            gas_volume,
        )?;
        let aqueous_concentration: AmountConcentration = solved.aqueous_amount / solvent_volume;
        let aqueous_molality: Molality = solved.aqueous_amount / solvent_mass;
        if !aqueous_concentration.value().is_finite()
            || aqueous_concentration.value() < 0.0
            || !aqueous_molality.value().is_finite()
            || aqueous_molality.value() < 0.0
        {
            return Err(GasLiquidError::Arithmetic(
                "finite-headspace dissolved concentration loses range",
            ));
        }
        Ok(DissolvedGasFiniteEquilibrium {
            point: *self,
            total_amount,
            solvent_volume,
            solvent_mass,
            solvent_amount,
            gas_volume,
            gas_amount: solved.gas_amount,
            aqueous_amount: solved.aqueous_amount,
            aqueous_concentration,
            aqueous_molality,
            partial_pressure: solved.partial_pressure,
            component_balance_residual: solved.component_balance_residual,
            log_equilibrium_residual: solved.log_equilibrium_residual,
        })
    }

    fn build_dissolved_state(
        &self,
        partial_pressure: Pressure,
        solvent_volume: Volume,
        solvent_mass: Mass,
        solvent_amount: Amount,
        amount: Amount,
    ) -> Result<DissolvedGasState> {
        let concentration: AmountConcentration = amount / solvent_volume;
        let molality: Molality = amount / solvent_mass;
        if !concentration.value().is_finite()
            || concentration.value() < 0.0
            || !molality.value().is_finite()
            || molality.value() < 0.0
        {
            return Err(GasLiquidError::Arithmetic(
                "dissolved gas concentration loses range",
            ));
        }
        Ok(DissolvedGasState {
            species: self.species,
            temperature: self.temperature,
            partial_pressure,
            solvent_volume,
            solvent_mass,
            solvent_amount,
            amount,
            concentration,
            molality,
        })
    }
}

/// Evaluate equilibrium dissolved content for a caller-declared multi-component
/// gas mixture in pure liquid water at one temperature and absolute pressure.
pub fn dissolved_gas_mixture_at_total_pressure(
    temperature: Temperature,
    total_absolute_pressure: Pressure,
    components: &[GasComponentFraction],
    basis: GasHeadspaceBasis,
    solvent_volume: Volume,
) -> Result<DissolvedGasMixtureState> {
    validate_mixture_composition(components)?;
    let mut states = Vec::with_capacity(components.len());
    let mut amounts = Vec::with_capacity(components.len());
    let mut vapor_pressure = Pressure::new(0.0);
    let mut solvent_mass = Mass::new(0.0);
    for (idx, component) in components.iter().enumerate() {
        let point = HenrySolubilityPoint::at_temperature(component.species, temperature)?;
        let state = point.equilibrium_dissolved_at_total_pressure(
            total_absolute_pressure,
            component.mole_fraction,
            basis,
            solvent_volume,
        )?;
        if idx == 0 {
            vapor_pressure = point.water_vapor_pressure();
            solvent_mass = state.solvent_mass;
        }
        amounts.push(state.amount.value());
        states.push(state);
    }
    let total_amount = Amount::new(sum_slice(&amounts)?);
    let total_concentration: AmountConcentration = total_amount / solvent_volume;
    let total_molality: Molality = total_amount / solvent_mass;
    if !total_concentration.value().is_finite()
        || total_concentration.value() < 0.0
        || !total_molality.value().is_finite()
        || total_molality.value() < 0.0
    {
        return Err(GasLiquidError::Arithmetic(
            "mixture dissolved-gas total loses range",
        ));
    }
    Ok(DissolvedGasMixtureState {
        temperature,
        total_absolute_pressure,
        basis,
        solvent_volume,
        water_vapor_pressure: vapor_pressure,
        components: states,
        total_amount,
        total_concentration,
        total_molality,
    })
}

/// Evaluate equilibrium dissolved-gas release for a caller-declared
/// multi-component gas mixture across an isothermal drop in absolute pressure.
pub fn dissolved_gas_mixture_release_on_pressure_drop(
    temperature: Temperature,
    initial_total_pressure: Pressure,
    final_total_pressure: Pressure,
    components: &[GasComponentFraction],
    basis: GasHeadspaceBasis,
    solvent_volume: Volume,
) -> Result<DissolvedGasMixtureRelease> {
    validate_mixture_composition(components)?;
    let mut releases = Vec::with_capacity(components.len());
    let mut released_amounts = Vec::with_capacity(components.len());
    let mut vapor_pressure = Pressure::new(0.0);
    let mut solvent_mass = Mass::new(0.0);
    for (idx, component) in components.iter().enumerate() {
        let point = HenrySolubilityPoint::at_temperature(component.species, temperature)?;
        let release = point.equilibrium_release_on_pressure_drop(
            initial_total_pressure,
            final_total_pressure,
            component.mole_fraction,
            basis,
            solvent_volume,
        )?;
        if idx == 0 {
            vapor_pressure = point.water_vapor_pressure();
            solvent_mass = release.initial.solvent_mass;
        }
        released_amounts.push(release.released_amount.value());
        releases.push(release);
    }
    let total_released_amount = Amount::new(sum_slice(&released_amounts)?);
    let total_released_concentration: AmountConcentration = total_released_amount / solvent_volume;
    let total_released_molality: Molality = total_released_amount / solvent_mass;
    if !total_released_concentration.value().is_finite()
        || total_released_concentration.value() < 0.0
        || !total_released_molality.value().is_finite()
        || total_released_molality.value() < 0.0
    {
        return Err(GasLiquidError::Arithmetic(
            "mixture released-gas total loses range",
        ));
    }
    Ok(DissolvedGasMixtureRelease {
        temperature,
        initial_total_pressure,
        final_total_pressure,
        basis,
        solvent_volume,
        water_vapor_pressure: vapor_pressure,
        components: releases,
        total_released_amount,
        total_released_concentration,
        total_released_molality,
    })
}

fn validate_mixture_composition(components: &[GasComponentFraction]) -> Result<()> {
    if components.is_empty() {
        return Err(GasLiquidError::Invalid(
            "gas mixture requires at least one component",
        ));
    }
    let mut seen = [false; 4];
    let mut fractions = Vec::with_capacity(components.len());
    for component in components {
        let slot = component.species.index();
        if seen[slot] {
            return Err(GasLiquidError::Invalid(
                "duplicate dissolved-gas species in mixture",
            ));
        }
        seen[slot] = true;
        fractions.push(unit_interval(
            component.mole_fraction.value(),
            "gas mole fraction must lie in [0, 1]",
        )?);
    }
    let total_fraction = sum_slice(&fractions)?;
    if total_fraction > 1.0 + 1e-12 {
        return Err(GasLiquidError::Invalid("gas mole fractions exceed unity"));
    }
    Ok(())
}
