//! Ideal gas/aqueous partition from formation-Gibbs sources or temperature-bound
//! Henry's-law correlations.
//!
//! For the exactly conserved equation `species(g) -> species(aq)`,
//! `a_aq = K * p_partial/p_ref`, with `ln K = -Delta_r G/(R T)` for fixed-T
//! formation-Gibbs sources (`IdealGasLiquidPartition`), or
//! `ln K_x(T) = ln(p_ref / k_H(T))` with solvent molar stock `n_ref = n_H2O`
//! for temperature-dependent IAPWS G7-04 Henry's-law solubility in pure water
//! ([`henry`]). Both entry paths execute the same ideal gas/aqueous partition
//! law without creating a second partition equation.
//!
//! This owner explicitly adopts ideal gas fugacity and the common aqueous
//! approximation `a_aq=n_aq/n_ref`. The supplied `n_ref` is an amount at unit
//! activity; a unit-molality reference does not become a concentration basis.
//! IUPAC distinguishes molality/pressure and concentration/pressure Henry
//! constants: <https://goldbook.iupac.org/terms/view/09026> and
//! <https://goldbook.iupac.org/terms/view/09024>.
//!
//! A finite ideal headspace also satisfies `p_partial=n_g R T/V_g`.
//! Thus `n_aq/n_g = n_ref K R T/(V_g p_ref)` and a closed two-phase total
//! has an algebraic partition. No transfer coefficient, time evolution,
//! measured salinity correction, dissolved reaction or gas-mixture EOS is
//! inferred. Standard reference pressure is not an experimentally validated
//! range of actual gas partial pressures; this closure is an explicit ideal
//! model.

/// Temperature-dependent IAPWS G7-04 dissolved-gas solubility in pure water
/// built on the shared ideal gas/aqueous partition law.
pub mod henry;

pub use henry::{
    DissolvedGasFiniteEquilibrium, DissolvedGasMixtureRelease, DissolvedGasMixtureState,
    DissolvedGasRelease, DissolvedGasSpecies, DissolvedGasState, GasComponentFraction,
    HenrySolubilityConcentration, HenrySolubilityMolality, HenrySolubilityPoint,
    HenryVolatilityConstant, IAPWS_G7_04_CITATION, IAPWS_G7_04_REFERENCE_PRESSURE, IAPWS_G7_04_URL,
    Molality, WATER_MOLAR_MASS_IAPWS95, dissolved_gas_mixture_at_total_pressure,
    dissolved_gas_mixture_release_on_pressure_drop,
};

use super::{FormationGibbsSource, StandardReactionGibbs, Sum};
use crate::{
    SpeciesId, UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K,
    stoichiometry::{ConservedReaction, ReactionBalanceError},
};
use fs_math::det;
use fs_qty::{Amount, Dimensionless, Dims, Pressure, QuantitySpec, Volume};

/// Canonical machine-readable error code for queries outside tabulated or
/// fitted validity bounds.
pub const OUTSIDE_VALIDITY_CODE: &str = "outside_validity";

/// Invalid partition declarations, source admission, validity bounds, or
/// numerical range loss.
#[derive(Clone, Debug, PartialEq)]
pub enum GasLiquidError {
    /// Original exact reaction or original selected property source refused.
    Source(ReactionBalanceError),
    /// The equation, phase, basis, stock, pressure or volume does not fit this model.
    Invalid(&'static str),
    /// A query coordinate lies outside the source-stated tabulated/fitted validity range.
    OutsideValidity {
        /// Machine-readable refusal code (`"outside_validity"`).
        code: &'static str,
        /// Coordinate axis name (for example `"temperature"`).
        axis: &'static str,
        /// Requested coordinate value in coherent SI units.
        value: f64,
        /// Inclusive lower validity bound in coherent SI units.
        min: f64,
        /// Inclusive upper validity bound in coherent SI units.
        max: f64,
    },
    /// A required positive result or independent residual is unrepresentable.
    Arithmetic(&'static str),
}
impl GasLiquidError {
    /// Machine-readable classification code for structured refusal handling.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Source(_) => "source",
            Self::Invalid(_) => "invalid",
            Self::OutsideValidity { code, .. } => code,
            Self::Arithmetic(_) => "arithmetic",
        }
    }
}
impl core::fmt::Display for GasLiquidError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::OutsideValidity {
                code,
                axis,
                value,
                min,
                max,
            } => write!(
                f,
                "ideal gas/aqueous partition: {code} ({axis}={value}, valid=[{min}, {max}])"
            ),
            _ => write!(f, "ideal gas/aqueous partition: {self:?}"),
        }
    }
}
impl std::error::Error for GasLiquidError {}
impl From<ReactionBalanceError> for GasLiquidError {
    fn from(error: ReactionBalanceError) -> Self {
        Self::Source(error)
    }
}
type Result<T> = core::result::Result<T, GasLiquidError>;

/// Basis for converting a gas component's mole fraction and absolute total
/// headspace pressure into its equilibrium partial pressure.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GasHeadspaceBasis {
    /// Mole fraction is already on the total headspace gas basis:
    /// `p_i = y_i * P_abs`.
    ///
    /// This basis does **not** check or refuse `P_abs < p_sat(T)` (solvent
    /// boiling/cavitation); callers requiring liquid-stability enforcement
    /// against solvent vapor pressure should select
    /// [`Self::WaterSaturatedDryGasMoleFraction`] or guard `P_abs >= p_sat(T)`
    /// explicitly.
    TotalGasMoleFraction,
    /// Mole fraction is on the dry-gas basis in a headspace saturated with
    /// solvent vapor at the liquid temperature:
    /// `p_i = y_i_dry * (P_abs - p_sat(T))`, refusing `P_abs < p_sat(T)`.
    WaterSaturatedDryGasMoleFraction,
}

/// Equilibrium dissolved-amount release across a declared drop in species
/// partial pressure under the ideal gas/aqueous partition law.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GasLiquidPressureDropRelease {
    /// Initial species partial pressure before depressurization [Pa].
    pub initial_partial_pressure: Pressure,
    /// Final species partial pressure after depressurization [Pa].
    pub final_partial_pressure: Pressure,
    /// Equilibrium aqueous amount at the initial partial pressure [mol].
    pub initial_aqueous_amount: Amount,
    /// Equilibrium aqueous amount at the final partial pressure [mol].
    pub final_aqueous_amount: Amount,
    /// Equilibrium amount released on depressurization, `initial - final` [mol].
    pub released_amount: Amount,
}

/// Original neutral transfer equation and its matched standard-state evidence.
#[derive(Clone, Debug)]
pub struct IdealGasLiquidPartition {
    reaction: ConservedReaction,
    standard: StandardReactionGibbs,
    gas: SpeciesId,
    aqueous: SpeciesId,
}

/// Algebraic closed-inventory partition at the retained source temperature.
#[derive(Clone, Debug)]
pub struct FiniteGasLiquidEquilibrium {
    model: IdealGasLiquidPartition,
    /// Supplied total of both phase amounts [mol].
    pub total_amount: Amount,
    /// Explicit aqueous amount corresponding to unit activity [mol].
    pub amount_at_unit_activity: Amount,
    /// Fixed ideal-gas headspace volume [m3].
    pub gas_volume: Volume,
    /// Retained gas amount [mol], independently represented even when tiny.
    pub gas_amount: Amount,
    /// Retained aqueous amount [mol], independently represented even when tiny.
    pub aqueous_amount: Amount,
    /// Species partial pressure in the ideal headspace [Pa].
    pub partial_pressure: Pressure,
    /// Independently reduced `gas + aqueous - total` [mol].
    pub component_balance_residual: Amount,
    /// Recomputed `ln(a_aq/(p_partial/p_ref)/K)`; undefined for an empty total.
    /// This is a numerical diagnostic, not a source-uncertainty certificate.
    pub log_equilibrium_residual: Option<Dimensionless>,
}
impl FiniteGasLiquidEquilibrium {
    /// Retained original equation, phase identities and property receipts.
    pub fn model(&self) -> &IdealGasLiquidPartition {
        &self.model
    }
}

impl IdealGasLiquidPartition {
    /// Admit exactly one neutral gas molecule to the same neutral aqueous
    /// formula with coefficients -1/+1. No scaled or dissociating equation is
    /// silently reinterpreted. Original source claims must own their phases,
    /// aqueous infinite-dilution reference, and common T/p/reference convention.
    pub fn from_sources(
        reaction: ConservedReaction,
        gas: SpeciesId,
        aqueous: SpeciesId,
        sources: &[FormationGibbsSource<'_>],
    ) -> Result<Self> {
        if gas == aqueous
            || reaction.terms().len() != 2
            || !reaction
                .terms()
                .iter()
                .any(|t| t.species == gas && t.coefficient == -1)
            || !reaction
                .terms()
                .iter()
                .any(|t| t.species == aqueous && t.coefficient == 1)
            || reaction
                .definitions
                .iter()
                .any(|definition| definition.charge != 0)
        {
            return Err(GasLiquidError::Invalid(
                "require two distinct neutral phase species with gas -1 and aqueous +1",
            ));
        }
        // Exact elemental identity follows from the original admitted conserved
        // two-species -1/+1 equation, not by parsing a species-name suffix.
        let standard = reaction.standard_gibbs_change(sources)?;
        for source in sources {
            let gas_phase = *source.species == gas;
            require_phase(source, &standard, gas_phase)?;
        }
        Ok(Self {
            reaction,
            standard,
            gas,
            aqueous,
        })
    }

    /// Original exactly conserved unit transfer equation.
    pub fn reaction(&self) -> &ConservedReaction {
        &self.reaction
    }
    /// Original standard Gibbs result and each selected source receipt.
    pub fn standard(&self) -> &StandardReactionGibbs {
        &self.standard
    }
    /// Original gas species identity.
    pub fn gas(&self) -> &SpeciesId {
        &self.gas
    }
    /// Original aqueous species identity.
    pub fn aqueous(&self) -> &SpeciesId {
        &self.aqueous
    }

    /// Compute species partial pressure `y_i * P_abs` from a nonnegative
    /// absolute total pressure and a gas mole fraction in `[0, 1]`.
    pub fn partial_pressure_from_total(
        total_absolute_pressure: Pressure,
        mole_fraction: Dimensionless,
    ) -> Result<Pressure> {
        partial_pressure_from_absolute(
            total_absolute_pressure,
            mole_fraction,
            GasHeadspaceBasis::TotalGasMoleFraction,
            None,
        )
    }

    /// Ideal equilibrium aqueous stock at a declared nonnegative partial
    /// pressure. `n_ref` remains independent of solution volume and density.
    pub fn equilibrium_aqueous_amount(
        &self,
        partial_pressure: Pressure,
        amount_at_unit_activity: Amount,
    ) -> Result<Amount> {
        equilibrium_aqueous_amount_from_log_k(
            self.standard.log_equilibrium_constant().value(),
            self.standard.reference_pressure().value(),
            partial_pressure,
            amount_at_unit_activity,
        )
    }

    /// Equilibrium dissolved amount released across a declared drop in species
    /// partial pressure at the fixed source temperature.
    pub fn equilibrium_release_on_pressure_drop(
        &self,
        initial_partial_pressure: Pressure,
        final_partial_pressure: Pressure,
        amount_at_unit_activity: Amount,
    ) -> Result<GasLiquidPressureDropRelease> {
        equilibrium_release_from_log_k(
            self.standard.log_equilibrium_constant().value(),
            self.standard.reference_pressure().value(),
            initial_partial_pressure,
            final_partial_pressure,
            amount_at_unit_activity,
        )
    }

    /// Ideal species partial pressure `n_g R T/V_g`, at the source temperature.
    /// Other headspace gases do not replace this species' amount or pressure.
    pub fn ideal_partial_pressure(
        &self,
        gas_amount: Amount,
        gas_volume: Volume,
    ) -> Result<Pressure> {
        ideal_partial_pressure_at(self.standard.temperature().value(), gas_amount, gas_volume)
    }

    /// Close a finite gas-plus-aqueous component total. The gas volume and
    /// aqueous activity-reference amount remain distinct explicit inputs.
    /// Both positive tails are retained independently; unrepresentable positive
    /// stocks or pressure refuse instead of being clipped to zero.
    pub fn finite_equilibrium(
        &self,
        total: Amount,
        amount_at_unit_activity: Amount,
        gas_volume: Volume,
    ) -> Result<FiniteGasLiquidEquilibrium> {
        let solved = finite_equilibrium_from_log_k(
            self.standard.log_equilibrium_constant().value(),
            self.standard.temperature().value(),
            self.standard.reference_pressure().value(),
            total,
            amount_at_unit_activity,
            gas_volume,
        )?;
        Ok(FiniteGasLiquidEquilibrium {
            model: self.clone(),
            total_amount: total,
            amount_at_unit_activity,
            gas_volume,
            gas_amount: solved.gas_amount,
            aqueous_amount: solved.aqueous_amount,
            partial_pressure: solved.partial_pressure,
            component_balance_residual: solved.component_balance_residual,
            log_equilibrium_residual: solved.log_equilibrium_residual,
        })
    }
}

struct FinitePartitionSolution {
    gas_amount: Amount,
    aqueous_amount: Amount,
    partial_pressure: Pressure,
    component_balance_residual: Amount,
    log_equilibrium_residual: Option<Dimensionless>,
}

fn partial_pressure_from_absolute(
    total_absolute_pressure: Pressure,
    mole_fraction: Dimensionless,
    basis: GasHeadspaceBasis,
    solvent_vapor_pressure: Option<Pressure>,
) -> Result<Pressure> {
    let total_p = nonnegative(
        total_absolute_pressure.value(),
        "invalid absolute total pressure",
    )?;
    unit_interval(
        mole_fraction.value(),
        "gas mole fraction must lie in [0, 1]",
    )?;
    let partial = match basis {
        GasHeadspaceBasis::TotalGasMoleFraction => mole_fraction * total_absolute_pressure,
        GasHeadspaceBasis::WaterSaturatedDryGasMoleFraction => {
            let p_sat = solvent_vapor_pressure.ok_or(GasLiquidError::Invalid(
                "water-saturated dry-gas basis requires solvent vapor pressure",
            ))?;
            let p_sat_val = nonnegative(p_sat.value(), "invalid solvent vapor pressure")?;
            if total_p < p_sat_val {
                return Err(GasLiquidError::Invalid(
                    "absolute total pressure below solvent saturation vapor pressure",
                ));
            }
            let dry_total: Pressure = total_absolute_pressure - p_sat;
            mole_fraction * dry_total
        }
    };
    if !partial.value().is_finite() || partial.value() < 0.0 {
        return Err(GasLiquidError::Arithmetic("partial pressure loses range"));
    }
    Ok(partial)
}

fn equilibrium_aqueous_amount_from_log_k(
    log_k: f64,
    reference_pressure_pa: f64,
    partial_pressure: Pressure,
    amount_at_unit_activity: Amount,
) -> Result<Amount> {
    let pressure = nonnegative(partial_pressure.value(), "invalid species partial pressure")?;
    let basis = positive(
        amount_at_unit_activity.value(),
        "positive aqueous activity amount required",
    )?;
    let p_ref = positive(
        reference_pressure_pa,
        "positive reference pressure required",
    )?;
    if !log_k.is_finite() {
        return Err(GasLiquidError::Arithmetic(
            "nonfinite log equilibrium constant",
        ));
    }
    if pressure == 0.0 {
        return Ok(Amount::new(0.0));
    }
    let log_amount = sum([det::ln(basis), log_k, det::ln(pressure), -det::ln(p_ref)])?;
    Ok(Amount::new(exp_positive(
        log_amount,
        "equilibrium aqueous amount loses range",
    )?))
}

fn equilibrium_release_from_log_k(
    log_k: f64,
    reference_pressure_pa: f64,
    initial_partial_pressure: Pressure,
    final_partial_pressure: Pressure,
    amount_at_unit_activity: Amount,
) -> Result<GasLiquidPressureDropRelease> {
    let p_init = nonnegative(
        initial_partial_pressure.value(),
        "invalid initial species partial pressure",
    )?;
    let p_final = nonnegative(
        final_partial_pressure.value(),
        "invalid final species partial pressure",
    )?;
    if p_final > p_init {
        return Err(GasLiquidError::Invalid(
            "final species partial pressure must not exceed initial partial pressure",
        ));
    }
    let initial_aqueous_amount = equilibrium_aqueous_amount_from_log_k(
        log_k,
        reference_pressure_pa,
        initial_partial_pressure,
        amount_at_unit_activity,
    )?;
    let final_aqueous_amount = equilibrium_aqueous_amount_from_log_k(
        log_k,
        reference_pressure_pa,
        final_partial_pressure,
        amount_at_unit_activity,
    )?;
    let released_amount = initial_aqueous_amount - final_aqueous_amount;
    if !released_amount.value().is_finite() || released_amount.value() < 0.0 {
        return Err(GasLiquidError::Arithmetic(
            "released aqueous amount loses monotonicity or range",
        ));
    }
    Ok(GasLiquidPressureDropRelease {
        initial_partial_pressure,
        final_partial_pressure,
        initial_aqueous_amount,
        final_aqueous_amount,
        released_amount,
    })
}

fn ideal_partial_pressure_at(
    temperature_k: f64,
    gas_amount: Amount,
    gas_volume: Volume,
) -> Result<Pressure> {
    let amount = nonnegative(gas_amount.value(), "invalid gas amount")?;
    let volume = positive(gas_volume.value(), "positive gas volume required")?;
    let temperature = positive(temperature_k, "positive temperature required")?;
    if amount == 0.0 {
        return Ok(Pressure::new(0.0));
    }
    let pressure = exp_positive(
        sum([
            det::ln(amount),
            det::ln(UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K),
            det::ln(temperature),
            -det::ln(volume),
        ])?,
        "ideal partial pressure loses range",
    )?;
    Ok(Pressure::new(pressure))
}

fn finite_equilibrium_from_log_k(
    log_k: f64,
    temperature_k: f64,
    reference_pressure_pa: f64,
    total: Amount,
    amount_at_unit_activity: Amount,
    gas_volume: Volume,
) -> Result<FinitePartitionSolution> {
    let amount = nonnegative(total.value(), "invalid combined phase amount")?;
    let basis = positive(
        amount_at_unit_activity.value(),
        "positive aqueous activity amount required",
    )?;
    let volume = positive(gas_volume.value(), "positive gas volume required")?;
    let temperature = positive(temperature_k, "positive temperature required")?;
    let p_ref = positive(
        reference_pressure_pa,
        "positive reference pressure required",
    )?;
    if !log_k.is_finite() {
        return Err(GasLiquidError::Arithmetic(
            "nonfinite log equilibrium constant",
        ));
    }
    let (gas, aqueous) = if amount == 0.0 {
        (0.0, 0.0)
    } else {
        let log_ratio = sum([
            det::ln(basis),
            log_k,
            det::ln(UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K),
            det::ln(temperature),
            -det::ln(volume),
            -det::ln(p_ref),
        ])?;
        // Divide by 1+small, avoiding overflow in the dominant ratio.
        // The minor stock is not obtained by subtracting from the total.
        let small = det::exp(-log_ratio.abs());
        let major = amount / (1.0 + small);
        let product = major * small;
        let minor = if product > 0.0 {
            product
        } else {
            // The fraction itself may underflow while amount*fraction is
            // representable. Keep that tail in logarithmic coordinates.
            exp_positive(
                sum([det::ln(amount), -log_ratio.abs(), -det::ln(1.0 + small)])?,
                "positive phase amount loses range",
            )?
        };
        if !major.is_finite() || major <= 0.0 {
            return Err(GasLiquidError::Arithmetic(
                "dominant phase amount loses range",
            ));
        }
        if log_ratio >= 0.0 {
            (minor, major)
        } else {
            (major, minor)
        }
    };
    let pressure = ideal_partial_pressure_at(temperature, Amount::new(gas), gas_volume)?;
    let balance = sum([gas, aqueous, -amount])?;
    let log_residual = if amount == 0.0 {
        None
    } else {
        Some(Dimensionless::new(sum([
            det::ln(aqueous),
            -det::ln(basis),
            -det::ln(pressure.value()),
            det::ln(p_ref),
            -log_k,
        ])?))
    };
    Ok(FinitePartitionSolution {
        gas_amount: Amount::new(gas),
        aqueous_amount: Amount::new(aqueous),
        partial_pressure: pressure,
        component_balance_residual: Amount::new(balance),
        log_equilibrium_residual: log_residual,
    })
}

fn require_phase(
    source: &FormationGibbsSource<'_>,
    standard: &StandardReactionGibbs,
    gas: bool,
) -> Result<()> {
    let selected = standard
        .terms()
        .iter()
        .find(|t| t.term.species == *source.species)
        .ok_or(GasLiquidError::Invalid(
            "missing selected phase participant",
        ))?;
    let claim = source
        .pack
        .claims()
        .claim(selected.answer.receipt.selected)
        .ok_or(GasLiquidError::Invalid("missing selected phase source"))?;
    let owns = |axis: &str| {
        claim.validity.bound(axis) == Some((1.0, 1.0))
            && claim.validity.axis_quantities().get(axis)
                == Some(&QuantitySpec::dimensional(Dims::NONE))
            && source.at.axes().get(axis) == Some(&1.0)
            && source.at.axis_quantities().get(axis) == Some(&QuantitySpec::dimensional(Dims::NONE))
    };
    let required = if gas {
        "source-phase-gas"
    } else {
        "source-phase-aqueous"
    };
    let convention = if gas {
        "source-pure-species"
    } else {
        "source-aqueous-unit-activity-infinite-dilution"
    };
    if !owns(required)
        || !owns(convention)
        || [
            "source-phase-solid",
            "source-phase-liquid",
            "source-phase-gas",
            "source-phase-aqueous",
        ]
        .iter()
        .any(|phase| *phase != required && owns(phase))
    {
        return Err(GasLiquidError::Invalid(
            "selected source must own its declared gas or aqueous phase",
        ));
    }
    Ok(())
}
fn nonnegative(value: f64, reason: &'static str) -> Result<f64> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(GasLiquidError::Invalid(reason))
    }
}
fn positive(value: f64, reason: &'static str) -> Result<f64> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(GasLiquidError::Invalid(reason))
    }
}
fn unit_interval(value: f64, reason: &'static str) -> Result<f64> {
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(value)
    } else {
        Err(GasLiquidError::Invalid(reason))
    }
}
fn exp_positive(value: f64, reason: &'static str) -> Result<f64> {
    let result = det::exp(value);
    if result.is_finite() && result > 0.0 {
        Ok(result)
    } else {
        Err(GasLiquidError::Arithmetic(reason))
    }
}
fn sum<const N: usize>(values: [f64; N]) -> Result<f64> {
    let mut sum = Sum::default();
    for value in values {
        sum.add(value)?;
    }
    Ok(sum.finish()?)
}
fn sum_slice(values: &[f64]) -> Result<f64> {
    let mut sum = Sum::default();
    for &value in values {
        sum.add(value)?;
    }
    Ok(sum.finish()?)
}

#[cfg(test)]
#[path = "gas_liquid/tests.rs"]
mod tests;
