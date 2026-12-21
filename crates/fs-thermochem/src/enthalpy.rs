//! Reference-invariant sensible energy changes of the retained NASA-9 laws.
//!
//! Cancel formation references before evaluation. Internal-energy changes
//! integrate the same polynomial with cp/R replaced by cv/R = cp/R - 1,
//! rather than subtracting two nearly equal enthalpy and pressure-work terms.
//! This does not remove chemical energy when composition or sources change.

use crate::entropy::{accumulate, log_ratio};
use crate::mixture::{
    FrozenIdealGasMixtureErrorV1, FrozenIdealGasMixtureHeatCapacitiesV1,
    FrozenIdealGasMixtureModelV1, FrozenMixturePropertyV1,
};
use crate::{
    MassSpecificEnergyQuantityV1, MolarEnthalpyV1, MolarInternalEnergyV1, Nasa9PropertyV1,
    Nasa9StandardStateModelV1, SpeciesId, ThermochemErrorV1, UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K,
    source_heat_capacity_coeffs,
};
use fs_qty::Temperature;

impl Nasa9StandardStateModelV1 {
    /// Molar enthalpy change between two source-supported temperatures, J/mol.
    ///
    /// Raw models retain distinct coefficients and reference jumps. Explicitly
    /// reconciled models integrate the retained Cp chart over each crossed
    /// region, preserving small sensible changes through the continuous seam.
    /// A common formation offset cancels before rounding in either mode.
    ///
    /// Raw endpoint support does not prove support of the intervening path.
    /// Fixed operation order, exact reversal, no allocation on success.
    pub fn molar_enthalpy_change(
        &self,
        initial: Temperature,
        final_temperature: Temperature,
    ) -> Result<MolarEnthalpyV1, ThermochemErrorV1> {
        self.caloric_change(initial, final_temperature, false)
            .map(MolarEnthalpyV1::new)
    }

    /// Molar internal-energy change under the retained ideal-gas EOS, J/mol.
    ///
    /// Integrates Cv = Cp - R using the original NASA-9 coefficients, canceling
    /// the formation reference before rounding. The constant Cp/R coefficient
    /// is reduced by one before integration, so small positive Cv is not lost
    /// by subtracting separately rounded Delta h and R Delta T. Raw reference
    /// jumps and explicit caloric reconciliation have the same semantics as
    /// `molar_enthalpy_change`. Composition and source conventions stay fixed.
    pub fn molar_internal_energy_change(
        &self,
        initial: Temperature,
        final_temperature: Temperature,
    ) -> Result<MolarInternalEnergyV1, ThermochemErrorV1> {
        self.caloric_change(initial, final_temperature, true)
            .map(MolarInternalEnergyV1::new)
    }

    fn caloric_change(
        &self,
        initial: Temperature,
        final_temperature: Temperature,
        internal: bool,
    ) -> Result<f64, ThermochemErrorV1> {
        self.caloric_change_with_shared(initial, final_temperature, internal, None)
    }

    fn caloric_change_with_shared(
        &self,
        initial: Temperature,
        final_temperature: Temperature,
        internal: bool,
        shared: Option<&mut SharedDiffBasis>,
    ) -> Result<f64, ThermochemErrorV1> {
        let t0 = initial.value();
        let t1 = final_temperature.value();
        if !t0.is_finite() || t0 <= 0.0 {
            return Err(ThermochemErrorV1::InvalidEvaluationTemperature { bits: t0.to_bits() });
        }
        let r0 = self
            .region_for_temperature(t0)
            .ok_or(ThermochemErrorV1::TemperatureOutOfRange { bits: t0.to_bits() })?;
        if !t1.is_finite() || t1 <= 0.0 {
            return Err(ThermochemErrorV1::InvalidEvaluationTemperature { bits: t1.to_bits() });
        }
        let r1 = if t0 == t1 {
            r0
        } else {
            self.region_for_temperature(t1)
                .ok_or(ThermochemErrorV1::TemperatureOutOfRange { bits: t1.to_bits() })?
        };
        if t0 == t1 {
            return Ok(0.0);
        }
        let ((first, lower), (last, upper), lo, hi, sign) = if t1 > t0 {
            (r0, r1, t0, t1, 1.0)
        } else {
            (r1, r0, t1, t0, -1.0)
        };
        let value = sign
            * if self.caloric_reference().is_some() && first != last {
                self.integrate_caloric_regions(first, last, lo, hi, |mut coefficients, start, end| {
                    if internal {
                        coefficients[2] -= 1.0;
                    }
                    let mut local = SharedDiffBasis::new(start, end);
                    enthalpy_difference_with_basis(coefficients, coefficients, &mut local)
                })
            } else {
                let mut lower_c = lower.coefficients;
                let mut upper_c = upper.coefficients;
                if internal {
                    lower_c[2] -= 1.0;
                    upper_c[2] -= 1.0;
                }
                if let Some(basis) = shared {
                    enthalpy_difference_with_basis(lower_c, upper_c, basis)
                } else {
                    let mut local = SharedDiffBasis::new(lo, hi);
                    enthalpy_difference_with_basis(lower_c, upper_c, &mut local)
                }
            };
        if !value.is_finite() {
            return Err(ThermochemErrorV1::NonFiniteEvaluation {
                property: if internal {
                    Nasa9PropertyV1::InternalEnergy
                } else {
                    Nasa9PropertyV1::Enthalpy
                },
                bits: value.to_bits(),
            });
        }
        Ok(value)
    }
}

/// Endpoint power/difference basis shared across all species in a mixture
/// caloric-difference evaluation for the same `(lo, hi)` pair. Every IEEE-754
/// intermediate matches the single-species formula bit-for-bit.
struct SharedDiffBasis {
    lo: f64,
    hi: f64,
    lo2: f64,
    lo3: f64,
    lo4: f64,
    d0: f64,
    d2: f64,
    d3: f64,
    d4: f64,
    d5: f64,
    d6: f64,
    log_ratio_hi_lo: Option<f64>,
    ln_lo: Option<f64>,
    inv_lo: Option<f64>,
}

impl SharedDiffBasis {
    #[inline]
    fn new(lo: f64, hi: f64) -> Self {
        let delta = hi - lo;
        let lo2 = lo * lo;
        let hi2 = hi * hi;
        let lo3 = lo2 * lo;
        let hi3 = hi2 * hi;
        let lo4 = lo2 * lo2;
        let hi4 = hi2 * hi2;
        Self {
            lo,
            hi,
            lo2,
            lo3,
            lo4,
            d0: -(delta / hi) / lo,
            d2: delta,
            d3: delta * (lo + hi),
            d4: delta * (lo2 + lo * hi + hi2),
            d5: (delta * (lo + hi)) * (lo2 + hi2),
            d6: delta * (lo4 + lo3 * hi + lo2 * hi2 + lo * hi3 + hi4),
            log_ratio_hi_lo: None,
            ln_lo: None,
            inv_lo: None,
        }
    }

    #[inline]
    fn log_ratio(&mut self) -> f64 {
        *self
            .log_ratio_hi_lo
            .get_or_insert_with(|| log_ratio(self.hi, self.lo))
    }

    #[inline]
    fn ln_lo(&mut self) -> f64 {
        *self.ln_lo.get_or_insert_with(|| fs_math::det::ln(self.lo))
    }

    #[inline]
    fn inv_lo(&mut self) -> f64 {
        *self.inv_lo.get_or_insert_with(|| 1.0 / self.lo)
    }
}

// Shared original polynomial-difference arithmetic. Equal coefficient arrays
// integrate Cp on one chart; distinct arrays retain raw source-reference jumps.
fn enthalpy_difference_with_basis(
    lower: [f64; 9],
    upper: [f64; 9],
    shared: &mut SharedDiffBasis,
) -> f64 {
    let weights = |a: [f64; 9]| {
        [
            -a[0],
            a[1],
            a[2],
            a[3] / 2.0,
            a[4] / 3.0,
            a[5] / 4.0,
            a[6] / 5.0,
            a[7],
        ]
    };
    let lower = weights(lower);
    let upper = weights(upper);
    let d1 = if upper[1] != 0.0 {
        shared.log_ratio()
    } else {
        0.0
    };
    let differences = [
        shared.d0, d1, shared.d2, shared.d3, shared.d4, shared.d5, shared.d6, 0.0,
    ];
    let mut sum = 0.0;
    let mut correction = 0.0;
    if upper == lower {
        for i in 0..7 {
            if upper[i] != 0.0 && differences[i] != 0.0 {
                accumulate(&mut sum, &mut correction, upper[i] * differences[i]);
            }
        }
    } else {
        let inv_lo = if upper[0] != lower[0] {
            shared.inv_lo()
        } else {
            0.0
        };
        let ln_lo = if upper[1] != lower[1] {
            shared.ln_lo()
        } else {
            0.0
        };
        let basis = [
            inv_lo,
            ln_lo,
            shared.lo,
            shared.lo2,
            shared.lo3,
            shared.lo4,
            shared.lo4 * shared.lo,
            1.0,
        ];
        for i in 0..8 {
            // Skip inactive powers before multiplication, avoiding 0*infinity.
            if upper[i] != lower[i] {
                accumulate(&mut sum, &mut correction, (upper[i] - lower[i]) * basis[i]);
            }
            if upper[i] != 0.0 && differences[i] != 0.0 {
                accumulate(&mut sum, &mut correction, upper[i] * differences[i]);
            }
        }
    }
    UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K * sum
}

#[derive(Clone, Debug, PartialEq)]
struct CompiledSingleRegionSpecies {
    species: SpeciesId,
    fraction: f64,
    cp_coeffs: [f64; 9],
    cv_weights: [f64; 7],
}

/// Compiled single-region NASA-9 caloric evaluator for a frozen ideal-gas mixture.
///
/// Built only when every component's declared `[t_min, t_max]` interval lies
/// inside one NASA-9 chart region. Eliminates per-call region lookups,
/// redundant `t_min` power ladders, duplicate mixture molar-mass sums, and
/// repeated `log_ratio` calls across species while preserving bit-identical
/// IEEE-754 results to [`FrozenIdealGasMixtureModelV1::specific_internal_energy_change`]
/// and [`FrozenIdealGasMixtureModelV1::evaluate_heat_capacities`].
#[derive(Clone, Debug, PartialEq)]
pub struct SingleRegionMixtureCaloric {
    t_min: f64,
    t_max: f64,
    lo2: f64,
    lo3: f64,
    lo4: f64,
    molar_mass: f64,
    any_a1_nonzero: bool,
    species: Vec<CompiledSingleRegionSpecies>,
}

impl SingleRegionMixtureCaloric {
    /// Mass-specific sensible internal-energy change from `t_min` to `t` [J/kg],
    /// bit-identical to `model.specific_internal_energy_change(t_min, t)`.
    ///
    /// # Errors
    /// Refuses invalid/out-of-domain temperatures or non-finite reductions.
    pub fn specific_internal_energy_from_min(
        &self,
        t: f64,
    ) -> Result<f64, FrozenIdealGasMixtureErrorV1> {
        self.validate_temperature(t)?;
        if t == self.t_min {
            return Ok(0.0);
        }
        let t2 = t * t;
        let t3 = t2 * t;
        let t4 = t2 * t2;
        self.internal_energy_with_powers(t, t2, t3, t4)
    }

    /// Frozen-composition heat capacities at `t`, bit-identical to
    /// `model.evaluate_heat_capacities(t)`.
    ///
    /// # Errors
    /// Refuses invalid/out-of-domain temperatures or non-finite capacities.
    pub fn heat_capacities(
        &self,
        t: f64,
    ) -> Result<FrozenIdealGasMixtureHeatCapacitiesV1, FrozenIdealGasMixtureErrorV1> {
        self.validate_temperature(t)?;
        let inverse_t = 1.0 / t;
        let inverse_t2 = inverse_t * inverse_t;
        let t2 = t * t;
        let t3 = t2 * t;
        let t4 = t2 * t2;
        self.heat_capacities_with_powers(t, inverse_t, inverse_t2, t2, t3, t4)
    }

    /// Fused evaluation of sensible internal-energy change from `t_min` and
    /// frozen-composition heat capacities at `t`, sharing one temperature power
    /// ladder and matching the separate calls bit-for-bit.
    ///
    /// # Errors
    /// Refuses invalid/out-of-domain temperatures or non-finite reductions.
    pub fn internal_energy_and_heat_capacities_from_min(
        &self,
        t: f64,
    ) -> Result<(f64, FrozenIdealGasMixtureHeatCapacitiesV1), FrozenIdealGasMixtureErrorV1> {
        self.validate_temperature(t)?;
        let inverse_t = 1.0 / t;
        let inverse_t2 = inverse_t * inverse_t;
        let t2 = t * t;
        let t3 = t2 * t;
        let t4 = t2 * t2;
        if t == self.t_min {
            let hc = self.heat_capacities_with_powers(t, inverse_t, inverse_t2, t2, t3, t4)?;
            return Ok((0.0, hc));
        }
        let lo = self.t_min;
        let delta = t - lo;
        let d0 = -(delta / t) / lo;
        let d1 = if self.any_a1_nonzero {
            log_ratio(t, lo)
        } else {
            0.0
        };
        let d2 = delta;
        let d3 = delta * (lo + t);
        let d4 = delta * (self.lo2 + lo * t + t2);
        let d5 = (delta * (lo + t)) * (self.lo2 + t2);
        let d6 = delta * (self.lo4 + self.lo3 * t + self.lo2 * t2 + lo * t3 + t4);
        let diffs = [d0, d1, d2, d3, d4, d5, d6];

        let mut energy = 0.0;
        let mut energy_corr = 0.0;
        let mut cp = 0.0;
        for (component, sp) in self.species.iter().enumerate() {
            let mut sum = 0.0;
            let mut corr = 0.0;
            for i in 0..7 {
                let w = sp.cv_weights[i];
                let d = diffs[i];
                if w != 0.0 && d != 0.0 {
                    accumulate(&mut sum, &mut corr, w * d);
                }
            }
            let change = UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K * sum;
            if !change.is_finite() {
                return Err(FrozenIdealGasMixtureErrorV1::ComponentEvaluation {
                    component,
                    species: sp.species.clone(),
                    source: Box::new(ThermochemErrorV1::NonFiniteEvaluation {
                        property: Nasa9PropertyV1::InternalEnergy,
                        bits: change.to_bits(),
                    }),
                });
            }
            accumulate(&mut energy, &mut energy_corr, sp.fraction * change);

            let sp_cp = source_heat_capacity_coeffs(
                &sp.cp_coeffs,
                t,
                inverse_t,
                inverse_t2,
                t2,
                t3,
                t4,
            );
            if !sp_cp.is_finite() {
                return Err(FrozenIdealGasMixtureErrorV1::ComponentEvaluation {
                    component,
                    species: sp.species.clone(),
                    source: Box::new(ThermochemErrorV1::NonFiniteEvaluation {
                        property: Nasa9PropertyV1::HeatCapacity,
                        bits: sp_cp.to_bits(),
                    }),
                });
            }
            cp += sp.fraction * sp_cp;
        }
        if !energy.is_finite() {
            return Err(FrozenIdealGasMixtureErrorV1::NonFiniteEvaluation {
                property: FrozenMixturePropertyV1::MolarInternalEnergy,
                bits: energy.to_bits(),
            });
        }
        let specific_energy = energy / self.molar_mass;
        if !specific_energy.is_finite() {
            return Err(FrozenIdealGasMixtureErrorV1::NonFiniteEvaluation {
                property: FrozenMixturePropertyV1::MolarInternalEnergy,
                bits: specific_energy.to_bits(),
            });
        }
        let hc = FrozenIdealGasMixtureHeatCapacitiesV1::from_molar_cp(cp, self.molar_mass)?;
        Ok((specific_energy, hc))
    }

    #[inline]
    fn validate_temperature(&self, t: f64) -> Result<(), FrozenIdealGasMixtureErrorV1> {
        if !t.is_finite() || t <= 0.0 {
            return Err(FrozenIdealGasMixtureErrorV1::ComponentEvaluation {
                component: 0,
                species: self.species[0].species.clone(),
                source: Box::new(ThermochemErrorV1::InvalidEvaluationTemperature {
                    bits: t.to_bits(),
                }),
            });
        }
        if t < self.t_min || t > self.t_max {
            return Err(FrozenIdealGasMixtureErrorV1::ComponentEvaluation {
                component: 0,
                species: self.species[0].species.clone(),
                source: Box::new(ThermochemErrorV1::TemperatureOutOfRange { bits: t.to_bits() }),
            });
        }
        Ok(())
    }

    #[inline]
    fn internal_energy_with_powers(
        &self,
        t: f64,
        t2: f64,
        t3: f64,
        t4: f64,
    ) -> Result<f64, FrozenIdealGasMixtureErrorV1> {
        let lo = self.t_min;
        let delta = t - lo;
        let d0 = -(delta / t) / lo;
        let d1 = if self.any_a1_nonzero {
            log_ratio(t, lo)
        } else {
            0.0
        };
        let d2 = delta;
        let d3 = delta * (lo + t);
        let d4 = delta * (self.lo2 + lo * t + t2);
        let d5 = (delta * (lo + t)) * (self.lo2 + t2);
        let d6 = delta * (self.lo4 + self.lo3 * t + self.lo2 * t2 + lo * t3 + t4);
        let diffs = [d0, d1, d2, d3, d4, d5, d6];

        let mut energy = 0.0;
        let mut energy_corr = 0.0;
        for (component, sp) in self.species.iter().enumerate() {
            let mut sum = 0.0;
            let mut corr = 0.0;
            for i in 0..7 {
                let w = sp.cv_weights[i];
                let d = diffs[i];
                if w != 0.0 && d != 0.0 {
                    accumulate(&mut sum, &mut corr, w * d);
                }
            }
            let change = UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K * sum;
            if !change.is_finite() {
                return Err(FrozenIdealGasMixtureErrorV1::ComponentEvaluation {
                    component,
                    species: sp.species.clone(),
                    source: Box::new(ThermochemErrorV1::NonFiniteEvaluation {
                        property: Nasa9PropertyV1::InternalEnergy,
                        bits: change.to_bits(),
                    }),
                });
            }
            accumulate(&mut energy, &mut energy_corr, sp.fraction * change);
        }
        if !energy.is_finite() {
            return Err(FrozenIdealGasMixtureErrorV1::NonFiniteEvaluation {
                property: FrozenMixturePropertyV1::MolarInternalEnergy,
                bits: energy.to_bits(),
            });
        }
        let value = energy / self.molar_mass;
        if !value.is_finite() {
            return Err(FrozenIdealGasMixtureErrorV1::NonFiniteEvaluation {
                property: FrozenMixturePropertyV1::MolarInternalEnergy,
                bits: value.to_bits(),
            });
        }
        Ok(value)
    }

    #[inline]
    fn heat_capacities_with_powers(
        &self,
        t: f64,
        inverse_t: f64,
        inverse_t2: f64,
        t2: f64,
        t3: f64,
        t4: f64,
    ) -> Result<FrozenIdealGasMixtureHeatCapacitiesV1, FrozenIdealGasMixtureErrorV1> {
        let mut cp = 0.0;
        for (component, sp) in self.species.iter().enumerate() {
            let sp_cp = source_heat_capacity_coeffs(
                &sp.cp_coeffs,
                t,
                inverse_t,
                inverse_t2,
                t2,
                t3,
                t4,
            );
            if !sp_cp.is_finite() {
                return Err(FrozenIdealGasMixtureErrorV1::ComponentEvaluation {
                    component,
                    species: sp.species.clone(),
                    source: Box::new(ThermochemErrorV1::NonFiniteEvaluation {
                        property: Nasa9PropertyV1::HeatCapacity,
                        bits: sp_cp.to_bits(),
                    }),
                });
            }
            cp += sp.fraction * sp_cp;
        }
        FrozenIdealGasMixtureHeatCapacitiesV1::from_molar_cp(cp, self.molar_mass)
    }
}

impl FrozenIdealGasMixtureModelV1 {
    /// Compile a single-region bit-exact fast caloric evaluator for `[minimum, maximum]`
    /// if every active species stays within a single NASA-9 chart region on that interval.
    #[must_use]
    pub fn compile_single_region(
        &self,
        minimum: Temperature,
        maximum: Temperature,
    ) -> Option<SingleRegionMixtureCaloric> {
        let t_min = minimum.value();
        let t_max = maximum.value();
        if !t_min.is_finite() || !t_max.is_finite() || t_min <= 0.0 || t_min > t_max {
            return None;
        }
        if self.components().is_empty() {
            return None;
        }
        let mut species = Vec::with_capacity(self.components().len());
        let mut molar_mass = 0.0;
        let mut any_a1_nonzero = false;
        for (model, &fraction) in self
            .components()
            .iter()
            .zip(self.mole_composition().fractions())
        {
            let a = model.single_region_coefficients(t_min, t_max)?;
            let cv_weights = [
                -a[0],
                a[1],
                a[2] - 1.0,
                a[3] / 2.0,
                a[4] / 3.0,
                a[5] / 4.0,
                a[6] / 5.0,
            ];
            if a[1] != 0.0 {
                any_a1_nonzero = true;
            }
            molar_mass += fraction * model.molar_mass().value();
            species.push(CompiledSingleRegionSpecies {
                species: model.species().clone(),
                fraction,
                cp_coeffs: a,
                cv_weights,
            });
        }
        if !molar_mass.is_finite() || molar_mass <= 0.0 {
            return None;
        }
        let lo2 = t_min * t_min;
        let lo3 = lo2 * t_min;
        let lo4 = lo2 * lo2;
        Some(SingleRegionMixtureCaloric {
            t_min,
            t_max,
            lo2,
            lo3,
            lo4,
            molar_mass,
            any_a1_nonzero,
            species,
        })
    }

    /// Frozen-composition molar enthalpy change, J/mol.
    ///
    /// The ideal-gas enthalpy depends only on temperature. Each common species
    /// formation reference cancels before the canonical compensated mixture
    /// reduction. This is not the chemical energy of reaction or mixing.
    pub fn molar_enthalpy_change(
        &self,
        initial: Temperature,
        final_temperature: Temperature,
    ) -> Result<MolarEnthalpyV1, FrozenIdealGasMixtureErrorV1> {
        self.caloric_difference(initial, final_temperature, false)
            .map(|(enthalpy, _)| MolarEnthalpyV1::new(enthalpy))
    }

    /// Same frozen-mixture enthalpy change in J/kg, using its own molar mass.
    pub fn specific_enthalpy_change(
        &self,
        initial: Temperature,
        final_temperature: Temperature,
    ) -> Result<MassSpecificEnergyQuantityV1, FrozenIdealGasMixtureErrorV1> {
        self.specific_caloric_change(initial, final_temperature, false)
    }

    /// Frozen-composition molar internal-energy change, J/mol.
    /// Each species integrates its own Cv before the compensated reduction.
    pub fn molar_internal_energy_change(
        &self,
        initial: Temperature,
        final_temperature: Temperature,
    ) -> Result<MolarInternalEnergyV1, FrozenIdealGasMixtureErrorV1> {
        self.caloric_difference(initial, final_temperature, true)
            .map(|(energy, _)| MolarInternalEnergyV1::new(energy))
    }

    /// Same frozen-mixture internal-energy change in J/kg.
    /// No absolute formation energies or mixture pressure-work subtraction enter
    /// the reduction. This API does not account for changing species amounts.
    pub fn specific_internal_energy_change(
        &self,
        initial: Temperature,
        final_temperature: Temperature,
    ) -> Result<MassSpecificEnergyQuantityV1, FrozenIdealGasMixtureErrorV1> {
        self.specific_caloric_change(initial, final_temperature, true)
    }

    fn specific_caloric_change(
        &self,
        initial: Temperature,
        final_temperature: Temperature,
        internal: bool,
    ) -> Result<MassSpecificEnergyQuantityV1, FrozenIdealGasMixtureErrorV1> {
        let (energy, molar_mass) = self.caloric_difference(initial, final_temperature, internal)?;
        let value = energy / molar_mass;
        if !value.is_finite() {
            return Err(FrozenIdealGasMixtureErrorV1::NonFiniteEvaluation {
                property: caloric_property(internal),
                bits: value.to_bits(),
            });
        }
        Ok(MassSpecificEnergyQuantityV1::new(value))
    }

    fn caloric_difference(
        &self,
        initial: Temperature,
        final_temperature: Temperature,
        internal: bool,
    ) -> Result<(f64, f64), FrozenIdealGasMixtureErrorV1> {
        let t0 = initial.value();
        let t1 = final_temperature.value();
        let mut shared = if t0.is_finite() && t1.is_finite() && t0 > 0.0 && t1 > 0.0 && t0 != t1 {
            let (lo, hi) = if t1 > t0 { (t0, t1) } else { (t1, t0) };
            Some(SharedDiffBasis::new(lo, hi))
        } else {
            None
        };
        let mut energy = 0.0;
        let mut correction = 0.0;
        let mut molar_mass = 0.0;
        for (component, (model, &fraction)) in self
            .components()
            .iter()
            .zip(self.mole_composition().fractions())
            .enumerate()
        {
            let change = model
                .caloric_change_with_shared(initial, final_temperature, internal, shared.as_mut())
                .map_err(|source| FrozenIdealGasMixtureErrorV1::ComponentEvaluation {
                    component,
                    species: model.species().clone(),
                    source: Box::new(source),
                })?;
            accumulate(&mut energy, &mut correction, fraction * change);
            molar_mass += fraction * model.molar_mass().value();
        }
        if !energy.is_finite() {
            return Err(FrozenIdealGasMixtureErrorV1::NonFiniteEvaluation {
                property: caloric_property(internal),
                bits: energy.to_bits(),
            });
        }
        if !molar_mass.is_finite() || molar_mass <= 0.0 {
            return Err(FrozenIdealGasMixtureErrorV1::InvalidMixtureMolarMass {
                bits: molar_mass.to_bits(),
            });
        }
        Ok((energy, molar_mass))
    }
}

fn caloric_property(internal: bool) -> FrozenMixturePropertyV1 {
    if internal { FrozenMixturePropertyV1::MolarInternalEnergy } else { FrozenMixturePropertyV1::MolarEnthalpy }
}
