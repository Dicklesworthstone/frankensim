//! Canonical psychrometric adapter for the shared conservative wet-coil law.
//!
//! The law in fs-thermal resolves local dry/wet surfaces and counterflow liquid
//! warming. This module supplies the one fs-thermochem gas/condensate reference;
//! it contains no saturation fit, latent-heat constant, or prescribed SHR.
//! Conductances and coolant Cp are explicit operating-point declarations.
//!
//! The supported model is steady counterflow, single-phase constant-Cp coolant
//! above freezing, immediate condensate drainage, and unity Lewis number.
//! Frost, entrained fog, cycling, pan storage and re-evaporation are separate
//! physical models. They are not silently approximated by this evaluation.

use fs_thermal::wet_coil::{self as law, GasCaloric, MoistAirProperties, SaturatedGas};
pub use fs_thermal::wet_coil::{
    CoilError, CoilParameters, CoilRegime, CoilResult, CoilSolverOptions, DryAirMassFlow,
    InvalidDryAirMassFlow, LiquidBoundary,
};
use fs_thermochem::psychrometrics::{self, Mode, MoistAirState, PsyError, Spec};

pub type WetCoilError = CoilError<PsyError>;

/// A declared local constant-Cp coolant model. Callers may evaluate Cp from a
/// resolved material model at the operating point; this type does not assert a
/// particular water or glycol property source.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiquidInlet {
    pub temperature_k: f64,
    pub specific_heat_capacity_j_per_kg_k: f64,
}

/// Steady coil with caller-declared operating conductances and solver controls.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WetCoil {
    pub parameters: CoilParameters,
    pub solver: CoilSolverOptions,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WetCoilOutput {
    pub air_outlet: MoistAirState,
    /// Loads, coolant outlet, condensate, surface temperatures and solved regime.
    pub transfer: CoilResult,
}

struct CanonicalAir {
    mode: Mode,
    pressure_pa: f64,
}
impl MoistAirProperties for CanonicalAir {
    type Error = PsyError;
    fn gas_caloric(&self, t: f64, w: f64) -> Result<GasCaloric, PsyError> {
        let gas = psychrometrics::gas_caloric_properties(self.mode, t, w)?;
        Ok(GasCaloric {
            enthalpy_j_per_kg_dry_air: gas.enthalpy_j_per_kg_dry_air,
            heat_capacity_j_per_kg_dry_air_k: gas.heat_capacity_j_per_kg_dry_air_k,
        })
    }
    fn gas_temperature(&self, h: f64, w: f64) -> Result<f64, PsyError> {
        psychrometrics::gas_caloric_temperature(self.mode, h, w)
    }
    fn saturated_gas(&self, t: f64) -> Result<Option<SaturatedGas>, PsyError> {
        if psychrometrics::saturation_pressure(t)? >= self.pressure_pa {
            return Ok(None);
        }
        let s = psychrometrics::state(self.mode, self.pressure_pa, t, 1.0, Spec::TPhi)?;
        Ok(Some(SaturatedGas {
            humidity_ratio: s.humidity_ratio,
            enthalpy_j_per_kg_dry_air: s.enthalpy_j_per_kg_dry_air,
        }))
    }
    fn condensate_enthalpy(&self, t: f64) -> Result<f64, PsyError> {
        psychrometrics::condensate_enthalpy(self.mode, t)
    }
    fn minimum_liquid_temperature_k(&self) -> f64 {
        psychrometrics::FREEZING_K
    }
}
impl WetCoil {
    #[must_use]
    pub fn new(parameters: CoilParameters) -> Self {
        Self {
            parameters,
            solver: CoilSolverOptions::default(),
        }
    }

    /// Evaluate finite coolant flow. m_da is dry-air mass flow; m_liquid is
    /// total liquid flow in kg/s. Heat capacity is m_liquid Cp_liquid.
    pub fn step(
        &self,
        air: &MoistAirState,
        m_da: DryAirMassFlow,
        liquid_in: LiquidInlet,
        m_liquid_kg_per_s: f64,
    ) -> Result<WetCoilOutput, WetCoilError> {
        if !m_liquid_kg_per_s.is_finite()
            || m_liquid_kg_per_s < 0.0
            || !liquid_in.specific_heat_capacity_j_per_kg_k.is_finite()
            || liquid_in.specific_heat_capacity_j_per_kg_k <= 0.0
        {
            return Err(CoilError::InvalidInput("liquid mass flow or heat capacity"));
        }
        let capacity = m_liquid_kg_per_s * liquid_in.specific_heat_capacity_j_per_kg_k;
        if !capacity.is_finite() {
            return Err(CoilError::InvalidInput(
                "overflowing liquid heat-capacity rate",
            ));
        }
        self.evaluate(
            air,
            m_da,
            LiquidBoundary {
                inlet_temperature_k: liquid_in.temperature_k,
                heat_capacity_rate_w_per_k: capacity,
            },
        )
    }

    /// General coolant boundary, including the explicit isothermal-reservoir
    /// limit. Infinite liquid-side conductance prescribes the surface directly.
    pub fn evaluate(
        &self,
        air: &MoistAirState,
        m_da: DryAirMassFlow,
        liquid: LiquidBoundary,
    ) -> Result<WetCoilOutput, WetCoilError> {
        self.evaluate_cancellable(air, m_da, liquid, &mut || false)
    }

    pub fn evaluate_cancellable(
        &self,
        air: &MoistAirState,
        m_da: DryAirMassFlow,
        liquid: LiquidBoundary,
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<WetCoilOutput, WetCoilError> {
        // Public derived fields are never trusted as conservation inputs.
        let admitted = psychrometrics::state(
            air.mode,
            air.pressure_pa,
            air.temperature_k,
            air.humidity_ratio,
            Spec::TW,
        )
        .map_err(CoilError::Properties)?;
        let properties = CanonicalAir {
            mode: admitted.mode,
            pressure_pa: admitted.pressure_pa,
        };
        let transfer = law::evaluate_cancellable(
            &properties,
            admitted.temperature_k,
            admitted.humidity_ratio,
            m_da,
            liquid,
            self.parameters,
            self.solver,
            cancel,
        )?;
        let air_outlet = psychrometrics::state(
            admitted.mode,
            admitted.pressure_pa,
            transfer.outlet_enthalpy_j_per_kg_dry_air,
            transfer.outlet_humidity_ratio,
            Spec::HW,
        )
        .map_err(CoilError::Properties)?;
        Ok(WetCoilOutput {
            air_outlet,
            transfer,
        })
    }
}
