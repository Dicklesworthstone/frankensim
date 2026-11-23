//! Reciprocal convection between a finite material body and the actual gas cavity.
//!
//! The existing correlation owner supplies Nu and h from the CURRENT bulk gas
//! state supplied by the coupling owner: an energy midpoint for the piston or
//! an endpoint for the isochoric body. That owner solves one signed heat
//! transfer, body enthalpy (including latent heat), gas energy and any wall momentum.
//! No fixed-temperature reservoir, second gas law, or convection integrator.

/// Source-pinned film properties on the same finite gas/body heat residual.
pub mod film;

/// Source-integrated conducting surfaces on the same finite heat owners.
pub mod conjugate;

/// Source-qualified quasi-steady fins on the original finite gas/body heat owner.
pub mod fin;

mod mass_flow;
pub use mass_flow::GasMassFlowState;

/// Forced spheres using bulk transport and source-pinned surface viscosity.
pub mod sphere;
pub mod tube;

/// Buoyancy-driven vertical-plate heat exchange at actual gas/body states.
pub mod natural;
/// Multiple finite gases and convective patches on the existing circuit/thermal assembly.
pub mod network;
pub use natural::NaturalGasSurface;

use super::{ForcedConvectionSettings, MaterialConvectionError, evaluate_forced_from_material};
use fs_convection::{CorrelationId, HeatTransferCoefficient, NusseltEvaluation, ThermalDirection};
use fs_couple::cavity_phs::piston::thermal::{
    ConductanceSample, HeatExchangeSolve, ThermalPistonCandidate, ThermalPistonError,
};
use fs_couple::cavity_phs::piston::{
    GasPiston, PistonGas, PistonGasState, PistonInput, PistonSolve,
};
use fs_couple::finite_gas_thermal::{
    ConvectionCoefficient, ConvectionError, FiniteGasThermalEnvironment, FiniteGasThermalReport,
    WallConvectionError, WallConvectionSample, WallConvectionSolve,
};
use fs_evidence::Evidence;
use fs_exec::Cx;
use fs_material::MaterialError;
use fs_material::fluid_transport::{FluidTransportState, ThermalFluidTransport};
use fs_material::phase::{EquilibriumPhaseState, UniformEnthalpyStep, UniformEnthalpyStepInput};
use fs_material::thermochemical_gas::ResolvedThermochemicalGasState;
use fs_material::thermochemical_gas::energy::storage::IsochoricGasStorage;
use fs_qty::Length;

/// Explicit flow/geometry for a single exposed patch, not a stored coefficient.
/// Properties are evaluated at the gas BULK state supplied by the coupling
/// owner (piston energy midpoint or isochoric endpoint). Select a correlation
/// and temperature-contrast regime admitting that reference; no film-temperature
/// or stagnant-gas model is silently substituted. The prescribed speed is the
/// relative flow magnitude over this interval, not the translating wall velocity.
/// The finite body is spatially isothermal, so active constant-heat-flux duct
/// correlations are incompatible with every resolver using this surface.
#[derive(Clone, Copy, Debug)]
pub struct ForcedGasSurface {
    pub area_m2: f64,
    pub characteristic_length: Length,
    pub speed_m_s: f64,
    pub correlation: CorrelationId,
    /// Direction is replaced by the actual hot/cold ordering when unequal.
    pub settings: ForcedConvectionSettings,
}

/// Original correlation evaluation and the SINGLE transport snapshot it used.
#[derive(Debug)]
pub struct GasConvectionEvaluation {
    pub transport: FluidTransportState,
    /// Original mean evaluation. For a plate or duct section this is the
    /// downstream cumulative mean; use effective_nusselt() for its actual Nu.
    pub nusselt: NusseltEvaluation,
    pub coefficient: Evidence<HeatTransferCoefficient>,
    pub section: Option<super::PlateSectionDetails>,
    /// Physical circular-tube entrance distances and diameter, separate from
    /// the downstream cumulative mean. Present only for a tube-section law.
    pub tube_section: Option<super::TubeSectionDetails>,
    /// Physical four-wall rectangular section and its original upstream mean.
    pub rectangular_section: Option<super::RectangularDuctSectionDetails>,
}

impl GasConvectionEvaluation {
    /// Actual Nu used by the coefficient: inside/hydraulic diameter for ducts,
    /// downstream distance for plate sections, or the original card's length.
    pub fn effective_nusselt(&self) -> f64 {
        if let Some(section) = &self.tube_section {
            section.nusselt
        } else if let Some(section) = &self.rectangular_section {
            section.nusselt
        } else {
            self.section
                .as_ref()
                .map_or(self.nusselt.evidence().value, |section| section.nusselt)
        }
    }

    fn from_material<F: fs_material::fluid_transport::FluidTransport + ?Sized>(
        evaluation: super::MaterialConvection<'_, F>,
    ) -> Self {
        let (transport, nusselt, coefficient) = evaluation.into_parts();
        Self {
            transport,
            nusselt,
            coefficient,
            section: None,
            tube_section: None,
            rectangular_section: None,
        }
    }
}

/// Complete accepted interface sample; gas sources are not reduced to a tuple.
/// Piston callbacks retain the canonical phase state. Isochoric property
/// queries retain a typed wall temperature; their accepted phase state remains
/// with the original uniform-body enthalpy report.
#[derive(Debug)]
pub struct FiniteGasConvectionSample<S = ResolvedThermochemicalGasState, W = EquilibriumPhaseState>
{
    pub gas: S,
    pub body: W,
    pub area_m2: f64,
    /// None for an explicitly isolated zero-area patch or the natural law's
    /// exact thermal equilibrium. Neither case extrapolates a correlation.
    pub evaluation: Option<GasConvectionEvaluation>,
}

fn invalid(message: &str) -> MaterialConvectionError {
    MaterialError::Parameters {
        what: message.into(),
    }
    .into()
}

impl ForcedGasSurface {
    fn validate(self) -> Result<(), MaterialConvectionError> {
        if !self.area_m2.is_finite()
            || self.area_m2 < 0.0
            || !self.characteristic_length.value().is_finite()
            || self.characteristic_length.value() <= 0.0
            || !self.speed_m_s.is_finite()
            || self.speed_m_s < 0.0
            || (self.area_m2 > 0.0 && self.speed_m_s == 0.0)
        {
            return Err(invalid(
                "finite gas forced convection requires nonnegative area, positive speed for active heat transfer and positive length",
            ));
        }
        if self.area_m2 > 0.0
            && matches!(
                self.correlation,
                CorrelationId::CircularDuctLaminarChf | CorrelationId::RectangularDuctLaminarChf
            )
        {
            return Err(invalid(
                "an isothermal finite body cannot impose a constant-heat-flux duct correlation",
            ));
        }
        if self.area_m2 > 0.0
            && self.correlation == CorrelationId::GnielinskiDeveloping
            && self.settings.aspect_ratio.is_some()
        {
            return Err(invalid(
                "developing Gnielinski convection requires a circular inside diameter, not rectangular geometry",
            ));
        }
        Ok(())
    }

    /// Resolve the shared gas midpoint supplied by the ORIGINAL heat/motion
    /// residual. Pressure, composition, Cp, viscosity and conductivity all come
    /// from that same source-bearing state; there is no captured initial gas.
    /// This repeatable function is also usable by existing reactive, powered or
    /// multi-boundary callbacks. Geometry coverage belongs to their owner.
    ///
    /// G=h*A and Q=dt*G*(T_body-T_gas). This returns G and its sources only; the
    /// existing coupled solver owns Q and debits both sides exactly once.
    pub fn resolve<S: PistonGasState + ThermalFluidTransport>(
        self,
        gas: &S,
        body: EquilibriumPhaseState,
    ) -> Result<ConductanceSample<FiniteGasConvectionSample<S>>, MaterialConvectionError> {
        self.validate()?;
        let temperature = body.temperature_k();
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err(invalid(
                "finite gas convection needs a positive body temperature",
            ));
        }
        if self.area_m2 == 0.0 {
            return Ok(ConductanceSample {
                conductance_w_k: 0.0,
                source: FiniteGasConvectionSample {
                    gas: gas.clone(),
                    body,
                    area_m2: 0.0,
                    evaluation: None,
                },
            });
        }
        let mut settings = self.settings;
        if temperature > gas.temperature_k() {
            settings.direction = ThermalDirection::HeatingFluid;
        } else if temperature < gas.temperature_k() {
            settings.direction = ThermalDirection::CoolingFluid;
        }
        let evaluated = evaluate_forced_from_material(
            self.correlation,
            gas,
            self.speed_m_s,
            self.characteristic_length,
            settings,
        )?;
        let (transport, nusselt, coefficient) = evaluated.into_parts();
        let conductance = self.area_m2 * coefficient.value.value();
        if !conductance.is_finite() || conductance <= 0.0 {
            return Err(invalid(
                "finite gas convective conductance overflowed or vanished",
            ));
        }
        Ok(ConductanceSample {
            conductance_w_k: conductance,
            source: FiniteGasConvectionSample {
                gas: gas.clone(),
                body,
                area_m2: self.area_m2,
                evaluation: Some(GasConvectionEvaluation {
                    transport,
                    nusselt,
                    coefficient,
                    section: None,
                    tube_section: None,
                    rectangular_section: None,
                }),
            },
        })
    }

    /// Couple a finite source-backed gas, inertial piston and finite enthalpy body.
    /// Returned endpoints must be published together; neither input is mutated.
    /// The patch must fit the declared body area and must not be counted in a
    /// second boundary law. External heat excludes this internal exchange.
    ///
    /// Uniform gas/body and negligible body pV/deformation work are the original
    /// owners' assumptions. Melting changes thermal state, NOT rigid wall inertia.
    /// Velocity is prescribed flow data: no jet momentum, fan energy, viscous
    /// heating, turbulence field, or boundary-layer resolution is inferred.
    /// Correlation-domain errors and insufficient temporal resolution refuse;
    /// no coefficient is clipped, extrapolated, or replaced with an air preset.
    /// The same path admits ideal and real-gas storage and retains its complete
    /// midpoint in the returned convection sample, including actual EOS density.
    #[allow(clippy::too_many_arguments)]
    pub fn finite_body_candidate<G: PistonGas>(
        self,
        piston: &GasPiston<G>,
        input: PistonInput,
        body: UniformEnthalpyStepInput<'_>,
        controls: PistonSolve,
        exchange: HeatExchangeSolve,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<
        ThermalPistonCandidate<FiniteGasConvectionSample<G::State>, G>,
        ThermalPistonError<MaterialConvectionError>,
    >
    where
        G::State: ThermalFluidTransport,
    {
        if cancelled() {
            return Err(ThermalPistonError::Cancelled);
        }
        self.validate().map_err(ThermalPistonError::Interface)?;
        if !body.surface_area_m2.is_finite()
            || body.surface_area_m2 <= 0.0
            || self.area_m2 > body.surface_area_m2
        {
            return Err(ThermalPistonError::Invalid(
                "convective patch exceeds the finite body's exposed area",
            ));
        }
        piston.thermal_candidate(
            input,
            body,
            controls,
            exchange,
            |gas, wall| self.resolve(gas, wall),
            cancelled,
        )
    }

    /// Reciprocal convection for an isochoric gas and the existing lumped body
    /// callback, including hereditary/deforming-solid consumers of that callback.
    /// The SAME candidate gas endpoint supplies storage, transport, h and the
    /// returned acoustic state. A data-only gas swap therefore changes the heat
    /// transfer law as well as thermodynamic storage; no piston is required.
    /// Ideal and Peng--Robinson parcels share this residual; nonideal density,
    /// heat capacity and pressure remain those of the real-gas endpoint.
    ///
    /// A positive patch must cover the whole exposed body boundary. Smearing a
    /// partial-patch h over that boundary would understate the local Biot number.
    /// Zero area explicitly disables convection. Radiation keeps its independent
    /// enclosure and the original body owner still admits conductivity and Biot.
    /// Bulk-endpoint property evaluation and prescribed relative speed retain the
    /// same correlation/domain assumptions as `resolve`; no film-temperature,
    /// flow-field or fan-power solution is inferred. The proposed heat selects
    /// Dittus-Boelter's heating/cooling exponent. Its zero-heat seed uses the
    /// smaller branch coefficient so an authored direction cannot cause a false
    /// Biot refusal before the physical transfer is known. Every nonzero trial
    /// uses its actual branch. Constant-heat-flux duct correlations remain
    /// incompatible with this isothermal-body model.
    pub fn isochoric_body_candidate<G: IsochoricGasStorage>(
        self,
        cx: &Cx<'_>,
        environment: &FiniteGasThermalEnvironment<'_, G>,
        body: UniformEnthalpyStepInput<'_>,
    ) -> Result<
        UniformEnthalpyStep<FiniteGasThermalReport<Option<GasConvectionEvaluation>, G>>,
        ConvectionError<MaterialConvectionError>,
    > {
        cx.checkpoint()
            .map_err(|_| ConvectionError::Thermal(ThermalPistonError::Cancelled))?;
        self.validate().map_err(ConvectionError::Convection)?;
        if !body.surface_area_m2.is_finite()
            || body.surface_area_m2 <= 0.0
            || (self.area_m2 != 0.0 && self.area_m2 != body.surface_area_m2)
        {
            return Err(ConvectionError::Thermal(ThermalPistonError::Invalid(
                "isochoric convection must cover the complete body surface or be explicitly insulated",
            )));
        }
        environment.advance_with_convection_feedback(cx, body, |gas, heat_into_gas_j| {
            if self.area_m2 == 0.0 {
                return Ok(ConvectionCoefficient {
                    coefficient_w_per_m2_k: 0.0,
                    source: None,
                });
            }
            let mut settings = self.settings;
            settings.direction = if heat_into_gas_j > 0.0 {
                ThermalDirection::HeatingFluid
            } else {
                ThermalDirection::CoolingFluid
            };
            let mut evaluated = evaluate_forced_from_material(
                self.correlation,
                gas,
                self.speed_m_s,
                self.characteristic_length,
                settings,
            )?;
            if heat_into_gas_j == 0.0 && self.correlation == CorrelationId::DittusBoelter {
                settings.direction = ThermalDirection::HeatingFluid;
                let heating = evaluate_forced_from_material(
                    self.correlation,
                    gas,
                    self.speed_m_s,
                    self.characteristic_length,
                    settings,
                )?;
                if heating.coefficient().value.value() < evaluated.coefficient().value.value() {
                    evaluated = heating;
                }
            }
            let (transport, nusselt, coefficient) = evaluated.into_parts();
            Ok(ConvectionCoefficient {
                coefficient_w_per_m2_k: coefficient.value.value(),
                source: Some(GasConvectionEvaluation {
                    transport,
                    nusselt,
                    coefficient,
                    section: None,
                    tube_section: None,
                    rectangular_section: None,
                }),
            })
        })
    }
}
