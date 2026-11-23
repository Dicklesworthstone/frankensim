//! Material-driven convection on the shared finite-cell enthalpy state.
//!
//! Prescribed-reservoir boundaries and reciprocal finite-fluid links use the
//! same material/correlation owner. One primary transport snapshot supplies
//! Re or Ra, Pr and k per binding. Forced spheres additionally retain the same
//! fluid at wall temperature for the original viscosity correction.
//! The original thermal owner supplies wall temperature and currently exposed
//! area. Implicit solves evaluate every thermal trial; explicit observers
//! re-evaluate at each native substep. Neither freezes the initial heat source.
//! Borrowed-snapshot boundaries freeze fluid properties. The source-backed
//! adapter re-evaluates transport and expansion at declared reservoir or film
//! temperature inside the same residual. Boundary and finite-link APIs retain
//! their own storage ownership. Geometry stays prescribed; neither resolves flow.

/// Spatial fin inventory on the original finite-cell thermal timeline.
pub mod fin;
pub mod source;

use super::*;
use fs_conduction::transient::deposition::{CellId, DepositionError, DepositionSimulation};
use std::collections::{BTreeMap, BTreeSet};

/// Explicit reservoir and forced-flow geometry for one whole exposed cell.
/// Several cells may borrow the SAME gas mixture or liquid source. The wall's
/// temperature is solved; the fluid source's property state is authored.
#[derive(Clone, Copy)]
pub struct ConvectiveCell<'a> {
    pub cell: CellId,
    pub fluid: &'a dyn FluidTransport,
    pub reference_temperature: Temperature,
    pub characteristic_length: Length,
    pub correlation: CorrelationId,
    pub speed_m_s: f64,
    /// Geometry settings; Dittus-Boelter heating/cooling direction is derived
    /// from the actual wall/reservoir temperatures at each trial.
    pub settings: ForcedConvectionSettings,
}

/// A boundary law evaluated from the same material and current thermal cell.
/// Each exposed cell has exactly one admitted law. Mixed convection uses its
/// own sourced relation, with explicit aiding alignment and approximation bounds.
#[derive(Clone, Copy, Debug)]
pub enum CellConvectionLaw {
    /// Prescribed relative flow through an existing forced-convection card.
    Forced {
        correlation: CorrelationId,
        speed_m_s: f64,
        settings: ForcedConvectionSettings,
    },
    /// External isothermal flat-plate strip measured from one physical leading
    /// edge. Characteristic length is the downstream distance; `start` is the
    /// upstream distance from that SAME edge, never a fresh entrance. Positive
    /// relative speed and the selected original card apply at both endpoints.
    /// Flow reversal requires rebinding both distances from the opposite edge.
    /// Held wall/film properties are a local approximation to an isothermal
    /// boundary layer; unequal local states do not imply partition invariance.
    ForcedPlateSection {
        correlation: CorrelationId,
        speed_m_s: f64,
        start: Length,
    },
    /// Developing turbulent circular-tube section from one physical heated
    /// entrance. Characteristic length is the actual inside diameter. Both
    /// distances are measured from the same inlet; flow reversal needs rebinding.
    /// The same bulk transport state supplies Re, Pr and k, with K=1.
    ForcedTubeSection {
        speed_m_s: f64,
        start: Length,
        end: Length,
    },
    /// Explicit Gnielinski liquid wall-Pr correction on the same turbulent
    /// circular section. Re, Pr and k remain the primary bulk properties; only
    /// this same liquid's wall Pr enters (Pr_bulk/Pr_wall)^0.11. A borrowed
    /// numerical state is an authored assumption, not liquid-source evidence;
    /// source-backed callbacks require and retain original liquid owners.
    ForcedTubeSectionLiquidWall {
        speed_m_s: f64,
        start: Length,
        end: Length,
        surface_transport: FluidTransportState,
    },
    /// Hausen laminar circular-tube interval measured from the physical heated
    /// entrance. Characteristic length is diameter; the original bulk source
    /// supplies Re, Pr and k. No turbulent fallback or entrance reset is used.
    ForcedLaminarTubeSection {
        speed_m_s: f64,
        start: Length,
        end: Length,
    },
    /// Laminar rectangular-duct interval with four isothermal walls. Length is
    /// hydraulic diameter and aspect ratio is the smaller/larger side. Active
    /// area must equal the whole wetted perimeter times the interval length;
    /// the original table does not support independently heated wall patches.
    ForcedRectangularDuctSection {
        speed_m_s: f64,
        aspect_ratio: f64,
        start: Length,
        end: Length,
    },
    /// Whitaker's isolated isothermal sphere. The primary material supplies
    /// BULK transport; this second fluid state supplies only wall viscosity.
    /// Both states must retain one fluid, pressure, composition and source.
    /// Use the source adapter to re-query the surface inside each heat trial.
    ForcedSphere {
        speed_m_s: f64,
        surface_transport: FluidTransportState,
    },
    /// Sieder-Tate turbulent circular tube. Primary properties remain bulk;
    /// the same fluid at the actual wall supplies only surface viscosity.
    ForcedTube {
        speed_m_s: f64,
        length_over_diameter: f64,
        surface_transport: FluidTransportState,
    },
    /// Mean Sieder-Tate laminar thermal entrance over the WHOLE heated tube.
    /// The primary fluid and reference temperature represent the arithmetic
    /// mean bulk state; only the same fluid's wall viscosity comes from this
    /// second state. Characteristic length is diameter. Positive active area
    /// must be the full wetted area pi D L of the uniformly heated tube.
    /// This is not a finite-section or local downstream correlation.
    ForcedLaminarTube {
        speed_m_s: f64,
        length_over_diameter: f64,
        surface_transport: FluidTransportState,
    },
    /// Churchill-Chu isothermal vertical plate. Gravity is a nonnegative
    /// magnitude [m/s²]; volumetric expansion [1/K] is explicitly supplied.
    /// Negative expansion is admitted by the original vertical-plate owner.
    /// No liquid expansion is inferred from a gas temperature or material name.
    VerticalPlate {
        gravity_m_s2: f64,
        expansion_per_k: f64,
    },
    /// Isolated natural convection with explicitly authored geometry. For a
    /// horizontal plate, characteristic length is its full planform area /
    /// perimeter; for a cylinder it is diameter. Exposed/contact area does not
    /// replace that length. Signed expansion controls the buoyant orientation.
    Natural {
        geometry: NaturalConvectionGeometry,
        gravity_m_s2: f64,
        expansion_per_k: f64,
    },
    /// Manning-Qureshi laminar aiding vertical plate, including either pure
    /// limit. Opposing flow and excessive density departure refuse.
    AidingVerticalPlate {
        settings: AidingVerticalPlateSettings,
        expansion_per_k: f64,
    },
}

impl CellConvectionLaw {
    // A correlation's diameter describes the whole sphere, even when contact
    // covers part of its surface. Neither a remaining patch nor a link may
    // claim more than that whole surface.
    pub(crate) fn admit_area(
        self,
        area_m2: f64,
        length: Length,
    ) -> Result<(), ConvectionSourceError> {
        if let Self::ForcedPlateSection {
            correlation,
            speed_m_s,
            start,
        } = self
        {
            if !matches!(
                correlation,
                CorrelationId::FlatPlateLaminarAverage | CorrelationId::FlatPlateTurbulentAverage
            ) || !speed_m_s.is_finite()
                || speed_m_s <= 0.0
                || !start.value().is_finite()
                || start.value() < 0.0
                || !length.value().is_finite()
                || length.value() <= start.value()
                || (start.value() > 0.0 && start.value() / length.value() == 0.0)
            {
                return Err(ConvectionSourceError::Invalid(
                    "plate sections require an original flat-plate card, positive speed and finite 0 <= start < end from one leading edge",
                ));
            }
        }
        if let Self::ForcedTubeSection {
            speed_m_s,
            start,
            end,
        }
        | Self::ForcedTubeSectionLiquidWall {
            speed_m_s,
            start,
            end,
            ..
        }
        | Self::ForcedLaminarTubeSection {
            speed_m_s,
            start,
            end,
        } = self
        {
            let wetted_area =
                core::f64::consts::PI * length.value() * (end.value() - start.value());
            if !speed_m_s.is_finite()
                || speed_m_s <= 0.0
                || !length.value().is_finite()
                || length.value() <= 0.0
                || !start.value().is_finite()
                || start.value() < 0.0
                || !end.value().is_finite()
                || end.value() <= start.value()
                || (start.value() > 0.0 && start.value() / length.value() == 0.0)
                || !wetted_area.is_finite()
                || wetted_area <= 0.0
                || !area_m2.is_finite()
                || area_m2 < 0.0
                || area_m2 > wetted_area
            {
                return Err(ConvectionSourceError::Invalid(
                    "tube sections require positive speed and diameter, finite 0 <= start < end and area within the actual wetted interval",
                ));
            }
        }
        if let Self::ForcedLaminarTube {
            speed_m_s,
            length_over_diameter,
            ..
        } = self
        {
            let heated_length = length.value() * length_over_diameter;
            let wetted_area = core::f64::consts::PI * length.value() * heated_length;
            if !speed_m_s.is_finite()
                || speed_m_s <= 0.0
                || !length.value().is_finite()
                || length.value() <= 0.0
                || !length_over_diameter.is_finite()
                || length_over_diameter <= 0.0
                || !wetted_area.is_finite()
                || wetted_area <= 0.0
                || !area_m2.is_finite()
                || area_m2 < 0.0
                || (area_m2 > 0.0
                    && (area_m2 - wetted_area).abs() > 64.0 * f64::EPSILON * wetted_area)
            {
                return Err(ConvectionSourceError::Invalid(
                    "mean laminar tube convection requires positive speed and diameter, the whole heated length and full wetted area pi D L",
                ));
            }
        }
        if let Self::ForcedRectangularDuctSection {
            speed_m_s,
            aspect_ratio,
            start,
            end,
        } = self
        {
            let wetted_area = length.value()
                * (1.0 + aspect_ratio)
                * ((1.0 + aspect_ratio) / aspect_ratio)
                * (end.value() - start.value());
            if !speed_m_s.is_finite()
                || speed_m_s <= 0.0
                || !length.value().is_finite()
                || length.value() <= 0.0
                || !aspect_ratio.is_finite()
                || !(0.0 < aspect_ratio && aspect_ratio <= 1.0)
                || !start.value().is_finite()
                || start.value() < 0.0
                || !end.value().is_finite()
                || end.value() <= start.value()
                || (start.value() > 0.0 && start.value() / length.value() == 0.0)
                || !wetted_area.is_finite()
                || wetted_area <= 0.0
                || !area_m2.is_finite()
                || area_m2 < 0.0
                || (area_m2 > 0.0
                    && (area_m2 - wetted_area).abs() > 64.0 * f64::EPSILON * wetted_area)
            {
                return Err(ConvectionSourceError::Invalid(
                    "rectangular sections require positive speed and hydraulic diameter, finite 0 <= start < end, aspect ratio in (0,1], and the full four-wall wetted area",
                ));
            }
        }
        if matches!(self, Self::ForcedSphere { .. })
            && (!length.value().is_finite()
                || length.value() <= 0.0
                || !area_m2.is_finite()
                || area_m2 < 0.0
                || area_m2 > core::f64::consts::PI * length.value() * length.value())
        {
            return Err(ConvectionSourceError::Invalid(
                "sphere exposure needs positive diameter and area no greater than pi D squared",
            ));
        }
        Ok(())
    }
}

/// One material source, reservoir and law on the whole currently exposed cell.
/// The property state is explicitly frozen. The caller must retain its source
/// and justify the selected card's property-evaluation temperature convention.
#[derive(Clone, Copy)]
pub struct MaterialConvectiveCell<'a> {
    pub cell: CellId,
    pub fluid: &'a dyn FluidTransport,
    pub reference_temperature: Temperature,
    pub characteristic_length: Length,
    pub law: CellConvectionLaw,
}

impl<'a> From<ConvectiveCell<'a>> for MaterialConvectiveCell<'a> {
    fn from(binding: ConvectiveCell<'a>) -> Self {
        Self {
            cell: binding.cell,
            fluid: binding.fluid,
            reference_temperature: binding.reference_temperature,
            characteristic_length: binding.characteristic_length,
            law: CellConvectionLaw::Forced {
                correlation: binding.correlation,
                speed_m_s: binding.speed_m_s,
                settings: binding.settings,
            },
        }
    }
}

/// One supported correlation evaluation, without an invented equilibrium limit.
#[derive(Debug)]
pub struct CellConvectionEvaluation {
    /// Original mean-correlation evaluation. For a plate section this is the
    /// downstream cumulative mean; use `effective_nusselt` for the strip mean.
    pub nusselt: NusseltEvaluation,
    /// Actual coefficient used by the thermal owner, including section evidence.
    pub coefficient: Evidence<HeatTransferCoefficient>,
    /// The physical strip and its original upstream mean, without duplicating
    /// the downstream mean above. Positive starts keep an unbounded local-model
    /// discrepancy in `coefficient`, as required by the shared section owner.
    pub section: Option<PlateSectionDetails>,
    /// Physical tube interval, whose Nu uses diameter rather than axial length.
    /// Present for explicitly selected laminar or turbulent circular sections.
    pub tube_section: Option<TubeSectionDetails>,
    /// Actual rectangular geometry and the section's perimeter-average Nu.
    pub rectangular_section: Option<RectangularDuctSectionDetails>,
}

impl CellConvectionEvaluation {
    /// Actual dimensionless coefficient: strip mean when a section is present,
    /// otherwise the original whole-geometry correlation result.
    pub fn effective_nusselt(&self) -> f64 {
        self.tube_section.as_ref().map_or_else(
            || {
                self.rectangular_section.as_ref().map_or_else(
                    || {
                        self.section
                            .as_ref()
                            .map_or(self.nusselt.evidence().value, |section| section.nusselt)
                    },
                    |section| section.nusselt,
                )
            },
            |section| section.nusselt,
        )
    }
}

/// Original dimensional/correlation result and the exact thermal destination.
#[derive(Debug)]
pub struct CellConvectionSample {
    pub cell: CellId,
    pub wall_temperature_k: f64,
    pub reference_temperature_k: f64,
    pub exposed_area_m2: f64,
    pub transport: FluidTransportState,
    /// Absent at exact natural-convection or resting mixed-convection thermal
    /// equilibrium: power is zero without evaluating an unsupported zero driver.
    pub evaluation: Option<CellConvectionEvaluation>,
    /// Signed external power into the finite body. Cooling is negative.
    pub heat_into_cell_w: f64,
}

#[derive(Debug)]
pub enum ConvectionSourceError {
    Invalid(&'static str),
    Material(MaterialConvectionError),
    Thermal(DepositionError),
    Cancelled,
}
impl From<DepositionError> for ConvectionSourceError {
    fn from(error: DepositionError) -> Self {
        if error == DepositionError::Cancelled {
            Self::Cancelled
        } else {
            Self::Thermal(error)
        }
    }
}
impl fmt::Display for ConvectionSourceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "material convection source: {self:?}")
    }
}
impl std::error::Error for ConvectionSourceError {}
fn check(cancelled: &mut impl FnMut() -> bool) -> Result<(), ConvectionSourceError> {
    if cancelled() {
        Err(ConvectionSourceError::Cancelled)
    } else {
        Ok(())
    }
}
fn finite(value: f64) -> Result<f64, ConvectionSourceError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(ConvectionSourceError::Invalid(
            "convective power is unrepresentable",
        ))
    }
}

/// Endpoint powers and original source evaluations, with no state advanced.
#[derive(Debug)]
pub struct CellConvectionSources {
    sources_w: BTreeMap<CellId, f64>,
    samples: Vec<CellConvectionSample>,
    total_w: f64,
}
impl CellConvectionSources {
    pub fn sources_w(&self) -> &BTreeMap<CellId, f64> {
        &self.sources_w
    }
    pub fn samples(&self) -> &[CellConvectionSample] {
        &self.samples
    }
    /// External heat into the simulated bodies. The prescribed reservoir receives
    /// the opposite power; it has no invented finite mass or temperature history.
    pub const fn total_heat_into_cells_w(&self) -> f64 {
        self.total_w
    }

    /// Add once to a trial's additional source map, retaining independent heaters,
    /// contact/Joule heat and radiation. Validate every sum before publication.
    /// The shared thermal owner separately retains authored boundary sources.
    pub fn add_to(
        &self,
        destination: &mut BTreeMap<CellId, f64>,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<(), ConvectionSourceError> {
        check(&mut cancelled)?;
        let mut staged = Vec::with_capacity(self.sources_w.len());
        for (&cell, &power) in &self.sources_w {
            check(&mut cancelled)?;
            let old = destination.get(&cell).copied().unwrap_or(0.0);
            let next = finite(finite(old)? + power)?;
            if power != 0.0 && next == old {
                return Err(ConvectionSourceError::Invalid(
                    "convective power disappears in source addition",
                ));
            }
            staged.push((cell, next));
        }
        check(&mut cancelled)?;
        for (cell, power) in staged {
            destination.insert(cell, power);
        }
        Ok(())
    }
}

/// Resolve forced convection at the ACTUAL proposed caloric endpoint.
///
/// The thermal owner's exposed area already excludes active contact/reservoir
/// coverage. Never add a second ambient Robin term: a bound cell with nonzero
/// authored `htc_w_m2_k` refuses. Independent authored heaters remain valid.
/// Missing/duplicate cells, invalid reservoirs, correlation-domain failure or
/// cancellation return no partial map. `maximum_cells` bounds material queries.
/// Source order is stable CellId order, not input order.
///
/// A caller must retain the borrowed fluid source alongside the report to retain
/// its material receipts. A transport tuple is not independent material evidence.
/// No molecular identity, fluid expansion, correlation or film temperature is
/// inferred from the material name. Unsupported zero-flow groups still refuse.
pub fn evaluate_cell_convection(
    thermal: &DepositionSimulation<'_>,
    bindings: &[ConvectiveCell<'_>],
    maximum_cells: usize,
    cancelled: impl FnMut() -> bool,
) -> Result<CellConvectionSources, ConvectionSourceError> {
    evaluate_bound_cells(
        thermal,
        bindings.iter().copied().map(MaterialConvectiveCell::from),
        maximum_cells,
        cancelled,
    )
}

/// Evaluate forced and natural boundaries through one thermal ownership loop.
///
/// Use this inside the original thermal residual, where `thermal` is the actual
/// proposed enthalpy endpoint. A natural boundary's Rayleigh number and h then
/// follow its current wall/reservoir temperature difference. Material properties
/// and expansion remain frozen at the explicitly borrowed source state.
/// Exact natural-convection thermal equilibrium returns zero power with no
/// correlation evaluation, after admitting the original fluid and physical
/// inputs. Nonzero temperature differences still require an admitted Rayleigh
/// number; zero gravity/expansion do not invent an out-of-domain coefficient.
///
/// Exposed-area/contact accounting, independent source addition, stable ordering,
/// work limits and transactional refusals are identical to
/// `evaluate_cell_convection`. A repeated cell across different laws also
/// refuses: one surface owns one selected law, including the sourced aiding
/// mixed-convection law, rather than independent overlapping coefficients.
pub fn evaluate_material_cell_convection(
    thermal: &DepositionSimulation<'_>,
    bindings: &[MaterialConvectiveCell<'_>],
    maximum_cells: usize,
    cancelled: impl FnMut() -> bool,
) -> Result<CellConvectionSources, ConvectionSourceError> {
    evaluate_bound_cells(thermal, bindings.iter().copied(), maximum_cells, cancelled)
}

fn evaluate_bound_cells<'a>(
    thermal: &DepositionSimulation<'_>,
    bindings: impl ExactSizeIterator<Item = MaterialConvectiveCell<'a>>,
    maximum_cells: usize,
    mut cancelled: impl FnMut() -> bool,
) -> Result<CellConvectionSources, ConvectionSourceError> {
    check(&mut cancelled)?;
    if bindings.len() > maximum_cells || bindings.len() > thermal.cells().len() {
        return Err(ConvectionSourceError::Invalid(
            "convective cells exceed their explicit work bound",
        ));
    }
    let mut ids = BTreeSet::new();
    let mut ordered = Vec::with_capacity(bindings.len());
    for binding in bindings {
        check(&mut cancelled)?;
        if !ids.insert(binding.cell) {
            return Err(ConvectionSourceError::Invalid("duplicate convective cell"));
        }
        let cell = thermal
            .cells()
            .get(&binding.cell)
            .ok_or(ConvectionSourceError::Invalid("inactive convective cell"))?;
        if cell.boundary.htc_w_m2_k != 0.0 {
            return Err(ConvectionSourceError::Invalid(
                "material convection would duplicate the authored ambient coefficient",
            ));
        }
        let reference = binding.reference_temperature.value();
        if !reference.is_finite() || reference <= 0.0 {
            return Err(ConvectionSourceError::Invalid(
                "reservoir temperature must be positive finite kelvin",
            ));
        }
        ordered.push(binding);
    }
    ordered.sort_by_key(|binding| binding.cell);
    let mut samples = Vec::with_capacity(ordered.len());
    let mut sources_w = BTreeMap::new();
    let mut total_w = 0.0;
    for binding in ordered {
        check(&mut cancelled)?;
        let wall = thermal.temperature_k(binding.cell)?;
        let area = thermal.exposed_area_m2(binding.cell)?;
        binding
            .law
            .admit_area(area, binding.characteristic_length)?;
        // Query the original source exactly once. Both group evaluation and
        // dimensional conversion below consume this same admitted snapshot.
        let transport = binding
            .fluid
            .transport_state()
            .map_err(|error| ConvectionSourceError::Material(error.into()))?;
        let evaluation = evaluate_convection_state(
            &transport,
            wall,
            binding.reference_temperature,
            binding.characteristic_length,
            binding.law,
        )
        .map_err(ConvectionSourceError::Material)?;
        let delta = finite(binding.reference_temperature.value() - wall)?;
        let power = match &evaluation {
            None => 0.0,
            Some(value) => {
                let conductance = finite(value.coefficient.value.value() * area)?;
                let power = finite(conductance * delta)?;
                if (area > 0.0 && conductance == 0.0)
                    || (conductance != 0.0 && delta != 0.0 && power == 0.0)
                {
                    return Err(ConvectionSourceError::Invalid(
                        "convective transfer underflowed to zero",
                    ));
                }
                power
            }
        };
        total_w = finite(total_w + power)?;
        sources_w.insert(binding.cell, power);
        samples.push(CellConvectionSample {
            cell: binding.cell,
            wall_temperature_k: wall,
            reference_temperature_k: binding.reference_temperature.value(),
            exposed_area_m2: area,
            transport,
            evaluation,
            heat_into_cell_w: power,
        });
    }
    check(&mut cancelled)?;
    Ok(CellConvectionSources {
        sources_w,
        samples,
        total_w,
    })
}

// All finite-cell boundaries and internal fluid links use this same correlation
// admission, actual thermal direction and exact-equilibrium convention.
pub(crate) fn evaluate_convection_state(
    transport: &FluidTransportState,
    wall: f64,
    reference: Temperature,
    length: Length,
    law: CellConvectionLaw,
) -> Result<Option<CellConvectionEvaluation>, MaterialConvectionError> {
    let natural = |geometry, gravity_m_s2, expansion_per_k| {
        if wall == reference.value() {
            transport
                .rayleigh(gravity_m_s2, expansion_per_k, 0.0, length.value())
                .map_err(MaterialConvectionError::from)
                .map(|_| None)
        } else {
            evaluate_natural_from_material(
                geometry,
                transport,
                gravity_m_s2,
                expansion_per_k,
                Temperature::new(wall),
                reference,
                length,
            )
            .map(Some)
        }
    };
    let result = match law {
        CellConvectionLaw::Forced {
            correlation,
            speed_m_s,
            mut settings,
        } => {
            if wall > reference.value() {
                settings.direction = ThermalDirection::HeatingFluid;
            } else if wall < reference.value() {
                settings.direction = ThermalDirection::CoolingFluid;
            }
            evaluate_forced_from_material(correlation, transport, speed_m_s, length, settings)
                .map(Some)
        }
        CellConvectionLaw::ForcedPlateSection {
            correlation,
            speed_m_s,
            start,
        } => {
            let evaluated = evaluate_flat_plate_section_from_material(
                correlation,
                transport,
                speed_m_s,
                start,
                length,
            )?;
            let (_, nusselt, coefficient, section) = evaluated.into_parts();
            return Ok(Some(CellConvectionEvaluation {
                nusselt,
                coefficient,
                section: Some(section),
                tube_section: None,
                rectangular_section: None,
            }));
        }
        CellConvectionLaw::ForcedTubeSection {
            speed_m_s,
            start,
            end,
        } => {
            let evaluated = evaluate_turbulent_tube_section_from_material(
                transport, speed_m_s, length, start, end,
            )?;
            let (_, nusselt, coefficient, section) = evaluated.into_parts();
            return Ok(Some(CellConvectionEvaluation {
                nusselt,
                coefficient,
                section: None,
                tube_section: Some(section),
                rectangular_section: None,
            }));
        }
        CellConvectionLaw::ForcedTubeSectionLiquidWall {
            speed_m_s,
            start,
            end,
            surface_transport,
        } => {
            let evaluated = evaluate_turbulent_tube_section_from_material(
                transport, speed_m_s, length, start, end,
            )?
            .with_property_correction(
                fs_convection::developing::TurbulentTubePropertyCorrection::Liquid {
                    wall_prandtl: surface_transport.prandtl(),
                },
            )?;
            let (_, nusselt, coefficient, section) = evaluated.into_parts();
            return Ok(Some(CellConvectionEvaluation {
                nusselt,
                coefficient,
                section: None,
                tube_section: Some(section),
                rectangular_section: None,
            }));
        }
        CellConvectionLaw::ForcedLaminarTubeSection {
            speed_m_s,
            start,
            end,
        } => {
            let evaluated = evaluate_laminar_tube_section_from_material(
                transport, speed_m_s, length, start, end,
            )?;
            let (_, nusselt, coefficient, section) = evaluated.into_parts();
            return Ok(Some(CellConvectionEvaluation {
                nusselt,
                coefficient,
                section: None,
                tube_section: Some(section),
                rectangular_section: None,
            }));
        }
        CellConvectionLaw::ForcedRectangularDuctSection {
            speed_m_s,
            aspect_ratio,
            start,
            end,
        } => {
            let evaluated = evaluate_rectangular_duct_section_from_material(
                transport,
                speed_m_s,
                length,
                aspect_ratio,
                start,
                end,
            )?;
            let (_, nusselt, coefficient, section) = evaluated.into_parts();
            return Ok(Some(CellConvectionEvaluation {
                nusselt,
                coefficient,
                section: None,
                tube_section: None,
                rectangular_section: Some(section),
            }));
        }
        CellConvectionLaw::ForcedSphere {
            speed_m_s,
            surface_transport,
        } => {
            let result =
                evaluate_sphere_from_material(transport, &surface_transport, speed_m_s, length)?;
            let (_, nusselt, coefficient) = result.into_parts();
            return Ok(Some(CellConvectionEvaluation {
                nusselt,
                coefficient,
                section: None,
                tube_section: None,
                rectangular_section: None,
            }));
        }
        CellConvectionLaw::ForcedTube {
            speed_m_s,
            length_over_diameter,
            surface_transport,
        } => {
            let result = evaluate_tube_from_material(
                transport,
                &surface_transport,
                speed_m_s,
                length,
                length_over_diameter,
            )?;
            let (_, nusselt, coefficient) = result.into_parts();
            return Ok(Some(CellConvectionEvaluation {
                nusselt,
                coefficient,
                section: None,
                tube_section: None,
                rectangular_section: None,
            }));
        }
        CellConvectionLaw::ForcedLaminarTube {
            speed_m_s,
            length_over_diameter,
            surface_transport,
        } => {
            let result = evaluate_laminar_tube_from_material(
                transport,
                &surface_transport,
                speed_m_s,
                length,
                length_over_diameter,
            )?;
            let (_, nusselt, coefficient) = result.into_parts();
            return Ok(Some(CellConvectionEvaluation {
                nusselt,
                coefficient,
                section: None,
                tube_section: None,
                rectangular_section: None,
            }));
        }
        CellConvectionLaw::VerticalPlate {
            gravity_m_s2,
            expansion_per_k,
        } => natural(
            NaturalConvectionGeometry::VerticalPlate,
            gravity_m_s2,
            expansion_per_k,
        ),
        CellConvectionLaw::Natural {
            geometry,
            gravity_m_s2,
            expansion_per_k,
        } => natural(geometry, gravity_m_s2, expansion_per_k),
        CellConvectionLaw::AidingVerticalPlate {
            settings,
            expansion_per_k,
        } => {
            if wall == reference.value() && settings.speed_up_m_s == 0.0 {
                mixed::inputs(
                    *transport,
                    settings,
                    expansion_per_k,
                    Temperature::new(wall),
                    reference,
                    length,
                )
                .map(|_| None)
            } else {
                evaluate_aiding_vertical_plate_from_material(
                    transport,
                    settings,
                    expansion_per_k,
                    Temperature::new(wall),
                    reference,
                    length,
                )
                .map(Some)
            }
        }
    }?;
    Ok(result.map(|value| {
        let (_, nusselt, coefficient) = value.into_parts();
        CellConvectionEvaluation {
            nusselt,
            coefficient,
            section: None,
            tube_section: None,
            rectangular_section: None,
        }
    }))
}
