//! Source-bound Ohmic transport on the public constitutive graph.
//!
//! The native conductor owns resistance and Joule power. This adapter adds only
//! named graph ports and the chain rule along the original, continuously
//! supported material-temperature slice. It neither fits a temperature
//! coefficient nor interpolates reciprocal conductivity knots as resistivity.
//! Thermal storage and physical time remain with the caller's thermal owner.

use super::response::ScalarConductorResponse;
use super::{
    ConductorError, ElectricalPropertyBasis, OhmicDrive, ResolvedConductor, ResolvedConductorState,
};
use crate::graph::{
    Differentiability, EnergyBehavior, GraphError, LawNode, NodeDeclaration, NodeOutput, NodeRole,
    Port, TimeParity,
};
use crate::state_point::{
    MaterialStatePointError, ScalarAdmissibility, is_fixed_external_coordinate,
    pinned_temperature_line,
};
use crate::thermal::transport::expansion::PreparedFreeExpansion;
use fs_evidence::ValidityDomain;
use fs_matdb::{LawId, MaterialCard};
use fs_qty::{Dims, Temperature};

mod phase;
use phase::PreparedOhmicPhase;
mod feedback;
mod enthalpy_feedback;

const LAW: &str = "source-bound-uniform-ohmic";
const CURRENT: Dims = Dims([0, 0, 0, 0, 1, 0]);
const VOLTAGE: Dims = Dims([2, 1, -3, 0, -1, 0]);
const POWER: Dims = Dims([2, 1, -3, 0, 0, 0]);

/// One immutable material, geometry and bounded thermal response.
///
/// Inputs are `[temperature_change, current]`: kelvin relative to the original
/// source temperature and signed amperes. Outputs are `[voltage, heat]`: signed
/// volts and nonnegative watts. Zero input is the admitted, unpowered original
/// specimen, so graph admission never probes an unphysical absolute zero.
///
/// Both source resistivity and conductivity use the same native uniform
/// conductor; every query retains its exact key, claim and complete bundle.
/// Changes of material or fixed external conditions construct a new node.
#[derive(Clone, Debug)]
pub struct MaterialOhmicNode {
    response: ScalarConductorResponse,
    temperature_axis: String,
    reference_temperature_k: f64,
    temperature_range_k: [f64; 2],
    source_line: Vec<(f64, f64)>,
    length_m: f64,
    area_m2: f64,
    free_expansion: Option<(PreparedFreeExpansion, usize)>,
    phase: Option<PreparedOhmicPhase>,
    declaration: NodeDeclaration,
}

impl MaterialOhmicNode {
    /// Bind a complete original conductor to a continuously supported thermal
    /// range and explicit fixed geometry. All other source coordinates stay at
    /// their original values. The common material source-line owner admits
    /// scalar/curve laws and fixed-context slices of sampled surfaces, keeping
    /// every cell breakpoint and refusing holes or discrete-only spans.
    ///
    /// This is memoryless scalar DC transport. Free expansion can be attached
    /// with [`Self::with_free_expansion`]. It does not supply contacts,
    /// skin effect, field-dependent conductivity, phase
    /// evolution or measured authority beyond the original material card.
    /// At an interior source knot the tangent uses the right interval; the
    /// final endpoint uses the left interval. This is declared piecewise smooth.
    ///
    /// # Errors
    /// Refuses foreign/missing sources, unowned response coordinates, an invalid
    /// temperature interval, unsupported source paths, nonphysical coefficients,
    /// or unrepresentable geometry/derivatives. No source selection is changed.
    pub fn try_new(
        card: &MaterialCard,
        original: ResolvedConductorState,
        temperature_axis: &str,
        temperature_range_k: [f64; 2],
        length_m: f64,
        area_m2: f64,
    ) -> Result<Self, ConductorError> {
        Self::prepare(
            card,
            original,
            temperature_axis,
            temperature_range_k,
            None,
            length_m,
            area_m2,
        )
    }

    /// Bind temperature AND original liquid mass fraction to this same Ohmic
    /// owner. Inputs append `liquid_mass_fraction_change` after the original
    /// `[temperature_change, current]`, relative to the accepted source query.
    /// The original conductor must explicitly own its typed fraction axis.
    ///
    /// Constant, linear-curve and canonical triangulated T/f sources retain
    /// their exact pins and analytic derivatives. Bounds constrain numerical
    /// coordinates; they do not fill unsupported holes in a source surface.
    /// Every actual query must remain supported. Geometry stays fixed and no
    /// phase mixture, density change or latent heat is inferred here.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new_with_liquid_mass_fraction(
        card: &MaterialCard,
        original: ResolvedConductorState,
        temperature_axis: &str,
        temperature_range_k: [f64; 2],
        liquid_mass_fraction_range: [f64; 2],
        length_m: f64,
        area_m2: f64,
    ) -> Result<Self, ConductorError> {
        Self::prepare(
            card,
            original,
            temperature_axis,
            temperature_range_k,
            Some(liquid_mass_fraction_range),
            length_m,
            area_m2,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare(
        card: &MaterialCard,
        original: ResolvedConductorState,
        temperature_axis: &str,
        temperature_range_k: [f64; 2],
        phase_range: Option<[f64; 2]>,
        length_m: f64,
        area_m2: f64,
    ) -> Result<Self, ConductorError> {
        let response = ScalarConductorResponse::new(card, original, &[])?;
        if phase_range.is_none() && response.original().liquid_mass_fraction_axis().is_some() {
            return Err(invalid(
                "Ohmic graph node does not own phase-fraction evolution",
            ));
        }
        let material = response.original().material();
        let context = material.query();
        let reference_temperature_k = *context
            .axes()
            .get(temperature_axis)
            .ok_or_else(|| invalid("Ohmic graph source temperature is absent"))?;
        let quantity = context.axis_quantities().get(temperature_axis).copied();
        if quantity.is_some_and(|q| q.dims() != Temperature::DIMS)
            || !is_fixed_external_coordinate(
                temperature_axis,
                quantity,
                Some(reference_temperature_k),
            )
        {
            return Err(invalid(
                "Ohmic graph needs an original absolute-temperature coordinate",
            ));
        }
        let [low, high] = temperature_range_k;
        if !low.is_finite()
            || !high.is_finite()
            || low <= 0.0
            || low >= high
            || !(low..=high).contains(&reference_temperature_k)
        {
            return Err(invalid(
                "Ohmic thermal range must contain the original positive temperature",
            ));
        }
        response
            .original()
            .clone()
            .into_uniform_conductor(length_m, area_m2)?;
        let phase = phase_range
            .map(|range| {
                PreparedOhmicPhase::new(&response, temperature_axis, temperature_range_k, range)
            })
            .transpose()?;
        let source_line = if phase.is_some() {
            Vec::new()
        } else {
            let lower = context
                .clone()
                .with(temperature_axis, low)
                .map_err(|_| invalid("Ohmic lower source coordinate is invalid"))?;
            let upper = context
                .with(temperature_axis, high)
                .map_err(|_| invalid("Ohmic upper source coordinate is invalid"))?;
            // The card may spell the property otherwise than the conductor asked for it, so the
            // claim that answered names the source, not the spelling.
            let electrical = material
                .property_by_key(response.original().source_key())
                .map(|property| property.answer().receipt.selected);
            let mut source_line = None;
            for property in material.properties() {
                if !property.fixed_external_support(Some(temperature_axis), false, true) {
                    return Err(invalid(
                        "Ohmic graph requires one thermal owner and fixed external source conditions",
                    ));
                }
                let selected = property.answer().receipt.selected;
                let claim = card
                    .claims()
                    .claim(selected)
                    .ok_or_else(|| invalid("Ohmic original source claim is absent"))?;
                let line = pinned_temperature_line(
                    card,
                    &claim.key,
                    temperature_axis,
                    &lower,
                    &upper,
                    selected,
                )?;
                for &(_, value) in &line {
                    let requirement = property.requirement().admissibility();
                    let admitted = value.is_finite()
                        && match requirement {
                            ScalarAdmissibility::Finite => true,
                            ScalarAdmissibility::StrictlyPositive => value > 0.0,
                            ScalarAdmissibility::NonNegative => value >= 0.0,
                            ScalarAdmissibility::OpenInterval { lower, upper } => {
                                lower < value && value < upper
                            }
                        };
                    if !admitted {
                        return Err(MaterialStatePointError::OutsideConsumerDomain {
                            property: claim.key.name().to_owned(),
                            value,
                            admissibility: requirement,
                        }
                        .into());
                    }
                }
                if electrical == Some(selected) {
                    source_line = Some(line);
                }
            }
            let source_line = source_line.ok_or_else(|| invalid("Ohmic source line is absent"))?;
            if source_line.len() < 2
                || source_line.first().map(|p| p.0) != Some(low)
                || source_line.last().map(|p| p.0) != Some(high)
            {
                return Err(invalid(
                    "Ohmic source line does not span the complete thermal range",
                ));
            }
            for pair in source_line.windows(2) {
                let width = pair[1].0 - pair[0].0;
                let slope = (pair[1].1 - pair[0].1) / width;
                if !width.is_finite() || width <= 0.0 || !slope.is_finite() {
                    return Err(invalid("Ohmic source derivative is unrepresentable"));
                }
            }
            // The original requirement may be more permissive than a conductor's
            // positive, representable response. Admit native transport at every
            // extremum of the piecewise-affine source, including reciprocal and
            // geometry checks; admitting only the original temperature is weaker.
            for &(temperature, _) in &source_line {
                let query = material
                    .query()
                    .with(temperature_axis, temperature)
                    .map_err(|_| invalid("Ohmic source knot coordinate is invalid"))?;
                response
                    .at_query_point(&query)?
                    .into_uniform_conductor(length_m, area_m2)?;
            }
            source_line
        };
        let port = |name: &str, dims, parity| Port {
            name: name.into(),
            dims,
            parity,
        };
        let mut declaration = NodeDeclaration {
            law: LawId(LAW.into()),
            law_version: 1,
            role: NodeRole::BulkTransport,
            inputs: vec![
                port("temperature_change", Temperature::DIMS, TimeParity::Even),
                port("current", CURRENT, TimeParity::Odd),
            ],
            outputs: vec![
                port("voltage", VOLTAGE, TimeParity::Even),
                port("heat", POWER, TimeParity::Even),
            ],
            state_slots: Vec::new(),
            state_schema_version: 1,
            calibration: ValidityDomain::unconstrained().with(
                "temperature_change",
                low - reference_temperature_k,
                high - reference_temperature_k,
            ),
            differentiability: Differentiability::PiecewiseSmooth,
            energy: EnergyBehavior::NonNegativeDissipation,
            tangent_claimed: true,
        };
        if let Some(phase) = &phase {
            declaration.law_version = 2;
            declaration.inputs.push(port(
                "liquid_mass_fraction_change",
                Dims::NONE,
                TimeParity::Even,
            ));
            declaration.calibration = declaration.calibration.with(
                "liquid_mass_fraction_change",
                phase.range[0] - phase.reference,
                phase.range[1] - phase.reference,
            );
        }
        Ok(Self {
            response,
            temperature_axis: temperature_axis.into(),
            reference_temperature_k,
            temperature_range_k,
            source_line,
            length_m,
            area_m2,
            free_expansion: None,
            phase,
            declaration,
        })
    }

    /// Couple the original conductor to sourced, unconstrained free expansion.
    /// The existing length and area are reference geometry. Current flows along
    /// the selected principal axis (0, 1 or 2); the other two stretches change
    /// cross-sectional area. Isotropic expansion uses the same rule on any axis.
    /// Resistance and Joule power still belong to the native conductor.
    ///
    /// The strain path must share the exact card, temperature interval, original
    /// reference query and fixed conditions. Both electrical and geometric
    /// derivatives enter the graph tangent. Strain receipts stay on the path;
    /// the complete electrical bundle keeps its original selected claims.
    ///
    /// This declares free, quasistatic, stress-free geometry at fixed mass. It
    /// does not infer mechanical work, thermal boundary areas, mass from the
    /// deformed volume, or a replacement for a source density. A thermal owner
    /// must retain compatible fixed-mass caloric storage; constrained or
    /// externally loaded deformation requires a mechanical owner instead.
    pub fn with_free_expansion(
        mut self,
        expansion: PreparedFreeExpansion,
        longitudinal_axis: usize,
    ) -> Result<Self, ConductorError> {
        let context = self.response.original().material().query();
        let lower = context
            .clone()
            .with(&self.temperature_axis, self.temperature_range_k[0])
            .map_err(|_| invalid("Ohmic expansion lower coordinate is invalid"))?;
        let upper = context
            .clone()
            .with(&self.temperature_axis, self.temperature_range_k[1])
            .map_err(|_| invalid("Ohmic expansion upper coordinate is invalid"))?;
        if self.phase.is_some()
            || self.free_expansion.is_some()
            || longitudinal_axis >= 3
            || expansion.material_card_identity()
                != self.response.original().material().card_identity()
            || expansion.temperature_axis() != self.temperature_axis
            || expansion.reference_query_point() != &context
            || expansion.query_endpoints() != [&lower, &upper]
        {
            return Err(invalid(
                "Ohmic free expansion needs one principal axis and the same original source path",
            ));
        }
        for source in expansion.source_lines() {
            let selected = source.knots[0].1.receipt.selected;
            let claim = self
                .response
                .card()
                .claims()
                .claim(selected)
                .ok_or_else(|| invalid("Ohmic expansion source claim is absent"))?;
            if self
                .response
                .original()
                .material()
                .property_by_key(&claim.key)
                .is_some_and(|property| property.answer().receipt.selected != selected)
            {
                return Err(invalid(
                    "Ohmic expansion cannot change an original bundle claim",
                ));
            }
        }
        self.free_expansion = Some((expansion, longitudinal_axis));
        let expansion = &self.free_expansion.as_ref().expect("just bound").0;
        // No fitted geometry law: admit the union of the actual source knots.
        // Runtime checks also cover representability between those knots.
        for temperature in self
            .source_line
            .iter()
            .map(|&(t, _)| t)
            .chain(expansion.temperatures_k())
        {
            let (conductor, geometry_slope) = self.resolve_with_geometry_slope(temperature)?;
            self.resistance_temperature_slope(&conductor, temperature, geometry_slope)?;
        }
        Ok(self)
    }

    /// Original material, selected electrical source key and complete bundle.
    pub fn source(&self) -> &ScalarConductorResponse {
        &self.response
    }
    /// Original source coordinate owning the admitted absolute temperature.
    pub fn temperature_axis(&self) -> &str {
        &self.temperature_axis
    }
    /// Original absolute temperature defining zero `temperature_change` [K].
    pub const fn reference_temperature_k(&self) -> f64 {
        self.reference_temperature_k
    }
    /// Admitted continuous interval in absolute kelvin.
    pub const fn temperature_range_k(&self) -> [f64; 2] {
        self.temperature_range_k
    }

    /// Upper bound on positive ideal-drive `dP_Joule/dT` over the complete
    /// admitted temperature interval [W/K]. The original piecewise-affine
    /// source and native conductor powers determine the bound; no fitted
    /// temperature coefficient or finite-difference tangent is introduced.
    ///
    /// Fixed-current resistivity and fixed-voltage conductivity give power
    /// proportional to the source ordinate. The other two cases use its
    /// reciprocal. Every original source knot is admitted through the native
    /// current and power owners, including zero drive and nonpositive feedback.
    /// Callers may prepare this once per drive, then combine it with their
    /// original caloric `dT/dh` bound and physical mass on the thermal clock.
    ///
    /// This bounds the declared source model with outward floating-point
    /// rounding; it adds no uncertainty or measured-material authority.
    /// Phase dependence and free expansion require a coupled bound and refuse.
    pub fn maximum_positive_joule_temperature_slope_w_k(
        &self,
        drive: OhmicDrive,
    ) -> Result<f64, ConductorError> {
        if self.phase.is_some() || self.free_expansion.is_some() {
            return Err(invalid(
                "positive Joule bound requires fixed geometry and temperature-only source",
            ));
        }
        let inverse = matches!(
            (self.response.original().source_basis(), drive),
            (ElectricalPropertyBasis::Resistivity, OhmicDrive::Voltage(_))
                | (
                    ElectricalPropertyBasis::Conductivity,
                    OhmicDrive::Current(_)
                )
        );
        let power_at = |temperature| {
            let conductor = self.resolve_at_temperature_k(temperature)?;
            let current = conductor.current_a_for_drive(drive)?;
            conductor.joule_power_w(current)
        };
        let mut left_power = power_at(self.source_line[0].0)?;
        let mut bound: f64 = 0.0;
        for pair in self.source_line.windows(2) {
            let right_power = power_at(pair[1].0)?;
            let slope = feedback::positive_segment_slope_w_k(
                pair[1].0 - pair[0].0,
                [pair[0].1, pair[1].1],
                [left_power, right_power],
                inverse,
            )
            .ok_or(ConductorError::InvalidDerived {
                quantity: "positive Joule temperature slope",
            })?;
            bound = bound.max(slope);
            left_power = right_power;
        }
        Ok(bound)
    }

    /// Source fraction defining zero on the optional phase-change graph input.
    pub fn reference_liquid_mass_fraction(&self) -> Option<f64> {
        self.phase.as_ref().map(|phase| phase.reference)
    }

    /// Original coordinate owned by this node's liquid mass fraction response.
    pub fn liquid_mass_fraction_axis(&self) -> Option<&str> {
        self.phase.as_ref().map(|phase| phase.axis.as_str())
    }

    /// Admitted mass fraction interval; it does not fill holes in source support.
    pub fn liquid_mass_fraction_range(&self) -> Option<[f64; 2]> {
        self.phase.as_ref().map(|phase| phase.range)
    }

    /// Resolve the same fixed-geometry conductor at actual two-coordinate state.
    pub fn resolve_at_temperature_and_liquid_mass_fraction(
        &self,
        temperature_k: f64,
        fraction: f64,
    ) -> Result<ResolvedConductor, ConductorError> {
        let phase = self
            .phase
            .as_ref()
            .ok_or_else(|| invalid("Ohmic node has no phase owner"))?;
        phase.admit_fraction(fraction)?;
        let (length, area, _) = self.geometry_with_slope(temperature_k)?;
        let query = self
            .response
            .original()
            .material()
            .query()
            .with(&self.temperature_axis, temperature_k)
            .and_then(|q| q.with(&phase.axis, fraction))
            .map_err(|_| invalid("invalid Ohmic temperature/fraction query"))?;
        self.response
            .at_query_point(&query)?
            .into_uniform_conductor(length, area)
    }
    /// Physical conductor length at its original reference temperature [m].
    pub const fn length_m(&self) -> f64 {
        self.length_m
    }
    /// Physical conductor area at its original reference temperature [m²].
    pub const fn area_m2(&self) -> f64 {
        self.area_m2
    }

    /// Original free-expansion path and longitudinal principal-axis index.
    pub fn free_expansion(&self) -> Option<(&PreparedFreeExpansion, usize)> {
        self.free_expansion
            .as_ref()
            .map(|(source, axis)| (source, *axis))
    }

    /// Resolve the native conductor at an absolute temperature together with
    /// its resistance slope `dR/dT` [ohm/K]: the source segment, geometry and
    /// normalization of the graph tangent, so the right interval at an
    /// interior source knot and the left one at the last knot. A node bound to
    /// a liquid mass fraction refuses, because its resistance also moves with
    /// that coordinate.
    ///
    /// # Errors
    /// A temperature outside the admitted interval, a source the node cannot
    /// answer there, or a slope that is not representable.
    pub fn resolve_and_slope(
        &self,
        temperature_k: f64,
    ) -> Result<(ResolvedConductor, f64), ConductorError> {
        if self.phase.is_some() {
            return Err(invalid(
                "a resistance slope in temperature alone requires a temperature-only source",
            ));
        }
        let (conductor, geometry_slope) = self.resolve_with_geometry_slope(temperature_k)?;
        let slope = self.resistance_temperature_slope(&conductor, temperature_k, geometry_slope)?;
        Ok((conductor, slope))
    }

    /// Zero-allocation exact evaluation of `(resistance_ohm, dR_dT_ohm_per_k)`
    /// along the pre-admitted piecewise-linear `source_line` for fixed-geometry
    /// temperature-only nodes. Falls back verbatim to [`Self::resolve_and_slope`]
    /// on any out-of-range, non-finite, phase-coupled, or thermally expanding node.
    #[cfg(feature = "component")]
    pub(super) fn resistance_and_slope_at_temperature_k(
        &self,
        temperature_k: f64,
    ) -> Result<(f64, f64), ConductorError> {
        if self.phase.is_none()
            && self.free_expansion.is_none()
            && temperature_k.is_finite()
            && (self.temperature_range_k[0]..=self.temperature_range_k[1]).contains(&temperature_k)
            && self.source_line.len() >= 2
        {
            let value_si = if let Some(&(_, ky)) = self
                .source_line
                .iter()
                .find(|&&(kx, _)| kx.to_bits() == temperature_k.to_bits())
            {
                ky
            } else {
                let idx = self
                    .source_line
                    .partition_point(|&(kx, _)| kx <= temperature_k)
                    .saturating_sub(1)
                    .min(self.source_line.len() - 2);
                let (x0, y0) = self.source_line[idx];
                let (x1, y1) = self.source_line[idx + 1];
                let t = (temperature_k - x0) / (x1 - x0);
                y0 + t * (y1 - y0)
            };
            let basis = self.response.original().source_basis();
            let resistivity_ohm_m = match basis {
                ElectricalPropertyBasis::Resistivity => value_si,
                ElectricalPropertyBasis::Conductivity => {
                    let inv = 1.0 / value_si;
                    if !(inv.is_finite() && inv > 0.0) {
                        return self
                            .resolve_and_slope(temperature_k)
                            .map(|(c, s)| (c.resistance_ohm(), s));
                    }
                    inv
                }
            };
            if value_si.is_finite()
                && value_si > 0.0
                && let Ok(resistance_ohm) =
                    super::uniform_resistance_ohm(resistivity_ohm_m, self.length_m, self.area_m2)
            {
                let segment = self
                    .source_line
                    .partition_point(|&(t, _)| t <= temperature_k)
                    .saturating_sub(1)
                    .min(self.source_line.len() - 2);
                let [left, right] = [self.source_line[segment], self.source_line[segment + 1]];
                let source_slope = (right.1 - left.1) / (right.0 - left.0);
                let relative = source_slope / value_si;
                let material_slope = resistance_ohm
                    * relative
                    * match basis {
                        ElectricalPropertyBasis::Resistivity => 1.0,
                        ElectricalPropertyBasis::Conductivity => -1.0,
                    };
                if relative.is_finite()
                    && material_slope.is_finite()
                    && !(source_slope != 0.0 && (relative == 0.0 || material_slope == 0.0))
                {
                    return Ok((resistance_ohm, material_slope));
                }
            }
        }
        self.resolve_and_slope(temperature_k)
            .map(|(conductor, slope)| (conductor.resistance_ohm(), slope))
    }

    /// Resolve a native conductor and all original receipts at an absolute
    /// temperature. This does not mutate the original source or commit history.
    pub fn resolve_at_temperature_k(
        &self,
        temperature_k: f64,
    ) -> Result<ResolvedConductor, ConductorError> {
        self.resolve_with_geometry_slope(temperature_k)
            .map(|(conductor, _)| conductor)
    }

    /// Lower an already resolved original thermal/electrical bundle through
    /// the SAME prepared conductor geometry, without another material query.
    ///
    /// A coupled thermal owner may resolve conductivity and other transport
    /// properties together. This consumes that complete state after checking
    /// its original card, keys, claims, requirements, coordinate quantities and
    /// fixed conditions. Only the declared temperature may differ. Geometry
    /// uses the same source path and normalization as the graph response.
    /// No source selection, interpolation or physical history is changed.
    pub fn resolve_from_state(
        &self,
        state: ResolvedConductorState,
    ) -> Result<ResolvedConductor, ConductorError> {
        self.response.admit(&state)?;
        let mut temperature = None;
        for ((axis, value), (_, original)) in state
            .material()
            .query_point()
            .iter()
            .zip(self.response.original().material().query_point())
        {
            if axis == &self.temperature_axis {
                temperature = Some(*value);
            } else if let Some(phase) = self.phase.as_ref().filter(|phase| axis == &phase.axis) {
                phase.admit_fraction(*value)?;
            } else if value.to_bits() != original.to_bits() {
                return Err(invalid(
                    "Ohmic prepared geometry must retain every fixed source coordinate",
                ));
            }
        }
        let temperature = temperature
            .ok_or_else(|| invalid("Ohmic prepared geometry requires its source temperature"))?;
        let (length, area, _) = self.geometry_with_slope(temperature)?;
        state.into_uniform_conductor(length, area)
    }

    fn resolve_with_geometry_slope(
        &self,
        temperature_k: f64,
    ) -> Result<(ResolvedConductor, f64), ConductorError> {
        if let Some(phase) = &self.phase {
            return self
                .resolve_at_temperature_and_liquid_mass_fraction(temperature_k, phase.reference)
                .map(|conductor| (conductor, 0.0));
        }
        let (length_m, area_m2, geometry_slope) = self.geometry_with_slope(temperature_k)?;
        let query = self
            .response
            .original()
            .material()
            .query()
            .with(&self.temperature_axis, temperature_k)
            .map_err(|_| invalid("Ohmic graph temperature coordinate is invalid"))?;
        let conductor = self
            .response
            .at_query_point(&query)?
            .into_uniform_conductor(length_m, area_m2)?;
        Ok((conductor, geometry_slope))
    }

    fn geometry_with_slope(&self, temperature_k: f64) -> Result<(f64, f64, f64), ConductorError> {
        if !temperature_k.is_finite()
            || !(self.temperature_range_k[0]..=self.temperature_range_k[1]).contains(&temperature_k)
        {
            return Err(invalid(
                "Ohmic graph temperature outside its admitted source interval",
            ));
        }
        Ok(match &self.free_expansion {
            None => (self.length_m, self.area_m2, 0.0),
            Some((source, axis)) => {
                let tangent = source
                    .at_temperature_with_tangent(temperature_k)
                    .map_err(|_| {
                        invalid("Ohmic free expansion geometry or derivative is unrepresentable")
                    })?;
                let stretches = tangent.geometry().principal_stretches();
                let derivatives = tangent.principal_stretch_derivatives_per_k();
                let across = [(*axis + 1) % 3, (*axis + 2) % 3];
                let relative: [f64; 3] = std::array::from_fn(|i| derivatives[i] / stretches[i]);
                // The physical area cannot depend on which transverse axis is
                // listed first when intermediate products have extreme scales.
                let mut area_factors = [self.area_m2, stretches[across[0]], stretches[across[1]]];
                area_factors.sort_unstable_by(f64::total_cmp);
                (
                    self.length_m * stretches[*axis],
                    (area_factors[0] * area_factors[2]) * area_factors[1],
                    relative[*axis] - relative[across[0]] - relative[across[1]],
                )
            }
        })
    }

    fn resistance_temperature_slope(
        &self,
        conductor: &ResolvedConductor,
        temperature: f64,
        geometry_relative_slope: f64,
    ) -> Result<f64, ConductorError> {
        let segment = self
            .source_line
            .partition_point(|&(t, _)| t <= temperature)
            .saturating_sub(1)
            .min(self.source_line.len() - 2);
        let [left, right] = [self.source_line[segment], self.source_line[segment + 1]];
        let source_slope = (right.1 - left.1) / (right.0 - left.0);
        let relative = source_slope / conductor.source_property().value_si();
        let material_slope = conductor.resistance_ohm()
            * relative
            * match conductor.source_basis() {
                ElectricalPropertyBasis::Resistivity => 1.0,
                ElectricalPropertyBasis::Conductivity => -1.0,
            };
        let geometry_slope = conductor.resistance_ohm() * geometry_relative_slope;
        let slope = material_slope + geometry_slope;
        if !relative.is_finite()
            || !material_slope.is_finite()
            || !geometry_slope.is_finite()
            || !slope.is_finite()
            || (source_slope != 0.0 && (relative == 0.0 || material_slope == 0.0))
            || (geometry_relative_slope != 0.0 && geometry_slope == 0.0)
        {
            return Err(ConductorError::InvalidDerived {
                quantity: "Ohmic material and geometric resistance derivatives",
            });
        }
        // A genuine cancellation of material and geometric response is valid.
        Ok(slope)
    }

    fn response_at(
        &self,
        state: &[f64],
        inputs: &[f64],
    ) -> Result<([f64; 2], [f64; 6]), GraphError> {
        let input_count = if self.phase.is_some() { 3 } else { 2 };
        for (which, expected, found) in [
            ("state", 0, state.len()),
            ("inputs", input_count, inputs.len()),
        ] {
            if expected != found {
                return Err(GraphError::ArityMismatch {
                    node: LAW.into(),
                    which,
                    expected,
                    found,
                });
            }
        }
        if inputs.iter().any(|v| !v.is_finite()) {
            return Err(graph_error("Ohmic graph inputs must be finite"));
        }
        let temperature = self.reference_temperature_k + inputs[0];
        if let Some(phase) = &self.phase {
            let fraction = phase.reference + inputs[2];
            let conductor = self
                .resolve_at_temperature_and_liquid_mass_fraction(temperature, fraction)
                .map_err(|_| {
                    graph_error("Ohmic temperature/fraction left original source support")
                })?;
            return phase.response_at(&conductor, temperature, fraction, inputs[1]);
        }
        let (conductor, geometry_slope) =
            self.resolve_with_geometry_slope(temperature).map_err(|_| {
                graph_error("Ohmic material temperature or source bundle outside original support")
            })?;
        let current = inputs[1];
        let resistance = conductor.resistance_ohm();
        let voltage = current * resistance;
        let heat = conductor
            .joule_power_w(current)
            .map_err(|_| graph_error("Ohmic material Joule power is unrepresentable"))?;
        let resistance_slope = self
            .resistance_temperature_slope(&conductor, temperature, geometry_slope)
            .map_err(|_| graph_error("Ohmic resistance derivative is unrepresentable"))?;
        let voltage_slope = current * resistance_slope;
        let tangent = [
            voltage_slope,
            resistance,
            current * voltage_slope,
            2.0 * voltage,
            0.0,
            0.0,
        ];
        if !voltage.is_finite()
            || (current != 0.0 && voltage == 0.0)
            || tangent.iter().any(|v| !v.is_finite())
        {
            return Err(graph_error(
                "Ohmic graph voltage or consistent tangent is unrepresentable",
            ));
        }
        Ok(([voltage, heat], tangent))
    }
}

impl LawNode for MaterialOhmicNode {
    fn declaration(&self) -> &NodeDeclaration {
        &self.declaration
    }

    fn evaluate(&self, state: &[f64], inputs: &[f64]) -> Result<NodeOutput, GraphError> {
        let (values, _) = self.response_at(state, inputs)?;
        Ok(NodeOutput {
            outputs: values.to_vec(),
            next_state: Vec::new(),
            dissipation_rate: Some(values[1]),
        })
    }

    fn tangent(&self, state: &[f64], inputs: &[f64]) -> Option<Vec<f64>> {
        self.response_at(state, inputs)
            .ok()
            .map(|(_, tangent)| tangent[..2 * self.declaration.inputs.len()].to_vec())
    }
}

fn invalid(quantity: &'static str) -> ConductorError {
    ConductorError::InvalidInput { quantity }
}
fn graph_error(obligation: &'static str) -> GraphError {
    GraphError::CardMismatch {
        law: LAW.into(),
        obligation,
    }
}
