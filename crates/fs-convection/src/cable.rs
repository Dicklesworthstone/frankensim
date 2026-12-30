//! Steady temperatures of round cables: one cable alone, or several that share
//! one raceway, in still air or on a roof.
//!
//! The solid layered cylinder is fs-conduction's [`SolidRadialLayeredBody`],
//! the outer film is one of this crate's two cylinder correlations, and the
//! radiation constant is fs-conduction's. This module joins them to the heat
//! the conductors make, `I^2 R(T)`, and to the raceway's shared interior air.
//!
//! Every law here moves one way: a warmer surface loses more heat, a warmer
//! conductor makes no less, and more heat makes nothing colder. So the map
//! from conductor temperatures to conductor temperatures is increasing, and
//! iterating it from the state without heat climbs to its LOWEST equilibrium,
//! the one a cable reaches when it is loaded from cold. The same property
//! bounds the error: when the map does not lift a state that lies one
//! tolerance above the iterate, the equilibrium is between the two.
//!
//! It also gives the upper temperatures: each uncertain quantity is taken at
//! the end that leaves the cable warmer, so no combination inside the stated
//! ranges is warmer in this model.

use core::f64::consts::PI;
use core::fmt;

use super::{
    CorrelationError, CorrelationId, CorrelationInputs, DiscrepancyBasis,
    NaturalConvectionGeometry, NusseltEvaluation, ThermalConductivity, card_for, evaluate,
};
use fs_conduction::layered::{
    LayeredWall, NonlinearGenerationOptions, NonlinearWallOptions, PlanarThermalLayer,
    SolidRadialLayeredBody,
};
use fs_conduction::radiation::STEFAN_BOLTZMANN_W_M2_K4;
use fs_conduction::{ConductionError, ConductivityTable, TemperatureSpan};
use fs_exec::Cx;
use fs_math::det;
use fs_qty::Length;

/// The most cables one raceway may hold here: the largest count the tests of
/// the shared interior cover.
pub const MAX_RACEWAY_CABLES: usize = 9;
/// The most evaluations of the temperature map one request may ask for.
pub const MAX_CABLE_SOLVES: usize = 10_000;
/// What a [`CableThermalReport`] does not say.
pub const CABLE_NO_CLAIM: &str = "steady state only, of long straight horizontal round cables; \
the upper temperatures hold for this model within the stated ranges and say nothing about how well the model \
fits an installation; an equilibrium reported here is not a statement about a cable's rating";

const NATURAL: CorrelationId = CorrelationId::ChurchillChuHorizontalCylinder;
const FORCED: CorrelationId = CorrelationId::ChurchillBernsteinCylinder;

/// Why no temperature is reported.
#[derive(Debug, Clone, PartialEq)]
pub enum CableError {
    /// An input this model cannot use.
    Invalid {
        /// The rule that was broken.
        what: &'static str,
    },
    /// A quantity the result depends on was not stated.
    MissingInput {
        /// The missing quantity.
        name: &'static str,
    },
    /// The temperatures leave the range over which a table is stated. This
    /// says nothing about whether an equilibrium exists beyond it.
    OutsideRange {
        /// The table or range that was left.
        quantity: &'static str,
        /// The part it belongs to.
        id: String,
        /// A temperature the solution needs, K.
        temperature_k: f64,
        /// The stated range, K.
        range_k: [f64; 2],
    },
    /// The iteration stopped at its limit. A numerical outcome only.
    NotConverged {
        /// The limit.
        max_solves: usize,
        /// The largest change of a conductor's temperature in the last step, K.
        last_change_k: f64,
    },
    /// The outer film's correlation refused.
    Film(CorrelationError),
    /// The layered cylinder's solver refused.
    Conduction {
        /// The cable or raceway.
        id: String,
        /// Its refusal.
        source: ConductionError,
    },
    /// Cancelled between two evaluations.
    Cancelled,
}

impl fmt::Display for CableError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid { what } => write!(f, "cable temperature: {what}"),
            Self::MissingInput { name } => write!(f, "cable temperature needs {name}"),
            Self::OutsideRange {
                quantity,
                id,
                temperature_k,
                range_k,
            } => write!(
                f,
                "{id} needs {quantity} at {temperature_k} K, stated from {} to {} K",
                range_k[0], range_k[1]
            ),
            Self::NotConverged {
                max_solves,
                last_change_k,
            } => write!(
                f,
                "conductor temperatures still moved by {last_change_k} K after {max_solves} evaluations"
            ),
            Self::Film(source) => write!(f, "outer film: {source}"),
            Self::Conduction { id, source } => write!(f, "{id}: {source}"),
            Self::Cancelled => write!(f, "cancelled"),
        }
    }
}

impl core::error::Error for CableError {}

/// Air at one temperature and the site's pressure.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AirPoint {
    /// Temperature, K.
    pub temperature_k: f64,
    /// Thermal conductivity, W/(m K).
    pub conductivity_w_m_k: f64,
    /// Kinematic viscosity, m2/s.
    pub kinematic_viscosity_m2_s: f64,
    /// Thermal diffusivity, m2/s.
    pub thermal_diffusivity_m2_s: f64,
}

/// Air properties at the film temperature, linear between the stated points
/// and refused outside them. The expansion coefficient is an ideal gas's `1/T`.
#[derive(Debug, Clone, PartialEq)]
pub struct AirTable {
    points: Vec<AirPoint>,
}

impl AirTable {
    /// Admit two or more points in rising temperature.
    ///
    /// Each property must not fall with temperature. Its local exponent
    /// `d ln y / d ln T` may reach 2 for the conductivity and 2.5 for the
    /// viscosity and for the diffusivity (air has about 0.9, 1.8 and 1.9).
    /// With those limits either film's heat loss rises with the surface
    /// temperature everywhere from a third of the air's absolute temperature
    /// to 1.8 times it, which is what the solution's ordering rests on.
    ///
    /// # Errors
    /// [`CableError::Invalid`].
    pub fn new(points: Vec<AirPoint>) -> Result<Self, CableError> {
        if points.len() < 2 {
            return Err(invalid("an air table needs at least two points"));
        }
        let rows: Vec<[f64; 4]> = points
            .iter()
            .map(|p| {
                [
                    p.temperature_k,
                    p.conductivity_w_m_k,
                    p.kinematic_viscosity_m2_s,
                    p.thermal_diffusivity_m2_s,
                ]
            })
            .collect();
        if rows.iter().flatten().any(|v| !(v.is_finite() && *v > 0.0)) {
            return Err(invalid("air properties must be finite and positive"));
        }
        for pair in rows.windows(2) {
            let step = pair[1][0] - pair[0][0];
            if !(step > 0.0) {
                return Err(invalid("air temperatures must rise from point to point"));
            }
            let mut exponents = [0.0; 3];
            for (index, exponent) in exponents.iter_mut().enumerate() {
                let slope = (pair[1][index + 1] - pair[0][index + 1]) / step;
                if !(slope >= 0.0) {
                    return Err(invalid("air properties must not fall with temperature"));
                }
                // The exponent of a straight line is monotone along it.
                *exponent = pair
                    .iter()
                    .map(|row| slope * row[0] / row[index + 1])
                    .fold(0.0, f64::max);
            }
            if exponents[0] > 2.0 || exponents[1] > 2.5 || exponents[2] > 2.5 {
                return Err(invalid("air properties rise too steeply with temperature"));
            }
        }
        Ok(Self { points })
    }

    /// The stated temperatures, K.
    #[must_use]
    pub fn range_k(&self) -> [f64; 2] {
        [
            self.points[0].temperature_k,
            self.points[self.points.len() - 1].temperature_k,
        ]
    }

    fn at(&self, temperature_k: f64) -> Result<AirPoint, CableError> {
        let range_k = self.range_k();
        if !(range_k[0]..=range_k[1]).contains(&temperature_k) {
            return Err(CableError::OutsideRange {
                quantity: "air properties",
                id: "outer film".to_string(),
                temperature_k,
                range_k,
            });
        }
        let last = self.points.len() - 2;
        let index = self.points[1..=last]
            .iter()
            .take_while(|p| p.temperature_k <= temperature_k)
            .count();
        let (a, b) = (self.points[index], self.points[index + 1]);
        let w = (temperature_k - a.temperature_k) / (b.temperature_k - a.temperature_k);
        let between = |x: f64, y: f64| w.mul_add(y - x, x);
        Ok(AirPoint {
            temperature_k,
            conductivity_w_m_k: between(a.conductivity_w_m_k, b.conductivity_w_m_k),
            kinematic_viscosity_m2_s: between(
                a.kinematic_viscosity_m2_s,
                b.kinematic_viscosity_m2_s,
            ),
            thermal_diffusivity_m2_s: between(
                a.thermal_diffusivity_m2_s,
                b.thermal_diffusivity_m2_s,
            ),
        })
    }
}

/// What surrounds the outer surface.
#[derive(Debug, Clone, PartialEq)]
pub struct CableSurroundings {
    /// The air's properties.
    pub properties: AirTable,
    /// Air temperature away from the cable, K. The air's own temperature: a
    /// sol-air or other equivalent temperature already holds the sun and the
    /// sky, which [`Exposure::Rooftop`] adds here.
    pub air_k: f64,
    /// Gravity, m/s2.
    pub gravity_m_s2: f64,
    /// What it exchanges radiation with, and the wind.
    pub exposure: Exposure,
}

impl CableSurroundings {
    /// The surfaces it radiates to: share of its view, and temperature in K.
    fn partners(&self) -> [(f64, f64); 2] {
        match self.exposure {
            Exposure::Enclosed { surroundings_k } => [(1.0, surroundings_k), (0.0, surroundings_k)],
            Exposure::Rooftop(roof) => [
                (roof.sky_view, roof.sky_k),
                (1.0 - roof.sky_view, roof.roof_k),
            ],
        }
    }

    /// The lowest and the highest stated temperature, K.
    fn ends_k(&self) -> [f64; 2] {
        let [(_, a), (_, b)] = self.partners();
        [self.air_k.min(a).min(b), self.air_k.max(a).max(b)]
    }

    fn wind(&self) -> Option<RooftopWind> {
        match self.exposure {
            Exposure::Enclosed { .. } => None,
            Exposure::Rooftop(roof) => roof.wind,
        }
    }
}

/// Where the outer surface is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Exposure {
    /// Still air, and surroundings at one temperature.
    Enclosed {
        /// Their temperature, K.
        surroundings_k: f64,
    },
    /// Outdoors above a roof.
    Rooftop(Rooftop),
}

/// The sun, the sky and the roof around a cable or raceway.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rooftop {
    /// Effective radiating temperature of the sky, K.
    pub sky_k: f64,
    /// Temperature of the roof's surface, K.
    pub roof_k: f64,
    /// Share of the surface's view that is sky; the rest is roof.
    pub sky_view: f64,
    /// Solar irradiance on the outer diameter's projected width, direct,
    /// diffuse and reflected together, W/m2.
    pub irradiance_w_m2: f64,
    /// Solar absorptivity of the outer surface.
    pub absorptivity: f64,
    /// Wind. None is still air.
    pub wind: Option<RooftopWind>,
}

/// Wind measured at one height and felt at another. A surface close to a roof
/// sits in the slow air along it, so a wind from a greater height is refused
/// without the factor that brings it down.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RooftopWind {
    /// Speed where it is measured, m/s.
    pub speed_m_s: f64,
    /// Height at which it is measured, m.
    pub height_m: f64,
    /// Height of the surface, m.
    pub surface_height_m: f64,
    /// Speed at the surface over the measured speed.
    pub height_factor: f64,
    /// The least speed at the surface that may be counted on, m/s. The upper
    /// temperatures use it where it gives a smaller film than buoyancy alone,
    /// and buoyancy alone otherwise or when it is absent.
    pub least_m_s: Option<f64>,
}

impl RooftopWind {
    /// The speed at the surface, m/s.
    #[must_use]
    pub fn at_surface_m_s(self) -> f64 {
        self.speed_m_s * self.height_factor
    }
}

/// One concentric layer: insulation, a jacket, or a raceway's wall.
#[derive(Debug, Clone, PartialEq)]
pub struct CableLayer {
    /// A name, unique within its cable or raceway.
    pub name: String,
    /// Radial thickness, m.
    pub thickness_m: f64,
    /// Thermal conductivity.
    pub conductivity: ConductivityTable,
}

/// The heat a conductor makes in each metre.
#[derive(Debug, Clone, PartialEq)]
pub struct ConductorHeat {
    /// RMS current, A.
    pub current_a: f64,
    /// Resistance at the current's frequency: temperature in K and ohm per
    /// metre, linear between the points and refused outside them.
    pub resistance: Vec<(f64, f64)>,
    /// Heat beside `I^2 R`, W/m; not negative.
    pub added_w_per_m: f64,
}

impl ConductorHeat {
    /// The resistance at a temperature, ohm/m; none outside its points.
    #[must_use]
    pub fn resistance_at(&self, temperature_k: f64) -> Option<f64> {
        let pair = self
            .resistance
            .windows(2)
            .find(|pair| (pair[0].0..=pair[1].0).contains(&temperature_k))?;
        let (a, b) = (pair[0], pair[1]);
        Some(((temperature_k - a.0) / (b.0 - a.0)).mul_add(b.1 - a.1, a.1))
    }

    /// Whether these numbers can belong to a conductor.
    ///
    /// # Errors
    /// `Invalid` for a negative current or heat, and for a resistance without
    /// two points in rising temperature that are positive and do not fall.
    pub fn check(&self) -> Result<(), CableError> {
        if !not_negative(self.current_a) || !not_negative(self.added_w_per_m) {
            return Err(invalid("a current and added heat must not be negative"));
        }
        if self.resistance.len() < 2
            || !self
                .resistance
                .iter()
                .all(|&(t, r)| positive(t) && positive(r))
            || !self
                .resistance
                .windows(2)
                .all(|pair| pair[0].0 < pair[1].0 && pair[0].1 <= pair[1].1)
        {
            return Err(invalid(
                "a conductor's resistance needs two or more points in rising temperature, positive and not falling",
            ));
        }
        Ok(())
    }
}

/// A solid round conductor in concentric layers. No layers means a bare one.
#[derive(Debug, Clone, PartialEq)]
pub struct RoundCable {
    /// Its name.
    pub id: String,
    /// Conductor diameter, m.
    pub conductor_diameter_m: f64,
    /// The conductor's thermal conductivity.
    pub conductor_conductivity: ConductivityTable,
    /// Layers from the conductor outwards.
    pub layers: Vec<CableLayer>,
    /// Its heat.
    pub heat: ConductorHeat,
}

impl RoundCable {
    /// Outer diameter, m.
    #[must_use]
    pub fn outer_diameter_m(&self) -> f64 {
        outer_diameter(self.conductor_diameter_m, &self.layers)
    }
}

/// Thermal resistance across the air inside a raceway, in K m/W, in the form
/// Neher and McGrath (1957) use: `a / (1 + (b + c (T - T_ref)) D)` with the
/// interior air at `T` and a diameter `D`. No coefficient is supplied here.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AirGapLaw {
    /// `a`, K m/W. Zero couples the two sides perfectly.
    pub a_k_m_per_w: f64,
    /// `b`, 1/m.
    pub b_per_m: f64,
    /// `c`, 1/(m K).
    pub c_per_m_k: f64,
    /// `T_ref`, K.
    pub reference_k: f64,
}

impl AirGapLaw {
    fn growth(self, temperature_k: f64) -> f64 {
        self.c_per_m_k
            .mul_add(temperature_k - self.reference_k, self.b_per_m)
    }

    fn at(self, diameter_m: f64, temperature_k: f64) -> f64 {
        self.a_k_m_per_w / self.growth(temperature_k).mul_add(diameter_m, 1.0)
    }

    /// How fast the resistance falls with temperature, m/W; not negative and
    /// largest at the lowest temperature.
    fn fall(self, diameter_m: f64, temperature_k: f64) -> f64 {
        let denominator = self.growth(temperature_k).mul_add(diameter_m, 1.0);
        self.a_k_m_per_w * self.c_per_m_k * diameter_m / (denominator * denominator)
    }
}

/// One raceway in still air. Every cable's heat enters one interior air node
/// through that cable's own resistance, and the whole heat leaves the node
/// through one shared resistance and the wall. Cables therefore warm each
/// other even where each one's own load is small.
///
/// The published group form, one resistance from the cables' common surface to
/// the wall at an equivalent diameter, is this model with `cable_to_air.a` = 0
/// and that diameter as `shared_diameter_m`.
#[derive(Debug, Clone, PartialEq)]
pub struct Raceway {
    /// Inside diameter, m.
    pub inner_diameter_m: f64,
    /// The wall, from the inside outwards.
    pub wall: Vec<CableLayer>,
    /// From a cable's surface to the interior air, at the cable's diameter.
    pub cable_to_air: AirGapLaw,
    /// From the interior air to the wall, for the cables' whole heat.
    pub air_to_wall: AirGapLaw,
    /// The diameter used in `air_to_wall`, m.
    pub shared_diameter_m: f64,
}

/// One cable in free air, or the cables of one raceway.
#[derive(Debug, Clone, PartialEq)]
pub struct CableProblem {
    /// The cables. Without a raceway there is exactly one.
    pub cables: Vec<RoundCable>,
    /// The raceway around them.
    pub raceway: Option<Raceway>,
    /// Emissivity of the outermost surface.
    pub emissivity: f64,
    /// The surroundings.
    pub surroundings: CableSurroundings,
}

/// How far each input may be from its stated value. A row left out refuses
/// the request; a quantity that is exact states zero. The outer film's row is
/// the correlation cards' own discrepancy and needs no entry. The last three
/// rows are for a roof only, and `wind_rel` for one with wind.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CableUncertainty {
    /// Film coefficient beside the correlation, from the air's properties, relative.
    pub air_properties_rel: Option<f64>,
    /// Emissivity, absolute.
    pub emissivity_abs: Option<f64>,
    /// Every layer's thermal conductivity, relative.
    pub conductivity_rel: Option<f64>,
    /// Every conductor's resistance, relative.
    pub resistance_rel: Option<f64>,
    /// Every diameter and thickness, relative.
    pub dimension_rel: Option<f64>,
    /// The raceway's interior resistances, relative. Needed with a raceway only.
    pub interior_rel: Option<f64>,
    /// Solar absorptivity, absolute.
    pub absorptivity_abs: Option<f64>,
    /// Solar irradiance, relative.
    pub irradiance_rel: Option<f64>,
    /// The wind at the surface, with the factor for its height, relative.
    pub wind_rel: Option<f64>,
}

/// Limits of the solution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CableControls {
    /// How closely the conductor temperatures bracket the equilibrium, K.
    pub temperature_tolerance_k: f64,
    /// The most evaluations of the temperature map, for each of the two results.
    pub max_solves: usize,
    /// The temperatures any part may take, K; between a third of the air's
    /// temperature and 1.8 times it.
    pub temperature_range_k: [f64; 2],
}

/// One cable's temperatures.
#[derive(Debug, Clone, PartialEq)]
pub struct CableState {
    /// The cable.
    pub id: String,
    /// The hottest point of the conductor, K.
    pub conductor_k: f64,
    /// The cable's own surface, K.
    pub surface_k: f64,
    /// The heat its conductor makes, W/m.
    pub heat_w_per_m: f64,
}

/// The temperatures inside a raceway.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RacewayState {
    /// The interior air, K.
    pub air_k: f64,
    /// The wall's inner face, K.
    pub inner_wall_k: f64,
}

/// One solved state.
#[derive(Debug, Clone, PartialEq)]
pub struct CableTemperatures {
    /// The cables, in the request's order.
    pub cables: Vec<CableState>,
    /// The surface that faces the surroundings, K.
    pub outer_surface_k: f64,
    /// The raceway's interior.
    pub raceway: Option<RacewayState>,
    /// The whole heat, W/m.
    pub heat_w_per_m: f64,
    /// Heat the outer surface loses less the heat made, W/m.
    pub heat_balance_w_per_m: f64,
    /// Evaluations of the temperature map.
    pub solves: usize,
}

/// The outer film at the estimate. Absent where the surface is so close to
/// the air's temperature that the correlation does not reach it; the film's
/// loss is then taken as zero.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FilmState {
    /// Heat-transfer coefficient, W/(m2 K).
    pub coefficient_w_m2_k: f64,
    /// What drives it.
    pub driver: FilmDriver,
    /// Film temperature, K.
    pub film_k: f64,
}

/// What moves the air of a film, on the outer diameter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FilmDriver {
    /// The surface's own warmth.
    Buoyancy {
        /// Rayleigh number.
        rayleigh: f64,
    },
    /// Wind across the cylinder.
    Wind {
        /// Reynolds number.
        reynolds: f64,
    },
}

/// A film correlation's row of the uncertainty.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FilmUncertainty {
    /// The correlation card.
    pub card: &'static str,
    /// Its relative discrepancy.
    pub discrepancy_rel: f64,
    /// Where that number comes from.
    pub basis: DiscrepancyBasis,
}

/// Temperatures at the stated values, and with every uncertain quantity at
/// the end that leaves the cables warmer.
#[derive(Debug, Clone, PartialEq)]
pub struct CableThermalReport {
    /// At the stated values. Each conductor's temperature is at most the
    /// tolerance below the equilibrium and never above it.
    pub estimate: CableTemperatures,
    /// At the unfavourable ends. Never below that equilibrium.
    pub upper: CableTemperatures,
    /// The estimate's outer film.
    pub film: Option<FilmState>,
    /// The rows of the correlations in use. The largest is the one applied.
    pub film_uncertainty: Vec<FilmUncertainty>,
    /// The other rows, as stated.
    pub uncertainty: CableUncertainty,
    /// [`CABLE_NO_CLAIM`].
    pub no_claim: &'static str,
}

/// Solve the lowest steady state of one cable alone, or of the cables that
/// share a raceway.
///
/// # Errors
/// Everything in [`CableError`]; no partial result.
pub fn solve_cables(
    cx: &Cx<'_>,
    problem: &CableProblem,
    uncertainty: &CableUncertainty,
    controls: &CableControls,
) -> Result<CableThermalReport, CableError> {
    admit(problem, controls)?;
    let forced = problem.surroundings.wind().map(|_| FORCED);
    let film_uncertainty: Vec<FilmUncertainty> = core::iter::once(NATURAL)
        .chain(forced)
        .map(|id| {
            let card = card_for(id);
            FilmUncertainty {
                card: id.name(),
                discrepancy_rel: card.model.discrepancy_rel,
                basis: card.discrepancy_basis,
            }
        })
        .collect();
    let largest = film_uncertainty
        .iter()
        .map(|row| row.discrepancy_rel)
        .fold(0.0, f64::max);
    let ends = Ends::upper(problem, uncertainty, largest)?;
    let nominal = Model::new(problem, Ends::stated(problem), controls)?;
    let estimate = nominal.settle(cx, false)?;
    let upper = Model::new(problem, ends, controls)?.settle(cx, true)?;
    let film = nominal.film(
        nominal.outer_diameter_m,
        estimate.outer_surface_k,
        nominal.ends.flow[0],
    )?;
    Ok(CableThermalReport {
        estimate,
        upper,
        film,
        film_uncertainty,
        uncertainty: *uncertainty,
        no_claim: CABLE_NO_CLAIM,
    })
}

/// The temperatures at which each conductor gives off its own entry of
/// `heat_w_per_m`, at the stated values. The entries stand in for every
/// cable's current and added heat. One may be negative, for a conductor that
/// the others warm, but not their sum.
///
/// # Errors
/// `Invalid`, `OutsideRange`, `Conduction` or `Cancelled`.
pub fn cable_temperatures(
    cx: &Cx<'_>,
    problem: &CableProblem,
    controls: &CableControls,
    heat_w_per_m: &[f64],
) -> Result<CableTemperatures, CableError> {
    admit(problem, controls)?;
    let total: f64 = heat_w_per_m.iter().sum();
    if heat_w_per_m.len() != problem.cables.len() || !total.is_finite() {
        return Err(invalid("each cable needs one finite heat"));
    }
    if total < 0.0 {
        return Err(invalid(
            "the cables together cannot take up heat: their surface would be colder than all around it",
        ));
    }
    let mut state =
        Model::new(problem, Ends::stated(problem), controls)?.temperatures(cx, heat_w_per_m)?;
    state.solves = 1;
    Ok(state)
}

fn invalid(what: &'static str) -> CableError {
    CableError::Invalid { what }
}

fn outer_diameter(inner_m: f64, layers: &[CableLayer]) -> f64 {
    layers
        .iter()
        .fold(inner_m, |d, layer| 2.0f64.mul_add(layer.thickness_m, d))
}

fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

fn not_negative(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}

fn admit(problem: &CableProblem, controls: &CableControls) -> Result<(), CableError> {
    let s = &problem.surroundings;
    let [(_, first_k), (_, second_k)] = s.partners();
    if ![s.air_k, first_k, second_k, s.gravity_m_s2]
        .into_iter()
        .all(positive)
    {
        return Err(invalid(
            "the surroundings' temperatures and gravity must be finite and positive",
        ));
    }
    let [low, high] = controls.temperature_range_k;
    if let Exposure::Rooftop(roof) = &s.exposure {
        admit_rooftop(roof)?;
    }
    let [coldest, warmest] = s.ends_k();
    if !(positive(low) && high.is_finite() && low < high)
        || low < s.air_k / 3.0
        || high > 1.8 * s.air_k
        || coldest < low
        || warmest > high
    {
        return Err(invalid(
            "the temperature range must hold the surroundings and lie between a third of the air's temperature and 1.8 times it",
        ));
    }
    if !(1e-7..=1.0).contains(&controls.temperature_tolerance_k) {
        return Err(invalid("the temperature tolerance must be 1e-7 to 1 K"));
    }
    if controls.max_solves == 0 || controls.max_solves > MAX_CABLE_SOLVES {
        return Err(invalid("the evaluation limit must be 1 to 10000"));
    }
    if !(0.0..=1.0).contains(&problem.emissivity) {
        return Err(invalid("an emissivity must be between 0 and 1"));
    }
    for (index, cable) in problem.cables.iter().enumerate() {
        admit_cable(cable)?;
        if problem.cables[..index].iter().any(|c| c.id == cable.id) {
            return Err(invalid("cable names must differ"));
        }
    }
    match &problem.raceway {
        None if problem.cables.len() != 1 => Err(invalid(
            "free air takes exactly one cable; cables beside each other are not modelled",
        )),
        None => Ok(()),
        Some(raceway) => admit_raceway(problem, raceway, coldest),
    }
}

fn admit_rooftop(roof: &Rooftop) -> Result<(), CableError> {
    if !(0.0..=1.0).contains(&roof.sky_view) || !(0.0..=1.0).contains(&roof.absorptivity) {
        return Err(invalid(
            "a view share and an absorptivity must be between 0 and 1",
        ));
    }
    if !not_negative(roof.irradiance_w_m2) {
        return Err(invalid("a solar irradiance must not be negative"));
    }
    let Some(wind) = roof.wind else {
        return Ok(());
    };
    if ![
        wind.speed_m_s,
        wind.height_m,
        wind.surface_height_m,
        wind.height_factor,
    ]
    .into_iter()
    .chain(wind.least_m_s)
    .all(positive)
        || wind.height_factor > 1.0
        || wind.surface_height_m > wind.height_m
    {
        return Err(invalid(
            "a wind needs positive speeds and heights, a surface no higher than its measurement, and a factor of at most 1",
        ));
    }
    if wind.surface_height_m < wind.height_m && !(wind.height_factor < 1.0) {
        return Err(invalid(
            "a wind measured above the surface needs the factor that brings it down to the surface",
        ));
    }
    if wind.least_m_s.is_some_and(|v| v > wind.at_surface_m_s()) {
        return Err(invalid(
            "the least wind cannot exceed the wind at the surface",
        ));
    }
    Ok(())
}

fn admit_cable(cable: &RoundCable) -> Result<(), CableError> {
    if cable.id.trim().is_empty() || !positive(cable.conductor_diameter_m) {
        return Err(invalid(
            "a cable needs a name and a positive conductor diameter",
        ));
    }
    if !cable.layers.iter().all(|layer| positive(layer.thickness_m)) {
        return Err(invalid("a layer's thickness must be finite and positive"));
    }
    cable.heat.check()
}

fn admit_raceway(
    problem: &CableProblem,
    raceway: &Raceway,
    coldest_k: f64,
) -> Result<(), CableError> {
    if problem.cables.is_empty() || problem.cables.len() > MAX_RACEWAY_CABLES {
        return Err(invalid("a raceway takes 1 to 9 cables"));
    }
    if raceway.wall.is_empty() || !raceway.wall.iter().all(|layer| positive(layer.thickness_m)) {
        return Err(invalid(
            "a raceway needs a wall of finite positive thickness",
        ));
    }
    if !positive(raceway.inner_diameter_m)
        || !positive(raceway.shared_diameter_m)
        || raceway.shared_diameter_m > raceway.inner_diameter_m
    {
        return Err(invalid(
            "the raceway's diameters must be positive and the shared one no larger than the inside",
        ));
    }
    let area: f64 = problem
        .cables
        .iter()
        .map(|c| c.outer_diameter_m() * c.outer_diameter_m())
        .sum();
    if !(area <= raceway.inner_diameter_m * raceway.inner_diameter_m) {
        return Err(invalid("the cables do not fit in the raceway"));
    }
    for law in [raceway.cable_to_air, raceway.air_to_wall] {
        if ![law.a_k_m_per_w, law.b_per_m, law.c_per_m_k]
            .into_iter()
            .all(not_negative)
            || !positive(law.reference_k)
            || !(law.growth(coldest_k) >= 0.0)
        {
            return Err(invalid(
                "an interior law's coefficients must not be negative, nor may b + c (T - T_ref) be at the coldest surroundings",
            ));
        }
    }
    Ok(())
}

/// Which film counts where buoyancy and a wind, m/s, both drive one.
#[derive(Debug, Clone, Copy)]
enum Flow {
    Still,
    Larger(f64),
    Smaller(f64),
}

/// The values one solution uses. Where the unfavourable end depends on the
/// direction of the heat, the first entry is for a surface that loses heat and
/// the second for one that gains it.
#[derive(Debug, Clone, Copy)]
struct Ends {
    flow: [Flow; 2],
    film: [f64; 2],
    emissivity: [f64; 2],
    diameter: [f64; 2],
    absorbed_w_m2: f64,
    conductivity: f64,
    resistance: f64,
    interior: f64,
}

impl Ends {
    fn stated(problem: &CableProblem) -> Self {
        let (flow, absorbed_w_m2) = match problem.surroundings.exposure {
            Exposure::Enclosed { .. } => (Flow::Still, 0.0),
            Exposure::Rooftop(roof) => (
                roof.wind
                    .map_or(Flow::Still, |wind| Flow::Larger(wind.at_surface_m_s())),
                roof.absorptivity * roof.irradiance_w_m2,
            ),
        };
        Self {
            flow: [flow; 2],
            absorbed_w_m2,
            film: [1.0; 2],
            emissivity: [problem.emissivity; 2],
            diameter: [1.0; 2],
            conductivity: 1.0,
            resistance: 1.0,
            interior: 1.0,
        }
    }

    fn upper(
        problem: &CableProblem,
        rows: &CableUncertainty,
        correlation_rel: f64,
    ) -> Result<Self, CableError> {
        let row = |value: Option<f64>, name: &'static str| match value {
            None => Err(CableError::MissingInput { name }),
            Some(v) if (0.0..1.0).contains(&v) => Ok(v),
            Some(_) => Err(invalid(
                "an uncertainty must be at least zero and less than one",
            )),
        };
        let air = row(rows.air_properties_rel, "uncertainty.air_properties_rel")?;
        let emissivity = row(rows.emissivity_abs, "uncertainty.emissivity_abs")?;
        let conductivity = row(rows.conductivity_rel, "uncertainty.conductivity_rel")?;
        let resistance = row(rows.resistance_rel, "uncertainty.resistance_rel")?;
        let dimension = row(rows.dimension_rel, "uncertainty.dimension_rel")?;
        let interior = match (&problem.raceway, rows.interior_rel) {
            (None, _) => 0.0,
            (Some(_), value) => row(value, "uncertainty.interior_rel")?,
        };
        let (flow, absorbed_w_m2) = match problem.surroundings.exposure {
            Exposure::Enclosed { .. } => ([Flow::Still; 2], 0.0),
            Exposure::Rooftop(roof) => {
                let absorptivity = row(rows.absorptivity_abs, "uncertainty.absorptivity_abs")?;
                let irradiance = row(rows.irradiance_rel, "uncertainty.irradiance_rel")?;
                let flow = match roof.wind {
                    None => [Flow::Still; 2],
                    Some(wind) => {
                        let most = 1.0 + row(rows.wind_rel, "uncertainty.wind_rel")?;
                        [
                            wind.least_m_s.map_or(Flow::Still, Flow::Smaller),
                            Flow::Larger(wind.at_surface_m_s() * most),
                        ]
                    }
                };
                let absorbed = (roof.absorptivity + absorptivity).min(1.0)
                    * roof.irradiance_w_m2
                    * (1.0 + irradiance);
                (flow, absorbed)
            }
        };
        Ok(Self {
            flow,
            absorbed_w_m2,
            film: [
                (1.0 - correlation_rel) * (1.0 - air),
                (1.0 + correlation_rel) * (1.0 + air),
            ],
            emissivity: [
                (problem.emissivity - emissivity).max(0.0),
                (problem.emissivity + emissivity).min(1.0),
            ],
            diameter: [1.0 - dimension, 1.0 + dimension],
            // ln(1 + a x) <= a ln(1 + x) for a >= 1, so thickening a layer and
            // thinning what it lies on by `dimension` raises its resistance by
            // no more than this ratio.
            conductivity: (1.0 - conductivity) * (1.0 - dimension) / (1.0 + dimension),
            resistance: 1.0 + resistance,
            interior: 1.0 + interior,
        })
    }
}

/// A layered cylinder one metre long whose heat is made in its core.
struct Cylinder {
    id: String,
    body: SolidRadialLayeredBody,
    core_area_m2: f64,
    /// Upper limit of the whole temperature drop, K m/W.
    most_resistance: f64,
    range_k: [f64; 2],
}

impl Cylinder {
    fn new(
        id: &str,
        core_diameter_m: f64,
        core: &ConductivityTable,
        layers: &[CableLayer],
        factor: f64,
        range_k: [f64; 2],
    ) -> Result<Self, CableError> {
        let refuse = |source| CableError::Conduction {
            id: id.to_string(),
            source,
        };
        let mut stack = Vec::with_capacity(layers.len() + 1);
        let mut range = range_k;
        let mut most_resistance = 0.0;
        let mut radius = 0.5 * core_diameter_m;
        let core_radius = radius;
        for (name, thickness_m, table) in core::iter::once(("core", core_radius, core)).chain(
            layers
                .iter()
                .map(|l| (l.name.as_str(), l.thickness_m, &l.conductivity)),
        ) {
            let table = scaled(table, factor).map_err(refuse)?;
            if let TemperatureSpan::Sampled { low, high } = table.span() {
                range = [range[0].max(low), range[1].min(high)];
            }
            let least = table
                .knots()
                .iter()
                .map(|knot| knot.1)
                .fold(f64::INFINITY, f64::min);
            if stack.is_empty() {
                most_resistance += 1.0 / (4.0 * PI * least);
            } else {
                let next = radius + thickness_m;
                most_resistance += det::ln(next / radius) / (2.0 * PI * least);
                radius = next;
            }
            stack.push(PlanarThermalLayer::new(name, thickness_m, table).map_err(refuse)?);
        }
        if range[0] >= range[1] {
            return Err(invalid(
                "the material tables and the temperature range have no temperature in common",
            ));
        }
        let contacts = vec![0.0; stack.len() - 1];
        let wall = LayeredWall::new(stack, contacts, [0.0; 2]).map_err(refuse)?;
        Ok(Self {
            id: id.to_string(),
            body: SolidRadialLayeredBody::cylindrical(wall, 1.0).map_err(refuse)?,
            core_area_m2: PI * core_radius * core_radius,
            most_resistance,
            range_k: range,
        })
    }

    /// The core's hottest point and its outer face, K.
    fn core(
        &self,
        cx: &Cx<'_>,
        heat_w_per_m: f64,
        outer_face_k: f64,
    ) -> Result<[f64; 2], CableError> {
        let outside = |temperature_k| CableError::OutsideRange {
            quantity: "thermal conductivity",
            id: self.id.clone(),
            temperature_k,
            range_k: self.range_k,
        };
        if !(self.range_k[0]..=self.range_k[1]).contains(&outer_face_k) {
            return Err(outside(outer_face_k));
        }
        let mut generation = vec![0.0; self.body.wall().layers().len()];
        generation[0] = heat_w_per_m / self.core_area_m2;
        let options = NonlinearGenerationOptions {
            temperature_interval_k: self.range_k,
            solver: NonlinearWallOptions {
                max_iterations: 1,
                temperature_tolerance_k: 1e-9,
                flux_absolute_tolerance_w_per_m2: 1e-2,
                flux_relative_tolerance: 1e-6,
            },
        };
        match self.body.solve_temperature_dependent_with_generation(
            cx,
            outer_face_k,
            &generation,
            options,
        ) {
            Ok(solution) => {
                let row = &solution.layer_temperatures[0];
                Ok([row.maximum_temperature_k, row.face_temperatures_k[1]])
            }
            Err(ConductionError::Cancelled { .. }) => Err(CableError::Cancelled),
            // The solver has one refusal for a profile that leaves its tables
            // and for its own residual checks; this tells them apart.
            Err(source) => {
                let most = heat_w_per_m.mul_add(self.most_resistance, outer_face_k);
                Err(if most > self.range_k[1] {
                    outside(most)
                } else {
                    CableError::Conduction {
                        id: self.id.clone(),
                        source,
                    }
                })
            }
        }
    }
}

pub(crate) fn scaled(
    table: &ConductivityTable,
    factor: f64,
) -> Result<ConductivityTable, ConductionError> {
    match table.knots() {
        [(_, value)] => ConductivityTable::declared(value * factor),
        knots => {
            ConductivityTable::declared_curve(knots.iter().map(|&(t, k)| (t, k * factor)).collect())
        }
    }
}

/// The temperature map for one set of values.
struct Model<'a> {
    problem: &'a CableProblem,
    ends: Ends,
    controls: &'a CableControls,
    cables: Vec<Cylinder>,
    wall: Option<Cylinder>,
    outer_diameter_m: f64,
}

impl<'a> Model<'a> {
    fn new(
        problem: &'a CableProblem,
        ends: Ends,
        controls: &'a CableControls,
    ) -> Result<Self, CableError> {
        let range = controls.temperature_range_k;
        let cables = problem
            .cables
            .iter()
            .map(|cable| {
                Cylinder::new(
                    &cable.id,
                    cable.conductor_diameter_m,
                    &cable.conductor_conductivity,
                    &cable.layers,
                    ends.conductivity,
                    range,
                )
            })
            .collect::<Result<_, _>>()?;
        // The raceway's wall carries the heat of whatever is inside it. The
        // core only stands for that heat, so its conductivity does not matter
        // and its own temperature is not used.
        let wall = match &problem.raceway {
            None => None,
            Some(raceway) => {
                let inside =
                    ConductivityTable::declared(1e6).map_err(|source| CableError::Conduction {
                        id: "raceway".to_string(),
                        source,
                    })?;
                Some(Cylinder::new(
                    "raceway",
                    raceway.inner_diameter_m,
                    &inside,
                    &raceway.wall,
                    ends.conductivity,
                    range,
                )?)
            }
        };
        let outer_diameter_m = match &problem.raceway {
            None => problem.cables[0].outer_diameter_m(),
            Some(raceway) => outer_diameter(raceway.inner_diameter_m, &raceway.wall),
        };
        Ok(Self {
            problem,
            ends,
            controls,
            cables,
            wall,
            outer_diameter_m,
        })
    }

    /// The film on a surface, or none where it is too close to the air's
    /// temperature for the correlation and there is no wind to count on.
    fn film(
        &self,
        diameter_m: f64,
        surface_k: f64,
        flow: Flow,
    ) -> Result<Option<FilmState>, CableError> {
        let s = &self.problem.surroundings;
        let rise = surface_k - s.air_k;
        if rise == 0.0 {
            return Ok(None);
        }
        let film_k = 0.5 * (surface_k + s.air_k);
        let air = s.properties.at(film_k)?;
        let (nu, alpha) = (air.kinematic_viscosity_m2_s, air.thermal_diffusivity_m2_s);
        // None where the only thing wrong is a driver below the card's range.
        let state = |evaluation: Result<NusseltEvaluation, CorrelationError>, driver| {
            let evaluation = match evaluation {
                Ok(evaluation) => evaluation,
                Err(CorrelationError::OutOfDomain { violations, .. })
                    if violations.iter().all(|v| {
                        ["Ra", "Re", "Pe"].contains(&v.axis.as_str())
                            && v.value.is_some_and(|x| x < v.low)
                    }) =>
                {
                    return Ok(None);
                }
                Err(source) => return Err(CableError::Film(source)),
            };
            let coefficient = evaluation
                .heat_transfer_coefficient(
                    ThermalConductivity::new(air.conductivity_w_m_k),
                    Length::new(diameter_m),
                )
                .map_err(CableError::Film)?;
            Ok(Some(FilmState {
                coefficient_w_m2_k: coefficient.value.value(),
                driver,
                film_k,
            }))
        };
        let cube = diameter_m * diameter_m * diameter_m;
        let rayleigh = s.gravity_m_s2 * rise * cube / (film_k * nu * alpha);
        let natural = state(
            NaturalConvectionGeometry::HorizontalCylinder.evaluate(rayleigh, nu / alpha),
            FilmDriver::Buoyancy {
                rayleigh: rayleigh.abs(),
            },
        )?;
        let forced = |speed: f64| {
            let reynolds = speed * diameter_m / nu;
            state(
                evaluate(FORCED, CorrelationInputs::forced(reynolds, nu / alpha)),
                FilmDriver::Wind { reynolds },
            )
        };
        let size = |film: Option<FilmState>| film.map_or(0.0, |film| film.coefficient_w_m2_k);
        // One driver at a time: the correlations for each alone are not summed.
        Ok(match flow {
            Flow::Still => natural,
            Flow::Larger(speed) => {
                let forced = forced(speed)?;
                if size(forced) > size(natural) {
                    forced
                } else {
                    natural
                }
            }
            Flow::Smaller(speed) => {
                let forced = forced(speed)?;
                if size(forced) < size(natural) {
                    forced
                } else {
                    natural
                }
            }
        })
    }

    /// What the outer surface loses at a temperature less what the sun brings,
    /// W/m: the least it can lose within the ends.
    fn loss(&self, surface_k: f64) -> Result<f64, CableError> {
        let s = &self.problem.surroundings;
        let gains = usize::from(surface_k < s.air_k);
        let diameter = self.outer_diameter_m * self.ends.diameter[gains];
        let film = self
            .film(diameter, surface_k, self.ends.flow[gains])?
            .map_or(0.0, |film| film.coefficient_w_m2_k);
        let convected = PI * diameter * film * self.ends.film[gains] * (surface_k - s.air_k);
        let mut radiated = 0.0;
        for (view, partner_k) in s.partners() {
            let gains = usize::from(surface_k < partner_k);
            let (hot, cold) = (surface_k * surface_k, partner_k * partner_k);
            radiated += PI
                * self.outer_diameter_m
                * self.ends.diameter[gains]
                * view
                * self.ends.emissivity[gains]
                * STEFAN_BOLTZMANN_W_M2_K4
                * (hot * hot - cold * cold);
        }
        let sun = self.outer_diameter_m * self.ends.diameter[1] * self.ends.absorbed_w_m2;
        Ok(convected + radiated - sun)
    }

    /// The lowest temperature at which the outer surface loses `heat`, K.
    fn outer_surface(&self, heat_w_per_m: f64) -> Result<f64, CableError> {
        let s = &self.problem.surroundings;
        let air = s.properties.range_k();
        let mut low = s.ends_k()[0];
        let coldest_film = 0.5 * (low + s.air_k);
        if coldest_film < air[0] || s.air_k > air[1] {
            return Err(CableError::OutsideRange {
                quantity: "air properties",
                id: "outer film".to_string(),
                temperature_k: coldest_film,
                range_k: air,
            });
        }
        if self.loss(low)? >= heat_w_per_m {
            return Ok(low);
        }
        // The film temperature is halfway to the air's; stay inside its table.
        let warmest = 2.0f64.mul_add(air[1], -s.air_k) - 1e-9;
        let (quantity, mut high) = if warmest < self.controls.temperature_range_k[1] {
            ("air properties", warmest)
        } else {
            (
                "a surface temperature",
                self.controls.temperature_range_k[1],
            )
        };
        if high <= low || self.loss(high)? < heat_w_per_m {
            return Err(CableError::OutsideRange {
                quantity,
                id: "outer surface".to_string(),
                temperature_k: high,
                range_k: if quantity == "air properties" {
                    air
                } else {
                    self.controls.temperature_range_k
                },
            });
        }
        loop {
            let middle = 0.5 * (low + high);
            if middle <= low || middle >= high {
                return Ok(high);
            }
            if self.loss(middle)? < heat_w_per_m {
                low = middle;
            } else {
                high = middle;
            }
        }
    }

    /// Interior air, and each cable's surface, from the wall's inner face.
    fn interior(
        &self,
        raceway: &Raceway,
        heats: &[f64],
        total: f64,
        wall_k: f64,
    ) -> Result<(f64, Vec<f64>), CableError> {
        let s = &self.problem.surroundings;
        let shrink = self.ends.diameter[0];
        let shared = |t: f64| {
            self.ends.interior
                * raceway
                    .air_to_wall
                    .at(raceway.shared_diameter_m * shrink, t)
        };
        // The resistance does not rise with temperature, so the air lies
        // between the wall and the wall plus the drop at the wall's temperature.
        let (mut low, mut high) = (wall_k, total.mul_add(shared(wall_k), wall_k));
        loop {
            let middle = 0.5 * (low + high);
            if middle <= low || middle >= high {
                break;
            }
            if middle < total.mul_add(shared(middle), wall_k) {
                low = middle;
            } else {
                high = middle;
            }
        }
        let air_k = high;
        let coldest = s.ends_k()[0];
        let mut surfaces = Vec::with_capacity(heats.len());
        for (cable, &heat) in self.problem.cables.iter().zip(heats) {
            let diameter = cable.outer_diameter_m() * shrink;
            let law = raceway.cable_to_air;
            if !(heat * self.ends.interior * law.fall(diameter, coldest) < 1.0) {
                return Err(invalid(
                    "the cable-to-air law falls so fast that warmer interior air would leave a cable colder",
                ));
            }
            surfaces.push(heat.mul_add(self.ends.interior * law.at(diameter, air_k), air_k));
        }
        Ok((air_k, surfaces))
    }

    /// All temperatures when the conductors make `heats`.
    fn temperatures(&self, cx: &Cx<'_>, heats: &[f64]) -> Result<CableTemperatures, CableError> {
        cx.checkpoint().map_err(|_| CableError::Cancelled)?;
        let total: f64 = heats.iter().sum();
        let outer_surface_k = self.outer_surface(total)?;
        let (raceway, surfaces) = match (&self.problem.raceway, &self.wall) {
            (Some(raceway), Some(wall)) => {
                let inner_wall_k = wall.core(cx, total, outer_surface_k)?[1];
                let (air_k, surfaces) = self.interior(raceway, heats, total, inner_wall_k)?;
                (
                    Some(RacewayState {
                        air_k,
                        inner_wall_k,
                    }),
                    surfaces,
                )
            }
            _ => (None, vec![outer_surface_k]),
        };
        let mut cables = Vec::with_capacity(heats.len());
        for ((cable, &heat_w_per_m), surface_k) in self.cables.iter().zip(heats).zip(surfaces) {
            cables.push(CableState {
                id: cable.id.clone(),
                conductor_k: cable.core(cx, heat_w_per_m, surface_k)?[0],
                surface_k,
                heat_w_per_m,
            });
        }
        Ok(CableTemperatures {
            cables,
            outer_surface_k,
            raceway,
            heat_w_per_m: total,
            heat_balance_w_per_m: self.loss(outer_surface_k)? - total,
            solves: 0,
        })
    }

    /// The heat each conductor makes at these temperatures, W/m.
    fn heats(&self, temperatures: &[f64]) -> Result<Vec<f64>, CableError> {
        self.problem
            .cables
            .iter()
            .zip(temperatures)
            .map(|(cable, &t)| {
                let heat = &cable.heat;
                if heat.current_a == 0.0 {
                    return Ok(heat.added_w_per_m);
                }
                let points = &heat.resistance;
                let resistance = heat
                    .resistance_at(t)
                    .ok_or_else(|| CableError::OutsideRange {
                        quantity: "conductor resistance",
                        id: cable.id.clone(),
                        temperature_k: t,
                        range_k: [points[0].0, points[points.len() - 1].0],
                    })?;
                Ok((heat.current_a * heat.current_a)
                    .mul_add(resistance * self.ends.resistance, heat.added_w_per_m))
            })
            .collect()
    }

    /// Climb from the state without heat to the lowest equilibrium. `above`
    /// selects the state just above it instead of the one just below.
    fn settle(&self, cx: &Cx<'_>, above: bool) -> Result<CableTemperatures, CableError> {
        let tolerance = self.controls.temperature_tolerance_k;
        let limit = self.controls.max_solves;
        let conductors = |state: &CableTemperatures| -> Vec<f64> {
            state.cables.iter().map(|c| c.conductor_k).collect()
        };
        let idle = self.temperatures(cx, &vec![0.0; self.cables.len()])?;
        let mut now = conductors(&idle);
        let mut solves = 1;
        let mut last_change_k = f64::INFINITY;
        while solves < limit {
            let mut state = self.temperatures(cx, &self.heats(&now)?)?;
            solves += 1;
            let next = conductors(&state);
            last_change_k = next
                .iter()
                .zip(&now)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            if last_change_k <= tolerance && solves < limit {
                let lifted: Vec<f64> = next.iter().map(|t| t + tolerance).collect();
                let mut check = self.temperatures(cx, &self.heats(&lifted)?)?;
                solves += 1;
                let reached = conductors(&check);
                if reached.iter().zip(&lifted).all(|(a, b)| a <= b) {
                    state.solves = solves;
                    check.solves = solves;
                    return Ok(if above { check } else { state });
                }
            }
            now = next;
        }
        Err(CableError::NotConverged {
            max_solves: limit,
            last_change_k,
        })
    }
}
