//! The `thermal` block of `frankensim acnet` (FE bead B-W1-THERM-01B).
//!
//! The block states where the network's conductors run: their cables, raceways
//! and surroundings. [`fs_acnet_thermal::solve_electrothermal`] finds the
//! conductor temperatures that agree with the currents, and every other output
//! is then of the network at those temperatures: a fault too, whose current
//! does not last long enough here to warm a conductor. The iteration is that crate's;
//! this module reads the block and writes the receipt's `thermal` object.
//!
//! An iteration that does not settle is `acnet.numerical_nonconvergence`: a
//! numerical outcome, and no statement about the cables.
//!
//! An installation with an `insulation` layer is read and written by
//! `insulation`; the others are round cables in air.

use fs_acnet::{AcNetError, NetworkSpec, NonlinearControls};
use fs_acnet_thermal::{
    Cables, ConductorRun, ConductorState, ElectrothermalControls, ElectrothermalError,
    ElectrothermalReport, ElectrothermalState, Installation, InstallationBasis, ModelBasis,
    Temperatures,
};
use fs_conduction::ConductivityTable;
use fs_convection::DiscrepancyBasis;
use fs_convection::cable::{
    AirGapLaw, AirPoint, AirTable, CableControls, CableError, CableLayer, CableProblem,
    CableSurroundings, CableTemperatures, CableUncertainty, ConductorHeat, Exposure, FilmDriver,
    Raceway, Rooftop, RooftopWind, RoundCable,
};

use super::nonlinear::{self, count, number};
use super::prepare::Refusal;
use super::{Failure, bad, field, in_cx, num, object, quote, refused, solve_failure, string};
use crate::exit;
use crate::json_read::JsonValue as J;

mod insulation;
mod stability;

/// The request blocks that move the network away from the state whose
/// temperatures are found, or that settle something of their own.
const ANOTHER_STATE: [&str; 10] = [
    "regulation",
    "shaft_loads",
    "voltage_hold",
    "load_share",
    "motor_start",
    "continuation",
    "steady_states",
    "stall",
    "islands",
    "harmonics",
];

/// The parsed block.
pub(super) struct Thermal {
    installations: Vec<Installation>,
    controls: ElectrothermalControls,
    stability: Option<stability::Asked>,
}

/// The block, when the request has one. `loads` is its `nonlinear` controls,
/// and `subtransient` tells whether it has a subtransient source.
pub(super) fn parse(
    root: &J,
    loads: Option<NonlinearControls>,
    subtransient: bool,
) -> Result<Option<Thermal>, Failure> {
    let Some(block) = root.get("thermal") else {
        return Ok(None);
    };
    let keys = [
        "enabled",
        "temperature_tolerance_k",
        "max_iterations",
        "damping",
        "cable",
        "air_properties",
        "installations",
        "stability",
    ];
    object(block, &keys, "thermal")?;
    if !matches!(field(block, "enabled", "thermal")?, J::Bool(true)) {
        return Err(bad(
            "thermal.enabled must be true; a request without conductor temperatures leaves the block out",
        ));
    }
    if let Some(name) = ANOTHER_STATE.iter().find(|name| root.get(name).is_some()) {
        return Err(refused(
            "acnet.unsupported",
            format!(
                "thermal with {name}: the conductor temperatures are of the one steady state the request declares, and would have to be found again at each of its states"
            ),
        ));
    }
    if subtransient {
        return Err(refused(
            "acnet.unsupported",
            "thermal with a subtransient_source: its voltage is not known before the temperatures are found",
        ));
    }
    let cable = field(block, "cable", "thermal")?;
    object(
        cable,
        &[
            "temperature_tolerance_k",
            "max_solves",
            "temperature_range_k",
        ],
        "thermal.cable",
    )?;
    let controls = ElectrothermalControls {
        temperature_tolerance_k: number(block, "temperature_tolerance_k", "thermal")?,
        max_iterations: count(block, "max_iterations", "thermal")?,
        damping: number(block, "damping", "thermal")?,
        cable: CableControls {
            temperature_tolerance_k: number(cable, "temperature_tolerance_k", "thermal.cable")?,
            max_solves: count(cable, "max_solves", "thermal.cable")?,
            temperature_range_k: numbers(cable, "temperature_range_k", "thermal.cable")?,
        },
        loads,
    };
    // Cables in insulation meet no air of their own, so a request with no others
    // may leave the table out.
    let places = items(block, "installations", "thermal")?;
    let buried = |place: &J| place.get("insulation").is_some();
    let air = if block.get("air_properties").is_none() && places.iter().all(buried) {
        None
    } else {
        Some(air_table(block)?)
    };
    let installations = places
        .iter()
        .enumerate()
        .map(|(i, value)| {
            let path = format!("thermal.installations[{i}]");
            match &air {
                Some(air) if !buried(value) => installation(value, &path, air),
                _ => insulation::installation(value, &path),
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    let stability = block
        .get("stability")
        .map(|asked| stability::parse(asked, &installations))
        .transpose()?;
    Ok(Some(Thermal {
        installations,
        controls,
        stability,
    }))
}

fn items<'a>(value: &'a J, key: &str, path: &str) -> Result<&'a [J], Failure> {
    field(value, key, path)?
        .as_array()
        .ok_or_else(|| bad(format!("{path}.{key} must be an array")))
}

/// Exactly `N` numbers.
fn numbers<const N: usize>(value: &J, key: &str, path: &str) -> Result<[f64; N], Failure> {
    tuple(field(value, key, path)?, &format!("{path}.{key}"))
}

fn tuple<const N: usize>(value: &J, path: &str) -> Result<[f64; N], Failure> {
    let wrong = || bad(format!("{path} must be an array of {N} numbers"));
    let entries = value.as_array().ok_or_else(wrong)?;
    let read: Option<Vec<f64>> = entries.iter().map(J::as_f64).collect();
    read.and_then(|v| v.try_into().ok()).ok_or_else(wrong)
}

/// A number, or none where the request leaves it out.
fn stated(value: &J, key: &str, path: &str) -> Result<Option<f64>, Failure> {
    match value.get(key) {
        None => Ok(None),
        Some(_) => number(value, key, path).map(Some),
    }
}

/// The air's properties, which every installation shares.
fn air_table(block: &J) -> Result<AirTable, Failure> {
    let points = items(block, "air_properties", "thermal")?
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let path = format!("thermal.air_properties[{i}]");
            object(
                row,
                &[
                    "temperature_k",
                    "conductivity_w_m_k",
                    "kinematic_viscosity_m2_s",
                    "thermal_diffusivity_m2_s",
                ],
                &path,
            )?;
            Ok(AirPoint {
                temperature_k: number(row, "temperature_k", &path)?,
                conductivity_w_m_k: number(row, "conductivity_w_m_k", &path)?,
                kinematic_viscosity_m2_s: number(row, "kinematic_viscosity_m2_s", &path)?,
                thermal_diffusivity_m2_s: number(row, "thermal_diffusivity_m2_s", &path)?,
            })
        })
        .collect::<Result<_, Failure>>()?;
    AirTable::new(points).map_err(|e| cable_failure(&e, "thermal.air_properties"))
}

fn installation(value: &J, path: &str, air: &AirTable) -> Result<Installation, Failure> {
    let keys = [
        "id",
        "air_k",
        "gravity_m_s2",
        "exposure",
        "emissivity",
        "raceway",
        "uncertainty",
        "cables",
    ];
    object(value, &keys, path)?;
    let (cables, runs) = items(value, "cables", path)?
        .iter()
        .enumerate()
        .map(|(i, cable)| round_cable(cable, &format!("{path}.cables[{i}]")))
        .collect::<Result<(Vec<_>, Vec<_>), _>>()?;
    Ok(Installation {
        id: string(value, "id", path)?,
        cables: Cables::Air {
            problem: CableProblem {
                cables,
                raceway: value
                    .get("raceway")
                    .map(|r| raceway(r, &format!("{path}.raceway")))
                    .transpose()?,
                emissivity: number(value, "emissivity", path)?,
                surroundings: CableSurroundings {
                    properties: air.clone(),
                    air_k: number(value, "air_k", path)?,
                    gravity_m_s2: number(value, "gravity_m_s2", path)?,
                    exposure: exposure(
                        field(value, "exposure", path)?,
                        &format!("{path}.exposure"),
                    )?,
                },
            },
            uncertainty: uncertainty(
                field(value, "uncertainty", path)?,
                &format!("{path}.uncertainty"),
            )?,
        },
        runs,
    })
}

fn exposure(value: &J, path: &str) -> Result<Exposure, Failure> {
    match string(value, "kind", path)?.as_str() {
        "enclosed" => {
            object(value, &["kind", "surroundings_k"], path)?;
            Ok(Exposure::Enclosed {
                surroundings_k: number(value, "surroundings_k", path)?,
            })
        }
        "rooftop" => {
            let keys = [
                "kind",
                "sky_k",
                "roof_k",
                "sky_view",
                "irradiance_w_m2",
                "absorptivity",
                "wind",
            ];
            object(value, &keys, path)?;
            let wind = value
                .get("wind")
                .map(|wind| {
                    let path = format!("{path}.wind");
                    let keys = [
                        "speed_m_s",
                        "height_m",
                        "surface_height_m",
                        "height_factor",
                        "least_m_s",
                    ];
                    object(wind, &keys, &path)?;
                    Ok::<_, Failure>(RooftopWind {
                        speed_m_s: number(wind, "speed_m_s", &path)?,
                        height_m: number(wind, "height_m", &path)?,
                        surface_height_m: number(wind, "surface_height_m", &path)?,
                        height_factor: number(wind, "height_factor", &path)?,
                        least_m_s: stated(wind, "least_m_s", &path)?,
                    })
                })
                .transpose()?;
            Ok(Exposure::Rooftop(Rooftop {
                sky_k: number(value, "sky_k", path)?,
                roof_k: number(value, "roof_k", path)?,
                sky_view: number(value, "sky_view", path)?,
                irradiance_w_m2: number(value, "irradiance_w_m2", path)?,
                absorptivity: number(value, "absorptivity", path)?,
                wind,
            }))
        }
        other => Err(bad(format!(
            "{path}.kind {other:?} is not \"enclosed\" or \"rooftop\""
        ))),
    }
}

/// Every row is optional here: the solver names the ones it misses.
fn uncertainty(value: &J, path: &str) -> Result<CableUncertainty, Failure> {
    let keys = [
        "air_properties_rel",
        "emissivity_abs",
        "conductivity_rel",
        "resistance_rel",
        "dimension_rel",
        "interior_rel",
        "absorptivity_abs",
        "irradiance_rel",
        "wind_rel",
    ];
    object(value, &keys, path)?;
    let row = |key: &str| stated(value, key, path);
    Ok(CableUncertainty {
        air_properties_rel: row("air_properties_rel")?,
        emissivity_abs: row("emissivity_abs")?,
        conductivity_rel: row("conductivity_rel")?,
        resistance_rel: row("resistance_rel")?,
        dimension_rel: row("dimension_rel")?,
        interior_rel: row("interior_rel")?,
        absorptivity_abs: row("absorptivity_abs")?,
        irradiance_rel: row("irradiance_rel")?,
        wind_rel: row("wind_rel")?,
    })
}

fn raceway(value: &J, path: &str) -> Result<Raceway, Failure> {
    let keys = [
        "inner_diameter_m",
        "wall",
        "cable_to_air",
        "air_to_wall",
        "shared_diameter_m",
    ];
    object(value, &keys, path)?;
    let gap = |key: &str| {
        let gap = field(value, key, path)?;
        let path = format!("{path}.{key}");
        object(
            gap,
            &["a_k_m_per_w", "b_per_m", "c_per_m_k", "reference_k"],
            &path,
        )?;
        Ok::<_, Failure>(AirGapLaw {
            a_k_m_per_w: number(gap, "a_k_m_per_w", &path)?,
            b_per_m: number(gap, "b_per_m", &path)?,
            c_per_m_k: number(gap, "c_per_m_k", &path)?,
            reference_k: number(gap, "reference_k", &path)?,
        })
    };
    Ok(Raceway {
        inner_diameter_m: number(value, "inner_diameter_m", path)?,
        wall: layers(value, "wall", path)?,
        cable_to_air: gap("cable_to_air")?,
        air_to_wall: gap("air_to_wall")?,
        shared_diameter_m: number(value, "shared_diameter_m", path)?,
    })
}

fn layers(value: &J, key: &str, path: &str) -> Result<Vec<CableLayer>, Failure> {
    items(value, key, path)?
        .iter()
        .enumerate()
        .map(|(i, layer)| {
            let path = format!("{path}.{key}[{i}]");
            object(layer, &["name", "thickness_m", "conductivity_w_m_k"], &path)?;
            Ok(CableLayer {
                name: string(layer, "name", &path)?,
                thickness_m: number(layer, "thickness_m", &path)?,
                conductivity: conductivity(layer, "conductivity_w_m_k", &path)?,
            })
        })
        .collect()
}

/// One value, or `[temperature_k, value]` points.
fn conductivity(value: &J, key: &str, path: &str) -> Result<ConductivityTable, Failure> {
    let at = format!("{path}.{key}");
    match field(value, key, path)? {
        J::Array(_) => ConductivityTable::declared_curve(points(value, key, path)?),
        _ => ConductivityTable::declared(number(value, key, path)?),
    }
    .map_err(|e| bad(format!("{at}: {e}")))
}

fn points(value: &J, key: &str, path: &str) -> Result<Vec<(f64, f64)>, Failure> {
    items(value, key, path)?
        .iter()
        .enumerate()
        .map(|(i, point)| tuple(point, &format!("{path}.{key}[{i}]")).map(|[t, v]| (t, v)))
        .collect()
}

fn round_cable(value: &J, path: &str) -> Result<(RoundCable, ConductorRun), Failure> {
    let keys = [
        "id",
        "element",
        "conductor",
        "length_m",
        "conductor_diameter_m",
        "conductor_conductivity_w_m_k",
        "layers",
        "resistance_ohm_per_m",
        "added_w_per_m",
    ];
    object(value, &keys, path)?;
    let cable = RoundCable {
        id: string(value, "id", path)?,
        conductor_diameter_m: number(value, "conductor_diameter_m", path)?,
        conductor_conductivity: conductivity(value, "conductor_conductivity_w_m_k", path)?,
        layers: layers(value, "layers", path)?,
        heat: ConductorHeat {
            current_a: 0.0,
            resistance: points(value, "resistance_ohm_per_m", path)?,
            added_w_per_m: number(value, "added_w_per_m", path)?,
        },
    };
    let run = ConductorRun {
        element: string(value, "element", path)?,
        conductor: count(value, "conductor", path)?,
        length_m: number(value, "length_m", path)?,
    };
    Ok((cable, run))
}

/// The network at its conductors' temperatures, and the receipt's `thermal`
/// object followed by a comma.
#[allow(clippy::result_large_err)] // The solver's own error, met once on a refusal path.
pub(super) fn settle(
    spec: &NetworkSpec,
    thermal: &Thermal,
) -> Result<(NetworkSpec, String), Refusal> {
    // The question first: where it finds no operating point, or the iteration
    // does not settle at the one it finds, the refusal says what it found.
    let answer = match &thermal.stability {
        Some(asked) => Some(asked.answer(spec, thermal)?),
        None => None,
    };
    let report = in_cx(|cx| {
        fs_acnet_thermal::solve_electrothermal(spec, &thermal.installations, &thermal.controls, cx)
    })
    .map_err(|e| {
        let mut refusal = refusal(&e);
        if let Some(answer) = &answer {
            refusal.fields.push_str(&answer.fields);
        }
        refusal
    })?;
    if let Some(answer) = &answer {
        answer.is_of(&report.estimate)?;
    }
    let answered = answer.map(|answer| answer.fields).unwrap_or_default();
    let fields = render(&report, thermal, &answered)?;
    Ok((report.estimate.spec, fields))
}

fn refusal(e: &ElectrothermalError) -> Refusal {
    let because = |code: &str, fields: String| Refusal {
        failure: refused(code, e.to_string()),
        fields,
    };
    // No finite number, no JSON number.
    let shown = |x: f64| num(x, "thermal").unwrap_or_else(|_| "null".to_string());
    match e {
        ElectrothermalError::Cancelled => cancelled(),
        ElectrothermalError::Network(source) => Refusal {
            failure: solve_failure(source, Some("thermal")),
            fields: nonlinear::refusal_fields(source),
        },
        ElectrothermalError::Invalid { .. } => because("acnet.bad_thermal_request", String::new()),
        ElectrothermalError::CurrentNotComputed { element } => because(
            "acnet.thermal_current_not_computed",
            format!(",\"thermal_current_not_computed\":{}", quote(element)),
        ),
        ElectrothermalError::OutsideResistance {
            installation,
            cable,
            temperature_k,
        } => because(
            "acnet.thermal_table_range",
            format!(
                ",\"thermal_table_range\":{{\"installation\":{},\"quantity\":\"conductor resistance\",\"id\":{},\"temperature_k\":{},\"iterate\":true}}",
                quote(installation),
                quote(cable),
                shown(*temperature_k)
            ),
        ),
        ElectrothermalError::NumericalNonconvergence {
            iterations,
            last_change_k,
        } => because(
            "acnet.numerical_nonconvergence",
            format!(
                ",\"numerical_nonconvergence\":{{\"iterations\":{iterations},\"last_change_k\":{}}}",
                shown(*last_change_k)
            ),
        ),
        ElectrothermalError::Cable {
            installation,
            source,
        } => match source {
            CableError::Cancelled => cancelled(),
            CableError::OutsideRange {
                quantity,
                id,
                temperature_k,
                range_k: [low, high],
            } => because(
                "acnet.thermal_table_range",
                format!(
                    ",\"thermal_table_range\":{{\"installation\":{},\"quantity\":{},\"id\":{},\"temperature_k\":{},\"range_k\":[{},{}]}}",
                    quote(installation),
                    quote(quantity),
                    quote(id),
                    shown(*temperature_k),
                    shown(*low),
                    shown(*high)
                ),
            ),
            CableError::MissingInput { name } => because(
                "acnet.missing_input",
                format!(
                    ",\"missing_input\":{{\"installation\":{},\"input\":{}}}",
                    quote(installation),
                    quote(name)
                ),
            ),
            source => because(cable_code(source), String::new()),
        },
        ElectrothermalError::Section {
            installation,
            source,
        } => insulation::refusal(installation, source, e.to_string()),
    }
}

fn cancelled() -> Refusal {
    solve_failure(&AcNetError::Cancelled, None).into()
}

fn cable_code(e: &CableError) -> &'static str {
    match e {
        CableError::Invalid { .. } => "acnet.bad_thermal_request",
        CableError::MissingInput { .. } => "acnet.missing_input",
        CableError::OutsideRange { .. } => "acnet.thermal_table_range",
        CableError::NotConverged { .. } => "acnet.numerical_nonconvergence",
        CableError::Film(_) => "acnet.thermal_film_refused",
        CableError::Conduction { .. } => "acnet.thermal_conduction_refused",
        CableError::Cancelled => "acnet.cancelled",
    }
}

fn cable_failure(e: &CableError, path: &str) -> Failure {
    Failure {
        exit_code: exit::REFUSED,
        code: cable_code(e).into(),
        message: format!("{path}: {e}"),
    }
}

/// `answered` is the stability question's own member, after a comma, or empty.
fn render(
    report: &ElectrothermalReport,
    thermal: &Thermal,
    answered: &str,
) -> Result<String, Failure> {
    let c = &thermal.controls;
    let gain = match &report.gain {
        None => "null".to_string(),
        Some(gain) => format!(
            "{{\"spectral_radius\":{},\"power_iterations\":{},\"settled\":{}}}",
            num(
                gain.spectral_radius,
                "thermal.iteration_gain.spectral_radius"
            )?,
            gain.power_iterations,
            gain.settled
        ),
    };
    let bases = report
        .bases
        .iter()
        .enumerate()
        .map(|(i, basis)| self::basis(basis, &format!("thermal.bases[{i}]")))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(format!(
        "\"thermal\":{{\"estimate\":{},\"upper\":{},\"bases\":[{}],\"iteration_gain\":{gain},\"controls\":{{\"temperature_tolerance_k\":{},\"max_iterations\":{},\"damping\":{},\"cable\":{{\"temperature_tolerance_k\":{},\"max_solves\":{},\"temperature_range_k\":[{},{}]}}}},\"no_claim\":{}{}}},",
        state(&report.estimate, thermal, "thermal.estimate")?,
        state(&report.upper, thermal, "thermal.upper")?,
        bases.join(","),
        num(c.temperature_tolerance_k, "thermal.controls")?,
        c.max_iterations,
        num(c.damping, "thermal.controls")?,
        num(c.cable.temperature_tolerance_k, "thermal.controls")?,
        c.cable.max_solves,
        num(c.cable.temperature_range_k[0], "thermal.controls")?,
        num(c.cable.temperature_range_k[1], "thermal.controls")?,
        quote(report.no_claim),
        answered,
    ))
}

fn state(state: &ElectrothermalState, thermal: &Thermal, path: &str) -> Result<String, Failure> {
    let conductors = state
        .conductors
        .iter()
        .enumerate()
        .map(|(i, c)| conductor(c, &format!("{path}.conductors[{i}]")))
        .collect::<Result<Vec<_>, _>>()?;
    let installations = thermal
        .installations
        .iter()
        .zip(&state.installations)
        .enumerate()
        .map(|(i, (at, temperatures))| {
            let path = format!("{path}.installations[{i}]");
            match temperatures {
                Temperatures::Air(cables) => installed(&at.id, cables, &path),
                Temperatures::Insulation(sections) => {
                    insulation::installed(&at.id, sections, &path)
                }
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(format!(
        "{{\"conductors\":[{}],\"installations\":[{}],\"iterations\":{},\"remaining_change_k\":{}}}",
        conductors.join(","),
        installations.join(","),
        state.iterations,
        num(
            state.remaining_change_k,
            &format!("{path}.remaining_change_k")
        )?
    ))
}

fn conductor(c: &ConductorState, path: &str) -> Result<String, Failure> {
    Ok(format!(
        "{{\"installation\":{},\"cable\":{},\"element\":{},\"conductor\":{},\"temperature_k\":{},\"current_a\":{},\"resistance_ohm\":{}}}",
        quote(&c.installation),
        quote(&c.cable),
        quote(&c.element),
        c.conductor,
        num(c.temperature_k, &format!("{path}.temperature_k"))?,
        num(c.current_a, &format!("{path}.current_a"))?,
        num(c.resistance_ohm, &format!("{path}.resistance_ohm"))?,
    ))
}

fn installed(id: &str, t: &CableTemperatures, path: &str) -> Result<String, Failure> {
    let raceway = match &t.raceway {
        None => String::new(),
        Some(raceway) => format!(
            ",\"interior_air_k\":{},\"inner_wall_k\":{}",
            num(raceway.air_k, &format!("{path}.interior_air_k"))?,
            num(raceway.inner_wall_k, &format!("{path}.inner_wall_k"))?
        ),
    };
    Ok(format!(
        "{{\"id\":{},\"outer_surface_k\":{},\"heat_w_per_m\":{},\"heat_balance_w_per_m\":{}{raceway}}}",
        quote(id),
        num(t.outer_surface_k, &format!("{path}.outer_surface_k"))?,
        num(t.heat_w_per_m, &format!("{path}.heat_w_per_m"))?,
        num(
            t.heat_balance_w_per_m,
            &format!("{path}.heat_balance_w_per_m")
        )?,
    ))
}

fn basis(basis: &InstallationBasis, path: &str) -> Result<String, Failure> {
    let (film, film_uncertainty, u) = match &basis.model {
        ModelBasis::Air {
            film,
            film_uncertainty,
            uncertainty,
        } => (film, film_uncertainty, uncertainty),
        ModelBasis::Insulation { uncertainty } => {
            return insulation::basis(&basis.id, uncertainty, path);
        }
    };
    let film = match film {
        None => "null".to_string(),
        Some(film) => {
            let (driver, name, value) = match film.driver {
                FilmDriver::Buoyancy { rayleigh } => ("buoyancy", "rayleigh", rayleigh),
                FilmDriver::Wind { reynolds } => ("wind", "reynolds", reynolds),
            };
            format!(
                "{{\"coefficient_w_m2_k\":{},\"driver\":\"{driver}\",\"{name}\":{},\"film_k\":{}}}",
                num(
                    film.coefficient_w_m2_k,
                    &format!("{path}.film.coefficient_w_m2_k")
                )?,
                num(value, &format!("{path}.film.{name}"))?,
                num(film.film_k, &format!("{path}.film.film_k"))?
            )
        }
    };
    let correlations = film_uncertainty
        .iter()
        .map(|row| {
            let basis = match row.basis {
                DiscrepancyBasis::AnalyticIdealLimit => "analytic_ideal_limit",
                DiscrepancyBasis::EngineeringAllowance => "engineering_allowance",
                DiscrepancyBasis::MeasuredLevelBCrossCode => "measured_cross_code",
            };
            Ok(format!(
                "{{\"card\":{},\"discrepancy_rel\":{},\"basis\":\"{basis}\"}}",
                quote(row.card),
                num(row.discrepancy_rel, &format!("{path}.film_uncertainty"))?
            ))
        })
        .collect::<Result<Vec<_>, Failure>>()?;
    let rows = [
        ("air_properties_rel", u.air_properties_rel),
        ("emissivity_abs", u.emissivity_abs),
        ("conductivity_rel", u.conductivity_rel),
        ("resistance_rel", u.resistance_rel),
        ("dimension_rel", u.dimension_rel),
        ("interior_rel", u.interior_rel),
        ("absorptivity_abs", u.absorptivity_abs),
        ("irradiance_rel", u.irradiance_rel),
        ("wind_rel", u.wind_rel),
    ]
    .into_iter()
    .filter_map(|(name, value)| value.map(|v| (name, v)))
    .map(|(name, v)| {
        Ok(format!(
            "\"{name}\":{}",
            num(v, &format!("{path}.uncertainty.{name}"))?
        ))
    })
    .collect::<Result<Vec<_>, Failure>>()?;
    Ok(format!(
        "{{\"id\":{},\"film\":{film},\"film_uncertainty\":[{}],\"uncertainty\":{{{}}}}}",
        quote(&basis.id),
        correlations.join(","),
        rows.join(",")
    ))
}
