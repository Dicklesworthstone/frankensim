//! Installations of `thermal` whose cables lie in a layer of insulation: read
//! into the cross-section fs-convection solves, and written back.

use fs_acnet_thermal::{Cables, ConductorRun, Installation, PartConductor};
use fs_conduction::ConductionError;
use fs_convection::cable::ConductorHeat;
use fs_convection::cable_section::{
    FlatCable, SECTION_NO_CLAIM, SectionControls, SectionError, SectionFace, SectionPart,
    SectionProblem, SectionReport, SectionShape, SectionUncertainty,
};

use super::{Refusal, cancelled, stated};
use super::{conductivity, items, numbers, points};
use crate::acnet_command::nonlinear::{count, number};
use crate::acnet_command::{Failure, bad, field, num, object, quote, refused, string};
use crate::exit;
use crate::json_read::JsonValue as J;

/// Read an installation that has an `insulation` layer.
pub(super) fn installation(value: &J, path: &str) -> Result<Installation, Failure> {
    let keys = [
        "id",
        "insulation",
        "flat_cables",
        "parts",
        "conductors",
        "mesh",
        "uncertainty",
    ];
    object(value, &keys, path)?;
    let at = format!("{path}.insulation");
    let layer = field(value, "insulation", path)?;
    let keys = [
        "depth_m",
        "conductivity_w_m_k",
        "margin_m",
        "lower",
        "upper",
    ];
    object(layer, &keys, &at)?;
    let mut parts = Vec::new();
    for (i, cable) in listed(value, "flat_cables", path)?.iter().enumerate() {
        parts.extend(flat_cable(cable, &format!("{path}.flat_cables[{i}]"))?);
    }
    for (i, one) in listed(value, "parts", path)?.iter().enumerate() {
        parts.push(part(one, &format!("{path}.parts[{i}]"))?);
    }
    let (conductors, runs) = items(value, "conductors", path)?
        .iter()
        .enumerate()
        .map(|(i, one)| conductor(one, &format!("{path}.conductors[{i}]")))
        .collect::<Result<(Vec<_>, Vec<_>), _>>()?;
    Ok(Installation {
        id: string(value, "id", path)?,
        cables: Cables::Insulation {
            problem: SectionProblem {
                depth_m: number(layer, "depth_m", &at)?,
                insulation: conductivity(layer, "conductivity_w_m_k", &at)?,
                lower: face(layer, "lower", &at)?,
                upper: face(layer, "upper", &at)?,
                margin_m: number(layer, "margin_m", &at)?,
                parts,
            },
            controls: mesh(value, path)?,
            conductors,
            uncertainty: uncertainty(value, path)?,
        },
        runs,
    })
}

/// An array that may be left out.
fn listed<'a>(value: &'a J, key: &str, path: &str) -> Result<&'a [J], Failure> {
    match value.get(key) {
        None => Ok(&[]),
        Some(_) => items(value, key, path),
    }
}

fn face(layer: &J, key: &str, path: &str) -> Result<SectionFace, Failure> {
    let value = field(layer, key, path)?;
    let path = format!("{path}.{key}");
    object(value, &["ambient_k", "coefficient_w_m2_k"], &path)?;
    Ok(SectionFace {
        ambient_k: number(value, "ambient_k", &path)?,
        coefficient_w_m2_k: number(value, "coefficient_w_m2_k", &path)?,
    })
}

fn mesh(value: &J, path: &str) -> Result<SectionControls, Failure> {
    let mesh = field(value, "mesh", path)?;
    let path = format!("{path}.mesh");
    object(mesh, &["chords", "refinements", "max_vertices"], &path)?;
    Ok(SectionControls {
        chords: count(mesh, "chords", &path)?,
        refinements: count(mesh, "refinements", &path)?,
        max_vertices: count(mesh, "max_vertices", &path)?,
    })
}

/// Every row is optional here: the solver names the ones it misses.
fn uncertainty(value: &J, path: &str) -> Result<SectionUncertainty, Failure> {
    let rows = field(value, "uncertainty", path)?;
    let path = format!("{path}.uncertainty");
    object(
        rows,
        &["conductivity_rel", "film_rel", "resistance_rel"],
        &path,
    )?;
    Ok(SectionUncertainty {
        conductivity_rel: stated(rows, "conductivity_rel", &path)?,
        film_rel: stated(rows, "film_rel", &path)?,
        resistance_rel: stated(rows, "resistance_rel", &path)?,
    })
}

fn flat_cable(value: &J, path: &str) -> Result<Vec<SectionPart>, Failure> {
    let keys = [
        "id",
        "centre_m",
        "turned_rad",
        "width_m",
        "height_m",
        "jacket_m",
        "conductor_diameter_m",
        "insulation_m",
        "bare_diameter_m",
        "separator_m",
        "clearance_m",
        "conductivity_w_m_k",
    ];
    object(value, &keys, path)?;
    let materials = field(value, "conductivity_w_m_k", path)?;
    let at = format!("{path}.conductivity_w_m_k");
    let keys = ["conductor", "insulation", "separator", "jacket", "filler"];
    object(materials, &keys, &at)?;
    let of = |key: &str| conductivity(materials, key, &at);
    let size = |key: &str| number(value, key, path);
    let cable = FlatCable {
        id: string(value, "id", path)?,
        width_m: size("width_m")?,
        height_m: size("height_m")?,
        jacket_m: size("jacket_m")?,
        conductor_diameter_m: size("conductor_diameter_m")?,
        insulation_m: size("insulation_m")?,
        bare_diameter_m: size("bare_diameter_m")?,
        separator_m: size("separator_m")?,
        clearance_m: size("clearance_m")?,
        conductor: of("conductor")?,
        insulation: of("insulation")?,
        separator: of("separator")?,
        jacket: of("jacket")?,
        filler: of("filler")?,
    };
    cable
        .parts(
            numbers(value, "centre_m", path)?,
            number(value, "turned_rad", path)?,
        )
        .map_err(|e| Failure {
            exit_code: exit::REFUSED,
            code: code(&e).into(),
            message: format!("{path}: {e}"),
        })
}

/// A part of one's own: `round` or `flat`.
fn part(value: &J, path: &str) -> Result<SectionPart, Failure> {
    object(
        value,
        &["name", "conductivity_w_m_k", "round", "flat"],
        path,
    )?;
    let shape = match (value.get("round"), value.get("flat")) {
        (Some(round), None) => {
            let path = format!("{path}.round");
            object(round, &["centre_m", "diameter_m"], &path)?;
            SectionShape::Round {
                centre_m: numbers(round, "centre_m", &path)?,
                diameter_m: number(round, "diameter_m", &path)?,
            }
        }
        (None, Some(flat)) => {
            let path = format!("{path}.flat");
            object(
                flat,
                &["centre_m", "width_m", "height_m", "turned_rad"],
                &path,
            )?;
            SectionShape::Flat {
                centre_m: numbers(flat, "centre_m", &path)?,
                width_m: number(flat, "width_m", &path)?,
                height_m: number(flat, "height_m", &path)?,
                turned_rad: number(flat, "turned_rad", &path)?,
            }
        }
        _ => return Err(bad(format!("{path} takes one of round and flat"))),
    };
    Ok(SectionPart {
        name: string(value, "name", path)?,
        shape,
        conductivity: conductivity(value, "conductivity_w_m_k", path)?,
    })
}

fn conductor(value: &J, path: &str) -> Result<(PartConductor, ConductorRun), Failure> {
    let keys = [
        "part",
        "element",
        "conductor",
        "length_m",
        "resistance_ohm_per_m",
        "added_w_per_m",
    ];
    object(value, &keys, path)?;
    let conductor = PartConductor {
        part: string(value, "part", path)?,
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
    Ok((conductor, run))
}

fn code(e: &SectionError) -> &'static str {
    match e {
        SectionError::Invalid { .. }
        | SectionError::TooClose { .. }
        | SectionError::OutsideLayer { .. }
        | SectionError::DoesNotFit { .. }
        | SectionError::NoSuchPart { .. } => "acnet.bad_thermal_request",
        SectionError::MissingInput { .. } => "acnet.missing_input",
        SectionError::Mesh(_) => "acnet.thermal_mesh_refused",
        SectionError::Conduction(ConductionError::OutsideTemperatureSpan { .. }) => {
            "acnet.thermal_table_range"
        }
        SectionError::Conduction(_) => "acnet.thermal_conduction_refused",
    }
}

/// The refusal of a section, with the fields an agent can act on.
pub(super) fn refusal(installation: &str, e: &SectionError, message: String) -> Refusal {
    if e.is_cancelled() {
        return cancelled();
    }
    // No finite number, no JSON number.
    let shown = |x: f64| num(x, "thermal").unwrap_or_else(|_| "null".to_string());
    let fields = match e {
        SectionError::MissingInput { name } => format!(
            ",\"missing_input\":{{\"installation\":{},\"input\":{}}}",
            quote(installation),
            quote(name)
        ),
        SectionError::Conduction(ConductionError::OutsideTemperatureSpan {
            temperature,
            low,
            high,
        }) => format!(
            ",\"thermal_table_range\":{{\"installation\":{},\"quantity\":\"thermal conductivity\",\"temperature_k\":{},\"range_k\":[{},{}]}}",
            quote(installation),
            shown(*temperature),
            shown(*low),
            shown(*high)
        ),
        _ => String::new(),
    };
    Refusal {
        failure: refused(code(e), message),
        fields,
    }
}

/// An installation's temperatures: one section at the stated values, and one for
/// each end of the uncertain inputs in the upper state.
pub(super) fn installed(
    id: &str,
    reports: &[SectionReport],
    path: &str,
) -> Result<String, Failure> {
    let sections = reports
        .iter()
        .enumerate()
        .map(|(i, report)| section(report, &format!("{path}.sections[{i}]")))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(format!(
        "{{\"id\":{},\"sections\":[{}]}}",
        quote(id),
        sections.join(",")
    ))
}

fn section(report: &SectionReport, path: &str) -> Result<String, Failure> {
    let parts = report
        .parts
        .iter()
        .map(|part| {
            Ok(format!(
                "{{\"name\":{},\"hottest_k\":{},\"mean_k\":{},\"mesh_change_k\":{},\"heat_w_per_m\":{}}}",
                quote(&part.name),
                num(part.hottest_k, &format!("{path}.hottest_k"))?,
                num(part.mean_k, &format!("{path}.mean_k"))?,
                num(part.mesh_change_k, &format!("{path}.mesh_change_k"))?,
                num(part.heat_w_per_m, &format!("{path}.heat_w_per_m"))?,
            ))
        })
        .collect::<Result<Vec<_>, Failure>>()?;
    let vertices: Vec<String> = (report.meshes.iter())
        .map(|mesh| mesh.vertices.to_string())
        .collect();
    Ok(format!(
        "{{\"parts\":[{}],\"lower_w_per_m\":{},\"upper_w_per_m\":{},\"heat_balance_w_per_m\":{},\"mesh_vertices\":[{}]}}",
        parts.join(","),
        num(report.lower_w_per_m, &format!("{path}.lower_w_per_m"))?,
        num(report.upper_w_per_m, &format!("{path}.upper_w_per_m"))?,
        num(
            report.heat_balance_w_per_m,
            &format!("{path}.heat_balance_w_per_m")
        )?,
        vertices.join(",")
    ))
}

/// What the temperatures rest on. The films are the request's own.
pub(super) fn basis(id: &str, u: &SectionUncertainty, path: &str) -> Result<String, Failure> {
    let rows = [
        ("conductivity_rel", u.conductivity_rel),
        ("film_rel", u.film_rel),
        ("resistance_rel", u.resistance_rel),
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
        "{{\"id\":{},\"uncertainty\":{{{}}},\"no_claim\":{}}}",
        quote(id),
        rows.join(","),
        quote(SECTION_NO_CLAIM)
    ))
}
