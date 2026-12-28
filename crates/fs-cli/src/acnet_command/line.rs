//! The `line` and `remote_return` element kinds of `frankensim acnet` (FS-K3,
//! FE bead B-W1-LINE-01).
//!
//! A `line` is one straight bundle segment. Each conductor names an admitted
//! material card by its content hash, plus the complete material state at
//! which its resistivity is resolved. Resolution goes through fs-material's
//! conductor owner, which admits exactly one claim. The `k x k` impedance is
//! fs-acnet's `segment_impedance`. This module parses requests, resolves
//! cards and renders the report.
//!
//! A `remote_return` is a declared return outside the bundle, stamped as
//! fs-acnet's labelled resistive bound. Its geometry must be declared, even
//! though the bound does not use it.
//!
//! These are refused as `acnet.unsupported_configuration`, never
//! approximated:
//! - a magnetic raceway (B-W2-LINE-MAG);
//! - a metallic raceway as a tubular conductor;
//! - conductors random in conduit (FS-K24);
//! - a remote return without geometry;
//! - fs-acnet's own geometry refusals.
//!
//! A resistivity outside its card's span is refused as
//! `acnet.line_material_out_of_domain`.

use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs::File;
use std::io::Read as _;
use std::path::Path;

use super::{Failure, bad, complex_array, field, num, object, quote, refused, string, strings};
use crate::cards::{CardPackKind, CardPackSet, MAX_CARD_PACK_BYTES, RawCardPack};
use crate::exit;
use crate::json_read::JsonValue as J;
use crate::material_state_input::{coordinates, require_mentioned};
use fs_acnet::line::{
    BundleConductor, GmdValidity, Label, LineError, ProximityModel, SegmentImpedance, Stranding,
    cradled_positions, flat_positions, remote_return_bound, segment_impedance_with, touching_pitch,
    triplexed_positions,
};
use fs_acnet::{AcNetError, Element, ElementCurrents, ElementKind, NetworkReport};
use fs_blake3::ContentHash;
use fs_matdb::{MatDbError, QueryPoint};
use fs_material::conductor::{ConductorError, resolve_conductor_state};
use fs_material::state_point::{MaterialPropertySelection, MaterialStatePointError};
use fs_math::c64::C64;
use fs_project::CardLibrary;

const LINE_NO_CLAIM: &str = "FS-K3 nonmagnetic series impedance of one straight bundle segment: partial self and mutual inductances with every co-routed conductor explicit, and the Bessel skin effect for solid conductors (stranded conductors: the caller's GMR self term and the equal-area skin resistance). Each resistivity is resolved from the named card at that conductor's stated state. Proximity effect, coupling to other segments, magnetic or metallic raceways and lay are not modelled. Not a code, listing or table finding.";

const LINE_PROXIMITY_NO_CLAIM: &str = "FS-K3 nonmagnetic series impedance of one straight bundle segment: partial self and mutual inductances with every co-routed conductor explicit, and the Bessel skin effect for solid conductors (stranded conductors: the caller's GMR self term and the equal-area skin resistance). Each resistivity is resolved from the named card at that conductor's stated state. The proximity effect is that of straight, parallel, round conductors, a stranded one taken as one round conductor of its outer radius and DC resistance. Coupling to other segments, magnetic or metallic raceways and lay are not modelled. Not a code, listing or table finding.";

const REMOTE_NO_CLAIM: &str = "A declared return outside the bundle, stamped as its resistance with zero mutual coupling. Its declared geometry is echoed, not used. Any check that needs the return's inductive split is unsupported until B-W2-LINE-REMOTE.";

/// The admitted `--materials` packs and their card library.
pub(super) struct Cards {
    set: CardPackSet,
    library: CardLibrary,
}

impl Cards {
    /// Read and admit each `--materials` pack: canonical decoding, set
    /// canonicality and the read caps of [`CardPackSet`].
    pub(super) fn admit(paths: &[OsString]) -> Result<Cards, Failure> {
        let mut raw = Vec::with_capacity(paths.len());
        for path in paths {
            let path = Path::new(path);
            let mut bytes = Vec::new();
            File::open(path)
                .and_then(|f| f.take(MAX_CARD_PACK_BYTES + 1).read_to_end(&mut bytes))
                .map_err(|e| bad(format!("--materials {}: {e}", path.display())))?;
            raw.push(RawCardPack {
                kind: CardPackKind::Material,
                source: path.display().to_string(),
                bytes,
                expect: None,
            });
        }
        let set = CardPackSet::admit(raw).map_err(|r| Failure {
            exit_code: exit::INPUT,
            code: "acnet.materials".into(),
            message: format!("{}: {}; {}", r.code, r.what, r.fix),
        })?;
        let library = set.library();
        Ok(Cards { set, library })
    }
}

/// How the cross-section positions were given.
enum Arrangement {
    Explicit,
    Flat {
        pitch_m: f64,
    },
    Triplexed {
        pitch_m: f64,
    },
    Cradled {
        pitch_m: f64,
        raceway_inner_diameter_m: f64,
    },
}

/// One conductor of a parsed segment, with its resolved resistivity.
struct Conductor {
    card: String,
    state: QueryPoint,
    resistivity_ohm_m: f64,
    position_m: [f64; 2],
    radius_m: f64,
}

struct Segment {
    id: String,
    length_m: f64,
    raceway: &'static str,
    arrangement: Arrangement,
    conductors: Vec<Conductor>,
    impedance: SegmentImpedance,
}

struct Remote {
    id: String,
    a: String,
    b: String,
    resistance_ohm: f64,
    path_length_m: f64,
    distance_from_bundle_m: f64,
    label: Label,
}

/// Every `line` and `remote_return` of one request, and the GMD tolerance.
#[derive(Default)]
pub(super) struct Lines {
    segments: Vec<Segment>,
    remotes: Vec<Remote>,
    tolerance: Option<f64>,
}

fn input(code: &str, message: impl Into<String>) -> Failure {
    Failure {
        exit_code: exit::INPUT,
        code: code.into(),
        message: message.into(),
    }
}

fn unsupported(subject: &str, what: &str, why: &str) -> Failure {
    refused(
        "acnet.unsupported_configuration",
        format!("{subject}: unsupported_configuration({what}): {why}"),
    )
}

fn line_failure(id: &str, error: &LineError) -> Failure {
    let message = format!("line {id}: {error}");
    match error {
        LineError::UnsupportedConfiguration { .. } | LineError::UnsupportedArrangement { .. } => {
            refused("acnet.unsupported_configuration", message)
        }
        LineError::SkinOutsideRange { .. }
        | LineError::ProximityOutsideRange { .. }
        | LineError::ProximityNotResolved { .. } => {
            refused("acnet.line_method_out_of_range", message)
        }
        _ => input("acnet.line_input", message),
    }
}

fn material_failure(id: &str, index: usize, card: &str, error: &ConductorError) -> Failure {
    let out_of_domain = matches!(
        error,
        ConductorError::MaterialState(MaterialStatePointError::Query {
            source: MatDbError::NoClaimInDomain { .. },
            ..
        })
    );
    refused(
        if out_of_domain {
            "acnet.line_material_out_of_domain"
        } else {
            "acnet.line_material"
        },
        format!("line {id} conductor {index}: card {card}: {error}"),
    )
}

fn number(value: &J, key: &str, path: &str) -> Result<f64, Failure> {
    field(value, key, path)?
        .as_f64()
        .ok_or_else(|| bad(format!("{path}.{key} must be a number")))
}

pub(super) fn positive(value: &J, key: &str, path: &str) -> Result<f64, Failure> {
    let v = number(value, key, path)?;
    if v.is_finite() && v > 0.0 {
        Ok(v)
    } else {
        Err(bad(format!("{path}.{key} must be a positive number")))
    }
}

fn position(value: &J, path: &str) -> Result<[f64; 2], Failure> {
    let pair = field(value, "position_m", path)?
        .as_array()
        .filter(|a| a.len() == 2)
        .ok_or_else(|| bad(format!("{path}.position_m must be [x, y]")))?;
    match (pair[0].as_f64(), pair[1].as_f64()) {
        (Some(x), Some(y)) => Ok([x, y]),
        _ => Err(bad(format!("{path}.position_m must be [x, y] numbers"))),
    }
}

/// An arrangement and the positions it places, `None` when explicit.
type Placement = (Arrangement, Option<Vec<[f64; 2]>>);

/// The cross-section positions of a helper arrangement, or `None` for
/// explicit positions.
fn arrangement(value: &J, id: &str, path: &str, radii: &[f64]) -> Result<Placement, Failure> {
    let path = format!("{path}.arrangement");
    let kind = string(value, "kind", &path)?;
    let allowed: &[&str] = match kind.as_str() {
        "explicit" => &["kind"],
        "flat" | "triplexed" => &["kind", "pitch_m", "insulation_thickness_m"],
        "cradled" => &[
            "kind",
            "pitch_m",
            "insulation_thickness_m",
            "raceway_inner_diameter_m",
        ],
        other => {
            return Err(bad(format!(
                "{path}.kind {other:?} is not explicit, flat, triplexed, cradled or random_in_conduit"
            )));
        }
    };
    object(value, allowed, &path)?;
    if kind == "explicit" {
        return Ok((Arrangement::Explicit, None));
    }
    let pitch_m = match (value.get("pitch_m"), value.get("insulation_thickness_m")) {
        (Some(_), None) => number(value, "pitch_m", &path)?,
        (None, Some(_)) => {
            let thickness = number(value, "insulation_thickness_m", &path)?;
            // The touching pitch needs one diameter for every conductor.
            if radii.iter().any(|r| r.to_bits() != radii[0].to_bits()) {
                return Err(bad(format!(
                    "{path}: insulation_thickness_m needs equal conductor radii; give pitch_m instead"
                )));
            }
            touching_pitch(2.0 * radii[0], thickness).map_err(|e| line_failure(id, &e))?
        }
        _ => {
            return Err(bad(format!(
                "{path}: give exactly one of pitch_m and insulation_thickness_m"
            )));
        }
    };
    if kind != "flat" && radii.len() != 3 {
        return Err(bad(format!(
            "{path}: a {kind} arrangement has 3 conductors, not {}",
            radii.len()
        )));
    }
    let placed = match kind.as_str() {
        "flat" => flat_positions(radii.len(), pitch_m).map(|p| (Arrangement::Flat { pitch_m }, p)),
        "triplexed" => {
            triplexed_positions(pitch_m).map(|p| (Arrangement::Triplexed { pitch_m }, p.to_vec()))
        }
        _ => {
            let diameter = number(value, "raceway_inner_diameter_m", &path)?;
            cradled_positions(pitch_m, diameter).map(|p| {
                (
                    Arrangement::Cradled {
                        pitch_m,
                        raceway_inner_diameter_m: diameter,
                    },
                    p.to_vec(),
                )
            })
        }
    }
    .map_err(|e| line_failure(id, &e))?;
    Ok((placed.0, Some(placed.1)))
}

/// A conductor as written: radius, explicit position, card, state and
/// stranding.
struct Written {
    radius_m: f64,
    position_m: Option<[f64; 2]>,
    card: String,
    state: QueryPoint,
    stranding: Option<Stranding>,
}

fn conductor(value: &J, path: &str, explicit: bool) -> Result<Written, Failure> {
    object(
        value,
        &["radius_m", "position_m", "material", "stranding"],
        path,
    )?;
    let position_m = match (explicit, value.get("position_m")) {
        (true, _) => Some(position(value, path)?),
        (false, None) => None,
        (false, Some(_)) => {
            return Err(bad(format!(
                "{path}.position_m is given, but the arrangement places the conductors"
            )));
        }
    };
    let material = field(value, "material", path)?;
    let material_path = format!("{path}.material");
    object(material, &["card", "state"], &material_path)?;
    let card = string(material, "card", &material_path)?;
    let card = ContentHash::from_hex(&card)
        .ok_or_else(|| {
            bad(format!(
                "{material_path}.card must be a 64-hex card content hash"
            ))
        })?
        .to_hex();
    let state = coordinates(material).map_err(|e| bad(format!("{material_path}.state: {e}")))?;
    let stranding = match value.get("stranding") {
        None => None,
        Some(s) => {
            let stranding_path = format!("{path}.stranding");
            object(s, &["area_eff_m2", "gmr_factor"], &stranding_path)?;
            Some(Stranding {
                area_eff_m2: number(s, "area_eff_m2", &stranding_path)?,
                gmr_factor: number(s, "gmr_factor", &stranding_path)?,
            })
        }
    };
    Ok(Written {
        radius_m: number(value, "radius_m", path)?,
        position_m,
        card,
        state,
        stranding,
    })
}

/// The admitted raceway: none or nonmetallic. Metallic raceways are refused.
fn raceway(value: &J, path: &str, subject: &str) -> Result<&'static str, Failure> {
    match string(value, "raceway", path)?.as_str() {
        "none" => Ok("none"),
        "nonmetallic" => Ok("nonmetallic"),
        "magnetic" => Err(unsupported(
            subject,
            "magnetic_raceway",
            "a magnetic raceway changes R and X and needs the fs-em adapter (B-W2-LINE-MAG)",
        )),
        "nonmagnetic_metallic" => Err(unsupported(
            subject,
            "metallic_raceway",
            "a metallic raceway carries current as a tubular conductor, which the round-conductor kernels do not represent",
        )),
        other => Err(bad(format!(
            "{path}.raceway {other:?} is not none, nonmetallic, nonmagnetic_metallic or magnetic"
        ))),
    }
}

/// The line's `proximity` model; without the field it is not modelled.
fn proximity(value: &J, path: &str) -> Result<ProximityModel, Failure> {
    if value.get("proximity").is_none() {
        return Ok(ProximityModel::NotModelled);
    }
    match string(value, "proximity", path)?.as_str() {
        "not_modelled" => Ok(ProximityModel::NotModelled),
        "multipole" => Ok(ProximityModel::Multipole),
        other => Err(bad(format!(
            "{path}.proximity {other:?} is not not_modelled or multipole"
        ))),
    }
}

/// Resolve each written conductor's resistivity from its card at its state,
/// and place it.
fn resolve(
    cards: &Cards,
    id: &str,
    written: Vec<Written>,
    placed: Option<&[[f64; 2]]>,
) -> Result<(Vec<BundleConductor>, Vec<Conductor>), Failure> {
    let mut conductors = Vec::with_capacity(written.len());
    let mut bundle = Vec::with_capacity(written.len());
    for (i, c) in written.into_iter().enumerate() {
        let position_m = match placed {
            Some(p) => p[i],
            None => c.position_m.unwrap_or_default(),
        };
        let card = cards.library.material(&c.card).ok_or_else(|| {
            input(
                "acnet.line_card_not_supplied",
                format!(
                    "line {id} conductor {i}: card {} is not among the --materials packs",
                    c.card
                ),
            )
        })?;
        require_mentioned(&c.state, card.claims()).map_err(|e| {
            input(
                "acnet.line_material_state",
                format!("line {id} conductor {i}: material.state: {e}"),
            )
        })?;
        let resistivity_ohm_m =
            resolve_conductor_state(card, &c.state, MaterialPropertySelection::SingleClaimOnly)
                .map_err(|e| material_failure(id, i, &c.card, &e))?
                .resistivity_ohm_m();
        bundle.push(BundleConductor {
            position_m,
            radius_m: c.radius_m,
            resistivity_ohm_m,
            stranding: c.stranding,
        });
        conductors.push(Conductor {
            card: c.card,
            state: c.state,
            resistivity_ohm_m,
            position_m,
            radius_m: c.radius_m,
        });
    }
    Ok((bundle, conductors))
}

/// Parse one `line` element, resolve its cards and build its coupled
/// `Series` stamp.
pub(super) fn parse_line(
    value: &J,
    index: usize,
    frequency_hz: f64,
    cards: &Cards,
    lines: &mut Lines,
) -> Result<Element, Failure> {
    let path = format!("elements[{index}]");
    object(
        value,
        &[
            "id",
            "kind",
            "from",
            "to",
            "length_m",
            "raceway",
            "arrangement",
            "conductors",
            "proximity",
        ],
        &path,
    )?;
    let id = string(value, "id", &path)?;
    let subject = format!("line {id}");
    let model = proximity(value, &path)?;
    let raceway = raceway(value, &path, &subject)?;
    let arrangement_value = field(value, "arrangement", &path)?;
    if arrangement_value.get("kind").and_then(J::as_str) == Some("random_in_conduit") {
        return Err(unsupported(
            &subject,
            "random_in_conduit",
            "conductors random in conduit need the stated-bounds admissible domain (FS-K24)",
        ));
    }
    let explicit = arrangement_value.get("kind").and_then(J::as_str) == Some("explicit");
    let written = field(value, "conductors", &path)?
        .as_array()
        .ok_or_else(|| bad(format!("{path}.conductors must be an array")))?
        .iter()
        .enumerate()
        .map(|(i, c)| conductor(c, &format!("{path}.conductors[{i}]"), explicit))
        .collect::<Result<Vec<_>, _>>()?;
    if written.is_empty() {
        return Err(bad(format!("{path}.conductors must not be empty")));
    }
    let radii: Vec<f64> = written.iter().map(|c| c.radius_m).collect();
    let (arrangement, placed) = arrangement(arrangement_value, &id, &path, &radii)?;
    let length_m = number(value, "length_m", &path)?;
    let (bundle, conductors) = resolve(cards, &id, written, placed.as_deref())?;
    let impedance = segment_impedance_with(&bundle, length_m, frequency_hz, model)
        .map_err(|e| line_failure(&id, &e))?;
    let element = impedance
        .series_element(
            &id,
            strings(value, "from", &path)?,
            strings(value, "to", &path)?,
        )
        .map_err(|e| line_failure(&id, &e))?;
    lines.segments.push(Segment {
        id,
        length_m,
        raceway,
        arrangement,
        conductors,
        impedance,
    });
    Ok(element)
}

impl Lines {
    /// Whether the request declares a `remote_return`.
    pub(super) fn has_remote_return(&self) -> bool {
        !self.remotes.is_empty()
    }
}

fn no_impedance_at(segment: &Segment) -> AcNetError {
    AcNetError::Unsupported {
        element: Some(segment.id.clone()),
        what: "a line's impedance at this harmonic's frequency",
    }
}

/// `segment` at `frequency_hz`, with the effects it was asked with.
fn segment_at(segment: &Segment, frequency_hz: f64) -> Result<SegmentImpedance, AcNetError> {
    let bundle: Vec<_> = segment
        .conductors
        .iter()
        .zip(&segment.impedance.stranding)
        .map(|(c, stranding)| BundleConductor {
            position_m: c.position_m,
            radius_m: c.radius_m,
            resistivity_ohm_m: c.resistivity_ohm_m,
            stranding: *stranding,
        })
        .collect();
    let model = match segment.impedance.proximity {
        None => ProximityModel::NotModelled,
        Some(_) => ProximityModel::Multipole,
    };
    segment_impedance_with(&bundle, segment.length_m, frequency_hz, model)
        .map_err(|_| no_impedance_at(segment))
}

/// The series branch of `element` at `frequency_hz`, its skin effect included,
/// and its proximity effect where the line states it; `None` for an element
/// that is no `line`.
pub(super) fn element_at(
    lines: &Lines,
    element: &Element,
    frequency_hz: f64,
) -> Result<Option<ElementKind>, AcNetError> {
    let segment = lines.segments.iter().find(|s| s.id == element.id);
    let (Some(segment), ElementKind::Series { from, to, .. }) = (segment, &element.kind) else {
        return Ok(None);
    };
    segment_at(segment, frequency_hz)?
        .series_element(&segment.id, from.clone(), to.clone())
        .map(|line| Some(line.kind))
        .map_err(|_| no_impedance_at(segment))
}

/// What the conductors of `element` lose at `frequency_hz`; `None` for an
/// element that is no `line` with the proximity effect.
pub(super) fn losses_at(
    lines: &Lines,
    element: &Element,
    frequency_hz: f64,
) -> Result<Option<Vec<C64>>, AcNetError> {
    let segment = lines.segments.iter().find(|s| s.id == element.id);
    let Some(segment) = segment.filter(|s| s.impedance.proximity.is_some()) else {
        return Ok(None);
    };
    Ok(segment_at(segment, frequency_hz)?.conductor_loss_forms())
}

/// Parse one `remote_return` element into the labelled resistive bound.
pub(super) fn parse_remote_return(
    value: &J,
    index: usize,
    lines: &mut Lines,
) -> Result<Element, Failure> {
    let path = format!("elements[{index}]");
    object(
        value,
        &["id", "kind", "a", "b", "resistance_ohm", "geometry"],
        &path,
    )?;
    let id = string(value, "id", &path)?;
    let Some(geometry) = value.get("geometry") else {
        return Err(unsupported(
            &format!("remote return {id}"),
            "remote_return_geometry",
            "a return outside the bundle needs its declared geometry (path length and distance from the bundle); it is never guessed",
        ));
    };
    let geometry_path = format!("{path}.geometry");
    object(
        geometry,
        &["path_length_m", "distance_from_bundle_m"],
        &geometry_path,
    )?;
    let path_length_m = positive(geometry, "path_length_m", &geometry_path)?;
    let distance_from_bundle_m = positive(geometry, "distance_from_bundle_m", &geometry_path)?;
    let a = string(value, "a", &path)?;
    let b = string(value, "b", &path)?;
    let resistance_ohm = number(value, "resistance_ohm", &path)?;
    let (element, label) = remote_return_bound(&id, &a, &b, resistance_ohm)
        .map_err(|e| input("acnet.line_input", format!("remote return {id}: {e}")))?;
    lines.remotes.push(Remote {
        id,
        a,
        b,
        resistance_ohm,
        path_length_m,
        distance_from_bundle_m,
        label,
    });
    Ok(element)
}

/// Read `request.tolerances`; its one field is the GMD validity tolerance.
pub(super) fn parse_tolerances(root: &J, lines: &mut Lines) -> Result<(), Failure> {
    let Some(tolerances) = root.get("tolerances") else {
        return Ok(());
    };
    object(
        tolerances,
        &["bundle_current_imbalance"],
        "request.tolerances",
    )?;
    if tolerances.get("bundle_current_imbalance").is_some() {
        lines.tolerance = Some(positive(
            tolerances,
            "bundle_current_imbalance",
            "request.tolerances",
        )?);
    }
    Ok(())
}

/// A request with a `line` must state the GMD validity tolerance.
pub(super) fn check(lines: &Lines) -> Result<(), Failure> {
    if !lines.segments.is_empty() && lines.tolerance.is_none() {
        return Err(bad(
            "request.tolerances.bundle_current_imbalance is required with a line element: the GMD validity check has no default tolerance",
        ));
    }
    Ok(())
}

fn arrangement_json(arrangement: &Arrangement, path: &str) -> Result<String, Failure> {
    let pitch = |kind: &str, pitch_m: f64| -> Result<String, Failure> {
        Ok(format!(
            "{{\"kind\":\"{kind}\",\"pitch_m\":{}",
            num(pitch_m, &format!("{path}.arrangement.pitch_m"))?
        ))
    };
    Ok(match *arrangement {
        Arrangement::Explicit => "{\"kind\":\"explicit\"}".into(),
        Arrangement::Flat { pitch_m } => pitch("flat", pitch_m)? + "}",
        Arrangement::Triplexed { pitch_m } => pitch("triplexed", pitch_m)? + "}",
        Arrangement::Cradled {
            pitch_m,
            raceway_inner_diameter_m,
        } => format!(
            "{},\"raceway_inner_diameter_m\":{}}}",
            pitch("cradled", pitch_m)?,
            num(
                raceway_inner_diameter_m,
                &format!("{path}.arrangement.raceway_inner_diameter_m")
            )?
        ),
    })
}

fn labels_json(labels: &[Label]) -> String {
    let items = labels
        .iter()
        .map(|(key, value)| format!("{}:{}", quote(key), quote(value)))
        .collect::<Vec<_>>();
    format!("{{{}}}", items.join(","))
}

/// The imbalance and the GMD validity object of one solved segment.
fn gmd_json(
    segment: &Segment,
    report: &NetworkReport,
    tolerance: f64,
    path: &str,
) -> Result<(String, String), Failure> {
    let k = segment.conductors.len();
    let tolerance_json = num(tolerance, &format!("{path}.gmd_validity.tolerance"))?;
    let currents = report
        .elements
        .iter()
        .find(|e| e.id == segment.id)
        .map(|e| &e.currents);
    let Some(ElementCurrents::Computed(currents)) = currents else {
        return Ok((
            "null".into(),
            format!("{{\"state\":\"indeterminate\",\"tolerance\":{tolerance_json}}}"),
        ));
    };
    let largest_voltage_v = report
        .node_voltages
        .iter()
        .fold(0.0_f64, |m, n| m.max(n.voltage.abs()));
    let validity = segment
        .impedance
        .solved_gmd_validity(
            &currents[..k.min(currents.len())],
            largest_voltage_v,
            tolerance,
        )
        .map_err(|e| {
            refused(
                "acnet.non_finite_report",
                format!("line {}: GMD validity: {e}", segment.id),
            )
        })?;
    let imbalance_path = format!("{path}.bundle_current_imbalance");
    Ok(match validity {
        GmdValidity::Closes { imbalance } => (
            num(imbalance, &imbalance_path)?,
            format!("{{\"state\":\"closes\",\"tolerance\":{tolerance_json}}}"),
        ),
        GmdValidity::LeavesBundle { imbalance, .. } => (
            num(imbalance, &imbalance_path)?,
            format!(
                "{{\"state\":\"leaves_bundle\",\"tolerance\":{tolerance_json},\"loop_inductance_checks\":\"unsupported_configuration(remote_return_inductive_coupling)\"}}"
            ),
        ),
        GmdValidity::NoCurrent => (
            "null".into(),
            format!("{{\"state\":\"no_current\",\"tolerance\":{tolerance_json}}}"),
        ),
    })
}

fn conductor_json(
    segment: &Segment,
    i: usize,
    losses: Option<&[f64]>,
    path: &str,
) -> Result<String, Failure> {
    let c = &segment.conductors[i];
    let k = segment.conductors.len();
    let path = format!("{path}.conductors[{i}]");
    let z = segment.impedance.z_ohm[i * k + i];
    let state = c
        .state
        .axes()
        .iter()
        .map(|(name, v)| {
            Ok(format!(
                "{}:{}",
                quote(name),
                num(*v, &format!("{path}.state.{name}"))?
            ))
        })
        .collect::<Result<Vec<_>, Failure>>()?
        .join(",");
    let stranding = match &segment.impedance.stranding[i] {
        None => "null".to_string(),
        Some(s) => format!(
            "{{\"area_eff_m2\":{},\"gmr_factor\":{}}}",
            num(s.area_eff_m2, &format!("{path}.stranding.area_eff_m2"))?,
            num(s.gmr_factor, &format!("{path}.stranding.gmr_factor"))?
        ),
    };
    let model = segment
        .impedance
        .internal_inductance_model(i)
        .unwrap_or("unknown");
    let proximity = match losses {
        None => String::new(),
        Some(w) => format!(
            ",\"proximity_loss_w\":{}",
            num(w[i], &format!("{path}.proximity_loss_w"))?
        ),
    };
    Ok(format!(
        "{{\"index\":{i},\"position_m\":[{},{}],\"radius_m\":{},\"card\":{},\"state\":{{{state}}},\"resistivity_ohm_m\":{},\"r_dc_ohm\":{},\"r_ac_ohm\":{},\"x_self_ohm\":{},\"internal_inductance_model\":{},\"stranding\":{stranding}{proximity}}}",
        num(c.position_m[0], &format!("{path}.position_m[0]"))?,
        num(c.position_m[1], &format!("{path}.position_m[1]"))?,
        num(c.radius_m, &format!("{path}.radius_m"))?,
        quote(&c.card),
        num(c.resistivity_ohm_m, &format!("{path}.resistivity_ohm_m"))?,
        num(segment.impedance.r_dc_ohm[i], &format!("{path}.r_dc_ohm"))?,
        num(z.re, &format!("{path}.r_ac_ohm"))?,
        num(z.im, &format!("{path}.x_self_ohm"))?,
        quote(model),
    ))
}

/// The report's `lines`, `remote_returns` and `cards_used` fields, each
/// followed by a comma. They are present, possibly empty, in every report.
pub(super) fn render(
    lines: &Lines,
    report: &NetworkReport,
    cards: &Cards,
) -> Result<String, Failure> {
    let mut out = String::from("\"lines\":[");
    for (s, segment) in lines.segments.iter().enumerate() {
        let path = format!("lines[{s}]");
        let tolerance = lines.tolerance.unwrap_or(f64::NAN);
        let (imbalance, validity) = gmd_json(segment, report, tolerance, &path)?;
        let currents = report.elements.iter().find(|e| e.id == segment.id);
        let losses = match currents.map(|e| &e.currents) {
            Some(ElementCurrents::Computed(c)) => c
                .get(..segment.conductors.len())
                .and_then(|c| segment.impedance.proximity_loss_w(c)),
            _ => None,
        };
        let conductors = (0..segment.conductors.len())
            .map(|i| conductor_json(segment, i, losses.as_deref(), &path))
            .collect::<Result<Vec<_>, _>>()?
            .join(",");
        let _ = write!(
            out,
            "{}{{\"id\":{},\"length_m\":{},\"frequency_hz\":{},\"raceway\":{},\"arrangement\":{},\"conductors\":[{conductors}],\"z_ohm\":{},\"labels\":{},\"bundle_current_imbalance\":{imbalance},\"gmd_validity\":{validity},\"no_claim\":{}}}",
            if s == 0 { "" } else { "," },
            quote(&segment.id),
            num(segment.length_m, &format!("{path}.length_m"))?,
            num(
                segment.impedance.frequency_hz,
                &format!("{path}.frequency_hz")
            )?,
            quote(segment.raceway),
            arrangement_json(&segment.arrangement, &path)?,
            complex_array(&segment.impedance.z_ohm, &format!("{path}.z_ohm"))?,
            labels_json(&segment.impedance.labels()),
            quote(if segment.impedance.proximity.is_some() {
                LINE_PROXIMITY_NO_CLAIM
            } else {
                LINE_NO_CLAIM
            }),
        );
    }
    out.push_str("],\"remote_returns\":[");
    for (r, remote) in lines.remotes.iter().enumerate() {
        let path = format!("remote_returns[{r}]");
        let _ = write!(
            out,
            "{}{{\"id\":{},\"a\":{},\"b\":{},\"resistance_ohm\":{},\"geometry\":{{\"path_length_m\":{},\"distance_from_bundle_m\":{}}},\"labels\":{},\"no_claim\":{}}}",
            if r == 0 { "" } else { "," },
            quote(&remote.id),
            quote(&remote.a),
            quote(&remote.b),
            num(remote.resistance_ohm, &format!("{path}.resistance_ohm"))?,
            num(
                remote.path_length_m,
                &format!("{path}.geometry.path_length_m")
            )?,
            num(
                remote.distance_from_bundle_m,
                &format!("{path}.geometry.distance_from_bundle_m")
            )?,
            labels_json(&[remote.label]),
            quote(REMOTE_NO_CLAIM),
        );
    }
    out.push_str("],\"cards_used\":[");
    let mut first = true;
    for pack in cards.set.materials() {
        let card = pack.card().to_hex();
        let used_by = lines
            .segments
            .iter()
            .flat_map(|s| {
                s.conductors
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| c.card == card)
                    .map(|(i, _)| quote(&format!("{}[{i}]", s.id)))
            })
            .collect::<Vec<_>>();
        if used_by.is_empty() {
            continue;
        }
        let _ = write!(
            out,
            "{}{{\"card\":{},\"pack_root\":{},\"identity\":{},\"used_by\":[{}]}}",
            if first { "" } else { "," },
            quote(&card),
            quote(&pack.root().to_hex()),
            quote(pack.identity()),
            used_by.join(","),
        );
        first = false;
    }
    out.push_str("],");
    Ok(out)
}
