//! A heatsink by its sizes, or any closed part by its STEP or STL file, heated in one or more places and cooled by air.

use std::path::Path;

use fs_conduction::component::radiosity::parallel_rectangles_view_factor;
use fs_conduction::radiation::{EMISSIVITY_DIMS, SURFACE_EMISSIVITY_PROPERTY};
use fs_convection::{
    CorrelationId, CorrelationInputs, DiscrepancyBasis, correlation_catalog, evaluate,
};

use super::material::{self, Choice};
use super::measure::{Kind, Phrase, phrases};
use super::picture::{self, Does, Triangle};
use super::{Assumed, Beside, By, Effect, Expanded, Face, Joint, Line, Lines, Refused, celsius};
use crate::as_built_command::Unit;
use crate::cli_output::figure;
use crate::step_part;

const TAKES: &str = "material, with, base, fins, shape, heat, joint, air, surface, channel, insulated, room and keep";
/// Blocked pressure of a common 40 mm fan of 7.7 cfm: 0.170 inches of water [Pa].
const FAN_PRESSURE_PA: f64 = 42.3;
const FAN_PRESSURE_SOURCE: &str = "the data sheet of one common 40 mm fan (Sunon MF40201V2-1000U-G99: 7.7 cfm, 0.170 inH2O), not of this fan";
/// Air that misses the channels, as a share of their opening: 1 cm2 of 7.2 cm2 in `examples/heatsink-fan`.
const LEAK_SHARE: f64 = 1.0 / 7.0;
/// Edge of a shape written by this module, and half the width of the boxes that pick its flat faces [m].
const MICRON: f64 = 1e-6;
/// How far a surface may be from where it was drawn, as in the shipped example [m].
const SURFACE_OFFSET_M: f64 = 5e-5;
/// Five thermal greases between nickel-plated blocks at 139 kPa: resistance [m2 K/W] = layer [m] / conductivity + the
/// two faces. Lines through measurements of DeVoto and others, NREL/CP-5400-68014 (2017), Table 2; here the lowest and
/// the highest of the five, for the faces alone and for a layer of 75 micrometres.
const GREASE_FACES: [f64; 2] = [4.2e-6, 28.3e-6];
const GREASE_75_UM: [f64; 2] = [24.45e-6, 140.4e-6];
const GREASE_SOURCE: &str = "five thermal greases measured by NREL (CP-5400-68014)";
/// The law of one upright plate in still air, and how far off its card takes it to be.
const PLATE: CorrelationId = CorrelationId::ChurchillChuVerticalPlate;
const PLATE_SHARE: f64 = 0.2;
/// The air the solver gives that law: conductivity [W/(m K)], viscosity [Pa s] and Prandtl number at 300 K.
const AIR_CONDUCTS: f64 = 0.0263;
const AIR_VISCOSITY: f64 = 1.846e-5;
const AIR_PRANDTL: f64 = 0.707;
/// Solved for upright fins 5 to 25 mm high on plates 250 and 340 mm high, and compared there with others' measurements:
/// International Journal of Heat and Mass Transfer 56 (2013) 574-593, eqs. 25 and 28.
const FINNED_SOURCE: &str = "a relation for whole finned plates (Tari and Mehrtash, 2013)";
/// Physica 9 (1942) 1-28. Ahmadi (thesis, Simon Fraser University, 2014, figure 3.6) prints it beside measurements on
/// finned plates 300 mm high.
const PARALLEL_SOURCE: &str = "the law of parallel plates (Elenbaas, 1942) between the fins and that of one upright plate elsewhere";
/// CODATA 2018, exact [W/(m2 K4)].
const STEFAN_BOLTZMANN: f64 = 5.670_374_419e-8;
/// Emissivity straight off a surface at room temperature, the lowest and the highest that NASA RP-1121 (Henninger, 1984)
/// prints for black anodized aluminium (pages 7 and 10), for all its anodized samples but the one from chromic acid
/// (page 10), and for all it calls black or white paint (pages 7 and 8). It gives them to [`PRINTED`].
const BLACK_ANODIZED: ([f64; 2], &str) = (
    [0.82, 0.88],
    "three black anodized samples of NASA RP-1121, 0.82 to 0.88",
);
const ANODIZED: ([f64; 2], &str) = (
    [0.76, 0.88],
    "the anodized samples of NASA RP-1121 in eight colours, 0.76 to 0.88; one from chromic acid has 0.56",
);
const PAINTED: ([f64; 2], &str) = (
    [0.82, 0.94],
    "the black and white paints of NASA RP-1121, 0.82 to 0.94; a black lacquer has 0.75, and metallic paint far less",
);
/// What may stand beside "anodized": the colours of those samples, and their metal.
const ANODIZED_IN: [&str; 10] = [
    "black",
    "blue",
    "brown",
    "clear",
    "green",
    "gold",
    "red",
    "yellow",
    "aluminum",
    "aluminium",
];
const PRINTED: f64 = 0.02;
/// What a smooth coating sends out over all directions, as a share of that number, is at least this by Fresnel's
/// equations; a rough one sends out all of it.
const SMOOTH: f64 = 0.94;
/// Taking the walls between two fins as evenly bright lets them radiate too much, by up to this share in five finned
/// plates that were also traced ray by ray.
const EVEN: f64 = 0.02;
/// The name of a heated rectangle in the bottom.
const FOOTPRINT: &str = "footprint";
/// The name of the bottom around it.
const REST: &str = "rest of the bottom";

/// A box that picks the faces lying in it, in the unit of the shape's file.
#[derive(Debug, Clone, PartialEq)]
struct Patch {
    name: String,
    low: [f64; 3],
    high: [f64; 3],
}

/// The shape: its file, and the triangles in it.
#[derive(Debug, Clone)]
struct Body {
    file: String,
    /// The shape in metres, the only unit the solver takes.
    stl: Vec<u8>,
    /// The unit of the reader's file, in which `triangles` and every [`Patch`] are.
    unit: &'static str,
    /// Metres in one unit of the file.
    metres: f64,
    /// How far a corner may be outside a [`Patch`], in the unit of the file.
    slack: f64,
    /// How far the facets laid on the round faces of a STEP file may be from them [m].
    off: f64,
    triangles: Vec<Triangle>,
    /// A point inside [m].
    inside: [f64; 3],
    made: Option<Fins>,
}

/// The sizes of a finned body [m].
#[derive(Debug, Clone, Copy, PartialEq)]
struct Fins {
    base: [f64; 3],
    count: usize,
    thick: f64,
    high: f64,
    gap: f64,
    /// From the left edge of the base to the first fin.
    edge: f64,
}

#[derive(Debug, Clone, PartialEq)]
enum Place {
    /// In the whole body.
    Body,
    /// Through these faces.
    Faces(Patch),
}

/// One `heat` line.
#[derive(Debug, Clone, PartialEq)]
struct Source {
    watts: f64,
    place: Place,
}

impl Source {
    /// The faces it heats; none for heat in the whole body.
    fn face(&self) -> Option<&Patch> {
        match &self.place {
            Place::Faces(patch) => Some(patch),
            Place::Body => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Fan {
    /// Into free air [m3/s], and against a closed opening [Pa], both at full speed.
    flow: f64,
    pressure: f64,
    speed: f64,
    leak_m2: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Air {
    Fan(Fan),
    /// Nothing moves it but the heat of the part, which stands upright.
    Still,
    /// A heat transfer coefficient: the reader's, or what published laws leave open.
    Film(Film),
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Film {
    /// [W/(m2 K)].
    coefficient: f64,
    /// How far off it may be either way, as a share of it. None where nobody says.
    error: Option<f64>,
}

impl Film {
    /// The middle of what two laws leave open: from the least, less what the law of one plate is allowed to be off, to
    /// the most and as much more.
    fn over(least: f64, most: f64) -> Self {
        let (low, high) = (least * (1.0 - PLATE_SHARE), most * (1.0 + PLATE_SHARE));
        Self {
            coefficient: f64::midpoint(low, high),
            error: Some((high - low) / (high + low)),
        }
    }
}

/// The passage of the fan's air [m, m2, m].
#[derive(Debug, Clone, Copy, PartialEq)]
struct Channel {
    across: f64,
    open: f64,
    long: f64,
    /// The short side of each passage over its long one. None where the reader gives only the three sizes.
    shape: Option<f64>,
}

/// What a published law gives for a whole part whose fins stand in each other's warm air.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Crowd {
    law: &'static str,
    /// Of the cooled faces over the room on average [K], and the coefficient on them there [W/(m2 K)].
    rise: f64,
    film: f64,
}

/// What still air does to an upright finned part, by the mean temperature of its cooled faces. The solver takes its
/// coefficient at that mean too, so the two agree.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Calm {
    /// Of those faces over the room [K], and the coefficient of one upright plate there [W/(m2 K)].
    rise: f64,
    film: f64,
    /// What the fins get of that coefficient, standing as close together as they do. None where that does not matter.
    share: Option<f64>,
    /// Two laws for fins that get too little of it for the law of one plate. The first cools less.
    crowd: Option<[Crowd; 2]>,
    /// How much cooler a black surface would be [K].
    shine: f64,
}

/// What the reader says of the surface.
#[derive(Debug, Clone, PartialEq)]
struct Finish {
    /// The line.
    said: String,
    name: String,
    /// The emissivity of a flat piece of it over all directions: the least, the one taken, the most.
    gray: [f64; 3],
    source: String,
}

/// That surface on the whole part, whose fins see each other.
#[derive(Debug, Clone)]
struct Skin {
    finish: Finish,
    /// The black surface that would radiate as much as the cooled faces do [m2], for the same three.
    black: [f64; 3],
    /// What the solver takes on each of them.
    emissivity: f64,
    /// The card that holds it.
    file: String,
    bytes: Vec<u8>,
    card: String,
}

/// Everything the full file states.
#[derive(Debug, Clone)]
struct Part {
    body: Body,
    material: Choice,
    tolerance: (f64, String),
    sources: Vec<Source>,
    joint: Option<Joint>,
    insulated: Vec<Patch>,
    /// Whether a line says which faces are insulated.
    faces_said: bool,
    air: Air,
    /// Without it nothing radiates.
    skin: Option<Skin>,
    channel: Option<Channel>,
    inlet: f64,
    room: (f64, f64),
    /// Of the metal: what the `keep` line says, less the step across the joint.
    limit: f64,
    spare: f64,
    short_hash: String,
}

/// Read the lines of a heatsink and write the full file.
pub(super) fn expand(file: &Path, text: &str, mut lines: Lines) -> Result<Expanded, Refused> {
    let mut assumed = Vec::new();
    let mut body = body(file, &mut lines)?;
    let heat = lines.needs(
        "heat",
        "how much heat goes in, and where",
        "3 W under the base",
    )?;
    let sources = heat
        .iter()
        .map(|line| heat_of(line, &body, &mut assumed))
        .collect::<Result<Vec<Source>, Refused>>()?;
    let footprints: Vec<[f64; 4]> = sources
        .iter()
        .filter_map(Source::face)
        .filter(|patch| patch.name == FOOTPRINT)
        .map(|patch| [patch.low[0], patch.high[0], patch.low[1], patch.high[1]])
        .collect();
    if !footprints.is_empty() {
        body.cut(&footprints);
    }
    apart(&heat, &sources, &body)?;
    let joint = match (lines.take("joint")?, sources.as_slice()) {
        (Some(line), [source]) => Some(joint_of(
            &line,
            source.watts,
            &source.place,
            &body,
            &mut assumed,
        )?),
        (Some(line), _) => {
            return Err(line.refused(
                "each of several sources has a step of its own across its joint, and this file takes one",
                "take this line out; the limit then holds for the metal, and a source is hotter than the metal under it by its watts times the K/W of its joint",
            ));
        }
        (None, _) => None,
    };
    let air_line = lines.need("air", "how it is cooled", "20 C, fan 2 L/s")?;
    let channel = channel_of(&mut lines, &body)?;
    let (inlet, air) = air_of(&air_line, channel, &mut assumed)?;
    let finish = match lines.take("surface")? {
        Some(line) if matches!(air, Air::Fan(_)) => {
            return Err(line.refused(
                "with a fan radiation is left out; it could only cool the part further",
                "take this line out, or write `air 20 C, still` for a part without a fan",
            ));
        }
        Some(line) => Some((finish_of(&line)?, line)),
        None => None,
    };
    let room = match lines.take("room")? {
        Some(line) => room_of(&line, inlet)?,
        None => (inlet, inlet),
    };
    let keep = lines.need("keep", "how hot it may get", "hottest point below 75 C")?;
    let (limit, spare) = keep_of(&keep, room.1)?;
    let limit = limit - joint.map_or(0.0, |joint| joint.rise);
    if let Some(joint) = joint
        && limit <= room.1
    {
        return Err(keep.refused(
            format!(
                "the joint alone makes the source {:.1} C hotter than the metal, which leaves nothing for the metal",
                joint.rise
            ),
            "take a thinner or a better joint, spread the heat over a larger face, or raise the limit",
        ));
    }
    let named = lines.need("material", "what it is made of", "aluminum 6061-T6")?;
    let stated = material::conditions(&mut lines)?;
    let (material, tolerance) = material_of(&named, file, (room.0, limit), &stated, &mut assumed)?;
    let faces_line = lines.take("insulated")?;
    let insulated = match &faces_line {
        Some(line) => insulated_of(line, &body, &sources)?,
        // The fan's air runs between the fins and does not pass the faces outside them.
        None if matches!(air, Air::Fan(_)) => outside_the_channels(&body, &sources),
        None => Vec::new(),
    };
    lines.end(TAKES)?;

    let mut part = Part {
        body,
        material,
        tolerance,
        sources,
        joint,
        insulated,
        faces_said: faces_line.is_some(),
        air,
        skin: None,
        channel,
        inlet,
        room,
        limit,
        spare,
        short_hash: fs_blake3::hash_bytes(text.as_bytes()).to_hex(),
    };
    if let Some((finish, line)) = finish {
        part.skin = Some(skin(&part, finish).map_err(|why| line.refused(why.0, why.1))?);
    }
    let calm = match part.air {
        Air::Still => Some(calm(&part, &air_line)?),
        Air::Fan(_) | Air::Film(_) => None,
    };
    if let Some([least, most]) = calm.and_then(|calm| calm.crowd) {
        // The solver has the law of one plate only, so it is given the coefficient and how far off that may be.
        part.air = Air::Film(Film::over(least.film, most.film));
    }
    let whole = full_text(&part, true).map_err(|why| air_line.refused(why.0, why.1))?;
    let quick = full_text(&part, false).ok();
    assumptions(&part, calm, &mut assumed);
    let (faces, colours) = faces_of(&part);
    let title = file
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let list: Vec<(Does, String)> = faces
        .iter()
        .map(|(does, face)| {
            (
                *does,
                format!("{}: {:.2} cm2", face.name, face.area_m2 * 1e4),
            )
        })
        .collect();
    let drawn: Vec<(Triangle, Does)> = part.body.triangles.iter().copied().zip(colours).collect();
    let mut files = vec![
        (format!("{title}.fsim"), whole.into_bytes()),
        (part.body.file.clone(), part.body.stl.clone()),
        (part.material.file.clone(), part.material.bytes.clone()),
        (
            "faces.svg".to_owned(),
            picture::draw(&title, &drawn, &list).into_bytes(),
        ),
    ];
    let mut surface = None;
    if let Some(skin) = &part.skin {
        files.push((skin.file.clone(), skin.bytes.clone()));
        surface = Some(part.spread());
    }
    Ok(Expanded {
        kind: "heatsink",
        by: By::Cooling(Beside { joint, surface }),
        files,
        faces: faces.into_iter().map(|(_, face)| face).collect(),
        assumed,
        quick,
        most: None,
    })
}

// ---------------------------------------------------------------------------------------------------------- the lines

/// The phrases of a line; an unreadable one is refused with the line's number.
pub(super) fn split(line: &Line) -> Result<Vec<Phrase>, Refused> {
    phrases(&line.rest).map_err(|what| {
        line.refused(
            what,
            format!("write `{}` with a number and a unit", line.key),
        )
    })
}

/// Words that change nothing wherever they stand.
const SMALL: &[&str] = &[
    "a", "an", "the", "of", "and", "at", "is", "to", "in", "on", "with", "by", "x", "×",
];

/// The words of a limit from above.
pub(super) const BELOW: &[&str] = &[
    "below", "under", "less", "than", "most", "maximum", "max", "<", "≤",
];

/// Refuse a word that this line does not know: passed over in silence, `sideways` or `per fin` would get the answer to another question.
pub(super) fn known(
    line: &Line,
    parts: &[Phrase],
    words: &[&str],
    write: &str,
) -> Result<(), Refused> {
    for phrase in parts {
        let strange = phrase
            .words
            .iter()
            .map(String::as_str)
            .find(|word| !SMALL.contains(word) && !words.contains(word));
        if let Some(word) = strange {
            let takes = if words.is_empty() {
                "it takes numbers and units only".to_owned()
            } else {
                format!("besides numbers and units it knows {}", words.join(", "))
            };
            return Err(line.refused(
                format!("cannot read `{}`: `{word}` means nothing here", phrase.text),
                format!("write for example `{} {write}`; {takes}", line.key),
            ));
        }
    }
    Ok(())
}

pub(super) fn odd(line: &Line, phrase: &Phrase, write: &str) -> Refused {
    line.refused(
        format!("cannot read `{}`", phrase.text),
        format!("write for example `{} {write}`", line.key),
    )
}

/// A size that must be more than zero.
pub(super) fn positive(line: &Line, value: f64, what: &str) -> Result<f64, Refused> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(line.refused(
            format!("{what} has to be more than zero"),
            format!("check `{}`", line.rest),
        ))
    }
}

fn body(file: &Path, lines: &mut Lines) -> Result<Body, Refused> {
    if let Some(shape) = lines.take("shape")? {
        if let Some(extra) = lines.take("base")?.or(lines.take("fins")?) {
            return Err(extra.refused(
                format!(
                    "`{}` and `shape` both say what the part looks like",
                    extra.key
                ),
                "keep the sizes or the file of the shape, not both",
            ));
        }
        return Body::from_file(file, &shape);
    }
    let base = lines.need(
        "base",
        "how large its base is (or which file holds its shape: `shape part.step`, or `shape part.stl, mm`)",
        "80 x 60 x 5 mm",
    )?;
    const BASE: &str = "80 x 60 x 5 mm";
    let sizes = split(&base)?;
    known(&base, &sizes, &[], BASE)?;
    let [size] = sizes.as_slice() else {
        return Err(base.refused(
            "the base takes three sizes",
            format!("write `base {BASE}`: width x length x thickness"),
        ));
    };
    let size = size
        .dimensions::<3>()
        .ok_or_else(|| odd(&base, size, BASE))?;
    for value in size {
        positive(&base, value, "every size of the base")?;
    }
    let fins = lines.need(
        "fins",
        "what its fins look like",
        "4, 6 mm thick, 20 mm high",
    )?;
    Ok(Body::from_sizes(fins_of(&fins, size)?))
}

fn fins_of(line: &Line, base: [f64; 3]) -> Result<Fins, Refused> {
    const WRITE: &str = "4, 6 mm thick, 20 mm high";
    const WORDS: &[&str] = &[
        "fins", "fin", "each", "thick", "wide", "high", "tall", "apart", "gap", "between", "them",
        "from", "edge",
    ];
    let (mut count, mut thick, mut high, mut gap, mut edge) = (None, None, None, None, None);
    let parts = split(line)?;
    known(line, &parts, WORDS, WRITE)?;
    for phrase in &parts {
        let length = phrase.one(Kind::Length);
        let says = |words: &[&str]| words.iter().any(|word| phrase.says(word));
        let to = match (phrase.one(Kind::Count), length) {
            (Some(number), _) if count.is_none() && phrase.labelled(&["", "fins", "fin"]) => {
                count = Some(number.si());
                continue;
            }
            (_, Some(_)) if says(&["thick", "wide"]) => &mut thick,
            (_, Some(_)) if says(&["high", "tall"]) => &mut high,
            (_, Some(_)) if says(&["apart", "gap"]) && !says(&["edge"]) => &mut gap,
            (_, Some(_)) if says(&["edge"]) && !says(&["apart", "gap"]) => &mut edge,
            _ => return Err(odd(line, phrase, WRITE)),
        };
        if to.is_some() {
            return Err(odd(line, phrase, WRITE));
        }
        *to = length.map(super::measure::Number::si);
    }
    let missing = |what: &str| {
        line.refused(
            format!("the fins do not say {what}"),
            format!("write for example `fins {WRITE}`"),
        )
    };
    let count = count.ok_or_else(|| missing("how many there are"))?;
    if count.fract() != 0.0 || !(1.0..=200.0).contains(&count) {
        return Err(line.refused(
            format!("{count} is not a number of fins"),
            "give a whole number from 1 to 200",
        ));
    }
    let count = count as usize;
    let thick = positive(
        line,
        thick.ok_or_else(|| missing("how thick they are"))?,
        "the thickness of a fin",
    )?;
    let high = positive(
        line,
        high.ok_or_else(|| missing("how high they are"))?,
        "the height of a fin",
    )?;
    let gaps = count as f64 - 1.0;
    let free = base[0] - count as f64 * thick;
    let gap = match gap {
        Some(gap) => positive(line, gap, "the gap between two fins")?,
        None if count == 1 => 0.0,
        // The outer fins stand at the edges of the base.
        None => free / gaps,
    };
    let edge = edge.unwrap_or((free - gaps * gap) / 2.0);
    let end = edge + count as f64 * thick + gaps * gap;
    if edge < -MICRON || end > base[0] + MICRON || (count > 1 && gap < 10.0 * MICRON) {
        return Err(line.refused(
            format!(
                "{count} fins of {:.2} mm with {:.2} mm between them do not fit on a base that is {:.2} mm wide",
                thick * 1e3,
                gap * 1e3,
                base[0] * 1e3
            ),
            "take fewer or thinner fins, or a wider base",
        ));
    }
    Ok(Fins {
        base,
        count,
        thick,
        high,
        gap,
        edge: edge.max(0.0),
    })
}

/// Refuse two sources that heat the same face: which of them does it belong to?
fn apart(lines: &[Line], sources: &[Source], body: &Body) -> Result<(), Refused> {
    for (at, (line, source)) in lines.iter().zip(sources).enumerate() {
        for (other, before) in lines.iter().zip(sources).take(at) {
            let both = match (source.face(), before.face()) {
                (Some(one), Some(two)) => body.shares(one, two),
                _ => true,
            };
            if both {
                return Err(line.refused(
                    format!(
                        "this source and the one on line {} heat the same place",
                        other.number
                    ),
                    if body.made.is_some() {
                        "say where the middle of each one sits, from the left front corner of the base: `heat 10 W on 12 x 12 mm at 20 x 30 mm`"
                    } else {
                        "give each a side or a box of its own: `heat 3 W on 10 x 10 x 0 to 30 x 30 x 0 mm`"
                    },
                ));
            }
        }
    }
    Ok(())
}

fn heat_of(line: &Line, body: &Body, assumed: &mut Vec<Assumed>) -> Result<Source, Refused> {
    const WRITE: &str = "3 W under the base";
    const WORDS: &[&str] = &[
        "under", "base", "bottom", "top", "left", "right", "front", "back", "metal", "body",
        "chip", "source", "from", "whole", "evenly", "through", "into", "over",
    ];
    let parts = split(line)?;
    known(line, &parts, WORDS, WRITE)?;
    let other = |phrase: &&Phrase| {
        let mut kinds = phrase.numbers.iter().map(|number| number.kind);
        kinds.any(|kind| !matches!(kind, Kind::Power | Kind::Length))
    };
    if let Some(phrase) = parts.iter().find(other) {
        return Err(odd(line, phrase, WRITE));
    }
    let powers: Vec<f64> = parts
        .iter()
        .flat_map(|phrase| &phrase.numbers)
        .filter(|number| number.kind == Kind::Power)
        .map(|number| number.si())
        .collect();
    let watts = match powers.as_slice() {
        [watts] => positive(line, *watts, "the heat")?,
        [] => {
            return Err(line.refused(
                "the heat has no watts",
                format!("write for example `heat {WRITE}`"),
            ));
        }
        _ => {
            return Err(line.refused(
                format!(
                    "`{}` has more than one power, and a line is one source",
                    line.rest
                ),
                format!("write the sum, for example `heat {WRITE}`, or a line for each source"),
            ));
        }
    };
    let says = |words: &[&str]| {
        parts
            .iter()
            .any(|phrase| words.iter().any(|word| phrase.says(word)))
    };
    let lengths_in = |text: &str| -> Vec<f64> {
        phrases(text)
            .into_iter()
            .flatten()
            .flat_map(|phrase| phrase.numbers)
            .filter(|number| number.kind == Kind::Length)
            .map(|number| number.si())
            .collect()
    };
    // `12 x 12 mm at 20 x 30 mm`: a size, and where its middle is.
    let (before, behind) = line
        .rest
        .split_once(" at ")
        .unwrap_or((line.rest.as_str(), ""));
    let (mut lengths, mut middle) = (lengths_in(before), lengths_in(behind));
    // `at 10 x 10 x 0 to 30 x 30 x 0 mm` is a box; `at 20 x 30 mm` alone is a place without a size.
    if lengths.is_empty() && middle.len() == 6 {
        std::mem::swap(&mut lengths, &mut middle);
    }
    let mut sides = SIDES.iter().filter(|side| says(&[side]));
    let side = sides.next();
    if let Some(second) = sides.next() {
        return Err(line.refused(
            format!("`{}` names more than one side", line.rest),
            format!("write a line for each, with its own watts: `heat 3 W on the {second}`"),
        ));
    }
    let metal = says(&["metal", "body"]) && !says(&["under"]);
    // A size in the metal is neither a patch on a face nor the whole of it.
    let buried = metal && says(&["in"]);
    let place = match (lengths.as_slice(), middle.as_slice(), side) {
        // `on the left of the body` is a side, `under the metal` is the bottom, and `on the metal` says no place.
        ([], [], None) if metal && says(&["in", "into", "through", "whole", "evenly"]) => {
            Place::Body
        }
        ([], [], Some(side)) if *side != "bottom" => Place::Faces(body.side(line, side)?),
        ([], [], _) => {
            if side.is_none() && !says(&["under", "base"]) {
                assumed.push(Assumed {
                    what: "where the heat enters",
                    value: "through the whole bottom, evenly".to_owned(),
                    source: "the source names no particular face".to_owned(),
                    write: "`heat 3 W on 20 x 20 mm` for a source in the middle of the bottom",
                    effect: Effect::Said(
                        "a smaller source makes the metal above it hotter than this".to_owned(),
                    ),
                });
            }
            Place::Faces(body.side(line, "bottom")?)
        }
        (&[_, _], _, Some(side)) if body.made.is_some() && *side != "bottom" => {
            return Err(line.refused(
                format!("a source of a stated size sits on the bottom of the base, not on its {side}"),
                "say where on the bottom its middle is, from the left front corner of the base: `heat 10 W on 12 x 12 mm at 20 x 30 mm`",
            ));
        }
        (&[a, b], &[], _) if body.made.is_some() && !buried => body.footprint(line, a, b, None)?,
        (&[a, b], &[x, y], _) if body.made.is_some() && !buried => {
            body.footprint(line, a, b, Some([x, y]))?
        }
        (&[x0, y0, z0, x1, y1, z1], &[], None) if !buried => {
            let low = [x0, y0, z0].map(|value| value / body.metres);
            let high = [x1, y1, z1].map(|value| value / body.metres);
            let patch = Patch {
                name: "the box in the `heat` line".to_owned(),
                low,
                high,
            };
            if body.area(&patch) <= 0.0 {
                return Err(line.refused(
                    "no whole face of the shape lies in this box",
                    format!("the shape reaches from {}", body.extent()),
                ));
            }
            Place::Faces(patch)
        }
        _ => {
            return Err(line.refused(
                format!("cannot tell where the heat of `{}` enters", line.rest),
                if body.made.is_some() {
                    "write `heat 3 W under the base`, `heat 3 W on 20 x 20 mm`, `heat 3 W on 20 x 20 mm at 20 x 30 mm` or `heat 3 W in the metal`"
                } else {
                    "write `heat 3 W on the bottom` (or top, left, right, front, back), `heat 3 W in the metal`, or a box from one corner to the other: `heat 3 W on 10 x 10 x 0 to 30 x 30 x 0 mm`"
                },
            ));
        }
    };
    Ok(Source { watts, place })
}

fn channel_of(lines: &mut Lines, body: &Body) -> Result<Option<Channel>, Refused> {
    const WRITE: &str = "15 mm across, 7.2 cm2 open, 60 mm long";
    let between = body.made.filter(|fins| fins.count > 1).map(|fins| {
        let gap = round(fins.gap);
        Channel {
            // Four times the opening over the metal and air around it.
            across: 2.0 * gap * fins.high / (gap + fins.high),
            open: (fins.count as f64 - 1.0) * gap * fins.high,
            long: fins.base[1],
            // A slot slimmer than 1:100 counts as 1:100. There the law is within 6 % of the one between endless plates;
            // for slimmer ones it drifts upwards, so its card ends there.
            shape: Some((gap.min(fins.high) / gap.max(fins.high)).max(0.01)),
        }
    });
    let Some(line) = lines.take("channel")? else {
        return Ok(between);
    };
    let (mut across, mut open, mut long) = (None, None, None);
    let parts = split(&line)?;
    known(&line, &parts, &["across", "open", "long"], WRITE)?;
    for phrase in &parts {
        let (slot, size) = match (phrase.one(Kind::Length), phrase.one(Kind::Area)) {
            (Some(size), _) if phrase.says("long") => (&mut long, size),
            (Some(size), _) if phrase.says("across") => (&mut across, size),
            (_, Some(size)) => (&mut open, size),
            _ => return Err(odd(&line, phrase, WRITE)),
        };
        if slot.replace(size.si()).is_some() {
            return Err(odd(&line, phrase, WRITE));
        }
    }
    match (across, open, long) {
        (Some(across), Some(open), Some(long)) => Ok(Some(Channel {
            across: positive(&line, across, "the size of the channel")?,
            open: positive(&line, open, "the opening of the channel")?,
            long: positive(&line, long, "the length of the channel")?,
            shape: None,
        })),
        _ => Err(line.refused(
            "the channel needs three sizes: how far it is across (its hydraulic diameter), how much area is open to the air, and how long it is",
            format!("write for example `channel {WRITE}`"),
        )),
    }
}

fn air_of(
    line: &Line,
    channel: Option<Channel>,
    assumed: &mut Vec<Assumed>,
) -> Result<(f64, Air), Refused> {
    const WRITE: &str = "20 C, fan 2 L/s";
    let (mut inlet, mut film, mut flow, mut pressure, mut speed, mut leak, mut error) =
        (None, None, None, None, None, None, None);
    let mut still = false;
    let parts = split(line)?;
    known(
        line,
        &parts,
        &[
            "air", "still", "inlet", "film", "fan", "pressure", "speed", "leak",
        ],
        WRITE,
    )?;
    for phrase in &parts {
        if !still && phrase.numbers.is_empty() && phrase.labelled(&["still", "still air"]) {
            still = true;
            continue;
        }
        let [n] = phrase.numbers.as_slice() else {
            return Err(odd(line, phrase, WRITE));
        };
        let field = match n.kind {
            Kind::Temperature if phrase.labelled(&["", "at", "inlet"]) => &mut inlet,
            Kind::Film if phrase.labelled(&["", "film"]) => &mut film,
            Kind::Flow if phrase.labelled(&["", "fan", "fan at"]) => &mut flow,
            Kind::Pressure if phrase.labelled(&["", "pressure", "fan pressure"]) => &mut pressure,
            Kind::Percent if phrase.labelled(&["speed", "fan speed"]) => &mut speed,
            Kind::Percent if phrase.words.is_empty() => &mut error,
            Kind::Area if phrase.labelled(&["leak"]) => &mut leak,
            _ => return Err(odd(line, phrase, WRITE)),
        };
        if field.replace(n.si()).is_some() {
            return Err(line.refused(
                format!(
                    "the air line gives the same setting twice at `{}`",
                    phrase.text
                ),
                "give each setting once, for example `air 20 C, 25 W/m2K, 10 %`",
            ));
        }
    }
    let inlet = inlet.ok_or_else(|| {
        line.refused(
            "the air has no temperature",
            format!("write for example `air {WRITE}`"),
        )
    })?;
    positive(line, inlet, "the absolute temperature of the air")?;
    if error.is_some_and(|share| film.is_none() || share <= 0.0 || share >= 1.0) {
        return Err(line.refused(
            "a share in percent says how far off a heat transfer coefficient may be: above 0 and below 100",
            "write it behind the coefficient, `air 20 C, 25 W/m2K, 10 %`; the laws for a fan and for still air bring their own",
        ));
    }
    if let Some(film) = film {
        if still {
            return Err(line.refused(
                "the air line selects both still air and a stated heat transfer coefficient",
                "choose `still` or give the coefficient and its optional error",
            ));
        }
        if flow.or(pressure).or(speed).or(leak).is_some() {
            return Err(line.refused(
                "the air is given by a fan and by a heat transfer coefficient",
                "keep one of them; the coefficient follows from the fan",
            ));
        }
        let film = Film {
            coefficient: positive(line, film, "the heat transfer coefficient")?,
            error,
        };
        if error.is_none() {
            assumed.push(Assumed {
                what: "heat transfer coefficient",
                value: format!("{:.4} W/(m2 K) on every cooled face", film.coefficient),
                source: "the `air` line, which does not say how far off that may be".to_owned(),
                write: "`air 20 C, 25 W/m2K, 10 %`: then the answer can be yes or no",
                effect: Effect::Budget("model-form"),
            });
        }
        return Ok((inlet, Air::Film(film)));
    }
    if still {
        if flow.or(pressure).or(speed).or(leak).is_some() {
            return Err(line.refused(
                "the air cannot be still and blown by a fan",
                "keep `still`, or what the fan delivers",
            ));
        }
        return Ok((inlet, Air::Still));
    }
    let Some(flow) = flow else {
        return Err(line.refused(
            "the air does not say what moves it",
            "add what the fan delivers, `fan 2 L/s`, or `still` where there is none, or a heat transfer coefficient, `25 W/m2K`",
        ));
    };
    let Some(channel) = channel else {
        return Err(line.refused(
            "the fan's air needs a channel to blow through",
            "add for example `channel 15 mm across, 7.2 cm2 open, 60 mm long`, or give a coefficient: `air 20 C, 25 W/m2K`",
        ));
    };
    let speed = speed.unwrap_or(1.0);
    if !(0.5..=1.0).contains(&speed) {
        return Err(line.refused(
            format!("a speed of {:.0} % is out of range", speed * 100.0),
            "give 50 % to 100 %; below that a fan curve can no longer be scaled",
        ));
    }
    Ok((
        inlet,
        Air::Fan(Fan {
            flow: positive(line, flow, "the air flow")?,
            pressure: match pressure {
                Some(value) => positive(line, value, "the pressure of the fan")?,
                None => {
                    assumed.push(open_assumption("fan pressure"));
                    FAN_PRESSURE_PA
                }
            },
            speed,
            leak_m2: match leak {
                Some(value) => positive(line, value, "the leak")?,
                None => {
                    assumed.push(open_assumption("leak"));
                    channel.open * LEAK_SHARE
                }
            },
        }),
    ))
}

fn finish_of(line: &Line) -> Result<Finish, Refused> {
    const WRITE: &str = "black anodized";
    let (mut own, mut share, mut words) = (None, None, Vec::new());
    let parts = split(line)?;
    for phrase in &parts {
        let one = |kind| phrase.one(kind).map(super::measure::Number::si);
        let (slot, value) =
            if let Some(value) = one(Kind::Count).filter(|_| phrase.labelled(&["emissivity"])) {
                (&mut own, value)
            } else if let Some(value) = one(Kind::Percent).filter(|_| phrase.words.is_empty()) {
                (&mut share, value)
            } else if phrase.numbers.is_empty() {
                words.extend(phrase.words.iter().map(String::as_str));
                continue;
            } else {
                return Err(odd(line, phrase, WRITE));
            };
        if slot.replace(value).is_some() {
            return Err(odd(line, phrase, WRITE));
        }
    }
    let name = words.join(" ");
    if let Some(value) = own {
        if value <= 0.0 || value > 1.0 {
            return Err(line.refused(
                format!("an emissivity of {value} is out of range"),
                "give a number above 0 and up to 1; NASA RP-1121 has 0.03 for buffed aluminum and 0.82 to 0.94 for paint",
            ));
        }
        let Some(share) = share.filter(|share| (0.0..1.0).contains(share)) else {
            return Err(line.refused(
                "the line does not say how far off the emissivity may be",
                format!("add a share below 100 %: `surface emissivity {value}, 10 %`"),
            ));
        };
        return Ok(Finish {
            said: line.rest.clone(),
            name: if name.is_empty() {
                "stated".to_owned()
            } else {
                name
            },
            gray: [
                value * (1.0 - share),
                value,
                (value * (1.0 + share)).min(1.0),
            ],
            source: format!("the short file, up to {:.0} % off", share * 100.0),
        });
    }
    let is = |word: &str, all: &[&str]| all.contains(&word);
    let only = |some: &[&str], colours: &[&str]| {
        words.iter().any(|word| is(word, some))
            && words.iter().all(|word| is(word, some) || is(word, colours))
    };
    let ([low, high], source) = if words.contains(&"black")
        && only(
            &["anodized", "anodised"],
            &["black", "aluminum", "aluminium"],
        ) {
        BLACK_ANODIZED
    } else if only(&["anodized", "anodised"], &ANODIZED_IN) {
        ANODIZED
    } else if only(&["painted", "paint"], &["black", "white"]) {
        PAINTED
    } else {
        return Err(line.refused(
            format!("no emissivity is known here for a surface that is `{}`", line.rest),
            "write `black anodized`, `clear anodized` (or another colour), `black painted`, `white painted`, or the number itself: `surface emissivity 0.1, 50 %`",
        ));
    };
    if share.is_some() {
        return Err(line.refused(
            "a share belongs to a number of your own",
            "take it out, or write for example `surface emissivity 0.85, 10 %`",
        ));
    }
    let (low, high) = ((low - PRINTED) * SMOOTH, high + PRINTED);
    Ok(Finish {
        said: line.rest.clone(),
        name,
        gray: [low, f64::midpoint(low, high), high],
        source: source.to_owned(),
    })
}

/// What of the light from the walls of a hollow finds its way out of it, in units of area [m2]: from a channel between
/// two fins with its floor, and from the corner of one fin and the floor beside it. Both are open above and at the ends.
fn leaves(floor: f64, high: f64, long: f64) -> Option<[f64; 2]> {
    // Of each face of the closed box: what does not reach the face opposite, and so reaches its four neighbours.
    let past = |a: f64, b: f64, apart: f64| {
        let share = parallel_rectangles_view_factor(a, b, apart).ok()?;
        Some(a * b * (1.0 - share))
    };
    let bottom = past(floor, long, high)?;
    let wall = past(high, long, floor)?;
    let end = past(floor, high, long)?;
    // From the bottom to one wall, by the three sums over the neighbours of each kind of face.
    let corner = (bottom + wall - end) / 4.0;
    Some([
        floor * long + 2.0 * wall - 4.0 * corner,
        (floor + high) * long - 2.0 * corner,
    ])
}

/// How the part radiates with this finish.
///
/// # Errors
/// What cannot be worked out, and what to write instead.
fn skin(part: &Part, finish: Finish) -> Result<Skin, (String, String)> {
    let Some(fins) = part.body.made else {
        return Err((
            "a shape from a file does not say what its faces see of each other".to_owned(),
            "describe it by `base` and `fins`, or give the full file an emissivity card".to_owned(),
        ));
    };
    let [Some(low), Some(taken), Some(high)] = finish.gray.map(|gray| part.black(&fins, gray))
    else {
        return Err((
            "the sizes of the fins are too far apart to work out what they see of each other"
                .to_owned(),
            "take this line out; radiation could only cool the part further".to_owned(),
        ));
    };
    let emissivity = taken / part.cooled();
    let file = material::file_of("surface", &finish.name);
    let said = format!("surface {}", finish.said);
    let card = material::Own {
        name: &format!("{}, on a part whose fins see each other", finish.name),
        said: &said,
        method: "worked out by the short form from the emissivity of a flat piece and the view factors of the fins",
        caveats: "for all cooled faces of this one shape together, at every temperature of the run; not a property of the finish",
        terms: "worked out for one short file from the numbers it states or cites",
        property: (SURFACE_EMISSIVITY_PROPERTY, EMISSIVITY_DIMS),
        value: emissivity,
        span: (
            material::STATED_DOWN_TO,
            material::STATED_UP_TO.max(part.limit),
        ),
    }
    .card()
    .and_then(|bytes| {
        let card = material::hash_of(&file, &bytes)
            .ok_or_else(|| "it cannot be read back".to_owned())?;
        Ok((bytes, card))
    });
    let (bytes, card) = card.map_err(|why| {
        (
            format!("the surface cannot be made into a card: {why}"),
            "this is a fault of the short form; please report the short file".to_owned(),
        )
    })?;
    Ok(Skin {
        finish,
        black: [low * (1.0 - EVEN), taken, high],
        emissivity,
        file,
        bytes,
        card,
    })
}

impl Part {
    /// All faces that the air cools [m2].
    fn cooled(&self) -> f64 {
        faces_of(self)
            .0
            .iter()
            .filter(|(does, _)| *does == Does::Cooled)
            .map(|(_, face)| face.area_m2)
            .sum()
    }

    /// The black surface that would radiate as much as the cooled faces do when each is `gray` [m2]. The walls of a
    /// channel, and of the corner beside an outer fin, are taken as evenly bright.
    fn black(&self, fins: &Fins, gray: f64) -> Option<f64> {
        let [width, long, _] = fins.base;
        let gaps = fins.count as f64 - 1.0;
        let right = width - fins.edge - fins.count as f64 * fins.thick - gaps * fins.gap;
        let (mut walls, mut sent) = (0.0, 0.0);
        let mut hollow = |many: f64, area: f64, leaves: f64| {
            walls += many * area;
            sent += many / ((1.0 - gray) / (gray * area) + 1.0 / leaves);
        };
        if fins.count > 1 {
            let [channel, _] = leaves(fins.gap, fins.high, long)?;
            hollow(gaps, long * (fins.gap + 2.0 * fins.high), channel);
        }
        for (name, ledge) in [("ledge-left", fins.edge), ("ledge-right", right)] {
            if ledge > MICRON && self.insulated.iter().all(|patch| patch.name != name) {
                let [_, corner] = leaves(ledge, fins.high, long)?;
                hollow(1.0, long * (ledge + fins.high), corner);
            }
        }
        Some(sent + gray * (self.cooled() - walls))
    }

    /// The coefficient on all cooled faces together [W/(m2 K)] when the air between two fins rises as between two
    /// parallel plates, and along every other face as along one.
    fn between(&self, fins: &Fins, rise: f64) -> f64 {
        let long = fins.base[1];
        let group = rayleigh(self.inlet, rise) * fins.gap.powi(4) / long;
        let nusselt = group / 24.0 * (1.0 - (-35.0 / group).exp()).powf(0.75);
        let walls = (fins.count as f64 - 1.0) * long * (fins.gap + 2.0 * fins.high);
        let rest = self.cooled() - walls;
        let inner = nusselt * AIR_CONDUCTS / fins.gap;
        (inner * walls + upright(long, self.inlet, rise) * rest) / self.cooled()
    }

    /// How much hotter than the air the cooled faces get on average [K], by a coefficient that may follow them, while
    /// a black surface of `black` [m2] radiates to walls at this temperature [K].
    fn warms(&self, film: impl Fn(f64) -> f64, black: f64, walls: f64) -> f64 {
        let cooled = self.cooled();
        hotter(self.watts(), |rise| {
            let glow = (self.inlet + rise).powi(4) - walls.powi(4);
            film(rise) * cooled * rise + STEFAN_BOLTZMANN * black * glow
        })
    }

    /// That, for the least, the taken and the most that the surface may radiate.
    fn settles(&self, walls: f64) -> [f64; 3] {
        let long = self.body.made.map_or(0.0, |fins| fins.base[1]);
        let film = |rise: f64| match self.air {
            Air::Film(film) => film.coefficient,
            Air::Fan(_) | Air::Still => upright(long, self.inlet, rise),
        };
        let black = self.skin.as_ref().map_or([0.0; 3], |skin| skin.black);
        black.map(|black| self.warms(film, black, walls))
    }

    /// What the surface is worth in the answer [K]: the spread of its emissivity, and walls that are as cold or as warm
    /// as the room gets. The solver moves only the air through that range.
    /// Of all sources [W].
    fn watts(&self) -> f64 {
        self.sources.iter().map(|source| source.watts).sum()
    }

    fn spread(&self) -> f64 {
        let [dull, taken, bright] = self.settles(self.inlet);
        let (cold, warm) = self.room;
        let walls = [cold, warm].map(|walls| (self.settles(walls)[1] - taken).abs());
        (dull - taken).max(taken - bright) + walls[0].max(walls[1])
    }
}

/// An assumption whose value and effect [`assumptions`] fills in when the whole part is known.
fn open_assumption(what: &'static str) -> Assumed {
    Assumed {
        what,
        value: String::new(),
        source: String::new(),
        write: "",
        effect: Effect::Try(Vec::new()),
    }
}

fn room_of(line: &Line, inlet: f64) -> Result<(f64, f64), Refused> {
    let parts = split(line)?;
    known(line, &parts, &["from"], "20 to 40 C")?;
    let range = match parts.as_slice() {
        [phrase] if phrase.labelled(&["", "to", "from to"]) => phrase.all::<2>(Kind::Temperature),
        _ => None,
    };
    let Some([low, high]) = range else {
        return Err(line.refused(
            format!(
                "the room takes two temperatures, cannot read `{}`",
                line.rest
            ),
            "write for example `room 20 to 40 C`",
        ));
    };
    if low > inlet || high < inlet {
        return Err(line.refused(
            format!(
                "the room is never at the {} of the `air` line",
                celsius(inlet)
            ),
            "let the range contain the temperature of the air",
        ));
    }
    Ok((low, high))
}

/// The step from the metal to the source: heat per area times thickness over conductivity, or the resistance itself.
fn joint_of(
    line: &Line,
    watts: f64,
    place: &Place,
    body: &Body,
    assumed: &mut Vec<Assumed>,
) -> Result<Joint, Refused> {
    const WRITE: &str = "75 um, 1.3 W/(m K), 30 %";
    let Place::Faces(patch) = place else {
        return Err(line.refused(
            "the heat starts in the metal itself, so it crosses no joint",
            "take this line out, or say where the source sits: `heat 3 W under the base`",
        ));
    };
    let flux = watts / body.area(patch);
    const WORDS: &[&str] = &[
        "grease", "paste", "pad", "thermal", "compound", "glue", "epoxy", "tape", "solder",
        "layer", "thick",
    ];
    let (mut thick, mut conducts, mut whole, mut share) = (None, None, None, None);
    let parts = split(line)?;
    known(line, &parts, WORDS, WRITE)?;
    for phrase in parts {
        for number in &phrase.numbers {
            let value = number.si();
            let (slot, value) = match number.kind {
                Kind::Length => (&mut thick, positive(line, value, "the thickness")?),
                Kind::Conductivity => (&mut conducts, positive(line, value, "the conductivity")?),
                Kind::Resistance => (&mut whole, watts * positive(line, value, "the resistance")?),
                Kind::AreaResistance => {
                    (&mut whole, flux * positive(line, value, "the resistance")?)
                }
                Kind::Percent => (&mut share, positive(line, value, "the share")?),
                _ => return Err(odd(line, &phrase, WRITE)),
            };
            if slot.replace(value).is_some() {
                return Err(odd(line, &phrase, WRITE));
            }
        }
    }
    let rise = match (whole, thick, conducts) {
        (Some(rise), None, None) => rise,
        (None, Some(thick), Some(conducts)) => {
            let [low, high] = GREASE_FACES.map(|faces| flux * faces);
            assumed.push(Assumed {
                what: "the two faces of the joint",
                value: "no resistance of their own".to_owned(),
                source: "the line gives a thickness and a conductivity".to_owned(),
                write: "the whole resistance, such as `joint 0.7 cm2K/W, 30 %`",
                effect: Effect::Said(format!(
                    "they make the source hotter still; in {GREASE_SOURCE} it would be {low:.2} to {high:.2} C here"
                )),
            });
            flux * thick / conducts
        }
        _ => {
            return Err(line.refused(
                "a joint takes a thickness and a conductivity, or its resistance",
                format!("write `joint {WRITE}`, `joint 0.7 cm2K/W, 30 %` or `joint 0.4 K/W, 10 %`"),
            ));
        }
    };
    let error = share.map(|share| share * rise);
    assumed.push(Assumed {
        what: "the joint",
        value: format!(
            "{rise:.2} C from the metal to the source, the same over the {:.2} cm2 where the heat enters",
            body.area(patch) * 1e4
        ),
        source: match share {
            Some(share) => format!("the short file, up to {:.0} % off", share * 100.0),
            None => "the short file, which does not say how far off that may be".to_owned(),
        },
        write: "another layer or share: `joint 75 um, 1.3 W/(m K), 30 %`",
        // Twice the resistance, or none.
        effect: error.map_or(Effect::Taken("joint", rise), |_| Effect::Budget("joint")),
    });
    Ok(Joint { rise, error })
}

fn keep_of(line: &Line, warmest: f64) -> Result<(f64, f64), Refused> {
    const WRITE: &str = "hottest point below 75 C";
    const WORDS: &[&str] = &[
        "hottest",
        "point",
        "spot",
        "temperature",
        "chip",
        "source",
        "spare",
    ];
    let (mut limit, mut spare) = (None, None);
    let parts = split(line)?;
    known(line, &parts, &[BELOW, WORDS].concat(), WRITE)?;
    for phrase in parts {
        match phrase.one(Kind::Temperature) {
            Some(value) if phrase.says("spare") && spare.is_none() => {
                spare = Some(value.difference());
            }
            Some(value) if limit.is_none() => limit = Some(value.si()),
            _ => return Err(odd(line, &phrase, WRITE)),
        }
    }
    let limit = limit.ok_or_else(|| {
        line.refused(
            "there is no limit",
            format!("write for example `keep {WRITE}`"),
        )
    })?;
    if limit <= warmest {
        return Err(line.refused(
            format!(
                "the limit of {} is not above the air at {}",
                celsius(limit),
                celsius(warmest)
            ),
            "a part that heats up is warmer than the air; raise the limit",
        ));
    }
    let spare = spare.unwrap_or(0.0);
    if spare < 0.0 {
        return Err(line.refused(
            "the spare is less than nothing",
            "write for example `5 C to spare`",
        ));
    }
    Ok((limit, spare))
}

fn material_of(
    line: &Line,
    file: &Path,
    span: (f64, f64),
    conditions: &material::Stated,
    assumed: &mut Vec<Assumed>,
) -> Result<(Choice, (f64, String)), Refused> {
    let stated = (material::STATED_DOWN_TO, material::STATED_UP_TO.max(span.1));
    if let Some(own) = material::own(line, stated, conditions)? {
        let (share, why) = own.tolerance.unwrap_or((material::UNKNOWN_TOLERANCE, ""));
        assumed.push(Assumed {
            what: "conductivity of the metal",
            value: format!(
                "{} at {:.4} W/(m K) at every temperature, up to {:.0} % off",
                own.state,
                own.conductivity.0,
                share * 100.0
            ),
            source: format!("the short file; how far off: {why}"),
            write: "another number or share: `material brick, 0.72 W/(m K), 5 %`",
            effect: Effect::Budget("parameters"),
        });
        return Ok((own, (share, why.to_owned())));
    }
    // A name may hold numbers, so only a percentage at the end is read as a number.
    let (name, stated) = match line.rest.rsplit_once(',') {
        Some((name, last)) => match phrases(last).ok().and_then(|parts| {
            parts
                .first()
                .filter(|p| p.words.is_empty())?
                .one(Kind::Percent)
        }) {
            Some(share) => (name.trim(), Some(share.si())),
            None => (line.rest.as_str(), None),
        },
        None => (line.rest.as_str(), None),
    };
    let choice = material::find(line, name, file, span, conditions)?;
    let (low, high) = choice.conductivity;
    let value = if low == high {
        format!("{} at {low:.4} W/(m K)", choice.state)
    } else {
        format!("{} at {low:.4} to {high:.4} W/(m K)", choice.state)
    };
    let tolerance = if let Some(share) = stated {
        if !(0.0..1.0).contains(&share) {
            return Err(line.refused(
                format!("a tolerance of {:.0} % is out of range", share * 100.0),
                "give less than 100 %",
            ));
        }
        (share, "stated in the short file".to_owned())
    } else if let Some((share, why)) = choice.may_be_off() {
        (share, why.to_owned())
    } else {
        (
            material::UNKNOWN_TOLERANCE,
            "nobody stated one for this card; 10 percent is an assumption of the short form"
                .to_owned(),
        )
    };
    assumed.push(Assumed {
        what: "conductivity of the metal",
        value: format!("{value}, up to {:.0} % off", tolerance.0 * 100.0),
        source: format!("{}: {}", choice.file, tolerance.1),
        write: "`material aluminum 6061-T6, 3 %`, or put another card in this folder and name it",
        effect: Effect::Budget("parameters"),
    });
    assumed.extend(material::taken_conditions(&choice, conditions));
    Ok((choice, tolerance))
}

/// The faces of a finned body that are neither a channel nor the tip of a fin, but for the one the
/// heat enters by. None for a shape of the reader's own, whose channels are not known.
fn outside_the_channels(body: &Body, sources: &[Source]) -> Vec<Patch> {
    if body.made.is_none() {
        return Vec::new();
    }
    let line = Line {
        number: 0,
        key: String::new(),
        rest: String::new(),
    };
    ["bottom", "sides", "ends"]
        .iter()
        .filter_map(|word| body.around(&line, word, sources).ok())
        .flatten()
        .collect()
}

fn insulated_of(line: &Line, body: &Body, sources: &[Source]) -> Result<Vec<Patch>, Refused> {
    if line.rest.trim() == "none" {
        return Ok(Vec::new());
    }
    let mut patches: Vec<Patch> = Vec::new();
    for phrase in split(line)? {
        let named: Vec<&str> = phrase
            .words
            .iter()
            .map(String::as_str)
            .filter(|word| !matches!(*word, "the" | "and"))
            .collect();
        if named.is_empty() || !phrase.numbers.is_empty() {
            return Err(odd(line, &phrase, "bottom, sides, ends"));
        }
        for word in named {
            for patch in body.around(line, word, sources)? {
                if !patches.contains(&patch) {
                    patches.push(patch);
                }
            }
        }
    }
    if patches.is_empty() {
        return Err(line.refused(
            "no face is named",
            "write for example `insulated bottom, sides, ends`, or `insulated none`",
        ));
    }
    Ok(patches)
}

// ---------------------------------------------------------------------------------------------------------- the shape

const SIDES: [&str; 6] = ["left", "right", "front", "back", "bottom", "top"];

/// To the micrometre, the precision of a written shape.
fn round(metres: f64) -> f64 {
    (metres / MICRON).round() * MICRON
}

impl Body {
    fn from_sizes(fins: Fins) -> Self {
        let mut body = Self {
            file: "shape.stl".to_owned(),
            stl: Vec::new(),
            unit: "m",
            metres: 1.0,
            slack: MICRON,
            off: 0.0,
            triangles: Vec::new(),
            inside: [fins.base[0] / 2.0, fins.base[1] / 2.0, fins.base[2] / 2.0],
            made: Some(fins),
        };
        body.cut(&[]);
        body
    }

    /// Write the finned body, its bottom cut so that each patch [x0, x1, y0, y1] is a group of whole triangles.
    fn cut(&mut self, patches: &[[f64; 4]]) {
        let Some(fins) = self.made else { return };
        let quads = finned(&fins, patches);
        self.stl = write_stl(&quads);
        self.triangles = quads
            .iter()
            .flat_map(|(corners, _)| {
                let [a, b, c, d] = corners.map(|corner| corner.map(round));
                [[a, b, c], [a, c, d]]
            })
            .collect();
    }

    fn from_file(short: &Path, line: &Line) -> Result<Self, Refused> {
        const WRITE: &str = "`shape part.stl, mm`; the unit is mm, cm, m or in";
        let (name, unit) = match line.rest.rsplit_once(',') {
            Some((name, unit)) => (name, Some(unit.trim())),
            None => (line.rest.as_str(), None),
        };
        let unit: Option<Unit> = match unit {
            None => None,
            Some("mm") => Some(("mm", 1e-3)),
            Some("cm") => Some(("cm", 1e-2)),
            Some("m") => Some(("m", 1.0)),
            Some("in" | "inch" | "inches") => Some(("in", 0.0254)),
            Some(other) => {
                return Err(line.refused(
                    format!("`{other}` is not a unit of length"),
                    format!("write for example {WRITE}"),
                ));
            }
        };
        let path = short.with_file_name(name.trim());
        let stl = std::fs::read(&path).map_err(|error| {
            line.refused(
                format!("cannot read `{}`: {error}", path.display()),
                "put the STEP or STL file beside the short file",
            )
        })?;
        let step = step_part::is_step(&stl);
        let (soup, (unit, metres), off) = if step {
            // The first mesh is within a thousandth of the size. A finer one only makes the study longer.
            let (soup, laid) = step_part::read(&stl, f64::INFINITY, None).map_err(|why| {
                line.refused(
                    format!("cannot read `{}`: {why}", path.display()),
                    format!("export the part as STL, and write for example {WRITE}"),
                )
            })?;
            if laid.solids != 1 {
                return Err(line.refused(
                    format!("`{}` holds {} solids", path.display(), laid.solids),
                    "export the part that carries the heat as one solid; what lies between two bodies is not in the file",
                ));
            }
            if unit.is_some_and(|(_, metres)| metres.to_bits() != laid.unit.1.to_bits()) {
                return Err(line.refused(
                    format!(
                        "`{}` says that its lengths are in {}",
                        path.display(),
                        laid.unit.0
                    ),
                    "leave the unit out; a STEP file states its own",
                ));
            }
            (soup, laid.unit, laid.off * laid.unit.1)
        } else {
            let soup = fs_io::stl::read_stl(&stl).map_err(|error| {
                line.refused(
                    format!("`{}` is no STEP or STL file: {error}", path.display()),
                    "export the part again as STEP or STL",
                )
            })?;
            let unit = unit.ok_or_else(|| {
                line.refused(
                    "an STL file does not say its unit",
                    format!("write for example {WRITE}"),
                )
            })?;
            (soup, unit, 0.0)
        };
        let triangles: Vec<Triangle> = (0..soup.triangles.len())
            .map(|at| soup.tri(at).map(|point| [point.x, point.y, point.z]))
            .collect();
        let (low, high) = bounds(&triangles);
        let size = (0..3)
            .map(|axis| high[axis] - low[axis])
            .fold(0.0, f64::max);
        let inside = inside(&triangles)
            .filter(|_| size > 0.0 && size.is_finite())
            .ok_or_else(|| {
                line.refused(
                    format!("`{}` does not enclose a body", path.display()),
                    "export one closed part, with its faces pointing outwards",
                )
            })?;
        Ok(Self {
            // The study takes the shape as an STL file.
            file: if step {
                path.with_extension("stl")
            } else {
                path.clone()
            }
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned(),
            stl: if unit == "m" && !step {
                stl
            } else {
                scaled(&triangles, metres)
            },
            unit,
            metres,
            // Corners written in single precision are off by a ten-millionth of the size.
            slack: size * 1e-6,
            off,
            triangles,
            inside: inside.map(|value| value * metres),
            made: None,
        })
    }

    /// The flat face on one side, as far out as the shape goes.
    fn side(&self, line: &Line, name: &str) -> Result<Patch, Refused> {
        let at = SIDES.iter().position(|side| *side == name).unwrap_or(0);
        let (mut low, mut high) = bounds(&self.triangles);
        let axis = at / 2;
        if at % 2 == 0 {
            high[axis] = low[axis];
        } else {
            low[axis] = high[axis];
        }
        let patch = Patch {
            name: name.to_owned(),
            low,
            high,
        };
        if self.area(&patch) > 0.0 {
            Ok(patch)
        } else {
            Err(line.refused(
                format!("the shape has no flat face at its {name}"),
                format!(
                    "name a side with a flat face, or a box; the shape reaches from {}",
                    self.extent()
                ),
            ))
        }
    }

    /// The faces that `insulated <word>` means; the places where heat enters are left out.
    fn around(&self, line: &Line, word: &str, sources: &[Source]) -> Result<Vec<Patch>, Refused> {
        let mut found = Vec::new();
        let sides: &[&str] = match word {
            "sides" => &["left", "right"],
            "ends" => &["front", "back"],
            one if SIDES.contains(&one) => {
                &[SIDES[SIDES.iter().position(|side| *side == one).unwrap_or(0)]]
            }
            _ => {
                return Err(line.refused(
                    format!("`{word}` is no side of the part"),
                    "name some of: bottom, top, left, right, front, back, sides (left and right), ends (front and back)",
                ));
            }
        };
        for side in sides {
            let whole = self.side(line, side)?;
            let heated: Vec<&Patch> = sources
                .iter()
                .filter_map(Source::face)
                .filter(|patch| self.shares(&whole, patch))
                .collect();
            if heated.is_empty() {
                found.push(whole);
            } else if self.made.is_some() && *side == "bottom" {
                // What is left of a bottom around the footprints.
                found.extend(
                    around_all(&whole, &heated)
                        .into_iter()
                        .filter(|patch| self.area(patch) > 0.0),
                );
            } else {
                return Err(line.refused(
                    format!("heat enters through the {side}, so it is not insulated"),
                    "leave that side out",
                ));
            }
        }
        // The outside of the outer fins, and the base beside them.
        if let (Some(fins), "sides") = (self.made, word) {
            let [width, length, floor] = fins.base;
            let top = floor + fins.high;
            let first = round(fins.edge);
            let last = round(
                fins.edge + fins.count as f64 * fins.thick + (fins.count as f64 - 1.0) * fins.gap,
            );
            for (name, low, high) in [
                ("ledge-left", [0.0, 0.0, floor], [first, length, floor]),
                ("outer-fin-left", [first, 0.0, floor], [first, length, top]),
                ("ledge-right", [last, 0.0, floor], [width, length, floor]),
                ("outer-fin-right", [last, 0.0, floor], [last, length, top]),
            ] {
                let patch = Patch {
                    name: name.to_owned(),
                    low,
                    high,
                };
                let flush = low[0] <= MICRON && name == "outer-fin-left"
                    || last >= width - MICRON && name == "outer-fin-right";
                if !flush && self.area(&patch) > 0.0 {
                    found.push(patch);
                }
            }
        }
        Ok(found)
    }

    /// A footprint of `a` x `b` in the bottom, its middle there or in the middle of the bottom [m].
    fn footprint(
        &self,
        line: &Line,
        a: f64,
        b: f64,
        middle: Option<[f64; 2]>,
    ) -> Result<Place, Refused> {
        let [width, length, _] = self.made.map_or([0.0; 3], |fins| fins.base);
        let (a, b) = (
            positive(line, a, "the source")?,
            positive(line, b, "the source")?,
        );
        if a > width + MICRON || b > length + MICRON {
            return Err(line.refused(
                format!(
                    "the source of {:.1} x {:.1} mm is larger than the base",
                    a * 1e3,
                    b * 1e3
                ),
                "give the width and the length of the source, as for the base",
            ));
        }
        let [x0, x1, y0, y1] = if let Some([x, y]) = middle {
            let [left, right] = [x - a / 2.0, x + a / 2.0];
            let [front, back] = [y - b / 2.0, y + b / 2.0];
            if left < -MICRON || front < -MICRON || right > width + MICRON || back > length + MICRON
            {
                return Err(line.refused(
                    format!(
                        "with its middle there this source reaches over the edge of the base of {:.1} x {:.1} mm",
                        width * 1e3,
                        length * 1e3
                    ),
                    "the place is that of its middle, counted from the left front corner of the base",
                ));
            }
            // An edge within a micrometre of the base's own is that edge.
            let low = |value: f64| if value > MICRON { round(value) } else { 0.0 };
            let high = |value: f64, size: f64| {
                if value < size - MICRON {
                    round(value)
                } else {
                    size
                }
            };
            [
                low(left),
                high(right, width),
                low(front),
                high(back, length),
            ]
        } else {
            [
                (width - a) / 2.0,
                (width + a) / 2.0,
                (length - b) / 2.0,
                (length + b) / 2.0,
            ]
            .map(round)
        };
        Ok(Place::Faces(Patch {
            name: FOOTPRINT.to_owned(),
            low: [x0, y0, 0.0],
            high: [x1, y1, 0.0],
        }))
    }

    /// Where the middle of a footprint is, unless it is the middle of the bottom.
    fn middle_of(&self, patch: &Patch) -> String {
        let [width, length, _] = self.made.map_or([0.0; 3], |fins| fins.base);
        let [x, y] = [0, 1].map(|axis| f64::midpoint(patch.low[axis], patch.high[axis]));
        let off = (x - width / 2.0).abs().max((y - length / 2.0).abs());
        if patch.name != FOOTPRINT || off <= MICRON {
            return String::new();
        }
        let [x, y] = [x, y].map(|value| (value * 1e6).round() / 1e3);
        format!(", its middle {x} x {y} mm from the left front corner of the base")
    }

    fn holds(&self, patch: &Patch, triangle: &Triangle) -> bool {
        triangle.iter().all(|corner| {
            (0..3).all(|axis| {
                corner[axis] >= patch.low[axis] - self.slack
                    && corner[axis] <= patch.high[axis] + self.slack
            })
        })
    }

    /// Whether a triangle lies in both.
    fn shares(&self, one: &Patch, other: &Patch) -> bool {
        self.triangles
            .iter()
            .any(|triangle| self.holds(one, triangle) && self.holds(other, triangle))
    }

    /// [m2]
    fn area(&self, patch: &Patch) -> f64 {
        self.triangles
            .iter()
            .filter(|triangle| self.holds(patch, triangle))
            .map(|triangle| self.area_of(triangle))
            .sum()
    }

    fn area_of(&self, triangle: &Triangle) -> f64 {
        let normal = normal(triangle);
        0.5 * dot(normal, normal).sqrt() * self.metres * self.metres
    }

    fn extent(&self) -> String {
        let (low, high) = bounds(&self.triangles);
        let point = |p: [f64; 3]| format!("{} x {} x {}", p[0], p[1], p[2]);
        format!("{} to {} {}", point(low), point(high), self.unit)
    }
}

/// The parts of `whole`, a bottom, that lie in none of the `holes`.
fn around_all(whole: &Patch, holes: &[&Patch]) -> Vec<Patch> {
    if let [hole] = holes {
        return strips(whole, hole);
    }
    let mut rests = vec![whole.clone()];
    for hole in holes {
        rests = rests
            .iter()
            .flat_map(|rest| around_hole(rest, hole))
            .collect();
    }
    for rest in &mut rests {
        REST.clone_into(&mut rest.name);
    }
    rests
}

/// The parts of `rest` outside `hole`, which may reach out of it or lie elsewhere.
fn around_hole(rest: &Patch, hole: &Patch) -> Vec<Patch> {
    let mut inside = hole.clone();
    for axis in 0..2 {
        inside.low[axis] = hole.low[axis].max(rest.low[axis]);
        inside.high[axis] = hole.high[axis].min(rest.high[axis]);
        if inside.low[axis] >= inside.high[axis] {
            return vec![rest.clone()];
        }
    }
    strips(rest, &inside)
}

/// The parts of `whole`, a bottom, on the four sides of `hole`.
fn strips(whole: &Patch, hole: &Patch) -> Vec<Patch> {
    let strip = |name: &str, x: [f64; 2], y: [f64; 2]| Patch {
        name: format!("bottom-{name}"),
        low: [x[0], y[0], whole.low[2]],
        high: [x[1], y[1], whole.high[2]],
    };
    vec![
        strip(
            "left",
            [whole.low[0], hole.low[0]],
            [whole.low[1], whole.high[1]],
        ),
        strip(
            "right",
            [hole.high[0], whole.high[0]],
            [whole.low[1], whole.high[1]],
        ),
        strip(
            "front",
            [hole.low[0], hole.high[0]],
            [whole.low[1], hole.low[1]],
        ),
        strip(
            "back",
            [hole.low[0], hole.high[0]],
            [hole.high[1], whole.high[1]],
        ),
    ]
}

type Quad = ([[f64; 3]; 4], [i8; 3]);

/// One closed shell of rectangles, cut along the same lines on every face, as in
/// `examples/heatsink-fan/generate_heatsink_stl.py`: a mesh of it has no slivers.
fn finned(fins: &Fins, patches: &[[f64; 4]]) -> Vec<Quad> {
    let [width, length, floor] = fins.base;
    let top = floor + fins.high;
    let stands: Vec<[f64; 2]> = (0..fins.count)
        .map(|k| {
            let at = fins.edge + k as f64 * (fins.thick + fins.gap);
            [round(at), round(at + fins.thick)]
        })
        .collect();
    let mut xs = vec![0.0, width];
    xs.extend(stands.iter().flatten());
    let mut ys = vec![0.0, length];
    for &[x0, x1, y0, y1] in patches {
        xs.extend([x0, x1]);
        ys.extend([y0, y1]);
    }
    for line in [&mut xs, &mut ys] {
        line.sort_by(f64::total_cmp);
        line.dedup_by(|b, a| (*b - *a).abs() < 0.5 * MICRON);
    }
    let cells: Vec<([f64; 2], bool)> = xs
        .windows(2)
        .map(|x| {
            let middle = f64::midpoint(x[0], x[1]);
            let fin = stands
                .iter()
                .any(|fin| fin[0] <= middle && middle <= fin[1]);
            ([x[0], x[1]], fin)
        })
        .collect();
    let mut quads: Vec<Quad> = Vec::new();
    let mut quad = |corners: [[f64; 3]; 4], outward: [i8; 3]| {
        let [a, b, c, d] = corners;
        let along = dot(normal(&[a, b, c]), outward.map(f64::from));
        quads.push((if along < 0.0 { [a, d, c, b] } else { corners }, outward));
    };
    // The walls of one fin cell, unless the next cell belongs to the same fin.
    let walls = |quad: &mut dyn FnMut([[f64; 3]; 4], [i8; 3]), k: usize| {
        let (x, _) = cells[k];
        let next_is_fin =
            |k: Option<usize>| k.and_then(|k| cells.get(k)).is_some_and(|(_, fin)| *fin);
        for (x, out, next) in [(x[0], -1, k.checked_sub(1)), (x[1], 1, Some(k + 1))] {
            if next_is_fin(next) {
                continue;
            }
            for y in ys.windows(2) {
                quad(
                    [
                        [x, y[0], floor],
                        [x, y[1], floor],
                        [x, y[1], top],
                        [x, y[0], top],
                    ],
                    [out, 0, 0],
                );
            }
        }
    };
    for (k, &([x0, x1], fin)) in cells.iter().enumerate() {
        let z = if fin { top } else { floor };
        for y in ys.windows(2) {
            let [y0, y1] = [y[0], y[1]];
            quad(
                [[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]],
                [0, 0, -1],
            );
            quad(
                [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]],
                [0, 0, 1],
            );
        }
        for (y, out) in [(0.0, -1), (length, 1)] {
            quad(
                [[x0, y, 0.0], [x1, y, 0.0], [x1, y, floor], [x0, y, floor]],
                [0, out, 0],
            );
            if fin {
                quad(
                    [[x0, y, floor], [x1, y, floor], [x1, y, top], [x0, y, top]],
                    [0, out, 0],
                );
            }
        }
        // The generator writes the walls here for a plain body and after the loop for one with a footprint.
        if fin && patches.is_empty() {
            walls(&mut quad, k);
        }
    }
    if !patches.is_empty() {
        for (k, (_, fin)) in cells.iter().enumerate() {
            if *fin {
                walls(&mut quad, k);
            }
        }
    }
    for (x, out) in [(0.0, -1), (width, 1)] {
        for y in ys.windows(2) {
            quad(
                [
                    [x, y[0], 0.0],
                    [x, y[1], 0.0],
                    [x, y[1], floor],
                    [x, y[0], floor],
                ],
                [out, 0, 0],
            );
        }
    }
    quads
}

fn write_stl(quads: &[Quad]) -> Vec<u8> {
    use std::fmt::Write as _;
    let mut out = String::from("solid heatsink\n");
    for ([a, b, c, d], [nx, ny, nz]) in quads {
        for triangle in [[a, b, c], [a, c, d]] {
            let _ = write!(
                out,
                "  facet normal {:.6} {:.6} {:.6}\n    outer loop\n",
                f64::from(*nx),
                f64::from(*ny),
                f64::from(*nz)
            );
            for [x, y, z] in triangle {
                let _ = writeln!(out, "      vertex {x:.6} {y:.6} {z:.6}");
            }
            out.push_str("    endloop\n  endfacet\n");
        }
    }
    out.push_str("endsolid heatsink\n");
    out.into_bytes()
}

/// The same shape, every length times `factor`. No digit is dropped, so corners that met still meet.
fn scaled(triangles: &[Triangle], factor: f64) -> Vec<u8> {
    use std::fmt::Write as _;
    let mut out = String::from("solid part\n");
    for triangle in triangles {
        // A normal of zero leaves the direction to the order of the corners.
        out.push_str("  facet normal 0 0 0\n    outer loop\n");
        for corner in triangle {
            let [x, y, z] = corner.map(|value| value * factor);
            let _ = writeln!(out, "      vertex {x:?} {y:?} {z:?}");
        }
        out.push_str("    endloop\n  endfacet\n");
    }
    out.push_str("endsolid part\n");
    out.into_bytes()
}

fn bounds(triangles: &[Triangle]) -> ([f64; 3], [f64; 3]) {
    let mut low = [f64::INFINITY; 3];
    let mut high = [f64::NEG_INFINITY; 3];
    for corner in triangles.iter().flatten() {
        for axis in 0..3 {
            low[axis] = low[axis].min(corner[axis]);
            high[axis] = high[axis].max(corner[axis]);
        }
    }
    (low, high)
}

/// A point inside a closed shape: halfway between its largest triangle and the next face straight below that.
fn inside(triangles: &[Triangle]) -> Option<[f64; 3]> {
    let size = |triangle: &Triangle| dot(normal(triangle), normal(triangle));
    let largest = triangles
        .iter()
        .max_by(|a, b| size(a).total_cmp(&size(b)))?;
    let outward = normal(largest);
    let length = dot(outward, outward).sqrt();
    let down = outward.map(|value| -value / length);
    let from: [f64; 3] =
        std::array::from_fn(|axis| (largest[0][axis] + largest[1][axis] + largest[2][axis]) / 3.0);
    let depth = triangles
        .iter()
        .filter_map(|triangle| hit(from, down, triangle))
        .filter(|depth| *depth > 0.0)
        .min_by(f64::total_cmp)?;
    Some(std::array::from_fn(|axis| {
        from[axis] + 0.5 * depth * down[axis]
    }))
}

/// How far along `way` a line from `from` meets a triangle that faces away from it (Möller and Trumbore).
fn hit(from: [f64; 3], way: [f64; 3], [a, b, c]: &Triangle) -> Option<f64> {
    let (one, two) = (minus(*b, *a), minus(*c, *a));
    let p = cross(way, two);
    let det = dot(one, p);
    // A face that is left through its inside points along the line.
    if dot(cross(one, two), way) <= 0.0 {
        return None;
    }
    let s = minus(from, *a);
    let u = dot(s, p) / det;
    let q = cross(s, one);
    let v = dot(way, q) / det;
    (u >= 0.0 && v >= 0.0 && u + v <= 1.0).then(|| dot(two, q) / det)
}

/// Twice the area along the outward normal.
fn normal([a, b, c]: &Triangle) -> [f64; 3] {
    cross(minus(*b, *a), minus(*c, *a))
}

fn minus(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

// ------------------------------------------------------------------------------------------------------ the full file

/// The speed of the air in the channels [m/s] and its Reynolds number, as the solver will find them: the channels and
/// the leak are sharp-edged openings side by side, and the fan's pressure falls in a straight line with its flow.
fn draught(part: &Part, fan: &Fan, channel: &Channel) -> (f64, f64) {
    let density = 101_325.0 / (287.05 * f64::midpoint(part.room.0, part.room.1));
    let open = channel.open + fan.leak_m2;
    let square = 0.5 * density / (fs_airflow::SHARP_EDGED_ORIFICE_CD * open).powi(2);
    let (flow, pressure) = (fan.flow * fan.speed, fan.pressure * fan.speed * fan.speed);
    let slope = pressure / flow;
    let delivered = ((slope * slope + 4.0 * square * pressure).sqrt() - slope) / (2.0 * square);
    let speed = delivered / open;
    (speed, density * speed * channel.across / 1.846e-5)
}

/// The Rayleigh number of still air along 1 m of a surface that is `rise` hotter than the room; it grows with the
/// length cubed.
fn rayleigh(room: f64, rise: f64) -> f64 {
    let film = room + 0.5 * rise;
    let viscosity = AIR_VISCOSITY * 287.05 * film / 101_325.0;
    9.806_65 / film * rise * AIR_PRANDTL / (viscosity * viscosity)
}

/// The coefficient of one upright plate [W/(m2 K)], as the solver takes it. Nothing where its law ends.
fn upright(high: f64, room: f64, rise: f64) -> f64 {
    let inputs = CorrelationInputs::natural(rayleigh(room, rise) * high.powi(3), AIR_PRANDTL);
    evaluate(PLATE, inputs).map_or(0.0, |found| found.evidence().value * AIR_CONDUCTS / high)
}

/// The same for upright fins beside each other on a plate. None where each stands as if it were alone.
fn beside(fins: &Fins, room: f64, rise: f64) -> Option<f64> {
    let group = rayleigh(room, rise) * fins.gap.powi(4) / (fins.high * fins.base[1]).sqrt();
    let nusselt = if group < 250.0 {
        0.0929 * group.sqrt()
    } else {
        0.2413 * group.cbrt()
    };
    (fins.count > 1 && group < 1e6).then(|| nusselt * AIR_CONDUCTS / fins.gap)
}

/// How much hotter than the room a part gets that has to lose `watts`, when it loses `lost` at a given rise [K].
fn hotter(watts: f64, lost: impl Fn(f64) -> f64) -> f64 {
    let (mut low, mut high) = (0.0, 5_000.0);
    for _ in 0..80 {
        let middle = f64::midpoint(low, high);
        if lost(middle) < watts {
            low = middle;
        } else {
            high = middle;
        }
    }
    high
}

/// # Errors
/// A part whose height is not known, or one that the law of an upright plate does not cover.
fn calm(part: &Part, line: &Line) -> Result<Calm, Refused> {
    let Some(fins) = part.body.made else {
        return Err(line.refused(
            "a shape from a file does not say how high it stands in still air and how far its fins are apart",
            "describe it by `base` and `fins`, or state the heat transfer coefficient, for example `air 20 C, 5 W/m2K`",
        ));
    };
    let [width, long, floor] = fins.base;
    let plate = |rise: f64| upright(long, part.inlet, rise);
    let shines = part.skin.as_ref().map_or(0.0, |skin| skin.black[1]);
    let rise = part.warms(plate, shines, part.inlet);
    let film = plate(rise);
    if film <= 0.0 {
        return Err(line.refused(
            "no law here covers still air along a part of this size and heat",
            "check the length of the base and the watts, or state the heat transfer coefficient, for example `air 20 C, 5 W/m2K`",
        ));
    }
    let share = beside(&fins, part.inlet, rise).map(|close| close / film);
    let crowd = share.filter(|share| *share < 1.0 - PLATE_SHARE).map(|_| {
        let whole = |rise: f64| beside(&fins, part.inlet, rise).unwrap_or_else(|| plate(rise));
        let between = |rise: f64| part.between(&fins, rise);
        let laws: [(&'static str, &dyn Fn(f64) -> f64); 2] =
            [(FINNED_SOURCE, &whole), (PARALLEL_SOURCE, &between)];
        let mut found = laws.map(|(law, film)| {
            let rise = part.warms(film, shines, part.inlet);
            Crowd {
                law,
                rise,
                film: film(rise),
            }
        });
        found.sort_by(|one, other| other.rise.total_cmp(&one.rise));
        found
    });
    // A part cannot radiate more than a black box around it, whatever its fins look like.
    let high = floor + fins.high;
    let covered: f64 = part
        .sources
        .iter()
        .filter_map(Source::face)
        .filter(|patch| patch.name == FOOTPRINT || SIDES.contains(&patch.name.as_str()))
        .map(|patch| part.body.area(patch))
        .sum();
    let around = 2.0 * (width * long + long * high + width * high) - covered;
    let shine = match crowd {
        Some([taken, _]) => taken.rise - part.warms(|_| taken.film, around, part.inlet),
        None => rise - part.warms(plate, around, part.inlet),
    };
    Ok(Calm {
        rise,
        film,
        share,
        crowd,
        shine,
    })
}

/// What the card of a law allows for the error of the law, and whether anybody measured that.
fn allows(law: CorrelationId) -> String {
    let card = correlation_catalog()
        .into_iter()
        .find(|card| card.id == law);
    card.map_or_else(String::new, |card| {
        let percent = card.model.discrepancy_rel * 100.0;
        match card.discrepancy_basis {
            DiscrepancyBasis::AnalyticIdealLimit => String::new(),
            DiscrepancyBasis::EngineeringAllowance => {
                format!(" ({percent:.0} percent for its error is an allowance, not a measurement)")
            }
            DiscrepancyBasis::MeasuredLevelBCrossCode => {
                format!(
                    " ({percent:.0} percent for its error is its distance from other calculations)"
                )
            }
        }
    })
}

/// The law for the heat that air takes from a channel at this Reynolds number. The passages between fins are narrow
/// slots that the air enters at one speed; the law of a round pipe with developed flow gives them too little.
fn law(reynolds: f64, channel: &Channel) -> Result<CorrelationId, (String, String)> {
    if reynolds <= 2_300.0 {
        Ok(match channel.shape {
            Some(_) => CorrelationId::RectangularDuctLaminarCwtCombinedEntry,
            None => CorrelationId::CircularDuctHausen,
        })
    } else if reynolds >= 3_000.0 {
        Ok(CorrelationId::GnielinskiDeveloping)
    } else {
        Err((
            format!(
                "the air in the channels would be between smooth and turbulent (Reynolds number {reynolds:.0}), and no law here covers 2300 to 3000"
            ),
            "take a weaker or a stronger fan, or another gap between the fins, or state the heat transfer coefficient you expect: `air 20 C, 25 W/m2K`"
                .to_owned(),
        ))
    }
}

fn quote(text: &str) -> String {
    format!("\"{}\"", text.replace('\\', "/").replace('"', "'"))
}

fn vector(values: [f64; 3], unit: &str) -> String {
    format!(
        "(vec3 {:?}{unit} {:?}{unit} {:?}{unit})",
        values[0], values[1], values[2]
    )
}

/// The project in the exact spelling the solver reads. `refined` measures the error of the mesh by solving on three.
///
/// # Errors
/// What cannot be solved, and what to write instead.
fn full_text(part: &Part, refined: bool) -> Result<String, (String, String)> {
    let body = &part.body;
    let assign = |target: &str, selector: &str| {
        format!(
            "(assign :artifact \"shape\" :target {} :length-unit \"m\" :selector {selector} :allow-overlap true)",
            quote(target)
        )
    };
    let boxed = |patch: &Patch| {
        format!(
            "(box :min {} :max {} :tolerance {:?})",
            vector(patch.low.map(|value| value * body.metres), ""),
            vector(patch.high.map(|value| value * body.metres), ""),
            body.slack * body.metres
        )
    };
    let (_, high) = bounds(&body.triangles);
    let mut assigns = assign(
        "body",
        &format!(
            "(half-space :normal (vec3 1.0 0.0 0.0) :offset {:?} :side at-most :tolerance 0.0)",
            high[0].abs() * body.metres * 2.0 + 1.0
        ),
    );
    let mut faces = String::new();
    let mut laws = String::new();
    let mut surface = |name: &str, shown: &str, patch: &Patch| {
        assigns += &assign(name, &boxed(patch));
        faces += &format!(
            "(surface :parent \"part\" :name {} :display {})",
            quote(name),
            quote(shown)
        );
    };
    let mut heat = String::new();
    for (at, source) in part.sources.iter().enumerate() {
        let region = match source.face() {
            None => "body".to_owned(),
            Some(patch) if part.sources.len() == 1 => {
                surface("source", "Where the heat enters", patch);
                "source".to_owned()
            }
            Some(patch) => {
                let name = format!("source-{}", at + 1);
                surface(
                    &name,
                    &format!("Where the heat of source {} enters", at + 1),
                    patch,
                );
                name
            }
        };
        heat += &format!(
            "(dissipation :region \"{region}\" :watts {:?}W :duty 1.0)",
            source.watts
        );
    }
    let mut closed = String::new();
    for (at, patch) in part.insulated.iter().enumerate() {
        let name = format!("insulated-{}", at + 1);
        surface(&name, &format!("Insulated: {}", patch.name), patch);
        closed += &format!(
            "(heat-flux :target {} :outward-flux 0.0W*m^-2)",
            quote(&name)
        );
    }
    let cooling = match &part.air {
        Air::Film(film) => {
            let error = film.error.map_or_else(String::new, |share| {
                format!(" :coefficient-error {share:?}")
            });
            laws += &format!(
                "(convection :target \"body\" :coefficient {:?}W*m^-2*K^-1 :reference-temperature {:?}K{error})",
                film.coefficient, part.inlet
            );
            "(fans) (vents) (leakage :watts 0.0W)".to_owned()
        }
        Air::Still => {
            let high = body.made.map_or(0.0, |fins| fins.base[1]);
            laws += &format!(
                "(natural-convection :target \"body\" :characteristic-length {high:?}m :ambient-temperature {:?}K :correlation {})",
                part.inlet,
                quote(PLATE.name())
            );
            "(fans) (vents) (leakage :watts 0.0W)".to_owned()
        }
        Air::Fan(fan) => {
            let channel = part.channel.unwrap_or(Channel {
                across: 0.0,
                open: 0.0,
                long: 0.0,
                shape: None,
            });
            let (_, reynolds) = draught(part, fan, &channel);
            let law = law(reynolds, &channel)?;
            let law = match channel.shape {
                Some(shape) if law == CorrelationId::RectangularDuctLaminarCwtCombinedEntry => {
                    format!(
                        "(rectangular-channel :card {} :aspect-ratio {shape:?})",
                        quote(law.name())
                    )
                }
                _ => quote(law.name()),
            };
            laws += &format!(
                "(airflow-convection :target \"body\" :branch \"body\" :order 0 :inlet-temperature {:?}K \
                 :hydraulic-diameter {:?}m :flow-area {:?}m^2 :channel-length {:?}m :correlation {law})",
                part.inlet, channel.across, channel.open, channel.long
            );
            format!(
                "(fans) (vents (vent :region \"body\" :area {:?}m^2)) (leakage :watts 0.0W) \
                 (airflow-leakage :area {:?}m^2) (fan-system :banks (banks (bank :id \"fan\" :count 1 \
                 :arrangement \"series\" :speed-ratio {:?} :speed-domain-lo 0.5 :speed-domain-hi 2.0 :curve \
                 (curve :pressure-tolerance-rel 0.05 :tolerance-basis \"manufacturer\" :source \"a straight line between \
                 the free flow and the blocked pressure of the short file; not a measured curve\" \
                 :source-id \"short-form-fan\" :min-flow 1e-5m^3/s :points (points \
                 (point :flow 0.0m^3/s :static-pressure {:?}Pa) (point :flow {:?}m^3/s :static-pressure 0.0Pa))))) \
                 :topology (topology single))",
                channel.open, fan.leak_m2, fan.speed, fan.pressure, fan.flow
            )
        }
    };
    laws += &closed;
    let radiation = part.skin.as_ref().map_or_else(String::new, |skin| {
        format!(
            " :radiation (radiation :surfaces (surfaces (surface :name \"finish\" :target \"body\" :card \"{}\" \
             :query-temperature {room:?}K :reservoir-temperature {room:?}K)) :max-iterations 128 \
             :temperature-tolerance 1e-8K :heat-tolerance 1e-7W :relaxation 0.5)",
            skin.card,
            room = part.inlet,
        )
    });
    let card = &part.material;
    let conditions = if card.conditions.is_empty() {
        String::new()
    } else {
        format!(
            " :query-at {}",
            fs_project::conditions_row(&card.conditions)
        )
    };
    // As far as the card goes: up, so that a part that gets too hot is told how much too hot; down, because a coarse mesh
    // can put a strongly cooled corner a little below the air, and the solver stops at the end of the range.
    let (lowest, hottest) = card.reach(part.room.0, part.limit);
    let (solves, memory) = if refined {
        ("ladder", 2_u64 << 30)
    } else {
        ("auto", 1 << 28)
    };
    let offset = SURFACE_OFFSET_M + part.body.off;
    let meshed = if part.body.off > 0.0 {
        "; the facets laid on the round faces of the STEP file add to it"
    } else {
        ""
    };
    let text = format!(
        "(fsim-project :version {version} (metadata :name \"heatsink\" :created \"not stated\" :context-of-use {context} \
         :intended-decision \"does the hottest point stay below the limit\" :decision-gate \"scoping-estimate\" \
         :consequence \"advisory\") (versions :schema {version} :constellation \"{zeros}\" :workspace \"{ones}\") \
         (seeds :root 0x7) (budgets :solve-time 3000.0s :memory-bytes {memory} :accuracy-rel 0.01) \
         (capabilities \"thermal.conduction-solve\") (units :storage \"si-base\" :display \"engineering\") \
         (geometry (artifact :role \"shape\" :format \"stl\" :source-hash \"{hash:016x}\" :parser \"0.0.1\" \
         :surface-offset-m {offset:?} :offset-basis \"drawing-general-tolerance\" :offset-source \
         \"ISO 2768-m allows 0.1 mm on sizes from 0.5 to 3 mm, half of it on each surface; no drawing was read{meshed}\")) \
         (assignments {assigns}) (assembly (assembly-decl :name \"assembly\" :display \"Assembly\") \
         (part :parent \"assembly\" :name \"part\" :display \"Heatsink\") \
         (region :parent \"part\" :name \"body\" :display \"The whole part\") {faces}) \
         (materials (binding :region \"body\" :card \"{card_hash}\" :state {state} :temp-lo {lowest:?}K \
         :temp-hi {hottest:?}K :source \"short file\" :conductivity-tolerance-rel {tolerance:?} \
         :tolerance-basis \"source-discrepancy\" :tolerance-source {tolerance_source}{conditions})) (interface-cards) \
         (power {heat}) \
         (cooling {cooling} (conduction :adiabatic-remainder false :regions (regions (region :name \"body\" :seed {seed})) \
         :boundaries (boundaries {laws}){radiation})) (envelope :ambient-lo {coldest:?}K :ambient-hi {warmest:?}K :pressure 101325.0Pa) \
         (requirements (t-limit :qoi \"temperature-max\" :class \"surface\" :region \"body\" :direction \"at-most\" \
         :limit {limit:?}K :margin {spare:?}K :source-kind \"user-declaration\" :source-document \"short file\" \
         :source-version \"1\" :source-locator {keep} :safety-factor 1.0 :safety-source-kind \"user-declaration\" \
         :safety-source-document \"short file\" :safety-source-version \"1\" :safety-source-locator \"keep\" \
         :severity \"reliability-derating\")) (solver :fidelity \"{solves}\" :tolerance-rel 1e-6) \
         (outputs (qoi :name \"temperature-max\" :kind \"scalar\")))",
        version = fs_project::FSIM_VERSION,
        context = quote(&format!(
            "written by `frankensim run` from a short file with BLAKE3 hash {}",
            part.short_hash
        )),
        zeros = "0".repeat(64),
        ones = "1".repeat(40),
        hash = crate::beside::fnv1a64(&body.stl),
        card_hash = card.card,
        state = quote(&card.state),
        coldest = part.room.0,
        warmest = part.room.1,
        tolerance = part.tolerance.0,
        tolerance_source = quote(&part.tolerance.1),
        seed = vector(body.inside, "m"),
        limit = part.limit,
        spare = part.spare,
        keep = quote(&part.joint.map_or_else(
            || "keep".to_owned(),
            |joint| format!("keep, less {:.2} K across the joint", joint.rise)
        )),
    );
    let fault = |what: String| {
        (
            format!("the full file cannot be read back: {what}"),
            "this is a fault of the short form; please report the short file".to_owned(),
        )
    };
    let decoded =
        fs_project::parse_sexpr_lenient(&text).map_err(|error| fault(error.to_string()))?;
    match decoded.findings().first() {
        None => Ok(decoded.canonical),
        Some(found) => Err(fault(format!("{} [{}]", found.what, found.code))),
    }
}

// ------------------------------------------------------------------------------------------------- what was left open

/// Fill in what the lines left open, and add what every heatsink run leaves out.
fn assumptions(part: &Part, calm: Option<Calm>, assumed: &mut Vec<Assumed>) {
    let tried = |label: String, change: &dyn Fn(&mut Part)| {
        let mut other = part.clone();
        change(&mut other);
        (label, full_text(&other, false).map_err(|why| why.0))
    };
    if let (Air::Fan(fan), Some(channel)) = (&part.air, &part.channel) {
        for open in assumed.iter_mut() {
            let set = |factor: f64, pressure: bool| {
                move |other: &mut Part| {
                    if let Air::Fan(fan) = &mut other.air {
                        let value = if pressure {
                            &mut fan.pressure
                        } else {
                            &mut fan.leak_m2
                        };
                        *value *= factor;
                    }
                }
            };
            match open.what {
                "fan pressure" => {
                    open.value = format!("{} Pa when nothing gets through", fan.pressure);
                    open.source = FAN_PRESSURE_SOURCE.to_owned();
                    open.write = "`air 20 C, fan 2 L/s, 42 Pa`";
                    open.effect = Effect::Try(vec![
                        tried("half of it".to_owned(), &set(0.5, true)),
                        tried("twice as much".to_owned(), &set(2.0, true)),
                    ]);
                }
                "leak" => {
                    open.value = format!(
                        "{:.2} cm2 for air that passes beside the channels",
                        fan.leak_m2 * 1e4
                    );
                    open.source =
                        "one seventh of the open channels, the share in examples/heatsink-fan; not measured".to_owned();
                    open.write = "`air 20 C, fan 2 L/s, leak 1 cm2`";
                    open.effect = Effect::Try(vec![
                        tried("half of it".to_owned(), &set(0.5, false)),
                        tried("twice as much".to_owned(), &set(2.0, false)),
                    ]);
                }
                _ => {}
            }
        }
        let (speed, reynolds) = draught(part, fan, channel);
        // Friction of smooth flow (64/Re) or Blasius, against the loss of a sharp-edged opening.
        let friction = if reynolds <= 2_300.0 {
            64.0 / reynolds
        } else {
            0.316 * reynolds.powf(-0.25)
        };
        let share =
            friction * channel.long / channel.across * fs_airflow::SHARP_EDGED_ORIFICE_CD.powi(2);
        assumed.push(Assumed {
            what: "resistance of the channels",
            value: format!("that of a sharp-edged opening, so the air moves at {speed:.2} m/s"),
            source: "the flow network of this program (discharge coefficient 0.61)".to_owned(),
            write: "`air 20 C, 25 W/m2K` when the heat transfer coefficient is known",
            effect: Effect::Said(format!(
                "friction along the channels is left out; it would add about {:.0} % to their resistance",
                share * 100.0
            )),
        });
        assumed.push(Assumed {
            what: "heat transfer law",
            value: law(reynolds, channel).map_or_else(
                |why| why.0,
                |law| format!("{} at a Reynolds number of {reynolds:.0}", law.name()),
            ),
            source: format!(
                "the published law that covers this flow{}{}",
                if channel.shape.is_none() && reynolds <= 2_300.0 {
                    " in a round pipe, because the `channel` line gives no shape; in narrow slots between fins the air takes up a fifth to a half more heat"
                } else {
                    ""
                },
                law(reynolds, channel).map_or_else(|_| String::new(), allows)
            ),
            write: "`air 20 C, 25 W/m2K` when the heat transfer coefficient is known",
            effect: Effect::Budget("model-form"),
        });
    }
    if let (Some(calm), Some(fins)) = (calm, part.body.made) {
        assumed.push(Assumed {
            what: "how it stands",
            value: format!(
                "upright, {:.0} mm high, with the fins running up and down and open air below and above",
                fins.base[1] * 1e3
            ),
            source: "the way to stand in still air; no line says otherwise".to_owned(),
            write: "`air 20 C, 4 W/m2K` with the coefficient of another position",
            effect: Effect::Said("lying down, turned on its side or boxed in it can get hotter".to_owned()),
        });
        assumed.push(match calm.crowd {
            Some([least, most]) => Assumed {
                what: "heat transfer law",
                value: format!(
                    "{:.1} to {:.1} W/(m2 K) on every cooled face; the nominal value is the midpoint",
                    least.film * (1.0 - PLATE_SHARE),
                    most.film * (1.0 + PLATE_SHARE)
                ),
                source: format!(
                    "{:.1} mm apart the fins stand in each other's warm air, so the law of one upright plate does not hold; {} \
                     gives {:.1}, {} gives {:.1}, and the range includes a {:.0} percent engineering allowance beyond both estimates",
                    fins.gap * 1e3,
                    least.law,
                    least.film,
                    most.law,
                    most.film,
                    PLATE_SHARE * 100.0
                ),
                write: "`air 20 C, 5 W/m2K, 10 %` when the heat transfer coefficient is known",
                effect: Effect::Budget("model-form"),
            },
            None => Assumed {
                what: "heat transfer law",
                value: format!(
                    "{}: every cooled face like one upright plate, {:.1} W/(m2 K) at {:.0} C above the room",
                    PLATE.name(),
                    calm.film,
                    calm.rise
                ),
                source: match calm.share {
                    Some(share) => format!(
                        "the published law for still air{}; {FINNED_SOURCE} gives {:.0} % of it for fins {:.1} mm apart",
                        allows(PLATE),
                        share * 100.0,
                        fins.gap * 1e3
                    ),
                    None => format!(
                        "the published law for still air{}; no fin stands close to another",
                        allows(PLATE)
                    ),
                },
                write: "`air 20 C, 5 W/m2K` when the heat transfer coefficient is known",
                effect: Effect::Budget("model-form"),
            },
        });
    }
    if !part.faces_said && !part.insulated.is_empty() {
        // First, because it is usually worth the most.
        let faces = Assumed {
            what: "the other faces",
            value: "no heat leaves by the bottom, the sides and the ends, only by the channels and the tips of the fins".to_owned(),
            source: "the fan's air does not pass them, and this is the safe side".to_owned(),
            write: "`insulated none` to cool every face alike, or some of `bottom, sides, ends`",
            effect: Effect::Try(vec![tried("every face cooled alike".to_owned(), &|other| {
                other.insulated.clear();
            })]),
        };
        assumed.insert(0, faces);
    } else if !part.faces_said {
        let around = outside_the_channels(&part.body, &part.sources);
        assumed.push(Assumed {
            what: "the other faces",
            value: "every face where no heat enters is cooled alike".to_owned(),
            source: "the simplest reading; no line says otherwise".to_owned(),
            write: "`insulated bottom, sides, ends`, or some of them",
            effect: if around.is_empty() {
                Effect::Said("a face that touches something warm or stands in a dead corner makes the part hotter".to_owned())
            } else if let Some(shiny) = &part.skin {
                // Fewer faces radiate differently, which would take a card of its own.
                let mut other = part.clone();
                other.insulated.clone_from(&around);
                other.skin = skin(&other, shiny.finish.clone()).ok();
                let hotter = other.settles(part.inlet)[1] - part.settles(part.inlet)[1];
                Effect::Said(format!(
                    "with only the channels and the tips of the fins cooled the part would be about {hotter:.0} C hotter"
                ))
            } else {
                Effect::Try(vec![tried("only the channels and the tips of the fins cooled".to_owned(), &|other| {
                    other.insulated.clone_from(&around);
                })])
            },
        });
    }
    if part.room.0 == part.room.1 {
        assumed.push(Assumed {
            what: "the room",
            value: format!("always at {}", celsius(part.inlet)),
            source: "the `air` line gives one temperature".to_owned(),
            write: "`room 20 to 40 C`",
            effect: Effect::Said(
                "each degree more in the room makes every point one degree hotter".to_owned(),
            ),
        });
    }
    let most = part
        .sources
        .iter()
        .filter_map(|source| Some(source.watts / part.body.area(source.face()?)))
        .reduce(f64::max);
    if let (Some(flux), None) = (most, part.joint) {
        let [low, high] = GREASE_75_UM.map(|layer| flux * layer);
        let several = part.sources.len() > 1;
        assumed.push(Assumed {
            what: "the contact with the source",
            value: "perfect, with the heat spread evenly over it".to_owned(),
            source: "nothing says what is between the two, so the answer is for the metal".to_owned(),
            write: if several {
                "a lower limit; `joint` takes one source only"
            } else {
                "`joint 75 um, 1.3 W/(m K), 30 %` for a paste or a pad; then the answer is for the source"
            },
            effect: Effect::Said(format!(
                "75 um of grease make the source{} {low:.2} to {high:.2} C hotter than the metal it touches, by {GREASE_SOURCE}",
                if several { " with the most heat on its area" } else { "" }
            )),
        });
    }
    assumed.push(Assumed {
        what: "the size of the part",
        value: format!(
            "every surface within {} mm of where it is drawn",
            figure((SURFACE_OFFSET_M + part.body.off) * 1e3)
        ),
        source: if part.body.off > 0.0 {
            format!(
                "ISO 2768-m for sizes from 0.5 to 3 mm, 0.05 mm, and {} mm for the facets on the round faces; no drawing was read",
                figure(part.body.off * 1e3)
            )
        } else {
            "ISO 2768-m for sizes from 0.5 to 3 mm; no drawing was read".to_owned()
        },
        write: "`surface-offset-m` in the full file",
        effect: Effect::Budget("geometry"),
    });
    assumed.push(Assumed {
        what: "time",
        value: "the heat has been on until nothing changes any more".to_owned(),
        source: "the line gives watts and no times".to_owned(),
        write: "a pulse takes the full file: see examples/heatsink-fan/heatsink-fan-pulse.fsim",
        effect: Effect::Said("before that the part is cooler than shown".to_owned()),
    });
    if let Some(skin) = &part.skin {
        let own = if calm.is_none() && matches!(part.air, Air::Film(_)) {
            "; the coefficient of the `air` line is taken for the air alone"
        } else {
            ""
        };
        assumed.push(Assumed {
            what: "the surface",
            value: format!(
                "a flat piece has an emissivity of {:.2} over all directions and at every temperature, and all cooled faces together {:.2}, because the fins see each other",
                skin.finish.gray[1], skin.emissivity
            ),
            source: format!("{}{own}", skin.finish.source),
            write: "`surface emissivity 0.85, 10 %` when somebody measured it",
            effect: Effect::Budget("surface"),
        });
        assumed.push(Assumed {
            what: "what the part radiates to",
            value: "walls all around, far away and as warm as the air".to_owned(),
            source: "the simplest reading; no line says otherwise".to_owned(),
            write: "the full file takes another temperature",
            effect: Effect::Said(
                "the sun or something hot nearby makes the part hotter".to_owned(),
            ),
        });
        return;
    }
    assumed.push(Assumed {
        what: "radiation",
        value: "none".to_owned(),
        source: "the colour and the finish of the surface are not given".to_owned(),
        write: if part.body.made.is_some() && !matches!(part.air, Air::Fan(_)) {
            "`surface black anodized`, or `surface emissivity 0.85, 10 %`"
        } else {
            "the full file takes an emissivity card"
        },
        effect: calm.map_or_else(
            || {
                Effect::Said(
                    "it would only cool the part further when the room is no warmer than the air"
                        .to_owned(),
                )
            },
            |calm| Effect::Cooler(calm.shine),
        ),
    });
}

/// The faces with what happens there, and what happens on each triangle.
fn faces_of(part: &Part) -> (Vec<(Does, Face)>, Vec<Does>) {
    let heated: Vec<(usize, &Source, &Patch)> = part
        .sources
        .iter()
        .enumerate()
        .filter_map(|(at, source)| Some((at, source, source.face()?)))
        .collect();
    let body = &part.body;
    let bottom = if heated.iter().any(|(_, _, patch)| patch.name == FOOTPRINT) {
        REST
    } else {
        "bottom"
    };
    let mut rows: Vec<(Does, Face)> = Vec::new();
    let mut colours = Vec::with_capacity(body.triangles.len());
    for triangle in &body.triangles {
        let hot = heated
            .iter()
            .find(|(_, _, patch)| body.holds(patch, triangle));
        let closed = part
            .insulated
            .iter()
            .find(|patch| body.holds(patch, triangle));
        let (does, name) = match (hot, closed) {
            (Some((_, _, patch)), _) if part.sources.len() == 1 => {
                (Does::Heated, patch.name.clone())
            }
            (Some((at, _, _)), _) => (Does::Heated, format!("source {}", at + 1)),
            (None, Some(patch)) => (Does::Insulated, patch.name.clone()),
            (None, None) => (Does::Cooled, place_of(body, triangle, bottom).to_owned()),
        };
        colours.push(does);
        let area = body.area_of(triangle);
        match rows
            .iter_mut()
            .find(|(d, face)| *d == does && face.name == name)
        {
            Some((_, face)) => face.area_m2 += area,
            None => rows.push((
                does,
                Face {
                    name,
                    area_m2: area,
                    says: match does {
                        Does::Heated => hot.map_or_else(String::new, |(_, source, patch)| {
                            format!("{} W enter here{}", source.watts, body.middle_of(patch))
                        }),
                        Does::Cooled if part.skin.is_some() => {
                            "cooled by the air and by radiation".to_owned()
                        }
                        Does::Cooled => "cooled by the air".to_owned(),
                        Does::Insulated => "insulated".to_owned(),
                    },
                },
            )),
        }
    }
    rows.sort_by_key(|(does, _)| match does {
        Does::Heated => 0,
        Does::Cooled => 1,
        Does::Insulated => 2,
    });
    (rows, colours)
}

/// Where a cooled triangle is. `bottom` names the lowest face.
fn place_of(body: &Body, triangle: &Triangle, bottom: &'static str) -> &'static str {
    let Some(fins) = body.made else {
        return "all other faces";
    };
    let floor = fins.base[2];
    let low = triangle
        .iter()
        .map(|corner| corner[2])
        .fold(f64::INFINITY, f64::min);
    let high = triangle.iter().map(|corner| corner[2]).fold(0.0, f64::max);
    if high > floor + MICRON {
        "fins"
    } else if low > floor - MICRON {
        "base between the fins"
    } else if high < MICRON {
        bottom
    } else {
        "edges of the base"
    }
}

#[cfg(test)]
mod tests {
    use super::super::{KINDS, read};
    use super::*;

    /// The heatsink of `examples/heatsink-fan/heatsink-fan.fsim`, with its front closed.
    const PART: &str = "\
heatsink
material aluminum 6061-T6
base 80 x 60 x 5 mm
fins 4, 6 mm thick, 20 mm high, 12 mm apart, 8 mm from the edge
heat 3 W in the metal
air 20 C, fan 2 L/s, 120 Pa, speed 70 %, leak 1 cm2
room 20 to 40 C
insulated front
keep hottest point below 80 C, 5 C to spare
";

    fn part(text: &str) -> Result<Expanded, Refused> {
        read(Path::new("/nowhere/part.txt"), text)
    }

    fn whole(text: &str) -> Expanded {
        part(text).unwrap_or_else(|why| panic!("{why:?}\n{text}"))
    }

    /// `text` with the line that starts with `key` replaced, or left out.
    fn with(text: &str, key: &str, line: Option<&str>) -> String {
        let mut found = false;
        let mut out = String::new();
        for old in text.lines() {
            let ours = old.split_whitespace().next() == Some(key);
            found |= ours;
            match (ours, line) {
                (false, _) => out += &format!("{old}\n"),
                (true, Some(line)) => out += &format!("{line}\n"),
                (true, None) => {}
            }
        }
        assert!(found, "no line `{key}`");
        out
    }

    fn content<'a>(full: &'a Expanded, ending: &str) -> &'a [u8] {
        let found = full.files.iter().find(|(name, _)| name.ends_with(ending));
        &found.unwrap_or_else(|| panic!("no {ending}")).1
    }

    fn shape(stl: &[u8]) -> Vec<Triangle> {
        let soup = fs_io::stl::read_stl(stl).unwrap();
        (0..soup.triangles.len())
            .map(|at| soup.tri(at).map(|p| [p.x, p.y, p.z]))
            .collect()
    }

    fn cm2(full: &Expanded, name: &str) -> f64 {
        let face = full.faces.iter().find(|face| face.name == name);
        face.unwrap_or_else(|| panic!("no face `{name}` in {:?}", full.faces))
            .area_m2
            * 1e4
    }

    fn assumes(full: &Expanded, what: &str) -> bool {
        full.assumed.iter().any(|assumed| assumed.what == what)
    }

    #[test]
    fn the_shapes_are_the_shipped_ones() {
        let shipped = include_bytes!("../../../../examples/heatsink-fan/heatsink.stl");
        assert!(
            content(&whole(PART), ".stl") == shipped,
            "the plain heatsink differs"
        );

        let chip = whole(&with(PART, "heat", Some("heat 3 W on 20 x 20 mm")));
        let shipped = shape(include_bytes!(
            "../../../../examples/heatsink-fan/heatsink-chip.stl"
        ));
        // The shipped file also holds triangles without an area, where two of its cuts fall together.
        let solid: Vec<Triangle> = shipped
            .into_iter()
            .filter(|triangle| dot(normal(triangle), normal(triangle)) > 0.0)
            .collect();
        assert_eq!(shape(content(&chip, ".stl")), solid);
        assert!((cm2(&chip, "footprint") - 4.0).abs() < 1e-6);
        assert!((cm2(&chip, "rest of the bottom") - 44.0).abs() < 1e-6);
    }

    #[test]
    fn under_the_metal_means_the_bottom_and_on_the_metal_needs_an_assumption() {
        let heat = |line| whole(&with(PART, "heat", Some(line)));
        let under = heat("heat 3 W under the metal");
        let on = heat("heat 3 W on the metal");
        assert_eq!(under.faces, heat("heat 3 W under the base").faces);
        assert_eq!(on.faces, under.faces);
        assert_ne!(on.faces, heat("heat 3 W in the metal").faces);
        assert!(assumes(&on, "where the heat enters"));
        assert!(!assumes(&under, "where the heat enters"));
    }

    #[test]
    fn a_source_sits_where_its_line_says() {
        let heat = |lines: &str| with(PART, "heat", Some(lines));
        // Said or not, the middle is the middle.
        let unsaid = whole(&heat("heat 3 W on 20 x 20 mm"));
        let said = whole(&heat("heat 3 W on 20 x 20 mm at 40 x 30 mm"));
        assert_eq!(content(&unsaid, ".stl"), content(&said, ".stl"));
        assert_eq!(said.faces[0].says, "3 W enter here");
        // This used to heat the whole metal evenly.
        let left = whole(&heat("heat 3 W on the left of the body"));
        assert_eq!(left.faces, whole(&heat("heat 3 W on the left")).faces);

        let two =
            heat("heat 10 W on 12 x 12 mm at 20 x 30 mm\nheat 5 W on 8 x 10 mm at 76 x 15 mm");
        let full = whole(&two);
        let shape = shape(content(&full, ".stl"));
        for (name, watts, x, y, area) in [
            ("source 1", 10.0, [14.0, 26.0], [24.0, 36.0], 1.44),
            ("source 2", 5.0, [72.0, 80.0], [10.0, 20.0], 0.8),
        ] {
            assert!((cm2(&full, name) - area).abs() < 1e-6, "{name}");
            // The triangles of the bottom in that rectangle fill it.
            let near = |value: f64, [low, high]: [f64; 2]| {
                value * 1e3 > low - 1e-3 && value * 1e3 < high + 1e-3
            };
            let there: f64 = shape
                .iter()
                .filter(|triangle| {
                    triangle
                        .iter()
                        .all(|p| p[2] == 0.0 && near(p[0], x) && near(p[1], y))
                })
                .map(|triangle| 0.5 * dot(normal(triangle), normal(triangle)).sqrt() * 1e4)
                .sum();
            assert!((there - area).abs() < 1e-5, "{name}: {there} cm2 there");
            let region = name.replace(' ', "-");
            let project = std::str::from_utf8(content(&full, ".fsim")).unwrap();
            assert!(
                project.contains(&format!(
                    "(dissipation :region \"{region}\" :watts {watts:?}"
                )),
                "{project}"
            );
        }
        let second = full.faces.iter().find(|face| face.name == "source 2");
        assert_eq!(
            second.unwrap().says,
            "5 W enter here, its middle 76 x 15 mm from the left front corner of the base"
        );
        // The bottom around both, cooled or insulated.
        assert!((cm2(&full, REST) - (48.0 - 1.44 - 0.8)).abs() < 1e-6);
        let closed = whole(&with(&two, "insulated", Some("insulated bottom")));
        assert!((cm2(&closed, REST) - (48.0 - 1.44 - 0.8)).abs() < 1e-6);
        let face = closed.faces.iter().find(|face| face.name == REST);
        assert_eq!(face.unwrap().says, "insulated");
    }

    #[test]
    fn sources_that_cannot_be_meant_are_refused_with_their_line() {
        for (heat, what, fix) in [
            (
                "heat 3 W on 20 x 20 mm at 5 x 30 mm",
                "over the edge of the base of 80.0 x 60.0 mm",
                "its middle",
            ),
            // The size used to go to the middle of the bottom, whatever side stood beside it.
            (
                "heat 3 W on 20 x 20 mm at the front",
                "not on its front",
                "at 20 x 30 mm",
            ),
            // A place without a size used to be taken for the size.
            (
                "heat 3 W at 20 x 30 mm",
                "cannot tell where the heat",
                "20 x 20 mm at 20 x 30 mm",
            ),
            (
                "heat 3 W on the left and right",
                "names more than one side",
                "a line for each",
            ),
            (
                "heat 1 W on 8 x 8 mm\nheat 3 W on 20 x 20 mm",
                "the one on line 5 heat the same place",
                "at 20 x 30 mm",
            ),
            (
                "heat 1 W in the metal\nheat 3 W on 20 x 20 mm",
                "the one on line 5 heat the same place",
                "at 20 x 30 mm",
            ),
        ] {
            let text = with(PART, "heat", Some(heat));
            let why = part(&text).unwrap_err();
            let last = heat.lines().last();
            let number = 1 + text.lines().position(|line| Some(line) == last).unwrap();
            assert_eq!(why.line, Some(number), "{heat}: {why:?}");
            assert!(why.what.contains(what), "{heat}: {why:?}");
            assert!(why.fix.contains(fix), "{heat}: {why:?}");
        }
        let two = "heat 1 W on 8 x 8 mm at 20 x 30 mm\nheat 3 W on 20 x 20 mm at 60 x 30 mm";
        let text = with(PART, "heat", Some(&format!("{two}\njoint 0.4 K/W, 10 %")));
        let why = part(&text).unwrap_err();
        assert!(why.what.contains("a step of its own"), "{why:?}");
        assert!(why.fix.contains("watts times the K/W"), "{why:?}");
    }

    #[test]
    fn the_template_expands_and_its_faces_add_up() {
        // Unsaid, the fan cools the channels and the tips of the fins and nothing else.
        let unsaid = whole(KINDS[0].1);
        let channels = [
            ("fins", 6.0 * 20.0 * 60.0 + 4.0 * 6.0 * 60.0),
            ("base between the fins", (80.0 - 24.0) * 60.0),
        ];
        for (name, area) in channels {
            let found = cm2(&unsaid, name);
            assert!((found - area / 100.0).abs() < 1e-6, "{name}: {found} cm2");
        }
        let cooled = |full: &Expanded| {
            full.faces
                .iter()
                .filter(|face| face.says == "cooled by the air")
                .map(|face| face.area_m2)
                .sum::<f64>()
        };
        let area = channels.iter().map(|(_, area)| area * 1e-6).sum::<f64>();
        assert!((cooled(&unsaid) - area).abs() < 1e-9);
        assert_eq!(unsaid.assumed[0].what, "the other faces");
        assert_eq!(unsaid.tries(), 6);

        let full = whole(&format!("{}  insulated none\n", KINDS[0].1));
        assert!(cooled(&full) > cooled(&unsaid));
        for (name, area) in [
            ("bottom", 80.0 * 60.0),
            (
                "fins",
                4.0 * (2.0 * 20.0 * 60.0 + 2.0 * 6.0 * 20.0 + 6.0 * 60.0),
            ),
            ("edges of the base", 2.0 * (80.0 + 60.0) * 5.0),
            ("base between the fins", (80.0 - 24.0) * 60.0),
        ] {
            let found = cm2(&full, name);
            assert!((found - area / 100.0).abs() < 1e-6, "{name}: {found} cm2");
        }
        assert_eq!(full.faces.len(), 4);
        assert_eq!(full.faces[0].says, "3 W enter here");
        assert!(!assumes(&full, "the other faces"), "a line says it");
        for what in ["fan pressure", "leak", "the room", "radiation", "time"] {
            assert!(assumes(&full, what), "{what} is not listed");
        }
        // One solve to compare with, two values for the pressure and two for the leak.
        assert_eq!(full.tries(), 5);
        let picture = std::str::from_utf8(content(&full, ".svg")).unwrap();
        assert!(
            picture.contains("bottom: 48.00 cm2 (heat enters)"),
            "{picture}"
        );
    }

    #[test]
    fn a_line_left_out_is_asked_for_or_assumed() {
        for (key, says) in [
            ("material", "what it is made of"),
            ("base", "how large its base is"),
            ("fins", "what its fins look like"),
            ("heat", "how much heat goes in"),
            ("air", "how it is cooled"),
            ("keep", "how hot it may get"),
        ] {
            let why = part(&with(PART, key, None)).unwrap_err();
            assert!(why.what.contains(says), "{key}: {why:?}");
            assert!(why.fix.contains(&format!("`{key} ")), "{key}: {why:?}");
        }
        for (key, line, what) in [
            ("room", None, "the room"),
            ("insulated", None, "the other faces"),
            (
                "air",
                Some("air 20 C, fan 2 L/s, 120 Pa, speed 70 %"),
                "leak",
            ),
            (
                "air",
                Some("air 20 C, fan 2 L/s, speed 70 %, leak 1 cm2"),
                "fan pressure",
            ),
        ] {
            assert!(!assumes(&whole(PART), what), "{what}");
            assert!(assumes(&whole(&with(PART, key, line)), what), "{what}");
        }
    }

    #[test]
    fn a_line_that_cannot_be_meant_is_refused_with_its_number() {
        for (key, line, what, fix) in [
            ("base", "base 80 x 60 mm", "80 x 60 mm", "80 x 60 x 5 mm"),
            ("base", "base 80 x 0 x 5 mm", "more than zero", "check"),
            (
                "fins",
                "fins 20, 6 mm thick, 20 mm high",
                "do not fit",
                "fewer or thinner",
            ),
            ("fins", "fins 4, 20 mm high", "how thick", "6 mm thick"),
            ("heat", "heat 20 x 20 mm", "no watts", "3 W"),
            (
                "heat",
                "heat 3 W on 90 x 20 mm",
                "larger than the base",
                "width",
            ),
            ("air", "air 20 C", "what moves it", "fan 2 L/s"),
            (
                "air",
                "air 20 C, still, fan 2 L/s",
                "still and blown by a fan",
                "keep `still`",
            ),
            (
                "air",
                "air 20 C, fan 2 L/s, 25 W/m2K",
                "by a fan and by",
                "keep one",
            ),
            (
                "air",
                "air 20 C, fan 2 L/s, 120 Pa, speed 20 %",
                "out of range",
                "50 %",
            ),
            // Neither smooth nor turbulent: no law here covers it.
            (
                "air",
                "air 20 C, fan 2.7 L/s, 120 Pa, leak 1 cm2",
                "between smooth and turbulent",
                "W/m2K",
            ),
            ("room", "room 30 to 40 C", "never at the 20.0 C", "contain"),
            (
                "keep",
                "keep hottest point below 30 C",
                "not above the air at 40.0 C",
                "raise",
            ),
            ("insulated", "insulated bottom, lid", "`lid`", "bottom, top"),
            // Passed over, each of these would have got the answer to another question.
            (
                "keep",
                "keep hottest point above 75 C",
                "`above` means nothing here",
                "point below 75 C",
            ),
            ("keep", "keep average below 75 C", "`average`", "hottest"),
            ("keep", "keep metal below 75 C", "`metal`", "hottest"),
            (
                "keep",
                "keep hottest point below 80 C, 5 C to spare, 6 C to spare",
                "cannot read `6 C to spare`",
                "hottest",
            ),
            ("heat", "heat 3 W per fin", "`per`", "3 W under the base"),
            ("heat", "heat 3 W on 2 chips", "`chips`", "source"),
            ("heat", "heat 3 W, 50 %", "cannot read `50 %`", "3 W"),
            (
                "heat",
                "heat 3 W and 5 W under the base",
                "more than one power",
                "the sum",
            ),
            ("air", "air 20 C, no fan 2 L/s", "`no`", "still"),
            (
                "air",
                "air 20 C, 30 C, fan 2 L/s",
                "the same setting twice",
                "each setting once",
            ),
            (
                "fins",
                "fins 4 pins, 6 mm thick, 20 mm high",
                "`pins`",
                "thick",
            ),
            (
                "fins",
                "fins 4, 6 mm thick, 8 mm wide, 20 mm high",
                "cannot read `8 mm wide`",
                "6 mm thick",
            ),
            // The first size is the width, whatever is written beside it.
            (
                "base",
                "base 60 mm long x 80 mm wide x 5 mm",
                "`long`",
                "80 x 60 x 5 mm",
            ),
            ("room", "room 20 to 40 C outside", "`outside`", "20 to 40 C"),
        ] {
            let text = with(PART, key, Some(line));
            let why = part(&text).unwrap_err();
            let number = 1 + text.lines().position(|old| old == line).unwrap();
            assert_eq!(why.line, Some(number), "{line}: {why:?}");
            assert!(why.what.contains(what), "{line}: {why:?}");
            assert!(why.fix.contains(fix), "{line}: {why:?}");
        }
    }

    #[test]
    fn a_stated_coefficient_goes_straight_into_the_project() {
        let full = whole(&with(PART, "air", Some("air 20 C, 25 W/m2K")));
        let text = std::str::from_utf8(content(&full, ".fsim")).unwrap();
        assert!(text.contains(":coefficient 25.0kg·s^-3·K^-1"), "{text}");
        assert!(!text.contains("fan-system"), "{text}");
        assert!(!assumes(&full, "leak") && !assumes(&full, "heat transfer law"));
        // The solver takes the exact spelling only.
        fs_project::parse_sexpr_migrating(text).unwrap();
        // Nobody said how good it is, and the list says so.
        assert!(!text.contains("coefficient-error"), "{text}");
        assert!(assumes(&full, "heat transfer coefficient"));
    }

    #[test]
    fn the_reader_may_say_how_far_off_a_coefficient_is() {
        let full = whole(&with(PART, "air", Some("air 20 C, 25 W/m2K, 12.5 %")));
        let text = std::str::from_utf8(content(&full, ".fsim")).unwrap();
        fs_project::parse_sexpr_migrating(text).unwrap();
        assert!((number_behind(text, " :coefficient-error ") - 0.125).abs() < 1e-12);
        assert!(!assumes(&full, "heat transfer coefficient"));
        for wrong in [
            "air 20 C, 25 W/m2K, 0 %",
            "air 20 C, 25 W/m2K, 100 %",
            "air 20 C, still, 10 %",
            "air 20 C, fan 2 L/s, 10 %",
            "air 20 C, 25 W/m2K, 10 %, 20 %",
            "air 20 C, 25 W/m2K, 30 W/m2K",
            "air 20 C, 25 W/m2K, still",
        ] {
            assert!(part(&with(PART, "air", Some(wrong))).is_err(), "{wrong}");
        }
    }

    /// A part that gets twice as hot as it may has to be told so, and not that a card ends at its limit.
    #[test]
    fn a_part_may_get_far_hotter_than_its_limit() {
        let ends = |text: &str| {
            let full = whole(text);
            let text = std::str::from_utf8(content(&full, ".fsim")).unwrap();
            [":temp-lo ", ":temp-hi "].map(|end| {
                let after = text.split(end).nth(1).unwrap();
                after[..after.find('K').unwrap()].parse::<f64>().unwrap()
            })
        };
        // The card of 6061-T6 covers 200 K to 589 K. The limit is 60 K above the air, so the range starts 60 K below it.
        let [low, high] = ends(&with(PART, "material", Some("material aluminum 6061-T6")));
        assert_eq!(high, 589.0);
        assert!((low - 233.15).abs() < 1e-9, "{low}");
        let stated = with(
            PART,
            "material",
            Some("material cast aluminum, 96 W/(m K), 15 %"),
        );
        let [low, high] = ends(&stated);
        assert_eq!(high, material::STATED_UP_TO);
        assert!(low < 293.0, "{low}");
        let black = with(
            PART,
            "air",
            Some("air 20 C, 8 W/m2K\nsurface black anodized"),
        );
        let full = whole(&black);
        let finish = full
            .files
            .iter()
            .find(|(file, _)| file.starts_with("surface-"));
        let (file, bytes) = finish.unwrap();
        assert!(material::holds_at(
            file,
            bytes,
            SURFACE_EMISSIVITY_PROPERTY,
            900.0
        ));
        assert!(!material::holds_at(
            file,
            bytes,
            SURFACE_EMISSIVITY_PROPERTY,
            1300.0
        ));
    }

    /// The solver's receipt for 6 W under the base of the template, with 150 cm2 cooled: 56.23295323795827 K above the
    /// room and 7.113266804133784 W/(m2 K).
    #[test]
    fn still_air_is_known_before_the_solve() {
        let rise = hotter(6.0, |rise| upright(0.06, 293.15, rise) * 0.015 * rise);
        assert!((rise / 56.232_953_237_958_27 - 1.0).abs() < 1e-8, "{rise}");
        let film = upright(0.06, 293.15, rise);
        assert!((film / 7.113_266_804_133_784 - 1.0).abs() < 1e-8, "{film}");
        let found = evaluate(PLATE, CorrelationInputs::natural(1e6, AIR_PRANDTL)).unwrap();
        assert_eq!(found.card().model.discrepancy_rel, PLATE_SHARE);
        // The same part with an emissivity of 0.85 on every cooled face: its mean wall in the solver's
        // receipt, which stops at a relative change of 1e-6.
        let rise = hotter(6.0, |rise| {
            let glow = (293.15 + rise).powi(4) - 293.15_f64.powi(4);
            upright(0.06, 293.15, rise) * 0.015 * rise + STEFAN_BOLTZMANN * 0.85 * 0.015 * glow
        });
        assert!((rise / 33.036_722_277_487_34 - 1.0).abs() < 1e-6, "{rise}");
    }

    /// The numbers are those of a second implementation, in Python.
    #[test]
    fn a_part_without_a_fan_stands_upright() {
        let full = whole(&with(PART, "air", Some("air 20 C, still")));
        let text = std::str::from_utf8(content(&full, ".fsim")).unwrap();
        fs_project::parse_sexpr_migrating(text).unwrap();
        for says in [
            "(natural-convection ",
            ":characteristic-length 0.06m",
            ":correlation \"convection.churchill-chu-vertical-plate\"",
        ] {
            assert!(text.contains(says), "no `{says}` in {text}");
        }
        assert!(
            !text.contains("fan-system") && !text.contains("(convection "),
            "{text}"
        );
        let row = |full: &Expanded, what: &str| {
            let found = full.assumed.iter().find(|assumed| assumed.what == what);
            found.unwrap_or_else(|| panic!("{what}")).clone()
        };
        let law = row(&full, "heat transfer law");
        assert!(law.value.contains("5.9 W/(m2 K) at 24 C above"), "{law:?}");
        assert!(
            law.source.contains("97 % of it for fins 12.0 mm apart"),
            "{law:?}"
        );
        assert!(
            law.source
                .contains("(20 percent for its error is an allowance, not a measurement)"),
            "{law:?}"
        );
        assert!(row(&full, "how it stands").value.contains("60 mm high"));
        let Effect::Cooler(most) = row(&full, "radiation").effect else {
            panic!("{:?}", full.assumed);
        };
        assert!((most - 10.141).abs() < 1e-3, "{most}");
        // A stated coefficient replaces the law. Asking for both is ambiguous.
        let own = whole(&with(PART, "air", Some("air 20 C, 5 W/m2K")));
        assert!(!assumes(&own, "heat transfer law"));
        let why = part(&with(PART, "air", Some("air 20 C, still, 5 W/m2K"))).unwrap_err();
        assert_eq!(why.line, Some(6));
        assert!(why.what.contains("both still air and a stated"));
        assert!(why.fix.contains("choose `still` or"));
    }

    /// The number behind `key` in a project file.
    fn number_behind(project: &str, key: &str) -> f64 {
        let after = project.split(key).nth(1);
        let after = after.unwrap_or_else(|| panic!("no `{key}` in {project}"));
        let end = after.find(|sign: char| !sign.is_ascii_digit() && sign != '.');
        after[..end.unwrap()].parse().unwrap()
    }

    /// The two coefficients are those of a second implementation, in Python.
    #[test]
    fn close_fins_in_still_air_get_the_range_two_laws_leave_open() {
        let whole_plates = ("whole finned plates", "between the fins");
        for (base, fins, watts, (least, most), (first, second)) in [
            (
                "base 80 x 60 x 5 mm",
                "fins 10, 3 mm thick, 20 mm high",
                3,
                (3.548_759, 4.694_139),
                whole_plates,
            ),
            (
                "base 100 x 100 x 5 mm",
                "fins 21, 1.5 mm thick, 10 mm high",
                5,
                (2.168_283, 2.576_074),
                (whole_plates.1, whole_plates.0),
            ),
        ] {
            let text = with(PART, "air", Some("air 20 C, still"));
            let text = with(&text, "insulated", None);
            let text = with(&text, "base", Some(base));
            let text = with(&text, "fins", Some(fins));
            let text = with(
                &text,
                "heat",
                Some(&format!("heat {watts} W under the base")),
            );
            let full = whole(&text);
            let project = std::str::from_utf8(content(&full, ".fsim")).unwrap();
            fs_project::parse_sexpr_migrating(project).unwrap();
            assert!(!project.contains("natural-convection"), "{project}");
            let taken = number_behind(project, "(convection :target \"body\" :coefficient ");
            let error = number_behind(project, " :coefficient-error ");
            // From a fifth below the one to a fifth above the other.
            let low = taken * (1.0 - error);
            let high = taken * (1.0 + error);
            assert!((low / (0.8 * least) - 1.0).abs() < 1e-5, "{low}");
            assert!((high / (1.2 * most) - 1.0).abs() < 1e-5, "{high}");
            let row = |what: &str| {
                let found = full.assumed.iter().find(|assumed| assumed.what == what);
                found.unwrap_or_else(|| panic!("{what}")).clone()
            };
            let law = row("heat transfer law");
            assert_eq!(law.effect, Effect::Budget("model-form"));
            let places = [first, second].map(|name| law.source.find(name).unwrap());
            assert!(places[0] < places[1], "{law:?}");
            assert!(law.source.contains("engineering allowance"), "{law:?}");
            // What comes after the law in the list is still there.
            row("how it stands");
            row("the other faces");
            row("time");
        }
        // Fins with room between them keep the law of one plate.
        let near = |fins: &str| {
            let text = with(PART, "air", Some("air 20 C, still"));
            let full = whole(&with(&text, "fins", Some(fins)));
            let project = std::str::from_utf8(content(&full, ".fsim")).unwrap();
            project.contains("(natural-convection ")
        };
        assert!(near("fins 4, 6 mm thick, 20 mm high"));
        assert!(!near("fins 10, 3 mm thick, 20 mm high"));
    }

    /// Of a channel 12 mm wide between fins 20 mm high and 60 mm long, and of a corner of those sizes: the closure of a
    /// box against the formula for two rectangles that share an edge.
    #[test]
    fn light_leaves_a_hollow_as_the_formula_for_a_corner_says() {
        let [channel, corner] = leaves(0.012, 0.02, 0.06).unwrap();
        assert!((channel / 1.008_180_242e-3 - 1.0).abs() < 1e-8, "{channel}");
        let formula = 0.032 * 0.06 - 2.0 * 2.356_737_871e-4;
        assert!((corner / formula - 1.0).abs() < 1e-8, "{corner}");
        assert!(leaves(0.0, 0.02, 0.06).is_none());
    }

    /// The numbers are those of a second implementation, in Python, with that formula for the corners.
    #[test]
    fn a_surface_radiates_as_much_as_its_fins_let_out() {
        let with_air = |air: &str| with(&with(PART, "air", Some(air)), "room", None);
        let row = |full: &Expanded, what: &str| {
            let found = full.assumed.iter().find(|assumed| assumed.what == what);
            found.unwrap_or_else(|| panic!("{what}")).clone()
        };
        let black = with_air("air 20 C, still\nsurface black anodized");
        let full = whole(&black);
        let text = std::str::from_utf8(content(&full, ".fsim")).unwrap();
        fs_project::parse_sexpr_migrating(text).unwrap();
        let file = "surface-black-anodized.fsmcdpk";
        let card = material::hash_of(file, content(&full, file)).unwrap();
        for says in [
            "(natural-convection ",
            ":radiation (radiation ",
            &format!(":target \"body\" :card \"{card}\""),
            ":reservoir-temperature 293.15K",
        ] {
            assert!(text.contains(says), "no `{says}` in {text}");
        }
        let surface = row(&full, "the surface");
        assert!(
            surface.value.contains("0.83 over all directions")
                && surface.value.contains("together 0.56"),
            "{surface:?}"
        );
        assert_eq!(surface.effect, Effect::Budget("surface"));
        let law = row(&full, "heat transfer law");
        assert!(law.value.contains("5.4 W/(m2 K) at 16 C above"), "{law:?}");
        assert!(!assumes(&full, "radiation"));

        for (text, worth) in [
            (black.clone(), 0.510_952),
            // The same with walls up to 20 C warmer than the air of the `air` line.
            (format!("{black}room 20 to 40 C\n"), 0.510_952 + 6.537_565),
            (
                with_air("air 20 C, still\nsurface emissivity 0.85, 10 %"),
                0.563_811,
            ),
            (
                with_air("air 20 C, 5 W/m2K\nsurface emissivity 0.85, 10 %"),
                0.708_727,
            ),
        ] {
            let By::Cooling(Beside {
                joint: None,
                surface: Some(found),
            }) = whole(&text).by
            else {
                panic!("{text}");
            };
            assert!(
                (found - worth).abs() < 1e-4,
                "{found} and not {worth}: {text}"
            );
        }
        let open = row(&whole(&with(&black, "insulated", None)), "the other faces");
        assert_eq!(
            open.effect,
            Effect::Said(
                "with only the channels and the tips of the fins cooled the part would be about 16 C hotter"
                    .to_owned()
            )
        );
        // Without the line nothing radiates, and the list says how to change that.
        let dull = row(&whole(&with_air("air 20 C, still")), "radiation");
        assert!(dull.write.contains("`surface black anodized`"), "{dull:?}");
    }

    #[test]
    fn a_surface_nobody_measured_is_refused_with_what_to_write() {
        for (air, surface, what) in [
            (
                "20 C, fan 2 L/s",
                "black anodized",
                "with a fan radiation is left out",
            ),
            (
                "20 C, still",
                "chromic anodized",
                "no emissivity is known here",
            ),
            (
                "20 C, still",
                "aluminum paint",
                "no emissivity is known here",
            ),
            ("20 C, still", "black", "no emissivity is known here"),
            (
                "20 C, still",
                "black anodized, 10 %",
                "a share belongs to a number",
            ),
            (
                "20 C, still",
                "emissivity 0.85",
                "how far off the emissivity may be",
            ),
            (
                "20 C, still",
                "emissivity 1.2, 10 %",
                "an emissivity of 1.2 is out of range",
            ),
        ] {
            let lines = format!("air {air}\nsurface {surface}");
            let why = part(&with(PART, "air", Some(&lines))).unwrap_err();
            assert!(why.what.contains(what), "{surface}: {why:?}");
        }
        for surface in [
            "anodized",
            "blue anodised",
            "black anodized aluminum",
            "white painted",
            "paint",
        ] {
            let lines = format!("air 20 C, still\nsurface {surface}");
            whole(&with(PART, "air", Some(&lines)));
        }
    }

    /// 12 W on 20 x 20 mm are 30 kW/m2.
    #[test]
    fn a_joint_takes_its_step_off_the_limit_of_the_metal() {
        let chip = with(PART, "heat", Some("heat 12 W on 20 x 20 mm"));
        let bare = whole(&chip);
        assert_eq!(bare.by, By::Cooling(Beside::default()));
        let open = |full: &Expanded| {
            let found = full
                .assumed
                .iter()
                .find(|assumed| assumed.what == "the contact with the source");
            found.map(|assumed| assumed.effect.clone())
        };
        // 24.45 and 140.4 mm2K/W.
        let Some(Effect::Said(words)) = open(&bare) else {
            panic!("{:?}", bare.assumed);
        };
        assert!(words.contains("0.73 to 4.21 C hotter"), "{words}");
        for (line, rise, error) in [
            // 75e-6 / 1.5 = 5e-5 m2 K/W.
            ("joint grease, 75 um, 1.5 W/(m K), 20 %", 1.5, Some(0.3)),
            ("joint 0.5 cm2K/W", 1.5, None),
            ("joint 0.4 K/W, 10 %", 4.8, Some(0.48)),
        ] {
            let full = whole(&format!("{chip}{line}\n"));
            let By::Cooling(Beside {
                joint: Some(joint), ..
            }) = full.by
            else {
                panic!("{line}: {:?}", full.by);
            };
            assert!((joint.rise - rise).abs() < 1e-9, "{line}: {joint:?}");
            match (joint.error, error) {
                (Some(found), Some(error)) => assert!((found - error).abs() < 1e-9, "{line}"),
                (found, error) => assert_eq!(found, error, "{line}"),
            }
            assert_eq!(open(&full), None, "{line}");
            assert_eq!(
                assumes(&full, "the two faces of the joint"),
                line.contains("um"),
                "{line}"
            );
            let row = full
                .assumed
                .iter()
                .find(|assumed| assumed.what == "the joint")
                .unwrap();
            let stated = matches!(row.effect, Effect::Budget("joint"));
            assert_eq!(stated, error.is_some(), "{line}: {row:?}");
            let text = std::str::from_utf8(content(&full, ".fsim")).unwrap();
            fs_project::parse_sexpr_migrating(text).unwrap();
            assert!(text.contains("K across the joint"), "{line}: {text}");
            // 80 C in the short file.
            let (_, limit) = text.split_once(":limit ").unwrap();
            let limit: f64 = limit[..limit.find('K').unwrap()].parse().unwrap();
            assert!((limit - (353.15 - rise)).abs() < 1e-9, "{line}: {limit}");
        }
        for (heat, line, what, on) in [
            (
                "heat 3 W in the metal",
                "joint 0.4 K/W",
                "starts in the metal",
                "joint",
            ),
            (
                "heat 3 W under the base",
                "joint 75 um",
                "a thickness and a conductivity",
                "joint",
            ),
            (
                "heat 3 W under the base",
                "joint 75 um, 1.3 W/(m K), 0.4 K/W",
                "a thickness and a conductivity",
                "joint",
            ),
            (
                "heat 3 W under the base",
                "joint 0.4 K/W, 0.5 K/W",
                "cannot read `0.5 K/W`",
                "joint",
            ),
            (
                "heat 3 W under the base",
                "joint 0.4 K/W twice",
                "`twice` means nothing here",
                "joint",
            ),
            (
                "heat 3 W under the base",
                "joint 0 um, 1.3 W/(m K)",
                "more than zero",
                "joint",
            ),
            // 40 C are left between the room and the limit.
            (
                "heat 12 W on 20 x 20 mm",
                "joint 4 K/W",
                "leaves nothing for the metal",
                "keep",
            ),
        ] {
            let text = format!("{}{line}\n", with(PART, "heat", Some(heat)));
            let why = part(&text).unwrap_err();
            let number = 1 + text
                .lines()
                .position(|old| old.split_whitespace().next() == Some(on))
                .unwrap();
            assert_eq!(why.line, Some(number), "{line}: {why:?}");
            assert!(why.what.contains(what), "{line}: {why:?}");
        }
    }

    #[test]
    fn a_conductivity_of_the_reader_s_own_goes_into_the_project() {
        let full = whole(&with(
            PART,
            "material",
            Some("material cast aluminum, 96 W/(m K), 15 %"),
        ));
        let text = std::str::from_utf8(content(&full, ".fsim")).unwrap();
        for says in [
            ":state \"cast aluminum/stated/short file rev 0\"",
            ":conductivity-tolerance-rel 0.15",
            ":tolerance-source \"stated in the short file\"",
        ] {
            assert!(text.contains(says), "no `{says}` in {text}");
        }
        assert!(!text.contains(":query-at"), "{text}");
        fs_project::parse_sexpr_migrating(text).unwrap();
        assert!(
            full.files
                .iter()
                .any(|(name, _)| name == "stated-cast-aluminum.fsmcdpk")
        );
        let metal = full
            .assumed
            .iter()
            .find(|assumed| assumed.what == "conductivity of the metal")
            .unwrap();
        assert!(
            metal
                .value
                .contains("at 96.0000 W/(m K) at every temperature, up to 15 % off")
        );
    }

    #[test]
    fn the_air_moves_as_the_flow_network_finds() {
        // Speed and Reynolds number in the receipts of the solver for the expansions of these two files.
        for (text, speed, reynolds) in [
            (PART, 1.592_152_707_554_481_7, 1_506.418_951_662_363),
            (KINDS[0].1, 1.438_756_126_498_902_8, 1_812.252_436_620_885),
        ] {
            let full = whole(text);
            let says = |what: &str| {
                let found = full.assumed.iter().find(|assumed| assumed.what == what);
                found.unwrap_or_else(|| panic!("{what}")).value.clone()
            };
            let resistance = says("resistance of the channels");
            assert!(
                resistance.contains(&format!("{speed:.2} m/s")),
                "{resistance}"
            );
            let law = says("heat transfer law");
            assert!(law.ends_with(&format!(" {reynolds:.0}")), "{law}");
            let source = |row: &&Assumed| row.what == "heat transfer law";
            let source = &full.assumed.iter().find(source).unwrap().source;
            assert!(
                source.ends_with("(20 percent for its error is an allowance, not a measurement)"),
                "{source}"
            );
        }
    }

    #[test]
    fn the_law_between_the_fins_gets_the_shape_of_the_slot_and_at_most_one_to_a_hundred() {
        let slim = "fins 20, 1 mm thick, 120 mm high, 1 mm apart, 20 mm from the edge";
        for (text, shape) in [
            (PART.to_owned(), ":aspect-ratio 0.6)"),
            (with(PART, "fins", Some(slim)), ":aspect-ratio 0.01)"),
        ] {
            let full = whole(&text);
            let project = std::str::from_utf8(content(&full, ".fsim")).unwrap();
            assert!(project.contains(shape), "{shape}: {project}");
        }
    }

    #[test]
    fn a_part_of_ones_own_is_heated_and_insulated_by_side() {
        let folder =
            std::env::temp_dir().join(format!("frankensim-short-form-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let stl = content(&whole(PART), ".stl").to_vec();
        std::fs::write(folder.join("mine.stl"), &stl).unwrap();
        let file = folder.join("part.txt");
        let text = "\
heatsink
material aluminum 6061-T6
shape mine.stl, m
heat 3 W on the bottom
air 20 C, 25 W/m2K
insulated front
keep hottest point below 75 C
";
        let full = read(&file, text).unwrap();
        assert_eq!(content(&full, ".stl"), stl);
        assert!((cm2(&full, "bottom") - 48.0).abs() < 1e-6);
        assert!((cm2(&full, "front") - 8.8).abs() < 1e-6);
        assert!((cm2(&full, "all other faces") - 158.8).abs() < 1e-6);

        let inch = read(&file, &text.replace("stl, m", "stl, in")).unwrap();
        assert!((cm2(&inch, "bottom") - 48.0 * 0.0254 * 0.0254).abs() < 1e-9);

        // The same part in millimetres: the reader sees the same sizes, the solver gets the same metres.
        let small = scaled(&shape(&stl), 1000.0);
        std::fs::write(folder.join("small.stl"), small).unwrap();
        let small = read(&file, &text.replace("mine.stl, m", "small.stl, mm")).unwrap();
        assert!((cm2(&small, "bottom") - 48.0).abs() < 1e-6);
        let (solved, meant) = (shape(content(&small, ".stl")), shape(&stl));
        assert_eq!(solved.len(), meant.len());
        for (a, b) in solved
            .iter()
            .flatten()
            .flatten()
            .zip(meant.iter().flatten().flatten())
        {
            assert!((a - b).abs() < 1e-15, "{a} {b}");
        }
        let project = std::str::from_utf8(content(&small, ".fsim")).unwrap();
        assert!(!project.contains("\"mm\""), "{project}");
        // The tips of the four fins.
        let top = read(&file, &text.replace("on the bottom", "on the top")).unwrap();
        assert!((cm2(&top, "top") - 14.4).abs() < 1e-6);
        for (from, to, what) in [
            ("stl, m", "stl", "unit"),
            ("mine", "yours", "cannot read"),
            (
                "shape mine.stl, m",
                "shape mine.stl, m\nbase 80 x 60 x 5 mm",
                "both say",
            ),
            ("25 W/m2K", "fan 2 L/s", "channel"),
            ("25 W/m2K", "still", "how high it stands"),
            ("insulated front", "insulated bottom", "not insulated"),
            ("on the bottom", "on 10 x 10 mm", "cannot tell where"),
            (
                "on the bottom",
                "on 1 x 1 x 1 to 2 x 2 x 2 m",
                "no whole face",
            ),
        ] {
            let why = read(&file, &text.replace(from, to)).unwrap_err();
            assert!(why.what.contains(what), "{to}: {why:?}");
        }
    }

    /// The same plate from the STEP file and from the STL file that its maker publishes beside it.
    #[test]
    fn a_step_file_is_heated_like_the_mesh_of_its_maker() {
        let folder =
            std::env::temp_dir().join(format!("frankensim-short-step-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let sources =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/cad-import-corpus/sources");
        for (from, to) in [
            ("adafruit-5128-macropad-keyplate-step.step", "plate.step"),
            ("adafruit-5128-macropad-keyplate-stl.stl", "maker.stl"),
            ("adafruit-4056-usbc-microb-cable-step.step", "cable.step"),
        ] {
            std::fs::write(folder.join(to), std::fs::read(sources.join(from)).unwrap()).unwrap();
        }
        // One of its holes with a radius that is 1 mm too large.
        let plate = std::fs::read_to_string(folder.join("plate.step")).unwrap();
        let wrong = plate.replacen(",2.54);", ",3.54);", 1);
        std::fs::write(folder.join("wrong.step"), wrong).unwrap();
        let file = folder.join("part.txt");
        let text = "\
heatsink
material aluminum 6061-T6
shape plate.step
heat 3 W on the bottom
air 20 C, 25 W/m2K
keep hottest point below 75 C
";
        let step = read(&file, text).unwrap();
        let maker = read(&file, &text.replace("plate.step", "maker.stl, mm")).unwrap();
        for face in ["bottom", "all other faces"] {
            let (ours, theirs) = (cm2(&step, face), cm2(&maker, face));
            assert!(
                (ours / theirs - 1.0).abs() < 2e-3,
                "{face}: {ours} {theirs}"
            );
        }
        // The study gets facets in metres, and the distance between them and the round faces.
        let (low, high) = bounds(&shape(content(&step, ".stl")));
        assert!(
            (high[1] - low[1] - 0.07874).abs() < 1e-8,
            "{low:?} {high:?}"
        );
        assert!(step.files.iter().any(|(name, _)| name == "plate.stl"));
        let offset = |full: &Expanded| -> f64 {
            let project = std::str::from_utf8(content(full, ".fsim")).unwrap();
            let rest = project.split(":surface-offset-m ").nth(1).unwrap();
            rest.split(' ').next().unwrap().parse().unwrap()
        };
        assert_eq!(offset(&maker).to_bits(), SURFACE_OFFSET_M.to_bits());
        let more = offset(&step) - SURFACE_OFFSET_M;
        assert!(more > 1e-6 && more <= 0.07874 * 1e-3, "{more}");

        assert!(read(&file, &text.replace("plate.step", "plate.step, mm")).is_ok());
        for (to, what) in [
            ("plate.step, in", "lengths are in mm"),
            ("wrong.step", "face #"),
            ("cable.step", "holds 2 solids"),
            ("maker.stl", "does not say its unit"),
        ] {
            let why = read(&file, &text.replace("plate.step", to)).unwrap_err();
            assert!(why.what.contains(what), "{to}: {why:?}");
        }
    }

    #[test]
    fn the_point_inside_lies_in_the_metal() {
        let [x, y, z] = inside(&shape(content(&whole(PART), ".stl"))).unwrap();
        let fin = (0..4).any(|k| {
            let left = 0.018f64.mul_add(f64::from(k), 0.008);
            x > left && x < left + 0.006
        });
        assert!(
            x > 0.0 && x < 0.08 && y > 0.0 && y < 0.06 && z > 0.0,
            "{x} {y} {z}"
        );
        assert!(z < 0.005 || fin && z < 0.025, "{x} {y} {z}");
    }
}
