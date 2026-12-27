//! A wall or a pipe of several layers, each a line, from the inside to the outside: how much heat passes, and how warm
//! every face is. The full file is a request of `frankensim layers`.

use std::f64::consts::PI;
use std::fmt::Write as _;
use std::path::Path;

use super::heatsink::{odd, positive, split};
use super::material::{self, Choice, UNKNOWN_TOLERANCE};
use super::measure::{Kind, Phrase, phrases};
use super::picture::{self, Does, Triangle};
use super::{Assumed, By, Effect, Expanded, Face, Line, Lines, Refused, Unit, celsius};
use crate::json_read::JsonValue;
use crate::layers_command::{HEAT, INNER, OUTER, SCHEMA, STUDS, report};
use crate::push_json_string;

const LAYER: &str = "100 mm brick, 0.72 W/(m K), 10 %";
const BARS: &str = "38 mm every 400 mm wood, 0.12 W/(m K), 10 %";
/// How far a temperature may be from what the file says [K].
const SIDE_K: f64 = 0.1;
/// How far off a thickness or a bore may be, and a length, a width or a height, as a share.
const THICK: f64 = 0.03;
const LONG: f64 = 0.01;
/// How far off the studs' share of the wall may be, as a share of it.
const PART: f64 = 0.05;

/// Words that change nothing wherever they stand.
const SMALL: &[&str] = &[
    "a", "an", "the", "of", "and", "at", "is", "to", "in", "on", "with", "by", "x", "×",
];

/// The words of a limit from above.
const BELOW: &[&str] = &[
    "below", "under", "less", "than", "most", "maximum", "max", "<", "≤",
];

/// Refuse a word that this line does not know: passed over in silence, `sideways` or `per fin` would get the answer to another question.
fn known(line: &Line, parts: &[Phrase], words: &[&str], write: &str) -> Result<(), Refused> {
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

/// Resistance of the air or the water at a face that the file says nothing about [m2 K/W], how far off it may be as a
/// share of it, and where both come from.
type Film = (f64, f64, &'static str);
const ROOM: Film = (
    0.13,
    0.31,
    "ISO 6946 for heat that passes level; the share reaches its values for heat that rises and for heat that sinks",
);
const OUTDOORS: Film = (
    0.04,
    0.5,
    "ISO 6946 for a wind of 4 m/s; the share reaches from 2 to 10 m/s",
);
const PIPE: Film = (
    0.1,
    0.35,
    "still air around a level pipe (Churchill and Chu) and the radiation of a matt surface, for 30 to 400 mm across and 3 \
     to 40 C above the room; bright metal gives off only 2.8 to 7.4 W/(m2 K)",
);
const WATER: Film = (
    0.005,
    0.99,
    "about 100 W/(m2 K) where water creeps through a narrow pipe (Nusselt number 3.66), and more where it flows faster",
);

struct Layer {
    /// What the reader calls it.
    name: String,
    thick: f64,
    card: Choice,
    /// Temperatures [K] and conductivities [W/(m K)]; one value where it holds at all of them.
    curve: Vec<(f64, f64)>,
    /// The reader says how far off the number is.
    sure: bool,
    /// A range stated for every breakpoint, independent of the short form's assumptions.
    stated: Option<(f64, &'static str)>,
}

/// What crosses one layer from face to face.
struct Studs {
    /// The layer, counted from the inside.
    at: usize,
    /// Their share of the wall.
    share: f64,
    made: Layer,
}

struct Side {
    says: String,
    kelvin: f64,
    /// Resistance of what touches the face [m2 K/W]; none where the face itself has the temperature.
    film: f64,
    /// How far off that may be, as a share of it, if anybody says it.
    share: Option<f64>,
    /// Where the resistance comes from, if not from the file.
    taken: Option<&'static str>,
}

struct Stack {
    kind: &'static str,
    /// Width and height of a wall, length and bore of a pipe [m].
    sizes: [f64; 2],
    layers: Vec<Layer>,
    studs: Option<Studs>,
    sides: [Side; 2],
    /// What has to stay on one side of which limit, and whether that is above it.
    keep: (&'static str, f64, bool),
}

/// Read the lines of a wall or a pipe and write the full file.
pub(super) fn expand(file: &Path, mut lines: Lines) -> Result<Expanded, Refused> {
    let kind = lines.kind;
    let pipe = kind == "pipe";
    let sizes = if pipe {
        let mut one = |key: &str, says: &str, example: &str| {
            let line = lines.need(key, says, example)?;
            let parts = split(&line)?;
            known(&line, &parts, &[], example)?;
            let size = parts.first().filter(|_| parts.len() == 1);
            let size = size.and_then(|size| size.one(Kind::Length));
            let size = size.ok_or_else(|| {
                line.refused(
                    format!("cannot read `{}`", line.rest),
                    format!("write for example `{key} {example}`"),
                )
            })?;
            positive(&line, size.si(), "a size of the pipe")
        };
        let length = one("length", "how long it is", "10 m")?;
        [length, one("bore", "how wide it is inside", "25 mm")?]
    } else {
        const SIZE: &str = "4 x 2.5 m";
        let line = lines.need("size", "how large it is", SIZE)?;
        let parts = split(&line)?;
        known(&line, &parts, &[], SIZE)?;
        let size = parts.first().filter(|_| parts.len() == 1);
        let sizes = size.and_then(|size| {
            let square = || Some([size.one(Kind::Area)?.si().sqrt(); 2]);
            size.all::<2>(Kind::Length).or_else(square)
        });
        let sizes = sizes.ok_or_else(|| {
            line.refused(
                "a wall takes its width and its height, or its area",
                format!(
                    "write `size {SIZE}` or `size 10 m2`; the `layer` lines say how thick it is"
                ),
            )
        })?;
        for size in sizes {
            positive(&line, size, "every size of the wall")?;
        }
        sizes
    };
    let limit = lines.need("keep", "what has to stay below or above a limit", KEEP)?;
    let keep = keep(&limit)?;
    let inside = side(&mut lines, "inside", if pipe { None } else { Some(ROOM) })?;
    let outside = side(
        &mut lines,
        "outside",
        Some(if pipe { PIPE } else { OUTDOORS }),
    )?;
    let with = lines.left.iter().find(|line| line.key == "with");
    let with = with.map(|line| line.number);
    let stated = material::conditions(&mut lines)?;
    let (layers, studs, used) = layers(file, &mut lines, &stated, inside.kelvin, outside.kelvin)?;
    if studs.is_some() && keep.0 != HEAT {
        return Err(limit.refused(
            "beside a stud the face has another temperature than between two, and only their mean is worked out",
            format!("ask for the heat: `keep {KEEP}`"),
        ));
    }
    if let Some((name, _)) = stated.iter().find(|(name, _)| !used.contains(name)) {
        return Err(Refused::new(
            with,
            format!("the card of no layer has `{name}`"),
            "take it out; `with` says what the card of a layer leaves open",
        ));
    }
    let takes = if pipe {
        "bore, length, inside, layer, with, outside and keep"
    } else {
        "size, inside, layer, studs, with, outside and keep"
    };
    lines.end(takes)?;
    let stack = Stack {
        kind,
        sizes,
        layers,
        studs,
        sides: [inside, outside],
        keep,
    };

    let solve = |shares: &[Option<f64>], filled: bool| {
        let read = |text: String| JsonValue::parse(&text).map_err(|why| why.to_string());
        report(&stack.request(shares, filled))
            .and_then(read)
            .map_err(|why| Refused::new(None, why, format!("check the numbers of the {kind}")))
    };
    // Between which temperatures each layer lies decides whether its card has the numbers for it.
    let first = solve(&vec![None; stack.parts().count()], false)?;
    let rows = first.get("layers").and_then(JsonValue::as_array);
    let mut faces: Vec<[f64; 2]> = rows
        .unwrap_or_default()
        .iter()
        .map(|row| {
            ["inner_face", "outer_face"].map(|face| {
                let kelvin = row.path(&[face, "value"]).and_then(JsonValue::as_f64);
                kelvin.unwrap_or(f64::NAN)
            })
        })
        .collect();
    if let Some(studs) = &stack.studs {
        let crossed = faces[studs.at];
        faces.push(crossed);
    }
    let judged: Vec<(Option<f64>, f64)> = stack
        .parts()
        .zip(&faces)
        .map(|(layer, faces)| layer.share(*faces))
        .collect();
    let filled: Vec<Option<f64>> = judged.iter().map(|(_, share)| Some(*share)).collect();
    let stated_shares: Vec<Option<f64>> = judged.iter().map(|(share, _)| *share).collect();
    let worth = solve(&filled, true)?;

    let title = file.file_stem().unwrap_or_default().to_string_lossy();
    let sides = stack.faces();
    let list: Vec<(Does, String)> = sides
        .iter()
        .map(|(does, face)| (*does, super::face_line(face)))
        .collect();
    let drawn = picture::draw(&title, &stack.triangles(), &list);
    let request = stack.request(&stated_shares, false);
    Ok(Expanded {
        kind,
        by: By::Layers,
        files: vec![
            (format!("{title}.json"), request.into_bytes()),
            ("faces.svg".to_owned(), drawn.into_bytes()),
        ],
        assumed: stack.assumptions(&faces, &judged, &worth, &stated),
        faces: sides.into_iter().map(|(_, face)| face).collect(),
        quick: None,
        most: None,
    })
}

/// `inside air 20 C`, `inside surface 20 C`, `outside air -5 C, 25 W/m2K, 10 %`
fn side(lines: &mut Lines, name: &str, air: Option<Film>) -> Result<Side, Refused> {
    let example = if air.is_some() {
        "air 20 C"
    } else {
        "water 60 C"
    };
    let line = lines.need(name, "what touches that side, and how warm it is", example)?;
    let parts = split(&line)?;
    known(&line, &parts, &["air", "water", "surface", "face"], example)?;
    let [first, film @ ..] = parts.as_slice() else {
        return Err(line.refused(
            "it does not say how warm it is",
            format!("write for example `{name} {example}`"),
        ));
    };
    let kelvin = first.one(Kind::Temperature);
    let kelvin = kelvin.ok_or_else(|| odd(&line, first, example))?.si();
    positive(&line, kelvin, "a temperature in kelvin")?;
    let at = celsius(kelvin);
    let (water, dry) = (first.says("water"), first.says("air"));
    if first.says("surface") || first.says("face") {
        if !film.is_empty() || water || dry {
            return Err(line.refused(
                "a face that has this temperature itself needs nothing about the air beside it",
                format!("write `{name} surface {at}` or `{name} air {at}, 8 W/m2K, 10 %`"),
            ));
        }
        return Ok(Side {
            says: format!("held at {at}"),
            kelvin,
            film: 0.0,
            share: None,
            taken: None,
        });
    }
    let what = match (water, dry) {
        (true, false) => "water",
        (false, true) => "air",
        _ => {
            return Err(line.refused(
                "it does not say whether that is the air, the water or the face itself",
                format!("write `{name} air {at}`, `{name} water {at}` or `{name} surface {at}`"),
            ));
        }
    };
    let (film, share, taken) = match film {
        [] => {
            let usual = if water { Some(WATER) } else { air };
            let (film, share, source) = usual.ok_or_else(|| {
                line.refused(
                    "air inside a pipe carries more or less heat with its speed, and nothing here says how much",
                    format!("write its coefficient: `{name} air {at}, 25 W/m2K, 20 %`"),
                )
            })?;
            (film, Some(share), Some(source))
        }
        [film, rest @ ..] if rest.len() < 2 => {
            let write = format!("{what} {at}, 25 W/m2K, 10 %");
            let one = film.one(Kind::Film);
            let one = one.ok_or_else(|| odd(&line, film, &write))?.si();
            let one = positive(&line, one, "a coefficient")?;
            let share = match rest.first() {
                None => None,
                Some(off) => {
                    let share = off.one(Kind::Percent).map(|share| share.si());
                    let share = share.filter(|share| (0.0..0.5).contains(share));
                    // The resistance is one over the coefficient, and goes further up than down.
                    Some(
                        share
                            .map(|s| s / (1.0 - s))
                            .ok_or_else(|| odd(&line, off, &write))?,
                    )
                }
            };
            (1.0 / one, share, None)
        }
        _ => {
            return Err(line.refused(
                "it says more than a temperature, a coefficient and how far off that may be",
                format!("write for example `{name} {what} {at}, 25 W/m2K, 10 %`"),
            ));
        }
    };
    Ok(Side {
        says: format!(
            "{what} at {at}, {} W/(m2 K)",
            crate::cli_output::figure(1.0 / film)
        ),
        kelvin,
        film,
        share,
        taken,
    })
}

const KEEP: &str = "heat below 100 W";

/// `keep heat below 100 W`, `keep outside below 45 C`, `keep inside above 12.6 C`
fn keep(line: &Line) -> Result<(&'static str, f64, bool), Refused> {
    const ABOVE: &[&str] = &["above", "over", "more", "least", "minimum", "min", ">", "≥"];
    const SIDES: &[&str] = &[
        "inside", "inner", "outside", "outer", "face", "side", "surface",
    ];
    let parts = split(line)?;
    known(
        line,
        &parts,
        &[BELOW, ABOVE, SIDES, &["heat", "loss", "flow"]].concat(),
        KEEP,
    )?;
    let [phrase] = parts.as_slice() else {
        return Err(line.refused("one limit is wanted here", format!("write `keep {KEEP}`")));
    };
    let above = ABOVE.iter().any(|word| phrase.says(word));
    // `more than` has a word of both lists.
    let below = BELOW
        .iter()
        .any(|word| *word != "than" && phrase.says(word));
    if above == below {
        return Err(line.refused(
            "it does not say on which side of the limit to stay",
            format!("write `below` or `above`: `keep {KEEP}`"),
        ));
    }
    if let Some(heat) = phrase.one(Kind::Power) {
        return Ok((HEAT, positive(line, heat.si(), "the heat")?, above));
    }
    let limit = phrase.one(Kind::Temperature);
    let limit = limit.ok_or_else(|| odd(line, phrase, KEEP))?.si();
    let limit = positive(line, limit, "a temperature in kelvin")?;
    let inner = phrase.says("inside") || phrase.says("inner");
    if inner == (phrase.says("outside") || phrase.says("outer")) {
        return Err(line.refused(
            "it does not say which face it means",
            format!(
                "write `keep inside above {0}` or `keep outside below {0}`",
                celsius(limit)
            ),
        ));
    }
    Ok((if inner { INNER } else { OUTER }, limit, above))
}

/// `12.5 mm plasterboard`: the thickness [m], as it is written, and what stands behind it.
fn thickness(line: &Line) -> Result<(f64, String, String), Refused> {
    let said = line.rest.split_whitespace().collect::<Vec<_>>().join(" ");
    let ends = said.match_indices(' ').map(|(at, _)| at).take(2);
    for end in ends.chain([said.len()]) {
        let (size, rest) = said.split_at(end);
        let read = phrases(size).unwrap_or_default();
        let read = read.first().filter(|size| size.words.is_empty());
        if let Some(size_m) = read.and_then(|size| size.one(Kind::Length)) {
            let rest = rest.trim_matches([' ', ',']);
            let rest = rest.strip_prefix("of ").unwrap_or(rest);
            if rest.is_empty() {
                break;
            }
            let size_m = positive(line, size_m.si(), "the thickness of a layer")?;
            return Ok((
                size_m,
                size.trim_end_matches(',').to_owned(),
                rest.to_owned(),
            ));
        }
    }
    Err(line.refused(
        "a layer is a thickness and a material",
        format!("write for example `layer {LAYER}`"),
    ))
}

/// `38 mm every 400 mm wood`, `23 % wood`: the studs' share of the wall, as it is written, and what stands behind it.
fn part(line: &Line) -> Result<(f64, String, String), Refused> {
    let odd = || {
        line.refused(
            "studs are a width, how far it is from one to the next, and a material",
            format!(
                "write for example `studs {BARS}`, or their share of the wall: `studs 23 % wood, 0.12 W/(m K), 10 %`"
            ),
        )
    };
    let alone = |text: &str, kind: Kind| {
        let read = phrases(text).unwrap_or_default();
        let one = read.first().filter(|one| one.words.is_empty());
        one.and_then(|one| one.one(kind)).map(|one| one.si())
    };
    let said = line.rest.split_whitespace().collect::<Vec<_>>().join(" ");
    let (share, says, rest) = if let Some((wide, behind)) = said.split_once(" every ") {
        let behind = Line {
            rest: behind.to_owned(),
            ..line.clone()
        };
        let (every, size, rest) = thickness(&behind).map_err(|_| odd())?;
        let share = alone(wide, Kind::Length).ok_or_else(odd)? / every;
        (share, format!("{wide} every {size}"), rest)
    } else {
        let (share, rest) = said.split_once('%').ok_or_else(odd)?;
        let says = format!("{share}%");
        let rest = rest.trim_matches([' ', ',']);
        let rest = rest.strip_prefix("of ").unwrap_or(rest);
        let share = alone(&says, Kind::Percent).ok_or_else(odd)?;
        (share, says, rest.to_owned())
    };
    if rest.is_empty() {
        return Err(odd());
    }
    if share > 0.0 && share * (1.0 + PART) < 1.0 {
        Ok((share, says, rest))
    } else {
        Err(line.refused(
            format!(
                "studs over {:.0} % of the wall leave no layer to cross",
                share * 100.0
            ),
            format!("check `{says}`; a layer that is all of one material has no `studs` line"),
        ))
    }
}

/// The layers with their materials, what crosses one of them, and the conditions of the `with` line that their cards have.
fn layers(
    file: &Path,
    lines: &mut Lines,
    stated: &material::Stated,
    inside: f64,
    outside: f64,
) -> Result<(Vec<Layer>, Option<Studs>, Vec<String>), Refused> {
    let (cold, hot) = (inside.min(outside), inside.max(outside));
    let (mut layers, mut used) = (Vec::<Layer>::new(), Vec::new());
    // A card is asked only for what it knows: all conditions, one of them, or none.
    let one_each = stated.iter().map(|one| vec![one.clone()]);
    let asked: Vec<_> = [stated.clone()]
        .into_iter()
        .chain(one_each)
        .chain([Vec::new()])
        .collect();
    let mut made = |line: &Line, size: &str, thick: f64, name: String| -> Result<Layer, Refused> {
        // A material is refused in the words of its own line.
        let as_written = |refused: Refused| Refused {
            fix: refused
                .fix
                .replace("`material ", &format!("`{} {size} ", line.key)),
            ..refused
        };
        let card = match material::own(line, (cold, hot), &Vec::new()).map_err(as_written)? {
            Some(own) => own,
            None => {
                let (card, with) = named(line, file, (cold, hot), &asked).map_err(as_written)?;
                used.extend(with.iter().map(|(name, _)| name.clone()));
                card
            }
        };
        let share = |part: &str| {
            let read = phrases(part).unwrap_or_default();
            let alone = read.first().filter(|share| share.words.is_empty());
            alone.is_some_and(|share| share.one(Kind::Percent).is_some())
        };
        let (curve, stated) = curve(line, &card, cold, hot)?;
        Ok(Layer {
            name,
            thick,
            sure: card.given && line.rest.split(',').any(share),
            curve,
            stated,
            card,
        })
    };
    let mut numbers = Vec::new();
    for line in lines.needs(
        "layer",
        "what it is made of, from the inside to the outside",
        LAYER,
    )? {
        let (thick, size, rest) = thickness(&line)?;
        let line = Line { rest, ..line };
        let mut name = line.rest.split(',').next().unwrap_or("").trim().to_owned();
        if layers.iter().any(|layer| layer.name == name) {
            let _ = write!(name, " (layer {})", layers.len() + 1);
        }
        layers.push(made(&line, &size, thick, name)?);
        numbers.push(line.number);
    }
    // Nothing crosses a pipe here; its `studs` line is refused with the lines that nobody took.
    let line = if lines.kind == "pipe" {
        None
    } else {
        lines.take("studs")?
    };
    let studs = match line {
        None => None,
        Some(line) => {
            let above = numbers.iter().rposition(|number| *number < line.number);
            let at = above.ok_or_else(|| {
                line.refused(
                    "no layer stands above it",
                    "write it right below the `layer` line that the studs cross",
                )
            })?;
            let (share, size, rest) = part(&line)?;
            let line = Line { rest, ..line };
            let made = made(&line, &size, layers[at].thick, STUDS.to_owned())?;
            Some(Studs { at, share, made })
        }
    };
    Ok((layers, studs, used))
}

/// The card of a layer, and the conditions it was asked with. Every layer has temperatures of its own somewhere between
/// the two sides, so a card that knows any of them will do.
fn named<'a>(
    line: &Line,
    file: &Path,
    (cold, hot): (f64, f64),
    asked: &'a [material::Stated],
) -> Result<(Choice, &'a material::Stated), Refused> {
    let mut refused = None;
    for at in [f64::midpoint(cold, hot), hot, cold] {
        for with in asked {
            match material::find(line, &line.rest, file, (at, at), with) {
                Ok(card) => return Ok((card, with)),
                Err(why) => refused = refused.or(Some(why)),
            }
        }
    }
    Err(refused
        .unwrap_or_else(|| line.refused("it names no material", format!("write `layer {LAYER}`"))))
}

/// Keep actual knots, including any interior peaks. Flat extensions give
/// the nonlinear solver room to search. They carry no material authority.
fn curve(
    line: &Line,
    card: &Choice,
    cold: f64,
    hot: f64,
) -> Result<(Vec<(f64, f64)>, Option<(f64, &'static str)>), Refused> {
    let low = card.covers.0.max(cold - SIDE_K);
    let high = card.covers.1.min(hot + SIDE_K);
    if card.given || low >= high {
        return Ok((vec![(0.0, card.conductivity.0)], None));
    }
    let (knots, stated) = card.conductivity_line(low, high).ok_or_else(|| {
        line.refused(
            format!(
                "{} has no continuous conductivity from {} to {} at the selected conditions",
                card.state,
                celsius(low),
                celsius(high)
            ),
            "choose a card for that range or supply a conductivity and its uncertainty",
        )
    })?;
    let (Some(first), Some(last)) = (knots.first(), knots.last()) else {
        return Err(line.refused(
            "the card has no conductivity data",
            "choose another material",
        ));
    };
    let ends = (first.1, last.1);
    let values = [((cold - 1.0).max(0.0), ends.0)]
        .into_iter()
        .chain(knots)
        .chain([(hot + 1.0, ends.1)])
        .collect();
    Ok((values, stated))
}

impl Layer {
    /// Whether the card has numbers for all of the layer.
    fn covered(&self, faces: [f64; 2]) -> bool {
        let (low, high) = self.card.covers;
        let inside = |kelvin: f64| (low + SIDE_K - 1e-6..=high - SIDE_K + 1e-6).contains(&kelvin);
        self.card.given || (self.curve.len() > 1 && faces.into_iter().all(inside))
    }

    /// How far off its conductivity may be as somebody says it, and what is taken when nobody does.
    fn share(&self, faces: [f64; 2]) -> (Option<f64>, f64) {
        let said = if self.sure {
            self.card.tolerance
        } else {
            self.stated
        };
        let said = said.filter(|_| self.covered(faces)).map(|(share, _)| share);
        let taken = self
            .stated
            .or(self.card.tolerance)
            .map_or(UNKNOWN_TOLERANCE, |(share, _)| share);
        if self.covered(faces) {
            (said, said.unwrap_or(taken))
        } else {
            (None, taken.max(UNKNOWN_TOLERANCE))
        }
    }
}

impl Stack {
    fn pipe(&self) -> bool {
        self.kind == "pipe"
    }

    fn thick(&self) -> f64 {
        self.layers.iter().map(|layer| layer.thick).sum()
    }

    /// Everything with a material of its own: the layers, and then the studs.
    fn parts(&self) -> impl Iterator<Item = &Layer> {
        let studs = self.studs.iter().map(|studs| &studs.made);
        self.layers.iter().chain(studs)
    }

    /// The full file; `filled` puts a share where the file and its cards say none.
    fn request(&self, shares: &[Option<f64>], filled: bool) -> String {
        let off = |name: &str, share: Option<f64>| {
            share.map_or_else(String::new, |share| format!(",\"{name}\":{share:?}"))
        };
        let [long, across] = self.sizes;
        let shape = if self.pipe() {
            format!(
                "{{\"kind\":\"pipe\",\"length_m\":{long:?},\"length_error\":{LONG:?},\"bore_m\":{across:?},\
                 \"bore_error\":{THICK:?}}}"
            )
        } else {
            let area = long * across;
            format!(
                "{{\"kind\":\"flat\",\"area_m2\":{area:?},\"area_error\":{:?}}}",
                2.0 * LONG
            )
        };
        let [inside, outside] = [&self.sides[0], &self.sides[1]].map(|side| {
            let share = side.share.or(filled.then_some(UNKNOWN_TOLERANCE));
            format!(
                "{{\"temperature_k\":{:?},\"temperature_error_k\":{SIDE_K:?},\"resistance_m2_k_w\":{:?}{}}}",
                side.kelvin,
                side.film,
                off("resistance_error", share.filter(|_| side.film > 0.0))
            )
        });
        let material = |made: &Layer, share: Option<f64>| {
            let mut source = String::new();
            push_json_string(
                &mut source,
                &format!("{}, {}", made.card.file, made.card.state),
            );
            let conductivity = match made.curve.as_slice() {
                [(_, k)] => format!("{k:?}"),
                several => {
                    let pairs: Vec<String> = several
                        .iter()
                        .map(|(t, k)| format!("[{t:?},{k:?}]"))
                        .collect();
                    format!("[{}]", pairs.join(","))
                }
            };
            format!(
                "\"conductivity_w_m_k\":{conductivity}{},\"source\":{source}",
                off("conductivity_error", share)
            )
        };
        let layers: Vec<String> = self
            .layers
            .iter()
            .zip(shares)
            .enumerate()
            .map(|(at, (layer, share))| {
                let mut name = String::new();
                push_json_string(&mut name, &layer.name);
                let crossed = self.studs.as_ref().filter(|studs| studs.at == at);
                let studs = crossed.map_or_else(String::new, |studs| {
                    let known = shares.get(self.layers.len()).copied().flatten();
                    format!(
                        ",\n     \"studs\":{{\"share\":{:?},\"share_error\":{PART:?},{}}}",
                        studs.share,
                        material(&studs.made, known)
                    )
                });
                format!(
                    "\n    {{\"name\":{name},\"thickness_m\":{:?},\"thickness_error\":{THICK:?},{}{studs}}}",
                    layer.thick,
                    material(layer, *share)
                )
            })
            .collect();
        let (quantity, limit, above) = self.keep;
        format!(
            "{{\"schema\":\"{SCHEMA}\",\n  \"shape\":{shape},\n  \"inside\":{inside},\n  \"layers\":[{}],\n  \
             \"outside\":{outside},\n  \"keep\":{{\"quantity\":\"{quantity}\",\"{}\":{limit:?}}}}}\n",
            layers.join(","),
            if above { "at_least" } else { "at_most" }
        )
    }

    /// The inner and the outer side.
    fn faces(&self) -> [(Does, Face); 2] {
        let [long, across] = self.sizes;
        let warm_inside = self.sides[0].kelvin >= self.sides[1].kelvin;
        let ring = |bore: f64| PI * bore * long;
        let areas = if self.pipe() {
            [ring(across), ring(across + 2.0 * self.thick())]
        } else {
            [long * across; 2]
        };
        [0, 1].map(|at| {
            let does = if (at == 0) == warm_inside {
                Does::Heated
            } else {
                Does::Cooled
            };
            let face = Face {
                name: ["inner side", "outer side"][at].to_owned(),
                area_m2: areas[at],
                says: self.sides[at].says.clone(),
            };
            (does, face)
        })
    }

    /// A flat wall lies on its warm side. Of a pipe a piece one and a half times as long as wide is drawn.
    fn triangles(&self) -> Vec<(Triangle, Does)> {
        let [long, across] = self.sizes;
        if !self.pipe() {
            return super::slab::triangles([long, across, self.thick()]);
        }
        let [(inner, _), (outer, _)] = self.faces();
        let radii = [across / 2.0, across / 2.0 + self.thick()];
        ring(radii, long.min(3.0 * radii[1]), [inner, outer])
    }

    /// What no line says. `worth` is the answer with a share for everything, `judged` what is stated and what is taken.
    fn assumptions(
        &self,
        faces: &[[f64; 2]],
        judged: &[(Option<f64>, f64)],
        worth: &JsonValue,
        stated: &material::Stated,
    ) -> Vec<Assumed> {
        let unit = if self.keep.0 == HEAT {
            Unit::Watt
        } else {
            Unit::Kelvin
        };
        let row = |list: &str, name: &str| {
            let rows = worth
                .get(list)
                .and_then(JsonValue::as_array)
                .unwrap_or_default();
            let row = rows.iter().find(|row| row.str_field("name") == Some(name));
            row.and_then(|row| row.f64_field("value")).unwrap_or(0.0)
        };
        let mut assumed = Vec::new();
        for ((layer, faces), (_, share)) in self.parts().zip(faces).zip(judged) {
            let (card, name) = (&layer.card, &layer.name);
            if card.given {
                continue;
            }
            let middle = f64::midpoint(faces[0], faces[1]);
            let known = card.along(&[middle]).and_then(|mut one| one.pop());
            let studs = name == STUDS;
            let mut value = format!(
                "{name} {} {}, {:.4} W/(m K) at {}",
                if studs { "are" } else { "is" },
                card.state,
                known.unwrap_or(card.conductivity.0),
                celsius(if known.is_some() {
                    middle
                } else {
                    card.covers.0
                })
            );
            if !layer.covered(*faces) {
                let _ = write!(
                    value,
                    "; the card holds from {} to {}, the layer lies between {} and {}, and the last value is used beyond the card for this estimate, including the side temperature tolerances",
                    celsius(card.covers.0),
                    celsius(card.covers.1),
                    celsius(faces[0].min(faces[1])),
                    celsius(faces[0].max(faces[1]))
                );
            }
            let why = layer
                .stated
                .or(card.tolerance)
                .map_or("no tolerance range is stated", |(_, why)| why);
            assumed.push(Assumed {
                what: if studs {
                    "the material of the studs"
                } else {
                    "the material of a layer"
                },
                value,
                source: format!("{}; {why}", card.file),
                write: if studs {
                    "another name on the `studs` line, or its number: `studs 38 mm every 400 mm wood, 0.12 W/(m K), 10 %`"
                } else {
                    "another name on its `layer` line, or its number: `layer 100 mm brick, 0.72 W/(m K), 10 %`"
                },
                effect: Effect::Said(format!(
                    "{:.1} % of its conductivity are worth {} in the answer",
                    share * 100.0,
                    unit.share(row("effects", &format!("conductivity of {name}")))
                )),
            });
            assumed.extend(material::taken_conditions(card, stated));
        }
        let open: Vec<String> = self
            .parts()
            .zip(judged)
            .filter(|(_, (said, _))| said.is_none())
            .map(|(layer, (_, share))| format!("{} {:.1} %", layer.name, share * 100.0))
            .collect();
        if !open.is_empty() {
            assumed.push(Assumed {
                what: "how far off the conductivities may be",
                value: open.join(", "),
                source: "an assumption of the short form: neither the file nor a card states it".to_owned(),
                write: "the number and its share on the `layer` line: `layer 100 mm brick, 0.72 W/(m K), 10 %`",
                effect: Effect::Taken("parameters", row("budget_terms", "parameters")),
            });
        }
        for (side, name) in self.sides.iter().zip(["inside", "outside"]) {
            let near = format!("{SIDE_K} C of the temperature");
            let one = unit.share(
                row("effects", &format!("film {name}"))
                    + row("effects", &format!("temperature {name}")),
            );
            let (value, source, effect) = match (side.taken, side.share) {
                (Some(source), share) => {
                    let low = side.film * (1.0 - share.unwrap_or(0.0));
                    let high = side.film * (1.0 + share.unwrap_or(0.0));
                    let says = format!(
                        "{}, within {} to {} W/(m2 K) and {near}",
                        side.says,
                        crate::cli_output::figure(1.0 / high),
                        crate::cli_output::figure(1.0 / low)
                    );
                    (
                        says,
                        source,
                        Effect::Said(format!("worth up to {one} in the answer")),
                    )
                }
                (None, None) if side.film > 0.0 => (
                    format!(
                        "{}, within {:.0} % and {near}",
                        side.says,
                        UNKNOWN_TOLERANCE * 100.0
                    ),
                    "the file does not say how far off the coefficient may be",
                    Effect::Taken(
                        "boundary-conditions",
                        row("budget_terms", "boundary-conditions"),
                    ),
                ),
                _ => (
                    format!("within {near} that the file gives"),
                    "an assumption of the short form",
                    Effect::Said(format!("worth up to {one} in the answer")),
                ),
            };
            assumed.push(Assumed {
                what: if name == "inside" {
                    "what touches the inner side"
                } else {
                    "what touches the outer side"
                },
                value,
                source: source.to_owned(),
                write: "the coefficient and its share: `outside air 5 C, 25 W/m2K, 10 %`",
                effect,
            });
        }
        let (long, crossing) = if self.pipe() {
            (
                "and the bore, 1 % in length",
                "hangers, valves, bends and ends",
            )
        } else {
            ("and 2 % in area", "studs, ties, corners and windows")
        };
        assumed.push(Assumed {
            what: "the sizes",
            value: format!("within {:.0} % in every thickness {long}", THICK * 100.0),
            source: "an assumption of the short form".to_owned(),
            write: "the `_error` shares of the full file",
            effect: Effect::Budget("geometry"),
        });
        assumed.push(Assumed {
            what: "the joints between the layers",
            value: "none: the layers touch everywhere".to_owned(),
            source: "no line says otherwise".to_owned(),
            write: "`contacts_m2_k_w` in the full file",
            effect: Effect::Said(
                "a closed gap of air, 5 to 25 mm wide, would add about 0.11 to 0.18 m2 K/W (ISO 6946)".to_owned(),
            ),
        });
        assumed.push(match &self.studs {
            None => Assumed {
                what: "what crosses the layers",
                value: format!("nothing: {crossing} are not counted"),
                source: "the simplest reading; no line says otherwise".to_owned(),
                write: if self.pipe() {
                    "nothing in the short form"
                } else {
                    "studs right below the layer they cross: `studs 38 mm every 400 mm wood, 0.12 W/(m K), 10 %`"
                },
                effect: Effect::Said("nothing here can say what it is worth".to_owned()),
            },
            Some(studs) => Assumed {
                what: "what crosses the layers",
                value: format!(
                    "{STUDS} alone, over {:.1} % of the wall, within {:.0} % of that; other plates and lintels, ties, corners \
                     and windows are not counted",
                    studs.share * 100.0,
                    PART * 100.0
                ),
                source: "the `studs` line; with plates and lintels 11 to 25 % are common in houses of wood (Christensen 2010)"
                    .to_owned(),
                write: "the share of all of them: `studs 23 % wood, 0.12 W/(m K), 10 %`",
                effect: Effect::Said(format!(
                    "how the heat gets around the studs leaves {} to each side of the answer: these are the parallel path and isothermal planes estimates",
                    unit.share(row("budget_terms", "model-form"))
                )),
            },
        });
        assumed.push(Assumed {
            what: "time",
            value: "steady state with constant conditions on both sides".to_owned(),
            source: "the lines give no times".to_owned(),
            write: "nothing in the short form",
            effect: Effect::Said(
                "while it still warms up, more heat enters than leaves".to_owned(),
            ),
        });
        assumed
    }
}

/// The triangles of a pipe that stands on one end, corners counterclockwise from outside. Its ends pass no heat.
fn ring([r, big]: [f64; 2], long: f64, [inner, outer]: [Does; 2]) -> Vec<(Triangle, Does)> {
    const AROUND: u32 = 48;
    let point = |radius: f64, step: u32, z: f64| {
        let angle = 2.0 * PI * f64::from(step % AROUND) / f64::from(AROUND);
        [radius * angle.cos(), radius * angle.sin(), z]
    };
    (0..AROUND)
        .flat_map(|step| {
            let at = |radius, z| [point(radius, step, z), point(radius, step + 1, z)];
            let ([a, b], [c, d]) = (at(r, 0.0), at(r, long));
            let ([e, f], [g, h]) = (at(big, 0.0), at(big, long));
            [
                ([e, f, h, g], outer),
                ([b, a, c, d], inner),
                ([a, b, f, e], Does::Insulated),
                ([d, c, g, h], Does::Insulated),
            ]
        })
        .flat_map(|([a, b, c, d], does)| [([a, b, c], does), ([a, c, d], does)])
        .collect()
}

/// The full JSON file has no short description to supply an answer.
/// Only change the display after the ledger has taken the original result.
pub(crate) fn display_layers(mut out: crate::CommandOutput) -> crate::CommandOutput {
    use crate::cli_output::figure;

    let Ok(result) = JsonValue::parse(&out.stdout) else {
        return out;
    };
    let rows = |key| {
        result
            .get(key)
            .and_then(JsonValue::as_array)
            .unwrap_or_default()
    };
    let run = super::ledger_run(&out, crate::OutputMode::Text).unwrap_or_default();
    let mut page = shown(&result, &run);
    let quantity = rows("budget_terms")
        .first()
        .and_then(|t| t.str_field("qoi"))
        .unwrap_or(HEAT);
    let _ = writeln!(page, "effect of varying each input alone on {quantity}");
    for row in rows("effects") {
        if let (Some(name), Some(x), Some(unit)) = (
            row.str_field("name"),
            row.f64_field("value"),
            row.str_field("unit"),
        ) {
            let _ = writeln!(page, "  {name}: {} {unit}", figure(x));
        }
    }
    for term in rows("budget_terms") {
        if let Some(missing) = term.get("unstated").and_then(JsonValue::as_array) {
            for input in missing.iter().filter_map(JsonValue::as_str) {
                let _ = writeln!(page, "  {input}: uncertainty not stated");
            }
        }
    }
    if let Some(scope) = result.str_field("no_claim") {
        let _ = writeln!(page, "{scope}");
    }
    if let Some(answer) = super::Answer::read(&result, By::Layers) {
        let _ = writeln!(page, "{}", super::in_words(&answer, &[]));
    } else {
        page.push_str("No limit was specified.\n");
    }
    out.stdout = page;
    out
}

/// The finished run in lines: its name, how warm each layer is on both faces, and what the whole lets pass.
pub(super) fn shown(result: &JsonValue, run: &str) -> String {
    let each = result.get("transmittance");
    let limits = ["least", "most"].map(|name| each.and_then(|each| each.f64_field(name)));
    let mean = if limits[0].is_some() {
        ", each face as warm as it is on average"
    } else {
        ""
    };
    let mut out = String::new();
    if !run.is_empty() {
        let _ = writeln!(out, "run={run}");
    }
    if let Some(heat) = result
        .get("qois")
        .and_then(JsonValue::as_array)
        .and_then(|rows| rows.iter().find(|row| row.str_field("name") == Some(HEAT)))
        .and_then(|row| row.f64_field("value"))
        && let Some(direction) = result.str_field("direction")
    {
        let _ = writeln!(
            out,
            "heat flow: {} W {direction}",
            crate::cli_output::figure(heat)
        );
    }
    let _ = writeln!(out, "layers, from the inside to the outside{mean}");
    let rows = result.get("layers").and_then(JsonValue::as_array);
    for row in rows.unwrap_or_default() {
        let at = |face: &str| {
            let kelvin = row.path(&[face, "value"]).and_then(JsonValue::as_f64);
            kelvin.map_or_else(|| "?".to_owned(), celsius)
        };
        let name = row.str_field("name").unwrap_or("?");
        let _ = writeln!(
            out,
            "  {name}: {} to {}",
            at("inner_face"),
            at("outer_face")
        );
    }
    if let Some(each) = each {
        let figure = crate::cli_output::figure;
        let _ = write!(
            out,
            "heat for each kelvin between the two sides: {} {}",
            figure(each.f64_field("value").unwrap_or(f64::NAN)),
            each.str_field("unit").unwrap_or("")
        );
        if let [Some(least), Some(most)] = limits {
            let _ = write!(
                out,
                ", and from {} to {} by the way it takes around the studs",
                figure(least),
                figure(most)
            );
        }
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::{Answer, KINDS, in_words, read};
    use super::*;

    const WALL: &str = "wall
  size     4 x 2.5 m
  inside   air 20 C
  layer    12.5 mm plasterboard, 0.25 W/(m K), 10 %
  layer    80 mm foam, 0.035 W/(m K), 10 %
  layer    100 mm brick, 0.72 W/(m K), 10 %
  outside  air -5 C
  keep     heat below 120 W
";

    fn full(text: &str) -> Result<Expanded, Refused> {
        read(Path::new("/nowhere/part.txt"), text)
    }

    fn solved(full: &Expanded) -> JsonValue {
        let request = std::str::from_utf8(&full.files[0].1).unwrap();
        JsonValue::parse(&report(request).unwrap()).unwrap()
    }

    fn says(full: &Expanded) -> String {
        in_words(
            &Answer::read(&solved(full), full.by).unwrap(),
            &full.assumed,
        )
    }

    /// G1: ten square metres, and the resistances in a row worked out by hand.
    #[test]
    fn a_wall_of_the_reader_s_own_numbers_is_decided() {
        let wall = full(WALL).unwrap();
        let answer = Answer::read(&solved(&wall), wall.by).unwrap();
        let resistance = 0.13 + 0.0125 / 0.25 + 0.08 / 0.035 + 0.1 / 0.72 + 0.04;
        let heat = 10.0 * 25.0 / resistance;
        assert!((answer.value - heat).abs() < 1e-5, "{}", answer.value);
        let words = says(&wall);
        assert!(words.contains("the heat that passes is 94.5 W"), "{words}");
        assert!(
            words.contains("below 120 W: yes, 25.5 W are left"),
            "{words}"
        );
        let shown = shown(&solved(&wall), "layers-1");
        assert!(shown.contains("  foam: 18.3 C to -3.3 C\n"), "{shown}");
        assert!(shown.contains("0.3781 W/(m2 K)"), "{shown}");
    }

    #[test]
    fn a_face_can_be_kept_above_or_below_a_temperature() {
        for (keep, words) in [
            (
                "inside above 12.6 C",
                "the inner side is 18.8 C, and it has to stay above 12.6 C: yes, 6.2 C are left",
            ),
            ("inside above 25 C", "no, it is 6.2 C too cold"),
            ("outside below -10 C", "no, it is 5.4 C too hot"),
            ("inside above 19 C", "not decided"),
        ] {
            let wall = full(&WALL.replace("heat below 120 W", keep)).unwrap();
            assert!(says(&wall).contains(words), "{}", says(&wall));
        }
    }

    /// `WALL` with a line below its foam.
    fn below_foam(line: &str) -> String {
        WALL.replace(
            "  layer    100 mm brick",
            &format!("  {line}\n  layer    100 mm brick"),
        )
    }

    /// G1: the two walls of one dimension that enclose the heat, and their middle, by hand.
    #[test]
    fn studs_below_a_layer_cross_it() {
        let text = below_foam("studs    23 % wood, 0.12 W/(m K), 10 %").replace("120 W", "175 W");
        let wall = full(&text).unwrap();
        let result = solved(&wall);
        let answer = Answer::read(&result, wall.by).unwrap();
        let rest = 0.13 + 0.0125 / 0.25 + 0.1 / 0.72 + 0.04;
        let strips = 0.77 / (rest + 0.08 / 0.035) + 0.23 / (rest + 0.08 / 0.12);
        let level = 1.0 / (rest + 0.08 / (0.77 * 0.035 + 0.23 * 0.12));
        let heat = 250.0 * f64::midpoint(strips, level);
        assert!((answer.value - heat).abs() < 1e-5, "{}", answer.value);
        let words = says(&wall);
        assert!(words.contains("the heat that passes is 133 W"), "{words}");
        assert!(words.contains(": yes"), "{words}");
        let shown = shown(&result, "layers-1");
        assert!(
            shown.contains(
                "0.5316 W/(m2 K), and from 0.5154 to 0.5478 by the way it takes around the studs\n"
            ),
            "{shown}"
        );
        let crossing = |full: &Expanded| {
            let found = full
                .assumed
                .iter()
                .find(|one| one.what == "what crosses the layers");
            found.unwrap().value.clone()
        };
        assert!(crossing(&wall).contains("over 23.0 % of the wall"));
        // A width and a distance say the same as the share they make.
        let heat = |line: &str| {
            let wall = full(&below_foam(line)).unwrap();
            Answer::read(&solved(&wall), wall.by).unwrap().value
        };
        let wide = heat("studs 38 mm every 400 mm of wood, 0.12 W/(m K), 10 %");
        assert!((wide - heat("studs 9.5 % wood, 0.12 W/(m K), 10 %")).abs() < 1e-9);
        assert!(crossing(&full(WALL).unwrap()).contains("studs, ties"));
    }

    /// The two limits of steel are so far apart that they decide little, and the answer says so.
    #[test]
    fn studs_with_a_card_and_studs_of_steel_are_named() {
        let mild = below_foam("studs 45 mm every 600 mm spruce").replace("air -5 C", "air 5 C");
        let wall = full(&mild).unwrap();
        let studs = wall
            .assumed
            .iter()
            .find(|one| one.what == "the material of the studs")
            .unwrap();
        assert!(studs.value.starts_with("the studs are "), "{}", studs.value);
        assert!(!studs.value.contains("beyond the card"), "{}", studs.value);
        let steel = below_foam("studs 1.2 mm every 610 mm steel, 50 W/(m K), 10 %");
        let words = says(&full(&steel.replace("120 W", "180 W")).unwrap());
        assert!(words.contains("not decided"), "{words}");
    }

    #[test]
    fn studs_that_cannot_be_meant_are_refused_with_what_to_write() {
        for (line, says) in [
            ("studs wood", "`studs 38 mm every 400 mm wood"),
            ("studs 38 mm wood", "`studs 38 mm every 400 mm wood"),
            ("studs 38 mm every 400 mm", "`studs 38 mm every 400 mm wood"),
            ("studs 23 %", "`studs 23 % wood"),
            (
                "studs 400 mm every 38 mm wood, 0.12 W/(m K)",
                "leave no layer",
            ),
            (
                "studs 38 mm every 400 mm unobtainium",
                "`studs 38 mm every 400 mm ",
            ),
            (
                "studs 9 % wood, 0.12 W/(m K)\n  studs 9 % wood, 0.12 W/(m K)",
                "given twice",
            ),
        ] {
            let why = full(&below_foam(line)).unwrap_err();
            let words = format!("{} {}", why.what, why.fix);
            assert!(words.contains(says), "{line}: {words}");
        }
        let wood = "studs 9 % wood, 0.12 W/(m K), 10 %";
        let first = WALL.replace("  layer    12.5", &format!("  {wood}\n  layer    12.5"));
        let why = full(&first).unwrap_err();
        assert!(why.fix.contains("right below"), "{}", why.fix);
        let face = below_foam(wood).replace("heat below 120 W", "inside above 12.6 C");
        let why = full(&face).unwrap_err();
        assert!(
            why.what.contains("only their mean") && why.line == Some(9),
            "{why:?}"
        );
        let pipe = format!(
            "pipe\n bore 28 mm\n length 10 m\n inside surface 60 C\n layer 20 mm foam, 0.04 W/(m K), 10 %\n {wood}\n \
             outside air 20 C\n keep heat below 150 W\n"
        );
        let why = full(&pipe).unwrap_err();
        assert!(why.what.contains("a pipe has no `studs`"), "{}", why.what);
    }

    /// A number without a share is taken to be 10 % off, and that does not decide the answer.
    #[test]
    fn what_nobody_states_is_named_and_never_decides() {
        let wall = full(&WALL.replace("0.035 W/(m K), 10 %", "0.035 W/(m K)")).unwrap();
        let result = solved(&wall);
        let known = result
            .get("requirements")
            .and_then(JsonValue::as_array)
            .unwrap()[0]
            .f64_field("known_error")
            .unwrap();
        assert!((Answer::read(&result, By::Layers).unwrap().known() - known).abs() < 1e-9);
        let words = says(&wall);
        assert!(words.contains("not decided"), "{words}");
        assert!(
            words.contains("assumed above, the answer is yes"),
            "{words}"
        );
        let air = full(&WALL.replace("air 20 C", "air 20 C, 8 W/m2K")).unwrap();
        let words = says(&air);
        assert!(
            words.contains("assumed above, the answer is yes"),
            "{words}"
        );
        let air = full(&WALL.replace("air 20 C", "air 20 C, 8 W/m2K, 10 %")).unwrap();
        assert!(says(&air).contains(": yes"), "{}", says(&air));
    }

    /// The card of expanded polystyrene ends at 8 C, and in winter most of the layer is colder.
    #[test]
    fn a_layer_colder_than_its_card_is_named() {
        let text = WALL.replace("foam, 0.035 W/(m K), 10 %", "expanded polystyrene");
        let wall = full(&format!("{text}  with bulk-density 41 kg/m3\n")).unwrap();
        let foam = wall
            .assumed
            .iter()
            .find(|one| one.what == "the material of a layer")
            .unwrap();
        assert!(
            foam.value.contains("used beyond the card"),
            "{}",
            foam.value
        );
        assert!(says(&wall).contains("not decided"), "{}", says(&wall));
        let why = full(&format!("{WALL}  with bulk-density 41 kg/m3\n")).unwrap_err();
        assert!(
            why.what.contains("bulk-density") && why.line == Some(9),
            "{why:?}"
        );
    }

    /// G1: hot water in a copper pipe with insulation, from the logarithms of the radii.
    #[test]
    fn a_pipe_is_solved_ring_by_ring() {
        let pipe = full(
            "pipe\n bore 28 mm\n length 10 m\n inside surface 60 C\n layer 2 mm copper, 385 W/(m K), 5 %\n \
             layer 20 mm foam, 0.04 W/(m K), 10 %\n outside air 20 C, 10 W/m2K, 20 %\n keep heat below 150 W\n",
        )
        .unwrap();
        let answer = Answer::read(&solved(&pipe), pipe.by).unwrap();
        assert!(
            (answer.value - 109.029_226_055_5).abs() < 1e-5,
            "{}",
            answer.value
        );
        assert!(says(&pipe).contains(": yes"), "{}", says(&pipe));
        // The outer side is 72 mm across.
        assert!((pipe.faces[1].area_m2 - PI * 0.072 * 10.0).abs() < 1e-12);
    }

    #[test]
    fn both_starters_have_an_answer() {
        for kind in ["wall", "pipe"] {
            let (_, text) = KINDS.iter().find(|(name, _)| *name == kind).unwrap();
            let words = says(&full(text).unwrap());
            assert!(
                words.contains(": yes") || words.contains("the answer is yes"),
                "{kind}: {words}"
            );
        }
    }

    #[test]
    fn a_picture_of_a_pipe_is_closed() {
        // Every edge is walked once in each direction, or the surface has a hole or a triangle the wrong way round.
        let mut edges = Vec::new();
        let mut volume = 0.0;
        for ([a, b, c], _) in ring([0.01, 0.03], 0.1, [Does::Heated, Does::Cooled]) {
            let turned = a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]);
            volume += (turned + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0;
            let [a, b, c] = [a, b, c].map(|corner| format!("{corner:.9?}"));
            edges.extend([(a.clone(), b.clone()), (b, c.clone()), (c, a)]);
        }
        assert_eq!(edges.len(), 3 * 8 * 48);
        let times =
            |from: &str, to: &str| edges.iter().filter(|(a, b)| a == from && b == to).count();
        assert!(
            edges
                .iter()
                .all(|(a, b)| times(a, b) == 1 && times(b, a) == 1)
        );
        // A polygon of 48 sides holds 0.3 % less than the circle; turned inside out the volume would be negative.
        let exact = PI * (0.03_f64.powi(2) - 0.01_f64.powi(2)) * 0.1;
        assert!(
            (volume / exact - 1.0).abs() < 0.004,
            "{volume} against {exact}"
        );
    }

    #[test]
    fn a_line_that_cannot_be_meant_is_refused_with_what_to_write() {
        for (from, to, says) in [
            ("air 20 C", "20 C", "`inside air 20.0 C`"),
            (
                "air 20 C",
                "surface 20 C, 8 W/m2K",
                "`inside surface 20.0 C`",
            ),
            ("air 20 C", "air 20 C, 3 mm", "25 W/m2K, 10 %"),
            ("air 20 C", "air -5 C", "check the numbers"),
            (
                "12.5 mm plasterboard",
                "plasterboard",
                "`layer 100 mm brick",
            ),
            ("80 mm foam", "0 mm foam", "check"),
            ("foam, 0.035 W/(m K), 10 %", "unobtainium", "`layer 80 mm "),
            ("4 x 2.5 m", "4 x 2.5 x 0.2 m", "`layer` lines"),
            ("heat below 120 W", "heat 120 W", "`below` or `above`"),
            (
                "heat below 120 W",
                "surface below 40 C",
                "`keep inside above 40.0 C`",
            ),
            ("heat below 120 W", "heat below 120 W sideways", "sideways"),
            (
                "keep  ",
                "colour red\n  keep  ",
                "size, inside, layer, studs, with, outside and keep",
            ),
        ] {
            assert!(WALL.contains(from), "{from}");
            let why = full(&WALL.replacen(from, to, 1)).unwrap_err();
            let words = format!("{} {}", why.what, why.fix);
            assert!(words.contains(says), "{to}: {words}");
        }
    }
}
