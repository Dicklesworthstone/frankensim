//! `frankensim part <file>`: the first questions about a CAD part. How large is it, is it closed, what does it weigh in this
//! material, where does it balance, and how thin is its thinnest wall?
//!
//! The answers belong to facets: those of an STL file, or those laid on the faces of a STEP file until the volume is right
//! within [`WANTED`]. [`MeshMoments`] integrates over them, and [`Bvh`] looks for the wall behind the middle of each. An STL
//! file carries no unit, so the reader has to name one. An open surface encloses nothing: it gets no volume and no weight.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fmt::Write as _;
use std::path::Path;

use fs_geom::{Point3, Vec3};
use fs_query::{MeshMoments, MeshMomentsError};
use fs_rep_mesh::{Bvh, Soup};

use crate::as_built_command::{LENGTHS, Unit, length};
use crate::cli_output::figure;
use crate::material_command::find;
use crate::step_part::{self, Laid};
use crate::{CommandOutput, Diagnostic, OutputMode, discover, exit, push_json_string, refusal};

pub(crate) const USAGE: &str = "frankensim part <file.step> [--material <card> | --density <value>] [--wall <length>], or with an \
                                STL file and its `--unit <um|mm|cm|m|inch>`";
const NO_CLAIM: &str = "These numbers belong to the facets in the file. A curved face is only as exact as its facets, a surface \
                        that cuts through itself is not noticed, and a wall may be thinner between the places looked at";
const NO_CLAIM_STEP: &str = "These numbers belong to facets laid on the faces of the solids in the file. Loose surfaces are left \
                             out, a surface that cuts through itself is not noticed, and a wall may be thinner between the places \
                             looked at";
/// The share of the volume of a STEP part that may lie between its round faces and their facets.
const WANTED: f64 = 1e-3;
/// About five million facets.
const MAX_FILE_BYTES: u64 = 256 * 1024 * 1024;
/// The last digit of a coordinate in single precision, as a share of the largest one.
const GRAIN: f64 = 2.4e-7;

/// Why there is no answer, and what to do instead.
#[derive(Debug)]
struct Refused {
    status: u8,
    code: &'static str,
    what: String,
    fix: String,
}

impl Refused {
    fn new(
        status: u8,
        code: &'static str,
        what: impl Into<String>,
        fix: impl Into<String>,
    ) -> Self {
        let (what, fix) = (what.into(), fix.into());
        Self {
            status,
            code,
            what,
            fix,
        }
    }
}

/// Lengths are in the unit of the file.
struct Part {
    size: [f64; 3],
    facets: usize,
    bodies: usize,
    cavities: usize,
    /// Closed pieces of surface that enclose nothing.
    flat: usize,
    /// Every facet faced inward, and all were turned around.
    turned: bool,
    moments: MeshMoments,
    wall: Option<Wall>,
}

struct Wall {
    thinnest: f64,
    /// Half way between the two faces.
    at: [f64; 3],
    /// Facets behind whose middle a wall was found.
    seen: usize,
    /// How many facets have a thinner wall than the limit, and their area.
    thinner: Option<(usize, f64)>,
}

struct Density {
    si: f64,
    /// The lowest and the highest value the source allows for.
    range: Option<(f64, f64)>,
    /// The card, or `None` for a number on the command line.
    card: Option<String>,
}

struct Request<'a> {
    file: &'a Path,
    unit: Option<Unit>,
    material: Option<&'a str>,
    density: Option<f64>,
    wall: Option<&'a str>,
}

struct Answer {
    unit: Unit,
    /// How the facets stand for the faces of a STEP file.
    laid: Option<Laid>,
    part: Part,
    density: Option<Density>,
    /// The smallest wall asked for, in the unit of the file.
    limit: Option<f64>,
}

fn parse(args: &[OsString]) -> Result<Request<'_>, String> {
    let (mut file, mut unit, mut material, mut density, mut wall) = (None, None, None, None, None);
    let mut rest = args.iter();
    while let Some(word) = rest.next() {
        let end = match word.to_str() {
            Some("--unit") => &mut unit,
            Some("--material") => &mut material,
            Some("--density") => &mut density,
            Some("--wall") => &mut wall,
            Some(option) if option.starts_with('-') => {
                return Err(format!("it does not know `{option}`"));
            }
            _ => {
                if file.replace(Path::new(word)).is_some() {
                    return Err("it takes one file".to_owned());
                }
                continue;
            }
        };
        let value = rest
            .next()
            .and_then(|value| value.to_str())
            .ok_or_else(|| format!("`{}` needs a value", word.to_string_lossy()))?;
        if end.replace(value).is_some() {
            return Err(format!("`{}` stands there twice", word.to_string_lossy()));
        }
    }
    if material.is_some() && density.is_some() {
        return Err("a material brings its own density; give `--material` or `--density`".into());
    }
    let unit = unit
        .map(|name| LENGTHS.iter().copied().find(|unit| unit.0 == name))
        .map(|found| found.ok_or("`--unit` takes um, mm, cm, m or inch"))
        .transpose()?;
    let density = density
        .map(|text| match find::si(text, fs_qty::Density::DIMS) {
            Ok(value) if value > 0.0 && value.is_finite() => Ok(value),
            Ok(_) => Err(format!("`{text}` is no density; write it as `2700 kg/m^3`")),
            Err(why) => Err(why),
        })
        .transpose()?;
    Ok(Request {
        file: file.ok_or("it needs a STEP or an STL file")?,
        unit,
        material,
        density,
        wall,
    })
}

/// The facets, and how they were laid if the file is a STEP file.
fn read(file: &Path) -> Result<(Soup, Option<Laid>), Refused> {
    let shown = file.display();
    let refused = |why: String, fix: &str| {
        let what = format!("cannot read `{shown}`: {why}");
        Refused::new(exit::INPUT, "cli-part-read", what, fix)
    };
    let unread = |why: String| refused(why, "name a STEP or an STL file from a CAD program");
    let meta = std::fs::metadata(file).map_err(|why| unread(why.to_string()))?;
    if meta.len() > MAX_FILE_BYTES {
        let most = MAX_FILE_BYTES >> 20;
        return Err(unread(format!("it is larger than {most} MiB")));
    }
    let bytes = std::fs::read(file).map_err(|why| unread(why.to_string()))?;
    if step_part::is_step(&bytes) {
        let fix = "export the part from the CAD program as STL, and name its unit with `--unit`";
        let (soup, laid) = step_part::read(&bytes, WANTED).map_err(|why| refused(why, fix))?;
        return Ok((soup, Some(laid)));
    }
    let soup = fs_io::stl::read_stl(&bytes).map_err(|why| unread(why.to_string()))?;
    if soup.triangles.is_empty() {
        return Err(unread("it holds no facet".to_owned()));
    }
    Ok((soup, None))
}

fn array(p: Point3) -> [f64; 3] {
    [p.x, p.y, p.z]
}

fn low_and_size(soup: &Soup) -> ([f64; 3], [f64; 3]) {
    let mut low = [f64::INFINITY; 3];
    let mut high = [f64::NEG_INFINITY; 3];
    for p in &soup.positions {
        for (axis, x) in array(*p).into_iter().enumerate() {
            low[axis] = low[axis].min(x);
            high[axis] = high[axis].max(x);
        }
    }
    (low, [0, 1, 2].map(|axis| high[axis] - low[axis]))
}

/// How many edges are not used as often one way as the other, and the first of them. Only a surface without such an edge
/// encloses a volume.
fn open_edges(soup: &Soup) -> Option<(usize, [Point3; 2])> {
    let mut ways: BTreeMap<(u32, u32), i64> = BTreeMap::new();
    for &[a, b, c] in &soup.triangles {
        for (from, to) in [(a, b), (b, c), (c, a)] {
            if from != to {
                *ways.entry((from.min(to), from.max(to))).or_default() +=
                    if from < to { 1 } else { -1 };
            }
        }
    }
    let mut open = ways.iter().filter(|(_, way)| **way != 0);
    let (&(a, b), _) = open.next()?;
    let ends = [a, b].map(|corner| soup.positions[corner as usize]);
    Some((1 + open.count(), ends))
}

/// How many facets the file holds twice, facing the same way. They would count twice in the volume.
fn doubled(soup: &Soup) -> usize {
    let mut seen = BTreeSet::new();
    let facets = soup.triangles.iter().copied();
    facets
        .filter(|&[a, b, c]| a != b && b != c && c != a)
        .filter(|&[a, b, c]| {
            let from_the_lowest = [[a, b, c], [b, c, a], [c, a, b]].into_iter().min();
            !seen.insert(from_the_lowest)
        })
        .count()
}

/// The lowest and the highest corner of a piece.
fn bounds(piece: &[[[f64; 3]; 3]]) -> [[f64; 3]; 2] {
    let corners = || piece.iter().flatten();
    [
        [0, 1, 2].map(|axis| corners().fold(f64::INFINITY, |low, p| low.min(p[axis]))),
        [0, 1, 2].map(|axis| corners().fold(f64::NEG_INFINITY, |high, p| high.max(p[axis]))),
    ]
}

/// The numbers of the facets of every connected piece of the surface.
fn pieces(soup: &Soup) -> Vec<Vec<usize>> {
    fn root(above: &mut [usize], mut corner: usize) -> usize {
        while above[corner] != corner {
            above[corner] = above[above[corner]];
            corner = above[corner];
        }
        corner
    }
    let mut above: Vec<usize> = (0..soup.positions.len()).collect();
    for &[a, b, c] in &soup.triangles {
        for other in [b, c] {
            let (one, two) = (
                root(&mut above, a as usize),
                root(&mut above, other as usize),
            );
            above[one.max(two)] = one.min(two);
        }
    }
    let mut pieces: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (facet, corners) in soup.triangles.iter().enumerate() {
        pieces
            .entry(root(&mut above, corners[0] as usize))
            .or_default()
            .push(facet);
    }
    pieces.into_values().collect()
}

/// These facets by themselves.
fn alone(soup: &Soup, facets: &[usize]) -> Soup {
    let used = facets.iter().flat_map(|&facet| soup.triangles[facet]);
    let corners: Vec<u32> = used.collect::<BTreeSet<_>>().into_iter().collect();
    let own = |corner: u32| corners.partition_point(|&other| other < corner) as u32;
    Soup {
        positions: corners
            .iter()
            .map(|&corner| soup.positions[corner as usize])
            .collect(),
        triangles: facets
            .iter()
            .map(|&facet| soup.triangles[facet].map(own))
            .collect(),
    }
}

/// The wall behind the middle of every facet, straight through the body it belongs to.
fn wall(body: &Soup, size: [f64; 3], grain: f64, limit: Option<f64>) -> Option<Wall> {
    let tree = Bvh::build(body);
    let far = 2.0 * size.iter().sum::<f64>();
    let mut thinnest: Option<(f64, [f64; 3])> = None;
    let (mut seen, mut thinner, mut thinner_area) = (0, 0, 0.0);
    for facet in 0..body.triangles.len() {
        let [a, b, c] = body.tri(facet);
        let (u, v) = (b.delta_from(a), c.delta_from(a));
        let across = Vec3::new(
            u.y * v.z - u.z * v.y,
            u.z * v.x - u.x * v.z,
            u.x * v.y - u.y * v.x,
        );
        let twice = across.norm();
        if !(twice > 0.0 && twice.is_finite()) {
            continue;
        }
        let inward = across.scale(-1.0 / twice);
        let middle = Point3::new(
            (a.x + b.x + c.x) / 3.0,
            (a.y + b.y + c.y) / 3.0,
            (a.z + b.z + c.z) / 3.0,
        );
        // The ray leaves the part through a facet that faces its way. The facet it starts on lies within `grain`.
        let Some(hit) = tree
            .raycast_exact_classified(body, middle, inward, grain, far)
            .filter(|hit| hit.orientation_sign > 0)
        else {
            continue;
        };
        seen += 1;
        if limit.is_some_and(|limit| hit.t < limit - grain) {
            thinner += 1;
            thinner_area += twice / 2.0;
        }
        if thinnest.is_none_or(|(least, _)| hit.t < least) {
            thinnest = Some((hit.t, array(middle.offset(inward.scale(hit.t / 2.0)))));
        }
    }
    let (thinnest, at) = thinnest?;
    Some(Wall {
        thinnest,
        at,
        seen,
        thinner: limit.map(|_| (thinner, thinner_area)),
    })
}

/// What two bodies say together.
fn both(one: Wall, two: Wall) -> Wall {
    let (seen, thinner) = (one.seen + two.seen, one.thinner.zip(two.thinner));
    let least = if two.thinnest < one.thinnest {
        two
    } else {
        one
    };
    Wall {
        seen,
        thinner: thinner.map(|((n, area), (m, more))| (n + m, area + more)),
        ..least
    }
}

/// Everything the facets say. `limit` is the smallest wall asked for, in the unit of the file.
fn look(mut soup: Soup, unit: &str, limit: Option<f64>) -> Result<Part, Refused> {
    let refused = |what: String, fix: &str| Refused::new(exit::REFUSED, "cli-part-open", what, fix);
    let (low, size) = low_and_size(&soup);
    if let Some((edges, ends)) = open_edges(&soup) {
        let [from, to] = ends.map(|p| array(p).map(figure).join(", "));
        return Err(refused(
            format!(
                "the surface is not closed, so it has no volume and no weight: {edges} of its edges {} no matching neighbour, \
                 the first from ({from}) to ({to}) {unit}",
                if edges == 1 { "has" } else { "have" }
            ),
            "close the hole there in the CAD program, or let all facets face outward, and export the part again",
        ));
    }
    let twice = doubled(&soup);
    if twice > 0 {
        return Err(refused(
            format!(
                "{twice} of the {} facets are in the file twice, so the part would weigh too much",
                soup.triangles.len()
            ),
            "export every body once",
        ));
    }
    let broken = |why: MeshMomentsError| {
        refused(
            format!("the surface encloses no volume: {why}"),
            "export the part as a solid body, not as a surface",
        )
    };
    let bulk = size.iter().sum::<f64>().powi(3);
    let (mut bodies, mut cavities, mut flat, mut total) = (Vec::new(), Vec::new(), 0, 0.0);
    for facets in pieces(&soup) {
        let corners = facets.iter().map(|&facet| soup.tri(facet).map(array));
        let piece: Vec<_> = corners.collect();
        let (volume, _) = MeshMoments::signed_volume_and_area(&piece).map_err(broken)?;
        total += volume;
        if volume.abs() <= 1e-15 * bulk {
            flat += 1;
        } else if volume > 0.0 {
            bodies.push((bounds(&piece), facets));
        } else {
            cavities.push((bounds(&piece), facets));
        }
    }
    let turned = total < 0.0;
    if turned {
        std::mem::swap(&mut bodies, &mut cavities);
        for corners in &mut soup.triangles {
            corners.swap(1, 2);
        }
    }
    // The volume of a cavity is taken off, so it has to lie in a body: the smallest one around it.
    let holds = |[low, high]: &[[f64; 3]; 2], [least, most]: &[[f64; 3]; 2]| {
        (0..3).all(|axis| low[axis] <= least[axis] && most[axis] <= high[axis])
    };
    let room = |[low, high]: &[[f64; 3]; 2]| {
        let sides = (0..3).map(|axis| high[axis] - low[axis]);
        sides.product::<f64>()
    };
    let counted = (bodies.len(), cavities.len());
    for (cavity, facets) in cavities {
        let around = bodies.iter_mut().filter(|(body, _)| holds(body, &cavity));
        let Some((_, own)) = around.min_by(|(a, _), (b, _)| room(a).total_cmp(&room(b))) else {
            let [from, to] = cavity.map(|p| p.map(figure).join(", "));
            return Err(refused(
                format!(
                    "the facets of one body face the other way than the rest, so its volume has no sign: it lies between ({from}) \
                     and ({to}) {unit}"
                ),
                "let the facets of every body face outward, and export the part again",
            ));
        };
        own.extend(facets);
    }
    let moments = MeshMoments::from_soup(&soup).map_err(broken)?;
    let largest = (0..3).fold(0.0, |most: f64, axis| {
        most.max(low[axis].abs())
            .max((low[axis] + size[axis]).abs())
    });
    // Bodies may touch or overlap. A ray through one of them must not end at another.
    let walls = bodies
        .iter()
        .filter_map(|(_, facets)| wall(&alone(&soup, facets), size, GRAIN * largest, limit));
    let wall = walls.reduce(both);
    Ok(Part {
        size,
        facets: soup.triangles.len(),
        bodies: counted.0,
        cavities: counted.1,
        flat,
        turned,
        moments,
        wall,
    })
}

/// The density a card gives at room temperature. Two cards or two conditions that disagree leave the choice to the reader.
fn density_of(name: &str, file: &Path) -> Result<Density, Refused> {
    let refused =
        |what: String, fix: String| Refused::new(exit::INPUT, "cli-part-material", what, fix);
    let own = "give the density itself, such as `--density \"2700 kg/m^3\"`";
    let unread = |(_, _, why): (u8, &str, String)| refused(why, own.to_owned());
    let path = Path::new(name);
    let cards = if path.is_file() {
        let stem = path.file_stem().unwrap_or_default().to_string_lossy();
        vec![(
            stem.into_owned(),
            discover::read_pack(path).map_err(unread)?,
        )]
    } else {
        let called = crate::short_form::cards_called(name, file);
        let called = called.map_err(|(what, fix)| refused(what, format!("{fix}. Or {own}")))?;
        let mut cards = Vec::with_capacity(called.len());
        for (card, bytes) in called {
            let pack = discover::decode_pack(Path::new(&card), &bytes).map_err(unread)?;
            cards.push((card.trim_end_matches(".fsmcdpk").to_owned(), pack));
        }
        cards
    };
    let mut found: Vec<(Density, String)> = Vec::new();
    for (card, pack) in &cards {
        let Some(claims) = pack.claims_pack() else {
            continue;
        };
        for (sample, conditions) in
            find::in_a_room(claims.claims(), "density", fs_qty::Density::DIMS)
        {
            if sample.value <= 0.0
                || found
                    .iter()
                    .any(|(known, _)| known.si.to_bits() == sample.value.to_bits())
            {
                continue;
            }
            let mut words = format!("{} kg/m^3 ({card}", figure(sample.value));
            if !conditions.is_empty() {
                let _ = write!(words, ", with {conditions}");
            }
            words.push(')');
            let density = Density {
                si: sample.value,
                range: find::stated_range(&sample),
                card: Some(card.clone()),
            };
            found.push((density, words));
        }
    }
    match found.len() {
        1 => Ok(found.remove(0).0),
        0 => {
            let names: Vec<&str> = cards.iter().map(|(card, _)| card.as_str()).collect();
            Err(refused(
                format!(
                    "`{}` states no density at room temperature",
                    names.join("`, `")
                ),
                format!("{own}. `frankensim material find density` lists the cards that have one"),
            ))
        }
        _ => {
            let words: Vec<String> = found.into_iter().map(|(_, words)| words).collect();
            Err(refused(
                format!("`{name}` has more than one density: {}", words.join(", ")),
                format!("write the whole name of one card, or {own}"),
            ))
        }
    }
}

fn answer(args: &[OsString]) -> Result<Answer, Refused> {
    let usage = |what: String| Refused::new(exit::USAGE, "cli-part-usage", what, USAGE);
    let request = parse(args).map_err(usage)?;
    let (soup, laid) = read(request.file)?;
    let of_unit = |what, fix| Refused::new(exit::USAGE, "cli-part-unit", what, fix);
    let shown = request.file.display();
    let unit = match (laid.map(|laid| laid.unit), request.unit) {
        (Some(own), Some(asked)) if own != asked => {
            return Err(of_unit(
                format!("`{shown}` says that its lengths are in {}", own.0),
                "leave out `--unit`; a STEP file states its own".to_owned(),
            ));
        }
        (Some(unit), _) | (None, Some(unit)) => unit,
        (None, None) => {
            let [x, y, z] = low_and_size(&soup).1.map(figure);
            return Err(of_unit(
                format!(
                    "an STL file does not say its unit, and the numbers in `{shown}` span {x} x {y} x {z}"
                ),
                format!("add `--unit mm` if the part is {x} mm long in x, or um, cm, m or inch"),
            ));
        }
    };
    let limit = request
        .wall
        .map(|text| {
            length(text, Some(unit))
                .filter(|metres| *metres > 0.0)
                .map(|metres| metres / unit.1)
                .ok_or_else(|| usage(format!("`{text}` is no wall; write it as `0.8mm`")))
        })
        .transpose()?;
    let density = match (request.material, request.density) {
        (Some(name), _) => Some(density_of(name, request.file)?),
        (None, Some(si)) => Some(Density {
            si,
            range: None,
            card: None,
        }),
        (None, None) => None,
    };
    Ok(Answer {
        unit,
        laid,
        part: look(soup, unit.0, limit)?,
        density,
        limit,
    })
}

/// An area or a volume in m, cm or mm to that power, or in inches for a part in inches.
fn power(si: f64, exponent: i32, unit: Unit) -> String {
    let (name, metres) = if unit.0 == "inch" {
        unit
    } else {
        [("m", 1.0), ("cm", 1e-2)]
            .into_iter()
            .find(|(_, metres): &Unit| si >= 0.1 * metres.powi(exponent))
            .unwrap_or(("mm", 1e-3))
    };
    format!("{} {name}^{exponent}", figure(si / metres.powi(exponent)))
}

fn weight(kg: f64) -> String {
    match kg {
        kg if kg >= 1.0 => format!("{} kg", figure(kg)),
        kg if kg >= 1e-3 => format!("{} g", figure(1e3 * kg)),
        kg => format!("{} mg", figure(1e6 * kg)),
    }
}

/// Coordinates for a reader: what is nothing but rounding is 0.
fn place(at: [f64; 3], size: [f64; 3]) -> String {
    let least = 1e-9 * size.iter().sum::<f64>();
    at.map(|x| figure(if x.abs() < least { 0.0 } else { x }))
        .join(", ")
}

fn count(n: usize, one: &str, many: &str) -> String {
    match n {
        1 => format!("one {one}"),
        n => format!("{n} {many}"),
    }
}

impl Answer {
    fn volume(&self) -> f64 {
        self.part.moments.volume * self.unit.1.powi(3)
    }

    fn area(&self) -> f64 {
        self.part.moments.surface_area * self.unit.1.powi(2)
    }

    fn no_claim(&self) -> &'static str {
        self.laid.map_or(NO_CLAIM, |_| NO_CLAIM_STEP)
    }

    /// About the balance point, along the axes of the file [kg m^2].
    fn inertia(&self, density: &Density) -> [[f64; 3]; 3] {
        let mass = density.si * self.volume();
        let turn = self.part.moments.inertia_for_mass(mass);
        turn.map(|row| row.map(|value| value * self.unit.1.powi(2)))
    }

    fn text(&self) -> String {
        let (part, unit) = (&self.part, self.unit.0);
        let [x, y, z] = part.size.map(figure);
        let mut out = format!(
            "The part spans {x} x {y} x {z} {unit}. It is closed: {}",
            count(part.bodies, "body", "bodies")
        );
        if part.cavities > 0 {
            let _ = write!(out, " with {}", count(part.cavities, "cavity", "cavities"));
        }
        if part.flat > 0 {
            let flat = count(part.flat, "flat piece", "flat pieces");
            let _ = write!(out, ", and {flat} of surface without volume");
        }
        let _ = writeln!(out, ", {} facets.", part.facets);
        if let Some(laid) = self.laid.filter(|laid| laid.volume_off > 0.0) {
            let _ = writeln!(
                out,
                "Its round faces were meshed. The facets lie within {} {unit} of them, so the volume is right within about {} %.",
                figure(laid.off),
                figure(100.0 * laid.volume_off / part.moments.volume)
            );
        }
        if part.turned {
            out.push_str("The facets of the file face inward. They were read turned around.\n");
        }
        if part.bodies > 1 {
            out.push_str("Where two of the bodies overlap, the volume counts twice.\n");
        }
        let _ = writeln!(
            out,
            "\n  volume         {}\n  surface        {}\n  balance point  {} {unit}",
            power(self.volume(), 3, self.unit),
            power(self.area(), 2, self.unit),
            place(part.moments.com, part.size)
        );
        match &self.density {
            Some(density) => self.weigh(&mut out, density),
            None => {
                out.push_str("  weight         add `--material <card>` or `--density <value>`\n")
            }
        }
        match &part.wall {
            Some(wall) => self.walls(&mut out, wall),
            None => out.push_str("  thinnest wall  none found behind the middle of any facet\n"),
        }
        let _ = writeln!(out, "\n{}.", self.no_claim());
        out
    }

    fn weigh(&self, out: &mut String, density: &Density) {
        let volume = self.volume();
        let _ = write!(
            out,
            "  weight         {} at {} kg/m^3",
            weight(density.si * volume),
            figure(density.si)
        );
        let _ = match (&density.card, density.range) {
            (None, _) => writeln!(out),
            (Some(card), None) => {
                writeln!(
                    out,
                    " from {card}, which states no uncertainty for its density"
                )
            }
            (Some(card), Some((low, high))) => writeln!(
                out,
                " from {card}, between {} and {} over the range it states",
                weight(low * volume),
                weight(high * volume)
            ),
        };
        let turn = self.inertia(density);
        let least = 1e-9 * (turn[0][0] + turn[1][1] + turn[2][2]);
        let shown = |a: usize, b: usize| {
            let value = turn[a][b];
            figure(if value.abs() < least { 0.0 } else { value })
        };
        let _ = writeln!(
            out,
            "  inertia        xx {}, yy {}, zz {}, xy {}, xz {}, yz {} kg m^2 about the balance point",
            shown(0, 0),
            shown(1, 1),
            shown(2, 2),
            shown(0, 1),
            shown(0, 2),
            shown(1, 2)
        );
    }

    fn walls(&self, out: &mut String, wall: &Wall) {
        let unit = self.unit.0;
        let _ = writeln!(
            out,
            "  thinnest wall  {} {unit} at {} {unit}, seen from the middle of {} of {} facets",
            figure(wall.thinnest),
            place(wall.at, self.part.size),
            wall.seen,
            self.part.facets
        );
        let (Some(limit), Some((facets, area))) = (self.limit, wall.thinner) else {
            return;
        };
        let limit = figure(limit);
        let _ = if facets == 0 {
            writeln!(
                out,
                "                 nowhere thinner than {limit} {unit} at these places"
            )
        } else {
            writeln!(
                out,
                "                 thinner than {limit} {unit} behind {} or {} % of the surface",
                count(facets, "facet", "facets"),
                figure(100.0 * area / self.part.moments.surface_area)
            )
        };
    }

    fn json(&self) -> String {
        let part = &self.part;
        let mut out = String::from(
            "{\"schema\":\"frankensim.part-result.v1\",\"command\":\"part\",\"status\":\"ok\",\"unit\":",
        );
        push_json_string(&mut out, self.unit.0);
        let _ = write!(
            out,
            ",\"size\":{:?},\"facets\":{},\"bodies\":{},\"cavities\":{},\"flat_pieces\":{},\"facets_turned\":{},\
             \"volume_m3\":{:?},\"surface_m2\":{:?},\"balance_point\":{:?}",
            part.size,
            part.facets,
            part.bodies,
            part.cavities,
            part.flat,
            part.turned,
            self.volume(),
            self.area(),
            part.moments.com
        );
        if let Some(laid) = &self.laid {
            let volume_off = laid.volume_off * self.unit.1.powi(3);
            let _ = write!(
                out,
                ",\"facets_within\":{:?},\"volume_within_m3\":{volume_off:?}",
                laid.off
            );
        }
        if let Some(density) = &self.density {
            let volume = self.volume();
            let _ = write!(
                out,
                ",\"density_kg_m3\":{:?},\"mass_kg\":{:?},\"mass_range_kg\":{},\"inertia_kg_m2\":{:?},\"card\":",
                density.si,
                density.si * volume,
                density.range.map_or("null".to_owned(), |(low, high)| {
                    format!("{:?}", [low * volume, high * volume])
                }),
                self.inertia(density)
            );
            match &density.card {
                Some(card) => push_json_string(&mut out, card),
                None => out.push_str("null"),
            }
        }
        if let Some(wall) = &part.wall {
            let _ = write!(
                out,
                ",\"thinnest_wall\":{:?},\"thinnest_wall_at\":{:?},\"facets_with_a_wall\":{}",
                wall.thinnest, wall.at, wall.seen
            );
            if let (Some(limit), Some((facets, area))) = (self.limit, wall.thinner) {
                let _ = write!(
                    out,
                    ",\"wall_limit\":{limit:?},\"thinner_facets\":{facets},\"thinner_share\":{:?}",
                    area / part.moments.surface_area
                );
            }
        }
        out.push_str(",\"no_claim\":");
        push_json_string(&mut out, self.no_claim());
        out.push_str("}\n");
        out
    }
}

pub(crate) fn run(args: &[OsString], mode: OutputMode) -> CommandOutput {
    match answer(args) {
        Ok(answer) => CommandOutput {
            exit_code: exit::SUCCESS,
            stdout: match mode {
                OutputMode::Text => answer.text(),
                OutputMode::Json => answer.json(),
            },
            stderr: String::new(),
        },
        Err(why) => {
            let told = Diagnostic::new("part", why.code, why.what, why.fix);
            refusal(mode, why.status, &told, None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json_read::JsonValue;

    fn example(name: &str) -> String {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples");
        root.join(name).to_str().unwrap().to_owned()
    }

    fn soup(name: &str) -> Soup {
        read(Path::new(&example(name))).unwrap().0
    }

    fn supplier(name: &str) -> String {
        example(&format!(
            "../data/cad-import-corpus/sources/adafruit-{name}"
        ))
    }

    fn asked(words: &[&str]) -> Result<Answer, Refused> {
        let words: Vec<OsString> = words.iter().map(OsString::from).collect();
        answer(&words)
    }

    fn close(value: f64, wanted: f64) {
        assert!(
            (value - wanted).abs() <= 1e-9 * wanted.abs().max(1e-12),
            "{value} against {wanted}"
        );
    }

    /// 12 x 10 x 6 mm, against the closed forms for a box.
    #[test]
    fn a_box_has_the_weight_the_inertia_and_the_wall_of_a_box() {
        let file = example("heatsink-fan/film/box.stl");
        let ask = |unit| asked(&[&file, "--unit", unit, "--density", "2700 kg/m^3"]).unwrap();
        let mm = ask("mm");
        close(mm.volume(), 720e-9);
        close(mm.area(), 504e-6);
        let turn = mm.inertia(mm.density.as_ref().unwrap());
        let mass = 2700.0 * 720e-9;
        for (axis, (a, b)) in [(10.0, 6.0), (12.0, 6.0), (12.0, 10.0)]
            .into_iter()
            .enumerate()
        {
            close(turn[axis][axis], mass * (a * a + b * b) * 1e-6 / 12.0);
        }
        let wall = mm.part.wall.as_ref().unwrap();
        close(wall.thinnest, 6.0);
        assert_eq!((wall.seen, mm.part.facets, mm.part.bodies), (12, 12, 1));
        close(ask("inch").volume(), 720.0 * 0.0254_f64.powi(3));
        let page = mm.text();
        for said in [
            "12 x 10 x 6 mm",
            "one body",
            "0.72 cm^3",
            "5.04 cm^2",
            "1.944 g",
            "wall  6 mm",
        ] {
            assert!(page.contains(said), "{said}: {page}");
        }
    }

    #[test]
    fn a_turned_part_keeps_its_volume_and_its_wall() {
        let ask = |name| look(soup(name), "m", None).unwrap();
        let upright = ask("heatsink-fan/heatsink.stl");
        let turned = ask("heatsink-fan/heatsink-rotated.stl");
        for part in [&upright, &turned] {
            assert!((part.moments.volume - 5.28e-5).abs() < 1e-9);
            assert!((part.wall.as_ref().unwrap().thinnest - 0.005).abs() < 1e-7);
        }
    }

    #[test]
    fn an_open_part_gets_no_weight_and_the_place_of_its_hole() {
        let mut open = soup("heatsink-fan/film/box.stl");
        open.triangles.pop();
        let why = look(open, "mm", None).err().unwrap();
        assert_eq!((why.status, why.code), (exit::REFUSED, "cli-part-open"));
        assert!(why.what.contains("3 of its edges have no"), "{}", why.what);
    }

    #[test]
    fn a_part_inside_out_is_turned_around_and_a_cavity_is_taken_off() {
        let solid = soup("heatsink-fan/film/box.stl");
        let mut inside_out = solid.clone();
        for corners in &mut inside_out.triangles {
            corners.swap(1, 2);
        }
        let part = look(inside_out.clone(), "mm", None).unwrap();
        assert!(part.turned);
        close(part.moments.volume, 720.0);
        assert_eq!((part.bodies, part.cavities), (1, 0));

        // The same box at half its size, facing inward, around the same middle.
        let (low, size) = low_and_size(&solid);
        let first = u32::try_from(solid.positions.len()).unwrap();
        let mut hollow = solid;
        hollow
            .positions
            .extend(inside_out.positions.iter().map(|p| {
                let at = |x: f64, axis: usize| 0.5 * (x + low[axis] + 0.5 * size[axis]);
                Point3::new(at(p.x, 0), at(p.y, 1), at(p.z, 2))
            }));
        let inner = inside_out.triangles.iter();
        hollow
            .triangles
            .extend(inner.map(|corners| corners.map(|corner| corner + first)));
        let part = look(hollow, "mm", Some(1.6)).unwrap();
        assert_eq!((part.bodies, part.cavities, part.turned), (1, 1, false));
        close(part.moments.volume, 720.0 - 90.0);
        let wall = part.wall.unwrap();
        close(wall.thinnest, 1.5);
        assert!(wall.thinner.unwrap().0 >= 4);
    }

    /// Beside the box, a second one: as it is, facing inward, and in the same place.
    #[test]
    fn a_body_that_would_count_wrongly_is_refused() {
        let with_second = |shift: f64, inward: bool| {
            let mut both = soup("heatsink-fan/film/box.stl");
            let first = u32::try_from(both.positions.len()).unwrap();
            let second = both.clone();
            let moved = second
                .positions
                .iter()
                .map(|p| Point3::new(p.x + shift, p.y, p.z));
            both.positions.extend(moved);
            both.triangles
                .extend(second.triangles.iter().map(|corners| {
                    let [a, b, c] = corners.map(|corner| corner + first);
                    if inward { [a, c, b] } else { [a, b, c] }
                }));
            both
        };
        let two = look(with_second(20.0, false), "mm", None).unwrap();
        assert_eq!((two.bodies, two.cavities), (2, 0));
        close(two.moments.volume, 1440.0);
        // Two boxes 0.01 mm into each other are no thinner than one of them.
        let wall = look(with_second(11.99, false), "mm", Some(7.0))
            .unwrap()
            .wall;
        let wall = wall.unwrap();
        close(wall.thinnest, 6.0);
        assert_eq!((wall.seen, wall.thinner.unwrap().0), (24, 8));
        let why = look(with_second(20.0, true), "mm", None).err().unwrap();
        assert!(why.what.contains("face the other way"), "{}", why.what);

        let mut twice = soup("heatsink-fan/film/box.stl");
        twice.triangles.extend(twice.triangles.clone());
        let why = look(twice, "mm", None).err().unwrap();
        assert!(why.what.contains("12 of the 24 facets"), "{}", why.what);
    }

    #[test]
    fn a_material_brings_its_density_and_says_where_it_is_from() {
        let file = example("heatsink-fan/film/box.stl");
        let line = [
            "part",
            &file,
            "--unit",
            "mm",
            "--material",
            "aluminum 6061-T6",
            "--json",
        ];
        let out = crate::run(line.map(str::to_owned));
        assert_eq!(out.exit_code, exit::SUCCESS, "{}", out.stderr);
        let result = JsonValue::parse(&out.stdout).unwrap();
        let density = result.f64_field("density_kg_m3").unwrap();
        assert!((2690.0..2720.0).contains(&density), "{density}");
        close(result.f64_field("mass_kg").unwrap(), density * 720e-9);
        assert_eq!(
            result.str_field("card"),
            Some("aluminum-6061-t6-mil-hdbk-5j")
        );

        let why = asked(&[&file, "--unit", "mm", "--material", "unobtainium"])
            .err()
            .unwrap();
        assert_eq!(why.code, "cli-part-material");
        assert!(why.fix.contains("--density"), "{}", why.fix);
    }

    /// `frankensim run box.stl` is the same command, and the question for the unit names the numbers of the file.
    #[test]
    fn run_hands_a_part_over_and_a_missing_unit_is_asked_for() {
        let file = example("heatsink-fan/film/box.stl");
        let ask = |line: &[&str]| crate::run(line.iter().map(|word| (*word).to_owned()));
        let own = ask(&["part", &file, "--unit", "mm", "--wall", "7"]);
        assert_eq!(own.exit_code, exit::SUCCESS, "{}", own.stderr);
        assert!(
            own.stdout.contains("thinner than 7 mm behind 4 facets"),
            "{}",
            own.stdout
        );
        let run = ask(&["run", &file, "--unit", "mm", "--wall", "7"]);
        assert_eq!(
            (run.exit_code, &run.stdout),
            (exit::SUCCESS, &own.stdout),
            "{}",
            run.stderr
        );
        let bare = ask(&["run", &file]);
        assert_eq!(bare.exit_code, exit::USAGE);
        assert!(bare.stderr.contains("span 12 x 10 x 6"), "{}", bare.stderr);
    }

    /// G2: supplier parts as STEP files, against the STL files their makers publish beside them.
    #[test]
    fn a_step_part_agrees_with_the_mesh_of_its_maker() {
        for (name, bodies) in [
            ("5128-macropad-keyplate", 1),
            ("4056-usbc-microb-cable", 2),
            ("413-large-solenoid", 5),
        ] {
            let step = asked(&[&supplier(&format!("{name}-step.step")), "--wall", "0.8"]).unwrap();
            let stl = supplier(&format!("{name}-stl.stl"));
            let stl = asked(&[&stl, "--unit", "mm"]).unwrap();
            let laid = step.laid.unwrap();
            assert_eq!((step.unit.0, step.part.bodies), ("mm", bodies), "{name}");
            let bound = laid.volume_off * 1e-9;
            assert!(bound <= WANTED * step.volume(), "{name}: {bound}");
            // 0.1 % more for the maker's own mesh, whose tolerance is not published.
            assert!(
                (step.volume() - stl.volume()).abs() <= bound + 1e-3 * stl.volume(),
                "{name}: {} and {}",
                step.volume(),
                stl.volume()
            );
            for axis in 0..3 {
                let apart = (step.part.size[axis] - stl.part.size[axis]).abs();
                assert!(apart <= 0.02, "{name}: {apart} mm along {axis}");
            }
            let page = step.text();
            assert!(
                page.contains("so the volume is right within about 0.0"),
                "{page}"
            );
            let json = JsonValue::parse(&step.json()).unwrap();
            close(json.f64_field("volume_within_m3").unwrap(), bound);
        }
    }

    #[test]
    fn a_step_part_states_its_own_unit_and_names_the_face_it_cannot_mesh() {
        let plate = supplier("5128-macropad-keyplate-step.step");
        let own = crate::run(["part", &plate].map(str::to_owned));
        assert_eq!(own.exit_code, exit::SUCCESS, "{}", own.stderr);
        let run = crate::run(["run", &plate].map(str::to_owned));
        assert_eq!((run.exit_code, run.stdout), (exit::SUCCESS, own.stdout));
        assert!(asked(&[&plate, "--unit", "mm"]).is_ok());
        let why = asked(&[&plate, "--unit", "inch"]).err().unwrap();
        assert_eq!(why.code, "cli-part-unit");
        assert!(why.what.contains("in mm"), "{}", why.what);

        let speaker = supplier("3923-mini-oval-speaker-step.step");
        let why = asked(&[&speaker]).err().unwrap();
        assert_eq!(why.code, "cli-part-read");
        assert!(why.what.contains("face #"), "{}", why.what);
        assert!(why.fix.contains("STL"), "{}", why.fix);
    }

    #[test]
    fn a_line_that_cannot_be_answered_is_refused() {
        let file = example("heatsink-fan/film/box.stl");
        let file = file.as_str();
        for (words, code) in [
            (vec![], "cli-part-usage"),
            (vec![file, "--unit", "yd"], "cli-part-usage"),
            (vec![file, "--unit", "mm", "--wall", "0"], "cli-part-usage"),
            (
                vec![file, "--unit", "mm", "--density", "2700 K"],
                "cli-part-usage",
            ),
            (
                vec![file, "--unit", "mm", "--density", "0 kg/m^3"],
                "cli-part-usage",
            ),
            (
                vec![
                    file,
                    "--unit",
                    "mm",
                    "--density",
                    "1 g/cm^3",
                    "--material",
                    "glass",
                ],
                "cli-part-usage",
            ),
            (vec!["no-such-part.stl", "--unit", "mm"], "cli-part-read"),
        ] {
            let why = asked(&words).err().unwrap();
            assert_eq!(why.code, code, "{words:?}: {}", why.what);
        }
    }
}
