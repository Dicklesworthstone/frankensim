//! `frankensim part <file>`: the first questions about a CAD part. How large is it, is it closed, what does it weigh in this
//! material, where does it balance, how thin is its thinnest wall, and at which frequencies does it ring?
//!
//! The answers belong to facets: those of an STL file, or those laid on the faces of a STEP file until the volume is right
//! within [`WANTED`]. [`MeshMoments`] integrates over them, and [`Bvh`] looks for the wall behind the middle of each. An STL
//! file carries no unit, so the reader has to name one. An open surface encloses nothing: it gets no volume and no weight.
//! The frequencies come from [`vibration`].

mod load;
mod solid;
mod vibration;

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fmt::Write as _;
use std::path::Path;

use fs_geom::{Point3, Vec3};
use fs_matdb::PropertySample;
use fs_matdb_store::CatalogPack;
use fs_qty::{Dimensionless, Force, Stress};
use fs_query::{MeshMoments, MeshMomentsError};
use fs_rep_mesh::{Bvh, Soup};

use crate::as_built_command::{LENGTHS, Unit, length};
use crate::cli_output::figure;
use crate::kitchen_appliance::with_cx;
use crate::material_command::find;
use crate::step_part::{self, Laid};
use crate::{CommandOutput, Diagnostic, OutputMode, discover, exit, push_json_string, refusal};
use load::{Bends, Peak, Push};
use solid::{Body, Material, Meshes, Shell, Side, Why};
use vibration::Mode;

pub(crate) const USAGE: &str = "frankensim part <file.step> [--only <part of an assembly>] [--material <card> | --density <value>] [--wall <length>] [--hold \
                                <z=min | \"x=0, x=80\" | nothing> [--frequencies <1 to 20>] [--load <\"200 N along -z on x=max\">] \
                                [[--young <value>] --poisson <ratio>]], or with an STL file and its `--unit <um|mm|cm|m|inch>`";
const NO_CLAIM: &str = "These numbers belong to the facets in the file. A curved face is only as exact as its facets, a surface \
                        that cuts through itself is not noticed, and a wall may be thinner between the places looked at";
const NO_CLAIM_STEP: &str = "These numbers belong to facets laid on the faces of the solids in the file. Loose surfaces are left \
                             out, a surface that cuts through itself is not noticed, and a wall may be thinner between the places \
                             looked at";
const NO_CLAIM_HELD: &str = "The material is taken as even and alike in every direction. The held faces do not move at all; a real \
                             clamp gives a little";
const NO_CLAIM_RINGS: &str = "The frequencies are those of small vibrations without damping. A clamp that gives lowers them, and \
                              so does everything fastened to the part";
const NO_CLAIM_LOAD: &str = "The load is steady and spread evenly, the material springs back, and the movement is small. \
                             Buckling, creep, and loads that come again and again are not looked at";
const MOST_FREQUENCIES: usize = 20;
/// A frequency or a movement that the finer mesh changes by more than this share is called rough.
const ROUGH: f64 = 0.03;
/// A movement above this share of the size of the part is no small one.
const LARGE: f64 = 0.05;
/// The share of the volume of a STEP part that may lie between its round faces and their facets.
const WANTED: f64 = 1e-3;
/// A STEP part with more facets than this is held with fewer, laid for that alone. Its small fillets would otherwise ask for
/// more nodes than an answer can be computed with, and they hardly change how the part bends and rings.
const HELD_FACETS: usize = 2_000;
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
    /// The facets, turned around if they faced inward.
    soup: Soup,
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
    /// A shorter way through than the wall, if there is one, between faces that stand at an angle.
    slanted: Option<Slanted>,
}

/// A way through the body from one face to another that stands at an angle to it. Where the two meet in an edge it goes
/// to nothing, so its length says how fine the facets are there, and not how thick the part is.
struct Slanted {
    through: f64,
    /// Half way between the two faces.
    at: [f64; 3],
    degrees: f64,
}

/// Two faces have a wall between them if they are parallel within 25 degrees: this is the cosine of that. No draft angle
/// comes near it, and the usual edges of 30, 45 and 60 degrees are no walls.
const FACING: f64 = 0.906_307_787;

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
    /// One product of an assembly.
    only: Option<&'a str>,
    unit: Option<Unit>,
    material: Option<&'a str>,
    density: Option<f64>,
    wall: Option<&'a str>,
    hold: Option<&'a str>,
    /// How many frequencies are asked for.
    frequencies: Option<usize>,
    load: Option<&'a str>,
    /// Young's modulus [Pa]. It comes with a Poisson ratio.
    young: Option<f64>,
    /// The Poisson ratio, alone if a card brings the modulus.
    poisson: Option<f64>,
}

/// How stiff the material is.
struct Elastic {
    modulus: f64,
    /// The lowest and the highest modulus the source allows for.
    range: Option<(f64, f64)>,
    poisson: f64,
    /// The card, or `None` for numbers on the command line.
    card: Option<String>,
    /// The card gives the modulus, and the command line the Poisson ratio.
    own_ratio: bool,
}

/// A plane: the axis, and the coordinate in the unit of the file.
type Plane = (usize, f64);

/// One part of the load.
struct Loaded {
    /// None: the weight of the part.
    newtons: Option<f64>,
    way: [f64; 3],
    /// The faces it acts on, and their area [m^2].
    on: Option<(Plane, f64)>,
}

struct Loads {
    /// With the force of each [N].
    parts: Vec<(f64, Loaded)>,
    bends: Bends,
    yields: Option<Yields>,
}

/// The lowest yield strength that a card states, or without one the lowest tensile strength.
struct Yields {
    /// Not a yield strength: the material may break without yielding first.
    tensile: bool,
    pascal: f64,
    property: String,
    card: String,
}

/// What the part does when it is held, or hangs free.
struct Held {
    planes: Vec<Plane>,
    /// Of its surface [m^2].
    area: f64,
    elastic: Elastic,
    modes: Vec<Mode>,
    loads: Option<Loads>,
    /// The nodes of the coarser and the finer mesh, and the distances between their points [m].
    nodes: [usize; 2],
    apart: [f64; 2],
    /// The two meshes hardly differ and say nothing about the error.
    alike: bool,
    /// The number of facets laid for this alone, and how far they are from the faces at most [m].
    coarse: Option<(usize, f64)>,
}

struct Answer {
    unit: Unit,
    /// How the facets stand for the faces of a STEP file.
    laid: Option<Laid>,
    part: Part,
    density: Option<Density>,
    /// The smallest wall asked for, in the unit of the file.
    limit: Option<f64>,
    held: Option<Held>,
}

fn parse(args: &[OsString]) -> Result<Request<'_>, String> {
    let (mut file, mut unit, mut material, mut density, mut wall) = (None, None, None, None, None);
    let (mut only, mut hold, mut frequencies, mut load) = (None, None, None, None);
    let (mut young, mut poisson) = (None, None);
    let mut rest = args.iter();
    while let Some(word) = rest.next() {
        let end = match word.to_str() {
            Some("--unit") => &mut unit,
            Some("--material") => &mut material,
            Some("--density") => &mut density,
            Some("--wall") => &mut wall,
            Some("--only") => &mut only,
            Some("--hold") => &mut hold,
            Some("--frequencies") => &mut frequencies,
            Some("--load") => &mut load,
            Some("--young") => &mut young,
            Some("--poisson") => &mut poisson,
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
    if young.is_some() && poisson.is_none() {
        return Err("`--young` needs `--poisson` beside it".into());
    }
    let young = young
        .map(|text| match find::si(text, Stress::DIMS) {
            Ok(value) if value > 0.0 && value.is_finite() => Ok(value),
            Ok(_) => Err(format!("`{text}` is no stiffness; write it as `70 GPa`")),
            Err(why) => Err(why),
        })
        .transpose()?;
    let poisson = poisson
        .map(|text| {
            let ratio = text.parse::<f64>().ok();
            let ratio = ratio.filter(|ratio| (0.0..0.5).contains(ratio));
            ratio.ok_or_else(|| {
                format!("`{text}` is no Poisson ratio of a solid; most lie between 0.2 and 0.45")
            })
        })
        .transpose()?;
    let frequencies = frequencies
        .map(|text| {
            let wanted = text.parse::<usize>().ok();
            let wanted = wanted.filter(|wanted| (1..=MOST_FREQUENCIES).contains(wanted));
            wanted.ok_or_else(|| {
                format!("`--frequencies` takes a number from 1 to {MOST_FREQUENCIES}")
            })
        })
        .transpose()?;
    let asks = frequencies.is_some() || load.is_some();
    match hold.map(str::trim) {
        None if asks => {
            return Err(
                "the answer depends on where the part is held: add `--hold z=min` for the face it stands on, or, for \
                 frequencies, `--hold nothing`"
                    .into(),
            );
        }
        Some(_) if !asks => {
            return Err(
                "`--hold` needs a question: `--frequencies 5`, or `--load \"200 N along -z on x=max\"`"
                    .into(),
            );
        }
        Some("nothing") if load.is_some() => {
            return Err(
                "a part that nothing holds flies away under a load: name the faces that hold it, such as `--hold z=min`"
                    .into(),
            );
        }
        _ => {}
    }
    if poisson.is_some() && !asks {
        return Err("`--young` and `--poisson` are for `--frequencies` and `--load`".into());
    }
    if asks && material.is_none() && (density.is_none() || young.is_none()) {
        return Err(
            "the answer depends on the material: add `--material <card>`, or `--density`, `--young` and `--poisson`"
                .into(),
        );
    }
    Ok(Request {
        file: file.ok_or("it needs a STEP or an STL file")?,
        only,
        unit,
        material,
        density,
        wall,
        hold,
        frequencies,
        load,
        young,
        poisson,
    })
}

/// The facets, and how they were laid if the file is a STEP file.
fn read(file: &Path, only: Option<&str>) -> Result<(Soup, Option<Laid>), Refused> {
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
        let fix = "name one part of an assembly with `--only`, or export the part from the CAD program as STL, and name its unit \
                   with `--unit`";
        let (soup, laid) =
            step_part::read(&bytes, WANTED, only).map_err(|why| refused(why, fix))?;
        return Ok((soup, Some(laid)));
    }
    if only.is_some() {
        let why = "an STL file does not name its parts, so there is no `--only` in it";
        return Err(refused(why.to_owned(), "export the assembly as STEP"));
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

/// Twice the area vector of a facet.
fn across([a, b, c]: [Point3; 3]) -> Vec3 {
    let (u, v) = (b.delta_from(a), c.delta_from(a));
    Vec3::new(
        u.y * v.z - u.z * v.y,
        u.z * v.x - u.x * v.z,
        u.x * v.y - u.y * v.x,
    )
}

/// From the middle of every facet straight through the body to the next face: how far, the middle of that way, the area
/// of the facet, and the cosine of the angle between the two faces, 1 if they are parallel.
fn ways_through(
    body: &Soup,
    size: [f64; 3],
    grain: f64,
) -> impl Iterator<Item = (f64, [f64; 3], f64, f64)> + '_ {
    let tree = Bvh::build(body);
    let far = 2.0 * size.iter().sum::<f64>();
    (0..body.triangles.len()).filter_map(move |facet| {
        let corners = body.tri(facet);
        let area = across(corners);
        let twice = area.norm();
        if !(twice > 0.0 && twice.is_finite()) {
            return None;
        }
        let inward = area.scale(-1.0 / twice);
        let [a, b, c] = corners;
        let middle = Point3::new(
            (a.x + b.x + c.x) / 3.0,
            (a.y + b.y + c.y) / 3.0,
            (a.z + b.z + c.z) / 3.0,
        );
        // The ray leaves the part through a facet that faces its way. The facet it starts on lies within `grain`.
        let hit = tree
            .raycast_exact_classified(body, middle, inward, grain, far)
            .filter(|hit| hit.orientation_sign > 0)?;
        let half_way = array(middle.offset(inward.scale(hit.t / 2.0)));
        let behind = across(body.tri(hit.tri_index as usize));
        let facing = behind.dot(inward) / behind.norm();
        Some((hit.t, half_way, twice / 2.0, facing))
    })
}

/// The wall behind the middle of every facet, straight through the body it belongs to, and the shortest way to a face that
/// stands at an angle.
fn wall(
    body: &Soup,
    size: [f64; 3],
    grain: f64,
    limit: Option<f64>,
) -> (Option<Wall>, Option<Slanted>) {
    let mut thinnest: Option<(f64, [f64; 3])> = None;
    let mut slanted: Option<Slanted> = None;
    let (mut seen, mut thinner, mut thinner_area) = (0, 0, 0.0);
    for (through, half_way, area, facing) in ways_through(body, size, grain) {
        if facing < FACING {
            if slanted.as_ref().is_none_or(|least| through < least.through) {
                slanted = Some(Slanted {
                    through,
                    at: half_way,
                    degrees: fs_math::det::acos(facing.clamp(-1.0, 1.0)).to_degrees(),
                });
            }
            continue;
        }
        seen += 1;
        if limit.is_some_and(|limit| through < limit - grain) {
            thinner += 1;
            thinner_area += area;
        }
        if thinnest.is_none_or(|(least, _)| through < least) {
            thinnest = Some((through, half_way));
        }
    }
    let wall = thinnest.map(|(thinnest, at)| Wall {
        thinnest,
        at,
        seen,
        thinner: limit.map(|_| (thinner, thinner_area)),
    });
    (wall, slanted)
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
    let (walls, slanted): (Vec<_>, Vec<_>) = bodies
        .iter()
        .map(|(_, facets)| wall(&alone(&soup, facets), size, GRAIN * largest, limit))
        .unzip();
    let wall = walls.into_iter().flatten().reduce(both);
    let least = wall.as_ref().map_or(f64::INFINITY, |wall| wall.thinnest);
    let slanted = slanted
        .into_iter()
        .flatten()
        .filter(|way| way.through < least)
        .min_by(|a, b| a.through.total_cmp(&b.through));
    Ok(Part {
        size,
        facets: soup.triangles.len(),
        bodies: counted.0,
        cavities: counted.1,
        flat,
        turned,
        moments,
        wall,
        slanted,
        soup,
    })
}

fn material_refused(what: String, fix: String) -> Refused {
    Refused::new(exit::INPUT, "cli-part-material", what, fix)
}

/// The cards a name means. `own` says how to do without one.
fn cards_of(name: &str, file: &Path, own: &str) -> Result<Vec<(String, CatalogPack)>, Refused> {
    let unread = |(_, _, why): (u8, &str, String)| material_refused(why, own.to_owned());
    let path = Path::new(name);
    if path.is_file() {
        let stem = path.file_stem().unwrap_or_default().to_string_lossy();
        let pack = discover::read_pack(path).map_err(unread)?;
        return Ok(vec![(stem.into_owned(), pack)]);
    }
    let called = crate::short_form::cards_called(name, file)
        .map_err(|(what, fix)| material_refused(what, format!("{fix}. Or {own}")))?;
    let mut cards = Vec::with_capacity(called.len());
    for (card, bytes) in called {
        let pack = discover::decode_pack(Path::new(&card), &bytes).map_err(unread)?;
        cards.push((card.trim_end_matches(".fsmcdpk").to_owned(), pack));
    }
    Ok(cards)
}

/// Adds a value unless one that prints alike is there: a card may give a number and again a curve through it. Of two such
/// the one with an uncertainty stays. `of` tells the value, and whether it has an uncertainty.
fn keep<T>(kept: &mut Vec<T>, new: T, of: impl Fn(&T) -> (f64, bool)) {
    let alike = |known: &&mut T| figure(of(known).0) == figure(of(&new).0);
    match kept.iter_mut().find(alike) {
        Some(known) if !of(known).1 => *known = new,
        Some(_) => {}
        None => kept.push(new),
    }
}

/// How stiff a card says its material is at room temperature. Cards that disagree leave the choice to the reader. A Poisson
/// ratio on the command line stands for that of the card, which may have none.
fn elastic_of(name: &str, file: &Path, ratio: Option<f64>) -> Result<Elastic, Refused> {
    let own = "give the stiffness itself, such as `--young \"70 GPa\" --poisson 0.33`";
    let (mut found, mut lacks) = (Vec::<Elastic>::new(), Vec::new());
    let mut ratio_alone = false;
    for (card, pack) in cards_of(name, file, own)? {
        let Some(claims) = pack.claims_pack() else {
            continue;
        };
        let given = |name, dims| -> Vec<PropertySample> {
            let mut kept = Vec::new();
            for (sample, _) in find::in_a_room(claims.claims(), name, dims) {
                keep(&mut kept, sample, |sample| {
                    (sample.value, find::stated_range(sample).is_some())
                });
            }
            kept
        };
        let young = given("young-modulus", Stress::DIMS);
        let poisson = match ratio {
            Some(ratio) => vec![ratio],
            None => given("poisson-ratio", Dimensionless::DIMS)
                .iter()
                .map(|sample| sample.value)
                .collect(),
        };
        let (young, poisson) = match (young.as_slice(), poisson.as_slice()) {
            ([young], &[poisson]) => (young, poisson),
            (young, poisson) => {
                let (n, of) = if young.len() == 1 {
                    ratio_alone = true;
                    (poisson.len(), "Poisson ratio")
                } else {
                    (young.len(), "Young's modulus for every direction")
                };
                let n = if n == 0 { "no" } else { "more than one" };
                lacks.push(format!("`{card}` states {n} {of} at room temperature"));
                continue;
            }
        };
        let same = |known: &Elastic| {
            known.modulus.to_bits() == young.value.to_bits()
                && known.poisson.to_bits() == poisson.to_bits()
        };
        if !found.iter().any(same) {
            found.push(Elastic {
                modulus: young.value,
                range: find::stated_range(young),
                poisson,
                card: Some(card),
                own_ratio: ratio.is_some(),
            });
        }
    }
    match found.len() {
        1 => Ok(found.remove(0)),
        0 => {
            let fix = if ratio_alone {
                format!("give the ratio, such as `--poisson 0.35`, or {}", &own[5..])
            } else {
                own.to_owned()
            };
            Err(material_refused(lacks.join("; "), fix))
        }
        _ => {
            let words = found.iter().map(|one| {
                let card = one.card.as_deref().unwrap_or_default();
                format!("{} GPa ({card})", figure(1e-9 * one.modulus))
            });
            Err(material_refused(
                format!(
                    "`{name}` has more than one stiffness: {}",
                    words.collect::<Vec<_>>().join(", ")
                ),
                format!("write the whole name of one card, or {own}"),
            ))
        }
    }
}

/// The lowest yield strength that the cards of a material state at room temperature. That of a rivet hole or of shear is
/// another matter. If they state none, their lowest tensile strength.
fn yields_of(name: &str, file: &Path) -> Result<Option<Yields>, Refused> {
    let mut lowest: Option<Yields> = None;
    for (card, pack) in cards_of(name, file, "leave out `--load`")? {
        let Some(claims) = pack.claims_pack() else {
            continue;
        };
        let claims = claims.claims();
        let mut names = BTreeSet::new();
        for (_, claim) in claims.claims_ordered() {
            let published = claim.key.name().replace('_', "-");
            let has = |word: &str| published.split('-').any(|known| known == word);
            if has("shear") || has("bearing") {
                continue;
            }
            if has("yield") {
                names.insert((false, published));
            } else if has("tensile") && (has("strength") || has("ultimate")) {
                names.insert((true, published));
            }
        }
        for (tensile, property) in names {
            for (sample, _) in find::in_a_room(claims, &property, Stress::DIMS) {
                let pascal = sample.value;
                let lower = |known: &Yields| (tensile, pascal) < (known.tensile, known.pascal);
                if pascal > 0.0 && lowest.as_ref().is_none_or(lower) {
                    lowest = Some(Yields {
                        tensile,
                        pascal,
                        property: property.clone(),
                        card: card.clone(),
                    });
                }
            }
        }
    }
    Ok(lowest)
}

fn axis_of(name: &str) -> Option<usize> {
    ["x", "y", "z"].iter().position(|axis| *axis == name.trim())
}

/// `z=min`, `x=max` or `x=12`.
fn plane(text: &str, unit: Unit, soup: &Soup) -> Option<Plane> {
    let (axis, at) = text.split_once('=')?;
    let axis = axis_of(axis)?;
    let (low, size) = low_and_size(soup);
    let at = match at.trim() {
        "min" => low[axis],
        "max" => low[axis] + size[axis],
        at => match at.strip_prefix('-') {
            Some(below) => -length(below, Some(unit))? / unit.1,
            None => length(at, Some(unit))? / unit.1,
        },
    };
    Some((axis, at))
}

/// The planes that `--hold` names. None for `nothing`.
fn planes_in(text: &str, unit: Unit, soup: &Soup) -> Result<Vec<Plane>, String> {
    if text.trim() == "nothing" {
        return Ok(Vec::new());
    }
    let least = 1e-6 * low_and_size(soup).1.iter().sum::<f64>();
    let mut planes: Vec<Plane> = Vec::new();
    for one in text.split(',') {
        let (axis, at) = plane(one, unit, soup).ok_or_else(|| {
            format!(
                "`{}` names no place to hold it; write `z=min` or `z=max` for the lowest or the highest face, `x=12` for the \
                 faces in that plane, several with commas, or `nothing`",
                one.trim()
            )
        })?;
        if !planes
            .iter()
            .any(|known| same_plane(*known, (axis, at), least))
        {
            planes.push((axis, at));
        }
    }
    Ok(planes)
}

fn same_plane(one: Plane, two: Plane, least: f64) -> bool {
    one.0 == two.0 && (one.1 - two.1).abs() <= least
}

/// What `--load` names. The areas are not known yet.
fn loads_in(text: &str, unit: Unit, soup: &Soup) -> Result<Vec<Loaded>, String> {
    let load = |one: &str| {
        let one = one.trim();
        let wrong = || {
            format!(
                "`{one}` names no load; write `200 N along -z on x=max`, or `weight along -z` for the weight of the part itself, \
                 several with `;` between them"
            )
        };
        let (force, rest) = one.split_once(" along ").ok_or_else(wrong)?;
        let (way, on) = match rest.split_once(" on ") {
            Some((way, on)) => (way.trim(), Some(on)),
            None => (rest.trim(), None),
        };
        let (sign, axis) = match way.strip_prefix('-') {
            Some(axis) => (-1.0, axis),
            None => (1.0, way.strip_prefix('+').unwrap_or(way)),
        };
        let mut way = [0.0; 3];
        way[axis_of(axis).ok_or_else(wrong)?] = sign;
        let force = force.trim();
        if force == "weight" {
            return match on {
                Some(_) => {
                    Err("the weight acts on the whole part: write `weight along -z`".to_owned())
                }
                None => Ok(Loaded {
                    newtons: None,
                    way,
                    on: None,
                }),
            };
        }
        let newtons = find::si(force, Force::DIMS)
            .map_err(|why| format!("{why}; a mass of 1 kg presses with 9.81 N"))?;
        if !(newtons > 0.0 && newtons.is_finite()) {
            return Err(format!(
                "`{force}` is no force; write it as `200 N`, and its way as `along -z`"
            ));
        }
        let on = on.ok_or_else(|| {
            format!("`{one}` does not say where the force acts; add the face, such as `on x=max`")
        })?;
        let on = plane(on, unit, soup).ok_or_else(wrong)?;
        Ok(Loaded {
            newtons: Some(newtons),
            way,
            on: Some((on, 0.0)),
        })
    };
    text.split(';').map(load).collect()
}

/// A STEP part in about `most` facets at most, to be held. None where the coarser facets cannot be laid.
fn coarser(file: &Path, only: Option<&str>, unit: &str, most: usize) -> Option<(Part, Laid)> {
    let bytes = std::fs::read(file).ok()?;
    let (soup, laid) = step_part::read_coarse(&bytes, most, only).ok()?;
    Some((look(soup, unit, None).ok()?, laid))
}

/// The largest flat faces across an axis, by their coordinate.
fn faces_across(soup: &Soup, axis: usize) -> Vec<f64> {
    let (low, size) = low_and_size(soup);
    let step = 1e-5 * size.iter().sum::<f64>();
    let mut faces: BTreeMap<i64, (f64, f64)> = BTreeMap::new();
    for facet in 0..soup.triangles.len() {
        let corners = soup.tri(facet);
        let across = across(corners);
        let twice = across.norm();
        if twice > 0.0
            && array(Point3::new(across.x, across.y, across.z))[axis].abs() > 0.999_999 * twice
        {
            let at = array(corners[0])[axis];
            let face = faces.entry(((at - low[axis]) / step).round() as i64);
            face.or_insert((0.0, at)).0 += twice / 2.0;
        }
    }
    let mut faces: Vec<(f64, f64)> = faces.into_values().collect();
    faces.sort_by(|a, b| b.0.total_cmp(&a.0));
    faces.truncate(4);
    let mut at: Vec<f64> = faces.into_iter().map(|(_, at)| at).collect();
    at.sort_by(f64::total_cmp);
    at
}

/// The one solid body of the file, in metres, for a mesh.
fn body(part: &Part, unit: Unit) -> Result<Body, Refused> {
    let refused =
        |what: String, fix: &str| Refused::new(exit::REFUSED, "cli-part-solid", what, fix);
    if part.bodies != 1 || part.flat > 0 {
        return Err(refused(
            if part.flat > 0 {
                "the file holds flat pieces of surface beside the solid, which have no stiffness"
                    .to_owned()
            } else {
                format!(
                    "the file holds {} bodies, and nothing says how they are joined",
                    part.bodies
                )
            },
            "unite the bodies in the CAD program, or save one of them by itself",
        ));
    }
    let soup = &part.soup;
    let (low, size) = low_and_size(soup);
    let far = (0..3).fold(0.0, |far: f64, axis| {
        far.max(low[axis].abs()).max((low[axis] + size[axis]).abs())
    });
    // Half way along the longest straight way through: far from every face.
    let inside = |solid: &Soup| {
        let ways = ways_through(solid, size, GRAIN * far);
        let deepest = ways.max_by(|a, b| a.0.total_cmp(&b.0));
        deepest
            .map(|(_, at, ..)| at.map(|x| x * unit.1))
            .ok_or_else(|| {
                refused(
                    "no point inside it was found".to_owned(),
                    "export the part as a solid body, not as a surface",
                )
            })
    };
    let at: Vec<[f64; 3]> = soup.positions.iter().map(|p| array(*p)).collect();
    let (mut outer, mut cavities) = (Vec::new(), Vec::new());
    for facets in pieces(soup) {
        let corners: Vec<_> = facets
            .iter()
            .map(|&facet| soup.tri(facet).map(array))
            .collect();
        let volume =
            MeshMoments::signed_volume_and_area(&corners).map_or(0.0, |(volume, _)| volume);
        let mut own: Vec<[u32; 3]> = facets.iter().map(|&facet| soup.triangles[facet]).collect();
        solid::with_area(&mut own, &at);
        if volume > 0.0 {
            outer = own;
        } else {
            // What the hollow encloses, seen from inside it.
            let facets: Vec<[u32; 3]> = own.into_iter().map(|[a, b, c]| [a, c, b]).collect();
            let hollow = Soup {
                positions: soup.positions.clone(),
                triangles: facets.clone(),
            };
            cavities.push(Shell {
                inside: inside(&hollow)?,
                facets,
            });
        }
    }
    Ok(Body {
        corners: soup
            .positions
            .iter()
            .map(|p| array(*p).map(|x| x * unit.1))
            .collect(),
        outer: Shell {
            facets: outer,
            inside: inside(soup)?,
        },
        cavities,
        volume: part.moments.volume * unit.1.powi(3),
        area: part.moments.surface_area * unit.1.powi(2),
    })
}

/// The flat faces of the part in a plane, and their area [m^2]. `code`: what is refused when there are none.
fn face(
    part: &Part,
    body: &Body,
    unit: Unit,
    (axis, at): Plane,
    code: &'static str,
) -> Result<(Side, f64), Refused> {
    let side = Side {
        axis,
        at: at * unit.1,
    };
    let area = body.on(side);
    if area > 0.0 {
        return Ok((side, area));
    }
    let (name, faces) = (["x", "y", "z"][axis], faces_across(&part.soup, axis));
    let faces: Vec<String> = faces.into_iter().map(figure).collect();
    let what = format!(
        "no flat face of the part lies in the plane {name} = {} {}",
        figure(at),
        unit.0
    );
    let fix = match faces.as_slice() {
        [] => format!("the part has no flat face across {name}; name one across another axis"),
        faces => format!(
            "its largest flat faces across {name} lie at {} {}",
            faces.join(", "),
            unit.0
        ),
    };
    Err(Refused::new(exit::REFUSED, code, what, fix))
}

/// What a reader asks about the part when it is held.
struct Asks {
    planes: Vec<Plane>,
    frequencies: Option<usize>,
    loads: Vec<Loaded>,
    yields: Option<Yields>,
}

/// `weighs` is the volume of the part as its own facets have it [m^3].
fn held(
    part: &Part,
    weighs: f64,
    unit: Unit,
    asks: Asks,
    density: &Density,
    elastic: Elastic,
    points: f64,
) -> Result<Held, Refused> {
    let body = body(part, unit)?;
    let (mut sides, mut area) = (Vec::new(), 0.0);
    for plane in &asks.planes {
        let (side, on) = face(part, &body, unit, *plane, "cli-part-hold")?;
        sides.push(side);
        area += on;
    }
    let least = 1e-6 * part.size.iter().sum::<f64>();
    let (mut parts, mut pushes) = (Vec::new(), Vec::new());
    for mut load in asks.loads {
        let weight = load::GRAVITY * density.si * weighs;
        let newtons = load.newtons.unwrap_or(weight);
        let mut force = None;
        if let Some((plane, area)) = &mut load.on {
            if asks
                .planes
                .iter()
                .any(|held| same_plane(*held, *plane, least))
            {
                return Err(Refused::new(
                    exit::REFUSED,
                    "cli-part-load",
                    "the load acts on a face that is held, so it moves nothing",
                    "put the load on another face than those of `--hold`",
                ));
            }
            let (side, on) = face(part, &body, unit, *plane, "cli-part-load")?;
            *area = on;
            force = Some((newtons, side));
        }
        pushes.push(Push {
            force,
            way: load.way,
        });
        parts.push((newtons, load));
    }
    let material = Material {
        density: density.si,
        modulus: elastic.modulus,
        poisson: elastic.poisson,
    };
    let refused = |code| move |why: Why| Refused::new(exit::REFUSED, code, why.what, why.fix);
    let meshes = with_cx(2_810, |cx| {
        Meshes::new(&body, &material, &sides, points, cx)
    });
    let meshes = meshes.map_err(refused("cli-part-solid"))?;
    let modes = match asks.frequencies {
        Some(wanted) => vibration::rings(&body, &material, sides.is_empty(), &meshes, wanted)
            .map_err(refused("cli-part-rings"))?,
        None => Vec::new(),
    };
    let loads = if pushes.is_empty() {
        None
    } else {
        let bends = load::bends(&meshes, &material, &pushes);
        Some(Loads {
            parts,
            bends: bends.map_err(refused("cli-part-load"))?,
            yields: asks.yields,
        })
    };
    Ok(Held {
        planes: asks.planes,
        area,
        elastic,
        modes,
        loads,
        nodes: [meshes.coarse.nodes.len(), meshes.fine.nodes.len()],
        apart: meshes.apart,
        alike: meshes.alike(),
        coarse: None,
    })
}

/// The density a card gives at room temperature. Two cards or two conditions that disagree leave the choice to the reader.
fn density_of(name: &str, file: &Path) -> Result<Density, Refused> {
    let refused = material_refused;
    let own = "give the density itself, such as `--density \"2700 kg/m^3\"`";
    let cards = cards_of(name, file, own)?;
    let mut found: Vec<(Density, String)> = Vec::new();
    for (card, pack) in &cards {
        let Some(claims) = pack.claims_pack() else {
            continue;
        };
        for (sample, conditions) in
            find::in_a_room(claims.claims(), "density", fs_qty::Density::DIMS)
        {
            if sample.value <= 0.0 {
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
            keep(&mut found, (density, words), |(density, _)| {
                (density.si, density.range.is_some())
            });
        }
    }
    match found.len() {
        1 => Ok(found.remove(0).0),
        0 => {
            let names: Vec<&str> = cards.iter().map(|(card, _)| card.as_str()).collect();
            let whole = match crate::short_form::weighed_in_catalog(name, file) {
                known if known.is_empty() => known,
                known => format!(
                    "the catalog has {known}: write the whole name of the one you mean; or "
                ),
            };
            Err(refused(
                format!(
                    "`{}` states no density at room temperature",
                    names.join("`, `")
                ),
                format!(
                    "{whole}{own}, or take a built-in material that has one: {}. `frankensim material find density` lists the cards that have one",
                    crate::short_form::weighed().join(", ")
                ),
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

/// `points` is about the number of corners of the coarser of the two meshes of a held part.
fn answer(args: &[OsString], points: f64) -> Result<Answer, Refused> {
    let usage = |what: String| Refused::new(exit::USAGE, "cli-part-usage", what, USAGE);
    let request = parse(args).map_err(usage)?;
    let (soup, laid) = read(request.file, request.only)?;
    let of_unit = |what, fix| Refused::new(exit::USAGE, "cli-part-unit", what, fix);
    let shown = request.file.display();
    let unit = match (laid.as_ref().map(|laid| laid.unit), request.unit) {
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
    let part = look(soup, unit.0, limit)?;
    let held = match (request.hold, &density) {
        (Some(hold), Some(density)) => {
            let coarser = |most| {
                laid.as_ref()?;
                coarser(request.file, request.only, unit.0, most)
            };
            let mut coarse = if part.soup.triangles.len() > HELD_FACETS {
                coarser(HELD_FACETS)
            } else {
                None
            };
            loop {
                let body = coarse.as_ref().map_or(&part, |(part, _)| part);
                let loads = request.load.map(|text| loads_in(text, unit, &body.soup));
                let elastic = match (request.young, request.poisson, request.material) {
                    (Some(modulus), Some(poisson), _) => Elastic {
                        modulus,
                        range: None,
                        poisson,
                        card: None,
                        own_ratio: false,
                    },
                    (_, ratio, Some(name)) => elastic_of(name, request.file, ratio)?,
                    _ => return Err(usage("it needs a stiffness".to_owned())),
                };
                let asks = Asks {
                    planes: planes_in(hold, unit, &body.soup).map_err(usage)?,
                    frequencies: request.frequencies,
                    loads: loads.transpose().map_err(usage)?.unwrap_or_default(),
                    yields: match (request.load, request.material) {
                        (Some(_), Some(name)) => yields_of(name, request.file)?,
                        _ => None,
                    },
                };
                let weighs = part.moments.volume * unit.1.powi(3);
                match held(body, weighs, unit, asks, density, elastic, points) {
                    Ok(mut held) => {
                        held.coarse = coarse
                            .as_ref()
                            .map(|(part, laid)| (part.soup.triangles.len(), laid.off * unit.1));
                        break Some(held);
                    }
                    // Facets too narrow or too many for the mesher may be gone in the next coarser layout.
                    Err(why) if why.code == "cli-part-solid" => {
                        let facets = body.soup.triangles.len();
                        let fewer = coarser(facets - 1);
                        let fewer = fewer.filter(|(part, _)| part.soup.triangles.len() < facets);
                        coarse = Some(fewer.ok_or(why)?);
                    }
                    Err(why) => return Err(why),
                }
            }
        }
        _ => None,
    };
    Ok(Answer {
        unit,
        laid,
        part,
        density,
        limit,
        held,
    })
}

/// The axes along which most of a motion goes.
fn along(way: [f64; 3]) -> String {
    let main = ["x", "y", "z"].iter().zip(way);
    let main: Vec<&str> = main
        .filter(|(_, x)| x.abs() > 0.35)
        .map(|(name, _)| *name)
        .collect();
    main.join(" and ")
}

/// `z = 12`, for a reader.
fn plane_text((axis, at): Plane, size: [f64; 3]) -> String {
    let mut whole = [0.0; 3];
    whole[axis] = at;
    let whole = place(whole, size);
    let at = whole.split(", ").nth(axis).unwrap_or_default();
    format!("{} = {at}", ["x", "y", "z"][axis])
}

/// `-z`, for a load along an axis.
fn way_text(way: [f64; 3]) -> String {
    let axis = way.iter().position(|x| *x != 0.0).unwrap_or(0);
    let sign = if way[axis] < 0.0 { "-" } else { "" };
    format!("{sign}{}", ["x", "y", "z"][axis])
}

fn megapascal(pascal: f64) -> String {
    format!("{} MPa", figure(1e-6 * pascal))
}

impl Loads {
    /// The largest stress found, near the held faces or not.
    fn largest(&self) -> Option<Peak> {
        let peaks = [self.bends.away, self.bends.near].into_iter().flatten();
        peaks.max_by(|a, b| a.pascal.total_cmp(&b.pascal))
    }

    /// By what share the finer mesh changed the farthest movement.
    fn change(&self) -> f64 {
        (self.bends.far / self.bends.coarser - 1.0).abs()
    }

    fn text(&self, out: &mut String, part: &Part, unit: Unit, elastic: &Elastic) {
        for (index, (newtons, load)) in self.parts.iter().enumerate() {
            let head = if index == 0 { "load" } else { "" };
            let _ = write!(
                out,
                "  {head:<14} {} N along {}",
                figure(*newtons),
                way_text(load.way)
            );
            let _ = match load.on {
                None => writeln!(out, ", the weight of the part"),
                Some((plane, area)) => writeln!(
                    out,
                    ", spread over {} at {} {}",
                    power(area, 2, unit),
                    plane_text(plane, part.size),
                    unit.0
                ),
            };
        }
        let bends = &self.bends;
        let far = bends.far / unit.1;
        let _ = writeln!(
            out,
            "  moves by up to {} {} at {} {} along {}",
            figure(far),
            unit.0,
            place(bends.at.map(|x| x / unit.1), part.size),
            unit.0,
            along(bends.moves.map(|x| x / bends.far.max(f64::MIN_POSITIVE)))
        );
        if let Some((soft, stiff)) = elastic.range {
            let of = |modulus: f64| figure(far * elastic.modulus / modulus);
            let _ = writeln!(
                out,
                "                 between {} and {} {} over the range of stiffness its source states",
                of(stiff),
                of(soft),
                unit.0
            );
        }
        let share = far / part.size.iter().copied().fold(0.0, f64::max);
        if share > LARGE {
            let _ = writeln!(
                out,
                "                 That is {} % of its size, too far for a calculation of small movements: take it as rough",
                figure(100.0 * share)
            );
        }
        let clear = figure(bends.clear / unit.1);
        let places = [
            (
                bends.away,
                format!(
                    "the largest farther than {clear} {} from the held faces",
                    unit.0
                ),
            ),
            (bends.near, "the largest nearer to them".to_owned()),
        ];
        let mut head = "stress";
        for (peak, where_to) in places {
            let Some(peak) = peak else {
                continue;
            };
            let _ = writeln!(
                out,
                "  {head:<14} {} at {} {}, {where_to}",
                megapascal(peak.pascal),
                place(peak.at.map(|x| x / unit.1), part.size),
                unit.0
            );
            head = "";
            if !peak.settled() {
                let change = 100.0 * peak.change();
                let _ = writeln!(
                    out,
                    "                 not settled: the finer mesh {} it by {} %. At a sharp inner edge or the rim of a clamp it grows \
                     without end",
                    if change > 0.0 { "raised" } else { "lowered" },
                    figure(change.abs())
                );
            }
        }
        out.push_str("  yields         ");
        let _ = match (&self.yields, self.largest()) {
            (Some(strength), Some(peak)) if strength.tensile => writeln!(
                out,
                "not told: no yield strength is known here. {} states {} as {}, {}{} times the largest stress. A brittle material \
                 pulled in several directions at once breaks earlier",
                strength.card,
                megapascal(strength.pascal),
                strength.property,
                if peak.settled() { "" } else { "at most " },
                figure(strength.pascal / peak.pascal)
            ),
            (Some(yields), Some(peak)) => {
                let times = yields.pascal / peak.pascal;
                let (about, or_less) = match (times < 1.0, peak.settled()) {
                    (true, _) => ("already at", ""),
                    (false, true) => ("at about", ""),
                    (false, false) => ("at", " or less"),
                };
                let _ = write!(
                    out,
                    "{about} {} times this load{or_less}, by the {} that {} states as {}",
                    figure(times),
                    megapascal(yields.pascal),
                    yields.card,
                    yields.property
                );
                if times < 1.0 {
                    out.push_str(". The part stays bent");
                }
                if peak.settled() {
                    writeln!(out)
                } else {
                    writeln!(
                        out,
                        ". The largest stress is not settled: give sharp inner edges the radius that they have in the real part"
                    )
                }
            }
            _ => writeln!(
                out,
                "not told: no yield strength is known here. Compare the stress with that of your material"
            ),
        };
    }

    fn json(&self, unit: Unit) -> String {
        let parts = self.parts.iter().map(|(newtons, load)| {
            let on = load.on.map_or("null".to_owned(), |((axis, at), area)| {
                let axis = ["x", "y", "z"][axis];
                format!("{{\"axis\":\"{axis}\",\"at\":{at:?},\"area_m2\":{area:?}}}")
            });
            format!(
                "{{\"newtons\":{newtons:?},\"along\":{:?},\"on\":{on}}}",
                load.way
            )
        });
        let peak = |peak: Option<Peak>| {
            peak.map_or("null".to_owned(), |peak| {
                format!(
                    "{{\"pascal\":{:?},\"pascal_on_the_coarser_mesh\":{:?},\"at\":{:?},\"settled\":{}}}",
                    peak.pascal,
                    peak.coarser,
                    peak.at.map(|x| x / unit.1),
                    peak.settled()
                )
            })
        };
        let bends = &self.bends;
        let mut out = format!(
            "{{\"parts\":[{}],\"moves_m\":{:?},\"moves_m_on_the_coarser_mesh\":{:?},\"moves_most_at\":{:?},\"movement_m\":{:?},\
             \"stress\":{},\"stress_near_the_held_faces\":{},\"near_m\":{:?},\"yield\":",
            parts.collect::<Vec<_>>().join(","),
            bends.far,
            bends.coarser,
            bends.at.map(|x| x / unit.1),
            bends.moves,
            peak(bends.away),
            peak(bends.near),
            bends.clear
        );
        let stated = self.yields.as_ref();
        if stated.is_some_and(|strength| strength.tensile) {
            out.push_str("null,\"tensile_strength\":");
        }
        match stated {
            None => out.push_str("null"),
            Some(yields) => {
                let _ = write!(out, "{{\"pascal\":{:?},\"property\":", yields.pascal);
                push_json_string(&mut out, &yields.property);
                out.push_str(",\"card\":");
                push_json_string(&mut out, &yields.card);
                let times = self.largest().map_or("null".to_owned(), |peak| {
                    format!("{:?}", yields.pascal / peak.pascal)
                });
                let at_most = self.largest().is_some_and(|peak| !peak.settled());
                let _ = write!(out, ",\"times_this_load\":{times},\"at_most\":{at_most}}}");
            }
        }
        out.push('}');
        out
    }
}

impl Held {
    /// The lowest and the highest share of the frequencies shown that the sources allow for, by the square root of
    /// stiffness over density.
    fn spread(&self, density: &Density) -> Option<(f64, f64)> {
        if self.modes.is_empty() || self.elastic.range.is_none() && density.range.is_none() {
            return None;
        }
        let ends = |range: Option<(f64, f64)>, value: f64| {
            range.map_or((1.0, 1.0), |(low, high)| (low / value, high / value))
        };
        let (soft, stiff) = ends(self.elastic.range, self.elastic.modulus);
        let (light, heavy) = ends(density.range, density.si);
        let spread = ((soft / heavy).sqrt(), (stiff / light).sqrt());
        (spread.0.is_finite() && spread.1.is_finite()).then_some(spread)
    }

    /// By what share the finer mesh lowered the frequencies, at most.
    fn fall(&self) -> f64 {
        let falls = self
            .modes
            .iter()
            .map(|mode| mode.coarser / mode.hertz - 1.0);
        falls.fold(0.0, f64::max)
    }

    fn text(&self, out: &mut String, part: &Part, unit: Unit, density: &Density) {
        let places: Vec<String> = self
            .planes
            .iter()
            .map(|plane| format!("{} {}", plane_text(*plane, part.size), unit.0))
            .collect();
        let _ = if places.is_empty() {
            writeln!(out, "\n  held           nowhere, it hangs free")
        } else {
            writeln!(
                out,
                "\n  held           at {}, on {} of its surface",
                places.join(" and "),
                power(self.area, 2, unit)
            )
        };
        if let Some(loads) = &self.loads {
            loads.text(out, part, unit, &self.elastic);
        }
        self.modes_text(out, part, unit);
        let elastic = &self.elastic;
        let (modulus, ratio) = (figure(1e-9 * elastic.modulus), figure(elastic.poisson));
        let _ = write!(out, "  stiffness      {modulus} GPa");
        let _ = match &elastic.card {
            Some(card) if elastic.own_ratio => {
                writeln!(
                    out,
                    " from {card}, with the Poisson ratio {ratio} given here"
                )
            }
            Some(card) => writeln!(out, ", Poisson ratio {ratio} from {card}"),
            None => writeln!(out, ", Poisson ratio {ratio}"),
        };
        if let Some((low, high)) = self.spread(density) {
            let _ = writeln!(
                out,
                "                 between {} and {} % of these frequencies over the ranges its source states",
                figure(100.0 * low),
                figure(100.0 * high)
            );
        }
        self.mesh_text(out, unit);
    }

    fn modes_text(&self, out: &mut String, part: &Part, unit: Unit) {
        for (index, mode) in self.modes.iter().enumerate() {
            let head = if index == 0 { "rings at" } else { "" };
            let _ = write!(
                out,
                "  {head:<14} {} Hz, moving most at {} {} along {}",
                figure(mode.hertz),
                place(mode.at.map(|x| x / unit.1), part.size),
                unit.0,
                along(mode.way)
            );
            let shares = ["x", "y", "z"].iter().zip(mode.shares);
            let shares: Vec<String> = shares
                .filter(|(_, share)| *share >= 0.01)
                .enumerate()
                .map(|(index, (name, share))| {
                    let of = if index == 0 { " of the mass" } else { "" };
                    format!("{} %{of} along {name}", (100.0 * share).round())
                })
                .collect();
            let _ = if shares.is_empty() || self.planes.is_empty() {
                writeln!(out)
            } else {
                writeln!(out, "; carries {}", shares.join(" and "))
            };
        }
        if !self.modes.is_empty() && !self.planes.is_empty() {
            out.push_str(
                "                 The more of the mass a frequency carries along an axis, the more shaking the held faces that \
                 way excites it.\n",
            );
        }
    }

    fn mesh_text(&self, out: &mut String, unit: Unit) {
        let _ = write!(out, "  mesh           {} nodes", self.nodes[1]);
        if let Some((facets, off)) = self.coarse {
            let _ = write!(
                out,
                " between {facets} facets laid for this, within {} {} of the faces",
                figure(off / unit.1),
                unit.0
            );
        }
        out.push_str(". ");
        if self.alike {
            out.push_str(
                "The facets are so small that a second mesh hardly differs, so the error of the mesh is not known\n",
            );
            return;
        }
        let [coarse, fine] = self.apart.map(|metres| figure(metres / unit.1));
        let (mut changed, mut most) = (Vec::new(), 0.0_f64);
        if let Some(loads) = &self.loads {
            let change = loads.change();
            most = most.max(change);
            changed.push(format!(
                "the farthest movement changed by {} %",
                figure(100.0 * change)
            ));
        }
        if !self.modes.is_empty() {
            let fall = self.fall();
            most = most.max(fall);
            changed.push(format!(
                "the frequencies fell by up to {} %",
                figure(100.0 * fall)
            ));
        }
        let _ = writeln!(
            out,
            "With points {fine} {} apart instead of {coarse} {}. About as much may still be missing{}",
            unit.0,
            changed.join(" and "),
            if most > ROUGH {
                ", so these numbers are rough"
            } else {
                ""
            }
        );
    }

    fn json(&self, out: &mut String, unit: Unit, density: &Density) {
        let planes: Vec<String> = self
            .planes
            .iter()
            .map(|(axis, at)| format!("{{\"axis\":\"{}\",\"at\":{at:?}}}", ["x", "y", "z"][*axis]))
            .collect();
        let modes: Vec<String> = self
            .modes
            .iter()
            .map(|mode| {
                format!(
                    "{{\"hz\":{:?},\"hz_on_the_coarser_mesh\":{:?},\"moves_most_at\":{:?},\"moves_along\":{:?},\
                     \"mass_share\":{:?}}}",
                    mode.hertz,
                    mode.coarser,
                    mode.at.map(|x| x / unit.1),
                    mode.way,
                    mode.shares
                )
            })
            .collect();
        let _ = write!(
            out,
            ",\"held\":{{\"planes\":[{}],\"area_m2\":{:?},\"young_modulus_pa\":{:?},\"poisson_ratio\":{:?},\"modes\":[{}],\
             \"frequency_range\":{},\"load\":{},\"mesh_nodes\":{:?},\"mesh_error_measured\":{},\
             \"mesh_facets\":{},\"mesh_facets_off_m\":{}}}",
            planes.join(","),
            self.area,
            self.elastic.modulus,
            self.elastic.poisson,
            modes.join(","),
            self.spread(density)
                .map_or("null".to_owned(), |(low, high)| {
                    format!("{:?}", [low, high])
                }),
            self.loads
                .as_ref()
                .map_or("null".to_owned(), |loads| loads.json(unit)),
            self.nodes,
            !self.alike,
            self.coarse
                .map_or("null".to_owned(), |(facets, _)| facets.to_string()),
            self.coarse
                .map_or("null".to_owned(), |(_, off)| format!("{off:?}")),
        );
    }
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

    fn no_claim(&self) -> String {
        let part = if self.laid.is_some() {
            NO_CLAIM_STEP
        } else {
            NO_CLAIM
        };
        let Some(held) = &self.held else {
            return part.to_owned();
        };
        let mut words = vec![part, NO_CLAIM_HELD];
        if !held.modes.is_empty() {
            words.push(NO_CLAIM_RINGS);
        }
        if held.loads.is_some() {
            words.push(NO_CLAIM_LOAD);
        }
        words.join(". ")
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
        if let Some(parts) = self.laid.as_ref().map(|laid| &laid.products)
            && (parts.len() > 1 || parts.iter().any(|(_, places)| *places > 1))
        {
            let _ = writeln!(
                out,
                "Its parts are {}. `--only \"{}\"` looks at one of them.",
                step_part::listed(parts, 12),
                parts[0].0
            );
        }
        if let Some(laid) = self.laid.as_ref().filter(|laid| laid.volume_off > 0.0) {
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
        if let Some(way) = &part.slanted {
            let unit = self.unit.0;
            let _ = writeln!(
                out,
                "                 {} {unit} at {} {unit} between two faces at {:.0} degrees to each other;\n\
                 \x20                beside an edge where they meet, finer facets make this less",
                figure(way.through),
                place(way.at, part.size),
                way.degrees
            );
        }
        if let (Some(held), Some(density)) = (&self.held, &self.density) {
            held.text(&mut out, part, self.unit, density);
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
                ",\"facets_within\":{:?},\"volume_within_m3\":{volume_off:?},\"parts\":[",
                laid.off
            );
            for (nth, (name, places)) in laid.products.iter().enumerate() {
                out.push_str(if nth == 0 {
                    "{\"name\":"
                } else {
                    ",{\"name\":"
                });
                push_json_string(&mut out, name);
                let _ = write!(out, ",\"places\":{places}}}");
            }
            out.push(']');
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
        if let Some(way) = &part.slanted {
            let _ = write!(
                out,
                ",\"shorter_between_slanted_faces\":{{\"distance\":{:?},\"at\":{:?},\"degrees\":{:?}}}",
                way.through, way.at, way.degrees
            );
        }
        if let (Some(held), Some(density)) = (&self.held, &self.density) {
            held.json(&mut out, self.unit, density);
        }
        out.push_str(",\"no_claim\":");
        push_json_string(&mut out, &self.no_claim());
        out.push_str("}\n");
        out
    }
}

pub(crate) fn run(args: &[OsString], mode: OutputMode) -> CommandOutput {
    match answer(args, solid::POINTS) {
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
        read(Path::new(&example(name)), None).unwrap().0
    }

    fn supplier(name: &str) -> String {
        example(&format!(
            "../data/cad-import-corpus/sources/adafruit-{name}"
        ))
    }

    fn asked(words: &[&str]) -> Result<Answer, Refused> {
        // A tenth of the points a reader's question gets.
        asked_on(50.0, words)
    }

    fn asked_on(points: f64, words: &[&str]) -> Result<Answer, Refused> {
        let words: Vec<OsString> = words.iter().map(OsString::from).collect();
        answer(&words, points)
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

    /// Every facet cut into four.
    fn finer(soup: &Soup) -> Soup {
        let mut positions = soup.positions.clone();
        let mut middles = BTreeMap::new();
        let mut middle = |a: u32, b: u32| {
            *middles.entry((a.min(b), a.max(b))).or_insert_with(|| {
                let (p, q) = (positions[a as usize], positions[b as usize]);
                positions.push(p.offset(q.delta_from(p).scale(0.5)));
                (positions.len() - 1) as u32
            })
        };
        let mut triangles = Vec::new();
        for &[a, b, c] in &soup.triangles {
            let (ab, bc, ca) = (middle(a, b), middle(b, c), middle(c, a));
            triangles.extend([[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]);
        }
        Soup {
            positions,
            triangles,
        }
    }

    /// The built-in mineral wool says how it conducts, not what it weighs. Of the catalog's cards only one that weighs is offered,
    /// and a property table without a material state weighs as well as a card.
    #[test]
    fn a_card_without_a_density_names_those_of_the_catalog_that_have_one() {
        let folder =
            std::env::temp_dir().join(format!("frankensim-part-catalog-{}", std::process::id()));
        std::fs::create_dir_all(folder.join("catalog")).unwrap();
        for (name, bytes) in [
            (
                "mineral-wool-heavy",
                &include_bytes!("../../../examples/packs/steel-1025-mil-hdbk-5j.fsmcdpk")[..],
            ),
            (
                "mineral-wool-light",
                &include_bytes!(
                    "../../../examples/packs/steel-mild-carbon-structural-a36-nist-ncstar-1-3.fsmcdpk"
                )[..],
            ),
        ] {
            std::fs::write(folder.join(format!("catalog/{name}.fsmcdpk")), bytes).unwrap();
        }
        let steel = include_bytes!("../../../examples/packs/steel-1025-mil-hdbk-5j.fsmcdpk");
        let CatalogPack::MaterialCard(steel) = discover::decode_pack(&folder, steel).unwrap()
        else {
            panic!("a material card");
        };
        let table = steel.claims_pack().to_bytes();
        std::fs::write(folder.join("catalog/ebony-table.fsmcdpk"), table).unwrap();
        let part = folder.join("part.stl");
        let why = density_of("mineral wool", &part).err().unwrap();
        let offer = "the catalog has `mineral-wool-heavy`: write the whole name of the one you mean; or give";
        assert!(why.fix.starts_with(offer), "{}", why.fix);
        close(density_of("mineral wool heavy", &part).unwrap().si, 7861.0);
        close(density_of("ebony table", &part).unwrap().si, 7861.0);
        let part_of_a_name = |name| density_of(name, &part).err().unwrap();
        let ebony = part_of_a_name("ebony");
        assert_eq!(ebony.what, "no card is called `ebony`");
        assert!(ebony.fix.contains("has `ebony-table`"), "{}", ebony.fix);
        let light = part_of_a_name("light");
        assert_eq!(light.what, "no card is called `light`");
        assert!(!light.fix.contains("mineral-wool-light"), "{}", light.fix);
        assert!(!light.fix.contains("corkboard"), "{}", light.fix);
        std::fs::remove_dir_all(&folder).unwrap();
        let alone = density_of("mineral wool", &part).err().unwrap();
        assert!(alone.fix.starts_with("give the density"), "{}", alone.fix);
    }

    /// A number at 20 C and a curve from there on are one density and one stiffness. A number that prints otherwise is a second.
    #[test]
    fn a_number_and_a_curve_through_it_are_one_value() {
        let folder =
            std::env::temp_dir().join(format!("frankensim-part-twice-{}", std::process::id()));
        for (name, at_20_c) in [("twice", "3.984"), ("two", "3.9")] {
            let source = folder.join(name);
            std::fs::create_dir_all(&source).unwrap();
            let manifest = format!(
                "frankensim.matdb-manifest.v1\npack_id\t{name}\nmaterial\t{name}\tsolid\tas supplied\n\
                 redistribution\tprivate\town use\ncitation\tinvented for this test\nlicense\tprivate\n\
                 source\tprimary\tproperties.tsv\tmaterial-tsv-v1\n"
            );
            let properties = format!(
                "frankensim.matdb-source.v1\nobservation\tseen\t{name}\tinvented\troom temperature\n\
                 scalar\tone\tseen\tdensity\t{at_20_c}\tg/cm3\tconstant\n\
                 uncertainty\tone\tabsolute\t0.002\tg/cm3\tnot-given\t-\n\
                 validity\tone\ttemperature\t290\t310\tK\n\
                 curve\tall\tseen\tdensity\ttemperature\tK\tg/cm3\t290:3.984,770:3.943\tlinear\n\
                 uncertainty\tall\tunstated\t-\t-\t-\t-\nvalidity\tall\ttemperature\t290\t770\tK\n\
                 curve\tstiff\tseen\tyoung_modulus\ttemperature\tK\tGPa\t293:416,770:390\tlinear\n\
                 uncertainty\tstiff\tunstated\t-\t-\t-\t-\nvalidity\tstiff\ttemperature\t293\t770\tK\n\
                 scalar\te\tseen\tyoung_modulus\t416\tGPa\tconstant\nuncertainty\te\tunstated\t-\t-\t-\t-\n\
                 validity\te\ttemperature\t290\t310\tK\n\
                 scalar\tnu\tseen\tpoisson_ratio\t0.231\t1\tconstant\nuncertainty\tnu\tunstated\t-\t-\t-\t-\n\
                 validity\tnu\ttemperature\t290\t310\tK\n"
            );
            std::fs::write(source.join("manifest.tsv"), manifest).unwrap();
            std::fs::write(source.join("properties.tsv"), properties).unwrap();
            let card = folder.join(format!("{name}.fsmcdpk"));
            if let Err(why) = fs_matdb::compiler::own::compile_folder(&source, Some(&card)) {
                panic!("{name}: {why}");
            }
        }
        let part = folder.join("part.stl");
        let once = density_of("twice", &part).unwrap_or_else(|why| panic!("{}", why.what));
        close(once.si, 3984.0);
        let (low, high) = once.range.unwrap();
        close(low, 3982.0);
        close(high, 3986.0);
        let stiff = elastic_of("twice", &part, None).unwrap_or_else(|why| panic!("{}", why.what));
        assert_eq!(figure(1e-9 * stiff.modulus), "416");
        close(stiff.poisson, 0.231);
        assert!(!stiff.own_ratio);
        let two = density_of("two", &part).err().unwrap();
        assert!(
            two.what.contains("more than one density: 3") && two.what.contains("3900 kg/m^3"),
            "{}",
            two.what
        );
        std::fs::remove_dir_all(&folder).unwrap();
    }

    /// Every name that `part` offers has one density. A word that two kinds share asks which one is meant.
    #[test]
    fn every_built_in_name_can_be_weighed() {
        let of = |name: &str| density_of(name, Path::new("part.stl"));
        let names = crate::short_form::weighed();
        for (i, name) in names.iter().enumerate() {
            let density = of(name).unwrap_or_else(|why| panic!("{name}: {}", why.what));
            assert!((90.0..20_000.0).contains(&density.si), "{name}");
            assert!(!names[..i].contains(name), "{name} is listed twice");
        }
        for (name, density) in [
            ("ABS", 1045.0),
            ("PLA", 1240.0),
            ("PMMA", 1190.0),
            ("Delrin", 1430.0),
            ("Teflon", 2170.0),
            ("mild steel", 7860.0),
            ("A36", 7860.0),
            ("AISI 4140", 7833.0),
            ("steel 1020", 7851.0),
            ("lead", 11_340.0),
            ("red oak", 705.6),
        ] {
            let found = of(name).unwrap_or_else(|why| panic!("{name}: {}", why.what));
            close(found.si, density);
        }
        let (low, high) = of("PTFE").unwrap().range.unwrap();
        close(low, 2170.0 * (1.0 - 0.0138));
        close(high, 2170.0 * (1.0 + 0.0138));
        let both = of("polyethylene").err().unwrap().what;
        assert!(both.contains("more than one density"), "{both}");
        for card in ["polyethylene-low-density", "polyethylene-hdpe"] {
            assert!(both.contains(card), "{both}");
        }
    }

    /// A triangular block with legs of 30 mm, 20 mm deep. Beside its two edges of 45 degrees every way through is short, the
    /// shorter the finer the facets, and none of them is a wall.
    #[test]
    fn a_sharp_edge_is_no_thin_wall() {
        let mut block = Soup {
            positions: [0.0, 20.0]
                .iter()
                .flat_map(|&z| [(0.0, 0.0), (30.0, 0.0), (0.0, 30.0)].map(|(x, y)| (x, y, z)))
                .map(|(x, y, z)| Point3::new(x, y, z))
                .collect(),
            triangles: vec![[0, 2, 1], [3, 4, 5]],
        };
        for (a, b) in [(0, 1), (1, 2), (2, 0)] {
            block
                .triangles
                .extend([[a, b, b + 3], [a, b + 3, a + 3_u32]]);
        }
        for halved in 0..5 {
            let part = look(block.clone(), "mm", Some(1.0)).unwrap();
            let wall = part.wall.as_ref().unwrap();
            close(wall.thinnest, 20.0);
            assert_eq!(wall.seen, 2 << (2 * halved));
            assert_eq!(wall.thinner, Some((0, 0.0)), "halved {halved} times");
            let beside = part.slanted.as_ref().unwrap();
            close(beside.through, 10.0 / f64::from(1 << halved));
            close(beside.degrees, 45.0);
            block = finer(&block);
        }
        let upright = look(soup("heatsink-fan/film/box.stl"), "mm", None).unwrap();
        assert!(upright.slanted.is_none(), "a box has no slanted face");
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

    /// G2: a circuit board of 18 solids, five of whose resistors are one product, against its maker's own mesh of the whole
    /// board. The numbers of that mesh are from `1782 MCP9808.stl` of the same folder: volume, balance point and box of all
    /// its facets, and the volume of the piece that is the chip.
    #[test]
    fn an_assembly_has_every_part_in_its_place() {
        let file = example("parts/adafruit-1782-mcp9808.step");
        let board = asked(&[&file, "--density", "1850 kg/m^3"]).unwrap();
        let bound = board.laid.as_ref().unwrap().volume_off;
        let volume = board.part.moments.volume;
        assert!(
            (volume - 393.9079).abs() <= bound + 1e-3 * 393.9079,
            "{volume}"
        );
        for (axis, (at, size)) in [(10.1467, 20.32), (6.2893, 12.7), (0.8726, 3.07)]
            .into_iter()
            .enumerate()
        {
            let found = (board.part.moments.com[axis], board.part.size[axis]);
            assert!((found.0 - at).abs() < 2e-3, "axis {axis}: {found:?}");
            assert!((found.1 - size).abs() < 1e-4, "axis {axis}: {found:?}");
        }
        let page = board.text();
        assert!(
            page.contains("Its parts are Board, _0805MP, MSOP8_0.65MM, 5 x 0805-NO."),
            "{page}"
        );
        let json = JsonValue::parse(&board.json()).unwrap();
        let parts = json.get("parts").unwrap().as_array().unwrap();
        assert_eq!(parts.len(), 4);
        assert_eq!(parts[3].f64_field("places"), Some(5.0));

        // One part of it, by its name in small letters.
        let chip = asked(&[&file, "--only", "msop8_0.65mm"]).unwrap();
        let volume = chip.part.moments.volume;
        assert!((volume - 11.8726).abs() < 1e-3 * 11.8726, "{volume}");
        assert!(!chip.text().contains("Its parts are"), "{}", chip.text());
        let why = asked(&[&file, "--only", "R7"]).err().unwrap();
        assert!(
            why.what.contains("its parts are Board, _0805MP"),
            "{}",
            why.what
        );
        let mesh = example("heatsink-fan/film/box.stl");
        let why = asked(&[&mesh, "--unit", "mm", "--only", "Board"]).err();
        assert!(why.unwrap().what.contains("does not name its parts"));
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
            let laid = step.laid.as_ref().unwrap();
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

        // One of its holes with a radius that is 1 mm too large.
        let name = format!("frankensim-beside-{}.step", std::process::id());
        let wrong = std::env::temp_dir().join(name);
        let text = std::fs::read_to_string(&plate).unwrap();
        std::fs::write(&wrong, text.replacen(",2.54);", ",3.54);", 1)).unwrap();
        let why = asked(&[wrong.to_str().unwrap()]).err().unwrap();
        assert_eq!(why.code, "cli-part-read");
        assert!(why.what.contains("face #"), "{}", why.what);
        assert!(why.fix.contains("STL"), "{}", why.fix);
    }

    /// 12 x 10 x 6 mm, held at one end of the 12 mm. Without sideways strain its lengthwise wave is exact: c / 4 L, moving
    /// 8 / pi^2 of the mass. By polynomials three modes lie below it, at 29,754, 42,077 and 63,308 Hz.
    #[test]
    fn a_held_box_rings_as_theory_says_and_says_where() {
        let file = example("heatsink-fan/film/box.stl");
        let own = [
            "--unit",
            "mm",
            "--density",
            "7800 kg/m^3",
            "--young",
            "200 GPa",
            "--poisson",
            "0",
        ];
        let ask = |more: &[&str]| asked(&[&[file.as_str()], &own[..], more].concat());
        // With 50 points the third mode, a twist, came out 1.30 % high.
        let held = ["--hold", "x=min", "--frequencies", "4"];
        let found = asked_on(150.0, &[&[file.as_str()], &own[..], &held].concat()).unwrap();
        let held = found.held.as_ref().unwrap();
        let exact = (200e9_f64 / 7800.0).sqrt() / (4.0 * 0.012);
        let lengthwise = &held.modes[3];
        let off = lengthwise.hertz / exact - 1.0;
        assert!((-1e-9..2e-3).contains(&off), "{off}");
        assert!(
            (lengthwise.shares[0] - 0.8106).abs() < 2e-3,
            "{lengthwise:?}"
        );
        for (mode, polynomials) in held.modes.iter().zip([29_754.3, 42_076.5, 63_308.3]) {
            let off = mode.hertz / polynomials - 1.0;
            assert!((-2e-3..1e-2).contains(&off), "{off}: {:?}", held.modes);
        }
        close(held.area, 60e-6);
        let page = found.text();
        for said in [
            "held           at x = 0 mm, on 0.6 cm^2 of its surface",
            "rings at",
            "along x; carries 81 % of the mass along x",
            "stiffness      200 GPa, Poisson ratio 0",
            "the frequencies fell by up to",
            "a real clamp gives a little",
        ] {
            assert!(page.contains(said), "{said}: {page}");
        }
        let json = JsonValue::parse(&found.json()).unwrap();
        let held = json.get("held").unwrap();
        close(held.f64_field("area_m2").unwrap(), 60e-6);

        let nowhere = ask(&["--hold", "z=3", "--frequencies", "1"]).err().unwrap();
        assert_eq!(nowhere.code, "cli-part-hold");
        assert!(
            nowhere.fix.contains("across z lie at 0, 6 mm"),
            "{}",
            nowhere.fix
        );
        for (more, said) in [
            (vec!["--hold", "z=min"], "needs a question"),
            (vec!["--frequencies", "3"], "where the part is held"),
            (
                vec!["--hold", "w=1", "--frequencies", "3"],
                "names no place",
            ),
            (
                vec!["--hold", "z=min", "--frequencies", "21"],
                "from 1 to 20",
            ),
            (vec![], "are for `--frequencies`"),
        ] {
            let why = ask(&more).err().unwrap();
            assert_eq!(why.code, "cli-part-usage", "{more:?}: {}", why.what);
            assert!(why.what.contains(said), "{more:?}: {}", why.what);
        }
    }

    /// The box is 12 x 10 x 6 mm. Pulled along x with 600 N over 60 mm^2 it carries 10 MPa everywhere and grows by
    /// 10 MPa x 12 mm / 200 GPa = 0.6 um, exactly, because the material does not get thinner.
    #[test]
    fn a_pulled_box_says_how_far_it_moves_and_when_it_yields() {
        let file = example("heatsink-fan/film/box.stl");
        let ask = |more: &[&str]| {
            asked(&[&[file.as_str(), "--unit", "mm", "--hold", "x=min"], more].concat())
        };
        let steel = [
            "--density",
            "7800 kg/m^3",
            "--young",
            "200 GPa",
            "--poisson",
            "0",
            "--load",
        ];
        let pulled = ask(&[
            &steel[..],
            &["400 N along x on x=max; 200 N along +x on x=12"],
        ]
        .concat());
        let pulled = pulled.unwrap();
        let loads = pulled.held.as_ref().unwrap().loads.as_ref().unwrap();
        assert!(
            (loads.bends.far / 0.6e-6 - 1.0).abs() < 1e-7,
            "{:?}",
            loads.bends
        );
        assert!((loads.largest().unwrap().pascal / 1e7 - 1.0).abs() < 1e-6);
        let page = pulled.text();
        for said in [
            "load           400 N along x, spread over 0.6 cm^2 at x = 12 mm",
            "moves by up to 0.0006 mm at 12, ",
            "stress         10 MPa at ",
            "yields         not told: no yield strength is known here",
            "Buckling, creep",
        ] {
            assert!(page.contains(said), "{said}: {page}");
        }
        assert!(!page.contains("rings at"), "{page}");

        // A card brings its yield strength. The pull that reaches it is the area times that strength.
        let card = [
            "--material",
            "aluminum 6061-T6",
            "--load",
            "600 N along x on x=max",
        ];
        let aluminum = ask(&card).unwrap();
        let loads = aluminum.held.as_ref().unwrap().loads.as_ref().unwrap();
        let yields = loads.yields.as_ref().unwrap();
        assert!((230e6..260e6).contains(&yields.pascal), "{}", yields.pascal);
        assert!(yields.property.contains("yield"), "{}", yields.property);
        assert!(
            aluminum.text().contains(" times this load"),
            "{}",
            aluminum.text()
        );
        // The handbook's guaranteed values, in tension or in compression, whichever is lower, and a typical one for A380. The
        // conductivity card of stainless 304 has no density: another built-in card has. That of 316 has one, and no stiffness.
        for (name, density, mpa) in [
            ("aluminum 2024-T3", 2768.0, 269.0),
            ("aluminum 7075-T6", 2796.0, 462.0),
            ("titanium Ti-6Al-4V", 4429.0, 814.0),
            ("stainless 304", 7916.0, 159.0),
            ("mild steel", 7860.0, 248.0),
            ("aluminum 5052-H32", 2685.0, 152.0),
            ("aluminum 5052-H34", 2685.0, 172.0),
            // Without a temper it gets the strength of the softest one.
            ("aluminum 5052", 2685.0, 65.5),
            ("steel 1025", 7861.0, 248.0),
            ("aluminum 6063-T6", 2713.0, 172.0),
            ("aluminum A380", 2713.0, 159.0),
            ("aluminum 7050-T7451", 2823.0, 379.0),
            // Their conductivity cards have a density too, and no stiffness.
            ("aluminum A356-T6", 2685.0, 152.0),
            ("aluminum 356-T6", 2685.0, 103.0),
            ("steel 4130", 7833.4, 517.11),
            ("stainless 17-4PH", 7806.0, 1172.0),
            ("Inconel 718", 8221.0, 1000.0),
            ("polycarbonate", 1200.0, 65.087),
        ] {
            let own = ask(&["--material", name, "--load", "600 N along x on x=max"]).unwrap();
            close(own.density.as_ref().unwrap().si, density);
            let loads = own.held.as_ref().unwrap().loads.as_ref().unwrap();
            close(loads.yields.as_ref().unwrap().pascal, mpa * 1e6);
        }
        // One card of stainless 316 gives its weight, falling with the temperature from 7957.5 at 20 C, another the rest.
        let own = ask(&[
            "--material",
            "stainless 316",
            "--load",
            "600 N along x on x=max",
        ])
        .unwrap();
        let density = own.density.as_ref().unwrap();
        assert!((density.si - 7957.5).abs() < 1.0, "{}", density.si);
        assert_eq!(
            density.card.as_deref(),
            Some("stainless-316-316l-nasa-cr-54151")
        );
        let held = own.held.as_ref().unwrap();
        close(held.elastic.modulus, 199.9e9);
        close(
            held.loads.as_ref().unwrap().yields.as_ref().unwrap().pascal,
            159e6,
        );
        // How strong these are depends on how hard they were rolled, and their cards do not name one temper.
        for (name, density) in [("copper", 8913.0), ("brass C36000", 8498.0)] {
            let own = ask(&["--material", name, "--load", "600 N along x on x=max"]).unwrap();
            close(own.density.as_ref().unwrap().si, density);
            let loads = own.held.as_ref().unwrap().loads.as_ref().unwrap();
            assert!(loads.yields.is_none(), "{name}");
        }
        // A print has a tensile strength and no yield strength: the answer does not call it yielding.
        let printed = ask(&["--material", "PLA", "--load", "60 N along x on x=max"]).unwrap();
        let held = printed.held.as_ref().unwrap();
        let strength = held.loads.as_ref().unwrap().yields.as_ref().unwrap();
        assert!(strength.tensile);
        close(strength.pascal, 30.77e6);
        let page = printed.text();
        for said in [
            "yields         not told",
            "states 30.77 MPa as tensile-strength-along-the-layers",
        ] {
            assert!(page.contains(said), "{said}: {page}");
        }
        let json = JsonValue::parse(&printed.json()).unwrap();
        let load = json.get("held").unwrap().get("load").unwrap();
        assert!(load.get("yield").unwrap().f64_field("pascal").is_none());
        // 60 N on 60 mm^2 are 1 MPa, and more where the clamp keeps the plastic from thinning.
        let strength = load.get("tensile_strength").unwrap();
        let times = strength.f64_field("times_this_load").unwrap();
        assert!((10.0..31.0).contains(&times), "{times}");

        let quartz = ask(&[
            "--material",
            "fused quartz",
            "--load",
            "600 N along x on x=max",
        ]);
        let quartz = quartz.err().unwrap();
        assert!(quartz.what.contains("states no density"), "{}", quartz.what);
        assert!(quartz.fix.contains("steel 1025"), "{}", quartz.fix);

        let json = JsonValue::parse(&aluminum.json()).unwrap();
        let load = json.get("held").unwrap().get("load").unwrap();
        close(load.f64_field("moves_m").unwrap(), loads.bends.far);

        for (load, code, said) in [
            ("600 N along x", "cli-part-usage", "where the force acts"),
            ("6 kg along x on x=max", "cli-part-usage", "9.81 N"),
            ("-6 N along x on x=max", "cli-part-usage", "no force"),
            ("600 N on x=max", "cli-part-usage", "names no load"),
            ("weight along z on x=max", "cli-part-usage", "whole part"),
            ("600 N along x on x=0", "cli-part-load", "is held"),
            ("600 N along x on x=5", "cli-part-load", "no flat face"),
        ] {
            let why = ask(&[&steel[..], &[load]].concat()).err().unwrap();
            assert_eq!(why.code, code, "{load}: {}", why.what);
            assert!(why.what.contains(said), "{load}: {}", why.what);
        }
        let nothing = [
            &[file.as_str(), "--unit", "mm", "--hold", "nothing"],
            &steel[..],
        ];
        let free = asked(&[&nothing.concat()[..], &["1 N along x on x=max"]].concat());
        assert!(free.err().unwrap().what.contains("flies away"));
    }

    /// Bars that NASA struck in 1974 (examples/measured-bars/README.md): the frequencies were not an input, and nothing was
    /// fitted to them.
    #[test]
    fn measured_bars_ring_where_the_command_says() {
        for (bar, low, high) in [
            ("1.62mm", 369.0, 369.0),
            ("3.14mm", 713.0, 719.0),
            ("4.70mm", 1063.0, 1063.0),
        ] {
            let file = example(&format!("measured-bars/bar-{bar}.stl"));
            let words = [
                file.as_str(),
                "--unit",
                "mm",
                "--material",
                "aluminum-2024-t3-sheet-mil-hdbk-5j",
                "--hold",
                "nothing",
                "--frequencies",
                "1",
            ];
            // With 50 points the thinnest bar rang at 376 Hz; a reader's question, with 500, finds 367.
            let found = asked_on(150.0, &words);
            let found = found.unwrap_or_else(|why| panic!("{bar}: {} {}", why.code, why.what));
            let first = &found.held.as_ref().unwrap().modes[0];
            assert!(
                (0.985 * low..1.015 * high).contains(&first.hertz),
                "{bar}: {first:?}"
            );
        }
    }

    /// A card brings density, stiffness and Poisson ratio together. NASA's acrylic has no ratio: that number alone is asked for.
    #[test]
    fn a_card_gives_the_stiffness_or_is_refused() {
        let file = example("heatsink-fan/film/box.stl");
        let ask = |card, more: &[&str]| {
            let words = [
                "--unit",
                "mm",
                "--material",
                card,
                "--hold",
                "z=min",
                "--frequencies",
                "1",
            ];
            asked(&[&[file.as_str()], &words[..], more].concat())
        };
        let why = ask("acrylic", &[]).err().unwrap();
        assert!(
            why.fix
                .starts_with("give the ratio, such as `--poisson 0.35`, or the stiffness itself"),
            "{}",
            why.fix
        );
        let acrylic = ask("acrylic", &["--poisson", "0.37"]).unwrap();
        let elastic = &acrylic.held.as_ref().unwrap().elastic;
        assert!((2e9..4e9).contains(&elastic.modulus));
        close(elastic.poisson, 0.37);
        let page = acrylic.text();
        let said =
            "GPa from acrylic-plexiglas-nasa-cr-71897, with the Poisson ratio 0.37 given here";
        assert!(page.contains(said), "{page}");
        let why = ask("acrylic", &["--young", "3 GPa"]).err().unwrap();
        assert!(why.what.contains("needs `--poisson`"), "{}", why.what);
        let aluminum = ask("aluminum 6061-T6", &[]).unwrap();
        let held = aluminum.held.as_ref().unwrap();
        assert!((66e9..72e9).contains(&held.elastic.modulus));
        assert!((0.32..0.34).contains(&held.elastic.poisson));
        assert!(
            aluminum.text().contains("aluminum-6061-t6"),
            "{}",
            aluminum.text()
        );
        let steel = asked(&[
            &file,
            "--unit",
            "mm",
            "--density",
            "7800 kg/m^3",
            "--hold",
            "z=min",
            "--frequencies",
            "1",
        ]);
        let why = steel.err().unwrap();
        assert!(why.what.contains("depends on the material"), "{}", why.what);
    }

    #[test]
    fn two_bodies_are_not_joined_by_guess() {
        let file = supplier("4056-usbc-microb-cable-step.step");
        let words = [
            &file,
            "--density",
            "1200 kg/m^3",
            "--young",
            "2 GPa",
            "--poisson",
            "0.4",
            "--hold",
            "nothing",
            "--frequencies",
            "1",
        ];
        let why = asked(&words).err().unwrap();
        assert_eq!(why.code, "cli-part-solid");
        assert!(why.what.contains("2 bodies"), "{}", why.what);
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
