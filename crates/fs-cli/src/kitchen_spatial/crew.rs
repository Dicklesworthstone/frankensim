//! A kitchen file's own floor and crew: `operation.crew` of the file `kitchen-run` reads, run as
//! people who walk between their stations, wait for each other and get in each other's way.
//!
//! The work is either a list of jobs or a service's tickets. For tickets, `kitchen-rush` says which
//! hands are needed where and when; here the same work also has to be walked to.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

use fs_exec::CancelGate;
use fs_mbd::kitchen_flow::{
    ApplianceDoorSpec, ConflictEventKind, CookSpec, DEFAULT_COOK_RADIUS_M, DoorGeometry, DoorKind,
    GOSNEY_OLAMA_CD, KitchenLayout, KitchenSpatialOutcome, KitchenTaskNode, Obb2D, SIDE_ON_M,
    SpatialConflictEvent, SpatialSimConfig, SpeedRackSpec, StaticFixture, StationKind, Vec2,
    circle_vs_obb_penetration, circle_vs_room_walls_penetration, simulate_kitchen_spatial,
};
use fs_scenario::kitchen::{FixtureFacing, FixtureInstance, JsonValue, parse_canonical_json};

use crate::json_read::sort_f64_asc;
use crate::kitchen_ops::{clock, req, str_in, whole_in};
use crate::kitchen_run::{field, num, num_in, obj_of, object, round3, strings, text};
use crate::kitchen_rush::{Service, hands_work, percentile};

type Map = BTreeMap<String, JsonValue>;

const HERE: &str = "operation.crew";
/// Walking speed when the file gives none [m/s].
const WALKS_M_S: f64 = 1.35;
/// How far the middle of a person who works at a station is from its edge [m]: right at it.
const STANDS_M: f64 = 0.26;
/// How far beyond the free edge of an open door a person stands [m].
const BESIDE_DOOR_M: f64 = 0.43;
/// The front one person needs to work beside another [m].
const FRONT_EACH_M: f64 = 0.6;
/// The room the walking grid keeps around a person's middle [m].
const CLEAR_M: f64 = DEFAULT_COOK_RADIUS_M + 0.005;
/// How far from a counter's edge something standing or hanging over it can be reached [m].
const REACH_M: f64 = 1.0;
/// A gap wider than this is open floor, where several people pass each other [m].
const OPEN_FLOOR_M: f64 = 2.4;
/// The most pieces of work one run takes.
const MOST_JOBS: usize = 4_096;

/// Which way a fixture's front looks, and the direction along the front from its left end to its
/// right end as somebody facing it sees them.
#[derive(Debug, Clone, Copy)]
struct Front {
    out: Vec2,
    along: Vec2,
}

impl Front {
    fn of(facing: FixtureFacing) -> Self {
        let out = match facing {
            FixtureFacing::PosX => Vec2::new(1.0, 0.0),
            FixtureFacing::NegX => Vec2::new(-1.0, 0.0),
            FixtureFacing::PosY => Vec2::new(0.0, 1.0),
            FixtureFacing::NegY => Vec2::new(0.0, -1.0),
        };
        Self {
            out,
            along: Vec2::new(-out.y, out.x),
        }
    }

    /// The point `out` metres along the way the front looks and `along` metres along the front.
    fn point(self, out: f64, along: f64) -> Vec2 {
        self.out.scale(out).add(self.along.scale(along))
    }

    /// The angle of somebody who looks at the front.
    fn faced_rad(self) -> f64 {
        angle_of(self.out.scale(-1.0))
    }
}

/// The angle of one of the four directions along the walls.
fn angle_of(direction: Vec2) -> f64 {
    if direction.x > 0.5 {
        0.0
    } else if direction.y > 0.5 {
        core::f64::consts::FRAC_PI_2
    } else if direction.x < -0.5 {
        core::f64::consts::PI
    } else {
        -core::f64::consts::FRAC_PI_2
    }
}

/// A footprint `[x0, y0, x1, y1]` [m].
type Rect = [f64; 4];

/// The two ends of a footprint along a direction.
fn ends(rect: Rect, direction: Vec2) -> (f64, f64) {
    let a = Vec2::new(rect[0], rect[1]).dot(direction);
    let b = Vec2::new(rect[2], rect[3]).dot(direction);
    (a.min(b), a.max(b))
}

fn common(a: Rect, b: Rect) -> Option<Rect> {
    let r = [
        a[0].max(b[0]),
        a[1].max(b[1]),
        a[2].min(b[2]),
        a[3].min(b[3]),
    ];
    (r[2] - r[0] > 0.001 && r[3] - r[1] > 0.001).then_some(r)
}

fn boxed(rect: Rect) -> Obb2D {
    Obb2D::from_min_max(rect[0], rect[1], rect[2], rect[3])
}

/// One fixture of the kitchen file.
#[derive(Debug, Clone)]
pub(super) struct Stand {
    pub(super) id: String,
    archetype: String,
    pub(super) rect: Rect,
    front: Front,
    /// It stands on the floor, in people's way; the others hang or rest on another fixture.
    pub(super) on_floor: bool,
}

#[derive(Debug, Clone)]
struct Person {
    id: String,
    role: String,
    at: Option<Vec2>,
    facing_rad: Option<f64>,
    walks_m_s: Option<f64>,
}

#[derive(Debug, Clone)]
struct Door {
    kind: DoorKind,
    hinge_left: bool,
    leaf_m: f64,
    height_m: f64,
    /// Distance of its middle from the left end of the front, as somebody facing it sees it.
    middle_m: Option<f64>,
    swing_rad: f64,
    inside_k: f64,
    inside_rh: f64,
    curtain: f64,
}

#[derive(Debug, Clone, Default)]
struct Station {
    people: Option<usize>,
    stand: Vec<Vec2>,
    door: Option<Door>,
}

/// Who does a job: one person, or whoever of a role is free.
#[derive(Debug, Clone, PartialEq)]
enum Who {
    Person(String),
    Role(String),
}

/// One piece of work at one station.
#[derive(Debug, Clone)]
struct Job {
    id: String,
    dish: String,
    who: Who,
    at: String,
    opens_door: bool,
    rack: Option<usize>,
    carries_kg: f64,
    height_m: f64,
    takes_s: f64,
    rests_s: f64,
    from_s: f64,
    after: Vec<usize>,
    priority: u8,
    leaves: bool,
    meals: u32,
    tickets: Vec<usize>,
}

#[derive(Debug, Clone)]
enum Work {
    List(Vec<Job>),
    /// A service's tickets and menu routes; only what falls between the two times of the day.
    Service {
        tickets: String,
        routes: String,
        from_s: f64,
        until_s: f64,
    },
}

/// What `operation.crew` says, with the kitchen around it.
pub(super) struct Crew {
    pub(super) id: String,
    pub(super) room: [f64; 2],
    ceiling_m: f64,
    air: [f64; 3],
    pub(super) stands: Vec<Stand>,
    people: Vec<Person>,
    /// The slowest and the fastest walking speed the file gives [m/s].
    speeds: [f64; 2],
    stations: BTreeMap<String, Station>,
    racks: Vec<SpeedRackSpec>,
    work: Work,
    most_s: f64,
    pub(super) sample_s: f64,
    assumed: Vec<String>,
    request: String,
    folder: std::path::PathBuf,
}

fn only(map: &Map, path: &str, valid: &[&str]) -> Result<(), String> {
    match map.keys().find(|key| !valid.contains(&key.as_str())) {
        Some(key) => Err(unknown(path, key, valid.iter().copied())),
        None => Ok(()),
    }
}

fn unknown<'a>(path: &str, name: &str, valid: impl IntoIterator<Item = &'a str>) -> String {
    let valid: Vec<&str> = valid.into_iter().collect();
    format!("{path} has no {name:?}; use one of: {}", valid.join(", "))
}

fn point_mm(value: &JsonValue, path: &str) -> Result<Vec2, String> {
    match value {
        JsonValue::Array(xy) => match xy.as_slice() {
            [JsonValue::Number(x), JsonValue::Number(y)] if x.is_finite() && y.is_finite() => {
                Ok(Vec2::new(x / 1_000.0, y / 1_000.0))
            }
            _ => Err(format!("{path} must be [x, y] in mm")),
        },
        _ => Err(format!("{path} must be [x, y] in mm")),
    }
}

fn facing_rad(map: &Map, path: &str) -> Result<Option<f64>, String> {
    let Some(value) = field(map, "facing") else {
        return Ok(None);
    };
    let ways = [
        ("+x", Vec2::new(1.0, 0.0)),
        ("+y", Vec2::new(0.0, 1.0)),
        ("-x", Vec2::new(-1.0, 0.0)),
        ("-y", Vec2::new(0.0, -1.0)),
    ];
    if let JsonValue::String(name) = value {
        if let Some((_, way)) = ways.iter().find(|(is, _)| is == name) {
            return Ok(Some(angle_of(*way)));
        }
    }
    Err(format!("{path}.facing must be one of: +x, +y, -x, -y"))
}

fn number(map: &Map, key: &str, path: &str, lo: f64, hi: f64, default: f64) -> Result<f64, String> {
    if field(map, key).is_some() {
        num_in(map, key, path, lo, hi)
    } else {
        Ok(default)
    }
}

fn yes(map: &Map, key: &str, path: &str) -> Result<Option<bool>, String> {
    match field(map, key) {
        None => Ok(None),
        Some(JsonValue::Bool(value)) => Ok(Some(*value)),
        Some(_) => Err(format!("{path}.{key} must be true or false")),
    }
}

fn list<'a>(map: &'a Map, key: &str, path: &str) -> Result<&'a [JsonValue], String> {
    match field(map, key) {
        None => Ok(&[]),
        Some(JsonValue::Array(items)) => Ok(items),
        Some(_) => Err(format!("{path}.{key} must be a list")),
    }
}

/// What kind of station an archetype is, and of door when it has one.
fn kinds(archetype: &str) -> (StationKind, Option<DoorKind>) {
    let is = |word: &str| archetype.split('-').any(|token| token == word);
    if is("WALKIN") {
        (StationKind::WalkIn, Some(DoorKind::WalkInDoor))
    } else if is("COMBI") {
        (StationKind::CombiOven, Some(DoorKind::CombiDoor))
    } else if is("OVEN") || is("CONVECTION") {
        (StationKind::Oven, Some(DoorKind::OvenDoor))
    } else if is("REACHIN") || is("UNDERCOUNTER") || is("FREEZER") || is("REFRIGERATOR") {
        (StationKind::ReachIn, Some(DoorKind::ReachInDoor))
    } else if is("DOCK") {
        (StationKind::DockOut, None)
    } else if is("DISHWASHER") || is("SINK") || is("WAREWASHER") {
        (StationKind::Warewash, None)
    } else if ["RANGE", "GRIDDLE", "FRYER", "CHARBROILER", "WOK", "KETTLE"]
        .iter()
        .any(|word| is(word))
    {
        (StationKind::RangeLine, None)
    } else {
        (StationKind::PrepTable, None)
    }
}

/// Read a kitchen file's crew. `folder` is where the file is: the ticket and menu files it names are
/// looked up there.
pub(super) fn read(request: &str, folder: &Path) -> Result<Crew, String> {
    let root = parse_canonical_json(request).map_err(|e| format!("request JSON: {e}"))?;
    let (top, assembly, _, checked) = crate::kitchen_run::admitted(&root)?;
    let operation = match field(top, "operation") {
        Some(value) => obj_of(value, "operation")?,
        None => return Err(no_crew()),
    };
    let crew = obj_of(field(operation, "crew").ok_or_else(no_crew)?, HERE)?;
    only(
        crew,
        HERE,
        &[
            "people",
            "walking_m_s",
            "stations",
            "racks",
            "work",
            "tickets",
            "routes",
            "from_s",
            "until_s",
            "max_duration_s",
            "sample_every_s",
        ],
    )?;
    let on_floor: BTreeSet<&str> = crate::kitchen_run::on_the_floor(&assembly)
        .into_iter()
        .collect();
    let stands: Vec<Stand> = assembly
        .fixtures
        .iter()
        .filter_map(|fx| stand_of(fx, on_floor.contains(fx.fixture_id.as_str())))
        .collect();
    let mut assumed = Vec::new();
    let walk_in_doors = crate::kitchen_run::walk_in_doors(&checked);
    let mut stations = BTreeMap::new();
    if let Some(value) = field(crew, "stations") {
        for (id, value) in obj_of(value, &format!("{HERE}.stations"))? {
            let path = format!("{HERE}.stations.{id}");
            let stand = stands.iter().find(|s| s.id == *id).ok_or_else(|| {
                unknown(
                    &format!("{HERE}.stations"),
                    id,
                    stands.iter().map(|s| s.id.as_str()),
                )
            })?;
            let setpoint_k = assembly
                .walk_ins
                .iter()
                .find(|w| w.fixture_id == *id)
                .map(|w| w.setpoint_k);
            let known = (walk_in_doors.get(id.as_str()), setpoint_k);
            stations.insert(
                id.clone(),
                station(obj_of(value, &path)?, &path, stand, known, &mut assumed)?,
            );
        }
    }
    let mut racks: Vec<SpeedRackSpec> = Vec::new();
    for (at, value) in list(crew, "racks", HERE)?.iter().enumerate() {
        let path = format!("{HERE}.racks[{at}]");
        let map = obj_of(value, &path)?;
        only(map, &path, &["id", "at_mm", "facing", "pans"])?;
        let pans = if field(map, "pans").is_some() {
            whole_in(map, "pans", &path, 0.0, 40.0)?
        } else {
            0.0
        };
        racks.push(SpeedRackSpec::standard_20_5x26(
            str_in(map, "id", &path)?,
            point_mm(req(map, "at_mm", &path)?, &format!("{path}.at_mm"))?,
            facing_rad(map, &path)?.unwrap_or(0.0),
            pans as u16,
        ));
    }
    let speeds = match field(crew, "walking_m_s") {
        None => {
            assumed.push(format!(
                "Everybody walks at {WALKS_M_S} m/s; people in kitchens walk at about 1.2 to 1.5 m/s. \
                 Give {HERE}.walking_m_s, one number or [slowest, fastest]."
            ));
            [WALKS_M_S; 2]
        }
        Some(JsonValue::Number(speed)) if (0.2..=3.0).contains(speed) => [*speed; 2],
        Some(JsonValue::Array(range)) => match range.as_slice() {
            [JsonValue::Number(slow), JsonValue::Number(fast)]
                if (0.2..=3.0).contains(slow) && (0.2..=3.0).contains(fast) && slow <= fast =>
            {
                [*slow, *fast]
            }
            _ => return Err(speed_words()),
        },
        Some(_) => return Err(speed_words()),
    };
    let named = |key: &str| {
        field(crew, key)
            .map(|_| str_in(crew, key, HERE).map(str::to_owned))
            .transpose()
    };
    let service = match (named("tickets")?, named("routes")?) {
        (None, None) => None,
        (Some(tickets), Some(routes)) => Some((tickets, routes)),
        _ => {
            return Err(format!(
                "{HERE} needs both tickets and routes, the two files kitchen-rush reads"
            ));
        }
    };
    let people = people(crew, operation, service.is_some())?;
    let rush_day = |key: &str, default: f64| number(crew, key, HERE, 0.0, 172_800.0, default);
    let work = match (service, field(crew, "work").is_some()) {
        (Some(_), true) => {
            return Err(format!(
                "{HERE} has both a work list and tickets; keep the one to run"
            ));
        }
        (None, false) => return Err(no_work()),
        (Some((tickets, routes)), false) => {
            let read = |name: &str| {
                let path = folder.join(name);
                super::read_bounded_utf8(&path).map(|text| (text, path))
            };
            let (tickets, _) = read(&tickets)?;
            let (routes, _) = read(&routes)?;
            Work::Service {
                tickets,
                routes,
                from_s: rush_day("from_s", 0.0)?,
                until_s: rush_day("until_s", f64::INFINITY)?,
            }
        }
        (None, true) => Work::List(jobs(crew, &stands, &people, &racks)?),
    };
    Ok(Crew {
        id: assembly.assembly_id.clone(),
        room: [
            assembly.shell.width_mm / 1_000.0,
            assembly.shell.depth_mm / 1_000.0,
        ],
        ceiling_m: assembly.shell.ceiling_height_mm / 1_000.0,
        air: [
            assembly.ambient.t_amb_k,
            assembly.ambient.rh_amb,
            assembly.ambient.barometric_pressure_pa,
        ],
        stands,
        people,
        speeds,
        stations,
        racks,
        work,
        most_s: number(crew, "max_duration_s", HERE, 1.0, 100_000.0, 10_800.0)?,
        sample_s: number(crew, "sample_every_s", HERE, 0.25, 600.0, 5.0)?,
        assumed,
        request: request.to_owned(),
        folder: folder.to_owned(),
    })
}

fn no_crew() -> String {
    "the file has no operation.crew: say who works here and what they do, for example \
     \"crew\": {\"people\": {\"grill\": 1, \"build\": 2}, \"tickets\": \"lunch.csv\", \"routes\": \
     \"menu_routes.json\"}, or a \"work\" list instead of the two files"
        .to_owned()
}

fn no_work() -> String {
    format!(
        "{HERE} says nothing to do: name the tickets and routes files kitchen-rush reads, or give a \
         \"work\" list of {{\"who\": role or person, \"at\": fixture, \"takes_s\": seconds}}"
    )
}

fn speed_words() -> String {
    format!("{HERE}.walking_m_s must be one number or [slowest, fastest] between 0.2 and 3 m/s")
}

fn stand_of(fx: &FixtureInstance, on_floor: bool) -> Option<Stand> {
    let rect = fx.footprint_mm()?.map(|mm| mm / 1_000.0);
    Some(Stand {
        id: fx.fixture_id.clone(),
        archetype: fx.archetype_id.clone(),
        rect,
        front: Front::of(fx.front_facing?),
        on_floor,
    })
}

fn station(
    map: &Map,
    path: &str,
    stand: &Stand,
    (from, setpoint_k): (Option<&crate::kitchen_cold::Door>, Option<f64>),
    assumed: &mut Vec<String>,
) -> Result<Station, String> {
    only(map, path, &["people", "stand_mm", "door"])?;
    let people = field(map, "people")
        .map(|_| whole_in(map, "people", path, 1.0, 16.0))
        .transpose()?
        .map(|n| n as usize);
    let stand_path = format!("{path}.stand_mm");
    let stands_at = match field(map, "stand_mm") {
        None => Vec::new(),
        Some(JsonValue::Array(points)) if matches!(points.first(), Some(JsonValue::Array(_))) => {
            points
                .iter()
                .map(|point| point_mm(point, &stand_path))
                .collect::<Result<_, _>>()?
        }
        Some(point) => vec![point_mm(point, &stand_path)?],
    };
    let door = match field(map, "door") {
        None => None,
        Some(value) => {
            let path = format!("{path}.door");
            let map = obj_of(value, &path)?;
            only(
                map,
                &path,
                &[
                    "hinge",
                    "leaf_mm",
                    "opening_height_mm",
                    "middle_mm",
                    "swing_deg",
                    "inside_k",
                    "inside_rh",
                    "curtain_transmission",
                ],
            )?;
            let Some(kind) = kinds(&stand.archetype).1 else {
                return Err(format!(
                    "{path}: a {} has no door that swings into the aisle",
                    stand.archetype
                ));
            };
            let hinge_left = match str_in(map, "hinge", &path)? {
                "left" => true,
                "right" => false,
                _ => {
                    return Err(format!(
                        "{path}.hinge must be left or right, as somebody facing the door sees it"
                    ));
                }
            };
            // A walk-in's door may be described already, where kitchen-run reads it.
            let known = |key: &str, value: Option<f64>, lo: f64, hi: f64| match value {
                Some(value) if field(map, key).is_none() => Ok(value),
                _ => num_in(map, key, &path, lo, hi),
            };
            assumed.push(format!(
                "The door of {} takes {:.1} s to open and {:.1} s to close.",
                stand.id,
                1.0 / slews(kind)[0],
                1.0 / slews(kind)[1]
            ));
            Some(Door {
                kind,
                hinge_left,
                leaf_m: known("leaf_mm", from.map(|d| d.width_m * 1_000.0), 100.0, 3_000.0)?
                    / 1_000.0,
                height_m: known(
                    "opening_height_mm",
                    from.map(|d| d.height_m * 1_000.0),
                    150.0,
                    4_000.0,
                )? / 1_000.0,
                middle_m: field(map, "middle_mm")
                    .map(|_| num_in(map, "middle_mm", &path, 0.0, 20_000.0))
                    .transpose()?
                    .map(|mm| mm / 1_000.0),
                swing_rad: number(map, "swing_deg", &path, 10.0, 180.0, 90.0)?.to_radians(),
                inside_k: known("inside_k", setpoint_k, 180.0, 600.0)?,
                inside_rh: known("inside_rh", from.map(|d| d.interior_rh), 0.0, 1.0)?,
                curtain: number(
                    map,
                    "curtain_transmission",
                    &path,
                    0.0,
                    1.0,
                    from.map_or(1.0, |d| d.curtain_transmission),
                )?,
            })
        }
    };
    Ok(Station {
        people,
        stand: stands_at,
        door,
    })
}

/// How fast a door opens and closes [fraction of its swing per second].
const fn slews(kind: DoorKind) -> [f64; 2] {
    match kind {
        DoorKind::WalkInDoor => [0.65, 0.60],
        _ => [0.8, 0.7],
    }
}

/// The people: a number for each role, a list of persons, or the cooks of `operation.rush`.
fn people(crew: &Map, operation: &Map, service: bool) -> Result<Vec<Person>, String> {
    let path = format!("{HERE}.people");
    let rush = field(operation, "rush")
        .map(|rush| obj_of(rush, "operation.rush"))
        .transpose()?
        .and_then(|rush| field(rush, "cooks"));
    let mut people = Vec::new();
    match field(crew, "people").or(rush) {
        Some(JsonValue::Object(roles)) => {
            for role in roles.keys() {
                let count = whole_in(roles, role, &path, 0.0, 64.0)? as usize;
                for at in 1..=count {
                    people.push(Person {
                        id: format!("{role}-{at}"),
                        role: role.clone(),
                        at: None,
                        facing_rad: None,
                        walks_m_s: None,
                    });
                }
            }
        }
        Some(JsonValue::Array(persons)) => {
            for (at, value) in persons.iter().enumerate() {
                let path = format!("{path}[{at}]");
                let map = obj_of(value, &path)?;
                only(
                    map,
                    &path,
                    &["id", "role", "at_mm", "facing", "walking_m_s"],
                )?;
                people.push(Person {
                    id: str_in(map, "id", &path)?.to_owned(),
                    role: str_in(map, "role", &path)?.to_owned(),
                    at: field(map, "at_mm")
                        .map(|v| point_mm(v, &format!("{path}.at_mm")))
                        .transpose()?,
                    facing_rad: facing_rad(map, &path)?,
                    walks_m_s: field(map, "walking_m_s")
                        .map(|_| num_in(map, "walking_m_s", &path, 0.2, 3.0))
                        .transpose()?,
                });
            }
        }
        _ => {
            return Err(format!(
                "{path} must say how many people each role has, for example {{\"grill\": 1, \
                 \"build\": 2}}, or list them as [{{\"id\": …, \"role\": …}}]"
            ));
        }
    }
    if people.is_empty() {
        return Err(format!("{path} is empty: nobody works here"));
    }
    let mut ids = BTreeSet::new();
    if let Some(twice) = people.iter().find(|p| !ids.insert(p.id.as_str())) {
        return Err(format!("{path} has {:?} twice", twice.id));
    }
    if service {
        // kitchen-rush hands the work to the cooks of operation.rush.
        let mut here: BTreeMap<&str, f64> = BTreeMap::new();
        for person in &people {
            *here.entry(&person.role).or_default() += 1.0;
        }
        let Some(JsonValue::Object(cooks)) = rush else {
            return Err("operation.rush.cooks is required for a service's tickets".to_owned());
        };
        let there: BTreeMap<&str, f64> = cooks
            .iter()
            .filter_map(|(role, n)| match n {
                JsonValue::Number(n) => Some((role.as_str(), *n)),
                _ => None,
            })
            .collect();
        if here != there {
            return Err(format!(
                "{path} and operation.rush.cooks differ; leave {path} out, or make them the same"
            ));
        }
    }
    Ok(people)
}

/// The jobs of `operation.crew.work`.
fn jobs(
    crew: &Map,
    stands: &[Stand],
    people: &[Person],
    racks: &[SpeedRackSpec],
) -> Result<Vec<Job>, String> {
    let items = list(crew, "work", HERE)?;
    let mut jobs: Vec<Job> = Vec::with_capacity(items.len());
    let mut by_id: BTreeMap<String, usize> = BTreeMap::new();
    let mut after: Vec<Vec<String>> = Vec::new();
    for (at, value) in items.iter().enumerate() {
        let path = format!("{HERE}.work[{at}]");
        let map = obj_of(value, &path)?;
        only(
            map,
            &path,
            &[
                "id",
                "dish",
                "who",
                "at",
                "takes_s",
                "rests_s",
                "from_s",
                "after",
                "carries_kg",
                "work_height_m",
                "opens_door",
                "rack",
                "priority",
                "leaves",
                "meals",
            ],
        )?;
        let id = match field(map, "id") {
            Some(_) => str_in(map, "id", &path)?.to_owned(),
            None => format!("job-{}", at + 1),
        };
        let who = str_in(map, "who", &path)?;
        let who = if people.iter().any(|p| p.id == who) {
            Who::Person(who.to_owned())
        } else if people.iter().any(|p| p.role == who) {
            Who::Role(who.to_owned())
        } else {
            let names: BTreeSet<&str> = people
                .iter()
                .flat_map(|p| [p.role.as_str(), p.id.as_str()])
                .collect();
            return Err(format!("{path}.who: {}", unknown("the crew", who, names)));
        };
        let place = str_in(map, "at", &path)?;
        if !stands.iter().any(|s| s.id == place) {
            let names = stands.iter().map(|s| s.id.as_str());
            return Err(format!(
                "{path}.at: {}",
                unknown("the kitchen", place, names)
            ));
        }
        let rack = match field(map, "rack") {
            None => None,
            Some(_) => {
                let rack = str_in(map, "rack", &path)?;
                let names = racks.iter().map(|r| r.rack_id.as_str());
                Some(
                    racks
                        .iter()
                        .position(|r| r.rack_id == rack)
                        .ok_or_else(|| {
                            format!(
                                "{path}.rack: {}",
                                unknown(&format!("{HERE}.racks"), rack, names)
                            )
                        })?,
                )
            }
        };
        after.push(
            list(map, "after", &path)?
                .iter()
                .map(|v| match v {
                    JsonValue::String(id) => Ok(id.clone()),
                    _ => Err(format!("{path}.after must be a list of job ids")),
                })
                .collect::<Result<_, _>>()?,
        );
        let leaves = yes(map, "leaves", &path)?.unwrap_or(false);
        let whole = |key: &str, hi: f64, default: f64| {
            if field(map, key).is_some() {
                whole_in(map, key, &path, 0.0, hi)
            } else {
                Ok(default)
            }
        };
        if by_id.insert(id.clone(), at).is_some() {
            return Err(format!("{path}: the id {id:?} is used twice"));
        }
        jobs.push(Job {
            dish: match field(map, "dish") {
                Some(_) => str_in(map, "dish", &path)?.to_owned(),
                None => id.clone(),
            },
            id,
            who,
            at: place.to_owned(),
            opens_door: yes(map, "opens_door", &path)?.unwrap_or(true),
            rack,
            carries_kg: number(map, "carries_kg", &path, 0.0, 200.0, 0.0)?,
            height_m: number(map, "work_height_m", &path, 0.1, 2.3, 0.91)?,
            takes_s: num_in(map, "takes_s", &path, 0.0, 86_400.0)?,
            rests_s: number(map, "rests_s", &path, 0.0, 86_400.0, 0.0)?,
            from_s: number(map, "from_s", &path, 0.0, 100_000.0, 0.0)?,
            after: Vec::new(),
            priority: whole("priority", 2.0, 1.0)? as u8,
            leaves,
            meals: whole("meals", 1.0e6, 0.0)? as u32,
            tickets: Vec::new(),
        });
    }
    for (at, names) in after.iter().enumerate() {
        for name in names {
            let before = *by_id.get(name).ok_or_else(|| {
                format!(
                    "{HERE}.work[{at}].after: {}",
                    unknown("the work list", name, by_id.keys().map(String::as_str))
                )
            })?;
            jobs[at].after.push(before);
        }
    }
    if jobs.is_empty() {
        return Err(no_work());
    }
    Ok(jobs)
}

/// The order in which jobs can be handed out: by the time they are wanted, each after the ones it
/// waits for.
fn in_order(jobs: &[Job]) -> Result<Vec<usize>, String> {
    let mut waits: Vec<usize> = jobs.iter().map(|job| job.after.len()).collect();
    let mut next: Vec<Vec<usize>> = vec![Vec::new(); jobs.len()];
    for (at, job) in jobs.iter().enumerate() {
        for &before in &job.after {
            next[before].push(at);
        }
    }
    // Times are not negative, so their bits sort as they do.
    let mut open: BTreeSet<(u64, usize)> = (0..jobs.len())
        .filter(|&at| waits[at] == 0)
        .map(|at| (jobs[at].from_s.to_bits(), at))
        .collect();
    let mut order = Vec::with_capacity(jobs.len());
    while let Some((_, at)) = open.pop_first() {
        order.push(at);
        for &follows in &next[at] {
            waits[follows] -= 1;
            if waits[follows] == 0 {
                open.insert((jobs[follows].from_s.to_bits(), follows));
            }
        }
    }
    if order.len() < jobs.len() {
        let stuck: Vec<&str> = (0..jobs.len())
            .filter(|&at| waits[at] > 0)
            .map(|at| jobs[at].id.as_str())
            .take(6)
            .collect();
        return Err(format!(
            "{HERE}.work: these jobs wait for each other: {}",
            stuck.join(", ")
        ));
    }
    Ok(order)
}

/// Whether a person can do a job.
fn can(person: &Person, job: &Job) -> bool {
    match &job.who {
        Who::Person(id) => person.id == *id,
        Who::Role(role) => person.role == *role,
    }
}

/// Give each job to a person and a place at its station: whoever can start it first, and of several
/// the one who is at that station already, then the first of the list. `room` says how many can work
/// at each station at once.
fn share_out(
    jobs: &[Job],
    people: &[Person],
    room: &BTreeMap<&str, usize>,
) -> Result<Vec<(usize, usize)>, String> {
    let mut free = vec![0.0_f64; people.len()];
    let mut last: Vec<Option<(&str, usize)>> = vec![None; people.len()];
    let mut taken: BTreeMap<&str, Vec<f64>> = room
        .iter()
        .map(|(&station, &places)| (station, vec![0.0; places]))
        .collect();
    let mut done = vec![0.0_f64; jobs.len()];
    let mut shares = vec![(0, 0); jobs.len()];
    for at in in_order(jobs)? {
        let job = &jobs[at];
        let wanted = job
            .after
            .iter()
            .map(|&before| done[before] + jobs[before].rests_s)
            .fold(job.from_s, f64::max);
        let places = taken.get_mut(job.at.as_str()).expect("a worked station");
        let mut best: Option<(f64, bool, usize, usize)> = None;
        for (person, _) in people.iter().enumerate().filter(|(_, p)| can(p, job)) {
            let mine = last[person]
                .filter(|(station, _)| *station == job.at)
                .map(|(_, place)| place);
            for (place, &until) in places.iter().enumerate() {
                let starts = free[person].max(wanted).max(until);
                let moves = mine != Some(place);
                if best.is_none_or(|(s, m, ..)| starts < s || (starts == s && m && !moves)) {
                    best = Some((starts, moves, person, place));
                }
            }
        }
        let (starts, _, person, place) =
            best.ok_or_else(|| format!("nobody of the crew can do {}", job.id))?;
        done[at] = starts + job.takes_s;
        free[person] = done[at];
        places[place] = done[at];
        last[person] = Some((&job.at, place));
        shares[at] = (person, place);
    }
    Ok(shares)
}

/// How many people have work at a station.
fn workers(station: &str, jobs: &[Job], people: &[Person]) -> usize {
    let here: Vec<&Job> = jobs.iter().filter(|job| job.at == station).collect();
    people
        .iter()
        .filter(|person| here.iter().any(|job| can(person, job)))
        .count()
}

/// What one set-up of the crew does.
pub(super) struct Run {
    /// "as planned", or what is different.
    pub(super) says: String,
    pub(super) people: usize,
    pub(super) layout: KitchenLayout,
    pub(super) outcome: KitchenSpatialOutcome,
    pub(super) spots: Vec<Spot>,
    /// Stations with more workers than room: the station, its places and its workers.
    no_room: Vec<(String, usize, usize)>,
    tickets: Option<Tickets>,
    last_done_s: f64,
}

/// The places where people were in each other's way, with what happened there.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Spot {
    pub(super) place: String,
    pub(super) what: &'static str,
    /// The width between the two things the place is between [m].
    pub(super) clear_m: Option<f64>,
    pub(super) times: usize,
    pub(super) seconds: f64,
    /// Where the longest of them happened [m].
    pub(super) at: Vec2,
    longest_ms: u64,
}

/// How long the tickets took.
struct Tickets {
    open: usize,
    after_closing: usize,
    /// Each finished ticket's time here, and in `kitchen-rush`, where nobody walks; ascending [s].
    times: Vec<f64>,
    without_walking: Vec<f64>,
}

/// The work of a service between two times, as jobs whose clock starts at the first of them.
struct ServiceJobs {
    jobs: Vec<Job>,
    starts_s: f64,
    ends_s: f64,
    /// The tickets that count: index, arrival and end in `kitchen-rush` [s of the day].
    tickets: Vec<(usize, f64, Option<f64>)>,
}

fn service_jobs(service: Service, from_s: f64, until_s: f64) -> Result<ServiceJobs, String> {
    let until_s = until_s.min(service.end_s);
    let work: Vec<_> = service
        .work
        .into_iter()
        .filter(|w| w.at_s >= from_s && w.at_s < until_s)
        .collect();
    let Some(first) = work.first() else {
        return Err(format!(
            "no work starts between {} and {}; change {HERE}.from_s and until_s",
            clock(from_s),
            clock(until_s)
        ));
    };
    if work.len() > MOST_JOBS {
        return Err(format!(
            "{} pieces of work are more than the {MOST_JOBS} one run takes; set {HERE}.from_s and \
             until_s (seconds of the day) to the busiest hours",
            work.len()
        ));
    }
    let starts_s = first.at_s.floor();
    let mut latest: BTreeMap<usize, usize> = BTreeMap::new();
    let mut jobs = Vec::with_capacity(work.len());
    for (at, w) in work.into_iter().enumerate() {
        let after: BTreeSet<usize> = w
            .portions
            .iter()
            .filter_map(|(portion, _)| latest.insert(*portion, at))
            .collect();
        let tickets: BTreeSet<usize> = w.portions.iter().map(|&(_, ticket)| ticket).collect();
        let dish: Vec<String> = tickets
            .iter()
            .map(|t| format!("ticket-{}", t + 1))
            .collect();
        jobs.push(Job {
            id: format!("{} ({})", w.what, at + 1),
            dish: dish.first().cloned().unwrap_or_default(),
            who: Who::Role(w.group),
            at: w.fixture,
            opens_door: true,
            rack: None,
            carries_kg: 0.0,
            height_m: 0.91,
            takes_s: w.hands_s,
            rests_s: w.rests_s,
            from_s: w.at_s - starts_s,
            after: after.into_iter().collect(),
            priority: 1,
            leaves: false,
            meals: 0,
            tickets: tickets.into_iter().collect(),
        });
    }
    let whole_service = until_s >= service.end_s;
    let tickets = service
        .tickets
        .into_iter()
        .enumerate()
        .filter(|(_, (arrival, done))| {
            *arrival >= from_s
                && *arrival < until_s
                && (whole_service || done.is_some_and(|d| d < until_s))
        })
        .map(|(at, (arrival, done))| (at, arrival, done))
        .collect();
    Ok(ServiceJobs {
        jobs,
        starts_s,
        ends_s: until_s,
        tickets,
    })
}

impl Crew {
    /// The runs to compare: the crew as planned at each end of its walking speed, then with one more
    /// person in each role that has work of its own.
    pub(super) fn runs(&self, gate: &CancelGate) -> Result<Vec<Run>, String> {
        let [slow, fast] = self.speeds;
        let mut runs = Vec::new();
        if slow < fast {
            runs.push(self.run(
                &format!("as planned, walking at {slow} m/s"),
                slow,
                None,
                gate,
            )?);
            runs.push(self.run(
                &format!("as planned, walking at {fast} m/s"),
                fast,
                None,
                gate,
            )?);
        } else {
            runs.push(self.run("as planned", slow, None, gate)?);
        }
        let roles: BTreeSet<&str> = match &self.work {
            Work::Service { .. } => self.people.iter().map(|p| p.role.as_str()).collect(),
            Work::List(jobs) => jobs
                .iter()
                .filter_map(|job| match &job.who {
                    Who::Role(role) => Some(role.as_str()),
                    Who::Person(_) => None,
                })
                .collect(),
        };
        for role in roles {
            let says = if slow < fast {
                format!("one more {role}, walking at {slow} m/s")
            } else {
                format!("one more {role}")
            };
            runs.push(self.run(&says, slow, Some(role), gate)?);
        }
        Ok(runs)
    }

    fn run(
        &self,
        says: &str,
        speed: f64,
        one_more: Option<&str>,
        gate: &CancelGate,
    ) -> Result<Run, String> {
        let mut people = self.people.clone();
        if let Some(role) = one_more {
            let count = people.iter().filter(|p| p.role == role).count();
            let mut id = format!("{role}-{}", count + 1);
            while people.iter().any(|p| p.id == id) {
                id.push_str("-more");
            }
            people.push(Person {
                id,
                role: role.to_owned(),
                at: None,
                facing_rad: None,
                walks_m_s: None,
            });
        }
        let service = match &self.work {
            Work::List(jobs) => ServiceJobs {
                jobs: jobs.clone(),
                starts_s: 0.0,
                ends_s: self.most_s,
                tickets: Vec::new(),
            },
            Work::Service {
                tickets,
                routes,
                from_s,
                until_s,
            } => service_jobs(
                hands_work(&self.request, tickets, routes, &self.folder, one_more)?,
                *from_s,
                *until_s,
            )?,
        };
        let layout = self.layout(&service.jobs, &people, speed)?;
        let no_room = self
            .room_at(&service.jobs, &people)?
            .into_iter()
            .map(|(id, places)| (id.to_owned(), places, workers(id, &service.jobs, &people)))
            .filter(|(_, places, workers)| places < workers)
            .collect();
        let most_s = match &self.work {
            Work::List(_) => self.most_s,
            // Work that is still open when the doors close is finished, as kitchens do.
            Work::Service { .. } => (service.ends_s - service.starts_s + 3_600.0).min(100_000.0),
        };
        let area = self.room[0] * self.room[1];
        let config = SpatialSimConfig {
            dt_s: 0.25,
            max_duration_s: most_s,
            replay_sample_interval_s: self.sample_s,
            heatmap_cell_size_m: 0.50,
            // The library walks on at most 50,000 cells.
            nav_grid_cell_m: (area / 48_000.0).sqrt().clamp(0.10, 0.5),
        };
        let outcome =
            simulate_kitchen_spatial(&layout, config, gate).map_err(|e| format!("{says}: {e}"))?;
        let ends: Vec<Option<f64>> = outcome
            .report
            .task_metrics
            .iter()
            .map(|m| (m.finish_s > 0.0).then_some(m.finish_s))
            .collect();
        let tickets = matches!(self.work, Work::Service { .. }).then(|| tickets(&service, &ends));
        Ok(Run {
            says: says.to_owned(),
            people: people.len(),
            spots: self.spots(&layout, &outcome.conflict_events),
            last_done_s: ends.iter().flatten().copied().fold(0.0, f64::max),
            layout,
            outcome,
            no_room,
            tickets,
        })
    }

    /// The kitchen, the people in it and what each of them does, as the simulation takes them.
    fn layout(&self, jobs: &[Job], people: &[Person], speed: f64) -> Result<KitchenLayout, String> {
        let room = self.room_at(jobs, people)?;
        let shares = share_out(jobs, people, &room)?;
        let mut fixtures = Vec::new();
        let mut doors = Vec::new();
        // The places each station has, by their number in `fixtures`, and its door.
        let mut places: BTreeMap<&str, (Vec<usize>, Option<String>)> = BTreeMap::new();
        for stand in &self.stands {
            let Some(&count) = room.get(stand.id.as_str()) else {
                if stand.on_floor {
                    fixtures.push(StaticFixture {
                        fixture_id: stand.id.clone(),
                        archetype_id: stand.archetype.clone(),
                        bounds: boxed(stand.rect),
                        station_kind: kinds(&stand.archetype).0,
                        service_point: boxed(stand.rect).center,
                        service_facing_rad: stand.front.faced_rad(),
                        capacity: 1,
                    });
                }
                continue;
            };
            let station = self.stations.get(&stand.id).cloned().unwrap_or_default();
            let rect = self.worked_rect(stand)?;
            let (left, right) = ends(rect, stand.front.along);
            let width = right - left;
            let door = station
                .door
                .as_ref()
                .map(|door| hung(stand, rect, door))
                .transpose()?;
            let mut numbers = Vec::with_capacity(count);
            for place in 0..count {
                let part = [
                    left + width * place as f64 / count as f64,
                    left + width * (place + 1) as f64 / count as f64,
                ];
                let service_point = match (station.stand.get(place), &door) {
                    (Some(point), _) => *point,
                    (None, Some(door)) => self.beside_door(stand, door)?,
                    (None, None) => self.standing_point(stand, rect, part)?,
                };
                let (back, front) = ends(rect, stand.front.out);
                let (a, b) = (
                    stand.front.point(back, part[0]),
                    stand.front.point(front, part[1]),
                );
                numbers.push(fixtures.len());
                fixtures.push(StaticFixture {
                    fixture_id: if count == 1 {
                        stand.id.clone()
                    } else {
                        format!("{} place {}", stand.id, place + 1)
                    },
                    archetype_id: stand.archetype.clone(),
                    bounds: boxed([a.x.min(b.x), a.y.min(b.y), a.x.max(b.x), a.y.max(b.y)]),
                    station_kind: kinds(&stand.archetype).0,
                    service_point,
                    service_facing_rad: stand.front.faced_rad(),
                    capacity: 1,
                });
            }
            let door_id = door.map(|geometry| {
                let id = format!("{} door", stand.id);
                let spec = station.door.as_ref().expect("the door just hung");
                let [open, close] = slews(spec.kind);
                doors.push(ApplianceDoorSpec {
                    door_id: id.clone(),
                    fixture_id: fixtures[numbers[0]].fixture_id.clone(),
                    kind: spec.kind,
                    geometry,
                    enclosure_temp_k: spec.inside_k,
                    enclosure_rh: spec.inside_rh,
                    discharge_coefficient: GOSNEY_OLAMA_CD,
                    curtain_transmission: spec.curtain,
                    open_slew_rate_per_s: open,
                    close_slew_rate_per_s: close,
                });
                id
            });
            places.insert(&stand.id, (numbers, door_id));
        }
        let mut tasks = Vec::with_capacity(jobs.len());
        for (job, &(person, place)) in jobs.iter().zip(&shares) {
            let (numbers, door) = &places[job.at.as_str()];
            let door = door.clone().filter(|_| job.opens_door);
            tasks.push(KitchenTaskNode {
                task_id: job.id.clone(),
                dish_id: job.dish.clone(),
                assigned_cook: person,
                station_fixture_id: fixtures[numbers[place]].fixture_id.clone(),
                door_open_fraction: if door.is_some() { 1.0 } else { 0.0 },
                door_id: door,
                rack_id: job.rack,
                carrying_mass_kg: job.carries_kg,
                work_height_m: job.height_m,
                process_duration_s: job.takes_s,
                unattended_s: job.rests_s,
                release_time_s: job.from_s,
                predecessors: job.after.clone(),
                priority: job.priority,
                is_dock_out: job.leaves,
                meals_served: job.meals,
            });
        }
        // People start where their first job is, beside each other when they share it.
        let mut cooks: Vec<CookSpec> = Vec::with_capacity(people.len());
        for (at, person) in people.iter().enumerate() {
            let first = (0..jobs.len())
                .filter(|&job| shares[job].0 == at)
                .min_by(|&a, &b| jobs[a].from_s.total_cmp(&jobs[b].from_s).then(a.cmp(&b)))
                .and_then(|job| {
                    fixtures
                        .iter()
                        .find(|f| f.fixture_id == tasks[job].station_fixture_id)
                });
            let start = match (person.at, first) {
                (Some(at), _) => at,
                (None, Some(station)) => self.free_near(station.service_point, &cooks)?,
                (None, None) => {
                    self.free_near(Vec2::new(0.5 * self.room[0], 0.5 * self.room[1]), &cooks)?
                }
            };
            let facing = person
                .facing_rad
                .or(first.map(|station| station.service_facing_rad))
                .unwrap_or(0.0);
            let mut cook = CookSpec::standard(&person.id, &person.role, start, facing);
            cook.max_speed_m_s = person.walks_m_s.unwrap_or(speed);
            cooks.push(cook);
        }
        Ok(KitchenLayout {
            scenario_id: self.id.clone(),
            room_width_m: self.room[0],
            room_depth_m: self.room[1],
            ceiling_height_m: self.ceiling_m,
            ambient_temp_k: self.air[0],
            ambient_rh: self.air[1],
            barometric_pressure_pa: self.air[2],
            fixtures,
            doors,
            cooks,
            racks: self.racks.clone(),
            tasks,
        })
    }

    /// How many can work at once at each station that has work: as many as the file says, or as many
    /// of those who have work there as its front has room for.
    fn room_at<'a>(
        &self,
        jobs: &'a [Job],
        people: &[Person],
    ) -> Result<BTreeMap<&'a str, usize>, String> {
        let mut room = BTreeMap::new();
        for job in jobs {
            if room.contains_key(job.at.as_str()) {
                continue;
            }
            let stand = self.stands.iter().find(|s| s.id == job.at).ok_or_else(|| {
                format!(
                    "the menu sends work to {:?}, which is not a fixture of this kitchen; name its \
                     fixture under \"fixtures\" of that station in the routes file",
                    job.at
                )
            })?;
            let (left, right) = ends(self.worked_rect(stand)?, stand.front.along);
            let fits = ((right - left) / FRONT_EACH_M).floor() as usize;
            let places = match self.stations.get(&job.at) {
                Some(station) if !station.stand.is_empty() => station.stand.len(),
                Some(Station {
                    people: Some(places),
                    ..
                }) => *places,
                Some(Station { door: Some(_), .. }) => 1,
                _ => workers(&job.at, jobs, people).min(fits),
            };
            room.insert(job.at.as_str(), places.max(1));
        }
        Ok(room)
    }

    fn on_floor(&self) -> impl Iterator<Item = &Stand> {
        self.stands.iter().filter(|s| s.on_floor)
    }

    /// The part of a station that takes up floor: its own footprint, or for something that hangs or
    /// rests on a counter the part above that counter.
    fn worked_rect(&self, stand: &Stand) -> Result<Rect, String> {
        if stand.on_floor {
            return Ok(stand.rect);
        }
        let size = |r: &Rect| (r[2] - r[0]) * (r[3] - r[1]);
        self.on_floor()
            .filter_map(|under| common(stand.rect, under.rect))
            .max_by(|a, b| size(a).total_cmp(&size(b)))
            .ok_or_else(|| {
                format!(
                    "{} hangs over open floor, so nobody can work at it; let the work be done at the \
                     counter beneath it",
                    stand.id
                )
            })
    }

    /// Whether a person's body fits at a point, `clear` metres around its middle.
    fn fits(&self, point: Vec2, clear: f64) -> bool {
        circle_vs_room_walls_penetration(point, clear, self.room[0], self.room[1]) <= 0.0
            && self
                .on_floor()
                .all(|s| circle_vs_obb_penetration(point, clear, boxed(s.rect)) <= 0.0)
    }

    /// Where somebody stands who works at one part of a station's front.
    fn standing_point(&self, stand: &Stand, rect: Rect, part: [f64; 2]) -> Result<Vec2, String> {
        let front = stand.front;
        let own_edge = ends(rect, front.out).1;
        // What the station hangs over or rests on is between it and the person.
        let edge = self
            .on_floor()
            .filter(|under| common(rect, under.rect).is_some())
            .map(|under| ends(under.rect, front.out).1)
            .fold(own_edge, f64::max);
        let middle = 0.5 * (part[0] + part[1]);
        let steps = (0.5 * (part[1] - part[0]) / 0.05).floor() as i32;
        if edge - own_edge <= REACH_M {
            for step in 0..=steps {
                for side in [f64::from(step), -f64::from(step)] {
                    let point = front.point(edge + STANDS_M, middle + 0.05 * side);
                    if self.fits(point, CLEAR_M) {
                        return Ok(point);
                    }
                }
            }
        }
        Err(format!(
            "nobody can stand in front of {}: a person needs {:.2} m between it and the next thing. \
             Move it, or give {HERE}.stations.{}.stand_mm",
            stand.id,
            2.0 * CLEAR_M,
            stand.id
        ))
    }

    /// Where somebody stands who opens a station's door: beyond its free edge.
    fn beside_door(&self, stand: &Stand, door: &DoorGeometry) -> Result<Vec2, String> {
        let latch = Vec2::unit_from_angle(door.closed_angle_rad);
        for beyond in [BESIDE_DOOR_M, 0.33, 0.55, 0.70] {
            for out in [0.34, 0.45, 0.55] {
                let point = door
                    .hinge
                    .add(latch.scale(door.leaf_width_m + beyond))
                    .add(stand.front.out.scale(out));
                if self.fits(point, CLEAR_M) {
                    return Ok(point);
                }
            }
        }
        Err(format!(
            "nobody can stand beside the open door of {}; hinge it on the other side, or give \
             {HERE}.stations.{}.stand_mm",
            stand.id, stand.id
        ))
    }

    /// The nearest point where another person can stand at the start.
    fn free_near(&self, wanted: Vec2, others: &[CookSpec]) -> Result<Vec2, String> {
        let mut steps: Vec<(i32, i32)> = (-20..=20)
            .flat_map(|x| (-20..=20).map(move |y| (x, y)))
            .collect();
        steps.sort_by_key(|&(x, y)| (x * x + y * y, y, x));
        steps
            .into_iter()
            .map(|(x, y)| wanted.add(Vec2::new(0.1 * f64::from(x), 0.1 * f64::from(y))))
            .find(|&point| {
                self.fits(point, CLEAR_M)
                    && others.iter().all(|o| o.start_pos.distance_to(point) > 0.55)
                    && self
                        .racks
                        .iter()
                        .all(|r| r.start_pos.distance_to(point) > 0.70)
            })
            .ok_or_else(|| "the kitchen has no free floor for everybody to stand on".to_owned())
    }

    /// The conflicts by place, the longest first.
    fn spots(&self, layout: &KitchenLayout, events: &[SpatialConflictEvent]) -> Vec<Spot> {
        let station_of = |id: &str| id.split(" place ").next().unwrap_or(id).to_owned();
        let mut spots: Vec<Spot> = Vec::new();
        for event in events {
            let at = Vec2::new(
                f64::from(event.x_mm) / 1_000.0,
                f64::from(event.y_mm) / 1_000.0,
            );
            let (place, clear_m, what) = match event.kind {
                ConflictEventKind::AisleYield | ConflictEventKind::RackTurningYield => {
                    let (place, clear) = self.place_of(at);
                    let what = if event.kind == ConflictEventKind::AisleYield {
                        "somebody lets another pass"
                    } else {
                        "a rack waits for room to turn"
                    };
                    (place, clear, what)
                }
                ConflictEventKind::DoorSwingBlocked | ConflictEventKind::DoorHoldCongestion => {
                    let what = if event.kind == ConflictEventKind::DoorSwingBlocked {
                        "somebody stands where the door swings"
                    } else {
                        "somebody is in the way at the open door"
                    };
                    let fixture = layout
                        .doors
                        .iter()
                        .find(|d| d.door_id == event.actor_id)
                        .map_or(event.actor_id.as_str(), |d| d.fixture_id.as_str());
                    (format!("the door of {}", station_of(fixture)), None, what)
                }
                ConflictEventKind::StationQueueWait => (
                    format!("in front of {}", station_of(&event.blocker_id)),
                    None,
                    "the station is taken",
                ),
            };
            let seconds = event.duration_ms as f64 / 1_000.0;
            match spots
                .iter_mut()
                .find(|s| s.place == place && s.what == what)
            {
                Some(spot) => {
                    spot.times += 1;
                    spot.seconds += seconds;
                    if event.duration_ms > spot.longest_ms {
                        (spot.longest_ms, spot.at, spot.clear_m) = (event.duration_ms, at, clear_m);
                    }
                }
                None => spots.push(Spot {
                    place,
                    what,
                    clear_m,
                    times: 1,
                    seconds,
                    at,
                    longest_ms: event.duration_ms,
                }),
            }
        }
        spots.sort_by(|a, b| {
            b.seconds
                .total_cmp(&a.seconds)
                .then_with(|| a.place.cmp(&b.place))
                .then_with(|| a.what.cmp(b.what))
        });
        spots
    }

    /// The narrower of the two gaps around a point: what it is between, and how wide it is [m]. On
    /// open floor, what stands nearest.
    fn place_of(&self, at: Vec2) -> (String, Option<f64>) {
        let gap = |across: Vec2, walls: [&'static str; 2], room: f64| {
            let along = Vec2::new(across.y, across.x);
            let (here, beside) = (at.dot(across), at.dot(along));
            let mut low = (0.0, walls[0]);
            let mut high = (room, walls[1]);
            for stand in self.on_floor() {
                let (from, to) = ends(stand.rect, along);
                if beside < from || beside > to {
                    continue;
                }
                let (from, to) = ends(stand.rect, across);
                if 0.5 * (from + to) <= here && to > low.0 {
                    low = (to, stand.id.as_str());
                } else if 0.5 * (from + to) > here && from < high.0 {
                    high = (from, stand.id.as_str());
                }
            }
            (high.0 - low.0, low.1, high.1)
        };
        let x = gap(
            Vec2::new(1.0, 0.0),
            ["the west wall", "the east wall"],
            self.room[0],
        );
        let y = gap(
            Vec2::new(0.0, 1.0),
            ["the south wall", "the north wall"],
            self.room[1],
        );
        let (clear, a, b) = if x.0 <= y.0 { x } else { y };
        let away = |stand: &Stand| {
            let [x0, y0, x1, y1] = stand.rect;
            at.distance_to(Vec2::new(at.x.clamp(x0, x1), at.y.clamp(y0, y1)))
        };
        let nearest = self.on_floor().min_by(|a, b| away(a).total_cmp(&away(b)));
        match nearest {
            Some(stand) if clear > OPEN_FLOOR_M => {
                (format!("on the open floor near {}", stand.id), None)
            }
            _ => (format!("between {a} and {b}"), Some(clear.max(0.0))),
        }
    }

    /// The report of all runs.
    pub(super) fn report(&self, runs: &[Run], digest: &str) -> JsonValue {
        let point = |p: Vec2| {
            JsonValue::Array(vec![
                num((p.x * 1_000.0).round()),
                num((p.y * 1_000.0).round()),
            ])
        };
        let rows = runs.iter().map(|run| {
            let report = &run.outcome.report;
            let mut fields = vec![
                ("run", text(&run.says)),
                ("people", num(run.people as f64)),
                ("jobs", num(report.total_tasks as f64)),
                ("jobs_done", num(report.completed_tasks as f64)),
                ("last_job_done_s", num(round3(run.last_done_s))),
                ("walked_m", num(report.total_walk_distance_m.round())),
                ("in_the_way_times", num(run.times() as f64)),
                ("in_the_way_s", num(round3(run.seconds()))),
                (
                    "in_the_way_at",
                    JsonValue::Array(
                        run.spots
                            .iter()
                            .map(|s| {
                                object(vec![
                                    ("place", text(&s.place)),
                                    ("what", text(s.what)),
                                    (
                                        "clear_mm",
                                        s.clear_m.map_or(JsonValue::Null, |m| {
                                            num((m * 1_000.0).round())
                                        }),
                                    ),
                                    ("times", num(s.times as f64)),
                                    ("seconds", num(round3(s.seconds))),
                                    ("at_mm", point(s.at)),
                                ])
                            })
                            .collect(),
                    ),
                ),
                (
                    "no_room_for_all_at",
                    JsonValue::Array(
                        run.no_room
                            .iter()
                            .map(|(station, places, workers)| {
                                object(vec![
                                    ("station", text(station)),
                                    ("places", num(*places as f64)),
                                    ("workers", num(*workers as f64)),
                                ])
                            })
                            .collect(),
                    ),
                ),
                ("each_person", JsonValue::Array(run.each_person())),
            ];
            if let Some(tickets) = &run.tickets {
                let minutes = |of: &[f64], q: f64| {
                    percentile(of, q).map_or(JsonValue::Null, |s| num(round3(s / 60.0)))
                };
                fields.push((
                    "tickets",
                    object(vec![
                        ("done", num(tickets.times.len() as f64)),
                        ("open", num(tickets.open as f64)),
                        ("done_after_closing", num(tickets.after_closing as f64)),
                        ("p50_min", minutes(&tickets.times, 0.5)),
                        ("p90_min", minutes(&tickets.times, 0.9)),
                        (
                            "p50_without_walking_min",
                            minutes(&tickets.without_walking, 0.5),
                        ),
                        (
                            "p90_without_walking_min",
                            minutes(&tickets.without_walking, 0.9),
                        ),
                    ]),
                ));
            }
            object(fields)
        });
        let first = &runs[0].layout;
        object(vec![
            ("schema", text(CREW_SCHEMA)),
            ("authority", text(crate::kitchen_run::KITCHEN_RUN_AUTHORITY)),
            ("assembly_id", text(&self.id)),
            ("request_blake3", text(digest)),
            (
                "stands_at",
                JsonValue::Array(
                    first
                        .fixtures
                        .iter()
                        .filter(|f| {
                            first
                                .tasks
                                .iter()
                                .any(|t| t.station_fixture_id == f.fixture_id)
                        })
                        .map(|f| {
                            object(vec![
                                ("station", text(&f.fixture_id)),
                                ("at_mm", point(f.service_point)),
                            ])
                        })
                        .collect(),
                ),
            ),
            ("runs", JsonValue::Array(rows.collect())),
            (
                "assumed",
                strings(self.assumptions().iter().map(String::as_str)),
            ),
        ])
    }

    /// What the file did not say, and what the model leaves out.
    pub(super) fn assumptions(&self) -> Vec<String> {
        let mut said = self.assumed.clone();
        said.push(format!(
            "A person is a circle {:.2} m across and works with their middle {STANDS_M} m from \
             the edge of a station; people work side by side where the front has {FRONT_EACH_M} m for \
             each. {HERE}.stations changes both.",
            2.0 * DEFAULT_COOK_RADIUS_M
        ));
        said.push(format!(
            "Two people who meet in a narrow aisle turn sideways, {SIDE_ON_M:.2} m from middle to \
             middle, and pass each other at half pace. That takes {:.2} m between the counters; in a \
             narrower aisle, and with a rack, nobody passes.",
            2.0 * CLEAR_M + SIDE_ON_M
        ));
        if self.stations.values().any(|station| station.door.is_some()) {
            said.push(
                "A door stays open for as long as the work behind it takes; opens_door: false keeps \
                 it shut."
                    .to_owned(),
            );
        }
        if matches!(self.work, Work::Service { .. }) {
            said.push(
                "Who does what, and in which order, is as in kitchen-rush; no job starts sooner than \
                 there, and food passes from one station to the next without being carried. Work still \
                 open at closing time is finished."
                    .to_owned(),
            );
        }
        said.push(
            "Nobody has compared these waits with a filmed or timed kitchen: use them to compare \
             layouts and crews, not as a forecast."
                .to_owned(),
        );
        said
    }
}

/// Schema of the crew report.
const CREW_SCHEMA: &str = "frankensim.kitchen_crew.v1";

/// A door as it hangs in a station's front.
fn hung(stand: &Stand, rect: Rect, door: &Door) -> Result<DoorGeometry, String> {
    let (left, right) = ends(rect, stand.front.along);
    let middle = left + door.middle_m.unwrap_or(0.5 * (right - left));
    let half = 0.5 * door.leaf_m;
    if middle - half < left - 0.001 || middle + half > right + 0.001 {
        return Err(format!(
            "the door of {} ({:.0} mm) does not fit in its front ({:.0} mm) where middle_mm puts it",
            stand.id,
            door.leaf_m * 1_000.0,
            (right - left) * 1_000.0
        ));
    }
    let (hinge, latch) = if door.hinge_left {
        (middle - half, stand.front.along)
    } else {
        (middle + half, stand.front.along.scale(-1.0))
    };
    Ok(DoorGeometry {
        hinge: stand.front.point(ends(rect, stand.front.out).1, hinge),
        leaf_width_m: door.leaf_m,
        leaf_thickness_m: if door.kind == DoorKind::WalkInDoor {
            0.08
        } else {
            0.05
        },
        opening_height_m: door.height_m,
        closed_angle_rad: angle_of(latch),
        // The way that brings the leaf from the front out into the room.
        swing_sign: latch.cross(stand.front.out).signum(),
        max_swing_rad: door.swing_rad,
        sliding: false,
    })
}

fn tickets(service: &ServiceJobs, ends: &[Option<f64>]) -> Tickets {
    let mut last: BTreeMap<usize, Option<f64>> = BTreeMap::new();
    for (job, end) in service.jobs.iter().zip(ends) {
        let end = end.map(|end| end + job.rests_s);
        for &ticket in &job.tickets {
            last.entry(ticket)
                .and_modify(|so_far| {
                    *so_far = match (*so_far, end) {
                        (Some(a), Some(b)) => Some(a.max(b)),
                        _ => None,
                    }
                })
                .or_insert(end);
        }
    }
    let mut out = Tickets {
        open: 0,
        after_closing: 0,
        times: Vec::new(),
        without_walking: Vec::new(),
    };
    for &(ticket, arrival, done) in &service.tickets {
        let here = last
            .get(&ticket)
            .copied()
            .flatten()
            .filter(|_| done.is_some());
        match (here, done) {
            (Some(end), Some(done)) => {
                let end = end + service.starts_s;
                out.after_closing += usize::from(end > service.ends_s);
                out.times.push(end - arrival);
                out.without_walking.push(done - arrival);
            }
            _ => out.open += 1,
        }
    }
    sort_f64_asc(&mut out.times);
    sort_f64_asc(&mut out.without_walking);
    out
}

impl Run {
    pub(super) fn times(&self) -> usize {
        self.spots.iter().map(|s| s.times).sum()
    }

    pub(super) fn seconds(&self) -> f64 {
        self.spots.iter().fold(0.0, |all, s| all + s.seconds)
    }

    /// How each person spent the run.
    fn each_person(&self) -> Vec<JsonValue> {
        let mut spent = vec![[0.0_f64; 3]; self.layout.cooks.len()];
        for (task, m) in self
            .layout
            .tasks
            .iter()
            .zip(&self.outcome.report.task_metrics)
        {
            let person = &mut spent[task.assigned_cook];
            person[0] += m.process_s;
            person[1] += m.transit_s;
            person[2] += m.queue_wait_s + m.aisle_yield_s + m.door_conflict_s;
        }
        self.layout
            .cooks
            .iter()
            .zip(spent)
            .map(|(cook, [works, walks, waits])| {
                object(vec![
                    ("id", text(&cook.cook_id)),
                    ("role", text(&cook.role)),
                    ("walks_m_s", num(cook.max_speed_m_s)),
                    ("works_s", num(round3(works))),
                    ("walks_s", num(round3(walks))),
                    ("waits_s", num(round3(waits))),
                ])
            })
            .collect()
    }

    /// The run in one line.
    pub(super) fn line(&self) -> String {
        let report = &self.outcome.report;
        let mut line = format!(
            "{}: {} people, {} of {} jobs done, the last after {:.1} min; in each other's way {} times \
             for {:.0} s; {:.0} m walked",
            self.says,
            self.people,
            report.completed_tasks,
            report.total_tasks,
            self.last_done_s / 60.0,
            self.times(),
            self.seconds(),
            report.total_walk_distance_m
        );
        if let Some(tickets) = &self.tickets {
            let minutes = |of: &[f64]| {
                percentile(of, 0.9).map_or("none".to_owned(), |s| format!("{:.1}", s / 60.0))
            };
            let _ = write!(
                line,
                "; 9 of 10 tickets within {} min ({} if nobody had to walk), {} open",
                minutes(&tickets.times),
                minutes(&tickets.without_walking),
                tickets.open
            );
        }
        for (station, places, workers) in &self.no_room {
            let _ = write!(line, "; {station} has room for {places} of its {workers}");
        }
        let passable_m = 2.0 * CLEAR_M + SIDE_ON_M;
        let narrow = |spot: &&Spot| spot.clear_m.is_some_and(|clear_m| clear_m < passable_m);
        if report.completed_tasks < report.total_tasks {
            if let Some(spot) = self.spots.iter().find(narrow) {
                let _ = write!(
                    line,
                    "; stuck {}, {:.0} mm apart, where two people cannot pass",
                    spot.place,
                    1_000.0 * spot.clear_m.unwrap_or(0.0)
                );
            }
        }
        line
    }
}

#[cfg(test)]
mod tests;
