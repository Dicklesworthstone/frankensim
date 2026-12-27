//! Takeout and delivery: fried food out of the oil, through packing in the kitchen's air, into a
//! container (in an insulated bag or not) for the trip. For every item in every container the
//! command reports the centre temperature, the crust's water and its glass-transition margin by
//! the minute; when the centre stops being hot and when the crust stops being crisp; which
//! container keeps the item hot and crisp longest; and how far a driver gets in that time.
//!
//! The food is the porous food body of [`crate::kitchen_food`], one representative piece scaled
//! to the portion, fried at the oil's temperature and surface coefficient and then held in the
//! kitchen's still air while it is packed. The container's air and walls, and the bag's air and
//! walls, are lumped nodes stepped implicitly with the food. The walls' conductivity and heat
//! capacity come from their material cards at the walls' temperature, and their films from the
//! natural- and forced-convection cards the cooling model uses. The food's vapour fills the
//! container, leaves through its vents into the bag and through the bag's vents into the street,
//! and condenses where the air meets a wall below its dew point, giving that wall its latent heat.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs;
use std::path::Path;

use crate::json_read::{SmallMap, SmallSet};

use fs_blake3::hash_bytes;
use fs_convection::CorrelationId;
use fs_exec::Cx;
use fs_material::gas::{GasSpec, GasState};
use fs_porous::solver1d::saturation_vapor_pressure_water_pa;
use fs_qty::Temperature;
use fs_scenario::kitchen::{
    JsonValue, barometric_pressure_pa, parse_canonical_json, write_canonical_json,
};
use fs_thermochem::water::if97::If97SaturationPair;

use crate::kitchen_appliance::{SIGMA_W_M2_K4, basis_for, natural_h, with_cx};
use crate::kitchen_cooling::{Face, air_h, air_props};
use crate::kitchen_food::{
    Boundary, ClosureFamily, FoodBody, FoodCard, FoodGeometry, FoodSpec, FoodStep, R_VAPOR_J_KG_K,
    Surface, find_food_card,
};
use crate::kitchen_ops::str_in;
use crate::kitchen_run::{
    KITCHEN_RUN_AUTHORITY, field, num, num_in, obj_of, object, only_fields, read_bounded_utf8,
    round3, strings, text,
};
use crate::{
    CommandOutput, Diagnostic, OutputMode, RESULT_SCHEMA, escape_text, exit, push_json_string,
    refusal,
};

/// Usage line.
const KITCHEN_DELIVERY_USAGE: &str =
    "frankensim [--json] kitchen-delivery <request.json> <out_dir>";
/// The report written into the output directory.
pub const KITCHEN_DELIVERY_FILE: &str = "kitchen_delivery.json";
/// Schema of the request.
pub const KITCHEN_DELIVERY_REQUEST_SCHEMA: &str = "frankensim-kitchen-delivery-request-v1";
/// Schema of the report.
pub const KITCHEN_DELIVERY_SCHEMA: &str = "frankensim-kitchen-delivery-v1";
/// Kitchengrade family the results belong to.
const DELIVERY_FAMILY: &str = "insulated-carrier-crispness-v2";
/// Seed of the deterministic execution context.
const SEED: u64 = 15;
/// Cells across the food body's half-thickness or radius.
const N_CELLS: usize = 16;
/// Thermal emissivity of a moist food surface.
const FOOD_EMISSIVITY: f64 = 0.95;
/// Triple point of water [K].
const TRIPLE_K: f64 = 273.16;
/// The material-card format the wall reader takes.
const SOURCE_HEADER: &str = "frankensim.matdb-source.v1";

/// What the model takes as given; printed with every report.
pub const ASSUMPTIONS: [&str; 10] = [
    "One representative piece stands for the portion: every piece sees the container's air and \
     walls as a lone piece would, so a tight pile, whose inner pieces see one another instead, \
     cools and dries more slowly than reported.",
    "The crust is the food body's outer cell. It is crisp while the Gordon-Taylor glass \
     transition at its water content (the card's, or the starch-crust default where the card \
     gives none) lies above its temperature, and soggy once water has brought the transition \
     below it.",
    "Hot is judged at the centre (the food body's first cell), the last part of the piece to \
     cool.",
    "Frying is immersion at the oil's temperature with the given surface coefficient for the \
     whole fry; the oil's own recovery is kitchen-run's fryer, not this.",
    "Packing holds the food in the kitchen's still air. The lid closes at the end of packing and \
     the order goes straight out into the outside air at the trip's air speed; container and bag \
     start at the kitchen's temperature.",
    "The container's air, its walls, the bag's air and the bag's walls are one node each. A wall \
     conducts through half its thickness to each face, at its card's conductivity and heat \
     capacity at its temperature, held at the card's last measured value beyond the card's \
     range.",
    "The food radiates to the container's walls as a small body in a large enclosure \
     (emissivity 0.95); a container in a bag radiates to the bag's air temperature, and the \
     outermost wall to the outside air's.",
    "Air changes through vents and seams carry the container's air and vapour into the bag (or \
     the street) and the bag's into the street. Vapour above saturation at a wall's temperature \
     condenses there and stays there, giving the wall its latent heat.",
    "Inside films are natural convection on the walls' height (Churchill-Chu); outside films \
     combine it with forced flow along the length at the trip's air speed (bag outside, or a \
     bare container).",
    "The delivery radius is the drive speed times the minutes the item stays both hot and crisp \
     after packing and the handover at the door, one way.",
];

// ---------------------------------------------------------------------------------------------
// Wall material cards
// ---------------------------------------------------------------------------------------------

/// A property of a wall card: a constant, or a curve in temperature [K] read linearly between its
/// points and held at its end values beyond them.
#[derive(Debug, Clone, PartialEq)]
enum Law {
    Constant(f64),
    Curve(Vec<(f64, f64)>),
}

impl Law {
    /// The value at `t_k`, and whether `t_k` lies beyond the curve's points.
    fn at(&self, t_k: f64) -> (f64, bool) {
        match self {
            Self::Constant(v) => (*v, false),
            Self::Curve(p) => {
                let (first, last) = (p[0], p[p.len() - 1]);
                if t_k <= first.0 {
                    return (first.1, t_k < first.0);
                }
                if t_k >= last.0 {
                    return (last.1, t_k > last.0);
                }
                let i = p.partition_point(|q| q.0 <= t_k);
                let (a, b) = (p[i - 1], p[i]);
                (a.1 + (b.1 - a.1) * (t_k - a.0) / (b.0 - a.0), false)
            }
        }
    }
}

/// The thermal properties of a wall material read from its seed card.
#[derive(Debug, Clone, PartialEq)]
struct WallCard {
    id: String,
    /// Thermal conductivity [W/(m K)].
    conductivity: Law,
    /// Volumetric heat capacity [J/(m^3 K)]; or density [kg/m^3] with the specific heat
    /// [J/(kg K)] that multiplies it.
    capacity: (Law, Option<Law>),
}

impl WallCard {
    /// Conductivity [W/(m K)] and volumetric heat capacity [J/(m^3 K)] at `t_k`, and whether
    /// either was held at the end of its card's range.
    fn at(&self, t_k: f64) -> (f64, f64, bool) {
        let (k, held_k) = self.conductivity.at(t_k);
        let (c, held_c) = self.capacity.0.at(t_k);
        let (m, held_m) = self.capacity.1.as_ref().map_or((1.0, false), |l| l.at(t_k));
        (k, c * m, held_k || held_c || held_m)
    }

    /// Read the `scalar` rows and the linear `curve` rows in temperature of a
    /// `frankensim.matdb-source.v1` card.
    fn parse(id: &str, source: &str) -> Result<Self, String> {
        let mut lines = source.lines();
        let head = lines.next().unwrap_or_default().trim();
        if head != SOURCE_HEADER {
            return Err(format!(
                "material card {id} is `{head}`; kitchen-delivery reads {SOURCE_HEADER} scalar \
                 and curve rows"
            ));
        }
        let number = |name: &str, s: &str| {
            s.parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or_else(|| format!("material card {id}: {name} has `{s}`, not a number"))
        };
        let mut laws: SmallMap<String, (Law, String)> = SmallMap::new();
        for line in lines {
            let c: Vec<&str> = line.split('\t').collect();
            match c.as_slice() {
                ["scalar", _, _, name, value, unit, ..] => {
                    let v = number(name, value)?;
                    laws.entry((*name).to_owned())
                        .or_insert((Law::Constant(v), (*unit).to_owned()));
                }
                [
                    "curve",
                    _,
                    _,
                    name,
                    "temperature",
                    "K",
                    unit,
                    points,
                    "linear",
                    ..,
                ] => {
                    let p = points
                        .split(',')
                        .map(|pair| {
                            let (t, v) = pair.split_once(':').ok_or_else(|| {
                                format!("material card {id}: {name} point `{pair}`")
                            })?;
                            Ok((number(name, t)?, number(name, v)?))
                        })
                        .collect::<Result<Vec<_>, String>>()?;
                    if p.len() < 2 || p.windows(2).any(|w| w[1].0 <= w[0].0) {
                        return Err(format!(
                            "material card {id}: {name} needs two or more points in rising \
                             temperature"
                        ));
                    }
                    laws.entry((*name).to_owned())
                        .or_insert((Law::Curve(p), (*unit).to_owned()));
                }
                _ => {}
            }
        }
        let pick = |names: &[&str], unit: &str| -> Result<Option<Law>, String> {
            match names.iter().find_map(|n| laws.get(*n).map(|l| (*n, l))) {
                None => Ok(None),
                Some((n, (_, u))) if u != unit => {
                    Err(format!("material card {id}: {n} is in {u}, not {unit}"))
                }
                Some((n, (law, _))) => {
                    let positive = match law {
                        Law::Constant(v) => *v > 0.0,
                        Law::Curve(p) => p.iter().all(|q| q.1 > 0.0),
                    };
                    if positive {
                        Ok(Some(law.clone()))
                    } else {
                        Err(format!("material card {id}: {n} must be positive"))
                    }
                }
            }
        };
        let conductivity = pick(&["local_conductivity", "thermal_conductivity"], "W/m/K")?
            .ok_or_else(|| {
                format!("material card {id} gives no thermal conductivity in temperature")
            })?;
        let capacity = if let Some(c) = pick(&["volumetric_capacity"], "J/m3/K")? {
            (c, None)
        } else {
            let rho = pick(&["density", "normalization_density"], "kg/m3")?.ok_or_else(|| {
                format!("material card {id} gives neither a volumetric heat capacity nor a density")
            })?;
            let cp = pick(&["specific_heat", "specific_heat_capacity"], "J/kg/K")?
                .ok_or_else(|| format!("material card {id} gives no specific heat"))?;
            (rho, Some(cp))
        };
        Ok(Self {
            id: id.to_owned(),
            conductivity,
            capacity,
        })
    }
}

// The delivery example travels with the three measured wall laws it names. Keep the
// source bytes, units and temperature limits together, just as for the food cards.
// These are FSRI measurements. See the three manifests and data/matdb/SOURCES.tsv
// for the citations and the "not-established" source licence status.
macro_rules! delivery_walls {
    ($($id:literal),* $(,)?) => {
        &[$((
            $id,
            include_str!(concat!("../../../data/matdb/seed-v1/", $id, "/properties.tsv")),
        )),*]
    };
}

const DELIVERY_WALLS: &[(&str, &str)] = delivery_walls![
    "fsri-pe-foam-pipe-unconditioned-2022",
    "fsri-pp-unconditioned-2021",
    "fsri-xps-board-unconditioned-2022",
];

/// Look above the request and working directory first. A broken local card
/// must report its error even when a copy of that material ships with the CLI.
fn find_wall_card(starts: &[&Path], id: &str) -> Result<WallCard, String> {
    if id.is_empty()
        || !id
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
    {
        return Err(format!(
            "material card id `{id}` must be lowercase letters, digits and hyphens"
        ));
    }
    for start in starts {
        for d in start.ancestors() {
            let path = d.join("data/matdb/seed-v1").join(id).join("properties.tsv");
            match fs::metadata(&path) {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(e) => return Err(format!("cannot read `{}`: {e}", path.display())),
                Ok(meta) if !meta.is_file() => {
                    return Err(format!("`{}` is not a regular card file", path.display()));
                }
                Ok(_) => {}
            }
            let source = fs::read_to_string(&path)
                .map_err(|e| format!("cannot read `{}`: {e}", path.display()))?;
            return WallCard::parse(id, &source);
        }
    }
    if let Some((_, source)) = DELIVERY_WALLS.iter().find(|(key, _)| *key == id) {
        return WallCard::parse(id, source);
    }
    Err(format!(
        "no data/matdb/seed-v1/{id}/properties.tsv above the request or working directory, \
         and this build has no wall card `{id}`"
    ))
}

// ---------------------------------------------------------------------------------------------
// The request
// ---------------------------------------------------------------------------------------------

/// Kitchen, street and trip.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Site {
    p_pa: f64,
    kitchen_k: f64,
    kitchen_rh: f64,
    outside_k: f64,
    outside_rh: f64,
    /// Air speed past the bag (or a bare container) on the trip [m/s].
    trip_air_m_s: f64,
    pack_s: f64,
    handover_s: f64,
    drive_m_s: f64,
    horizon_s: f64,
    step_s: f64,
    /// The centre is hot at or above this [K].
    hot_k: f64,
}

/// The shape of one piece of food: a long cylinder, or a flat slab whose two faces see the same
/// surroundings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Piece {
    pub(crate) geometry: FoodGeometry,
    /// Width and length of a slab [m] (its perimeter for the plate film).
    pub(crate) slab_face_m: Option<[f64; 2]>,
    pub(crate) volume_m3: f64,
}

impl Piece {
    /// `shape` (`cylinder` or `slab`) and `size_mm` (`[diameter, length]` or `[thickness,
    /// width, length]`) of object `m` at `p`.
    pub(crate) fn parse(m: &BTreeMap<String, JsonValue>, p: &str) -> Result<Self, String> {
        let size: Vec<f64> = numbers_in(m, "size_mm", p, 0.5, 500.0)?
            .into_iter()
            .map(|x| x / 1_000.0)
            .collect();
        match (str_in(m, "shape", p)?, size.as_slice()) {
            ("cylinder", &[d, len]) => Ok(Self {
                geometry: FoodGeometry::Cylinder {
                    radius_m: 0.5 * d,
                    length_m: len,
                },
                slab_face_m: None,
                volume_m3: std::f64::consts::PI * 0.25 * d * d * len,
            }),
            ("slab", &[t, w, len]) => Ok(Self {
                geometry: FoodGeometry::Slab {
                    thickness_m: t,
                    area_m2: w * len,
                    both_faces: true,
                },
                slab_face_m: Some([w, len]),
                volume_m3: t * w * len,
            }),
            ("cylinder", _) => Err(format!("{p}.size_mm of a cylinder is [diameter, length]")),
            ("slab", _) => Err(format!(
                "{p}.size_mm of a slab is [thickness, width, length]"
            )),
            (other, _) => Err(format!("{p}.shape {other:?} is not cylinder or slab")),
        }
    }

    /// Natural-convection film [W/(m^2 K)] of the piece at `surface_k` in still air at `air_k`:
    /// a long horizontal cylinder (Churchill-Chu), or a flat slab as the mean of its upper and
    /// lower faces.
    ///
    /// # Errors
    /// A correlation or the air model refuses the state.
    pub(crate) fn natural_h(&self, surface_k: f64, air_k: f64, p_pa: f64) -> Result<f64, String> {
        match (self.geometry, self.slab_face_m) {
            (FoodGeometry::Slab { area_m2, .. }, Some([w, l])) => {
                let face = |up| Face {
                    area_m2,
                    perimeter_m: 2.0 * (w + l),
                    flow_length_m: l,
                    up,
                    emissivity: 0.0,
                    wall_height_m: None,
                };
                Ok(0.5
                    * (air_h(face(true), surface_k, air_k, 0.0, p_pa)?
                        + air_h(face(false), surface_k, air_k, 0.0, p_pa)?))
            }
            (FoodGeometry::Cylinder { radius_m, .. }, _) => {
                let (k, pr, _, buoyancy) = air_props(0.5 * (surface_k + air_k), p_pa)?;
                let d = 2.0 * radius_m;
                let ra = buoyancy * (surface_k - air_k).abs() * d.powi(3);
                Ok(natural_h(
                    &[CorrelationId::ChurchillChuHorizontalCylinder],
                    ra,
                    pr,
                    k,
                    d,
                )?
                .unwrap_or(k / d))
            }
            _ => Err("a piece is a cylinder or a slab".to_owned()),
        }
    }
}

/// A fried item.
#[derive(Debug, Clone, PartialEq)]
struct Item {
    id: String,
    card_id: String,
    spec: FoodSpec,
    piece: Piece,
    piece_kg: f64,
    portion_kg: f64,
    rho_kg_m3: f64,
    start_k: f64,
    oil_k: f64,
    oil_h_w_m2_k: f64,
    fry_s: f64,
}

/// A wall: its card, thickness [m] and the emissivity of its outer face.
#[derive(Debug, Clone, PartialEq)]
struct Wall {
    card: WallCard,
    thickness_m: f64,
    emissivity: f64,
}

/// A closed box: interior width, length and height [m], its walls and its air changes per hour.
#[derive(Debug, Clone, PartialEq)]
struct Shell {
    interior_m: [f64; 3],
    wall: Wall,
    exchanges_per_h: f64,
}

fn box_area_m2([w, l, h]: [f64; 3]) -> f64 {
    2.0 * (w * l + w * h + l * h)
}

impl Shell {
    fn outer_m(&self) -> [f64; 3] {
        self.interior_m.map(|x| x + 2.0 * self.wall.thickness_m)
    }

    fn inner_volume_m3(&self) -> f64 {
        self.interior_m.iter().product()
    }

    fn outer_volume_m3(&self) -> f64 {
        self.outer_m().iter().product()
    }

    /// A face of all four walls, floor and top of a box of `dims` as one vertical wall of the
    /// box's height, for the walls' natural- and forced-convection film.
    fn face(dims: [f64; 3], emissivity: f64) -> Face {
        let [w, l, h] = dims;
        Face {
            area_m2: box_area_m2(dims),
            perimeter_m: 2.0 * (w + l),
            flow_length_m: l,
            up: true,
            emissivity,
            wall_height_m: Some(h),
        }
    }

    /// The wall's heat capacity [J/K], its conductances [W/K] from the wall node to the air inside
    /// at `in_air_k` and to the air outside at `out_air_k` moving at `speed_m_s`, and whether the
    /// card was read beyond its range.
    fn wall_node(
        &self,
        wall_k: f64,
        in_air_k: f64,
        out_air_k: f64,
        speed_m_s: f64,
        p_pa: f64,
    ) -> Result<(f64, f64, f64, bool), String> {
        let (k, rho_c, held) = self.wall.card.at(wall_k);
        let half_r = 0.5 * self.wall.thickness_m / k;
        let h_in = air_h(
            Self::face(self.interior_m, 0.0),
            wall_k,
            in_air_k,
            0.0,
            p_pa,
        )?;
        let h_out = air_h(
            Self::face(self.outer_m(), self.wall.emissivity),
            wall_k,
            out_air_k,
            speed_m_s,
            p_pa,
        )?;
        let g_in = box_area_m2(self.interior_m) / (1.0 / h_in + half_r);
        let g_out = box_area_m2(self.outer_m()) / (1.0 / h_out + half_r);
        let c = rho_c * (self.outer_volume_m3() - self.inner_volume_m3());
        Ok((c, g_in, g_out, held))
    }
}

/// A container, in a bag or not.
#[derive(Debug, Clone, PartialEq)]
struct Container {
    id: String,
    shell: Shell,
    bag: Option<Shell>,
}

#[derive(Debug, Clone, PartialEq)]
struct Request {
    site: Site,
    items: Vec<Item>,
    containers: Vec<Container>,
}

fn c_to_k(c: f64) -> f64 {
    c + 273.15
}

fn id_in(
    m: &BTreeMap<String, JsonValue>,
    p: &str,
    seen: &mut SmallSet<String>,
) -> Result<String, String> {
    let id = str_in(m, "id", p)?;
    if id.is_empty()
        || id.len() > 64
        || !id
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_')
    {
        return Err(format!("{p}.id must be 1-64 letters, digits, '-' and '_'"));
    }
    if !seen.insert(id.to_owned()) {
        return Err(format!("{p}.id {id:?} is used twice"));
    }
    Ok(id.to_owned())
}

fn numbers_in(
    m: &BTreeMap<String, JsonValue>,
    key: &str,
    p: &str,
    lo: f64,
    hi: f64,
) -> Result<Vec<f64>, String> {
    match field(m, key) {
        Some(JsonValue::Array(a)) => a
            .iter()
            .map(|v| match v {
                JsonValue::Number(x) if (lo..=hi).contains(x) => Ok(*x),
                _ => Err(format!("{p}.{key} entries must be numbers in [{lo}, {hi}]")),
            })
            .collect(),
        Some(_) => Err(format!("{p}.{key} must be an array")),
        None => Err(format!("{p}.{key} is required")),
    }
}

fn array_of<'a>(
    m: &'a BTreeMap<String, JsonValue>,
    key: &str,
    max: usize,
) -> Result<&'a [JsonValue], String> {
    match field(m, key) {
        Some(JsonValue::Array(a)) if !a.is_empty() && a.len() <= max => Ok(a),
        Some(_) => Err(format!("{key} must be an array of 1 to {max} entries")),
        None => Err(format!("{key} is required")),
    }
}

fn parse_shell(v: &JsonValue, p: &str, starts: &[&Path]) -> Result<Shell, String> {
    let m = obj_of(v, p)?;
    // Inside `bag` there is no second bag and no name.
    let own = ["interior_cm", "wall", "exchanges_per_h", "id", "bag"];
    let names = if p.ends_with(".bag") {
        &own[..3]
    } else {
        &own[..]
    };
    only_fields(m, p, names)?;
    let d = numbers_in(m, "interior_cm", p, 1.0, 200.0)?;
    let [w, l, h] = d[..] else {
        return Err(format!("{p}.interior_cm must be [width, length, height]"));
    };
    let wp = format!("{p}.wall");
    let wm = obj_of(
        field(m, "wall").ok_or_else(|| format!("{wp} is required"))?,
        &wp,
    )?;
    only_fields(wm, &wp, &["card", "thickness_mm", "emissivity"])?;
    let card =
        find_wall_card(starts, str_in(wm, "card", &wp)?).map_err(|e| format!("{wp}: {e}"))?;
    Ok(Shell {
        interior_m: [w, l, h].map(|x| x / 100.0),
        wall: Wall {
            card,
            thickness_m: num_in(wm, "thickness_mm", &wp, 0.01, 100.0)? / 1_000.0,
            emissivity: num_in(wm, "emissivity", &wp, 0.01, 1.0)?,
        },
        exchanges_per_h: num_in(m, "exchanges_per_h", p, 0.0, 3_600.0)?,
    })
}

fn parse_item(
    v: &JsonValue,
    p: &str,
    starts: &[&Path],
    seen: &mut SmallSet<String>,
) -> Result<Item, String> {
    let m = obj_of(v, p)?;
    only_fields(
        m,
        p,
        &[
            "id",
            "card",
            "family",
            "shape",
            "size_mm",
            "portion_kg",
            "start_c",
            "fry",
        ],
    )?;
    let id = id_in(m, p, seen)?;
    let card_id = str_in(m, "card", p)?;
    let (_, source) = find_food_card(starts[0], card_id)
        .or_else(|e| starts.get(1).map_or(Err(e), |s| find_food_card(s, card_id)))
        .map_err(|e| format!("{p}: {e}"))?;
    let card = FoodCard::parse(card_id, &source).map_err(|e| format!("{p}: {e}"))?;
    let rho_kg_m3 = card
        .get("proximate", "rho_ref_20c")
        .map_err(|e| format!("{p}: {e}"))?;
    let family = ClosureFamily::parse(str_in(m, "family", p)?).map_err(|e| format!("{p}: {e}"))?;
    let piece = Piece::parse(m, p)?;
    let fp = format!("{p}.fry");
    let fm = obj_of(
        field(m, "fry").ok_or_else(|| format!("{fp} is required"))?,
        &fp,
    )?;
    only_fields(fm, &fp, &["oil_c", "h_w_m2_k", "min"])?;
    let portion_kg = num_in(m, "portion_kg", p, 0.005, 10.0)?;
    let piece_kg = rho_kg_m3 * piece.volume_m3;
    if piece_kg > portion_kg {
        return Err(format!(
            "{p}: one piece weighs {:.0} g, more than the {:.0} g portion",
            piece_kg * 1e3,
            portion_kg * 1e3
        ));
    }
    Ok(Item {
        id,
        card_id: card_id.to_owned(),
        spec: FoodSpec {
            card,
            family,
            geometry: piece.geometry,
            n_cells: N_CELLS,
        },
        piece,
        piece_kg,
        portion_kg,
        rho_kg_m3,
        start_k: c_to_k(num_in(m, "start_c", p, -40.0, 80.0)?),
        oil_k: c_to_k(num_in(fm, "oil_c", &fp, 100.0, 220.0)?),
        oil_h_w_m2_k: num_in(fm, "h_w_m2_k", &fp, 50.0, 2_000.0)?,
        fry_s: 60.0 * num_in(fm, "min", &fp, 0.1, 30.0)?,
    })
}

/// Parse a delivery request; cards are looked for above `request_dir`, then above the working
/// directory.
fn parse_request(source: &str, request_dir: &Path) -> Result<Request, String> {
    let v = parse_canonical_json(source).map_err(|e| format!("request: {e}"))?;
    let m = obj_of(&v, "request")?;
    let schema = str_in(m, "schema", "request")?;
    if schema != KITCHEN_DELIVERY_REQUEST_SCHEMA {
        return Err(format!(
            "request.schema {schema:?} is not {KITCHEN_DELIVERY_REQUEST_SCHEMA}"
        ));
    }
    only_fields(
        m,
        "request",
        &["schema", "site", "trip", "items", "containers"],
    )?;
    let cwd = std::env::current_dir().unwrap_or_default();
    let starts = [request_dir, cwd.as_path()];
    let sm = obj_of(field(m, "site").ok_or("site is required")?, "site")?;
    let tm = obj_of(field(m, "trip").ok_or("trip is required")?, "trip")?;
    only_fields(
        sm,
        "site",
        &[
            "elevation_m",
            "kitchen_c",
            "kitchen_rh",
            "outside_c",
            "outside_rh",
            "trip_air_m_s",
        ],
    )?;
    only_fields(
        tm,
        "trip",
        &[
            "pack_min",
            "handover_min",
            "drive_km_h",
            "horizon_min",
            "step_s",
            "hot_until_c",
        ],
    )?;
    let elevation_m = num_in(sm, "elevation_m", "site", -500.0, 6_000.0)?;
    let p_pa = barometric_pressure_pa(elevation_m).map_err(|e| format!("site.elevation_m: {e}"))?;
    let step_s = num_in(tm, "step_s", "trip", 0.25, 10.0)?;
    let site = Site {
        p_pa,
        kitchen_k: c_to_k(num_in(sm, "kitchen_c", "site", 5.0, 45.0)?),
        kitchen_rh: num_in(sm, "kitchen_rh", "site", 0.0, 1.0)?,
        outside_k: c_to_k(num_in(sm, "outside_c", "site", -30.0, 50.0)?),
        outside_rh: num_in(sm, "outside_rh", "site", 0.0, 1.0)?,
        trip_air_m_s: num_in(sm, "trip_air_m_s", "site", 0.0, 30.0)?,
        pack_s: 60.0 * num_in(tm, "pack_min", "trip", 0.0, 30.0)?,
        handover_s: 60.0 * num_in(tm, "handover_min", "trip", 0.0, 30.0)?,
        drive_m_s: num_in(tm, "drive_km_h", "trip", 1.0, 120.0)? / 3.6,
        horizon_s: 60.0 * num_in(tm, "horizon_min", "trip", 5.0, 240.0)?.round(),
        step_s,
        hot_k: c_to_k(num_in(tm, "hot_until_c", "trip", 30.0, 95.0)?),
    };
    if site.pack_s >= site.horizon_s {
        return Err("trip.pack_min must end before trip.horizon_min".to_owned());
    }
    let mut seen = SmallSet::new();
    let items = array_of(m, "items", 16)?
        .iter()
        .enumerate()
        .map(|(i, v)| parse_item(v, &format!("items[{i}]"), &starts, &mut seen))
        .collect::<Result<Vec<_>, _>>()?;
    let mut seen = SmallSet::new();
    let containers = array_of(m, "containers", 16)?
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let p = format!("containers[{i}]");
            let cm = obj_of(v, &p)?;
            let id = id_in(cm, &p, &mut seen)?;
            let shell = parse_shell(v, &p, &starts)?;
            let bag = field(cm, "bag")
                .map(|b| parse_shell(b, &format!("{p}.bag"), &starts))
                .transpose()?;
            if let Some(b) = &bag {
                let outer = shell.outer_m();
                if b.inner_volume_m3() <= shell.outer_volume_m3()
                    || (0..3).any(|k| b.interior_m[k] < outer[k])
                {
                    return Err(format!("{p}: the container does not fit in its bag"));
                }
            }
            Ok(Container { id, shell, bag })
        })
        .collect::<Result<Vec<_>, String>>()?;
    for c in &containers {
        for it in &items {
            if it.portion_kg / it.rho_kg_m3 >= 0.9 * c.shell.inner_volume_m3() {
                return Err(format!(
                    "a portion of {} does not fit in container {}",
                    it.id, c.id
                ));
            }
        }
    }
    Ok(Request {
        site,
        items,
        containers,
    })
}

// ---------------------------------------------------------------------------------------------
// Physics
// ---------------------------------------------------------------------------------------------

/// Natural-convection film [W/(m^2 K)] of `item`'s piece at `surface_k` in still air at `air_k`.
fn piece_h(item: &Item, surface_k: f64, air_k: f64, p_pa: f64) -> Result<f64, String> {
    item.piece
        .natural_h(surface_k, air_k, p_pa)
        .map_err(|e| format!("item {}: {e}", item.id))
}

/// Linearized radiative coefficient [W/(m^2 K)] of the food's surface at `surface_k` to
/// surroundings at `around_k`.
pub(crate) fn food_rad_h(surface_k: f64, around_k: f64) -> f64 {
    FOOD_EMISSIVITY
        * SIGMA_W_M2_K4
        * (surface_k.powi(2) + around_k.powi(2))
        * (surface_k + around_k)
}

/// Volumetric heat capacity of dry air [J/(m^3 K)] at `t_k` (US Standard Atmosphere 1976).
fn air_rho_cp(t_k: f64, p_pa: f64) -> Result<f64, String> {
    let a = GasState::try_new(&GasSpec::dry_air_ussa1976(), t_k, p_pa)
        .map_err(|e| format!("USSA 1976 dry air at {t_k} K: {e:?}"))?;
    Ok(a.density * a.specific_heat_cp)
}

/// Heat released by condensing a kilogram of vapour at `t_k` [J/kg] (IF97).
fn latent_j_kg(t_k: f64) -> Result<f64, String> {
    let sat = If97SaturationPair::at_temperature(Temperature::new(t_k.max(TRIPLE_K)))
        .map_err(|e| format!("IF97 saturation at {t_k} K: {e:?}"))?;
    Ok(sat.vapor().specific_enthalpy().value() - sat.liquid().specific_enthalpy().value())
}

/// Vapour [kg] in `volume_m3` of air at `air_k` whose vapour pressure is `rh` of saturation at
/// `sat_k`.
fn vapour_kg(rh: f64, sat_k: f64, air_k: f64, volume_m3: f64) -> f64 {
    rh * saturation_vapor_pressure_water_pa(sat_k) * volume_m3 / (R_VAPOR_J_KG_K * air_k)
}

/// One implicit step of lumped nodes: capacities `c` [J/K] at temperatures `t` [K] with sources
/// `q` [W], `links` `(i, j, g)` [W/K] between nodes and `out` `(i, g)` [W/K] to surroundings at
/// `t_out`. Returns the new temperatures and the step's energy residual over the energy moved.
fn implicit_step(
    c: &[f64],
    t: &[f64],
    q: &[f64],
    links: &[(usize, usize, f64)],
    out: &[(usize, f64)],
    t_out: f64,
    dt: f64,
) -> (Vec<f64>, f64) {
    let n = c.len();
    let mut a = vec![vec![0.0; n]; n];
    let mut b = vec![0.0; n];
    for i in 0..n {
        a[i][i] = c[i] / dt;
        b[i] = c[i] * t[i] / dt + q[i];
    }
    for &(i, j, g) in links {
        a[i][i] += g;
        a[j][j] += g;
        a[i][j] -= g;
        a[j][i] -= g;
    }
    for &(i, g) in out {
        a[i][i] += g;
        b[i] += g * t_out;
    }
    // Gaussian elimination with partial pivoting; the matrix is diagonally dominant.
    for k in 0..n {
        let piv = (k..n)
            .max_by(|&x, &y| a[x][k].abs().total_cmp(&a[y][k].abs()))
            .unwrap_or(k);
        a.swap(k, piv);
        b.swap(k, piv);
        for i in k + 1..n {
            let f = a[i][k] / a[k][k];
            for j in k..n {
                a[i][j] -= f * a[k][j];
            }
            b[i] -= f * b[k];
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let s: f64 = (i + 1..n).map(|j| a[i][j] * x[j]).sum();
        x[i] = (b[i] - s) / a[i][i];
    }
    let stored: f64 = (0..n).map(|i| c[i] * (x[i] - t[i])).sum();
    let gained =
        dt * (q.iter().sum::<f64>() + out.iter().map(|&(i, g)| g * (t_out - x[i])).sum::<f64>());
    let scale = stored
        .abs()
        .max(dt * q.iter().map(|v| v.abs()).sum::<f64>())
        .max(
            dt * out
                .iter()
                .map(|&(i, g)| (g * (t_out - x[i])).abs())
                .sum::<f64>(),
        )
        .max(f64::MIN_POSITIVE);
    (x, (stored - gained).abs() / scale)
}

/// A stretch of time over which a margin stays positive: when it began and when it ended.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Spell {
    since_s: Option<f64>,
    until_s: Option<f64>,
}

impl Spell {
    /// Follow the margin from `m0` at `t0` to `m1` at `t1`, crossings placed linearly.
    fn update(&mut self, t0: f64, m0: f64, t1: f64, m1: f64) {
        let cross = || t0 + (t1 - t0) * m0 / (m0 - m1);
        if self.since_s.is_none() {
            if m1 > 0.0 {
                self.since_s = Some(if m0 > 0.0 { t0 } else { cross() });
            }
        } else if self.until_s.is_none() && m1 <= 0.0 {
            self.until_s = Some(if m0 <= 0.0 { t0 } else { cross() });
        }
    }

    /// When the spell ended: never begun is zero, still going is `horizon_s`.
    fn end_s(&self, horizon_s: f64) -> f64 {
        match (self.since_s, self.until_s) {
            (None, _) => 0.0,
            (Some(_), Some(u)) => u,
            (Some(_), None) => horizon_s,
        }
    }
}

/// The food as it leaves the oil.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Fried {
    centre_k: f64,
    surface_k: f64,
    crust_water_pct: f64,
    oil_kg: f64,
    water_kg: f64,
}

/// Per-minute samples of one item in one container.
#[derive(Debug, Clone, Default, PartialEq)]
struct Trace {
    minute: Vec<f64>,
    centre_k: Vec<f64>,
    surface_k: Vec<f64>,
    crust_water_pct: Vec<f64>,
    crust_margin_k: Vec<f64>,
    box_air_k: Vec<f64>,
    box_rh: Vec<f64>,
}

/// One item in one container from the oil to the horizon.
#[derive(Debug, Clone, PartialEq)]
struct CaseRun {
    trace: Trace,
    hot: Spell,
    crisp: Spell,
    condensate_kg: f64,
    bag_condensate_kg: f64,
    water_out_kg: f64,
    card_held: bool,
    max_enthalpy_defect: f64,
    max_mass_defect: f64,
    max_box_defect: f64,
}

/// Crust water as a percentage of the crust's mass from its dry-basis content.
fn wet_pct(dry_basis: f64) -> f64 {
    100.0 * dry_basis / (1.0 + dry_basis)
}

/// `item` fried: the body as it leaves the oil, what the fry did, and the largest solver
/// enthalpy and mass defects of the fry.
fn fry(r: &Request, item: &Item, cx: &Cx<'_>) -> Result<(FoodBody, Fried, f64, f64), String> {
    let mut body = FoodBody::new(&item.spec, item.start_k, item.portion_kg)
        .map_err(|e| format!("item {}: {e}", item.id))?;
    let (mut t, mut oil_kg, mut water_kg) = (0.0, 0.0, 0.0);
    let (mut max_h, mut max_m) = (0.0_f64, 0.0_f64);
    while t < item.fry_s - 1e-9 {
        let h = r.site.step_s.min(item.fry_s - t);
        let oil = Surface::Oil {
            t_k: item.oil_k,
            h_w_m2_k: item.oil_h_w_m2_k,
        };
        let st = body
            .step(h, Boundary::all(oil, r.site.p_pa), cx)
            .map_err(|e| format!("item {} in the oil: {e}", item.id))?;
        max_h = max_h.max(st.enthalpy_defect.abs());
        max_m = max_m.max(st.mass_defect.abs());
        oil_kg += st.oil_in_kg;
        water_kg += st.water_out_kg;
        t += h;
    }
    let fried = Fried {
        centre_k: body.core_k(),
        surface_k: body.surface_k(),
        crust_water_pct: wet_pct(body.surface_moisture_dry_basis()),
        oil_kg,
        water_kg,
    };
    Ok((body, fried, max_h, max_m))
}

/// Pack and carry `item`, fried into `fried_body`, in `container`.
#[allow(clippy::too_many_lines)]
fn run_case(
    r: &Request,
    item: &Item,
    fried_body: &FoodBody,
    container: &Container,
    cx: &Cx<'_>,
) -> Result<CaseRun, String> {
    let s = r.site;
    let p = s.p_pa;
    let shell = &container.shell;
    let bag = container.bag.as_ref();
    let mut body = fried_body.clone();
    let (mut max_h_defect, mut max_m_defect) = (0.0_f64, 0.0_f64);
    let mut track = |st: &FoodStep| {
        max_h_defect = max_h_defect.max(st.enthalpy_defect.abs());
        max_m_defect = max_m_defect.max(st.mass_defect.abs());
    };
    // Pack and carry: the clock starts out of the oil.
    let v_air = shell.inner_volume_m3() - item.portion_kg / item.rho_kg_m3;
    let v_bag = bag.map_or(0.0, |b| b.inner_volume_m3() - shell.outer_volume_m3());
    // Nodes: container air, container wall, bag air, bag wall.
    let mut nodes = vec![s.kitchen_k; if bag.is_some() { 4 } else { 2 }];
    let mut m_bag = bag.map_or(0.0, |_| {
        vapour_kg(s.kitchen_rh, s.kitchen_k, s.kitchen_k, v_bag)
    });
    let (mut hot, mut crisp) = (Spell::default(), Spell::default());
    let mut trace = Trace::default();
    let (mut bag_condensate_kg, mut water_out_kg, mut card_held, mut max_box_defect) =
        (0.0, 0.0, false, 0.0_f64);
    let mut margins = (
        body.core_k() - s.hot_k,
        body.crust_crispness_margin_k()
            .map_err(|e| format!("item {}: {e}", item.id))?,
    );
    let mut sample = |t: f64, body: &FoodBody, nodes: &[f64], rh: f64, margin: f64| {
        trace.minute.push(t / 60.0);
        trace.centre_k.push(body.core_k());
        trace.surface_k.push(body.surface_k());
        trace
            .crust_water_pct
            .push(wet_pct(body.surface_moisture_dry_basis()));
        trace.crust_margin_k.push(margin);
        trace.box_air_k.push(nodes[0]);
        trace.box_rh.push(rh);
    };
    let mut t = 0.0_f64;
    sample(t, &body, &nodes, s.kitchen_rh, margins.1);
    let mut box_rh = s.kitchen_rh;
    while t < s.horizon_s - 1e-9 {
        let next_minute = ((t / 60.0 + 1e-9).floor() + 1.0) * 60.0;
        let mut end = (t + s.step_s).min(s.horizon_s).min(next_minute);
        if t < s.pack_s - 1e-9 {
            end = end.min(s.pack_s);
        }
        let h = end - t;
        let ts = body.surface_k();
        if t < s.pack_s - 1e-9 {
            let air = Surface::Air {
                t_k: s.kitchen_k,
                rh: s.kitchen_rh,
                h_w_m2_k: piece_h(item, ts, s.kitchen_k, p)? + food_rad_h(ts, s.kitchen_k),
            };
            let st = body
                .step(h, Boundary::all(air, p), cx)
                .map_err(|e| format!("item {} packing: {e}", item.id))?;
            track(&st);
            water_out_kg += st.water_out_kg;
        } else {
            let (box_air, box_wall) = (nodes[0], nodes[1]);
            let (around_k, around_rh, around_speed) = match bag {
                Some(_) => {
                    let held = vapour_kg(1.0, nodes[2], nodes[2], v_bag);
                    (nodes[2], (m_bag / held).clamp(0.0, 1.0), 0.0)
                }
                None => (s.outside_k, s.outside_rh, s.trip_air_m_s),
            };
            let h_c = piece_h(item, ts, box_air, p)?;
            let h_r = food_rad_h(ts, box_wall);
            let sink_k = (h_c * box_air + h_r * box_wall) / (h_c + h_r);
            let m0 = body
                .headspace_vapour_kg()
                .unwrap_or_else(|| vapour_kg(around_rh, around_k, around_k, v_air));
            let headspace = Surface::Headspace {
                volume_m3: v_air,
                t_k: sink_k,
                h_w_m2_k: h_c + h_r,
                exchanges_per_h: shell.exchanges_per_h,
                outside_t_k: around_k,
                outside_rh: around_rh,
            };
            let st = body
                .step(h, Boundary::all(headspace, p), cx)
                .map_err(|e| format!("item {} in container {}: {e}", item.id, container.id))?;
            track(&st);
            water_out_kg += st.water_out_kg;
            let condensed = st.condensed_kg + body.condense_headspace(v_air, box_air, box_wall);
            let m1 = body.headspace_vapour_kg().unwrap_or(0.0);
            box_rh = (m1 / vapour_kg(1.0, box_air, box_air, v_air)).clamp(0.0, 1.0);
            let vented = st.water_out_kg - condensed - (m1 - m0);
            let q_food = -st.heat_in_j / h;
            let q_air = q_food * h_c / (h_c + h_r);
            let mut q = vec![
                q_air,
                q_food - q_air + condensed * latent_j_kg(box_wall)? / h,
            ];
            let air_c = air_rho_cp(box_air, p)?;
            let (c_wall, g_in, g_out, held) =
                shell.wall_node(box_wall, box_air, around_k, around_speed, p)?;
            card_held |= held;
            let g_vent = air_c * v_air * shell.exchanges_per_h / 3_600.0;
            let mut c = vec![air_c * v_air, c_wall];
            let mut links = vec![(0, 1, g_in)];
            let mut out = Vec::new();
            if let Some(b) = bag {
                let (bag_air, bag_wall) = (nodes[2], nodes[3]);
                m_bag = (m_bag + vented).max(0.0);
                let street_kg = vapour_kg(s.outside_rh, s.outside_k, s.outside_k, v_bag);
                m_bag = street_kg + (m_bag - street_kg) * (-b.exchanges_per_h * h / 3_600.0).exp();
                let held_kg = vapour_kg(1.0, bag_wall, bag_air, v_bag);
                let bag_condensed = (m_bag - held_kg).max(0.0);
                m_bag -= bag_condensed;
                bag_condensate_kg += bag_condensed;
                q.push(0.0);
                q.push(bag_condensed * latent_j_kg(bag_wall)? / h);
                let bag_air_c = air_rho_cp(bag_air, p)?;
                let (c_bag_wall, g_bag_in, g_bag_out, bag_held) =
                    b.wall_node(bag_wall, bag_air, s.outside_k, s.trip_air_m_s, p)?;
                card_held |= bag_held;
                c.push(bag_air_c * v_bag);
                c.push(c_bag_wall);
                links.extend([(1, 2, g_out), (0, 2, g_vent), (2, 3, g_bag_in)]);
                out.extend([
                    (3, g_bag_out),
                    (2, bag_air_c * v_bag * b.exchanges_per_h / 3_600.0),
                ]);
            } else {
                out.extend([(1, g_out), (0, g_vent)]);
            }
            let (next, defect) = implicit_step(&c, &nodes, &q, &links, &out, s.outside_k, h);
            max_box_defect = max_box_defect.max(defect);
            nodes = next;
        }
        let now = (
            body.core_k() - s.hot_k,
            body.crust_crispness_margin_k()
                .map_err(|e| format!("item {}: {e}", item.id))?,
        );
        hot.update(t, margins.0, end, now.0);
        crisp.update(t, margins.1, end, now.1);
        margins = now;
        t = end;
        if (t / 60.0 - (t / 60.0).round()).abs() < 1e-9 {
            let rh = if t <= s.pack_s + 1e-9 {
                s.kitchen_rh
            } else {
                box_rh
            };
            sample(t, &body, &nodes, rh, now.1);
        }
    }
    Ok(CaseRun {
        trace,
        hot,
        crisp,
        condensate_kg: body.condensate_kg,
        bag_condensate_kg,
        water_out_kg,
        card_held,
        max_enthalpy_defect: max_h_defect,
        max_mass_defect: max_m_defect,
        max_box_defect,
    })
}

// ---------------------------------------------------------------------------------------------
// The report
// ---------------------------------------------------------------------------------------------

/// Minutes from seconds, rounded to 0.001.
fn minutes(s: f64) -> f64 {
    round3(s / 60.0)
}

fn opt_minutes(s: Option<f64>) -> JsonValue {
    s.map_or(JsonValue::Null, |v| num(minutes(v)))
}

fn series(v: &[f64], f: impl Fn(f64) -> f64) -> JsonValue {
    JsonValue::Array(v.iter().map(|x| num(round3(f(*x)))).collect())
}

/// What one item in one container comes to.
#[derive(Debug, Clone, PartialEq)]
struct Outcome {
    container: String,
    servable_s: f64,
    radius_km: f64,
    run: CaseRun,
}

fn case_json(r: &Request, o: &Outcome) -> JsonValue {
    let s = r.site;
    let k_to_c = |k: f64| k - 273.15;
    let t = &o.run.trace;
    object(vec![
        ("container", text(&o.container)),
        ("hot_from_min", opt_minutes(o.run.hot.since_s)),
        ("hot_until_min", opt_minutes(o.run.hot.until_s)),
        (
            "still_hot_at_end",
            JsonValue::Bool(o.run.hot.since_s.is_some() && o.run.hot.until_s.is_none()),
        ),
        ("crisp_from_min", opt_minutes(o.run.crisp.since_s)),
        ("crisp_until_min", opt_minutes(o.run.crisp.until_s)),
        (
            "still_crisp_at_end",
            JsonValue::Bool(o.run.crisp.since_s.is_some() && o.run.crisp.until_s.is_none()),
        ),
        ("servable_until_min", num(minutes(o.servable_s))),
        ("radius_km", num(round3(o.radius_km))),
        (
            "water_lost_after_frying_g",
            num(round3(o.run.water_out_kg * 1e3)),
        ),
        ("condensate_g", num(round3(o.run.condensate_kg * 1e3))),
        (
            "bag_condensate_g",
            num(round3(o.run.bag_condensate_kg * 1e3)),
        ),
        (
            "wall_card_held_at_range_end",
            JsonValue::Bool(o.run.card_held),
        ),
        (
            "trace",
            object(vec![
                ("minute", series(&t.minute, |x| x)),
                ("centre_c", series(&t.centre_k, k_to_c)),
                ("surface_c", series(&t.surface_k, k_to_c)),
                ("crust_water_pct", series(&t.crust_water_pct, |x| x)),
                ("crust_margin_k", series(&t.crust_margin_k, |x| x)),
                ("container_air_c", series(&t.box_air_k, k_to_c)),
                ("container_rh", series(&t.box_rh, |x| x)),
            ]),
        ),
        ("horizon_min", num(minutes(s.horizon_s))),
    ])
}

/// The whole report, and one log line per item and container.
fn delivery_report(r: &Request, request_digest: &str) -> Result<(JsonValue, Vec<String>), String> {
    let s = r.site;
    let mut items = Vec::new();
    let mut lines = Vec::new();
    let (mut max_h, mut max_m, mut max_box) = (0.0_f64, 0.0_f64, 0.0_f64);
    for item in &r.items {
        let (body, f, fry_h, fry_m) = with_cx(SEED, |cx| fry(r, item, cx))?;
        max_h = max_h.max(fry_h);
        max_m = max_m.max(fry_m);
        let mut outcomes = Vec::new();
        for c in &r.containers {
            let run = with_cx(SEED, |cx| run_case(r, item, &body, c, cx))?;
            max_h = max_h.max(run.max_enthalpy_defect);
            max_m = max_m.max(run.max_mass_defect);
            max_box = max_box.max(run.max_box_defect);
            let begins = run
                .hot
                .since_s
                .unwrap_or(f64::INFINITY)
                .max(run.crisp.since_s.unwrap_or(f64::INFINITY));
            let ends = run.hot.end_s(s.horizon_s).min(run.crisp.end_s(s.horizon_s));
            let servable_s = if begins < ends { ends } else { 0.0 };
            let radius_km =
                (s.drive_m_s * (servable_s - s.pack_s - s.handover_s)).max(0.0) / 1_000.0;
            lines.push(format!(
                "delivery item={} container={} servable_until_min={:.1} hot_until_min={} crisp_until_min={} radius_km={:.2} condensate_g={:.2} crust_water_pct_end={:.1} centre_c_end={:.1}",
                item.id,
                c.id,
                servable_s / 60.0,
                run.hot.until_s.map_or_else(|| "none".to_owned(), |v| format!("{:.1}", v / 60.0)),
                run.crisp.until_s.map_or_else(|| "none".to_owned(), |v| format!("{:.1}", v / 60.0)),
                radius_km,
                run.condensate_kg * 1e3,
                run.trace.crust_water_pct.last().copied().unwrap_or(0.0),
                run.trace.centre_k.last().copied().unwrap_or(0.0) - 273.15,
            ));
            outcomes.push(Outcome {
                container: c.id.clone(),
                servable_s,
                radius_km,
                run,
            });
        }
        // The container that keeps the item servable longest; then the one that drips least.
        let best = outcomes
            .iter()
            .enumerate()
            .max_by(|(i, a), (j, b)| {
                a.servable_s
                    .total_cmp(&b.servable_s)
                    .then(b.run.condensate_kg.total_cmp(&a.run.condensate_kg))
                    .then(j.cmp(i))
            })
            .map(|(_, o)| o.container.clone())
            .unwrap_or_default();
        lines.push(format!("recommended item={} container={best}", item.id));
        let fried = object(vec![
            ("centre_c", num(round3(f.centre_k - 273.15))),
            ("surface_c", num(round3(f.surface_k - 273.15))),
            ("crust_water_pct", num(round3(f.crust_water_pct))),
            ("oil_taken_up_g", num(round3(f.oil_kg * 1e3))),
            ("water_lost_g", num(round3(f.water_kg * 1e3))),
        ]);
        items.push(object(vec![
            ("id", text(&item.id)),
            ("card", text(&item.card_id)),
            ("piece_g", num(round3(item.piece_kg * 1e3))),
            ("pieces", num(round3(item.portion_kg / item.piece_kg))),
            ("portion_g", num(round3(item.portion_kg * 1e3))),
            ("out_of_the_oil", fried),
            (
                "containers",
                JsonValue::Array(outcomes.iter().map(|o| case_json(r, o)).collect()),
            ),
            ("recommended_container", text(&best)),
        ]));
    }
    let report = object(vec![
        ("schema", text(KITCHEN_DELIVERY_SCHEMA)),
        ("authority", text(KITCHEN_RUN_AUTHORITY)),
        ("basis", text(&basis_for("delivery", DELIVERY_FAMILY))),
        ("evidence_color", text("Estimated")),
        ("request_blake3", text(request_digest)),
        ("assumptions", strings(ASSUMPTIONS)),
        ("hot_until_c", num(round3(s.hot_k - 273.15))),
        ("items", JsonValue::Array(items)),
        ("max_food_enthalpy_defect", num(max_h)),
        ("max_food_mass_defect", num(max_m)),
        ("max_container_energy_defect", num(max_box)),
    ]);
    Ok((report, lines))
}

/// `kitchen-delivery <request.json> <out_dir>`.
#[must_use]
pub fn run(args: &[OsString], json: bool) -> CommandOutput {
    let mode = if json {
        OutputMode::Json
    } else {
        OutputMode::Text
    };
    if args
        .iter()
        .any(|a| a == "--help" || a == "-h" || a == "help")
    {
        return CommandOutput {
            exit_code: exit::SUCCESS,
            stdout: format!(
                "Usage:\n  {KITCHEN_DELIVERY_USAGE}\n\nFries each item, packs it and carries it in each container, and reports by the minute its centre temperature, crust water and crispness, when it stops being hot and crisp, the container that keeps it servable longest and how far it can go. Writes {KITCHEN_DELIVERY_FILE}.\n"
            ),
            stderr: String::new(),
        };
    }
    let [request_path, out_dir] = args else {
        let diag = Diagnostic::new(
            "kitchen-delivery",
            "cli-kitchen-delivery-usage",
            "arguments do not match `kitchen-delivery <request.json> <out_dir>`",
            KITCHEN_DELIVERY_USAGE,
        );
        return refusal(mode, exit::USAGE, &diag, None);
    };
    let source = match read_bounded_utf8(Path::new(request_path)) {
        Ok(s) => s,
        Err(e) => {
            let diag = Diagnostic::new(
                "kitchen-delivery",
                "cli-kitchen-delivery-input",
                e,
                "pass a readable UTF-8 request file",
            );
            return refusal(mode, exit::INPUT, &diag, None);
        }
    };
    let request_dir = Path::new(request_path)
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let digest = hash_bytes(source.as_bytes()).to_string();
    let outcome = parse_request(&source, request_dir).and_then(|r| delivery_report(&r, &digest));
    let (report, lines) = match outcome {
        Ok(o) => o,
        Err(e) => {
            let diag = Diagnostic::new(
                "kitchen-delivery",
                "kitchen-delivery-refused",
                e,
                "fix the named field",
            );
            return refusal(
                mode,
                exit::REFUSED,
                &diag,
                Some(("kitchen-delivery", "refused", "inputs", None, 1)),
            );
        }
    };
    let payload = match write_canonical_json(&report) {
        Ok(p) => p,
        Err(e) => {
            let diag = Diagnostic::new(
                "kitchen-delivery",
                "kitchen-delivery-encode",
                e.to_string(),
                "report a bug",
            );
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };
    let out_dir = Path::new(out_dir);
    let out_file = out_dir.join(KITCHEN_DELIVERY_FILE);
    let part = out_dir.join(format!("{KITCHEN_DELIVERY_FILE}.part"));
    let written = fs::create_dir_all(out_dir)
        .and_then(|()| fs::write(&part, payload.as_bytes()))
        .and_then(|()| fs::rename(&part, &out_file));
    if let Err(e) = written {
        let diag = Diagnostic::new(
            "kitchen-delivery",
            "cli-kitchen-delivery-io",
            format!("cannot write into `{}`: {e}", out_dir.display()),
            "check output directory permissions",
        );
        return refusal(mode, exit::INPUT, &diag, None);
    }
    let report_digest = hash_bytes(payload.as_bytes()).to_string();
    let stdout = match mode {
        OutputMode::Json => {
            let mut s = String::with_capacity(payload.len() + 256);
            s.push_str("{\"schema\":");
            push_json_string(&mut s, RESULT_SCHEMA);
            s.push_str(",\"command\":\"kitchen-delivery\",\"status\":\"ok\",\"authority\":");
            push_json_string(&mut s, KITCHEN_RUN_AUTHORITY);
            s.push_str(",\"artifact_path\":");
            push_json_string(&mut s, &out_file.to_string_lossy());
            s.push_str(",\"delivery_blake3\":");
            push_json_string(&mut s, &report_digest);
            s.push_str(",\"delivery\":");
            s.push_str(&payload);
            s.push_str("}\n");
            s
        }
        OutputMode::Text => {
            let mut s = format!(
                "status=ok\ncommand=kitchen-delivery\nauthority={KITCHEN_RUN_AUTHORITY}\nartifact={}\ndelivery_blake3={report_digest}\n",
                escape_text(&out_file.to_string_lossy())
            );
            for l in &lines {
                s.push_str(l);
                s.push('\n');
            }
            s
        }
    };
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn here() -> &'static Path {
        Path::new(env!("CARGO_MANIFEST_DIR"))
    }

    /// A request for shoestring fries in `containers` (JSON array text).
    fn fries(containers: &str) -> Request {
        let source = format!(
            r#"{{"schema":"{KITCHEN_DELIVERY_REQUEST_SCHEMA}",
              "site":{{"elevation_m":0,"kitchen_c":25,"kitchen_rh":0.5,"outside_c":10,"outside_rh":0.7,"trip_air_m_s":3}},
              "trip":{{"pack_min":1,"handover_min":2,"drive_km_h":25,"horizon_min":20,"step_s":2,"hot_until_c":60}},
              "items":[{{"id":"fries","card":"potato-fry-shoestring-frozen","family":"plant-tissue","shape":"cylinder","size_mm":[7,70],"portion_kg":0.12,"start_c":-18,"fry":{{"oil_c":177,"h_w_m2_k":600,"min":2.5}}}}],
              "containers":{containers}}}"#
        );
        parse_request(&source, here()).expect("request")
    }

    fn shell(card: &str, thickness_mm: f64, ach: f64) -> String {
        format!(
            r#"{{"interior_cm":[14,14,6],"wall":{{"card":"{card}","thickness_mm":{thickness_mm},"emissivity":0.9}},"exchanges_per_h":{ach}}}"#
        )
    }

    fn container(id: &str, card: &str, thickness_mm: f64, ach: f64) -> String {
        let s = shell(card, thickness_mm, ach);
        format!(r#"{{"id":"{id}",{}"#, &s[1..])
    }

    fn run_one(r: &Request, i: usize) -> CaseRun {
        with_cx(SEED, |cx| {
            let (body, _, _, _) = fry(r, &r.items[0], cx)?;
            run_case(r, &r.items[0], &body, &r.containers[i], cx)
        })
        .expect("run")
    }

    #[test]
    fn a_law_reads_linearly_and_holds_its_ends() {
        let l = Law::Curve(vec![(300.0, 1.0), (310.0, 3.0)]);
        assert_eq!(l.at(305.0), (2.0, false));
        assert_eq!(l.at(300.0), (1.0, false));
        assert_eq!(l.at(290.0), (1.0, true));
        assert_eq!(l.at(330.0), (3.0, true));
        assert_eq!(Law::Constant(4.0).at(1.0), (4.0, false));
    }

    #[test]
    fn delivery_example_can_read_its_wall_laws_without_a_checkout() {
        let example = include_str!("../tests/kitchen_delivery/fries_and_drumsticks.json");
        for container in parse_request(example, here()).unwrap().containers {
            for shell in std::iter::once(container.shell).chain(container.bag) {
                let wall = shell.wall.card;
                assert_eq!(find_wall_card(&[], &wall.id).unwrap(), wall);
            }
        }
        assert!(find_wall_card(&[], "no-such-card").is_err());
    }

    #[test]
    fn the_wall_reader_takes_curves_and_scalars_and_refuses_other_formats() {
        let pp = find_wall_card(&[here()], "fsri-pp-unconditioned-2021").expect("pp");
        // Local conductivity 0.137 at 288.15 K and 0.151 at 318.15 K; the card's volumetric
        // capacity curve, 1563841 J/(m^3 K) at 293.15 K.
        let (k, c, held) = pp.at(303.15);
        assert!((k - 0.144).abs() < 1e-12, "{k}");
        assert!(!held);
        let (_, c20, _) = pp.at(293.15);
        assert!((c20 - 1_563_841.0).abs() < 1e-6, "{c20}");
        assert!(c > c20);
        assert!(
            pp.at(340.0).2,
            "beyond the card's range is held and flagged"
        );
        let foam = find_wall_card(&[here()], "urethane-rigid-foam-insulation-cfast").expect("foam");
        assert_eq!(foam.at(330.0), (0.026, 70.0 * 1045.0, false));
        let v2 = find_wall_card(&[here()], "polypropylene-mtps-thermtest-26c-reference");
        assert!(v2.expect_err("v2").contains("frankensim.matdb-source.v1"));
        assert!(find_wall_card(&[here()], "no-such-card").is_err());
    }

    #[test]
    fn the_node_step_conserves_energy() {
        let (x, defect) = implicit_step(
            &[1.2, 50.0, 30.0, 400.0],
            &[330.0, 320.0, 300.0, 295.0],
            &[12.0, 3.0, 0.0, 0.5],
            &[(0, 1, 0.8), (1, 2, 0.5), (0, 2, 0.05), (2, 3, 0.9)],
            &[(3, 0.4), (2, 0.02)],
            283.15,
            2.0,
        );
        assert!(defect < 1e-12, "{defect}");
        assert!(x.iter().all(|t| t.is_finite()));
    }

    #[test]
    fn a_vented_container_holds_less_condensate_and_the_crust_rewets_from_inside() {
        let pp = "fsri-pp-unconditioned-2021";
        let r = fries(&format!(
            "[{},{}]",
            container("vented", pp, 0.5, 120.0),
            container("sealed", pp, 0.5, 0.5)
        ));
        let (vented, sealed) = (run_one(&r, 0), run_one(&r, 1));
        assert!(vented.condensate_kg < sealed.condensate_kg);
        // The fry's own core re-wets its crust within minutes under either lid; the vents
        // change the crust's water by tenths of a point.
        for c in [&vented, &sealed] {
            let w = &c.trace.crust_water_pct;
            assert!(
                w[5] > w[0],
                "crust water {} at the lift, {} at minute 5",
                w[0],
                w[5]
            );
        }
        let (v5, s5) = (
            vented.trace.crust_water_pct[5],
            sealed.trace.crust_water_pct[5],
        );
        assert!((v5 - s5).abs() < 2.0, "vented {v5} sealed {s5}");
        assert!(vented.max_box_defect < 1e-9 && sealed.max_box_defect < 1e-9);
        assert!(
            vented.max_enthalpy_defect < 1e-6,
            "{}",
            vented.max_enthalpy_defect
        );
    }

    #[test]
    fn a_thicker_foam_wall_keeps_the_food_hotter() {
        let foam = "urethane-rigid-foam-insulation-cfast";
        let r = fries(&format!(
            "[{},{}]",
            container("thin", foam, 1.0, 2.0),
            container("thick", foam, 6.0, 2.0)
        ));
        let (thin, thick) = (run_one(&r, 0), run_one(&r, 1));
        let end = |c: &CaseRun| *c.trace.centre_k.last().expect("samples");
        assert!(
            end(&thick) > end(&thin),
            "thick {} thin {}",
            end(&thick),
            end(&thin)
        );
        assert!(thick.hot.end_s(r.site.horizon_s) >= thin.hot.end_s(r.site.horizon_s));
    }

    #[test]
    fn a_thicker_cut_holds_its_heat_longer_in_the_same_box() {
        // One potato cut 7 mm and 12 mm across, each fried from frozen until its centre has
        // boiled (2.5 and 6 minutes at 177 C), carried in the same vented clamshell.
        let item = |id: &str, d_mm: f64, fry_min: f64| {
            format!(
                r#"{{"id":"{id}","card":"potato-fry-shoestring-frozen","family":"plant-tissue","shape":"cylinder","size_mm":[{d_mm},70],"portion_kg":0.12,"start_c":-18,"fry":{{"oil_c":177,"h_w_m2_k":600,"min":{fry_min}}}}}"#
            )
        };
        let source = format!(
            r#"{{"schema":"{KITCHEN_DELIVERY_REQUEST_SCHEMA}",
              "site":{{"elevation_m":0,"kitchen_c":25,"kitchen_rh":0.5,"outside_c":10,"outside_rh":0.7,"trip_air_m_s":3}},
              "trip":{{"pack_min":1,"handover_min":2,"drive_km_h":25,"horizon_min":20,"step_s":2,"hot_until_c":60}},
              "items":[{},{}],
              "containers":[{}]}}"#,
            item("shoestring", 7.0, 2.5),
            item("steak-cut", 12.0, 6.0),
            container("pp", "fsri-pp-unconditioned-2021", 0.5, 30.0)
        );
        let r = parse_request(&source, here()).expect("request");
        let run = |i: usize| {
            with_cx(SEED, |cx| {
                let (body, fried, _, _) = fry(&r, &r.items[i], cx)?;
                let case = run_case(&r, &r.items[i], &body, &r.containers[0], cx)?;
                Ok::<_, String>((fried, case))
            })
            .expect("run")
        };
        let ((thin_fried, thin), (thick_fried, thick)) = (run(0), run(1));
        let end = |c: &CaseRun| *c.trace.centre_k.last().expect("samples");
        println!(
            "case=thicker-cut lift_c thin={:.1} thick={:.1} end_c thin={:.1} thick={:.1} \
             hot_until_s thin={:.0} thick={:.0}",
            thin_fried.centre_k - 273.15,
            thick_fried.centre_k - 273.15,
            end(&thin) - 273.15,
            end(&thick) - 273.15,
            thin.hot.end_s(r.site.horizon_s),
            thick.hot.end_s(r.site.horizon_s)
        );
        // Both centres leave the oil hot.
        assert!(thin_fried.centre_k > 343.15 && thick_fried.centre_k > 343.15);
        assert!(end(&thick) > end(&thin) + 1.0);
        assert!(thick.hot.end_s(r.site.horizon_s) > thin.hot.end_s(r.site.horizon_s));
    }

    #[test]
    fn the_report_is_deterministic_and_names_a_container() {
        let r = fries(&format!(
            "[{}]",
            container("pp", "fsri-pp-unconditioned-2021", 0.5, 30.0)
        ));
        let (a, lines) = delivery_report(&r, "digest").expect("report");
        let (b, _) = delivery_report(&r, "digest").expect("report");
        assert_eq!(
            write_canonical_json(&a).expect("json"),
            write_canonical_json(&b).expect("json")
        );
        assert!(
            lines
                .iter()
                .any(|l| l == "recommended item=fries container=pp")
        );
    }

    #[test]
    fn requests_are_refused_by_name() {
        let ok = container("pp", "fsri-pp-unconditioned-2021", 0.5, 30.0);
        let src = |containers: &str| {
            format!(
                r#"{{"schema":"{KITCHEN_DELIVERY_REQUEST_SCHEMA}","site":{{"elevation_m":0,"kitchen_c":25,"kitchen_rh":0.5,"outside_c":10,"outside_rh":0.7,"trip_air_m_s":3}},"trip":{{"pack_min":1,"handover_min":2,"drive_km_h":25,"horizon_min":20,"step_s":2,"hot_until_c":60}},"items":[{{"id":"fries","card":"potato-fry-shoestring-frozen","family":"plant-tissue","shape":"cylinder","size_mm":[7,70],"portion_kg":0.12,"start_c":-18,"fry":{{"oil_c":177,"h_w_m2_k":600,"min":2.5}}}}],"containers":{containers}}}"#
            )
        };
        assert!(parse_request(&src(&format!("[{ok}]")), here()).is_ok());
        let twice = parse_request(&src(&format!("[{ok},{ok}]")), here()).expect_err("twice");
        assert!(twice.contains("used twice"), "{twice}");
        let tiny = container("tiny", "fsri-pp-unconditioned-2021", 0.5, 30.0)
            .replace("[14,14,6]", "[3,3,2]");
        let fit = parse_request(&src(&format!("[{tiny}]")), here()).expect_err("fit");
        assert!(fit.contains("does not fit"), "{fit}");
        let small_bag = format!(
            r#"{{"id":"bagged","interior_cm":[14,14,6],"wall":{{"card":"fsri-pp-unconditioned-2021","thickness_mm":0.5,"emissivity":0.9}},"exchanges_per_h":30,"bag":{}}}"#,
            shell("urethane-rigid-foam-insulation-cfast", 10.0, 3.0)
                .replace("[14,14,6]", "[10,10,10]")
        );
        let bag = parse_request(&src(&format!("[{small_bag}]")), here()).expect_err("bag");
        assert!(bag.contains("does not fit in its bag"), "{bag}");
        // Under another name the bag would be left out of the answer.
        let sack = small_bag.replace("\"bag\"", "\"sack\"");
        let named = parse_request(&src(&format!("[{sack}]")), here()).expect_err("sack");
        assert!(
            named.contains("containers[0] has a field \"sack\""),
            "{named}"
        );
    }
}
