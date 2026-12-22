//! Cooling and hot holding (bead `frankensim-hzfis.14`): which container, food depth and device
//! take a cooked food through the request's two-stage cooling rule, and how long a holder keeps
//! it above the hot-holding limit.
//!
//! `operation.cooling` names products (a food card and the temperature the food comes off the
//! line at), containers (a pan's footprint and depth, the food's depth, a lid) and devices: a
//! walk-in of `operation.cold_rooms` ([`crate::kitchen_cold`]), a blast chiller on a
//! cooling-coil card (`fs-airflow`), air held at a logged temperature, or an ice bath in the
//! kitchen or another room's air. Every product, container and device runs alone, one pan in the
//! device; batches put several loads in one device at once.
//!
//! The food in a pan is an F1 food body ([`crate::kitchen_food`]): a one-sided slab through the
//! food's depth at the pan's centre, its floor cooled through the pan by the device's air (or
//! the bath's water), its top by the air or, under a lid, through the lid's air gap. Stage times
//! are read at the core (mid-depth, where a probe at the pan's centre reads) and at the worst
//! point (the warmest cell), and the rule is judged at the worst point. The device's air is one
//! node with its own refrigeration and thermostat that the food's heat and vapour load, so a
//! batch that outruns the coil warms the air and slows every pan in it. A blast chiller given
//! `pan_positions` reports whether a batch fits its slides (`fits`); a batch that does not is
//! still run, and kitchen-run flags it.
//!
//! Each product gets a procedure card: for each device, the deepest requested container that
//! passes, when its centre should reach each stage, and when to check it.
//!
//! Holders keep a product hot: an ASTM F2140 cabinet ([`crate::kitchen_appliance::run_cabinet`])
//! preheated to its set point and then loaded, or a passive insulated carrier. Each case reports
//! the minutes the core and the coldest point stay at or above the hot-holding limit.

use std::collections::BTreeMap;
use std::path::Path;

use crate::json_read::{SmallMap, SmallSet};

use fs_airflow::component::LumpedCoolingCoilCard;
use fs_airflow::opening::MoistAirState;
use fs_convection::{
    CorrelationError, CorrelationId, CorrelationInputs, evaluate as evaluate_convection,
};
use fs_exec::Cx;
use fs_material::gas::{GasSpec, GasState};
use fs_qty::Temperature;
use fs_scenario::kitchen::{JsonValue, KitchenAssembly};
use fs_thermochem::caloric::proximate::{ChoiOkosTable, ICE_POINT_K};
use fs_thermochem::water::if97::If97SaturationPair;
use fs_thermochem::water::if97::regions::If97FluidState;
use fs_thermochem::water::transport::If97TransportState;

use crate::kitchen_appliance::{
    CabinetDay, CabinetSpec, EnvelopePoint, SIGMA_W_M2_K4, basis_at_all, k_to_f, natural_h,
    run_cabinet, water_liquid, with_cx,
};
use crate::kitchen_cold::{Door, RoomModel, room_model, thermostat};
use crate::kitchen_food::{
    Boundary, ClosureFamily, FoodBody, FoodCard, FoodGeometry, FoodSpec, Surface, find_food_card,
};
use crate::kitchen_ops::{OperatingMonth, req, str_in, whole_in};
use crate::kitchen_run::{field, num, num_in, obj_of, object, round3, text};

/// Kitchengrade family of the cooling results.
const COOLING_FAMILY: &str = "cold-chain-walkins-blast-chillers-and-ice-machines";
/// Kitchengrade family of the hot-holding results.
const HOLDING_FAMILY: &str = "hot-holding-cabinets-and-cambros";
/// Seed of the deterministic execution context.
const SEED: u64 = 14;
/// Standard gravity [m/s^2].
const G0_M_S2: f64 = 9.806_65;
/// IF97's lowest liquid temperature, the triple point [K].
const TRIPLE_K: f64 = 273.16;
/// Metres per inch.
const INCH_M: f64 = 0.0254;
/// Smallest lid gap between the food and a lid [m].
const MIN_LID_GAP_M: f64 = 0.002;
/// Quarter-pan lateral columns along the pan's short (`x in [0, W/2]`) and long (`y in [0, L/2]`)
/// half-axes: `4 x 6` vertical `FoodBody` columns coupled by conservative implicit lateral
/// conduction to the four vertical stainless side walls (mirror symmetry on `x = 0` and `y = 0`).
const PAN_NX: usize = 4;
const PAN_NY: usize = 6;
const PAN_COLS: usize = PAN_NX * PAN_NY;

/// What every cooling and holding result takes as given.
pub const ASSUMPTIONS: [&str; 10] = [
    "The food in a pan is modelled in 3-D on one symmetric quarter-pan grid (4 x 6 vertical F1 \
     porous food columns spanning half-width by half-length, mirror-symmetric at the centre \
     planes), coupled at every depth cell by conservative implicit lateral conduction to the \
     pan's four vertical stainless side walls. The core probe reads mid-depth in the centre \
     column, and the worst point is the warmest (or, in holding, coldest) cell in the 3-D pan.",
    "The food cools by conduction and moisture transport; stirring and natural convection inside \
     thin liquids (stock, thin soup) are not modelled, so those cool faster than shown.",
    "The pan's metal adds no resistance or heat capacity: a hotel pan's wall conducts at under \
     1e-4 m^2 K/W and holds a few per cent of the food's heat.",
    "Air faces: forced flow along the pan's long side (flat plate, laminar below Re 5e5) and \
     horizontal-plate natural convection combined as a cube sum (Churchill 1977), plus grey \
     radiation to surroundings at the air's temperature; a face below every natural-convection \
     card's range conducts with Nu = 1.",
    "A lid's gap convects as a horizontal air layer heated from below (Hollands) where that card \
     admits it, and otherwise as the food's top and the lid's underside, each an isolated \
     unstable plate across half the difference, in series; never below conduction. It radiates \
     between the food and the lid, in series with the lid's outer film, the lid midway between \
     the food's top and the air; the gap's vapour is the food body's headspace.",
    "The food's vapour loads the coil with IF97's latent heat at the air's temperature, plus the \
     heat of fusion below the ice point.",
    "A walk-in's air is the cold-room node of operation.cold_rooms on its planned day (door \
     openings, defrost, fans and thermostat) at its set point when the pans go in; the room's \
     stock adds no heat capacity. A held-air device's air stays at its logged temperature, as in \
     a large room with its door shut.",
    "A blast chiller's air and structure are one node at its set point when the pans go in, \
     losing to the kitchen through its cabinet conductance; its coil gives the card's capacity at \
     the kitchen air, at the card's nearest box temperature while the air is outside the card's \
     range; defrost is not run.",
    "An ice bath holds the pan's floor in still water at the ice point until its ice is gone, \
     then the water warms; the bath gains from the air around it (the kitchen's unless the \
     request names another, such as a walk-in's) through its insert pan's floor and four walls \
     at the bath's temperature, each by natural convection (a horizontal plate below, \
     Churchill-Chu on the walls) combined with forced flow at the device's air speed, plus \
     radiation; the food's top is in that air. The water touches the floor only. The floor's coefficient is horizontal-plate \
     natural convection in \
     IF97 water (IAPWS industrial viscosity and conductivity), stable or unstable by the sign of \
     the density difference across the film.",
    "Holding: a cabinet is the ASTM F2140 model run from cold to its set point and then loaded, \
     the food reading its air without heating it; a carrier's air and liner are one node losing \
     through its walls and air changes, and the food's top sees its closed air.",
];

// ---------------------------------------------------------------------------------------------
// Request
// ---------------------------------------------------------------------------------------------

/// The two-stage cooling rule: from `start_k` to `stage1_k` within `stage1_s`, and on to
/// `end_k` within `total_s` of the start.
#[derive(Clone, Copy, Debug)]
struct Rule {
    start_k: f64,
    stage1_k: f64,
    stage1_s: f64,
    end_k: f64,
    total_s: f64,
}

/// A cooked food and the temperature it comes off the line at.
#[derive(Clone, Debug)]
struct Product {
    id: String,
    card: FoodCard,
    family: ClosureFamily,
    n_cells: usize,
    t0_k: f64,
    rho_kg_m3: f64,
}

/// A pan and how full it is.
#[derive(Clone, Debug)]
struct Container {
    id: String,
    /// Inside floor, width and length [m].
    footprint_m: [f64; 2],
    pan_depth_m: f64,
    food_depth_m: f64,
    /// The metal's emissivity (floor and lid).
    emissivity: f64,
    /// A lid's air changes per hour; `None` without one.
    lid_exchanges_per_h: Option<f64>,
    ice_wand: bool,
}

/// A face: its area and perimeter, the length air flows along it, whether it faces up, and its
/// emissivity; horizontal, or a vertical wall of `wall_height_m`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Face {
    pub(crate) area_m2: f64,
    pub(crate) perimeter_m: f64,
    pub(crate) flow_length_m: f64,
    pub(crate) up: bool,
    pub(crate) emissivity: f64,
    pub(crate) wall_height_m: Option<f64>,
}

/// Maximum lateral-to-vertical first-mode Fourier conduction eigenvalue ratio
/// `(H / W)^2 + (H / L)^2` for which the 1-D centre-column pan-cooling assumption
/// remains within 25 % of 3-D diffusion (bead `frankensim-jm0o9.2.5`). Graded FPT
/// 2 in and 3 in full pans sit at 0.038 and 0.085 (3 in half pans at 0.152), while
/// deep 6 in pans (`>= 0.61`) and narrow 3 in sixth pans (`0.50`) exceed it and
/// require the 3-D porous-3d hotel-pan model.
pub const PAN_1D_MAX_LATERAL_CONDUCTION_RATIO: f64 = 0.25;

/// Dimensionless first-mode lateral-to-vertical conduction ratio
/// `(food_depth_m / width_m)^2 + (food_depth_m / length_m)^2` for a rectangular
/// hotel pan of interior horizontal dimensions `width_m` x `length_m` filled to
/// `food_depth_m` (derived from the 3-D rectangular diffusion eigenvalue
/// `pi^2 (1/H^2 + 1/W^2 + 1/L^2)` relative to the 1-D slab `pi^2 / H^2`).
#[must_use]
pub fn pan_cooling_lateral_conduction_ratio(food_depth_m: f64, width_m: f64, length_m: f64) -> f64 {
    let rw = food_depth_m / width_m;
    let rl = food_depth_m / length_m;
    rw * rw + rl * rl
}

fn pan_cooling_basis(containers: &[&Container], points: &[EnvelopePoint]) -> String {
    let mut worst_ratio = 0.0_f64;
    let mut worst_id: Option<&str> = None;
    for c in containers {
        let ratio = pan_cooling_lateral_conduction_ratio(
            c.food_depth_m,
            c.footprint_m[0],
            c.footprint_m[1],
        );
        if ratio > worst_ratio {
            worst_ratio = ratio;
            worst_id = Some(c.id.as_str());
        }
    }
    if worst_ratio > PAN_1D_MAX_LATERAL_CONDUCTION_RATIO {
        let id = worst_id.unwrap_or("pan");
        return format!(
            "ungraded (outside 1-D pan-cooling centre-column envelope: {id} lateral conduction \
             ratio (H/Lx)^2 + (H/Ly)^2 = {worst_ratio:.3} > {PAN_1D_MAX_LATERAL_CONDUCTION_RATIO:.2})"
        );
    }
    basis_at_all("pan-cooling", COOLING_FAMILY, points)
}

impl Container {
    fn area_m2(&self) -> f64 {
        self.footprint_m[0] * self.footprint_m[1]
    }

    /// The pan's floor (`up` false) or the food's top or lid (`up` true), air flowing along the
    /// long side.
    fn face(&self, up: bool, emissivity: f64) -> Face {
        let [w, l] = self.footprint_m;
        Face {
            area_m2: w * l,
            perimeter_m: 2.0 * (w + l),
            flow_length_m: w.max(l),
            up,
            emissivity,
            wall_height_m: None,
        }
    }
}

/// The insert pan an ice bath is in: its footprint and depth [m] and its emissivity.
#[derive(Clone, Copy, Debug)]
struct Insert {
    footprint_m: [f64; 2],
    depth_m: f64,
    emissivity: f64,
}

impl Insert {
    /// The bath's conductance [W/K] to air at `air_k` moving at `speed_m_s` along the long
    /// side: the insert's floor facing down and its four walls, at the bath's temperature
    /// `bath_k` (the thin steel and the water's own film neglected).
    fn ua_w_k(&self, bath_k: f64, air_k: f64, speed_m_s: f64, p_pa: f64) -> Result<f64, String> {
        let [w, l] = self.footprint_m;
        let floor = Face {
            area_m2: w * l,
            perimeter_m: 2.0 * (w + l),
            flow_length_m: w.max(l),
            up: false,
            emissivity: self.emissivity,
            wall_height_m: None,
        };
        let walls = Face {
            area_m2: 2.0 * (w + l) * self.depth_m,
            wall_height_m: Some(self.depth_m),
            ..floor
        };
        Ok(
            air_h(floor, bath_k, air_k, speed_m_s, p_pa)? * floor.area_m2
                + air_h(walls, bath_k, air_k, speed_m_s, p_pa)? * walls.area_m2,
        )
    }
}

/// A blast chiller: its coil card, thermostat, cabinet and air.
#[derive(Clone, Debug)]
struct Chiller {
    card: LumpedCoolingCoilCard,
    setpoint_k: f64,
    band_k: f64,
    ua_w_k: f64,
    c_j_k: f64,
    rh: f64,
    /// Pan slides the cabinet has, when the request gives them: a batch of more pans still runs
    /// but is flagged as not fitting.
    pan_positions: Option<usize>,
}

#[derive(Clone, Debug)]
enum Kind {
    WalkIn {
        room_id: String,
    },
    Chiller(Chiller),
    /// Air that holds at a logged temperature: a large room with its door shut, as a study
    /// recorded it.
    HeldAir {
        air_k: f64,
        rh: f64,
    },
    IceBath {
        ice_kg: f64,
        water_kg: f64,
        insert: Insert,
        /// The air around the bath and over the food [K] and its relative humidity; `None`: the
        /// kitchen's.
        around: Option<(f64, f64)>,
    },
}

#[derive(Clone, Debug)]
struct Device {
    id: String,
    /// Air speed over the pans [m/s] (the kitchen's draft for an ice bath).
    air_speed_m_s: f64,
    /// Optional compiled-in offline CFD rack profile that supplied `air_speed_m_s`.
    cfd_rack_profile: Option<String>,
    kind: Kind,
}

/// `pans` pans of one product in one container.
#[derive(Clone, Copy, Debug)]
struct Load {
    product: usize,
    container: usize,
    pans: usize,
}

#[derive(Clone, Debug)]
struct Batch {
    id: String,
    device: usize,
    loads: Vec<Load>,
}

#[derive(Clone, Debug)]
enum HolderKind {
    Cabinet {
        spec: CabinetSpec,
        setpoint_k: f64,
        rh_set: Option<f64>,
        preheat_s: f64,
        /// Door openings `(at_s after loading, for_s)`.
        openings: Vec<(f64, f64)>,
    },
    Carrier {
        interior_m: [f64; 3],
        wall_r_m2_k_w: f64,
        c_j_k: f64,
        exchanges_per_h: f64,
        t0_k: f64,
    },
}

#[derive(Clone, Debug)]
struct Holder {
    id: String,
    air_speed_m_s: f64,
    kind: HolderKind,
}

#[derive(Clone, Copy, Debug)]
struct HoldCase {
    load: Load,
    holder: usize,
    hold_s: f64,
}

#[derive(Clone, Debug)]
struct Hold {
    min_k: f64,
    step_s: f64,
    holders: Vec<Holder>,
    cases: Vec<HoldCase>,
}

#[derive(Clone, Debug)]
struct Request {
    step_s: f64,
    horizon_s: f64,
    /// Time of day the pans go in [s].
    start_s: f64,
    food_emissivity: f64,
    rule: Rule,
    products: Vec<Product>,
    containers: Vec<Container>,
    devices: Vec<Device>,
    batches: Vec<Batch>,
    hold: Option<Hold>,
}

fn array<'a>(
    m: &'a BTreeMap<String, JsonValue>,
    key: &str,
    p: &str,
) -> Result<&'a [JsonValue], String> {
    match req(m, key, p)? {
        JsonValue::Array(a) => Ok(a),
        _ => Err(format!("{p}.{key} must be an array")),
    }
}

/// The `N` numbers of array `key`, each in `[lo, hi]`.
fn numbers<const N: usize>(
    m: &BTreeMap<String, JsonValue>,
    key: &str,
    p: &str,
    lo: f64,
    hi: f64,
) -> Result<[f64; N], String> {
    let a = array(m, key, p)?;
    let mut out = [0.0; N];
    if a.len() != N {
        return Err(format!("{p}.{key} must hold {N} numbers"));
    }
    for (slot, x) in out.iter_mut().zip(a) {
        match x {
            JsonValue::Number(v) if (lo..=hi).contains(v) => *slot = *v,
            _ => return Err(format!("{p}.{key} entries must be numbers in [{lo}, {hi}]")),
        }
    }
    Ok(out)
}

fn flag_in(m: &BTreeMap<String, JsonValue>, key: &str, p: &str) -> Result<bool, String> {
    match field(m, key) {
        None => Ok(false),
        Some(JsonValue::Bool(b)) => Ok(*b),
        Some(_) => Err(format!("{p}.{key} must be true or false")),
    }
}

fn id_of(m: &BTreeMap<String, JsonValue>, p: &str) -> Result<String, String> {
    let id = str_in(m, "id", p)?;
    if id.is_empty() || id.contains('|') {
        return Err(format!("{p}.id must be a non-empty string without '|'"));
    }
    Ok(id.to_owned())
}

/// The position of `id` among `ids`.
fn index_of<'a>(
    mut ids: impl Iterator<Item = &'a str>,
    id: &str,
    what: &str,
    p: &str,
) -> Result<usize, String> {
    ids.position(|x| x == id)
        .ok_or_else(|| format!("{p}: no {what} {id:?}"))
}

fn unique<'a>(ids: impl Iterator<Item = &'a str>, p: &str) -> Result<(), String> {
    let mut seen = SmallSet::new();
    for id in ids {
        if !seen.insert(id) {
            return Err(format!("{p}: id {id:?} appears twice"));
        }
    }
    Ok(())
}

fn parse_rule(v: &JsonValue, p: &str) -> Result<Rule, String> {
    let m = obj_of(v, p)?;
    let r = Rule {
        start_k: num_in(m, "start_k", p, 273.15, 380.0)?,
        stage1_k: num_in(m, "stage1_k", p, 255.0, 380.0)?,
        stage1_s: 3_600.0 * num_in(m, "stage1_h", p, 0.1, 48.0)?,
        end_k: num_in(m, "end_k", p, 250.0, 380.0)?,
        total_s: 3_600.0 * num_in(m, "total_h", p, 0.1, 72.0)?,
    };
    if !(r.start_k > r.stage1_k && r.stage1_k > r.end_k && r.total_s > r.stage1_s) {
        return Err(format!(
            "{p}: needs start_k > stage1_k > end_k and total_h > stage1_h"
        ));
    }
    Ok(r)
}

fn parse_product(
    v: &JsonValue,
    p: &str,
    cards: &mut SmallMap<String, FoodCard>,
    dir: &Path,
) -> Result<Product, String> {
    let m = obj_of(v, p)?;
    let card_id = str_in(m, "card", p)?;
    let card = if let Some(c) = cards.get(card_id) {
        c.clone()
    } else {
        let (_, t) = find_food_card(dir, card_id).map_err(|e| format!("{p}: {e}"))?;
        let c = FoodCard::parse(card_id, &t).map_err(|e| format!("{p}: {e}"))?;
        cards.insert(card_id.to_owned(), c.clone());
        c
    };
    let rho_kg_m3 = card
        .get("proximate", "rho_ref_20c")
        .map_err(|e| format!("{p}: {e}"))?;
    Ok(Product {
        id: id_of(m, p)?,
        family: ClosureFamily::parse(str_in(m, "family", p)?).map_err(|e| format!("{p}: {e}"))?,
        n_cells: whole_in(m, "n_cells", p, 4.0, 200.0)? as usize,
        t0_k: num_in(m, "t0_k", p, 273.15, 380.0)?,
        card,
        rho_kg_m3,
    })
}

fn parse_container(v: &JsonValue, p: &str) -> Result<Container, String> {
    let m = obj_of(v, p)?;
    let lid = match field(m, "lid") {
        None => None,
        Some(l) => {
            let lp = format!("{p}.lid");
            Some(num_in(obj_of(l, &lp)?, "exchanges_per_h", &lp, 0.0, 100.0)?)
        }
    };
    let c = Container {
        id: id_of(m, p)?,
        footprint_m: numbers(m, "footprint_m", p, 0.05, 2.0)?,
        pan_depth_m: num_in(m, "pan_depth_m", p, 0.005, 0.6)?,
        food_depth_m: num_in(m, "food_depth_m", p, 0.003, 0.6)?,
        emissivity: num_in(m, "emissivity", p, 0.02, 1.0)?,
        lid_exchanges_per_h: lid,
        ice_wand: flag_in(m, "ice_wand", p)?,
    };
    if c.food_depth_m > c.pan_depth_m {
        return Err(format!("{p}: food_depth_m exceeds pan_depth_m"));
    }
    if c.lid_exchanges_per_h.is_some() && c.pan_depth_m - c.food_depth_m < MIN_LID_GAP_M {
        return Err(format!(
            "{p}: a lid needs at least {MIN_LID_GAP_M} m between the food and the lid"
        ));
    }
    Ok(c)
}

/// The cooling-coil card `model` of surface pack `surface`, found by walking up from `dir`.
fn coil_card(
    dir: &Path,
    surface: &str,
    model: &str,
    p: &str,
) -> Result<LumpedCoolingCoilCard, String> {
    if surface.is_empty()
        || !surface
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
    {
        return Err(format!(
            "{p}.surface must be lowercase letters, digits and hyphens"
        ));
    }
    // Above the request, then above the working directory (absolute: "." has no parent).
    let cwd = std::env::current_dir().unwrap_or_default();
    for from in [dir, cwd.as_path()] {
        let mut at = Some(from);
        while let Some(d) = at {
            let path = d
                .join("data/matdb/kitchen-v1/surfaces")
                .join(surface)
                .join("constitutive.tsv");
            if path.is_file() {
                let tsv = std::fs::read_to_string(&path)
                    .map_err(|e| format!("{p}: cannot read {}: {e}", path.display()))?;
                return LumpedCoolingCoilCard::from_matdb_constitutive_tsv(&tsv, model)
                    .map_err(|e| format!("{p}: {surface}/{model}: {e:?}"));
            }
            at = d.parent();
        }
    }
    Err(format!(
        "{p}: no data/matdb/kitchen-v1/surfaces/{surface}/constitutive.tsv above {} or the \
         working directory {}",
        dir.display(),
        cwd.display()
    ))
}

fn parse_device(v: &JsonValue, p: &str, dir: &Path) -> Result<Device, String> {
    let m = obj_of(v, p)?;
    let kind = match str_in(m, "kind", p)? {
        "walk_in" => Kind::WalkIn {
            room_id: str_in(m, "room_id", p)?.to_owned(),
        },
        "blast_chiller" => {
            let cp = format!("{p}.coil");
            let coil = obj_of(req(m, "coil", p)?, &cp)?;
            Kind::Chiller(Chiller {
                card: coil_card(
                    dir,
                    str_in(coil, "surface", &cp)?,
                    str_in(coil, "model", &cp)?,
                    &cp,
                )?,
                setpoint_k: num_in(m, "setpoint_k", p, 230.0, 290.0)?,
                band_k: num_in(m, "band_k", p, 0.1, 10.0)?,
                ua_w_k: num_in(m, "cabinet_ua_w_k", p, 0.0, 500.0)?,
                c_j_k: num_in(m, "heat_capacity_j_k", p, 1.0e3, 1.0e8)?,
                rh: num_in(m, "air_rh", p, 0.0, 1.0)?,
                pan_positions: match field(m, "pan_positions") {
                    Some(_) => Some(whole_in(m, "pan_positions", p, 1.0, 200.0)? as usize),
                    None => None,
                },
            })
        }
        "held_air" => Kind::HeldAir {
            air_k: num_in(m, "air_k", p, 230.0, 330.0)?,
            rh: num_in(m, "air_rh", p, 0.0, 1.0)?,
        },
        "ice_bath" => Kind::IceBath {
            ice_kg: num_in(m, "ice_kg", p, 0.01, 1_000.0)?,
            water_kg: num_in(m, "water_kg", p, 0.0, 1_000.0)?,
            insert: {
                let [w, l, depth_m] = numbers(m, "insert_m", p, 0.02, 2.0)?;
                Insert {
                    footprint_m: [w, l],
                    depth_m,
                    emissivity: num_in(m, "insert_emissivity", p, 0.02, 1.0)?,
                }
            },
            around: match crate::kitchen_run::opt_num_in(m, "around_k", p, 230.0, 330.0)? {
                Some(t) => Some((t, num_in(m, "around_rh", p, 0.0, 1.0)?)),
                None => None,
            },
        },
        other => {
            return Err(format!(
                "{p}.kind {other:?} is not walk_in, blast_chiller, held_air or ice_bath"
            ));
        }
    };
    let is_blast_chiller = matches!(str_in(m, "kind", p)?, "blast_chiller");
    let cfd_rack_profile = match field(m, "cfd_rack_profile") {
        None => None,
        Some(JsonValue::String(s)) => {
            if !is_blast_chiller {
                return Err(format!(
                    "{p}.cfd_rack_profile is only admitted on kind \"blast_chiller\""
                ));
            }
            if field(m, "air_speed_m_s").is_some() {
                return Err(format!(
                    "{p}: supply either air_speed_m_s or cfd_rack_profile, not both"
                ));
            }
            Some(s.clone())
        }
        Some(_) => return Err(format!("{p}.cfd_rack_profile must be a string")),
    };
    let air_speed_m_s = match &cfd_rack_profile {
        Some(profile) => crate::kitchen_cfd_tables::blast_chiller_shelf_speed(profile)
            .map_err(|e| format!("{p}.cfd_rack_profile: {e}"))?,
        None => num_in(m, "air_speed_m_s", p, 0.0, 20.0)?,
    };
    Ok(Device {
        id: id_of(m, p)?,
        air_speed_m_s,
        cfd_rack_profile,
        kind,
    })
}

fn parse_load(
    v: &JsonValue,
    p: &str,
    products: &[Product],
    containers: &[Container],
    max_pans: f64,
) -> Result<Load, String> {
    let m = obj_of(v, p)?;
    Ok(Load {
        product: index_of(
            products.iter().map(|x| x.id.as_str()),
            str_in(m, "product", p)?,
            "product",
            p,
        )?,
        container: index_of(
            containers.iter().map(|x| x.id.as_str()),
            str_in(m, "container", p)?,
            "container",
            p,
        )?,
        pans: whole_in(m, "pans", p, 1.0, max_pans)? as usize,
    })
}

fn parse_cabinet(v: &JsonValue, p: &str) -> Result<CabinetSpec, String> {
    parse_cabinet_fields(obj_of(v, p)?, p, None)
}

/// A cabinet's construction at `p`. `calibrated` gives its door-edge conductance and fittings'
/// heat capacity, which kitchen-run calibrates from a published idle and preheat; without it they
/// are read with the rest.
pub(crate) fn parse_cabinet_fields(
    m: &BTreeMap<String, JsonValue>,
    p: &str,
    calibrated: Option<(f64, f64)>,
) -> Result<CabinetSpec, String> {
    Ok(CabinetSpec {
        interior_m: numbers(m, "interior_m", p, 0.05, 3.0)?,
        wall_m: num_in(m, "wall_m", p, 1.0e-3, 0.3)?,
        liner_m: num_in(m, "liner_m", p, 1.0e-4, 0.01)?,
        skin_m: num_in(m, "skin_m", p, 1.0e-4, 0.01)?,
        insulation_k_w_m_k: num_in(m, "insulation_k_w_m_k", p, 0.005, 2.0)?,
        insulation_rho_kg_m3: num_in(m, "insulation_rho_kg_m3", p, 1.0, 3_000.0)?,
        insulation_cp_j_kg_k: num_in(m, "insulation_cp_j_kg_k", p, 100.0, 5_000.0)?,
        fittings_j_k_m3: match calibrated {
            Some((_, fittings)) => fittings,
            None => num_in(m, "fittings_j_k_m3", p, 0.0, 1.0e7)?,
        },
        doors: whole_in(m, "doors", p, 1.0, 8.0)? as usize,
        door_m: numbers(m, "door_m", p, 0.05, 3.0)?,
        door_edge_w_m_k: match calibrated {
            Some((edge, _)) => edge,
            None => num_in(m, "door_edge_w_m_k", p, 0.0, 50.0)?,
        },
        element_w: num_in(m, "element_w", p, 0.0, 2.0e4)?,
        differential_k: num_in(m, "differential_k", p, 0.01, 20.0)?,
        skin_emissivity: num_in(m, "skin_emissivity", p, 0.0, 1.0)?,
        pan_water_kg: num_in(m, "pan_water_kg", p, 0.0, 50.0)?,
        humidity_w: num_in(m, "humidity_w", p, 0.0, 1.0e4)?,
        seal_air_kg_s: num_in(m, "seal_air_kg_s", p, 0.0, 0.1)?,
        hold_k: num_in(m, "hold_k", p, 300.0, 400.0)?,
    })
}

fn parse_holder(v: &JsonValue, p: &str) -> Result<Holder, String> {
    let m = obj_of(v, p)?;
    let kind = match str_in(m, "kind", p)? {
        "cabinet" => {
            let op = format!("{p}.door_openings");
            let mut openings = Vec::new();
            for (i, x) in array(m, "door_openings", p)?.iter().enumerate() {
                let xp = format!("{op}[{i}]");
                let o = obj_of(x, &xp)?;
                openings.push((
                    3_600.0 * num_in(o, "at_h", &xp, 0.0, 72.0)?,
                    num_in(o, "for_s", &xp, 1.0, 3_600.0)?,
                ));
            }
            HolderKind::Cabinet {
                spec: parse_cabinet(req(m, "cabinet", p)?, &format!("{p}.cabinet"))?,
                setpoint_k: num_in(m, "setpoint_k", p, 300.0, 400.0)?,
                rh_set: crate::kitchen_run::opt_num_in(m, "rh_set", p, 0.01, 0.99)?,
                preheat_s: 3_600.0 * num_in(m, "preheat_h", p, 0.1, 12.0)?,
                openings,
            }
        }
        "carrier" => HolderKind::Carrier {
            interior_m: numbers(m, "interior_m", p, 0.05, 3.0)?,
            wall_r_m2_k_w: num_in(m, "wall_r_m2_k_w", p, 0.01, 20.0)?,
            c_j_k: num_in(m, "heat_capacity_j_k", p, 1.0, 1.0e7)?,
            exchanges_per_h: num_in(m, "exchanges_per_h", p, 0.0, 100.0)?,
            t0_k: num_in(m, "t0_k", p, 250.0, 400.0)?,
        },
        other => return Err(format!("{p}.kind {other:?} is not cabinet or carrier")),
    };
    Ok(Holder {
        id: id_of(m, p)?,
        air_speed_m_s: num_in(m, "air_speed_m_s", p, 0.0, 20.0)?,
        kind,
    })
}

fn parse_hold(
    v: &JsonValue,
    p: &str,
    products: &[Product],
    containers: &[Container],
) -> Result<Hold, String> {
    let m = obj_of(v, p)?;
    let mut holders = Vec::new();
    for (i, x) in array(m, "holders", p)?.iter().enumerate() {
        holders.push(parse_holder(x, &format!("{p}.holders[{i}]"))?);
    }
    unique(
        holders.iter().map(|h| h.id.as_str()),
        &format!("{p}.holders"),
    )?;
    let mut cases = Vec::new();
    for (i, x) in array(m, "cases", p)?.iter().enumerate() {
        let xp = format!("{p}.cases[{i}]");
        let c = obj_of(x, &xp)?;
        let load = parse_load(x, &xp, products, containers, 1.0)?;
        cases.push(HoldCase {
            load,
            holder: index_of(
                holders.iter().map(|h| h.id.as_str()),
                str_in(c, "holder", &xp)?,
                "holder",
                &xp,
            )?,
            hold_s: 3_600.0 * num_in(c, "hold_h", &xp, 0.1, 24.0)?,
        });
    }
    Ok(Hold {
        min_k: num_in(m, "min_k", p, 300.0, 380.0)?,
        step_s: num_in(m, "step_s", p, 1.0, 600.0)?,
        holders,
        cases,
    })
}

fn parse_request(v: &JsonValue, dir: &Path) -> Result<Request, String> {
    let p = "operation.cooling";
    let m = obj_of(v, p)?;
    let rule = parse_rule(req(m, "rule", p)?, &format!("{p}.rule"))?;
    let mut cards = SmallMap::new();
    let mut products = Vec::new();
    for (i, x) in array(m, "products", p)?.iter().enumerate() {
        products.push(parse_product(
            x,
            &format!("{p}.products[{i}]"),
            &mut cards,
            dir,
        )?);
    }
    let mut containers = Vec::new();
    for (i, x) in array(m, "containers", p)?.iter().enumerate() {
        containers.push(parse_container(x, &format!("{p}.containers[{i}]"))?);
    }
    let mut devices = Vec::new();
    for (i, x) in array(m, "devices", p)?.iter().enumerate() {
        devices.push(parse_device(x, &format!("{p}.devices[{i}]"), dir)?);
    }
    unique(
        products.iter().map(|x| x.id.as_str()),
        &format!("{p}.products"),
    )?;
    unique(
        containers.iter().map(|x| x.id.as_str()),
        &format!("{p}.containers"),
    )?;
    unique(
        devices.iter().map(|x| x.id.as_str()),
        &format!("{p}.devices"),
    )?;
    let mut batches = Vec::new();
    if let Some(JsonValue::Array(a)) = field(m, "batches") {
        for (i, x) in a.iter().enumerate() {
            let bp = format!("{p}.batches[{i}]");
            let b = obj_of(x, &bp)?;
            let mut loads = Vec::new();
            for (j, l) in array(b, "loads", &bp)?.iter().enumerate() {
                loads.push(parse_load(
                    l,
                    &format!("{bp}.loads[{j}]"),
                    &products,
                    &containers,
                    200.0,
                )?);
            }
            batches.push(Batch {
                id: id_of(b, &bp)?,
                device: index_of(
                    devices.iter().map(|d| d.id.as_str()),
                    str_in(b, "device", &bp)?,
                    "device",
                    &bp,
                )?,
                loads,
            });
        }
    } else if field(m, "batches").is_some() {
        return Err(format!("{p}.batches must be an array"));
    }
    unique(
        batches.iter().map(|x| x.id.as_str()),
        &format!("{p}.batches"),
    )?;
    let hold = field(m, "holding")
        .map(|h| parse_hold(h, &format!("{p}.holding"), &products, &containers))
        .transpose()?;
    let horizon_s = 3_600.0 * num_in(m, "horizon_h", p, 0.5, 72.0)?;
    if horizon_s < rule.total_s {
        return Err(format!("{p}.horizon_h must cover the rule's total_h"));
    }
    Ok(Request {
        step_s: num_in(m, "step_s", p, 1.0, 600.0)?,
        horizon_s,
        start_s: 3_600.0 * num_in(m, "start_h", p, 0.0, 24.0)?,
        food_emissivity: num_in(m, "food_emissivity", p, 0.05, 1.0)?,
        rule,
        products,
        containers,
        devices,
        batches,
        hold,
    })
}

// ---------------------------------------------------------------------------------------------
// Faces
// ---------------------------------------------------------------------------------------------

/// Air film properties at `t_film_k`: conductivity [W/(m K)], Prandtl number, kinematic
/// viscosity [m^2/s] and `g beta / (nu alpha)` [1/(K m^3)] (ideal gas, `beta = 1/T`).
pub(crate) fn air_props(t_film_k: f64, p_pa: f64) -> Result<(f64, f64, f64, f64), String> {
    let a = GasState::try_new(&GasSpec::dry_air_ussa1976(), t_film_k, p_pa)
        .map_err(|e| format!("USSA 1976 dry air at {t_film_k} K: {e:?}"))?;
    let nu = a.dynamic_viscosity / a.density;
    let alpha = a.thermal_conductivity / (a.density * a.specific_heat_cp);
    Ok((
        a.thermal_conductivity,
        a.prandtl,
        nu,
        G0_M_S2 / t_film_k / (nu * alpha),
    ))
}

/// The horizontal-plate natural-convection cards for a face whose warmer side is below
/// (`unstable`) or above it.
fn plate_cards(unstable: bool) -> &'static [CorrelationId] {
    if unstable {
        &[
            CorrelationId::HorizontalPlateUnstableLaminar,
            CorrelationId::HorizontalPlateUnstableTurbulent,
        ]
    } else {
        &[CorrelationId::HorizontalPlateStable]
    }
}

/// Convective and linearized radiative coefficients `(h_conv, h_rad)` [W/(m^2 K)] between
/// `face` at `surface_k` and air at `air_k` moving along it at `speed_m_s`.
fn air_h_parts(
    face: Face,
    surface_k: f64,
    air_k: f64,
    speed_m_s: f64,
    p_pa: f64,
) -> Result<(f64, f64), String> {
    let (k, pr, nu, buoyancy) = air_props(0.5 * (surface_k + air_k), p_pa)?;
    let dt = surface_k - air_k;
    let (cards, l) = match face.wall_height_m {
        Some(h) => (&[CorrelationId::ChurchillChuVerticalPlate][..], h),
        None => (
            plate_cards((dt > 0.0) == face.up),
            face.area_m2 / face.perimeter_m,
        ),
    };
    let h_n = natural_h(cards, buoyancy * dt.abs() * l.powi(3), pr, k, l)?.unwrap_or(k / l);
    let re = speed_m_s * face.flow_length_m / nu;
    let h_f = if re >= 1.0 {
        let id = if re < 5.0e5 {
            CorrelationId::FlatPlateLaminarAverage
        } else {
            CorrelationId::FlatPlateTurbulentAverage
        };
        let n = evaluate_convection(id, CorrelationInputs::forced(re, pr))
            .map_err(|e| format!("{id:?} refused Re={re:e}, Pr={pr}: {e:?}"))?;
        n.evidence().value * k / face.flow_length_m
    } else {
        0.0
    };
    let h_c = (h_f.powi(3) + h_n.powi(3)).cbrt();
    let h_r =
        face.emissivity * SIGMA_W_M2_K4 * (surface_k.powi(2) + air_k.powi(2)) * (surface_k + air_k);
    Ok((h_c, h_r))
}

/// Convective plus linearized radiative coefficient [W/(m^2 K)] between `face` at `surface_k`
/// and air at `air_k` moving along it at `speed_m_s`.
pub(crate) fn air_h(
    face: Face,
    surface_k: f64,
    air_k: f64,
    speed_m_s: f64,
    p_pa: f64,
) -> Result<f64, String> {
    let (h_c, h_r) = air_h_parts(face, surface_k, air_k, speed_m_s, p_pa)?;
    Ok(h_c + h_r)
}

/// Natural-convection coefficient [W/(m^2 K)] of a pan floor `face` at `floor_k` in still water
/// at `water_k`, IF97 water with the IAPWS industrial viscosity and conductivity at the film
/// temperature: a floor faces down, so lighter water against it is held there (stable) and
/// denser water falls away (unstable), whichever the density maximum near 277 K makes it.
fn water_h(face: Face, floor_k: f64, water_k: f64, p_pa: f64) -> Result<f64, String> {
    let (tf, tw) = (floor_k.max(TRIPLE_K), water_k.max(TRIPLE_K));
    let film = water_liquid(p_pa, 0.5 * (tf + tw))?;
    let tr = If97TransportState::from_state(If97FluidState::Gibbs(film))
        .map_err(|e| format!("IAPWS water transport at {} K: {e}", 0.5 * (tf + tw)))?;
    let rho = film.density().value();
    let k = tr.thermal_conductivity().value();
    let nu = tr.dynamic_viscosity().value() / rho;
    let alpha = k / (rho * film.cp().value());
    let drho =
        water_liquid(p_pa, tw)?.density().value() - water_liquid(p_pa, tf)?.density().value();
    let l = face.area_m2 / face.perimeter_m;
    let ra = G0_M_S2 * drho.abs() / rho * l.powi(3) / (nu * alpha);
    Ok(natural_h(plate_cards(drho < 0.0), ra, nu / alpha, k, l)?.unwrap_or(k / l))
}

/// What the device holds a pan in for one step.
#[derive(Clone, Copy, Debug)]
struct Env {
    /// Air over the food [K], its relative humidity and speed [m/s].
    air_k: f64,
    rh: f64,
    speed_m_s: f64,
    /// The water the floor sits in [K], when it sits in water.
    water_k: Option<f64>,
}

/// A closed box the food's top sees instead of open air: its air volume, air changes per hour
/// and the air outside it.
#[derive(Clone, Copy, Debug)]
struct Enclosure {
    volume_m3: f64,
    exchanges_per_h: f64,
    outside_k: f64,
    outside_rh: f64,
}

/// Coefficient [W/(m^2 K)] from the food's top at `top_k` through a lid's gap and the lid to
/// the air of `env`.
fn lid_h(
    c: &Container,
    top_k: f64,
    env: Env,
    food_emissivity: f64,
    p_pa: f64,
) -> Result<f64, String> {
    let gap = c.pan_depth_m - c.food_depth_m;
    let lid_k = 0.5 * (top_k + env.air_k);
    let (k, pr, _, buoyancy) = air_props(0.5 * (top_k + lid_k), p_pa)?;
    let dt = top_k - lid_k;
    let conduction = k / gap;
    let layer = evaluate_convection(
        CorrelationId::HollandsHorizontalAirLayer,
        CorrelationInputs::horizontal_air_layer(
            buoyancy * dt * gap.powi(3),
            pr,
            gap / c.footprint_m[0].min(c.footprint_m[1]),
        ),
    );
    let conv = match layer {
        Ok(nu) => nu.evidence().value * k / gap,
        // A gap beyond the layer card (deeper than a tenth of the pan's width, or Ra above
        // 1e5): the food's top and the lid's underside each convect as an isolated unstable
        // plate across half the difference, in series through the gap's mixed air.
        Err(CorrelationError::OutOfDomain { .. }) if dt > 0.0 => {
            let face = c.face(true, c.emissivity);
            let l = face.area_m2 / face.perimeter_m;
            let plate = natural_h(plate_cards(true), buoyancy * 0.5 * dt * l.powi(3), pr, k, l)?
                .unwrap_or(k / l);
            (0.5 * plate).max(conduction)
        }
        // A lid warmer than the food stratifies the gap: conduction.
        Err(CorrelationError::OutOfDomain { .. }) => conduction,
        Err(e) => return Err(format!("{gap} m lid gap: {e:?}")),
    };
    let rad = SIGMA_W_M2_K4 * (top_k.powi(2) + lid_k.powi(2)) * (top_k + lid_k)
        / (1.0 / food_emissivity + 1.0 / c.emissivity - 1.0);
    let out = air_h(
        c.face(true, c.emissivity),
        lid_k,
        env.air_k,
        env.speed_m_s,
        p_pa,
    )?;
    Ok(1.0 / (1.0 / (conv + rad) + 1.0 / out))
}

/// The faces of one quarter-pan column (representing `pans * 4` symmetric columns, i.e.,
/// `1 / PAN_COLS` of the load's footprint) in container `c` for one step in `env`: the floor
/// through the pan to the air or water, the top to the air (separating convective film from
/// linearized radiation so Chilton-Colburn mass transfer uses convection only), a lid's gap, or
/// `enclosure`.
fn boundary(
    c: &Container,
    pans: usize,
    env: Env,
    body: &FoodBody,
    food_emissivity: f64,
    p_pa: f64,
    enclosure: Option<Enclosure>,
    col_share: f64,
) -> Result<Boundary, String> {
    // A one-sided slab's first cell is its floor.
    let (floor_k, top_k) = (body.core_k(), body.surface_k());
    let inner = match env.water_k {
        Some(w) => Surface::Contact {
            t_k: w,
            h_c_w_m2_k: water_h(c.face(false, 0.0), floor_k, w, p_pa)?,
        },
        None => Surface::Contact {
            t_k: env.air_k,
            h_c_w_m2_k: air_h(
                c.face(false, c.emissivity),
                floor_k,
                env.air_k,
                env.speed_m_s,
                p_pa,
            )?,
        },
    };
    let top_parts = |e: f64| air_h_parts(c.face(true, e), top_k, env.air_k, env.speed_m_s, p_pa);
    let outer = if let Some(ach) = c.lid_exchanges_per_h {
        Surface::Headspace {
            volume_m3: pans as f64 * c.area_m2() * col_share * (c.pan_depth_m - c.food_depth_m),
            t_k: env.air_k,
            h_w_m2_k: lid_h(c, top_k, env, food_emissivity, p_pa)?,
            exchanges_per_h: ach,
            outside_t_k: env.air_k,
            outside_rh: env.rh,
        }
    } else if let Some(e) = enclosure {
        let (h_c, h_r) = top_parts(food_emissivity)?;
        Surface::Headspace {
            volume_m3: e.volume_m3 * col_share,
            t_k: env.air_k,
            h_w_m2_k: h_c + h_r,
            exchanges_per_h: e.exchanges_per_h,
            outside_t_k: e.outside_k,
            outside_rh: e.outside_rh,
        }
    } else {
        let (h_c, h_r) = top_parts(food_emissivity)?;
        Surface::AirWithRadiation {
            t_k: env.air_k,
            rh: env.rh,
            h_conv_w_m2_k: h_c,
            h_rad_w_m2_k: h_r,
        }
    };
    Ok(Boundary { inner, outer, p_pa })
}

// ---------------------------------------------------------------------------------------------
// Devices
// ---------------------------------------------------------------------------------------------

/// The kitchen around the devices.
#[derive(Clone, Copy, Debug)]
struct Site {
    kitchen_k: f64,
    rh: f64,
    p_pa: f64,
    /// Heat of fusion of ice at the ice point [J/kg].
    fusion_j_kg: f64,
}

/// What the coil takes to condense a kilogram of the food's vapour out of air at `air_k`
/// [J/kg] (to deposit it as frost below the ice point).
fn vapour_latent_j_kg(air_k: f64, site: &Site) -> Result<f64, String> {
    let sat = If97SaturationPair::at_temperature(Temperature::new(air_k.max(TRIPLE_K)))
        .map_err(|e| format!("IF97 saturation at {air_k} K: {e:?}"))?;
    let fg = sat.vapor().specific_enthalpy().value() - sat.liquid().specific_enthalpy().value();
    Ok(if air_k < ICE_POINT_K {
        fg + site.fusion_j_kg
    } else {
        fg
    })
}

/// A device's air, or a bath's water, as the food loads it.
enum Medium<'a> {
    WalkIn {
        room: &'a RoomModel<'a>,
        capacity_w: &'a [f64; 24],
        start_s: f64,
        t_k: f64,
    },
    Chiller {
        chiller: &'a Chiller,
        t_k: f64,
        clamped: usize,
    },
    Held {
        t_k: f64,
        rh: f64,
    },
    Bath {
        t_k: f64,
        ice_kg: f64,
        water_kg: f64,
        insert: Insert,
        speed_m_s: f64,
        around_k: f64,
        around_rh: f64,
    },
}

impl Medium<'_> {
    /// Where a pan of `p` in `c` cooled in this medium sits for the grade-envelope label
    /// (frankensim-jm0o9.2.5): its food depth, the air of the room it cools in (an ice bath's is
    /// the air around the bath), the medium, the food and whether it is lidded. A walk-in below
    /// the ice point is a freezer.
    fn envelope_point(&self, c: &Container, p: &Product) -> EnvelopePoint {
        let (medium, room_air_k) = match self {
            Self::WalkIn { t_k, .. } if *t_k < ICE_POINT_K => ("walk_in_freezer", *t_k),
            Self::WalkIn { t_k, .. } => ("walk_in_refrigerator", *t_k),
            Self::Chiller { t_k, .. } => ("blast_chiller", *t_k),
            Self::Held { t_k, .. } => ("held_air", *t_k),
            Self::Bath { around_k, .. } => ("ice_bath", *around_k),
        };
        let covered = if c.lid_exchanges_per_h.is_some() {
            "yes"
        } else {
            "no"
        };
        EnvelopePoint::default()
            .axis("product_depth_m", c.food_depth_m)
            .axis("room_air_k", room_air_k)
            .category("medium", medium)
            .category("food_card", &p.card.id)
            .category("covered", covered)
    }

    fn t_k(&self) -> f64 {
        match self {
            Self::WalkIn { t_k, .. }
            | Self::Chiller { t_k, .. }
            | Self::Held { t_k, .. }
            | Self::Bath { t_k, .. } => *t_k,
        }
    }

    fn env(&self, speed_m_s: f64) -> Env {
        match self {
            Self::WalkIn { room, t_k, .. } => Env {
                air_k: *t_k,
                rh: room.interior_rh(),
                speed_m_s,
                water_k: None,
            },
            Self::Chiller { chiller, t_k, .. } => Env {
                air_k: *t_k,
                rh: chiller.rh,
                speed_m_s,
                water_k: None,
            },
            Self::Held { t_k, rh } => Env {
                air_k: *t_k,
                rh: *rh,
                speed_m_s,
                water_k: None,
            },
            Self::Bath {
                t_k,
                around_k,
                around_rh,
                ..
            } => Env {
                air_k: *around_k,
                rh: *around_rh,
                speed_m_s,
                water_k: Some(*t_k),
            },
        }
    }

    /// Advance `dt_s` from `elapsed_s` after loading, with heat `floor_j` and `top_j` into the
    /// food through its floors and tops [J] and `vapour_kg` of water given off.
    fn step(
        &mut self,
        site: &Site,
        elapsed_s: f64,
        floor_j: f64,
        top_j: f64,
        vapour_kg: f64,
        dt_s: f64,
    ) -> Result<(), String> {
        match self {
            Self::WalkIn {
                room,
                capacity_w,
                start_s,
                t_k,
            } => {
                let food_w = (vapour_kg * vapour_latent_j_kg(*t_k, site)? - floor_j - top_j) / dt_s;
                *t_k = room.planned_step(capacity_w, *t_k, *start_s + elapsed_s, food_w, dt_s)?;
            }
            Self::Chiller {
                chiller,
                t_k,
                clamped,
            } => {
                let food_w = (vapour_kg * vapour_latent_j_kg(*t_k, site)? - floor_j - top_j) / dt_s;
                let (lo, hi) = chiller.card.t_box_bounds_k;
                if !(lo..=hi).contains(t_k) {
                    *clamped += 1;
                }
                let (cap, _) = chiller
                    .card
                    .evaluate_capacity_and_cop(t_k.clamp(lo, hi), site.kitchen_k, site.p_pa)
                    .map_err(|e| format!("coil card {}: {e:?}", chiller.card.model_id))?;
                let gain = chiller.ua_w_k * (site.kitchen_k - *t_k) + food_w;
                let lo = chiller.setpoint_k - 0.5 * chiller.band_k;
                *t_k = thermostat(*t_k, gain, cap, chiller.c_j_k, lo, chiller.band_k, dt_s).0;
            }
            Self::Held { .. } => {}
            Self::Bath {
                t_k,
                ice_kg,
                water_kg,
                insert,
                speed_m_s,
                around_k,
                ..
            } => {
                let ua_w_k = insert.ua_w_k(*t_k, *around_k, *speed_m_s, site.p_pa)?;
                let mut q = ua_w_k * (*around_k - *t_k) * dt_s - floor_j;
                if *ice_kg > 0.0 {
                    let melt = (q / site.fusion_j_kg).clamp(-*water_kg, *ice_kg);
                    *ice_kg -= melt;
                    *water_kg += melt;
                    q -= melt * site.fusion_j_kg;
                }
                if *water_kg > 0.0 {
                    let cp = water_liquid(site.p_pa, t_k.max(TRIPLE_K))?.cp().value();
                    *t_k += q / (*water_kg * cp);
                }
            }
        }
        Ok(())
    }
}

/// Solve an `N`-point strictly diagonally dominant tridiagonal system in-place.
fn solve_tridiag<const N: usize>(
    a: &[f64; N],
    b: &[f64; N],
    c: &[f64; N],
    d: &[f64; N],
) -> [f64; N] {
    let mut cp = [0.0; N];
    let mut dp = [0.0; N];
    cp[0] = c[0] / b[0];
    dp[0] = d[0] / b[0];
    for i in 1..N {
        let denom = b[i] - a[i] * cp[i - 1];
        cp[i] = c[i] / denom;
        dp[i] = (d[i] - a[i] * dp[i - 1]) / denom;
    }
    let mut x = [0.0; N];
    x[N - 1] = dp[N - 1];
    for i in (0..N - 1).rev() {
        x[i] = dp[i] - cp[i] * x[i + 1];
    }
    x
}

/// Net energy and moisture transferred across all six faces of a 3-D hotel pan in one step.
#[derive(Clone, Copy, Debug, Default)]
struct PanStep3d {
    floor_j: f64,
    top_j: f64,
    side_j: f64,
    vapour_kg: f64,
    condensed_kg: f64,
}

/// One load in a device: a `PAN_NX x PAN_NY` symmetric quarter-pan grid of vertical porous
/// columns coupled by conservative implicit lateral conduction to the pan's four vertical
/// stainless side walls, and its trace `[s, core K, extreme K]`.
struct PanRun {
    load: Load,
    food_kg: f64,
    cols: Vec<FoodBody>,
    trace: Vec<[f64; 3]>,
    /// The food body's largest relative enthalpy and mass defects over the steps.
    max_enthalpy_defect: f64,
    max_mass_defect: f64,
}

impl PanRun {
    fn center_k(&self) -> f64 {
        self.cols[0].slab_temperature_at_k(0.5)
    }

    fn warmest_k(&self) -> f64 {
        self.cols
            .iter()
            .map(FoodBody::warmest_k)
            .fold(f64::NEG_INFINITY, f64::max)
    }

    fn coldest_k(&self) -> f64 {
        self.cols
            .iter()
            .map(FoodBody::coldest_k)
            .fold(f64::INFINITY, f64::min)
    }

    /// Advance all `PAN_NX x PAN_NY` vertical columns by `dt_s`, coupling neighboring columns and
    /// the four vertical stainless side walls via conservative implicit X and Y tridiagonal sweeps.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn step_3d(
        &mut self,
        c: &Container,
        product_id: &str,
        env: Env,
        food_emissivity: f64,
        p_pa: f64,
        enclosure: Option<Enclosure>,
        dt_s: f64,
        cx: &Cx<'_>,
    ) -> Result<PanStep3d, String> {
        let [w, l] = c.footprint_m;
        let dx = (0.5 * w) / PAN_NX as f64;
        let dy = (0.5 * l) / PAN_NY as f64;
        let a_col = dx * dy;
        let nz = self.cols[0].state().cells.len();

        // Area-weighted mean wall-adjacent food temperatures for the long (x = W/2) and short
        // (y = L/2) vertical stainless steel walls.
        let (mut twx_num, mut twx_den) = (0.0, 0.0);
        for j in 0..PAN_NY {
            let col = &self.cols[(PAN_NX - 1) * PAN_NY + j];
            for cell in &col.state().cells {
                let dz = cell.volume_m3 / a_col;
                let area = dy * dz;
                twx_num += cell.temperature_k * area;
                twx_den += area;
            }
        }
        let twx = twx_num / twx_den.max(1.0e-15);

        let (mut twy_num, mut twy_den) = (0.0, 0.0);
        for i in 0..PAN_NX {
            let col = &self.cols[i * PAN_NY + (PAN_NY - 1)];
            for cell in &col.state().cells {
                let dz = cell.volume_m3 / a_col;
                let area = dx * dz;
                twy_num += cell.temperature_k * area;
                twy_den += area;
            }
        }
        let twy = twy_num / twy_den.max(1.0e-15);

        let wall_h = c.food_depth_m;
        let wall_x_face = Face {
            area_m2: l * wall_h,
            perimeter_m: 2.0 * (l + wall_h),
            flow_length_m: l,
            up: false,
            emissivity: c.emissivity,
            wall_height_m: Some(wall_h),
        };
        let wall_y_face = Face {
            area_m2: w * wall_h,
            perimeter_m: 2.0 * (w + wall_h),
            flow_length_m: w,
            up: false,
            emissivity: c.emissivity,
            wall_height_m: Some(wall_h),
        };
        let h_wall_x = air_h(wall_x_face, twx, env.air_k, env.speed_m_s, p_pa)?;
        let h_wall_y = air_h(wall_y_face, twy, env.air_k, env.speed_m_s, p_pa)?;

        // Compute exact conservative lateral heat loads `q_piece[col][k]` [W per representative
        // quarter-pan column] via implicit-BE X and Y tridiagonal sweeps at each vertical layer `k`.
        let mut q_piece = vec![vec![0.0_f64; nz]; PAN_COLS];
        let mut side_j = 0.0;
        let col_scale = self.cols[0].scale();

        for k in 0..nz {
            let mut t_grid = [[0.0_f64; PAN_NY]; PAN_NX];
            let mut k_grid = [[0.0_f64; PAN_NY]; PAN_NX];
            let mut c_grid = [[0.0_f64; PAN_NY]; PAN_NX];
            let mut dz_grid = [[0.0_f64; PAN_NY]; PAN_NX];
            for i in 0..PAN_NX {
                for j in 0..PAN_NY {
                    let col = &self.cols[i * PAN_NY + j];
                    let cell = &col.state().cells[k];
                    let tk = cell.temperature_k;
                    t_grid[i][j] = tk;
                    k_grid[i][j] = col.solver().cell_thermal_conductivity_w_m_k(cell, tk);
                    c_grid[i][j] = col.solver().cell_heat_capacity_j_k(cell, tk).max(1.0e-12);
                    dz_grid[i][j] = cell.volume_m3 / a_col;
                }
            }

            // 1. Implicit X sweep (along short half-axis `[0, W/2]`).
            let mut tx_grid = [[0.0_f64; PAN_NY]; PAN_NX];
            for j in 0..PAN_NY {
                let mut gx = [0.0_f64; PAN_NX - 1];
                for i in 0..PAN_NX - 1 {
                    let k_harm =
                        2.0 * k_grid[i][j] * k_grid[i + 1][j] / (k_grid[i][j] + k_grid[i + 1][j]);
                    let dz_face = 0.5 * (dz_grid[i][j] + dz_grid[i + 1][j]);
                    gx[i] = k_harm * (dy * dz_face) / dx;
                }
                let u_wx = 1.0 / (0.5 * dx / k_grid[PAN_NX - 1][j] + 1.0 / h_wall_x);
                let g_wx = u_wx * (dy * dz_grid[PAN_NX - 1][j]);

                let mut a = [0.0_f64; PAN_NX];
                let mut b = [0.0_f64; PAN_NX];
                let mut cu = [0.0_f64; PAN_NX];
                let mut rhs = [0.0_f64; PAN_NX];
                for i in 0..PAN_NX {
                    let cap_dt = c_grid[i][j] / dt_s;
                    let left = if i > 0 { gx[i - 1] } else { 0.0 };
                    let right = if i + 1 < PAN_NX { gx[i] } else { 0.0 };
                    a[i] = -left;
                    cu[i] = -right;
                    b[i] = cap_dt + left + right;
                    rhs[i] = cap_dt * t_grid[i][j];
                }
                b[PAN_NX - 1] += g_wx;
                rhs[PAN_NX - 1] += g_wx * env.air_k;
                let tx = solve_tridiag(&a, &b, &cu, &rhs);
                for i in 0..PAN_NX {
                    tx_grid[i][j] = tx[i];
                }
                for i in 0..PAN_NX - 1 {
                    let f = gx[i] * (tx[i + 1] - tx[i]);
                    q_piece[i * PAN_NY + j][k] += f;
                    q_piece[(i + 1) * PAN_NY + j][k] -= f;
                }
                let f_wx = g_wx * (env.air_k - tx[PAN_NX - 1]);
                q_piece[(PAN_NX - 1) * PAN_NY + j][k] += f_wx;
                side_j += col_scale * f_wx * dt_s;
            }

            // 2. Implicit Y sweep (along long half-axis `[0, L/2]`).
            for i in 0..PAN_NX {
                let mut gy = [0.0_f64; PAN_NY - 1];
                for j in 0..PAN_NY - 1 {
                    let k_harm =
                        2.0 * k_grid[i][j] * k_grid[i][j + 1] / (k_grid[i][j] + k_grid[i][j + 1]);
                    let dz_face = 0.5 * (dz_grid[i][j] + dz_grid[i][j + 1]);
                    gy[j] = k_harm * (dx * dz_face) / dy;
                }
                let u_wy = 1.0 / (0.5 * dy / k_grid[i][PAN_NY - 1] + 1.0 / h_wall_y);
                let g_wy = u_wy * (dx * dz_grid[i][PAN_NY - 1]);

                let mut a = [0.0_f64; PAN_NY];
                let mut b = [0.0_f64; PAN_NY];
                let mut cu = [0.0_f64; PAN_NY];
                let mut rhs = [0.0_f64; PAN_NY];
                for j in 0..PAN_NY {
                    let cap_dt = c_grid[i][j] / dt_s;
                    let left = if j > 0 { gy[j - 1] } else { 0.0 };
                    let right = if j + 1 < PAN_NY { gy[j] } else { 0.0 };
                    a[j] = -left;
                    cu[j] = -right;
                    b[j] = cap_dt + left + right;
                    rhs[j] = cap_dt * tx_grid[i][j];
                }
                b[PAN_NY - 1] += g_wy;
                rhs[PAN_NY - 1] += g_wy * env.air_k;
                let ty = solve_tridiag(&a, &b, &cu, &rhs);
                for j in 0..PAN_NY - 1 {
                    let f = gy[j] * (ty[j + 1] - ty[j]);
                    q_piece[i * PAN_NY + j][k] += f;
                    q_piece[i * PAN_NY + (j + 1)][k] -= f;
                }
                let f_wy = g_wy * (env.air_k - ty[PAN_NY - 1]);
                q_piece[i * PAN_NY + (PAN_NY - 1)][k] += f_wy;
                side_j += col_scale * f_wy * dt_s;
            }
        }

        let col_share = 1.0 / PAN_COLS as f64;
        let mut out = PanStep3d {
            side_j,
            ..PanStep3d::default()
        };
        for (idx, col) in self.cols.iter_mut().enumerate() {
            let b = boundary(
                c,
                self.load.pans,
                env,
                col,
                food_emissivity,
                p_pa,
                enclosure,
                col_share,
            )?;
            let s = col
                .step_with_volumetric_heat(dt_s, b, Some(&q_piece[idx]), cx)
                .map_err(|e| format!("product {product_id}: {e}"))?;
            out.floor_j += s.inner_heat_in_j;
            out.top_j += s.outer_heat_in_j;
            out.vapour_kg += s.water_out_kg;
            out.condensed_kg += s.condensed_kg;
            self.max_enthalpy_defect = self.max_enthalpy_defect.max(s.enthalpy_defect.abs());
            self.max_mass_defect = self.max_mass_defect.max(s.mass_defect.abs());
        }
        Ok(out)
    }
}

/// A load's representative full-pan food body spec (used for bulk specific heat) and its mass [kg].
fn pan_spec(r: &Request, load: Load) -> (FoodSpec, f64) {
    let (p, c) = (&r.products[load.product], &r.containers[load.container]);
    let spec = FoodSpec {
        card: p.card.clone(),
        family: p.family,
        geometry: FoodGeometry::Slab {
            thickness_m: c.food_depth_m,
            area_m2: c.area_m2(),
            both_faces: false,
        },
        n_cells: p.n_cells,
    };
    (
        spec,
        load.pans as f64 * p.rho_kg_m3 * c.area_m2() * c.food_depth_m,
    )
}

fn pan_run(r: &Request, load: Load, worst: fn(&PanRun) -> f64) -> Result<PanRun, String> {
    let (p, c) = (&r.products[load.product], &r.containers[load.container]);
    let (_, food_kg) = pan_spec(r, load);
    let col_area_m2 = c.area_m2() / (4.0 * PAN_COLS as f64);
    let col_mass_kg = food_kg / PAN_COLS as f64;
    let col_spec = FoodSpec {
        card: p.card.clone(),
        family: p.family,
        geometry: FoodGeometry::Slab {
            thickness_m: c.food_depth_m,
            area_m2: col_area_m2,
            both_faces: false,
        },
        n_cells: p.n_cells,
    };
    let template = FoodBody::new(&col_spec, p.t0_k, col_mass_kg)
        .map_err(|e| format!("product {}: {e}", p.id))?;
    let cols = vec![template; PAN_COLS];
    let mut pan = PanRun {
        load,
        food_kg,
        cols,
        trace: Vec::new(),
        max_enthalpy_defect: 0.0,
        max_mass_defect: 0.0,
    };
    let first = [0.0, pan.center_k(), worst(&pan)];
    pan.trace.push(first);
    Ok(pan)
}

/// What a device did with its loads.
struct DeviceRun {
    start_k: f64,
    peak_k: f64,
    clamped: usize,
    ice_left_kg: Option<f64>,
    pans: Vec<PanRun>,
}

/// `loads` in `medium` together to the horizon, or (`stop_at_end`) until every load's warmest
/// point reaches the rule's end temperature.
fn run_device(
    r: &Request,
    site: &Site,
    speed_m_s: f64,
    mut medium: Medium<'_>,
    loads: &[Load],
    stop_at_end: bool,
    cx: &Cx<'_>,
) -> Result<DeviceRun, String> {
    let mut pans = loads
        .iter()
        .map(|&l| pan_run(r, l, PanRun::warmest_k))
        .collect::<Result<Vec<_>, String>>()?;
    let start_k = medium.t_k();
    let mut peak_k = start_k;
    let steps = (r.horizon_s / r.step_s).ceil() as usize;
    for n in 0..steps {
        let t0 = n as f64 * r.step_s;
        let dt = r.step_s.min(r.horizon_s - t0);
        let env = medium.env(speed_m_s);
        let (mut floor_j, mut air_j, mut vapour_kg) = (0.0, 0.0, 0.0);
        for pan in &mut pans {
            let c = &r.containers[pan.load.container];
            let pid = &r.products[pan.load.product].id;
            let s = pan.step_3d(c, pid, env, r.food_emissivity, site.p_pa, None, dt, cx)?;
            floor_j += s.floor_j;
            air_j += s.top_j + s.side_j;
            vapour_kg += s.vapour_kg;
            pan.trace.push([t0 + dt, pan.center_k(), pan.warmest_k()]);
        }
        if matches!(medium, Medium::Bath { .. }) {
            // The top and vertical walls sit in the surrounding room air, not the bath water.
            medium.step(site, t0, floor_j, 0.0, 0.0, dt)?;
        } else {
            medium.step(site, t0, floor_j, air_j, vapour_kg, dt)?;
        }
        peak_k = peak_k.max(medium.t_k());
        if stop_at_end && pans.iter().all(|p| p.warmest_k() <= r.rule.end_k) {
            break;
        }
    }
    let (clamped, ice_left_kg) = match medium {
        Medium::Chiller { clamped, .. } => (clamped, None),
        Medium::Bath { ice_kg, .. } => (0, Some(ice_kg)),
        Medium::WalkIn { .. } | Medium::Held { .. } => (0, None),
    };
    Ok(DeviceRun {
        start_k,
        peak_k,
        clamped,
        ice_left_kg,
        pans,
    })
}

// ---------------------------------------------------------------------------------------------
// Stages
// ---------------------------------------------------------------------------------------------

/// When column `col` of `trace` first reaches `level` going down [s], linear between samples;
/// the first sample's time when it starts at or below it.
fn reached(trace: &[[f64; 3]], col: usize, level: f64) -> Option<f64> {
    let first = trace.first()?;
    if first[col] <= level {
        return Some(first[0]);
    }
    trace.windows(2).find(|w| w[1][col] <= level).map(|w| {
        let (a, b) = (w[0], w[1]);
        a[0] + (b[0] - a[0]) * (a[col] - level) / (a[col] - b[col])
    })
}

/// When column `col` of `trace` first drops below `level` [s], linear between samples; `None`
/// when it never does.
fn dropped(trace: &[[f64; 3]], col: usize, level: f64) -> Option<f64> {
    let first = trace.first()?;
    if first[col] < level {
        return Some(first[0]);
    }
    trace.windows(2).find(|w| w[1][col] < level).map(|w| {
        let (a, b) = (w[0], w[1]);
        a[0] + (b[0] - a[0]) * (a[col] - level) / (a[col] - b[col])
    })
}

/// Stage times of one point: start to the stage-1 temperature, and start to the end
/// temperature [s].
#[derive(Clone, Copy, Debug, Default)]
struct Stages {
    stage1_s: Option<f64>,
    total_s: Option<f64>,
}

fn stages(trace: &[[f64; 3]], col: usize, rule: &Rule) -> Stages {
    let Some(start) = reached(trace, col, rule.start_k) else {
        return Stages::default();
    };
    Stages {
        stage1_s: reached(trace, col, rule.stage1_k).map(|t| t - start),
        total_s: reached(trace, col, rule.end_k).map(|t| t - start),
    }
}

fn passes(s: Stages, rule: &Rule) -> bool {
    matches!((s.stage1_s, s.total_s), (Some(a), Some(b)) if a <= rule.stage1_s && b <= rule.total_s)
}

fn minutes(s: Option<f64>) -> JsonValue {
    s.map_or(JsonValue::Null, |x| num(round3(x / 60.0)))
}

fn stages_json(s: Stages) -> JsonValue {
    object(vec![
        ("stage1_min", minutes(s.stage1_s)),
        ("total_min", minutes(s.total_s)),
    ])
}

/// A load's report fields and whether it passes.
fn load_fields(r: &Request, pan: &PanRun) -> (Vec<(&'static str, JsonValue)>, bool) {
    let core = stages(&pan.trace, 1, &r.rule);
    let worst = stages(&pan.trace, 2, &r.rule);
    let ok = passes(worst, &r.rule);
    let margin =
        |t: Option<f64>, limit: f64| t.map_or(JsonValue::Null, |t| num(round3((limit - t) / 60.0)));
    let c = &r.containers[pan.load.container];
    (
        vec![
            ("product", text(&r.products[pan.load.product].id)),
            ("container", text(&c.id)),
            ("pans", num(pan.load.pans as f64)),
            ("food_depth_m", num(c.food_depth_m)),
            ("lid", JsonValue::Bool(c.lid_exchanges_per_h.is_some())),
            ("food_kg", num(round3(pan.food_kg))),
            ("core", stages_json(core)),
            ("worst", stages_json(worst)),
            ("stage1_margin_min", margin(worst.stage1_s, r.rule.stage1_s)),
            ("total_margin_min", margin(worst.total_s, r.rule.total_s)),
            ("passes", JsonValue::Bool(ok)),
        ],
        ok,
    )
}

/// `h:mm`.
fn hm(s: f64) -> String {
    let m = (s / 60.0).round() as i64;
    format!("{}:{:02}", m / 60, m % 60)
}

/// One product, container and device run alone.
struct Single {
    load: Load,
    device: usize,
    worst: Stages,
    passes: bool,
}

/// The procedure card of product `pi`: the rule in the operator's terms, then for each device
/// the deepest requested container that passes, or the closest miss.
fn card(r: &Request, pi: usize, singles: &[Single]) -> JsonValue {
    let f = |k: f64| k_to_f(k).round();
    let rule = &r.rule;
    let mut lines = vec![format!(
        "{}: start the clock when the centre reads {} F; it must read {} F or below within {} \
         and {} F or below within {}.",
        r.products[pi].id,
        f(rule.start_k),
        f(rule.stage1_k),
        hm(rule.stage1_s),
        f(rule.end_k),
        hm(rule.total_s),
    )];
    for (di, d) in r.devices.iter().enumerate() {
        let tried: Vec<&Single> = singles
            .iter()
            .filter(|s| s.load.product == pi && s.device == di)
            .collect();
        if tried.is_empty() {
            continue;
        }
        let pass = tried.iter().filter(|s| s.passes).max_by(|a, b| {
            let (ca, cb) = (
                &r.containers[a.load.container],
                &r.containers[b.load.container],
            );
            ca.food_depth_m.total_cmp(&cb.food_depth_m)
        });
        let line = if let Some(s) = pass {
            let c = &r.containers[s.load.container];
            format!(
                "{}: {} at most {:.1} in deep{}: expect {} F at about {} and {} F at about {}; \
                 probe the centre at {} and at {}.",
                d.id,
                c.id,
                c.food_depth_m / INCH_M,
                if c.lid_exchanges_per_h.is_some() {
                    ", lidded"
                } else {
                    ", uncovered"
                },
                f(rule.stage1_k),
                s.worst.stage1_s.map_or_else(String::new, hm),
                f(rule.end_k),
                s.worst.total_s.map_or_else(String::new, hm),
                hm(rule.stage1_s),
                hm(rule.total_s),
            )
        } else {
            let shallowest = tried
                .iter()
                .min_by(|a, b| {
                    let (ca, cb) = (
                        &r.containers[a.load.container],
                        &r.containers[b.load.container],
                    );
                    ca.food_depth_m.total_cmp(&cb.food_depth_m)
                })
                .map(|s| &r.containers[s.load.container]);
            format!(
                "{}: none of the requested containers passes, the shallowest ({}) included; do \
                 not cool this product here.",
                d.id,
                shallowest.map_or("", |c| c.id.as_str()),
            )
        };
        lines.push(line);
    }
    object(vec![
        ("product", text(&r.products[pi].id)),
        (
            "lines",
            JsonValue::Array(lines.iter().map(|l| text(l)).collect()),
        ),
    ])
}

// ---------------------------------------------------------------------------------------------
// Hot holding
// ---------------------------------------------------------------------------------------------

/// A holding case's outcome: the food's trace `[s, core K, coldest K]` from loading, the
/// holder's lowest air [K] and a cabinet's mean element draw over the hold [W] (`None` for a
/// passive carrier); `Err` names why it is not computed.
type HoldOutcome = Result<(Vec<[f64; 3]>, f64, Option<f64>), String>;

/// One holding case (see [`HoldOutcome`]); the outer `Err` is a model failure.
fn hold_run(
    r: &Request,
    h: &Hold,
    case: &HoldCase,
    site: &Site,
    cx: &Cx<'_>,
) -> Result<HoldOutcome, String> {
    let holder = &h.holders[case.holder];
    let c = &r.containers[case.load.container];
    let pid = &r.products[case.load.product].id;
    let mut pan = pan_run(r, case.load, PanRun::coldest_k)?;
    let mut low = f64::INFINITY;
    // A cabinet's mean element draw over the hold [W]; a passive carrier draws none.
    let mut draw_w = None;
    let push = |pan: &mut PanRun, t: f64| {
        let row = [t, pan.center_k(), pan.coldest_k()];
        pan.trace.push(row);
    };
    match &holder.kind {
        HolderKind::Cabinet {
            spec,
            setpoint_k,
            rh_set,
            preheat_s,
            openings,
        } => {
            let mut day = CabinetDay {
                room: MoistAirState::new(site.kitchen_k, site.rh),
                p_pa: site.p_pa,
                horizon_s: *preheat_s,
                step_s: h.step_s,
                setpoint_k: *setpoint_k,
                openings: Vec::new(),
                rh_set: *rh_set,
            };
            let warm = run_cabinet(spec, &day).map_err(|e| format!("holder {}: {e}", holder.id))?;
            let Some(ready) = warm.ready_s else {
                return Ok(Err(format!(
                    "holder {} does not reach its set point within preheat_h",
                    holder.id
                )));
            };
            let load_s = (ready / h.step_s).ceil() * h.step_s;
            day.horizon_s = load_s + case.hold_s;
            day.openings = openings.iter().map(|&(at, d)| (load_s + at, d)).collect();
            let run = run_cabinet(spec, &day).map_err(|e| format!("holder {}: {e}", holder.id))?;
            let mut prev = 0.0_f64;
            let mut held_j = 0.0;
            for (i, &t) in run.t_s.iter().enumerate() {
                if t > load_s + 1.0e-9 {
                    held_j += run.element_w[i] * (t - prev.max(load_s));
                    let env = Env {
                        air_k: run.inside_k[i],
                        rh: run.rh[i],
                        speed_m_s: holder.air_speed_m_s,
                        water_k: None,
                    };
                    let dt = t - prev.max(load_s);
                    pan.step_3d(c, pid, env, r.food_emissivity, site.p_pa, None, dt, cx)?;
                    push(&mut pan, t - load_s);
                    low = low.min(run.inside_k[i]);
                }
                prev = t;
            }
            if case.hold_s > 0.0 {
                draw_w = Some(held_j / case.hold_s);
            }
        }
        HolderKind::Carrier {
            interior_m,
            wall_r_m2_k_w,
            c_j_k,
            exchanges_per_h,
            t0_k,
        } => {
            let [w, d, ht] = *interior_m;
            let volume = w * d * ht;
            let food_volume = c.area_m2() * c.food_depth_m;
            if food_volume >= volume {
                return Ok(Err(format!(
                    "holder {}: the food fills the carrier",
                    holder.id
                )));
            }
            let air = GasState::try_new(&GasSpec::dry_air_ussa1976(), site.kitchen_k, site.p_pa)
                .map_err(|e| format!("kitchen air: {e:?}"))?;
            let g = 2.0 * (w * d + w * ht + d * ht) / wall_r_m2_k_w
                + exchanges_per_h / 3_600.0 * volume * air.density * air.specific_heat_cp;
            let enclosure = Enclosure {
                volume_m3: volume - food_volume,
                exchanges_per_h: *exchanges_per_h,
                outside_k: site.kitchen_k,
                outside_rh: site.rh,
            };
            let mut t_box = *t0_k;
            let steps = (case.hold_s / h.step_s).ceil() as usize;
            for n in 0..steps {
                let t0 = n as f64 * h.step_s;
                let dt = h.step_s.min(case.hold_s - t0);
                let env = Env {
                    air_k: t_box,
                    rh: site.rh,
                    speed_m_s: holder.air_speed_m_s,
                    water_k: None,
                };
                let s = pan.step_3d(
                    c,
                    pid,
                    env,
                    r.food_emissivity,
                    site.p_pa,
                    Some(enclosure),
                    dt,
                    cx,
                )?;
                let heat_in_j = s.floor_j + s.top_j + s.side_j;
                let q = s.condensed_kg * vapour_latent_j_kg(t_box, site)? - heat_in_j;
                t_box = (c_j_k * t_box + q + g * dt * site.kitchen_k) / (c_j_k + g * dt);
                push(&mut pan, t0 + dt);
                low = low.min(t_box);
            }
        }
    }
    Ok(Ok((pan.trace, low, draw_w)))
}

/// Where a holder sits for the grade-envelope label (frankensim-jm0o9.2.5): a cabinet at its
/// rated input (element and humidifier), its interior volume and the hold's mean element draw
/// over that input, dry or humidified; a passive carrier at no input, so no F2140 cabinet's
/// envelope holds it. A humidified cabinet is outside the dry tests' envelopes by category.
fn holder_envelope_point(holder: &Holder, draw_w: Option<f64>) -> EnvelopePoint {
    match &holder.kind {
        HolderKind::Cabinet { spec, rh_set, .. } => {
            let input_w = spec.element_w + spec.humidity_w;
            let [w, d, ht] = spec.interior_m;
            let humidity = if rh_set.is_some() || spec.humidity_w > 0.0 {
                "humidified"
            } else {
                "dry"
            };
            let point = EnvelopePoint::default()
                .axis("input_w", input_w)
                .axis("volume_m3", w * d * ht)
                .category("humidity_hardware", humidity);
            match draw_w {
                Some(draw) if input_w > 0.0 => point.axis("holding_draw_fraction", draw / input_w),
                _ => point,
            }
        }
        HolderKind::Carrier { interior_m, .. } => {
            let [w, d, ht] = *interior_m;
            EnvelopePoint::default()
                .axis("input_w", 0.0)
                .axis("volume_m3", w * d * ht)
                .category("humidity_hardware", "dry")
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Report
// ---------------------------------------------------------------------------------------------

/// A device's air ready to load, or `None` when its room is not computed.
fn medium<'a>(
    r: &'a Request,
    rooms: &'a SmallMap<usize, (RoomModel<'a>, [f64; 24])>,
    site: &Site,
    i: usize,
) -> Option<Medium<'a>> {
    match &r.devices[i].kind {
        Kind::WalkIn { .. } => rooms.get(&i).map(|(room, capacity_w)| Medium::WalkIn {
            room,
            capacity_w,
            start_s: r.start_s,
            t_k: room.physics().setpoint_k,
        }),
        Kind::Chiller(c) => Some(Medium::Chiller {
            chiller: c,
            t_k: c.setpoint_k,
            clamped: 0,
        }),
        Kind::HeldAir { air_k, rh } => Some(Medium::Held {
            t_k: *air_k,
            rh: *rh,
        }),
        Kind::IceBath {
            ice_kg,
            water_kg,
            insert,
            around,
        } => {
            let (around_k, around_rh) = around.unwrap_or((site.kitchen_k, site.rh));
            Some(Medium::Bath {
                t_k: ICE_POINT_K,
                ice_kg: *ice_kg,
                water_kg: *water_kg,
                insert: *insert,
                speed_m_s: r.devices[i].air_speed_m_s,
                around_k,
                around_rh,
            })
        }
    }
}

/// The air of the kitchen a device stands in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ambient {
    /// Air temperature [K].
    pub t_k: f64,
    /// Relative humidity.
    pub rh: f64,
    /// Barometric pressure [Pa].
    pub p_pa: f64,
}

/// One pan's cooling log, for grading against a probe's: the core (mid-depth at the pan's
/// centre) and the warmest point at every step from loading.
#[derive(Clone, Debug, PartialEq)]
pub struct PanTrace {
    /// Time from loading [s].
    pub t_s: Vec<f64>,
    /// Core temperature [K].
    pub core_k: Vec<f64>,
    /// Warmest point's temperature [K].
    pub worst_k: Vec<f64>,
    /// Food in the pan [kg].
    pub food_kg: f64,
    /// The food's mean specific heat between the rule's start and end temperatures [J/(kg K)]:
    /// the card's enthalpy difference of the load held uniform at each.
    pub cp_j_kg_k: f64,
    /// The device's air (a bath's water) at loading [K].
    pub air_start_k: f64,
    /// The device's air (a bath's water) at its warmest [K].
    pub air_peak_k: f64,
    /// Ice left in a bath at the horizon [kg].
    pub ice_left_kg: Option<f64>,
    /// The food body's largest relative enthalpy defect over the steps.
    pub max_enthalpy_defect: f64,
    /// The food body's largest relative mass defect over the steps.
    pub max_mass_defect: f64,
}

/// One pan of `product` in `container` alone in `device`, all ids of the `operation.cooling`
/// object `cooling`, in a kitchen of `ambient`, run to the request's horizon. A walk-in device
/// needs the assembly's cold rooms and is refused here; a held-air device stands in for a room
/// whose air was logged.
///
/// # Errors
/// A malformed request, an unknown id, a walk-in device, or a model refusing a state.
pub fn pan_trace(
    cooling: &JsonValue,
    product: &str,
    container: &str,
    device: &str,
    ambient: Ambient,
    dir: &Path,
) -> Result<PanTrace, String> {
    let r = parse_request(cooling, dir)?;
    let site = Site {
        kitchen_k: ambient.t_k,
        rh: ambient.rh,
        p_pa: ambient.p_pa,
        fusion_j_kg: ChoiOkosTable::ashrae_1986().latent_heat_fusion(0.0),
    };
    let p = "pan_trace";
    let load = Load {
        product: index_of(
            r.products.iter().map(|x| x.id.as_str()),
            product,
            "product",
            p,
        )?,
        container: index_of(
            r.containers.iter().map(|x| x.id.as_str()),
            container,
            "container",
            p,
        )?,
        pans: 1,
    };
    let di = index_of(r.devices.iter().map(|x| x.id.as_str()), device, "device", p)?;
    let rooms = SmallMap::new();
    let m = medium(&r, &rooms, &site, di).ok_or_else(|| {
        format!("{p}: device {device} is a walk-in, which needs the assembly's cold rooms")
    })?;
    let run = with_cx(SEED, |cx| {
        run_device(
            &r,
            &site,
            r.devices[di].air_speed_m_s,
            m,
            &[load],
            false,
            cx,
        )
    })?;
    let pan = &run.pans[0];
    let (spec, food_kg) = pan_spec(&r, load);
    let held = |t_k: f64| {
        FoodBody::new(&spec, t_k, food_kg)
            .map(|b| b.enthalpy_j())
            .map_err(|e| format!("{p}: product {product} at {t_k} K: {e}"))
    };
    let (hi_k, lo_k) = (r.rule.start_k, r.rule.end_k);
    Ok(PanTrace {
        t_s: pan.trace.iter().map(|x| x[0]).collect(),
        core_k: pan.trace.iter().map(|x| x[1]).collect(),
        worst_k: pan.trace.iter().map(|x| x[2]).collect(),
        food_kg: pan.food_kg,
        cp_j_kg_k: (held(hi_k)? - held(lo_k)?) / (food_kg * (hi_k - lo_k)),
        air_start_k: run.start_k,
        air_peak_k: run.peak_k,
        ice_left_kg: run.ice_left_kg,
        max_enthalpy_defect: pan.max_enthalpy_defect,
        max_mass_defect: pan.max_mass_defect,
    })
}

/// The `cooling` section, when `operation.cooling` is present.
///
/// # Errors
/// A malformed request, or a model refuses a state.
pub(crate) fn section(
    operation: Option<&JsonValue>,
    assembly: &KitchenAssembly,
    doors: &SmallMap<String, Door>,
    month: Option<&OperatingMonth>,
    dir: &Path,
) -> Result<Option<JsonValue>, String> {
    let Some(JsonValue::Object(op)) = operation else {
        return Ok(None);
    };
    let Some(v) = field(op, "cooling") else {
        return Ok(None);
    };
    let r = parse_request(v, dir)?;
    let site = Site {
        kitchen_k: assembly.ambient.t_amb_k,
        rh: assembly.ambient.rh_amb,
        p_pa: assembly.ambient.barometric_pressure_pa,
        fusion_j_kg: ChoiOkosTable::ashrae_1986().latent_heat_fusion(0.0),
    };
    let mut not_computed = Vec::new();
    let mut rooms = SmallMap::new();
    for (i, d) in r.devices.iter().enumerate() {
        if let Kind::WalkIn { room_id } = &d.kind {
            let built = room_model(operation, assembly, doors, month, dir, room_id)
                .and_then(|m| m.planned_capacity_w().map(|capacity_w| (m, capacity_w)));
            match built {
                Ok(room) => {
                    rooms.insert(i, room);
                }
                Err(e) => not_computed.push(format!("cooling.devices[{}]: {e}", d.id)),
            }
        }
    }
    for c in r.containers.iter().filter(|c| c.ice_wand) {
        not_computed.push(format!(
            "cooling.containers[{}]: an ice wand is not modelled; its runs are left out",
            c.id
        ));
    }
    // A run's grade is lent only when every pan in it satisfies the 1-D pan-cooling
    // lateral-conduction bound and sits inside a graded envelope.
    let mut runs = Vec::new();
    let mut singles = Vec::new();
    let mut batch_rows = Vec::new();
    let mut hold_rows = Vec::new();
    with_cx(SEED, |cx| -> Result<(), String> {
        for pi in 0..r.products.len() {
            for (ci, c) in r.containers.iter().enumerate() {
                if c.ice_wand {
                    continue;
                }
                for (di, d) in r.devices.iter().enumerate() {
                    let Some(m) = medium(&r, &rooms, &site, di) else {
                        continue;
                    };
                    let load = Load {
                        product: pi,
                        container: ci,
                        pans: 1,
                    };
                    let basis = if d.cfd_rack_profile.is_some() {
                        crate::kitchen_cfd_tables::CFD_TABLES_BASIS.to_owned()
                    } else {
                        pan_cooling_basis(&[c], &[m.envelope_point(c, &r.products[pi])])
                    };
                    let run = run_device(&r, &site, d.air_speed_m_s, m, &[load], true, cx)?;
                    let pan = &run.pans[0];
                    let (mut row, ok) = load_fields(&r, pan);
                    row.insert(2, ("device", text(&d.id)));
                    row.push(("air_start_k", num(round3(run.start_k))));
                    row.push(("air_peak_k", num(round3(run.peak_k))));
                    row.push(("air_rise_k", num(round3(run.peak_k - run.start_k))));
                    if let Some(profile) = &d.cfd_rack_profile {
                        row.push(("cfd_rack_profile", text(profile)));
                        row.push(("air_speed_m_s", num(d.air_speed_m_s)));
                    }
                    if let Some(ice) = run.ice_left_kg {
                        row.push(("ice_left_kg", num(round3(ice))));
                    }
                    if run.clamped > 0 {
                        row.push(("coil_card_clamped_steps", num(run.clamped as f64)));
                    }
                    row.push(("basis", text(&basis)));
                    runs.push(object(row));
                    singles.push(Single {
                        load,
                        device: di,
                        worst: stages(&pan.trace, 2, &r.rule),
                        passes: ok,
                    });
                }
            }
        }
        for b in &r.batches {
            let d = &r.devices[b.device];
            if let Some(c) = b
                .loads
                .iter()
                .map(|l| &r.containers[l.container])
                .find(|c| c.ice_wand)
            {
                not_computed.push(format!(
                    "cooling.batches[{}]: container {} uses an ice wand",
                    b.id, c.id
                ));
                continue;
            }
            let Some(m) = medium(&r, &rooms, &site, b.device) else {
                not_computed.push(format!(
                    "cooling.batches[{}]: device {} is not computed",
                    b.id, d.id
                ));
                continue;
            };
            let containers: Vec<&Container> =
                b.loads.iter().map(|l| &r.containers[l.container]).collect();
            let points: Vec<EnvelopePoint> = b
                .loads
                .iter()
                .map(|l| m.envelope_point(&r.containers[l.container], &r.products[l.product]))
                .collect();
            let basis = if d.cfd_rack_profile.is_some() {
                crate::kitchen_cfd_tables::CFD_TABLES_BASIS.to_owned()
            } else {
                pan_cooling_basis(&containers, &points)
            };
            let run = run_device(&r, &site, d.air_speed_m_s, m, &b.loads, true, cx)?;
            let mut all = true;
            let mut food_kg = 0.0;
            let mut loads = Vec::new();
            for pan in &run.pans {
                let (row, ok) = load_fields(&r, pan);
                all &= ok;
                food_kg += pan.food_kg;
                loads.push(object(row));
            }
            let mut row = vec![
                ("batch_id", text(&b.id)),
                ("device", text(&d.id)),
                ("food_kg", num(round3(food_kg))),
                ("air_start_k", num(round3(run.start_k))),
                ("air_peak_k", num(round3(run.peak_k))),
                ("air_rise_k", num(round3(run.peak_k - run.start_k))),
                ("loads", JsonValue::Array(loads)),
                ("passes", JsonValue::Bool(all)),
            ];
            if let Some(profile) = &d.cfd_rack_profile {
                row.push(("cfd_rack_profile", text(profile)));
                row.push(("air_speed_m_s", num(d.air_speed_m_s)));
            }
            if let Kind::Chiller(Chiller {
                pan_positions: Some(slots),
                ..
            }) = &d.kind
            {
                let pans: usize = b.loads.iter().map(|l| l.pans).sum();
                row.push(("pans", num(pans as f64)));
                row.push(("pan_positions", num(*slots as f64)));
                row.push(("fits", JsonValue::Bool(pans <= *slots)));
            }
            if run.clamped > 0 {
                row.push(("coil_card_clamped_steps", num(run.clamped as f64)));
            }
            row.push(("basis", text(&basis)));
            batch_rows.push(object(row));
        }
        if let Some(h) = &r.hold {
            for case in &h.cases {
                let holder = &h.holders[case.holder];
                let (p, c) = (
                    &r.products[case.load.product],
                    &r.containers[case.load.container],
                );
                match hold_run(&r, h, case, &site, cx)? {
                    Ok((trace, low, draw_w)) => {
                        // The F2140 grades are lent only inside their envelopes (dry cabinets
                        // of the tested size, input and holding draw).
                        let holding_basis = basis_at_all(
                            "hot-holding",
                            HOLDING_FAMILY,
                            &[holder_envelope_point(holder, draw_w)],
                        );
                        let core = dropped(&trace, 1, h.min_k);
                        let worst = dropped(&trace, 2, h.min_k);
                        hold_rows.push(object(vec![
                            ("product", text(&p.id)),
                            ("container", text(&c.id)),
                            ("holder", text(&holder.id)),
                            ("hold_h", num(case.hold_s / 3_600.0)),
                            ("core_above_min", minutes(core)),
                            ("worst_above_min", minutes(worst)),
                            ("held", JsonValue::Bool(worst.is_none())),
                            ("holder_low_k", num(round3(low))),
                            ("passes", JsonValue::Bool(worst.is_none())),
                            ("basis", text(&holding_basis)),
                        ]));
                    }
                    Err(why) => not_computed.push(format!(
                        "cooling.holding[{}|{}|{}]: {why}",
                        p.id, c.id, holder.id
                    )),
                }
            }
        }
        Ok(())
    })?;
    let rule = &r.rule;
    let mut out = vec![
        ("step_s", num(r.step_s)),
        ("horizon_h", num(r.horizon_s / 3_600.0)),
        (
            "rule",
            object(vec![
                ("start_k", num(rule.start_k)),
                ("stage1_k", num(rule.stage1_k)),
                ("stage1_h", num(rule.stage1_s / 3_600.0)),
                ("end_k", num(rule.end_k)),
                ("total_h", num(rule.total_s / 3_600.0)),
            ]),
        ),
        ("runs", JsonValue::Array(runs)),
        ("batches", JsonValue::Array(batch_rows)),
        (
            "procedure_cards",
            JsonValue::Array(
                (0..r.products.len())
                    .map(|pi| card(&r, pi, &singles))
                    .collect(),
            ),
        ),
    ];
    if let Some(h) = &r.hold {
        out.push((
            "holding",
            object(vec![
                ("min_k", num(h.min_k)),
                ("runs", JsonValue::Array(hold_rows)),
            ]),
        ));
    }
    out.push((
        "assumptions",
        JsonValue::Array(ASSUMPTIONS.iter().map(|a| text(a)).collect()),
    ));
    out.push((
        "not_computed",
        JsonValue::Array(not_computed.iter().map(|s| text(s)).collect()),
    ));
    Ok(Some(object(out)))
}

#[cfg(test)]
mod tests {
    use super::*;

    const MARINARA: &str =
        include_str!("../../../data/matdb/kitchen-v1/foods/sauce-marinara-tomato/constitutive.tsv");
    const COIL: &str = include_str!(
        "../../../data/matdb/kitchen-v1/surfaces/lumped-cooling-coil-blast-chiller/constitutive.tsv"
    );

    /// FDA Food Code 3-501.14: 135 F to 70 F within 2 h, to 41 F within 6 h.
    fn rule() -> Rule {
        Rule {
            start_k: 330.372,
            stage1_k: 294.261,
            stage1_s: 7_200.0,
            end_k: 278.15,
            total_s: 21_600.0,
        }
    }

    /// A full-size stainless hotel pan with `food_in` inches of food in a pan `pan_in` deep.
    fn pan(id: &str, food_in: f64, pan_in: f64, lid: bool) -> Container {
        Container {
            id: id.to_owned(),
            footprint_m: [0.30, 0.50],
            pan_depth_m: pan_in * INCH_M,
            food_depth_m: food_in * INCH_M,
            emissivity: 0.17,
            lid_exchanges_per_h: lid.then_some(0.5),
            ice_wand: false,
        }
    }

    fn site() -> Site {
        Site {
            kitchen_k: 297.15,
            rh: 0.5,
            p_pa: 101_325.0,
            fusion_j_kg: ChoiOkosTable::ashrae_1986().latent_heat_fusion(0.0),
        }
    }

    /// A reach-in blast chiller on the five-pan card in hard-chill mode.
    fn chiller() -> Device {
        Device {
            id: "blast".to_owned(),
            air_speed_m_s: 4.0,
            cfd_rack_profile: None,
            kind: Kind::Chiller(Chiller {
                card: LumpedCoolingCoilCard::from_matdb_constitutive_tsv(
                    COIL,
                    "blast_chiller_5pan",
                )
                .expect("card"),
                setpoint_k: 253.15,
                band_k: 1.0,
                ua_w_k: 3.0,
                c_j_k: 60_000.0,
                rh: 0.8,
                pan_positions: None,
            }),
        }
    }

    fn request(containers: Vec<Container>, devices: Vec<Device>) -> Request {
        let card = FoodCard::parse("sauce-marinara-tomato", MARINARA).expect("card");
        let rho_kg_m3 = card.get("proximate", "rho_ref_20c").expect("density");
        Request {
            step_s: 60.0,
            horizon_s: 8.0 * 3_600.0,
            start_s: 14.0 * 3_600.0,
            food_emissivity: 0.95,
            rule: rule(),
            products: vec![Product {
                id: "marinara".to_owned(),
                card,
                family: ClosureFamily::PlantTissue,
                n_cells: 12,
                t0_k: 347.04,
                rho_kg_m3,
            }],
            containers,
            devices,
            batches: Vec::new(),
            hold: None,
        }
    }

    /// The worst point's stages of `loads` in device 0, and the air's peak [K].
    fn cool(r: &Request, loads: &[Load]) -> (Vec<Stages>, f64) {
        let rooms = SmallMap::new();
        with_cx(SEED, |cx| {
            let m = medium(r, &rooms, &site(), 0).expect("medium");
            let run = run_device(r, &site(), r.devices[0].air_speed_m_s, m, loads, true, cx)
                .expect("run");
            (
                run.pans
                    .iter()
                    .map(|p| stages(&p.trace, 2, &r.rule))
                    .collect(),
                run.peak_k,
            )
        })
    }

    fn one(container: usize, pans: usize) -> Load {
        Load {
            product: 0,
            container,
            pans,
        }
    }

    #[test]
    fn a_deeper_pan_cools_slower() {
        let r = request(
            vec![pan("two", 2.0, 2.5, false), pan("three", 3.0, 4.0, false)],
            vec![chiller()],
        );
        let (two, _) = cool(&r, &[one(0, 1)]);
        let (three, _) = cool(&r, &[one(1, 1)]);
        let (a, b) = (two[0], three[0]);
        eprintln!("cooling deeper: 2 in {a:?}, 3 in {b:?}");
        assert!(a.stage1_s.expect("2 in stage 1") < b.stage1_s.expect("3 in stage 1"));
        assert!(a.total_s.expect("2 in total") < b.total_s.expect("3 in total"));
    }

    #[test]
    fn a_lid_slows_cooling() {
        let r = request(
            vec![pan("open", 2.0, 4.0, false), pan("lidded", 2.0, 4.0, true)],
            vec![chiller()],
        );
        let (open, _) = cool(&r, &[one(0, 1)]);
        let (lidded, _) = cool(&r, &[one(1, 1)]);
        eprintln!("cooling lid: open {:?}, lidded {:?}", open[0], lidded[0]);
        assert!(open[0].stage1_s.expect("open") < lidded[0].stage1_s.expect("lidded"));
    }

    #[test]
    fn a_batch_that_outruns_the_coil_warms_the_air_and_fails_the_rule() {
        let r = request(vec![pan("two", 2.0, 2.5, false)], vec![chiller()]);
        let Kind::Chiller(ch) = &r.devices[0].kind else {
            panic!("the test device is a chiller");
        };
        // The coil's largest capacity: the card's box-temperature factor peaks at the top of its
        // domain, where a crowd's warm air holds it.
        let (q_max_w, _) = ch
            .card
            .evaluate_capacity_and_cop(ch.card.t_box_bounds_k.1, site().kitchen_k, site().p_pa)
            .expect("capacity");
        // The heat one pan's water alone gives up from 135 F to 70 F, at water's lowest liquid
        // specific heat (4178 J/(kg K)): a floor under the pan's whole stage-1 heat.
        let (c, p) = (&r.containers[0], &r.products[0]);
        let water = p.card.get("proximate", "water").expect("water");
        let pan_j = p.rho_kg_m3
            * c.area_m2()
            * c.food_depth_m
            * water
            * 4178.0
            * (r.rule.start_k - r.rule.stage1_k);
        // Twice the pans whose stage-1 heat the coil could remove within the stage-1 limit.
        let pans = (2.0 * q_max_w * r.rule.stage1_s / pan_j).ceil() as usize;
        let (alone, alone_peak) = cool(&r, &[one(0, 1)]);
        let (crowd, crowd_peak) = cool(&r, &[one(0, pans)]);
        eprintln!(
            "cooling batch: coil at most {q_max_w:.0} W; one pan {:?} air peak {alone_peak:.2} K; \
             {pans} pans {:?} air peak {crowd_peak:.2} K",
            alone[0], crowd[0]
        );
        assert!(passes(alone[0], &r.rule), "one pan should pass");
        assert!(!passes(crowd[0], &r.rule), "{pans} pans should fail");
        assert!(crowd_peak > alone_peak + 10.0);
    }

    #[test]
    fn an_ice_bath_holds_the_ice_point_until_its_ice_is_gone() {
        let mut d = chiller();
        d.kind = Kind::IceBath {
            ice_kg: 2.0,
            water_kg: 3.0,
            insert: Insert {
                footprint_m: [0.3, 0.5],
                depth_m: 0.1,
                emissivity: 0.2,
            },
            around: None,
        };
        let r = request(vec![pan("two", 2.0, 2.5, false)], vec![d]);
        let rooms = SmallMap::new();
        let run = with_cx(SEED, |cx| {
            let m = medium(&r, &rooms, &site(), 0).expect("medium");
            run_device(&r, &site(), 0.2, m, &[one(0, 1)], true, cx).expect("run")
        });
        let food_kg = run.pans[0].food_kg;
        eprintln!(
            "ice bath: {food_kg:.2} kg of food, ice left {:?} kg, water peak {:.2} K",
            run.ice_left_kg, run.peak_k
        );
        // 2 kg of ice absorbs 0.67 MJ, far less than the food gives up, so it melts and the
        // water warms.
        assert_eq!(run.ice_left_kg, Some(0.0));
        assert!(run.peak_k > ICE_POINT_K + 1.0);
    }

    #[test]
    fn the_probe_reads_mid_depth() {
        let r = request(vec![pan("two", 2.0, 2.5, false)], vec![chiller()]);
        let p = pan_run(&r, one(0, 1), PanRun::warmest_k).expect("pan");
        assert!((p.center_k() - 347.04).abs() < 1.0e-9);
        assert_eq!(p.trace.len(), 1);
    }

    /// Bead `frankensim-jm0o9.2.5`: pan-cooling lateral-conduction physics axis
    /// keeps graded 3 in full pans inside the FPT envelope while demoting narrow
    /// 3 in sixth pans and deep 6 in half pans where 3-D lateral cooling breaks
    /// the 1-D centre-column assumption.
    #[test]
    fn deep_or_narrow_pan_is_demoted_by_1d_lateral_conduction_ratio_while_graded_3in_pan_stays_inside()
     {
        let full_3in = pan("full-3in", 3.0, 4.0, false);
        let r_full = pan_cooling_lateral_conduction_ratio(
            full_3in.food_depth_m,
            full_3in.footprint_m[0],
            full_3in.footprint_m[1],
        );
        assert!(r_full < 0.10, "3 in full pan ratio {r_full}");

        let mut sixth_3in = pan("sixth-3in", 3.0, 4.0, false);
        sixth_3in.footprint_m = [0.152, 0.152];
        let r_sixth = pan_cooling_lateral_conduction_ratio(
            sixth_3in.food_depth_m,
            sixth_3in.footprint_m[0],
            sixth_3in.footprint_m[1],
        );
        assert!(
            r_sixth > PAN_1D_MAX_LATERAL_CONDUCTION_RATIO,
            "ratio {r_sixth}"
        );

        let mut half_6in = pan("half-6in", 6.0, 6.0, false);
        half_6in.footprint_m = [0.254, 0.305];
        let r_half6 = pan_cooling_lateral_conduction_ratio(
            half_6in.food_depth_m,
            half_6in.footprint_m[0],
            half_6in.footprint_m[1],
        );
        assert!(
            r_half6 > PAN_1D_MAX_LATERAL_CONDUCTION_RATIO,
            "ratio {r_half6}"
        );

        let card = crate::kitchen_food::FoodCard::parse(
            "sauce-marinara-tomato",
            crate::kitchen_food::embedded_food_card("sauce-marinara-tomato").expect("marinara"),
        )
        .expect("parse marinara");
        let prod = Product {
            id: "marinara".to_owned(),
            card,
            family: ClosureFamily::PlantTissue,
            n_cells: 16,
            t0_k: 330.35,
            rho_kg_m3: 1_060.0,
        };
        let walkin_pt = |c: &Container| {
            EnvelopePoint::default()
                .axis("product_depth_m", c.food_depth_m)
                .axis("room_air_k", 277.05)
                .category("medium", "walk_in_refrigerator")
                .category("food_card", &prod.card.id)
                .category("covered", "no")
        };
        let b_full = pan_cooling_basis(&[&full_3in], &[walkin_pt(&full_3in)]);
        assert!(
            b_full.starts_with("graded (fpt-2013-pan-cooling:"),
            "3 in full pan must stay graded: {b_full}"
        );
        let b_sixth = pan_cooling_basis(&[&sixth_3in], &[walkin_pt(&sixth_3in)]);
        assert!(
            b_sixth.starts_with("ungraded (outside 1-D pan-cooling centre-column envelope:"),
            "3 in sixth pan must be demoted by lateral ratio: {b_sixth}"
        );
        let b_half6 = pan_cooling_basis(&[&half_6in], &[walkin_pt(&half_6in)]);
        assert!(
            b_half6.starts_with("ungraded (outside 1-D pan-cooling centre-column envelope:"),
            "6 in half pan must be demoted by lateral ratio: {b_half6}"
        );
    }
}
