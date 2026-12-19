//! Roast and combination-oven cook yield on the porous food model: the program with the least
//! cost per batch (cook loss at the product's price, energy, oven time) whose batch still
//! reaches its lethality target at the cold spot and the operator's browning.
//!
//! `kitchen-opt cook-yield` runs this path when the request says `"model": "porous"`; without it
//! the command runs the lumped three-node model of `fs-surrogate`, a fast screen.
//!
//! The batch is the porous food body of [`crate::kitchen_food`]: one representative piece of the
//! operator's product (food card, shape, size) scaled to the batch's weight. A program is a list
//! of stages, each a cavity mode (dry heat, steam, or combination heat at a steam fraction of the
//! cavity gas) held until the core reaches the next stage's switch temperature, then a pull at a
//! core temperature and a rest in the room's still air. Through the cook and the rest every cell
//! integrates the lethality of an FSIS Appendix A *Salmonella* card; the cold spot is the cell
//! with the least. The outer cell's Maillard extent is the browning.
//!
//! When the request names the oven's ASTM F1496 or F2861 record, the cavity is the oven model of
//! [`crate::kitchen_appliance`], calibrated from that record's convection idle (wall
//! conductance), convection preheat (heat capacity, and for a combination oven its heat-up rate)
//! and steam idle (steam leak) by the closed forms the oven grade uses, preheated in the first
//! stage's mode, its thermostat cycling as the
//! cold load draws heat, its electricity counted from the load to the pull. Otherwise the cavity
//! holds its setpoint and energy is not computed.
//!
//! The search builds each first stage alone, each second stage alone, and each first stage
//! switched to each second stage at each switch temperature. It heats the batch once per stage
//! list and, for each rest, finds the lowest pull on a half-degree grid at which the rest ends
//! with the lethality target and the browning met: a later pull only adds loss, energy and time.
//! The recommendation is the feasible program, the operator's current one included, with the
//! least objective.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use fs_blake3::hash_bytes;
use fs_exec::Cx;
use fs_porous::solver1d::saturation_vapor_pressure_water_pa;
use fs_porous::{MicrobialSafetyCard, pasteurization_step_s};
use fs_qty::Pressure;
use fs_scenario::kitchen::{
    JsonValue, barometric_pressure_pa, parse_canonical_json, write_canonical_json,
};
use fs_thermochem::water::if97::If97SaturationPair;

use crate::kitchen_appliance::{
    EMISSIVITY_WATER, INCH_M, Oven, OvenFoodFaceSplit, OvenMode, OvenSpec, SteamGenerator,
    basis_for, calibrate_combi_oven, calibrate_convection_oven, cookware_surface_emissivity,
    f_to_k, oven_food_face_coefficients, with_cx,
};
use crate::kitchen_delivery::{Piece, food_rad_h};
use crate::kitchen_food::{
    Boundary, ClosureFamily, FoodBody, FoodCard, FoodSpec, Surface, find_food_card,
};
use crate::kitchen_ops::str_in;
use crate::kitchen_run::{
    KITCHEN_RUN_AUTHORITY, field, num, num_in, obj_of, object, opt_num_in, read_bounded_utf8,
    round3, strings, text,
};
use crate::{
    CommandOutput, Diagnostic, OutputMode, RESULT_SCHEMA, escape_text, exit, push_json_string,
    refusal,
};

/// The report written into the output directory.
pub const COOK_YIELD_FILE: &str = "kitchen_cook_yield.json";
/// Schema of the request.
pub const COOK_YIELD_REQUEST_SCHEMA: &str = "frankensim-kitchen-cook-yield-request-v1";
/// Schema of the report.
pub const COOK_YIELD_SCHEMA: &str = "frankensim-kitchen-cook-yield-v1";
/// Kitchengrade family the results belong to.
const COOK_YIELD_FAMILY: &str = "roast-and-combi-cook-yield";
/// Seed of the deterministic execution context.
const SEED: u64 = 16;
/// Cells across the piece's half-thickness or radius.
const N_CELLS: usize = 16;
/// Spacing of the pull temperatures searched [K].
const PULL_GRID_K: f64 = 0.5;
/// The longest preheat before the oven is called broken [s].
const PREHEAT_LIMIT_S: f64 = 4.0 * 3_600.0;

/// What the model takes as given; printed with every report.
pub const ASSUMPTIONS: [&str; 9] = [
    "One representative piece stands for the batch: every piece sees the cavity as a lone piece \
     on a rack or perforated pan would, both faces in the cavity gas. Pieces that touch one \
     another or lie on a solid pan heat more slowly on that face than reported.",
    "The cavity gives the food the request's apparent (convective plus radiative) coefficient. \
     Dry heat is the cavity air at the room's vapour pressure (the vent clears what the food \
     gives off); steam is saturated steam at the site's boiling point; combination heat is the \
     cavity air with steam at the requested fraction of the cavity gas.",
    "Lethality is the request's FSIS Appendix A Salmonella card integrated at every cell (Simpson's \
     rule over each step) through the cook and the rest. The cold spot is the cell with the \
     least, and the target is the request's.",
    "Browning is the Maillard extent of the outer cell from the fs-porous kinetics of the \
     product's closure family, from 0 (raw) to 1.",
    "Cook loss is the weight the batch lost through the cook and the rest over its raw weight; \
     juice counts as lost when it leaves the piece's surface.",
    "The oven's wall conductance, heat capacity and steam leak are calibrated from its ASTM \
     record's convection idle, convection preheat and steam idle, as the oven grade calibrates \
     them. Pans and racks are not part of the load.",
    "Energy is the oven's electricity from the load to the pull, the oven preheated in the first \
     stage's mode and idled before the load. The oven model has no combination mode, so a \
     program with a combination stage carries no energy.",
    "The rest is still room air at the room's temperature and humidity: natural convection and \
     radiation from the piece.",
    "The search takes the lowest pull, on a half-degree grid, at which the rest ends with the \
     target lethality and browning; a later pull only adds loss, energy and time.",
];

// ---------------------------------------------------------------------------------------------
// Request
// ---------------------------------------------------------------------------------------------

/// The kitchen: pressure, room air and boiling point.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Site {
    p_pa: f64,
    room_k: f64,
    room_rh: f64,
    t_sat_k: f64,
}

/// How the cavity heats during a stage.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Mode {
    /// Fan-forced dry heat at a setpoint [K].
    Dry { set_k: f64 },
    /// Saturated steam at the site's boiling point.
    Steam,
    /// Hot air at a setpoint [K] carrying steam at a fraction of the cavity gas.
    Combi { set_k: f64, steam_fraction: f64 },
}

impl Mode {
    const fn name(self) -> &'static str {
        match self {
            Self::Dry { .. } => "dry",
            Self::Steam => "steam",
            Self::Combi { .. } => "combi",
        }
    }

    fn label(self) -> String {
        match self {
            Self::Dry { set_k } => format!("dry{:.0}", set_k - 273.15),
            Self::Steam => "steam".to_owned(),
            Self::Combi {
                set_k,
                steam_fraction,
            } => format!("combi{:.0}/{:.0}", set_k - 273.15, 100.0 * steam_fraction),
        }
    }

    /// The cavity temperature the stage holds [K].
    const fn set_k(self, t_sat_k: f64) -> f64 {
        match self {
            Self::Dry { set_k } | Self::Combi { set_k, .. } => set_k,
            Self::Steam => t_sat_k,
        }
    }

    /// The oven's mode for the stage.
    const fn oven_mode(self) -> OvenMode {
        match self {
            Self::Dry { .. } | Self::Combi { .. } => OvenMode::Convection,
            Self::Steam => OvenMode::Steam,
        }
    }

    /// What the food's faces see with the cavity at `cavity_k`, using separated convective and
    /// two-surface gray radiative coefficients when `split` is supplied (convective-only mass
    /// transfer) or the explicit apparent override `h_w_m2_k` when `split` is `None`.
    fn surface(
        self,
        cavity_k: f64,
        h_w_m2_k: f64,
        split: Option<(f64, f64)>,
        site: &Site,
    ) -> Surface {
        let psat = saturation_vapor_pressure_water_pa(cavity_k);
        match (self, split) {
            (Self::Dry { .. }, Some((h_conv, h_rad))) => Surface::AirWithRadiation {
                t_k: cavity_k,
                rh: (site.room_rh * saturation_vapor_pressure_water_pa(site.room_k) / psat)
                    .min(1.0),
                h_conv_w_m2_k: h_conv,
                h_rad_w_m2_k: h_rad,
            },
            (Self::Steam, Some((h_conv, _))) => Surface::Steam {
                t_k: cavity_k.min(site.t_sat_k),
                h_w_m2_k: h_conv,
            },
            (Self::Combi { steam_fraction, .. }, Some((h_conv, h_rad))) => {
                Surface::AirWithRadiation {
                    t_k: cavity_k,
                    rh: (steam_fraction * site.p_pa / psat).min(1.0),
                    h_conv_w_m2_k: h_conv,
                    h_rad_w_m2_k: h_rad,
                }
            }
            (Self::Dry { .. }, None) => Surface::Air {
                t_k: cavity_k,
                rh: (site.room_rh * saturation_vapor_pressure_water_pa(site.room_k) / psat)
                    .min(1.0),
                h_w_m2_k,
            },
            (Self::Steam, None) => Surface::Steam {
                t_k: cavity_k.min(site.t_sat_k),
                h_w_m2_k,
            },
            (Self::Combi { steam_fraction, .. }, None) => Surface::Air {
                t_k: cavity_k,
                rh: (steam_fraction * site.p_pa / psat).min(1.0),
                h_w_m2_k,
            },
        }
    }
}

/// One stage: a mode held until the core reaches `until_core_k` (the last stage runs to the
/// pull).
#[derive(Debug, Clone, Copy, PartialEq)]
struct Stage {
    mode: Mode,
    until_core_k: Option<f64>,
}

fn stages_label(stages: &[Stage]) -> String {
    stages
        .iter()
        .map(|s| match s.until_core_k {
            Some(u) => format!("{}@{:.0}", s.mode.label(), u - 273.15),
            None => s.mode.label(),
        })
        .collect::<Vec<_>>()
        .join(">")
}

/// The operator's product: one piece of it, and the batch.
#[derive(Debug, Clone, PartialEq)]
struct Product {
    id: String,
    card_id: String,
    spec: FoodSpec,
    piece: Piece,
    piece_kg: f64,
    batch_kg: f64,
    start_k: f64,
    usd_per_kg: f64,
}

/// The oven: its ASTM record, the calibrated model, and the idle between preheat and load.
#[derive(Debug, Clone, PartialEq)]
struct OvenPlan {
    record: String,
    spec: OvenSpec,
    idle_before_load_s: f64,
}

/// The operator's current program.
#[derive(Debug, Clone, PartialEq)]
struct Current {
    stages: Vec<Stage>,
    pull_k: f64,
    rest_s: f64,
}

/// What the search tries.
#[derive(Debug, Clone, PartialEq)]
struct Search {
    first: Vec<Mode>,
    switch_k: Vec<f64>,
    then: Vec<Mode>,
    pull_lo_k: f64,
    pull_hi_k: f64,
    rest_s: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
struct Request {
    site: Site,
    product: Product,
    card_name: String,
    card: MicrobialSafetyCard,
    target_log10: f64,
    browning_min: f64,
    cavity_h_w_m2_k: f64,
    food_face_split: Option<OvenFoodFaceSplit>,
    step_s: f64,
    max_cook_s: f64,
    electricity_usd_per_kwh: Option<f64>,
    oven_time_usd_per_h: Option<f64>,
    oven: Option<OvenPlan>,
    current: Current,
    search: Search,
}

fn c_to_k(c: f64) -> f64 {
    c + 273.15
}

fn list_in<'a>(
    m: &'a BTreeMap<String, JsonValue>,
    key: &str,
    p: &str,
    min: usize,
    max: usize,
) -> Result<&'a [JsonValue], String> {
    match field(m, key) {
        Some(JsonValue::Array(a)) if (min..=max).contains(&a.len()) => Ok(a.as_slice()),
        Some(_) => Err(format!(
            "{p}.{key} must be an array of {min} to {max} entries"
        )),
        None => Err(format!("{p}.{key} is required")),
    }
}

fn nums_in(
    m: &BTreeMap<String, JsonValue>,
    key: &str,
    p: &str,
    lo: f64,
    hi: f64,
) -> Result<Vec<f64>, String> {
    list_in(m, key, p, 1, 8)?
        .iter()
        .map(|v| match v {
            JsonValue::Number(x) if (lo..=hi).contains(x) => Ok(*x),
            _ => Err(format!("{p}.{key} entries must be numbers in [{lo}, {hi}]")),
        })
        .collect()
}

fn parse_mode(m: &BTreeMap<String, JsonValue>, p: &str) -> Result<Mode, String> {
    match str_in(m, "mode", p)? {
        "dry" => Ok(Mode::Dry {
            set_k: c_to_k(num_in(m, "set_c", p, 40.0, 300.0)?),
        }),
        "steam" => {
            if field(m, "set_c").is_some() {
                return Err(format!(
                    "{p}: steam holds the site's boiling point, so it takes no set_c"
                ));
            }
            Ok(Mode::Steam)
        }
        "combi" => Ok(Mode::Combi {
            set_k: c_to_k(num_in(m, "set_c", p, 40.0, 300.0)?),
            steam_fraction: num_in(m, "steam_fraction", p, 0.0, 1.0)?,
        }),
        other => Err(format!("{p}.mode {other:?} is not dry, steam or combi")),
    }
}

fn parse_product(v: &JsonValue, starts: &[&Path]) -> Result<Product, String> {
    let p = "product";
    let m = obj_of(v, p)?;
    let id = str_in(m, "id", p)?;
    if id.is_empty()
        || id.len() > 64
        || !id
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_')
    {
        return Err(format!("{p}.id must be 1-64 letters, digits, '-' and '_'"));
    }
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
    let piece_kg = rho_kg_m3 * piece.volume_m3;
    let batch_kg = num_in(m, "batch_kg", p, 0.05, 200.0)?;
    if piece_kg > batch_kg {
        return Err(format!(
            "{p}: one piece weighs {piece_kg:.3} kg, more than the {batch_kg} kg batch"
        ));
    }
    Ok(Product {
        id: id.to_owned(),
        card_id: card_id.to_owned(),
        spec: FoodSpec {
            card,
            family,
            geometry: piece.geometry,
            n_cells: N_CELLS,
        },
        piece,
        piece_kg,
        batch_kg,
        start_k: c_to_k(num_in(m, "start_c", p, -20.0, 40.0)?),
        usd_per_kg: num_in(m, "usd_per_kg", p, 0.0, 500.0)?,
    })
}

/// The FSIS Appendix A card the request names.
fn lethality_card(name: &str) -> Result<MicrobialSafetyCard, String> {
    match name {
        "usda-fsis-beef-salmonella" => Ok(MicrobialSafetyCard::usda_fsis_beef_salmonella()),
        "usda-fsis-poultry-salmonella" => Ok(MicrobialSafetyCard::usda_fsis_poultry_salmonella()),
        other => Err(format!(
            "lethality.card {other:?} is not usda-fsis-beef-salmonella or \
             usda-fsis-poultry-salmonella"
        )),
    }
}

/// The record `data/kitchens/references/<standard>/<id>.json` above any of `starts`; `field`
/// names the request field that gave `record`, for the refusal.
pub(crate) fn find_reference_record(
    starts: &[&Path],
    record: &str,
    field: &str,
) -> Result<(PathBuf, String), String> {
    let plain = |s: &str| {
        !s.is_empty()
            && s.bytes()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
    };
    let parts: Vec<&str> = record.split('/').collect();
    if parts.len() != 2 || !parts.iter().all(|s| plain(s)) {
        return Err(format!(
            "{field} {record:?} must be <standard>/<record> in lowercase letters, digits and \
             hyphens"
        ));
    }
    for start in starts {
        let mut dir = Some(*start);
        while let Some(d) = dir {
            let path = d
                .join("data/kitchens/references")
                .join(format!("{record}.json"));
            if path.is_file() {
                let text = fs::read_to_string(&path)
                    .map_err(|e| format!("cannot read `{}`: {e}", path.display()))?;
                return Ok((path, text));
            }
            dir = d.parent();
        }
    }
    Err(format!(
        "no data/kitchens/references/{record}.json above the request or the working directory"
    ))
}

pub(crate) fn rec_value<'a>(record: &'a JsonValue, path: &str) -> Result<&'a JsonValue, String> {
    path.split('.').try_fold(record, |cur, key| match cur {
        JsonValue::Object(m) => m.get(key).ok_or_else(|| format!("the record lacks {path}")),
        _ => Err(format!("the record's {path} is not inside an object")),
    })
}

pub(crate) fn rec_num(record: &JsonValue, path: &str) -> Result<f64, String> {
    match rec_value(record, path)? {
        JsonValue::Number(x) if x.is_finite() => Ok(*x),
        _ => Err(format!("the record's {path} is not a number")),
    }
}

/// The oven of an ASTM F1496 or F2861 `record`. A convection oven's wall conductance is its
/// convection idle's (its rate over the cavity's rise above the room) and its heat capacity its
/// convection preheat's (a lumped node driven at the preheat's mean power reaches its final
/// temperature at the measured time). A combination oven, one whose record gives a steam
/// generator, warms its empty cavity on a fraction of its elements' input, so its preheat gives
/// two numbers, a heat capacity from the energy and a heat-up rate from the time
/// ([`calibrate_combi_oven`], which says what the record leaves open); its steam leak is the one
/// that makes the model's steady steam idle draw the record's rate. The steam generator is the
/// maker's rating scaled as the measured convection input is to the rated one.
fn calibrate_oven(
    record: &JsonValue,
    differential_k: f64,
    food_h_w_m2_k: f64,
    food_face_split: Option<OvenFoodFaceSplit>,
    water_in_k: f64,
) -> Result<OvenSpec, String> {
    let n = |path: &str| rec_num(record, path);
    let cavity_m = match rec_value(record, "appliance.cavity_in")? {
        JsonValue::Array(a) => match a.as_slice() {
            [
                JsonValue::Number(w),
                JsonValue::Number(d),
                JsonValue::Number(h),
            ] => [w * INCH_M, d * INCH_M, h * INCH_M],
            _ => return Err("the record's appliance.cavity_in is not three numbers".to_owned()),
        },
        _ => return Err("the record's appliance.cavity_in is not an array".to_owned()),
    };
    let element_w = n("appliance.measured_input_kw")? * 1e3;
    let combination = rec_value(record, "appliance.steam_generator_kw_at_rated_v").is_ok();
    let (idle_w, idle_cavity_k, idle_room_k) = (
        n("idle.convection.energy_rate_kw")? * 1e3,
        f_to_k(n("idle.convection.cavity_f")?),
        f_to_k(n("idle.convection.ambient_f")?),
    );
    let (preheat_j, preheat_s, preheat_final_k, preheat_room_k) = (
        n("preheat.convection.energy_kwh")? * 3.6e6,
        n("preheat.convection.duration_min")? * 60.0,
        f_to_k(n("preheat.convection.final_f")?),
        f_to_k(n("preheat.convection.ambient_f")?),
    );
    let (ua_w_k, cavity_j_k, heat_up_k_s) = if combination {
        let (ua, c, rate) = calibrate_combi_oven(
            idle_w,
            idle_cavity_k,
            idle_room_k,
            preheat_j,
            preheat_s,
            preheat_final_k,
            preheat_room_k,
            element_w,
        )?;
        (ua, c, Some(rate))
    } else {
        let (ua, c) = calibrate_convection_oven(
            idle_w,
            idle_cavity_k,
            idle_room_k,
            preheat_j,
            preheat_s,
            preheat_final_k,
            preheat_room_k,
        )?;
        (ua, c, None)
    };
    let mut spec = OvenSpec {
        cavity_m,
        element_w,
        differential_k,
        cavity_j_k,
        ua_w_k,
        heat_up_k_s,
        food_h_w_m2_k,
        food_face_split,
        steam: None,
    };
    if combination {
        let generator_w = n("appliance.steam_generator_kw_at_rated_v")? * element_w
            / n("appliance.convection_kw_at_rated_v")?;
        let lab_room_k = f_to_k(n("idle.steam.ambient_f")?);
        let lab_p_pa = barometric_pressure_pa(n("site.elevation_m")?)
            .map_err(|e| format!("the record's site.elevation_m: {e}"))?;
        // The steady steam idle draw is affine in the leak.
        let draw = |leak_kg_s: f64| -> Result<f64, String> {
            let s = OvenSpec {
                steam: Some(SteamGenerator {
                    element_w: generator_w,
                    water_in_k: lab_room_k,
                    leak_kg_s,
                    losses: None,
                }),
                ..spec.clone()
            };
            Oven::new(&s, lab_room_k, lab_p_pa)?.steady_idle_w(OvenMode::Steam, 0.0, lab_room_k)
        };
        let a = draw(0.0)?;
        let b = draw(1.0e-4)? - a;
        let leak_kg_s = (n("idle.steam.energy_rate_kw")? * 1e3 - a) / b * 1.0e-4;
        if !(leak_kg_s > 0.0) {
            return Err("the steam idle draws less than the walls lose".to_owned());
        }
        spec.steam = Some(SteamGenerator {
            element_w: generator_w,
            water_in_k,
            leak_kg_s,
            losses: None,
        });
    }
    spec.validate()?;
    Ok(spec)
}

fn parse_oven(
    v: &JsonValue,
    starts: &[&Path],
    food_h_w_m2_k: f64,
    food_face_split: Option<OvenFoodFaceSplit>,
) -> Result<OvenPlan, String> {
    let p = "oven";
    let m = obj_of(v, p)?;
    let record = str_in(m, "astm_record", p)?;
    let (path, source) = find_reference_record(starts, record, "oven.astm_record")?;
    let rec = parse_canonical_json(&source).map_err(|e| format!("{}: {e}", path.display()))?;
    let spec = calibrate_oven(
        &rec,
        num_in(m, "differential_k", p, 0.1, 20.0)?,
        food_h_w_m2_k,
        food_face_split,
        c_to_k(num_in(m, "water_in_c", p, 1.0, 50.0)?),
    )
    .map_err(|e| format!("oven record {record}: {e}"))?;
    Ok(OvenPlan {
        record: record.to_owned(),
        spec,
        idle_before_load_s: 60.0 * num_in(m, "idle_before_load_min", p, 0.0, 120.0)?,
    })
}

fn parse_current(v: &JsonValue) -> Result<Current, String> {
    let p = "current";
    let m = obj_of(v, p)?;
    let list = list_in(m, "stages", p, 1, 4)?;
    let pull_k = c_to_k(num_in(m, "pull_core_c", p, 30.0, 98.0)?);
    let mut stages = Vec::with_capacity(list.len());
    let mut last_until = f64::NEG_INFINITY;
    for (i, sv) in list.iter().enumerate() {
        let sp = format!("{p}.stages[{i}]");
        let sm = obj_of(sv, &sp)?;
        let mode = parse_mode(sm, &sp)?;
        let until_core_k = if i + 1 < list.len() {
            let u = c_to_k(num_in(sm, "until_core_c", &sp, 0.0, 98.0)?);
            if u <= last_until || u >= pull_k {
                return Err(format!(
                    "{sp}.until_core_c must rise stage by stage and stay below \
                     current.pull_core_c"
                ));
            }
            last_until = u;
            Some(u)
        } else {
            if field(sm, "until_core_c").is_some() {
                return Err(format!(
                    "{sp} is the last stage: it runs to the pull, so it takes no until_core_c"
                ));
            }
            None
        };
        stages.push(Stage { mode, until_core_k });
    }
    Ok(Current {
        stages,
        pull_k,
        rest_s: 60.0 * num_in(m, "rest_min", p, 0.0, 60.0)?,
    })
}

fn parse_search(v: &JsonValue) -> Result<Search, String> {
    let p = "search";
    let m = obj_of(v, p)?;
    let modes = |key: &str| -> Result<Vec<Mode>, String> {
        list_in(m, key, p, 1, 6)?
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let sp = format!("{p}.{key}[{i}]");
                parse_mode(obj_of(v, &sp)?, &sp)
            })
            .collect()
    };
    let first = modes("first")?;
    let then = if field(m, "then").is_some() {
        modes("then")?
    } else {
        Vec::new()
    };
    let pulls = nums_in(m, "pull_core_c", p, 30.0, 98.0)?;
    let &[lo, hi] = pulls.as_slice() else {
        return Err("search.pull_core_c is [lowest, highest]".to_owned());
    };
    if hi <= lo {
        return Err("search.pull_core_c: the highest pull must exceed the lowest".to_owned());
    }
    let switch_k: Vec<f64> = if then.is_empty() {
        Vec::new()
    } else {
        nums_in(m, "switch_core_c", p, 0.0, 98.0)?
            .into_iter()
            .map(c_to_k)
            .collect()
    };
    if switch_k.iter().any(|&s| s >= c_to_k(lo)) {
        return Err("search.switch_core_c must lie below the lowest pull".to_owned());
    }
    let rest_s = nums_in(m, "rest_min", p, 0.0, 60.0)?
        .into_iter()
        .map(|x| 60.0 * x)
        .collect::<Vec<_>>();
    if rest_s.len() > 4 {
        return Err("search.rest_min takes at most four rests".to_owned());
    }
    Ok(Search {
        first,
        switch_k,
        then,
        pull_lo_k: c_to_k(lo),
        pull_hi_k: c_to_k(hi),
        rest_s,
    })
}

fn parse_request(source: &str, request_dir: &Path) -> Result<Request, String> {
    let v = parse_canonical_json(source).map_err(|e| format!("request: {e}"))?;
    let m = obj_of(&v, "request")?;
    let schema = str_in(m, "schema", "request")?;
    if schema != COOK_YIELD_REQUEST_SCHEMA {
        return Err(format!(
            "request.schema {schema:?} is not {COOK_YIELD_REQUEST_SCHEMA}"
        ));
    }
    let cwd = std::env::current_dir().unwrap_or_default();
    let starts = [request_dir, cwd.as_path()];
    let sm = obj_of(field(m, "site").ok_or("site is required")?, "site")?;
    let p_pa = barometric_pressure_pa(num_in(sm, "elevation_m", "site", -400.0, 4_000.0)?)
        .map_err(|e| format!("site.elevation_m: {e}"))?;
    let t_sat_k = If97SaturationPair::at_pressure(Pressure::new(p_pa))
        .map_err(|e| format!("IF97 saturation at {p_pa} Pa: {e:?}"))?
        .temperature()
        .value();
    let site = Site {
        p_pa,
        room_k: c_to_k(num_in(sm, "room_c", "site", 5.0, 45.0)?),
        room_rh: num_in(sm, "room_rh", "site", 0.0, 1.0)?,
        t_sat_k,
    };
    let product = parse_product(field(m, "product").ok_or("product is required")?, &starts)?;
    let lm = obj_of(
        field(m, "lethality").ok_or("lethality is required")?,
        "lethality",
    )?;
    let card_name = str_in(lm, "card", "lethality")?.to_owned();
    let card = lethality_card(&card_name)?;
    let (cavity_h_w_m2_k, food_face_split) =
        match (field(m, "cavity_h_w_m2_k"), field(m, "food_face_split")) {
            (Some(_), Some(_)) => {
                return Err(
                    "request: give either `cavity_h_w_m2_k` (apparent override) or \
                     `food_face_split`, not both"
                        .to_owned(),
                );
            }
            (None, None) => {
                return Err("request: missing `cavity_h_w_m2_k` (or `food_face_split`)".to_owned());
            }
            (Some(_), None) => (num_in(m, "cavity_h_w_m2_k", "request", 5.0, 200.0)?, None),
            (None, Some(sv)) => {
                let sp = "request.food_face_split";
                let sm = obj_of(sv, sp)?;
                let air_speed_m_s = num_in(sm, "air_speed_m_s", sp, 0.05, 30.0)?;
                let food_emissivity = if field(sm, "food_emissivity").is_some() {
                    num_in(sm, "food_emissivity", sp, 1.0e-3, 1.0)?
                } else {
                    EMISSIVITY_WATER
                };
                let view_factor_scale = if field(sm, "view_factor_scale").is_some() {
                    num_in(sm, "view_factor_scale", sp, 1.0e-3, 1.0)?
                } else {
                    1.0
                };
                let liner_emissivity =
                    match (field(sm, "liner_emissivity"), field(sm, "liner_card")) {
                        (Some(_), Some(_)) => {
                            return Err(format!(
                                "{sp}: give either `liner_emissivity` or `liner_card`, not both"
                            ));
                        }
                        (Some(_), None) => num_in(sm, "liner_emissivity", sp, 1.0e-3, 1.0)?,
                        (None, Some(_)) => {
                            let card_id = str_in(sm, "liner_card", sp)?;
                            let seasoned = match field(sm, "liner_seasoned") {
                                None => false,
                                Some(JsonValue::Bool(b)) => *b,
                                Some(_) => {
                                    return Err(format!("{sp}.liner_seasoned: expected a boolean"));
                                }
                            };
                            cookware_surface_emissivity(card_id, seasoned)
                                .map_err(|e| format!("{sp}: {e}"))?
                        }
                        (None, None) => {
                            return Err(format!(
                                "{sp}: requires `liner_emissivity` or `liner_card`"
                            ));
                        }
                    };
                let split = OvenFoodFaceSplit {
                    air_speed_m_s,
                    food_emissivity,
                    liner_emissivity,
                    view_factor_scale,
                };
                split.validate().map_err(|e| format!("{sp}: {e}"))?;
                (27.5, Some(split))
            }
        };
    let (electricity_usd_per_kwh, oven_time_usd_per_h) = match field(m, "prices") {
        Some(pv) => {
            let pm = obj_of(pv, "prices")?;
            (
                opt_num_in(pm, "electricity_usd_per_kwh", "prices", 0.0, 5.0)?,
                opt_num_in(pm, "oven_time_usd_per_h", "prices", 0.0, 1_000.0)?,
            )
        }
        None => (None, None),
    };
    let oven = field(m, "oven")
        .map(|ov| parse_oven(ov, &starts, cavity_h_w_m2_k, food_face_split))
        .transpose()?;
    let current = parse_current(field(m, "current").ok_or("current is required")?)?;
    let search = parse_search(field(m, "search").ok_or("search is required")?)?;
    let steams = current
        .stages
        .iter()
        .map(|s| s.mode)
        .chain(search.first.iter().copied())
        .chain(search.then.iter().copied())
        .any(|m| matches!(m, Mode::Steam));
    if steams && oven.as_ref().is_some_and(|o| o.spec.steam.is_none()) {
        return Err(
            "the oven's record has no steam generator, and a program has a steam stage".to_owned(),
        );
    }
    Ok(Request {
        site,
        product,
        card_name,
        card,
        target_log10: num_in(lm, "target_log10", "lethality", 1.0, 12.0)?,
        browning_min: num_in(m, "browning_min", "request", 0.0, 1.0)?,
        cavity_h_w_m2_k,
        food_face_split,
        step_s: num_in(m, "step_s", "request", 1.0, 10.0)?,
        max_cook_s: 60.0 * num_in(m, "max_cook_min", "request", 5.0, 600.0)?,
        electricity_usd_per_kwh,
        oven_time_usd_per_h,
        oven,
        current,
        search,
    })
}

// ---------------------------------------------------------------------------------------------
// Cook and rest
// ---------------------------------------------------------------------------------------------

/// The largest food and oven step defects seen.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Defects {
    food_enthalpy: f64,
    food_mass: f64,
    oven: f64,
}

impl Defects {
    fn merge(&mut self, o: Self) {
        self.food_enthalpy = self.food_enthalpy.max(o.food_enthalpy);
        self.food_mass = self.food_mass.max(o.food_mass);
        self.oven = self.oven.max(o.oven);
    }
}

/// The batch at a pull: the body, every cell's lethality integral [s at the card's reference
/// temperature], the time in the oven and in each stage [s], and the oven's electricity so far
/// (none without an oven model, or once a combination stage has run).
#[derive(Clone)]
struct Snapshot {
    body: FoodBody,
    lethal_s: Vec<f64>,
    cook_s: f64,
    stage_s: Vec<f64>,
    electric_j: Option<f64>,
}

/// Adds every cell's lethality over a step from `before` to `after` [K].
fn add_lethality(
    card: &MicrobialSafetyCard,
    before: &[f64],
    after: &[f64],
    dt_s: f64,
    lethal_s: &mut [f64],
) -> Result<(), String> {
    for ((acc, t0), t1) in lethal_s.iter_mut().zip(before).zip(after) {
        *acc +=
            pasteurization_step_s(card, *t0, *t1, dt_s).map_err(|e| format!("lethality: {e:?}"))?;
    }
    Ok(())
}

/// The oven preheated in `mode` and idled before the load.
fn preheated(plan: &OvenPlan, mode: Mode, r: &Request) -> Result<Oven, String> {
    let s = r.site;
    let mut oven = Oven::new(&plan.spec, s.room_k, s.p_pa)?;
    let set_k = mode.set_k(oven.saturation_k());
    let om = mode.oven_mode();
    let target = match om {
        OvenMode::Convection => set_k,
        OvenMode::Steam => oven.saturation_k() - plan.spec.differential_k,
    };
    let mut t = 0.0;
    while oven.cavity_k() < target {
        if t > PREHEAT_LIMIT_S {
            return Err(format!(
                "the oven did not preheat to {} in four hours",
                mode.label()
            ));
        }
        let _preheat = oven.step(om, r.step_s, set_k, s.room_k, 0.0, 0.0, 0.0, false)?;
        t += r.step_s;
    }
    let mut idle = 0.0;
    while idle < plan.idle_before_load_s - 1e-9 {
        let dt = r.step_s.min(plan.idle_before_load_s - idle);
        let _idle = oven.step(om, dt, set_k, s.room_k, 0.0, 0.0, 0.0, false)?;
        idle += dt;
    }
    Ok(oven)
}

/// Cooks the batch through `stages`, keeping a snapshot the first step its core reaches each of
/// `pulls_k` (ascending); stops at the last pull or the request's longest cook. Returns the
/// snapshots, the core temperature reached [K] and the defects.
fn heat(
    r: &Request,
    stages: &[Stage],
    pulls_k: &[f64],
    cx: &Cx<'_>,
) -> Result<(Vec<Snapshot>, f64, Defects), String> {
    let s = r.site;
    let pid = &r.product.id;
    let mut body = FoodBody::new(&r.product.spec, r.product.start_k, r.product.batch_kg)
        .map_err(|e| format!("product {pid}: {e}"))?;
    let mut temps = body.cell_temperatures_k();
    let mut lethal = vec![0.0; temps.len()];
    let first = stages.first().ok_or("a program needs a stage")?.mode;
    let mut oven = r
        .oven
        .as_ref()
        .map(|plan| preheated(plan, first, r))
        .transpose()?;
    let mut combi_ran = false;
    let mut electric_j = 0.0;
    let mut stage_s = vec![0.0; stages.len()];
    let (mut t, mut i, mut next) = (0.0_f64, 0_usize, 0_usize);
    let mut d = Defects::default();
    let mut snaps = Vec::with_capacity(pulls_k.len());
    while next < pulls_k.len() && t < r.max_cook_s - 1e-9 {
        while i + 1 < stages.len() && stages[i].until_core_k.is_some_and(|u| body.core_k() >= u) {
            i += 1;
        }
        let mode = stages[i].mode;
        combi_ran |= matches!(mode, Mode::Combi { .. });
        let dt = r.step_s;
        let cavity_k = oven
            .as_ref()
            .map_or_else(|| mode.set_k(s.t_sat_k), Oven::cavity_k);
        let split_pair = if let Some(split) = r.food_face_split {
            let liner_area_m2 = r
                .oven
                .as_ref()
                .map_or(2.0, |plan| plan.spec.cavity_liner_area_m2());
            let coeffs = oven_food_face_coefficients(
                split,
                r.product.spec.geometry,
                cavity_k,
                body.surface_k(),
                body.outer_area_m2(),
                liner_area_m2,
                s.p_pa,
            )
            .map_err(|e| format!("product {pid} oven face split: {e}"))?;
            Some((coeffs.h_conv_w_m2_k, coeffs.h_rad_w_m2_k))
        } else {
            None
        };
        let st = body
            .step(
                dt,
                Boundary::all(
                    mode.surface(cavity_k, r.cavity_h_w_m2_k, split_pair, &s),
                    s.p_pa,
                ),
                cx,
            )
            .map_err(|e| format!("product {pid} in the oven: {e}"))?;
        d.food_enthalpy = d.food_enthalpy.max(st.enthalpy_defect.abs());
        d.food_mass = d.food_mass.max(st.mass_defect.abs());
        let now = body.cell_temperatures_k();
        add_lethality(&r.card, &temps, &now, dt, &mut lethal)?;
        temps = now;
        if let Some(o) = oven.as_mut() {
            let om = mode.oven_mode();
            // In steam the food's condensation draws on the cavity's steam; in dry heat the
            // vent carries off what the food gives.
            let condensed = if om == OvenMode::Steam {
                -st.water_out_kg
            } else {
                0.0
            };
            let set_k = mode.set_k(o.saturation_k());
            let os = o.step(om, dt, set_k, s.room_k, st.heat_in_j, condensed, 0.0, false)?;
            electric_j += os.electric_j;
            d.oven = d.oven.max(os.defect_rel);
        }
        stage_s[i] += dt;
        t += dt;
        while next < pulls_k.len() && body.core_k() >= pulls_k[next] {
            snaps.push(Snapshot {
                body: body.clone(),
                lethal_s: lethal.clone(),
                cook_s: t,
                stage_s: stage_s.clone(),
                electric_j: (oven.is_some() && !combi_ran).then_some(electric_j),
            });
            next += 1;
        }
    }
    Ok((snaps, body.core_k(), d))
}

/// The batch after its rest.
#[derive(Debug, Clone, PartialEq)]
struct Outcome {
    pull_core_k: f64,
    cook_s: f64,
    stage_s: Vec<f64>,
    rest_s: f64,
    peak_core_k: f64,
    loss_fraction: f64,
    log10_reduction: f64,
    browning: f64,
    electric_j: Option<f64>,
}

/// Rests the batch pulled at `snap` for `rest_s` in the room's still air.
fn rest(
    r: &Request,
    snap: &Snapshot,
    rest_s: f64,
    cx: &Cx<'_>,
) -> Result<(Outcome, Defects), String> {
    let s = r.site;
    let pid = &r.product.id;
    let mut body = snap.body.clone();
    let mut lethal = snap.lethal_s.clone();
    let mut temps = body.cell_temperatures_k();
    let pull_core_k = body.core_k();
    let mut peak_core_k = pull_core_k;
    let mut d = Defects::default();
    let mut t = 0.0;
    while t < rest_s - 1e-9 {
        let dt = r.step_s.min(rest_s - t);
        let ts = body.surface_k();
        let h = r
            .product
            .piece
            .natural_h(ts, s.room_k, s.p_pa)
            .map_err(|e| format!("product {pid} resting: {e}"))?
            + food_rad_h(ts, s.room_k);
        let air = Surface::Air {
            t_k: s.room_k,
            rh: s.room_rh,
            h_w_m2_k: h,
        };
        let st = body
            .step(dt, Boundary::all(air, s.p_pa), cx)
            .map_err(|e| format!("product {pid} resting: {e}"))?;
        d.food_enthalpy = d.food_enthalpy.max(st.enthalpy_defect.abs());
        d.food_mass = d.food_mass.max(st.mass_defect.abs());
        let now = body.cell_temperatures_k();
        add_lethality(&r.card, &temps, &now, dt, &mut lethal)?;
        temps = now;
        peak_core_k = peak_core_k.max(body.core_k());
        t += dt;
    }
    let cold_s = lethal.iter().copied().fold(f64::INFINITY, f64::min);
    Ok((
        Outcome {
            pull_core_k,
            cook_s: snap.cook_s,
            stage_s: snap.stage_s.clone(),
            rest_s,
            peak_core_k,
            loss_fraction: body.mass_loss_fraction(),
            log10_reduction: r.card.log10_reduction(cold_s),
            browning: body.surface_browning(),
            electric_j: snap.electric_j,
        },
        d,
    ))
}

/// What keeps an outcome from being served: lethality or browning short of the request's.
fn shortfalls(r: &Request, o: &Outcome) -> Vec<String> {
    let mut v = Vec::new();
    if o.log10_reduction < r.target_log10 {
        v.push(format!(
            "lethality {:.2} log10 is short of the {:.2} target",
            o.log10_reduction, r.target_log10
        ));
    }
    if o.browning < r.browning_min {
        v.push(format!(
            "browning {:.3} is short of the {:.3} minimum",
            o.browning, r.browning_min
        ));
    }
    v
}

/// One program, evaluated.
#[derive(Debug, Clone, PartialEq)]
struct Evaluated {
    id: String,
    stages: Vec<Stage>,
    rest_s: f64,
    outcome: Option<Outcome>,
    feasible: bool,
    why_not: Vec<String>,
}

fn short_of(r: &Request, reached_k: f64, wanted_k: f64) -> String {
    format!(
        "the core reached {:.1} C in {:.0} min, short of {:.1} C",
        reached_k - 273.15,
        r.max_cook_s / 60.0,
        wanted_k - 273.15
    )
}

/// Every program the search builds from `stages` (one per rest), each at its lowest feasible
/// pull.
fn search_stages(
    r: &Request,
    stages: &[Stage],
    pulls_k: &[f64],
    defects: &mut Defects,
) -> Result<Vec<Evaluated>, String> {
    let (snaps, reached_k, d) = with_cx(SEED, |cx| heat(r, stages, pulls_k, cx))?;
    defects.merge(d);
    let label = stages_label(stages);
    let mut out = Vec::with_capacity(r.search.rest_s.len());
    for &rest_s in &r.search.rest_s {
        let id = format!("{label}|rest{:.0}", rest_s / 60.0);
        let mut memo: BTreeMap<usize, Outcome> = BTreeMap::new();
        let mut at = |k: usize, defects: &mut Defects| -> Result<Outcome, String> {
            if let Some(o) = memo.get(&k) {
                return Ok(o.clone());
            }
            let (o, d) = with_cx(SEED, |cx| rest(r, &snaps[k], rest_s, cx))?;
            defects.merge(d);
            memo.insert(k, o.clone());
            Ok(o)
        };
        // Feasibility rises with the pull: the first feasible snapshot.
        let (mut lo, mut hi) = (0_usize, snaps.len());
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if shortfalls(r, &at(mid, &mut *defects)?).is_empty() {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        let e = if lo < snaps.len() {
            Evaluated {
                id,
                stages: stages.to_vec(),
                rest_s,
                outcome: Some(at(lo, &mut *defects)?),
                feasible: true,
                why_not: Vec::new(),
            }
        } else {
            let outcome = match snaps.len().checked_sub(1) {
                Some(last) => Some(at(last, &mut *defects)?),
                None => None,
            };
            let mut why_not = outcome.as_ref().map_or_else(Vec::new, |o| shortfalls(r, o));
            if snaps.len() < pulls_k.len() {
                why_not.push(short_of(r, reached_k, r.search.pull_hi_k));
            }
            Evaluated {
                id,
                stages: stages.to_vec(),
                rest_s,
                outcome,
                feasible: false,
                why_not,
            }
        };
        out.push(e);
    }
    Ok(out)
}

/// The operator's current program, as given.
fn evaluate_current(r: &Request, defects: &mut Defects) -> Result<Evaluated, String> {
    let c = &r.current;
    let (snaps, reached_k, d) = with_cx(SEED, |cx| heat(r, &c.stages, &[c.pull_k], cx))?;
    defects.merge(d);
    let (outcome, why_not) = match snaps.first() {
        Some(snap) => {
            let (o, d) = with_cx(SEED, |cx| rest(r, snap, c.rest_s, cx))?;
            defects.merge(d);
            let why = shortfalls(r, &o);
            (Some(o), why)
        }
        None => (None, vec![short_of(r, reached_k, c.pull_k)]),
    };
    Ok(Evaluated {
        id: "current".to_owned(),
        stages: c.stages.clone(),
        rest_s: c.rest_s,
        feasible: outcome.is_some() && why_not.is_empty(),
        outcome,
        why_not,
    })
}

/// The stage lists the search builds: each first and each second stage alone, then each first
/// stage switched to each different second stage at each switch temperature.
fn programs(r: &Request) -> Vec<Vec<Stage>> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    let mut push = |stages: Vec<Stage>| {
        if seen.insert(stages_label(&stages)) {
            out.push(stages);
        }
    };
    for &mode in r.search.first.iter().chain(&r.search.then) {
        push(vec![Stage {
            mode,
            until_core_k: None,
        }]);
    }
    for &f in &r.search.first {
        for &sw in &r.search.switch_k {
            for &t in &r.search.then {
                if f != t {
                    push(vec![
                        Stage {
                            mode: f,
                            until_core_k: Some(sw),
                        },
                        Stage {
                            mode: t,
                            until_core_k: None,
                        },
                    ]);
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Money and the report
// ---------------------------------------------------------------------------------------------

/// Dollars per batch: the product lost to cook loss, the energy, the oven time.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Money {
    loss_usd: f64,
    energy_usd: Option<f64>,
    time_usd: Option<f64>,
}

fn money(r: &Request, o: &Outcome) -> Money {
    Money {
        loss_usd: r.product.batch_kg * r.product.usd_per_kg * o.loss_fraction,
        energy_usd: o
            .electric_j
            .zip(r.electricity_usd_per_kwh)
            .map(|(j, price)| j / 3.6e6 * price),
        time_usd: r.oven_time_usd_per_h.map(|rate| o.cook_s / 3_600.0 * rate),
    }
}

fn objective(m: Money, with_energy: bool) -> f64 {
    m.loss_usd + m.energy_usd.filter(|_| with_energy).unwrap_or(0.0) + m.time_usd.unwrap_or(0.0)
}

fn opt_num(v: Option<f64>) -> JsonValue {
    v.map_or(JsonValue::Null, |x| num(round3(x)))
}

fn program_json(r: &Request, e: &Evaluated, with_energy: bool) -> JsonValue {
    let stages = JsonValue::Array(
        e.stages
            .iter()
            .enumerate()
            .map(|(i, st)| {
                let fraction = match st.mode {
                    Mode::Combi { steam_fraction, .. } => num(round3(steam_fraction)),
                    _ => JsonValue::Null,
                };
                object(vec![
                    ("mode", text(st.mode.name())),
                    (
                        "cavity_c",
                        num(round3(st.mode.set_k(r.site.t_sat_k) - 273.15)),
                    ),
                    ("steam_fraction", fraction),
                    ("until_core_c", opt_num(st.until_core_k.map(|u| u - 273.15))),
                    (
                        "min",
                        opt_num(e.outcome.as_ref().map(|o| o.stage_s[i] / 60.0)),
                    ),
                ])
            })
            .collect(),
    );
    let o = e.outcome.as_ref();
    let m = o.map(|o| money(r, o));
    object(vec![
        ("id", text(&e.id)),
        ("stages", stages),
        ("rest_min", num(round3(e.rest_s / 60.0))),
        ("feasible", JsonValue::Bool(e.feasible)),
        ("why_not", strings(e.why_not.iter().map(String::as_str))),
        ("pull_core_c", opt_num(o.map(|o| o.pull_core_k - 273.15))),
        ("cook_min", opt_num(o.map(|o| o.cook_s / 60.0))),
        ("peak_core_c", opt_num(o.map(|o| o.peak_core_k - 273.15))),
        (
            "yield_pct",
            opt_num(o.map(|o| 100.0 * (1.0 - o.loss_fraction))),
        ),
        (
            "loss_kg",
            opt_num(o.map(|o| o.loss_fraction * r.product.batch_kg)),
        ),
        ("lethality_log10", opt_num(o.map(|o| o.log10_reduction))),
        (
            "lethality_margin_log10",
            opt_num(o.map(|o| o.log10_reduction - r.target_log10)),
        ),
        ("browning", opt_num(o.map(|o| o.browning))),
        (
            "energy_kwh",
            opt_num(o.and_then(|o| o.electric_j).map(|j| j / 3.6e6)),
        ),
        ("usd_cook_loss", opt_num(m.map(|m| m.loss_usd))),
        (
            "usd_energy",
            opt_num(m.and_then(|m| m.energy_usd.filter(|_| with_energy))),
        ),
        ("usd_oven_time", opt_num(m.and_then(|m| m.time_usd))),
        (
            "usd_per_batch",
            opt_num(m.map(|m| objective(m, with_energy))),
        ),
    ])
}

fn fmt_opt(v: Option<f64>, digits: usize) -> String {
    v.map_or_else(|| "none".to_owned(), |x| format!("{x:.digits$}"))
}

fn program_line(kind: &str, r: &Request, e: &Evaluated, with_energy: bool) -> String {
    let o = e.outcome.as_ref();
    format!(
        "{kind} id={} feasible={} pull_c={} cook_min={} yield_pct={} usd_per_batch={} \
         lethality_margin_log={} browning={}",
        e.id,
        e.feasible,
        fmt_opt(o.map(|o| o.pull_core_k - 273.15), 1),
        fmt_opt(o.map(|o| o.cook_s / 60.0), 1),
        fmt_opt(o.map(|o| 100.0 * (1.0 - o.loss_fraction)), 2),
        fmt_opt(o.map(|o| objective(money(r, o), with_energy)), 2),
        fmt_opt(o.map(|o| o.log10_reduction - r.target_log10), 2),
        fmt_opt(o.map(|o| o.browning), 3),
    )
}

/// The whole report, and one log line per program.
fn cook_yield_report(
    r: &Request,
    request_digest: &str,
) -> Result<(JsonValue, Vec<String>), String> {
    let n = ((r.search.pull_hi_k - r.search.pull_lo_k) / PULL_GRID_K).round() as usize;
    let pulls_k: Vec<f64> = (0..=n)
        .map(|i| r.search.pull_lo_k + PULL_GRID_K * i as f64)
        .collect();
    let mut defects = Defects::default();
    let mut evaluated = Vec::new();
    for stages in programs(r) {
        evaluated.extend(search_stages(r, &stages, &pulls_k, &mut defects)?);
    }
    let current = evaluate_current(r, &mut defects)?;
    let energy_everywhere = evaluated
        .iter()
        .chain(std::iter::once(&current))
        .filter_map(|e| e.outcome.as_ref())
        .all(|o| o.electric_j.is_some());
    let with_energy = r.oven.is_some() && energy_everywhere && r.electricity_usd_per_kwh.is_some();
    let mut not_computed = Vec::new();
    if r.oven.is_none() {
        not_computed.push(
            "energy: the request names no oven record (oven.astm_record), so the cavity holds its \
             setpoint and its electricity is not modelled"
                .to_owned(),
        );
    } else if !energy_everywhere {
        not_computed.push(
            "energy: the oven model has no combination mode, so programs with a combination \
             stage carry no energy and energy is left out of every program's cost"
                .to_owned(),
        );
    }
    if r.electricity_usd_per_kwh.is_none() {
        not_computed
            .push("energy cost: the request gives no prices.electricity_usd_per_kwh".to_owned());
    }
    if r.oven_time_usd_per_h.is_none() {
        not_computed
            .push("oven time cost: the request gives no prices.oven_time_usd_per_h".to_owned());
    }
    let mut terms = vec!["cook loss at the product's price"];
    if with_energy {
        terms.push("electricity at the tariff");
    }
    if r.oven_time_usd_per_h.is_some() {
        terms.push("oven time at its rate");
    }
    let score = |e: &Evaluated| {
        e.outcome
            .as_ref()
            .map_or((f64::INFINITY, f64::INFINITY), |o| {
                (objective(money(r, o), with_energy), o.loss_fraction)
            })
    };
    let best = evaluated
        .iter()
        .chain(std::iter::once(&current))
        .filter(|e| e.feasible)
        .min_by(|a, b| {
            let (sa, sb) = (score(a), score(b));
            sa.0.total_cmp(&sb.0).then(sa.1.total_cmp(&sb.1))
        });
    if best.is_none() {
        not_computed.push(
            "recommendation: no program met both the lethality target and the browning minimum"
                .to_owned(),
        );
    }
    let gains = best
        .filter(|_| current.feasible)
        .and_then(|b| b.outcome.as_ref().zip(current.outcome.as_ref()))
        .map(|(b, c)| {
            (
                objective(money(r, c), with_energy) - objective(money(r, b), with_energy),
                100.0 * (c.loss_fraction - b.loss_fraction),
            )
        });
    let mut lines: Vec<String> = evaluated
        .iter()
        .map(|e| program_line("program", r, e, with_energy))
        .collect();
    lines.push(program_line("current", r, &current, with_energy));
    if let Some(b) = best {
        lines.push(format!(
            "{} savings_usd_per_batch={} yield_gain_points={}",
            program_line("recommended", r, b, with_energy),
            fmt_opt(gains.map(|g| g.0), 2),
            fmt_opt(gains.map(|g| g.1), 2)
        ));
    }
    let p = &r.product;
    let oven = r.oven.as_ref().map_or(JsonValue::Null, |o| {
        object(vec![
            ("astm_record", text(&o.record)),
            ("element_w", num(round3(o.spec.element_w))),
            ("ua_w_k", num(round3(o.spec.ua_w_k))),
            ("cavity_j_k", num(round3(o.spec.cavity_j_k))),
            ("heat_up_k_s", opt_num(o.spec.heat_up_k_s)),
            (
                "steam_generator_w",
                opt_num(o.spec.steam.map(|g| g.element_w)),
            ),
            (
                "steam_leak_g_s",
                opt_num(o.spec.steam.map(|g| g.leak_kg_s * 1e3)),
            ),
            (
                "idle_before_load_min",
                num(round3(o.idle_before_load_s / 60.0)),
            ),
        ])
    });
    let basis_label = if r.food_face_split.is_some() {
        format!(
            "{} (convection-split-ungraded: forced-convection sphere correlation and two-surface \
             gray radiation are outside the graded oven envelope)",
            basis_for("cook-yield", "")
        )
    } else {
        basis_for("cook-yield", COOK_YIELD_FAMILY)
    };
    let report = object(vec![
        ("schema", text(COOK_YIELD_SCHEMA)),
        ("authority", text(KITCHEN_RUN_AUTHORITY)),
        ("evidence_color", text("Estimated")),
        ("basis", text(&basis_label)),
        ("model", text("porous")),
        ("request_blake3", text(request_digest)),
        ("assumptions", strings(ASSUMPTIONS)),
        (
            "product",
            object(vec![
                ("id", text(&p.id)),
                ("card", text(&p.card_id)),
                ("family", text(p.spec.family.name())),
                ("piece_kg", num(round3(p.piece_kg))),
                ("pieces", num(round3(p.batch_kg / p.piece_kg))),
                ("batch_kg", num(round3(p.batch_kg))),
                ("start_c", num(round3(p.start_k - 273.15))),
                ("usd_per_kg", num(round3(p.usd_per_kg))),
            ]),
        ),
        (
            "lethality",
            object(vec![
                ("card", text(&r.card_name)),
                ("t_ref_c", num(round3(r.card.t_ref_k - 273.15))),
                ("z_k", num(r.card.z_k)),
                ("d_ref_s", num(r.card.d_ref_s)),
                (
                    "t_lethal_min_c",
                    num(round3(r.card.t_lethal_min_k - 273.15)),
                ),
                ("target_log10", num(r.target_log10)),
            ]),
        ),
        ("browning_min", num(r.browning_min)),
        ("boiling_point_c", num(round3(r.site.t_sat_k - 273.15))),
        ("oven", oven),
        ("objective_terms", strings(terms)),
        (
            "not_computed",
            strings(not_computed.iter().map(String::as_str)),
        ),
        ("current", program_json(r, &current, with_energy)),
        (
            "recommended",
            best.map_or(JsonValue::Null, |b| program_json(r, b, with_energy)),
        ),
        ("savings_usd_per_batch", opt_num(gains.map(|g| g.0))),
        ("yield_gain_points", opt_num(gains.map(|g| g.1))),
        (
            "programs",
            JsonValue::Array(
                evaluated
                    .iter()
                    .map(|e| program_json(r, e, with_energy))
                    .collect(),
            ),
        ),
        ("max_food_enthalpy_defect", num(defects.food_enthalpy)),
        ("max_food_mass_defect", num(defects.food_mass)),
        ("max_oven_defect", num(defects.oven)),
    ]);
    Ok((report, lines))
}

/// `frankensim kitchen-opt cook-yield <request.json> <out_dir>` on the porous model.
#[must_use]
pub(crate) fn run(request_path: &Path, out_dir: &Path, mode: OutputMode) -> CommandOutput {
    let source = match read_bounded_utf8(request_path) {
        Ok(s) => s,
        Err(e) => {
            let diag = Diagnostic::new(
                "kitchen-opt",
                "cli-kitchen-opt-io",
                e,
                "pass a readable UTF-8 request file",
            );
            return refusal(mode, exit::INPUT, &diag, None);
        }
    };
    let request_dir = request_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let digest = hash_bytes(source.as_bytes()).to_string();
    let outcome = parse_request(&source, request_dir).and_then(|r| cook_yield_report(&r, &digest));
    let (report, lines) = match outcome {
        Ok(o) => o,
        Err(e) => {
            let diag = Diagnostic::new(
                "kitchen-opt",
                "kitchen-cook-yield-refused",
                e,
                "fix the named field",
            );
            return refusal(
                mode,
                exit::REFUSED,
                &diag,
                Some(("kitchen-opt", "refused", "inputs", None, 1)),
            );
        }
    };
    let payload = match write_canonical_json(&report) {
        Ok(p) => p,
        Err(e) => {
            let diag = Diagnostic::new(
                "kitchen-opt",
                "kitchen-cook-yield-encode",
                e.to_string(),
                "report a bug",
            );
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };
    let out_file = out_dir.join(COOK_YIELD_FILE);
    let part = out_dir.join(format!("{COOK_YIELD_FILE}.part"));
    let written = fs::create_dir_all(out_dir)
        .and_then(|()| fs::write(&part, payload.as_bytes()))
        .and_then(|()| fs::rename(&part, &out_file));
    if let Err(e) = written {
        let diag = Diagnostic::new(
            "kitchen-opt",
            "cli-kitchen-opt-io",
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
            s.push_str(
                ",\"command\":\"kitchen-opt cook-yield\",\"status\":\"ok\",\"model\":\"porous\",\"authority\":",
            );
            push_json_string(&mut s, KITCHEN_RUN_AUTHORITY);
            s.push_str(",\"artifact_path\":");
            push_json_string(&mut s, &out_file.to_string_lossy());
            s.push_str(",\"cook_yield_blake3\":");
            push_json_string(&mut s, &report_digest);
            s.push_str(",\"cook_yield\":");
            s.push_str(&payload);
            s.push_str("}\n");
            s
        }
        OutputMode::Text => {
            let mut s = format!(
                "status=ok\ncommand=kitchen-opt cook-yield\nmodel=porous\nauthority={KITCHEN_RUN_AUTHORITY}\nartifact={}\ncook_yield_blake3={report_digest}\n",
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

    /// Chicken breasts in a cavity that holds its setpoint, with `current` and `search` (JSON
    /// object text) and `oven` (JSON member text, or empty).
    fn breasts(current: &str, search: &str, oven: &str) -> String {
        format!(
            r#"{{"schema":"{COOK_YIELD_REQUEST_SCHEMA}","model":"porous",
              "site":{{"elevation_m":0,"room_c":24,"room_rh":0.5}},
              "product":{{"id":"breasts","card":"chicken-breast-skinless","family":"muscle","shape":"slab","size_mm":[20,75,160],"batch_kg":6,"start_c":4,"usd_per_kg":7.5}},
              "lethality":{{"card":"usda-fsis-poultry-salmonella","target_log10":7.0}},
              "browning_min":0.0,"cavity_h_w_m2_k":27.5,"step_s":10,"max_cook_min":90,
              "prices":{{"oven_time_usd_per_h":20}},{oven}
              "current":{current},"search":{search}}}"#
        )
    }

    const ONE_DRY: &str =
        r#"{"first":[{"mode":"dry","set_c":190}],"pull_core_c":[60,76],"rest_min":[0,4]}"#;

    fn request(source: &str) -> Request {
        parse_request(source, here()).expect("request")
    }

    fn current_loss(steam_fraction: f64) -> f64 {
        let r = request(&breasts(
            &format!(
                r#"{{"stages":[{{"mode":"combi","set_c":170,"steam_fraction":{steam_fraction}}}],"pull_core_c":70,"rest_min":0}}"#
            ),
            ONE_DRY,
            "",
        ));
        let e = evaluate_current(&r, &mut Defects::default()).expect("current");
        e.outcome.expect("reached the pull").loss_fraction
    }

    #[test]
    fn more_steam_in_the_cavity_loses_less_at_the_same_pull() {
        let (dry, humid) = (current_loss(0.05), current_loss(0.6));
        assert!(
            humid < dry,
            "cook loss at 60 % steam {humid} is not below that at 5 % steam {dry}"
        );
    }

    #[test]
    fn every_feasible_program_meets_the_target_and_the_report_repeats() {
        let source = breasts(
            r#"{"stages":[{"mode":"dry","set_c":190}],"pull_core_c":74,"rest_min":0}"#,
            ONE_DRY,
            "",
        );
        let r = request(&source);
        let (a, lines) = cook_yield_report(&r, "digest").expect("report");
        let (b, _) = cook_yield_report(&r, "digest").expect("report");
        assert_eq!(a, b, "the report is deterministic");
        assert_eq!(
            lines.iter().filter(|l| l.starts_with("program ")).count(),
            2
        );
        let evaluated = search_stages(
            &r,
            &[Stage {
                mode: Mode::Dry { set_k: 463.15 },
                until_core_k: None,
            }],
            &[333.15, 338.15, 343.15, 348.15],
            &mut Defects::default(),
        )
        .expect("search");
        for e in &evaluated {
            let o = e.outcome.as_ref().expect("outcome");
            assert!(e.feasible, "{}: {:?}", e.id, e.why_not);
            assert!(o.log10_reduction >= r.target_log10, "{}", e.id);
        }
        // A rest's carryover lets the pull come earlier.
        let pull = |e: &Evaluated| e.outcome.as_ref().map(|o| o.pull_core_k).expect("pull");
        assert!(pull(&evaluated[1]) <= pull(&evaluated[0]));
    }

    #[test]
    fn the_combination_oven_record_calibrates_to_its_own_idles() {
        let source = breasts(
            r#"{"stages":[{"mode":"steam"}],"pull_core_c":74,"rest_min":0}"#,
            ONE_DRY,
            r#""oven":{"astm_record":"astm-f2861/f2861-electric-combi-22kw-12-pan","differential_k":2,"water_in_c":15,"idle_before_load_min":10},"#,
        );
        let r = request(&source);
        let spec = r.oven.expect("oven").spec;
        let g = spec.steam.expect("steam generator");
        assert!(g.leak_kg_s > 0.0 && g.leak_kg_s < 1e-3, "{}", g.leak_kg_s);
        // The convection idle the wall conductance came from: 1.06 kW at 351 F in a 74.2 F room.
        let room = f_to_k(74.2);
        let idle = Oven::new(&spec, room, 101_325.0)
            .expect("oven")
            .steady_idle_w(OvenMode::Convection, f_to_k(351.0) + 1.0, room)
            .expect("idle");
        assert!((idle - 1_060.0).abs() < 1e-6, "{idle}");
        // The convection preheat's 53.2 F/min, 74.8 F to 350 F in 5.17 minutes.
        let rate = spec.heat_up_k_s.expect("a combination oven's heat-up rate");
        assert!((rate * 1.8 * 60.0 - 275.2 / 5.17).abs() < 1e-9, "{rate}");
    }

    #[test]
    fn requests_that_cannot_run_are_refused() {
        let convection_only = r#""oven":{"astm_record":"astm-f1496/f1496-electric-convection-oven-15kw-5-pan","differential_k":2,"water_in_c":15,"idle_before_load_min":10},"#;
        let cases = [
            (
                breasts(
                    r#"{"stages":[{"mode":"steam"}],"pull_core_c":74,"rest_min":0}"#,
                    ONE_DRY,
                    convection_only,
                ),
                "no steam generator",
            ),
            (
                breasts(
                    r#"{"stages":[{"mode":"dry","set_c":190,"until_core_c":50}],"pull_core_c":74,"rest_min":0}"#,
                    ONE_DRY,
                    "",
                ),
                "takes no until_core_c",
            ),
            (
                breasts(
                    r#"{"stages":[{"mode":"dry","set_c":190}],"pull_core_c":74,"rest_min":0}"#,
                    r#"{"first":[{"mode":"steam"}],"then":[{"mode":"dry","set_c":200}],"switch_core_c":[65],"pull_core_c":[60,76],"rest_min":[0]}"#,
                    "",
                ),
                "below the lowest pull",
            ),
            (
                breasts(
                    r#"{"stages":[{"mode":"dry","set_c":190}],"pull_core_c":74,"rest_min":0}"#,
                    ONE_DRY,
                    "",
                )
                .replace("usda-fsis-poultry-salmonella", "listeria"),
                "is not usda-fsis-beef-salmonella",
            ),
        ];
        for (source, want) in cases {
            let e = parse_request(&source, here()).expect_err(want);
            assert!(e.contains(want), "{e}");
        }
    }

    #[test]
    fn food_face_split_replaces_cavity_h_override_and_refuses_ambiguity() {
        let base = breasts(
            r#"{"stages":[{"mode":"dry","set_c":190}],"pull_core_c":74,"rest_min":0}"#,
            ONE_DRY,
            "",
        );
        // Replacing `cavity_h_w_m2_k` with `food_face_split` parses cleanly and runs.
        let split_src = base.replace(
            r#""cavity_h_w_m2_k":27.5"#,
            r#""food_face_split":{"air_speed_m_s":1.5,"liner_card":"cookware-ss304","liner_seasoned":false}"#,
        );
        let req = parse_request(&split_src, here()).expect("split cook-yield request");
        let split = req.food_face_split.expect("food_face_split set");
        assert!((split.air_speed_m_s - 1.5).abs() < 1.0e-12);
        assert!((split.liner_emissivity - 0.20).abs() < 1.0e-12);
        let eval =
            evaluate_current(&req, &mut Defects::default()).expect("split cook-yield evaluates");
        let outcome = eval.outcome.expect("split cook-yield reached pull");
        assert!(outcome.cook_s > 0.0);

        // Combining `oven` with `food_face_split` wires the split into the calibrated `OvenSpec`
        // and explicitly marks the report basis as `ungraded (convection-split-ungraded: ...)`.
        let with_oven_src = breasts(
            r#"{"stages":[{"mode":"dry","set_c":190}],"pull_core_c":74,"rest_min":0}"#,
            ONE_DRY,
            r#""oven":{"astm_record":"astm-f1496/f1496-electric-convection-oven-15kw-5-pan","differential_k":2,"water_in_c":15,"idle_before_load_min":5},"#,
        )
        .replace(
            r#""cavity_h_w_m2_k":27.5"#,
            r#""food_face_split":{"air_speed_m_s":1.5,"liner_card":"cookware-ss304","liner_seasoned":false}"#,
        );
        let oven_req =
            parse_request(&with_oven_src, here()).expect("split cook-yield request with oven");
        let calibrated_split = oven_req
            .oven
            .as_ref()
            .expect("oven present")
            .spec
            .food_face_split
            .expect("calibrated OvenSpec carries food_face_split");
        assert_eq!(calibrated_split, split);
        let (report, _) = cook_yield_report(&oven_req, "test-split-digest").expect("report");
        let basis = match &report {
            JsonValue::Object(map) => match map.get("basis") {
                Some(JsonValue::String(s)) => s.as_str(),
                other => panic!("unexpected basis value: {other:?}"),
            },
            other => panic!("unexpected report root: {other:?}"),
        };
        assert!(
            basis.starts_with("ungraded") && basis.contains("convection-split-ungraded"),
            "split cook-yield report must declare ungraded basis, got: {basis}"
        );

        // Giving both `cavity_h_w_m2_k` and `food_face_split` must be refused.
        let both_src = base.replace(
            r#""cavity_h_w_m2_k":27.5"#,
            r#""cavity_h_w_m2_k":27.5,"food_face_split":{"air_speed_m_s":1.5,"liner_emissivity":0.2}"#,
        );
        let err = parse_request(&both_src, here()).expect_err("ambiguous cook-yield h");
        assert!(err.contains("not both"), "{err}");
    }
}
