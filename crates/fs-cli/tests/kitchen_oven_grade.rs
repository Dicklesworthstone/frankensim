//! ASTM F1496 convection-oven and F2861 combination-oven grades, computed from the kitchen oven
//! model.
//!
//! The Food Service Technology Center preheats an oven from room temperature, idles it, and
//! cooks a heavy load: every rack at once, whole potatoes from room temperature until the
//! monitored potatoes' centres reach the done temperature (205 F baked in convection, 195 F in
//! steam). The brand-free references under `data/kitchens/references/` carry two such reports:
//! a five-pan electric convection oven (`astm-f1496/`, report 501322014.02-R0) and a twelve-pan
//! electric combination oven (`astm-f2861/`, report 501322027.00-R0), whose heavy loads ran in
//! convection mode (russets on shallow pans) and in steam mode (red potatoes in deep pans).
//!
//! The reports give the cavity, the input and the pans; nothing gives what the cavity loses to
//! the room, the heat capacity that heats with its air, nor the steam a saturated cavity leaks.
//! Those are calibrated on each oven's own preheat and idle tests, and the heavy loads, which the
//! calibration never saw, are the locked holdouts (the holdout manifests mark them so):
//!
//! - the wall conductance is the convection idle rate over the cavity's rise above the room;
//! - the cavity heat capacity makes the convection preheat, driven at its mean power, reach its
//!   final temperature at the measured time (closed form for the lumped node);
//! - the combination oven's leak is what its steam idle rate leaves after the walls' loss, the
//!   condensate draining off the walls, at the model's own steady steam idle.
//!
//! The heavy load then runs as the test does, from cold: the preheat, an idle, and the load at
//! once, one F1 food body standing for every potato, its face in the cavity at the oven's
//! apparent coefficient (fan-forced ovens, Carson, Willix & North 2006), the pans one lumped
//! node at the same coefficient. The graded observables are the production capacity (the
//! load's raw weight over the model's cook time) and the cooking-energy efficiency (the lab's
//! ASTM energy to food and pans per pound, over the model's electricity).
//!
//! As in the other grade tests, a committed request (`requests/<id>.request.json`) must match what
//! the model computes now, number for number (relative 1e-9), and the committed receipts in
//! `data/kitchens/grades/<family>/receipt.jsonl` are `kitchengrade grade` runs over those files.
//! A request missing or stale is printed between `--- BEGIN` and `--- END` lines, and a stale one
//! fails the test once all have been rendered
//! (`cargo test -p fs-cli --test kitchen_oven_grade -- --nocapture`).

use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};

use fs_cli::kitchen_appliance::{
    BTU_J, CP_SS304_300K_J_KG_K, CP_SS304_400K_J_KG_K, INCH_M, LB_KG, Oven, OvenCookRun,
    OvenCookTest, OvenMode, OvenSpec, SteamGenerator, f_to_k, k_to_f, oven_preheat_s,
    run_oven_cook, with_cx,
};
use fs_cli::kitchen_food::{ClosureFamily, FoodCard, FoodGeometry, FoodSpec, find_food_card};
use fs_scenario::kitchen::{
    JsonValue, assert_wire_oem_clean, barometric_pressure_pa, parse_canonical_json,
};

/// KQ0 conservation ceiling used by every kitchen grade.
const KQ0_LIMIT: f64 = 1.0e-9;
/// Kitchen family of the references.
const FAMILY: &str = "commercial-ovens-and-steamers";
/// Model step [s].
const STEP_S: f64 = 1.0;
/// Loose ruler: the 10% ceiling the other kitchen grades use.
const LOOSE_FRACTION: f64 = 0.10;
/// Room relative humidity. The reports give none; the convection vent holds the cavity air at
/// the room's vapour pressure.
const ROOM_RH: f64 = 0.5;
/// Idle between the preheat and the load [s]. The reports give none.
const SETTLE_S: f64 = 900.0;
/// Thermostat switching differential [K]. The reports give none.
const DIFFERENTIAL_K: f64 = 2.0;
/// Apparent (convective plus radiative) coefficient from a fan-forced cavity to food on its
/// racks [W/(m^2 K)]: the middle of the 15 to 40 W/(m^2 K) Carson, Willix & North (2006)
/// measured in fan-forced convection ovens, fixed before any heavy load was run.
const CAVITY_H_W_M2_K: f64 = 27.5;
/// Seed of the deterministic execution context.
const SEED: u64 = 1_496;
/// Sheet-pan aluminium card (the 5052 sheet card: the pans' alloy is not given).
const ALUMINIUM_PACK: &str =
    "data/matdb/seed-v1/aluminum-5052-austral-wright-reference/properties.tsv";
/// Food cells across a potato's radius.
const FOOD_CELLS: usize = 12;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// One graded heavy load.
#[derive(Debug, Clone, Copy)]
struct Load {
    /// The reference it belongs to.
    reference: &'static str,
    /// Its directory under `data/kitchens/references/`.
    dir: &'static str,
    /// How the oven heats.
    mode: OvenMode,
    /// The mode's key in the reference.
    key: &'static str,
    /// Scenario id suffix.
    suffix: &'static str,
    /// Food card of the potatoes.
    card: &'static str,
}

const CONVECTION_OVEN: &str = "f1496-electric-convection-oven-15kw-5-pan";
const COMBI_OVEN: &str = "f2861-electric-combi-22kw-12-pan";

/// The three heavy loads: whole russets on the convection oven's sheet pans, whole russets on the
/// combination oven's shallow pans in convection, whole red potatoes in its deep pans in steam
/// (the yellow-flesh card: the nearest raw thin-skinned potato card).
const LOADS: [Load; 3] = [
    Load {
        reference: CONVECTION_OVEN,
        dir: "astm-f1496",
        mode: OvenMode::Convection,
        key: "convection",
        suffix: "-heavy-load",
        card: "potato-russet-whole",
    },
    Load {
        reference: COMBI_OVEN,
        dir: "astm-f2861",
        mode: OvenMode::Convection,
        key: "convection",
        suffix: "-convection-heavy-load",
        card: "potato-russet-whole",
    },
    Load {
        reference: COMBI_OVEN,
        dir: "astm-f2861",
        mode: OvenMode::Steam,
        key: "steam",
        suffix: "-steam-heavy-load",
        card: "potato-yukon-gold",
    },
];

// ---------------------------------------------------------------------------------------------
// Reading the references and the cards
// ---------------------------------------------------------------------------------------------

fn at<'a>(v: &'a JsonValue, path: &str) -> &'a JsonValue {
    let mut cur = v;
    for key in path.split('.') {
        cur = match cur {
            JsonValue::Object(m) => m
                .get(key)
                .unwrap_or_else(|| panic!("reference lacks {path}")),
            _ => panic!("reference {path}: {key} is not inside an object"),
        };
    }
    cur
}

fn has(v: &JsonValue, path: &str) -> bool {
    let mut cur = v;
    for key in path.split('.') {
        match cur {
            JsonValue::Object(m) => match m.get(key) {
                Some(next) => cur = next,
                None => return false,
            },
            _ => return false,
        }
    }
    true
}

fn num(v: &JsonValue, path: &str) -> f64 {
    match at(v, path) {
        JsonValue::Number(x) => *x,
        other => panic!("reference {path} is not a number: {other:?}"),
    }
}

fn text<'a>(v: &'a JsonValue, path: &str) -> &'a str {
    match at(v, path) {
        JsonValue::String(s) => s,
        other => panic!("reference {path} is not a string: {other:?}"),
    }
}

fn nums(v: &JsonValue, path: &str) -> Vec<f64> {
    match at(v, path) {
        JsonValue::Array(xs) => xs
            .iter()
            .map(|x| match x {
                JsonValue::Number(x) => *x,
                other => panic!("reference {path} holds a non-number: {other:?}"),
            })
            .collect(),
        other => panic!("reference {path} is not an array: {other:?}"),
    }
}

/// UTC seconds at 00:00 of an ISO `YYYY-MM-DD` date (days-from-civil, proleptic Gregorian).
fn utc_midnight_s(date: &str) -> i64 {
    let p: Vec<i64> = date
        .split('-')
        .map(|x| x.parse().expect("ISO date"))
        .collect();
    let (y, m, d) = (p[0] - i64::from(p[1] <= 2), p[1], p[2]);
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    (era * 146_097 + doe - 719_468) * 86_400
}

/// One heavy-load replicate.
#[derive(Debug, Clone)]
struct Replicate {
    date: String,
    ambient_f: f64,
    pieces: f64,
    initial_lb: f64,
    final_lb: f64,
    initial_f: f64,
    pans_lb: f64,
    test_min: f64,
    food_btu: f64,
    pans_btu: f64,
    efficiency_pct: f64,
    capacity_lb_h: f64,
}

struct Reference {
    dir: PathBuf,
    file: String,
    raw: JsonValue,
}

fn load_reference(dir: &str, id: &str) -> Reference {
    let dir = repo_root().join("data/kitchens/references").join(dir);
    let file = format!("{id}.json");
    let raw_text = fs::read_to_string(dir.join(&file)).expect("read reference");
    assert_wire_oem_clean(&raw_text).expect("references stay brand-free");
    let raw = parse_canonical_json(&raw_text).expect("reference is JSON");
    assert_eq!(text(&raw, "schema"), "frankensim-kitchen-reference-v1");
    assert_eq!(text(&raw, "family"), FAMILY);
    assert_eq!(text(&raw, "id"), id);
    Reference { dir, file, raw }
}

/// The replicates of one heavy load, each checked against the report's own arithmetic to the
/// precision printed: capacity is the raw weight over the test time, efficiency the energy to
/// food and pans over the oven's energy, that energy the metered electricity, the energy to food
/// its sensible and latent parts, the sensible part the specific heat over the rise.
fn replicates(r: &Reference, key: &str) -> Vec<Replicate> {
    let JsonValue::Array(rows) = at(&r.raw, &format!("heavy_load.{key}.replicates")) else {
        panic!("heavy_load.{key}.replicates")
    };
    rows.iter()
        .map(|row| {
            let rep = Replicate {
                date: text(row, "date").to_string(),
                ambient_f: num(row, "ambient_f"),
                pieces: num(row, "pieces"),
                initial_lb: num(row, "initial_lb"),
                final_lb: num(row, "final_lb"),
                initial_f: num(row, "initial_f"),
                pans_lb: num(row, "pans_lb"),
                test_min: num(row, "test_min"),
                food_btu: num(row, "energy_to_food_btu"),
                pans_btu: num(row, "energy_to_pans_btu"),
                efficiency_pct: num(row, "efficiency_pct"),
                capacity_lb_h: num(row, "production_capacity_lb_h"),
            };
            let capacity = rep.initial_lb / (rep.test_min / 60.0);
            assert!(
                (capacity - rep.capacity_lb_h).abs() <= 0.051,
                "{rep:?}: {capacity}"
            );
            let equipment = num(row, "equipment_btu");
            let eff = 100.0 * (rep.food_btu + rep.pans_btu) / equipment;
            assert!((eff - rep.efficiency_pct).abs() <= 0.06, "{rep:?}: {eff}");
            let metered = num(row, "energy_wh") * 3.6e3 / BTU_J;
            assert!((metered - equipment).abs() <= 40.0, "{rep:?}: {metered}");
            let parts = num(row, "sensible_btu") + num(row, "latent_btu");
            assert!((parts - rep.food_btu).abs() <= 1.5, "{rep:?}: {parts}");
            let sensible = num(row, "specific_heat_btu_lb_f")
                * rep.initial_lb
                * (num(row, "final_f") - rep.initial_f);
            assert!(
                (sensible - num(row, "sensible_btu")).abs() <= 0.01 * sensible,
                "{rep:?}: {sensible}"
            );
            assert!(
                (rep.food_btu / rep.initial_lb - num(row, "energy_to_food_btu_lb")).abs() <= 0.6
            );
            rep
        })
        .collect()
}

/// A scalar from a matdb seed card's `scalar` rows.
fn seed_scalar(pack: &str, name: &str, unit: &str) -> f64 {
    let raw = fs::read_to_string(repo_root().join(pack)).expect("card");
    raw.lines()
        .map(|l| l.split('\t').collect::<Vec<_>>())
        .find(|c| c.len() > 5 && c[0] == "scalar" && c[3] == name)
        .map(|c| {
            assert_eq!(c[5], unit, "{pack} {name} unit");
            c[4].parse::<f64>().expect("card number")
        })
        .unwrap_or_else(|| panic!("{pack} lacks {name}"))
}

fn mean(xs: impl Iterator<Item = f64>) -> f64 {
    let v: Vec<f64> = xs.collect();
    v.iter().sum::<f64>() / v.len() as f64
}

// ---------------------------------------------------------------------------------------------
// The oven, its calibration, the heavy load
// ---------------------------------------------------------------------------------------------

/// What each oven's own preheat and idle fix.
#[derive(Debug, Clone, Copy)]
struct Class {
    ua_w_k: f64,
    cavity_j_k: f64,
    leak_kg_s: f64,
}

fn site_pa(r: &Reference) -> f64 {
    barometric_pressure_pa(num(&r.raw, "site.elevation_m")).expect("ISA pressure")
}

/// The convection elements' input: the measured input rate.
fn element_w(r: &Reference) -> f64 {
    num(&r.raw, "appliance.measured_input_kw") * 1e3
}

/// The steam generator: the maker's rating, scaled as the measured convection input is to the
/// rated one; its supply water at the steam idle's room temperature (the report gives none).
fn generator(r: &Reference, leak_kg_s: f64) -> Option<SteamGenerator> {
    has(&r.raw, "appliance.steam_generator_kw_at_rated_v").then(|| SteamGenerator {
        element_w: num(&r.raw, "appliance.steam_generator_kw_at_rated_v") * 1e3 * element_w(r)
            / (num(&r.raw, "appliance.convection_kw_at_rated_v") * 1e3),
        water_in_k: f_to_k(num(&r.raw, "idle.steam.ambient_f")),
        leak_kg_s,
    })
}

fn spec(r: &Reference, class: Class, element_w: f64) -> OvenSpec {
    let cavity = nums(&r.raw, "appliance.cavity_in");
    OvenSpec {
        cavity_m: [cavity[0] * INCH_M, cavity[1] * INCH_M, cavity[2] * INCH_M],
        element_w,
        differential_k: DIFFERENTIAL_K,
        cavity_j_k: class.cavity_j_k,
        ua_w_k: class.ua_w_k,
        food_h_w_m2_k: CAVITY_H_W_M2_K,
        steam: generator(r, class.leak_kg_s),
    }
}

/// The convection preheat: duration [s], mean power [W], the cavity's rise [K], the room [K].
fn preheat_record(r: &Reference) -> (f64, f64, f64, f64) {
    let duration_s = num(&r.raw, "preheat.convection.duration_min") * 60.0;
    let room_k = f_to_k(num(&r.raw, "preheat.convection.ambient_f"));
    (
        duration_s,
        num(&r.raw, "preheat.convection.energy_kwh") * 3.6e6 / duration_s,
        f_to_k(num(&r.raw, "preheat.convection.final_f")) - room_k,
        room_k,
    )
}

/// The class from the oven's convection idle (conductance), convection preheat (capacity) and,
/// for a combination oven, steam idle (leak).
fn calibrate(r: &Reference) -> Class {
    let idle_room_k = f_to_k(num(&r.raw, "idle.convection.ambient_f"));
    let ua_w_k = num(&r.raw, "idle.convection.energy_rate_kw") * 1e3
        / (f_to_k(num(&r.raw, "idle.convection.cavity_f")) - idle_room_k);
    // A lumped node driven at a fixed power P from the room: t = -(C/UA) ln(1 - UA dT / P).
    let (duration_s, power_w, rise_k, _) = preheat_record(r);
    assert!(
        ua_w_k * rise_k < power_w,
        "the preheat's mean power cannot hold its final temperature"
    );
    let cavity_j_k = -duration_s * ua_w_k / (1.0 - ua_w_k * rise_k / power_w).ln();
    let mut class = Class {
        ua_w_k,
        cavity_j_k,
        leak_kg_s: 0.0,
    };
    if has(&r.raw, "idle.steam") {
        // The steady steam idle draw is affine in the leak.
        let draw = |leak: f64| {
            steam_idle_w(
                r,
                Class {
                    leak_kg_s: leak,
                    ..class
                },
            )
        };
        let (a, b) = (draw(0.0), draw(1.0e-4) - draw(0.0));
        class.leak_kg_s = (num(&r.raw, "idle.steam.energy_rate_kw") * 1e3 - a) / b * 1.0e-4;
        assert!(
            class.leak_kg_s > 0.0,
            "the steam idle draws less than its walls lose"
        );
    }
    class
}

/// The model's steady steam idle draw [W].
fn steam_idle_w(r: &Reference, class: Class) -> f64 {
    let room_k = f_to_k(num(&r.raw, "idle.steam.ambient_f"));
    Oven::new(&spec(r, class, element_w(r)), room_k, site_pa(r))
        .expect("oven")
        .steady_idle_w(OvenMode::Steam, 0.0, room_k)
        .expect("steam idle")
}

/// Mean draw [W] of the model idling in `mode` at `setpoint_k` over three hours after one.
fn simulated_idle_w(r: &Reference, class: Class, mode: OvenMode, setpoint_k: f64) -> f64 {
    let room_k = f_to_k(num(&r.raw, &format!("idle.{}.ambient_f", key(mode))));
    let mut oven = Oven::new(&spec(r, class, element_w(r)), room_k, site_pa(r)).expect("oven");
    let (mut t, mut on_j) = (0.0, 0.0);
    while t < 4.0 * 3_600.0 {
        let st = oven
            .step(mode, STEP_S, setpoint_k, room_k, 0.0, 0.0, 0.0, false)
            .expect("idle step");
        assert!(st.defect_rel < KQ0_LIMIT, "{}", st.defect_rel);
        t += STEP_S;
        if t > 3_600.0 {
            on_j += st.electric_j;
        }
    }
    on_j / (3.0 * 3_600.0)
}

const fn key(mode: OvenMode) -> &'static str {
    match mode {
        OvenMode::Convection => "convection",
        OvenMode::Steam => "steam",
    }
}

/// The heavy-load test as the report ran it.
fn cook_test(r: &Reference, load: &Load, reps: &[Replicate]) -> OvenCookTest {
    let hl = format!("heavy_load.{}", load.key);
    let (_, card_text) = find_food_card(&repo_root(), load.card).expect("potato card");
    let card = FoodCard::parse(load.card, &card_text).expect("potato card parses");
    let rho = card.get("proximate", "rho_ref_20c").expect("card density");
    let load_kg = mean(reps.iter().map(|x| x.initial_lb)) * LB_KG;
    let pieces = mean(reps.iter().map(|x| x.pieces));
    let piece_kg = load_kg / pieces;
    let radius_m = (3.0 * piece_kg / (4.0 * PI * rho)).cbrt();
    let pan_in = nums(&r.raw, &format!("{hl}.pan_in"));
    let pan_count = num(&r.raw, &format!("{hl}.pan_count"));
    let pan_m2 =
        (2.0 * pan_in[0] * pan_in[1] + 4.0 * (pan_in[0] + pan_in[1]) * pan_in[2]) * INCH_M * INCH_M;
    let pans_m2 = pan_count * pan_m2 - pieces * PI * radius_m * radius_m;
    assert!(pans_m2 > 0.0, "the potatoes cover more than the pans");
    let pans_cp_j_kg_k = match text(&r.raw, &format!("{hl}.pan_metal")) {
        "aluminium" => seed_scalar(ALUMINIUM_PACK, "specific_heat_capacity", "J/kg/K"),
        "stainless steel" => 0.5 * (CP_SS304_300K_J_KG_K + CP_SS304_400K_J_KG_K),
        other => panic!("no pan metal {other}"),
    };
    OvenCookTest {
        mode: load.mode,
        room_k: f_to_k(mean(reps.iter().map(|x| x.ambient_f))),
        room_rh: ROOM_RH,
        p_pa: site_pa(r),
        setpoint_k: f_to_k(num(&r.raw, &format!("{hl}.setpoint_f"))),
        settle_s: SETTLE_S,
        food: FoodSpec {
            card,
            family: ClosureFamily::PlantTissue,
            geometry: FoodGeometry::Sphere { radius_m },
            n_cells: FOOD_CELLS,
        },
        piece_kg,
        pieces: pieces.round() as usize,
        food_t0_k: f_to_k(mean(reps.iter().map(|x| x.initial_f))),
        done_k: f_to_k(num(&r.raw, &format!("{hl}.done_f"))),
        pans_kg: mean(reps.iter().map(|x| x.pans_lb)) * LB_KG,
        pans_cp_j_kg_k,
        pans_m2,
        step_s: STEP_S,
        max_cook_s: 3.0 * 3_600.0,
    }
}

struct Heavy {
    test: OvenCookTest,
    run: OvenCookRun,
    capacity_kg_s: f64,
    efficiency_pct: f64,
    energy_to_food_and_pans_j_kg: f64,
}

fn heavy(r: &Reference, class: Class, load: &Load, reps: &[Replicate]) -> Heavy {
    let test = cook_test(r, load, reps);
    let run = with_cx(SEED, |cx| {
        run_oven_cook(&spec(r, class, element_w(r)), &test, cx)
    })
    .expect("heavy load");
    let load_kg = test.piece_kg * test.pieces as f64;
    let energy_to_food_and_pans_j_kg = reps.iter().map(|x| x.food_btu + x.pans_btu).sum::<f64>()
        * BTU_J
        / (reps.iter().map(|x| x.initial_lb).sum::<f64>() * LB_KG);
    Heavy {
        capacity_kg_s: load_kg / run.cook_s,
        efficiency_pct: 100.0 * energy_to_food_and_pans_j_kg * load_kg / run.cook_electric_j,
        energy_to_food_and_pans_j_kg,
        test,
        run,
    }
}

// ---------------------------------------------------------------------------------------------
// The grade request
// ---------------------------------------------------------------------------------------------

/// Minimal ordered JSON writer: numbers use Rust's shortest round-trip form.
enum J {
    N(f64),
    S(String),
    B(bool),
    I(i64),
    Null,
    A(Vec<J>),
    O(Vec<(String, J)>),
}

fn o(fields: Vec<(&str, J)>) -> J {
    J::O(
        fields
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect(),
    )
}

fn s(x: &str) -> J {
    J::S(x.to_string())
}

impl J {
    fn write(&self, out: &mut String, indent: usize) {
        let pad = |n: usize| "  ".repeat(n);
        match self {
            J::N(x) => {
                assert!(x.is_finite(), "non-finite number in grade request");
                out.push_str(&format!("{x:?}"));
            }
            J::I(x) => out.push_str(&x.to_string()),
            J::S(x) => {
                out.push('"');
                for c in x.chars() {
                    match c {
                        '"' => out.push_str("\\\""),
                        '\\' => out.push_str("\\\\"),
                        '\n' => out.push_str("\\n"),
                        c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                        c => out.push(c),
                    }
                }
                out.push('"');
            }
            J::B(b) => out.push_str(if *b { "true" } else { "false" }),
            J::Null => out.push_str("null"),
            J::A(items) if items.iter().all(|i| matches!(i, J::N(_) | J::I(_))) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    item.write(out, indent);
                }
                out.push(']');
            }
            J::A(items) => {
                if items.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push_str("[\n");
                for (i, item) in items.iter().enumerate() {
                    out.push_str(&pad(indent + 1));
                    item.write(out, indent + 1);
                    out.push_str(if i + 1 < items.len() { ",\n" } else { "\n" });
                }
                out.push_str(&pad(indent));
                out.push(']');
            }
            J::O(fields) if fields.is_empty() => out.push_str("{}"),
            J::O(fields) => {
                out.push_str("{\n");
                for (i, (k, v)) in fields.iter().enumerate() {
                    out.push_str(&format!("{}\"{k}\": ", pad(indent + 1)));
                    v.write(out, indent + 1);
                    out.push_str(if i + 1 < fields.len() { ",\n" } else { "\n" });
                }
                out.push_str(&pad(indent));
                out.push('}');
            }
        }
    }
}

fn json_text(j: &J) -> String {
    let mut out = String::new();
    j.write(&mut out, 0);
    out.push('\n');
    out
}

/// Two-sided 95 % half-width of the mean of the replicates (Student t, n - 1 degrees of
/// freedom), as the reports' uncertainty sheets give it.
fn u95(xs: &[f64]) -> f64 {
    const T95: [f64; 6] = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447];
    let n = xs.len();
    assert!((2..=7).contains(&n), "replicates");
    let m = xs.iter().sum::<f64>() / n as f64;
    let sd = (xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1) as f64).sqrt();
    T95[n - 2] * sd / (n as f64).sqrt()
}

#[allow(clippy::too_many_lines)]
fn heavy_request(
    r: &Reference,
    load: &Load,
    class: Class,
    reps: &[Replicate],
    h: &Heavy,
) -> (String, J) {
    let id = format!("{}{}", load.reference, load.suffix);
    let hl = format!("heavy_load.{}", load.key);
    let test = &h.test;
    let run = &h.run;
    let caps: Vec<f64> = reps.iter().map(|x| x.capacity_lb_h).collect();
    let effs: Vec<f64> = reps.iter().map(|x| x.efficiency_pct).collect();
    // The strict rulers are the report's printed absolute uncertainties (its U95 of the
    // replicates), checked against the replicates; the loose rulers 10 % of the means.
    let (cap_u95, eff_u95) = (
        num(&r.raw, &format!("{hl}.production_capacity_u95_lb_h")),
        num(&r.raw, &format!("{hl}.efficiency_u95_pct")),
    );
    assert!((u95(&caps) - cap_u95).abs() < 0.1 && (u95(&effs) - eff_u95).abs() < 0.1);
    let rulers = o(vec![
        (
            "production_capacity_kg_h",
            o(vec![
                ("strict_bound", J::N(cap_u95 * LB_KG)),
                (
                    "loose_bound",
                    J::N(
                        LOOSE_FRACTION
                            * num(&r.raw, &format!("{hl}.production_capacity_lb_h"))
                            * LB_KG,
                    ),
                ),
            ]),
        ),
        (
            "cooking_efficiency_pct",
            o(vec![
                ("strict_bound", J::N(eff_u95)),
                (
                    "loose_bound",
                    J::N(LOOSE_FRACTION * num(&r.raw, &format!("{hl}.efficiency_pct"))),
                ),
            ]),
        ),
    ]);
    // Nulls: a cooking-test spreadsheet. The full input at efficiency 1, the load at the
    // report's potato specific heat from its start to the cavity temperature through the
    // cavity coefficient over the potatoes' surface; the FLDT stub's linear duration is the
    // load's sensible heat over the input.
    let sp = spec(r, class, element_w(r));
    let p_pa = site_pa(r);
    let oven = Oven::new(&sp, test.room_k, p_pa).expect("oven");
    let (input_w, cavity_k) = match load.mode {
        OvenMode::Convection => (sp.element_w, test.setpoint_k),
        OvenMode::Steam => (
            sp.steam.expect("combination oven").element_w,
            oven.saturation_k(),
        ),
    };
    let cp = specific_heat_j_kg_k(r, &hl);
    let load_kg = test.piece_kg * test.pieces as f64;
    let FoodGeometry::Sphere { radius_m } = test.food.geometry else {
        unreachable!("the potato is a sphere")
    };
    let surface_m2 = 4.0 * PI * radius_m * radius_m * test.pieces as f64;
    let physical_inputs = o(vec![
        ("is_heating", J::B(true)),
        ("initial_temp_k", J::N(test.food_t0_k)),
        ("ambient_or_setpoint_k", J::N(cavity_k)),
        ("rated_power_w", J::N(input_w)),
        ("static_efficiency", J::N(1.0)),
        ("mass_kg", J::N(load_kg)),
        ("specific_heat_j_per_kg_k", J::N(cp)),
        ("const_h_w_per_m2_k", J::N(CAVITY_H_W_M2_K)),
        ("surface_area_m2", J::N(surface_m2)),
        ("fldt_carrier_phi", J::N(1.0)),
        ("fldt_decay_k_per_s", J::N(0.0)),
        ("fldt_base_duration_s", J::N(0.0)),
        (
            "fldt_slope_s_per_kg",
            J::N(cp * (test.done_k - test.food_t0_k) / input_w),
        ),
        ("fldt_static_yield_loss_pct", J::N(0.0)),
        ("crew_count", J::I(0)),
        ("turns", J::I(0)),
        ("base_dock_out_min", J::N(0.0)),
    ]);
    let scalars = |kg_s: f64, pct: f64| {
        o(vec![(
            "scalars",
            o(vec![
                ("production_rate_kg_s", J::N(kg_s)),
                ("cooking_efficiency_pct", J::N(pct)),
            ]),
        )])
    };
    let measured_kg_s = mean(caps.iter().copied()) * LB_KG / 3_600.0;
    let measured_eff = mean(effs.iter().copied());
    let measured_mass_change = mean(reps.iter().map(|x| x.final_lb / x.initial_lb - 1.0));
    let mut computed = vec![
        ("ua_w_k", class.ua_w_k),
        ("cavity_j_k", class.cavity_j_k),
        ("leak_kg_s", class.leak_kg_s),
        ("element_w", input_w),
        ("piece_kg", test.piece_kg),
        ("piece_radius_m", radius_m),
        ("pans_kg", test.pans_kg),
        ("pans_cp_j_kg_k", test.pans_cp_j_kg_k),
        ("pans_m2", test.pans_m2),
        ("preheat_s", run.preheat_s),
        ("cook_s", run.cook_s),
        ("cook_electric_j", run.cook_electric_j),
        ("cavity_low_k", run.cavity_low_k),
        ("model_heat_to_food_j", run.food_j),
        ("model_heat_to_pans_j", run.pans_j),
        (
            "astm_energy_to_food_and_pans_j_kg",
            h.energy_to_food_and_pans_j_kg,
        ),
        ("food_mass_change", run.food_mass_change),
        ("measured_food_mass_change", measured_mass_change),
        ("water_in_kg", run.water_in_kg),
        ("max_step_defect_rel", run.max_step_defect_rel),
        ("max_food_enthalpy_defect", run.max_food_enthalpy_defect),
        ("site_pressure_pa", p_pa),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), J::N(v)))
    .collect::<Vec<_>>();
    computed.push((
        "steam_out_kg".into(),
        J::A(run.water_out_kg.iter().map(|x| J::N(*x)).collect()),
    ));
    let pan_in = nums(&r.raw, &format!("{hl}.pan_in"));
    let mut assumptions = vec![
        format!(
            "Calibrated on this oven's own preheat and idle: the conductance from the cavity to \
             the room, {:.6} W/K, is the convection idle rate over the cavity's rise above the \
             room; the heat capacity heated with the cavity air, {:.1} J/K, makes the convection \
             preheat, driven at its mean power, reach its final temperature at the measured time.",
            class.ua_w_k, class.cavity_j_k
        ),
        format!(
            "Thermostat: one bulb in the cavity air, switching over {DIFFERENTIAL_K} K (the \
             reports give no differential), opening within the step at the setpoint; elements at \
             the measured input, {:.0} W.",
            sp.element_w
        ),
        format!(
            "Potatoes: the {} card, whole, as spheres of the measured mean weight ({:.4} kg over \
             {} pieces) at the card's density, without a skin; one food body stands for every \
             piece, its whole surface in the cavity at {CAVITY_H_W_M2_K} W/(m^2 K), the middle of \
             the 15 to 40 W/(m^2 K) apparent coefficients Carson, Willix & North (2006) measured \
             in fan-forced convection ovens: the pans' shading of the potatoes and their contact \
             are not modelled.",
            load.card, test.piece_kg, test.pieces
        ),
        format!(
            "Pans: {} {} pans, {} x {} x {} in, {:.4} kg in all (measured), {} J/(kg K), as one \
             lumped node at the same coefficient over both faces of their bottoms and walls less \
             the potatoes' footprint ({:.4} m^2).",
            num(&r.raw, &format!("{hl}.pan_count")),
            text(&r.raw, &format!("{hl}.pan_metal")),
            pan_in[0],
            pan_in[1],
            pan_in[2],
            test.pans_kg,
            test.pans_cp_j_kg_k,
            test.pans_m2
        ),
        format!(
            "The run: switch-on from cold, the preheat, {SETTLE_S} s idle, and the whole load in \
             at once at its measured start temperature (the door's opening for loading is not \
             modelled); the cook ends when the load's centre reaches {} F.",
            num(&r.raw, &format!("{hl}.done_f"))
        ),
    ];
    assumptions.push(match load.mode {
        OvenMode::Convection => format!(
            "Convection: the vent holds the cavity air at the room's vapour pressure ({ROOM_RH} \
             relative humidity at the room temperature; the report gives none), so the \
             potatoes' water leaves through it; the thermostat set to {} F.",
            num(&r.raw, &format!("{hl}.setpoint_f"))
        ),
        OvenMode::Steam => {
            let g = sp.steam.expect("combination oven");
            format!(
                "Steam: the generator at {:.0} W (the maker's rating scaled as the measured \
                 convection input is to its rating) boils supply water at {:.2} K (the steam \
                 idle's room; the report gives none) and switches off within the step as the \
                 cavity saturates; the cavity gas is saturated steam-air at the cavity \
                 temperature, at most pure steam at the site's saturation temperature; steam \
                 condenses on the potatoes as their faces draw it; the leak, {:.6e} kg/s of pure \
                 steam scaled by the steam's share of the cavity gas, is what the steam idle rate \
                 leaves after the walls' loss at the model's own steady steam idle; the rest \
                 condenses on the walls and drains at the cavity temperature, or is vented once \
                 the cavity is saturated.",
                g.element_w, g.water_in_k, g.leak_kg_s
            )
        }
    });
    let notes = vec![
        format!(
            "Reference: report {}'s {} heavy-load test, {} replicates: production capacity {} \
             lb/h +/- {cap_u95}, cooking-energy efficiency {} % +/- {eff_u95}. The candidate's \
             capacity is the load's raw weight over the model's cook time; its efficiency the \
             lab's ASTM energy to food and pans per pound of load ({:.1} J/kg) times that weight \
             over the model's electricity.",
            text(&r.raw, "source.report"),
            load.key,
            reps.len(),
            num(&r.raw, &format!("{hl}.production_capacity_lb_h")),
            num(&r.raw, &format!("{hl}.efficiency_pct")),
            h.energy_to_food_and_pans_j_kg
        ),
        "Nulls: the full input at efficiency 1, the potatoes at the report's specific heat from \
         their start temperature to the cavity temperature through the cavity coefficient over \
         their surface."
            .to_owned(),
        "The report was read before the model was written; the calibration (wall conductance \
         from the idle, cavity capacity from the preheat, the steam leak from the steam idle) and \
         the cavity coefficient were fixed before the heavy loads were run through it."
            .to_owned(),
    ];
    let mut calibration_used = vec![s(load.reference), J::S(format!("{}-idle", load.reference))];
    if has(&r.raw, "idle.steam") {
        calibration_used.push(J::S(format!("{}-steam-idle", load.reference)));
    }
    let request = o(vec![
        ("schema", s("frankensim-kitchen-grade-request-v1")),
        ("family", s(FAMILY)),
        ("scenario_id", s(&id)),
        (
            "scenario_timestamp_utc_s",
            J::I(utc_midnight_s(&reps[0].date)),
        ),
        ("qualification_tier", s("KQ1")),
        (
            "holdout_manifest",
            J::S(format!("../manifests/{FAMILY}.json")),
        ),
        ("reference_path", J::S(format!("../{}", r.file))),
        ("calibration_used_ids", J::A(calibration_used)),
        ("physical_inputs", physical_inputs),
        ("reference", scalars(measured_kg_s, measured_eff)),
        ("candidate", scalars(h.capacity_kg_s, h.efficiency_pct)),
        (
            "conservation",
            o(vec![
                ("energy_residual_rel", J::N(run.energy_residual_rel)),
                ("mass_residual_rel", J::N(run.water_residual_rel)),
                ("elemental_residual_rel", J::Null),
                ("kq0_limit", J::N(KQ0_LIMIT)),
            ]),
        ),
        ("rulers", rulers),
        (
            "render_git_sha",
            s("0000000000000000000000000000000000000000"),
        ),
        (
            "model",
            o(vec![
                (
                    "component",
                    s(
                        "fs-cli kitchen_appliance Oven: one cavity node (air, liner, racks, fan) \
                         with a wall conductance to the room and a thermostat, in steam mode a \
                         generator and the saturated cavity's held, condensing, leaked, vented \
                         and drained steam by IF97; the pans one lumped node; the load one F1 \
                         food body of potato spheres at the cavity's apparent coefficient, 1 s \
                         steps",
                    ),
                ),
                (
                    "assumptions",
                    J::A(assumptions.into_iter().map(J::S).collect()),
                ),
                ("computed", J::O(computed)),
            ]),
        ),
        ("notes", J::A(notes.into_iter().map(J::S).collect())),
    ]);
    (id, request)
}

/// The report's potato specific heat [J/(kg K)] (one value for every replicate).
fn specific_heat_j_kg_k(r: &Reference, hl: &str) -> f64 {
    let JsonValue::Array(rows) = at(&r.raw, &format!("{hl}.replicates")) else {
        panic!("{hl}.replicates")
    };
    let cps: Vec<f64> = rows
        .iter()
        .map(|row| num(row, "specific_heat_btu_lb_f"))
        .collect();
    assert!(cps.iter().all(|c| *c == cps[0]));
    cps[0] * BTU_J / LB_KG * 1.8
}

/// Compare a generated request with the committed one, ignoring `render_git_sha`.
fn same(model: &J, committed: &JsonValue, path: &str, diffs: &mut Vec<String>) {
    match (model, committed) {
        (J::N(a), JsonValue::Number(b)) => {
            if (a - b).abs() > 1.0e-9 * a.abs().max(b.abs()).max(1.0e-300) {
                diffs.push(format!("{path}: model {a:?}, committed {b:?}"));
            }
        }
        (J::I(a), JsonValue::Number(b)) if *a as f64 == *b => {}
        (J::S(a), JsonValue::String(b)) if a == b => {}
        (J::B(a), JsonValue::Bool(b)) if a == b => {}
        (J::Null, JsonValue::Null) => {}
        (J::A(a), JsonValue::Array(b)) if a.len() == b.len() => {
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                same(x, y, &format!("{path}[{i}]"), diffs);
            }
        }
        (J::O(a), JsonValue::Object(b)) => {
            let keys: Vec<&String> = a.iter().map(|(k, _)| k).collect();
            for k in b.keys() {
                if !keys.contains(&k) {
                    diffs.push(format!("{path}.{k}: only in the committed request"));
                }
            }
            for (k, v) in a {
                if k == "render_git_sha" {
                    continue;
                }
                match b.get(k) {
                    Some(c) => same(v, c, &format!("{path}.{k}"), diffs),
                    None => diffs.push(format!("{path}.{k}: missing from the committed request")),
                }
            }
        }
        _ => diffs.push(format!("{path}: differs in kind or value")),
    }
}

#[test]
fn the_ovens_reproduce_their_own_preheats_and_idles() {
    for (dir, id) in [("astm-f1496", CONVECTION_OVEN), ("astm-f2861", COMBI_OVEN)] {
        let r = load_reference(dir, id);
        let class = calibrate(&r);
        let (duration_s, power_w, rise_k, room_k) = preheat_record(&r);
        let (time, residual) = oven_preheat_s(
            &spec(&r, class, power_w),
            room_k,
            site_pa(&r),
            room_k + rise_k,
            4.0 * duration_s,
            STEP_S,
        )
        .expect("oven preheat");
        let time = time.expect("the preheat reaches its final temperature");
        // The thermostat saws between the setpoint and the differential below it: idling with
        // the setpoint half a differential above the measured mean holds that mean.
        let idle_k = f_to_k(num(&r.raw, "idle.convection.cavity_f"));
        let idle_w = num(&r.raw, "idle.convection.energy_rate_kw") * 1e3;
        let model_idle_w = simulated_idle_w(
            &r,
            class,
            OvenMode::Convection,
            idle_k + 0.5 * DIFFERENTIAL_K,
        );
        println!(
            "case=oven-calibration id={id} ua_w_k={:.4} cavity_j_k={:.1} leak_kg_s={:.4e} \
             preheat_s={time:.2} (measured {duration_s}) idle_w={model_idle_w:.1} (measured \
             {idle_w}) residual={residual:.2e}",
            class.ua_w_k, class.cavity_j_k, class.leak_kg_s
        );
        assert!((time - duration_s).abs() < 1.0, "{time}");
        assert!(residual < KQ0_LIMIT);
        assert!((model_idle_w - idle_w).abs() < 0.01 * idle_w);
        assert!(class.ua_w_k > 0.0 && class.ua_w_k < 50.0);
        if has(&r.raw, "appliance.unit_weight_lb") {
            // Physical: the cavity capacity is less than the whole unit's steel could hold.
            let unit_j_k = num(&r.raw, "appliance.unit_weight_lb") * LB_KG * CP_SS304_300K_J_KG_K;
            assert!(class.cavity_j_k > 0.0 && class.cavity_j_k < unit_j_k);
        }
        if has(&r.raw, "idle.steam") {
            let steam_w = num(&r.raw, "idle.steam.energy_rate_kw") * 1e3;
            let model_steam_w = simulated_idle_w(&r, class, OvenMode::Steam, 0.0);
            println!(
                "case=oven-steam-idle id={id} idle_w={model_steam_w:.1} (steady {:.1}, measured \
                 {steam_w})",
                steam_idle_w(&r, class)
            );
            assert!((steam_idle_w(&r, class) - steam_w).abs() < 1.0e-6 * steam_w);
            assert!((model_steam_w - steam_w).abs() < 0.02 * steam_w);
            assert!(class.leak_kg_s > 0.0 && class.leak_kg_s < 1.0e-3);
        }
    }
}

#[test]
fn oven_heavy_load_requests_match_the_oven_model() {
    let mut stale_all = Vec::new();
    for load in &LOADS {
        let r = load_reference(load.dir, load.reference);
        let class = calibrate(&r);
        let reps = replicates(&r, load.key);
        let h = heavy(&r, class, load, &reps);
        let hl = format!("heavy_load.{}", load.key);
        let run = &h.run;
        println!(
            "case=oven-heavy id={}{} capacity_lb_h={:.2} (measured {}) efficiency_pct={:.2} \
             (measured {}) cook_min={:.2} (measured {:.2}) kwh={:.3} low_f={:.1} \
             mass_change={:.4} (measured {:.4}) water_in_kg={:.3} out={:?} preheat_s={:.0} \
             defect={:.2e} residual={:.2e} water_residual={:.2e} food_defect={:.2e}",
            load.reference,
            load.suffix,
            h.capacity_kg_s * 3_600.0 / LB_KG,
            num(&r.raw, &format!("{hl}.production_capacity_lb_h")),
            h.efficiency_pct,
            num(&r.raw, &format!("{hl}.efficiency_pct")),
            run.cook_s / 60.0,
            mean(reps.iter().map(|x| x.test_min)),
            run.cook_electric_j / 3.6e6,
            k_to_f(run.cavity_low_k),
            run.food_mass_change,
            mean(reps.iter().map(|x| x.final_lb / x.initial_lb - 1.0)),
            run.water_in_kg,
            run.water_out_kg,
            run.preheat_s,
            run.max_step_defect_rel,
            run.energy_residual_rel,
            run.water_residual_rel,
            run.max_food_enthalpy_defect
        );
        assert!(run.max_step_defect_rel < KQ0_LIMIT && run.energy_residual_rel < KQ0_LIMIT);
        assert!(run.water_residual_rel < KQ0_LIMIT);
        let (id, request) = heavy_request(&r, load, class, &reps, &h);
        let rendered = json_text(&request);
        assert_wire_oem_clean(&rendered).expect("grade request must stay brand-free");
        let committed_path = r.dir.join("requests").join(format!("{id}.request.json"));
        let stale = match fs::read_to_string(&committed_path) {
            Ok(raw) => {
                let committed = parse_canonical_json(&raw).expect("committed request is JSON");
                let mut diffs = Vec::new();
                same(&request, &committed, "", &mut diffs);
                diffs
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            Err(e) => panic!("read {}: {e}", committed_path.display()),
        };
        if !committed_path.exists() || !stale.is_empty() {
            println!("--- BEGIN {id}.request.json ---\n{rendered}--- END {id}.request.json ---");
        }
        if !stale.is_empty() {
            stale_all.push(format!(
                "{} no longer matches the model (its request is printed above):\n{}",
                committed_path.display(),
                stale.join("\n")
            ));
        }
    }
    assert!(stale_all.is_empty(), "{}", stale_all.join("\n"));
}
